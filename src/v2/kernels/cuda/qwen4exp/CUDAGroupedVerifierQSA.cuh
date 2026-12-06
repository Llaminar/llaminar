/**
 * @file CUDAGroupedVerifierQSA.cuh
 * @brief Persistent cooperative CUDA M = 1..16 MTP Grouped Verifier QSA Pre & Post megakernels.
 *
 * Collapses all participant-local QSA verifier work across M = 1..16 speculative tokens into:
 *   1. `cudaGroupedVerifierQSAPreKernel<Mode>` (1 cooperative launch):
 *      - Pre-append replay + row_params_out[0..live_rows-1] publication
 *      - Weight-shared HC Prefix (0-ULP serial-M1 bit-exact)
 *      - Weight-shared Wq (direct Q/fa_gate split), Wk, Wv, qsa_key, ranking-guarded qsa_query
 *      - Per-(row, head) Q/K RMSNorm + 64-dim split-half RoPE + FP16 KV ring append
 *        + canonical device ring_head / cached_tokens advance
 *   2. `cudaGroupedVerifierQSAPostKernel<Mode>` (1 cooperative launch):
 *      - Exact `foldAttentionPrefix` (Parts=33 or 8) + sigmoid fa_gate + SingleQ8 across all live_rows
 *      - Weight-shared Wo projection -> attn_proj (0-ULP serial-M1 bit-exact!)
 */
#pragma once

#include "kernels/common/NativeCounter64.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_qsa
{
    namespace detail
    {
        union VerifierQSAShared
        {
            float norm_256[256];
            float partials[16][4][32]; // 8,192 B
            struct
            {
                float vals[256];
                float warp_sums[8];
                float s_sin[128];
                float s_cos[128];
            } post;
        };
        static_assert(sizeof(VerifierQSAShared) <= 12288u);

        __device__ __forceinline__ float verifierHeadRMSNorm256(
            float val, const float *__restrict__ gamma, float eps, float *warp_sums)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            float sq = val * val;
#pragma unroll
            for (int m = 16; m > 0; m >>= 1)
                sq += __shfl_xor_sync(0xffffffffu, sq, m);
            if (lane == 0u) warp_sums[warp] = sq;
            __syncthreads();
            const float total =
                ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) +
                ((warp_sums[4] + warp_sums[5]) + (warp_sums[6] + warp_sums[7]));
            const float inv_rms = rsqrtf(total / 256.0f + eps);
            return val * inv_rms * gamma[tid];
        }
    } // namespace detail

    /** @brief Persistent cooperative M = 1..16 QSA Pre-Attention Verifier megakernel (1 launch/layer). */
    template <VerifierQSACodebookMode Mode>
    __global__ __launch_bounds__(256, Mode == VerifierQSACodebookMode::GeneralCompat ? 2 : 3)
    void cudaGroupedVerifierQSAPreKernel(const __grid_constant__ GroupedVerifierQSAPreInvocation inv)
    {
        constexpr bool kCompat = (Mode == VerifierQSACodebookMode::GeneralCompat);
        constexpr uint8_t kProjCb =
            (Mode == VerifierQSACodebookMode::Q8Only) ? 19u :
            (Mode == VerifierQSACodebookMode::Q6Fast) ? 8u :
            (Mode == VerifierQSACodebookMode::Q5Fast) ? 7u : 5u;

        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ detail::VerifierQSAShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const unsigned tid = threadIdx.x;

        // Phase 0: Pre-append replay, optional absorbed qsa_snapshot_prior, & row_params_out[0..live_rows-1]
        const int prefix = *inv.d_cached_tokens;
        const int cursor = *inv.d_ring_head;
        const int cap = inv.kv_token_capacity;
        const int origin = (cursor >= prefix) ? (cursor - prefix) : (cursor - prefix + cap);
        const int pos0 = inv.position_ids_device[0];
        if (cta_id == 0 && tid == 0u && inv.replay_out != nullptr)
        {
            if (cursor < 0 || cursor >= cap || prefix < 0 || prefix + live_rows > cap || pos0 < prefix)
                __trap();
            *inv.replay_out = {prefix, live_rows, pos0 - prefix};
        }
        if (cta_id == 0 && inv.transaction_prior_out != nullptr)
        {
            const int prior_rows = (live_rows > 0) ? (prefix % 4) : 0;
            if (tid < 128u && inv.accepted_partial_in != nullptr)
            {
                for (int r = 0; r < prior_rows; ++r)
                    inv.transaction_prior_out->partial[r * 128 + tid] = inv.accepted_partial_in[r * 128 + tid];
            }
            if (tid == 0u)
            {
                inv.transaction_prior_out->replay = {prefix, live_rows, pos0 - prefix};
                inv.transaction_prior_out->row_capacity = inv.row_capacity;
                if (inv.prior_traffic_out != nullptr)
                    *inv.prior_traffic_out = {16u, static_cast<std::uint32_t>(prior_rows * 128 * sizeof(float))};
                if (inv.prior_work_counters.bound())
                {
                    (void)llaminar2::addNativeCounter64(
                        inv.prior_work_counters.metric(llaminar2::qwen4exp::QwenSparseWorkCounter::PriorHeader), 16u);
                    (void)llaminar2::addNativeCounter64(
                        inv.prior_work_counters.metric(llaminar2::qwen4exp::QwenSparseWorkCounter::PriorPayload),
                        static_cast<std::uint64_t>(prior_rows) * 128u * sizeof(float));
                }
            }
        }
        if (cta_id == 0 && static_cast<int>(tid) < live_rows && inv.row_params_out != nullptr)
        {
            const int r = static_cast<int>(tid);
            inv.row_params_out[r] = {prefix + r + 1, cap, inv.position_ids_device[r], 0, origin, cap};
        }

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *norm_codes   = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
        auto *norm_scales  = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
        auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
        auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
        auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
        auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
        auto *mix_codes    = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
        auto *mix_scales   = reinterpret_cast<float *>(sb + inv.scratch_off[7]);

        // Phase 1: Weight-shared exact 0-ULP HC Prefix
        const PrefillMatrixOperand no_inj{};
        retained_prefill::phasePrefillHCWriteNormQ8(
            sh.norm_256, live_rows, inv.hidden, inv.hc_eps,
            inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
            inv.trunk_out, inv.norm_gain, inv.normalized_out,
            norm_codes, norm_scales, nullptr, no_inj, nullptr, cta_id, num_ctas);
        grid.sync();

        if (inv.injection_out != nullptr)
        {
            if (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                inv.hc_injection.encoding == WeightEncoding::FP16 ||
                inv.hc_injection.encoding == WeightEncoding::BF16)
            {
                grouped_verifier::verifierFloatingRowProjection(
                    inv.normalized_out, inv.hc_injection.floating_weights,
                    static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.injection_out, live_rows, 4, inv.hidden * 4, sh.norm_256, cta_id, num_ctas);
            }
            else if (inv.hc_injection.encoding == WeightEncoding::NativeQuantised && cta_id == 0)
            {
                if constexpr (kCompat)
                    grouped_verifier::verifierProjectTile32Dynamic(
                        inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.partials);
                else if (inv.hc_injection_quant.weights.codebook_id == 19u)
                    grouped_verifier::verifierProjectTile32<19>(
                        inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.partials);
                else
                    __trap();
            }
        }

        const unsigned down_tiles = (static_cast<unsigned>(inv.low_rank) + 31u) >> 5;
        for (unsigned tile = static_cast<unsigned>(cta_id); tile < down_tiles; tile += static_cast<unsigned>(num_ctas))
        {
            if constexpr (kCompat)
                grouped_verifier::verifierProjectTile32Dynamic(inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.partials);
            else
                grouped_verifier::verifierProjectTile32<19>(inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.partials);
        }
        grid.sync();

        retained_prefill::phasePrefillHCDownSiluTwoTerm(
            live_rows, inv.low_rank, inv.hc_down.output, inv.activated_down_out,
            down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
        grid.sync();

        const unsigned up_tiles = (static_cast<unsigned>(inv.hidden * 4) + 255u) >> 8;
        for (unsigned tile = static_cast<unsigned>(cta_id); tile < up_tiles; tile += static_cast<unsigned>(num_ctas))
        {
            if constexpr (kCompat)
                grouped_verifier::verifierTwoTermUpTile256Dynamic(
                    inv.hc_up_weights, tile << 8, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.read_logits_out);
            else
                grouped_verifier::verifierTwoTermUpTile256<19>(
                    inv.hc_up_weights, tile << 8, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.read_logits_out);
        }
        grid.sync();

        retained_prefill::phasePrefillHCReadNormQ8(
            sh.norm_256, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
            false, nullptr, 0.0f, false, nullptr,
            mix_codes, mix_scales, nullptr, nullptr, nullptr, cta_id, num_ctas);
        grid.sync();

        // Phase 2: Weight-shared Wq(split) + Wk + Wv + Indexer qsa_key/qsa_query
        const int q_dim = inv.local_q_heads * 256;
        const int kv_dim = inv.local_kv_heads * 256;
        const unsigned wq_tiles = (static_cast<unsigned>(inv.wq.weights.n) + 31u) >> 5;
        const unsigned wk_tiles = (static_cast<unsigned>(inv.wk.weights.n) + 31u) >> 5;
        const unsigned wv_tiles = (static_cast<unsigned>(inv.wv.weights.n) + 31u) >> 5;
        const unsigned total_qkv = wq_tiles + wk_tiles + wv_tiles;

        for (unsigned tile = static_cast<unsigned>(cta_id); tile < total_qkv; tile += static_cast<unsigned>(num_ctas))
        {
            if (tile < wq_tiles)
            {
                if constexpr (kCompat)
                    grouped_verifier::verifierProjectTile32Dynamic<true>(
                        inv.wq, tile << 5, live_rows, mix_codes, mix_scales, sh.partials, inv.Q, inv.fa_gate, q_dim);
                else
                    grouped_verifier::verifierProjectTile32<kProjCb, true>(
                        inv.wq, tile << 5, live_rows, mix_codes, mix_scales, sh.partials, inv.Q, inv.fa_gate, q_dim);
            }
            else if (tile < wq_tiles + wk_tiles)
            {
                const unsigned cb = (tile - wq_tiles) << 5;
                if constexpr (kCompat)
                    grouped_verifier::verifierProjectTile32Dynamic(inv.wk, cb, live_rows, mix_codes, mix_scales, sh.partials);
                else
                    grouped_verifier::verifierProjectTile32<kProjCb>(inv.wk, cb, live_rows, mix_codes, mix_scales, sh.partials);
            }
            else
            {
                const unsigned cb = (tile - wq_tiles - wk_tiles) << 5;
                if constexpr (kCompat)
                    grouped_verifier::verifierProjectTile32Dynamic(inv.wv, cb, live_rows, mix_codes, mix_scales, sh.partials);
                else
                    grouped_verifier::verifierProjectTile32<kProjCb>(inv.wv, cb, live_rows, mix_codes, mix_scales, sh.partials);
            }
        }

        if (inv.qsa_key_out != nullptr)
        {
            if (inv.qsa_key_float.encoding != WeightEncoding::Absent)
                grouped_verifier::verifierFloatingRowProjection(
                    inv.mixed_out, inv.qsa_key_float.floating_weights,
                    static_cast<std::uint8_t>(inv.qsa_key_float.encoding),
                    inv.qsa_key_out, live_rows, inv.qsa_key_float.n, inv.hidden, sh.norm_256, cta_id, num_ctas);
            else if (inv.qsa_key_quant.weights.n > 0)
            {
                const unsigned kt = (static_cast<unsigned>(inv.qsa_key_quant.weights.n) + 31u) >> 5;
                for (unsigned t = static_cast<unsigned>(cta_id); t < kt; t += static_cast<unsigned>(num_ctas))
                {
                    if constexpr (kCompat)
                        grouped_verifier::verifierProjectTile32Dynamic(inv.qsa_key_quant, t << 5, live_rows, mix_codes, mix_scales, sh.partials);
                    else if (inv.qsa_key_quant.weights.codebook_id == 19u)
                        grouped_verifier::verifierProjectTile32<19>(inv.qsa_key_quant, t << 5, live_rows, mix_codes, mix_scales, sh.partials);
                    else if (inv.qsa_key_quant.weights.codebook_id == kProjCb)
                        grouped_verifier::verifierProjectTile32<kProjCb>(inv.qsa_key_quant, t << 5, live_rows, mix_codes, mix_scales, sh.partials);
                    else
                        __trap();
                }
            }
        }
        const bool run_query = (inv.qsa_query_out != nullptr) &&
            (!inv.qsa_query_ranking_only || (prefix + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
        if (run_query)
        {
            if (inv.qsa_query_float.encoding != WeightEncoding::Absent)
                grouped_verifier::verifierFloatingRowProjection(
                    inv.mixed_out, inv.qsa_query_float.floating_weights,
                    static_cast<std::uint8_t>(inv.qsa_query_float.encoding),
                    inv.qsa_query_out, live_rows, inv.qsa_query_float.n, inv.hidden, sh.norm_256, cta_id, num_ctas);
            else if (inv.qsa_query_quant.weights.n > 0)
            {
                const unsigned qt = (static_cast<unsigned>(inv.qsa_query_quant.weights.n) + 31u) >> 5;
                for (unsigned t = static_cast<unsigned>(cta_id); t < qt; t += static_cast<unsigned>(num_ctas))
                {
                    if constexpr (kCompat)
                        grouped_verifier::verifierProjectTile32Dynamic(inv.qsa_query_quant, t << 5, live_rows, mix_codes, mix_scales, sh.partials);
                    else if (inv.qsa_query_quant.weights.codebook_id == 19u)
                        grouped_verifier::verifierProjectTile32<19>(inv.qsa_query_quant, t << 5, live_rows, mix_codes, mix_scales, sh.partials);
                    else if (inv.qsa_query_quant.weights.codebook_id == kProjCb)
                        grouped_verifier::verifierProjectTile32<kProjCb>(inv.qsa_query_quant, t << 5, live_rows, mix_codes, mix_scales, sh.partials);
                    else
                        __trap();
                }
            }
        }
        grid.sync();

        // Phase 3: Per-(row, head) Q/K RMSNorm + 64-dim RoPE + FP16 KV append + ring advance
        const int n_q = inv.local_q_heads;
        const int n_kv = inv.local_kv_heads;
        const int heads_per_row = n_q + n_kv;
        const int total_tasks = live_rows * heads_per_row;
        const int rotary_dim = inv.rotary_dim;
        const int half_rotary = rotary_dim >> 1;

        if (cta_id == 0 && tid == 0u)
        {
            *inv.d_ring_head = (cursor + live_rows) % cap;
            const int next_cached = prefix + live_rows;
            *inv.d_cached_tokens = (next_cached > cap) ? cap : next_cached;
        }

        for (int task = cta_id; task < total_tasks; task += num_ctas)
        {
            const int r = task / heads_per_row;
            const int h = task - r * heads_per_row;
            const int pos_r = inv.position_ids_device[r];

            if (static_cast<int>(tid) < half_rotary)
            {
                const float exponent = (2.0f * static_cast<float>(tid)) / static_cast<float>(rotary_dim);
                const float inv_freq = expf(inv.rope_neg_log_theta * exponent);
                __sincosf(static_cast<float>(pos_r) * inv_freq, &sh.post.s_sin[tid], &sh.post.s_cos[tid]);
            }
            __syncthreads();

            if (h < n_q)
            {
                float *q_head = inv.Q + static_cast<std::size_t>(r) * q_dim + h * 256;
                float val = q_head[tid];
                if (inv.q_norm_gamma != nullptr)
                    val = detail::verifierHeadRMSNorm256(val, inv.q_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                sh.post.vals[tid] = val;
                __syncthreads();
                float out = val;
                if (static_cast<int>(tid) < half_rotary)
                    out = sh.post.vals[tid] * sh.post.s_cos[tid] -
                          sh.post.vals[tid + half_rotary] * sh.post.s_sin[tid];
                else if (static_cast<int>(tid) < rotary_dim)
                {
                    const int p = static_cast<int>(tid) - half_rotary;
                    out = sh.post.vals[p] * sh.post.s_sin[p] + sh.post.vals[tid] * sh.post.s_cos[p];
                }
                q_head[tid] = out;
                __syncthreads();
            }
            else
            {
                const int kv_h = h - n_q;
                float *k_head = inv.wk.output + static_cast<std::size_t>(r) * kv_dim + kv_h * 256;
                const float *v_head = inv.wv.output + static_cast<std::size_t>(r) * kv_dim + kv_h * 256;
                float kval = k_head[tid];
                const float vval = v_head[tid];
                if (inv.k_norm_gamma != nullptr)
                    kval = detail::verifierHeadRMSNorm256(kval, inv.k_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
                if (!inv.skip_k_rope)
                {
                    sh.post.vals[tid] = kval;
                    __syncthreads();
                    if (static_cast<int>(tid) < half_rotary)
                        kval = sh.post.vals[tid] * sh.post.s_cos[tid] -
                               sh.post.vals[tid + half_rotary] * sh.post.s_sin[tid];
                    else if (static_cast<int>(tid) < rotary_dim)
                    {
                        const int p = static_cast<int>(tid) - half_rotary;
                        kval = sh.post.vals[p] * sh.post.s_sin[p] + sh.post.vals[tid] * sh.post.s_cos[p];
                    }
                    __syncthreads();
                }
                k_head[tid] = kval;
                const int phys = (cursor + r) % cap;
                const std::size_t byte_off =
                    static_cast<std::size_t>(phys) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                auto *k_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off);
                auto *v_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off);
                k_dst[tid] = __float2half_rn(kval);
                v_dst[tid] = __float2half_rn(vval);
            }
        }
    }

    /** @brief Persistent cooperative M = 1..16 QSA Post-Attention Verifier megakernel (1 launch/layer). */
    template <VerifierQSACodebookMode Mode>
    __global__ __launch_bounds__(256, Mode == VerifierQSACodebookMode::GeneralCompat ? 2 : 3)
    void cudaGroupedVerifierQSAPostKernel(const __grid_constant__ GroupedVerifierQSAPostInvocation inv)
    {
        constexpr bool kCompat = (Mode == VerifierQSACodebookMode::GeneralCompat);
        constexpr uint8_t kWoCb =
            (Mode == VerifierQSACodebookMode::Q8Only) ? 19u :
            (Mode == VerifierQSACodebookMode::Q6Fast) ? 8u :
            (Mode == VerifierQSACodebookMode::Q5Fast) ? 7u : 5u;

        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ detail::VerifierQSAShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *q8_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
        auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);

        // Phase 1: Exact fixed-order attention partial fold + sigmoid fa_gate + inline Q8 across all (row, head)
        const int n_q = inv.local_q_heads;
        const int feature_dim = n_q * 256;
        const int blocks_per_row = feature_dim / 32;
        const int parts = inv.attention_parts;
        const int total_rh = live_rows * n_q;

        for (int task = cta_id; task < total_rh; task += num_ctas)
        {
            const int r = task / n_q;
            const int h = task - r * n_q;
            const auto *pbase = inv.gpu_partials + (static_cast<std::size_t>(r) * n_q + h) * parts;

            // Exact live prefix partition count matching cudaQwenSparseFP16TilesOnly / CUDARetainedQSA.cu!
            // Unwritten slots [fold_parts..parts-1] hold stale/uninitialized memory and MUST NOT be read.
            int fold_parts = 8;
            if (parts == 33)
            {
                const int selected = inv.selected_count ? inv.selected_count[r] : 0;
                if (selected <= 8 * 64)
                    fold_parts = 8;
                else if (selected <= 12 * 64)
                    fold_parts = 12;
                else if (selected <= 16 * 64)
                    fold_parts = 16;
                else if (selected <= 32 * 64)
                    fold_parts = 32;
                else
                    fold_parts = 33;
            }

            // Exact ascending online-max partial merge matching CUDARetainedQSAPostAttention (0-ULP!):
            // preserve zero-partition fmaf(0.0f, 0.0f, acc) so -0.0f canonicalizes identically
            // to +0.0f across trailing empty partitions, and fail closed on non-positive or
            // non-finite denominators just like qsaRequire(isfinite(sum) && sum > 0.0f).
            float max_val = -INFINITY;
#pragma unroll 1
            for (int p = 0; p < fold_parts; ++p)
                max_val = fmaxf(max_val, pbase[p].maximum);

            float denom = 0.0f;
            float num = 0.0f;
#pragma unroll 1
            for (int p = 0; p < fold_parts; ++p)
            {
                const float pm = pbase[p].maximum;
                const float pd = pbase[p].denominator;
                const float sc = (pd == 0.0f) ? 0.0f : expf(pm - max_val);
                const float weighted = (pd == 0.0f) ? 0.0f : pbase[p].weighted[tid];
                denom = fmaf(pd, sc, denom);
                num = fmaf(weighted, sc, num);
            }
            if (fold_parts < parts)
                num = fmaf(0.0f, 0.0f, num);
            if (fold_parts + 1 < parts)
                num = fmaf(0.0f, 0.0f, num);
            if (tid == 0u && inv.observations != nullptr)
            {
                llaminar2::qwen4exp::QwenSparseAttentionObservation obs{};
#pragma unroll 1
                for (int p = 0; p < fold_parts; ++p)
                {
                    obs.key_elements += pbase[p].key_elements;
                    obs.value_elements += pbase[p].value_elements;
                }
                obs.selected_tokens = inv.selected_count ? inv.selected_count[r] : 0;
                inv.observations[static_cast<std::size_t>(r) * n_q + h] = obs;
            }
            if (!(isfinite(denom) && denom > 0.0f))
                __trap();
            const float attn_val = num / denom;
            const std::size_t off = static_cast<std::size_t>(r) * feature_dim + h * 256u + tid;
            const float gate = 1.0f / (1.0f + expf(-inv.fa_gate[off]));
            const float gated = gate * attn_val;
            inv.attn_output[off] = gated;

            const std::size_t q_blk = static_cast<std::size_t>(r) * blocks_per_row + h * 8 + warp;
            grouped_verifier::verifierQuantizeBlock32(
                gated, q8_codes + q_blk * 32u, q8_scales + q_blk, lane);
        }
        grid.sync();

        // Phase 2: Weight-shared Wo [H, feature_dim] -> attn_proj (0-ULP serial-M1 bit-exact!)
        const unsigned wo_tiles = (static_cast<unsigned>(inv.wo.weights.n) + 31u) >> 5;
        for (unsigned tile = static_cast<unsigned>(cta_id); tile < wo_tiles; tile += static_cast<unsigned>(num_ctas))
        {
            if constexpr (kCompat)
                grouped_verifier::verifierProjectTile32Dynamic(inv.wo, tile << 5, live_rows, q8_codes, q8_scales, sh.partials);
            else
                grouped_verifier::verifierProjectTile32<kWoCb>(inv.wo, tile << 5, live_rows, q8_codes, q8_scales, sh.partials);
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_qsa
