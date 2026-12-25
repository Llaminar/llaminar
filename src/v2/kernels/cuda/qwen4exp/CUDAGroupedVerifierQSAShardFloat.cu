/**
 * @file CUDAGroupedVerifierQSAShardFloat.cu
 * @brief Roofline 2-CTA/SM persistent cooperative CUDA M = 1..16 Grouped Verifier QSA Pre & Post shard
 *        for arbitrary {BF16, FP16, FP32, Q8_0} mixes (e.g., UD-Q8_K_XL and pure BF16).
 *
 * Guarantees strict 0-ULP serial-row byte equivalence (`M = 1 == M = 2..16`) across HC Prefix,
 * `Wq` (with fused `Q`/`fa_gate` split), `Wk`, `Wv`, sparse indexer `Key`/`Query`, Q/K RMSNorm,
 * 64-dim split-half RoPE (linear & tree), FP16/Q8_1 Hadamard KV ring append, attention fold, and `Wo`.
 */
#include "kernels/common/NativeCounter64.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierQSA.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierMma.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"
#include "tensors/TensorKernels.h"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_qsa::detail
{
namespace
{
    __device__ __forceinline__ float verifierHeadRMSNorm256Float(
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

    union VerifierQSAFloatShared
    {
        float norm_256[256];
        grouped_verifier::VerifierProjectShared proj; // <= 23,552 B
        struct
        {
            float vals[256];
            float warp_sums[8];
            float s_sin[128];
            float s_cos[128];
        } post;
    };
    static_assert(sizeof(VerifierQSAFloatShared) <= 23552u,
        "VerifierQSAFloatShared must fit 2 CTAs/SM in 48 KB SMEM on sm_86");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, 1)
#endif
    void cudaGroupedVerifierQSAPreFloatKernel(const __grid_constant__ GroupedVerifierQSAPreInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ VerifierQSAFloatShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const unsigned tid = threadIdx.x;
        auto *sb = static_cast<unsigned char *>(inv.scratch);

        // Phase 0: Pre-append replay, optional absorbed qsa_snapshot_prior, & row_params_out
        if (cta_id == 0)
        {
            const int prefix = *inv.d_cached_tokens;
            const int cursor = *inv.d_ring_head;
            const int cap = inv.kv_token_capacity;
            const int origin = (cursor >= prefix) ? (cursor - prefix) : (cursor - prefix + cap);
            const int pos0 = inv.position_ids_device[0];
            if (tid == 0u && inv.replay_out != nullptr)
            {
                if (cursor < 0 || cursor >= cap || prefix < 0 || prefix + live_rows > cap || pos0 < prefix)
                    __trap();
                *inv.replay_out = {prefix, live_rows, pos0 - prefix};
            }
            if (inv.transaction_prior_out != nullptr)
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
            if (static_cast<int>(tid) < live_rows && inv.row_params_out != nullptr)
            {
                const int r = static_cast<int>(tid);
                const int pos_r = (inv.tree_meta != nullptr)
                    ? (pos0 + static_cast<int>(inv.tree_meta->logical_depth[r]))
                    : inv.position_ids_device[r];
                inv.row_params_out[r] = {prefix + r + 1, cap, pos_r, 0, origin, cap};
            }
        }

        // Phase 1: HC Prefix (any mix of Floating + Q8_0)
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
            auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            const bool hc_down_float = inv.hc_down.isFloating();
            const bool hc_up_float   = retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding);

            grouped_verifier::verifierHCWriteNormQ8(
                sh.proj, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.norm_gain, inv.normalized_out,
                norm_codes, norm_scales,
                hc_down_float ? nullptr : &inv.hc_down.weights,
                cta_id, num_ctas);
            grid.sync();

            const bool has_float_inj = (inv.injection_out != nullptr) &&
                retained_prefill::isFloatingWeightEncoding(inv.hc_injection.encoding);
            const bool has_quant_inj = (inv.injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);

            const unsigned hd_kb = hc_down_float ? 0u : static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = (static_cast<unsigned>(inv.local_q_heads) * 256u) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots2 = (inv.fa_gate != nullptr) ? hd_slots1 : 0u;
            const unsigned hd_slots3 = (inv.mixed_out != nullptr)
                ? (static_cast<unsigned>(inv.hidden) / static_cast<unsigned>(inv.low_rank))
                : 0u;
            const bool use_allwarp_hd = (!hc_down_float) &&
                (inv.hc_down.weights.codebook_id == 19u) &&
                (hd_kb >= 8u) && ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u) &&
                (hd_kb <= hd_slots0 + hd_slots1 + hd_slots2 + hd_slots3) && (num_ctas >= 1);

            if (hc_down_float)
            {
                grouped_verifier::runVerifierFloatProjection(
                    inv.normalized_out, inv.hc_down, inv.hc_down.output, nullptr,
                    live_rows, inv.low_rank, cta_id, num_ctas, sh.norm_256);
                __syncthreads();
                if (has_float_inj)
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.normalized_out, inv.hc_injection, inv.injection_out,
                        live_rows, cta_id, num_ctas, sh.norm_256);
                }
                else if (has_quant_inj && cta_id == 0)
                {
                    grouped_verifier::verifierHCQuantInjQ8Fast(
                        inv.hc_injection_quant, live_rows, norm_codes, norm_scales, sh.proj);
                }
            }
            else if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownAndInj<false>(
                    inv.hc_down, live_rows, inv.hidden, inv.low_rank,
                    hd_slots0, inv.read_logits_out, inv.Q, hd_slots1,
                    has_float_inj, has_quant_inj, inv.normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh.proj, cta_id, num_ctas, inv.fa_gate, hd_slots2, inv.mixed_out, hd_slots3);
            }
            else
            {
                const unsigned down_tiles4 = (static_cast<unsigned>(inv.low_rank) + 3u) >> 2;
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < down_tiles4; tile += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierHCDownQ8SubWarp4Col(
                        inv.hc_down, tile << 2, live_rows, norm_codes, norm_scales, sh.proj);
                __syncthreads();
                if (has_float_inj)
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.normalized_out, inv.hc_injection, inv.injection_out,
                        live_rows, cta_id, num_ctas, sh.norm_256);
                }
                else if (has_quant_inj && cta_id == 0)
                {
                    grouped_verifier::verifierHCQuantInjQ8Fast(
                        inv.hc_injection_quant, live_rows, norm_codes, norm_scales, sh.proj);
                }
            }
            grid.sync();

            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
            float *act_down = inv.activated_down_out ? inv.activated_down_out : inv.hc_down.output;

            if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    live_rows, inv.low_rank, hd_kb, hd_slots0, inv.read_logits_out,
                    hd_slots1, inv.Q, inv.hc_down.output, act_down,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    cta_id, num_ctas, hd_slots2, inv.fa_gate, hd_slots3, inv.mixed_out);
            }
            else if (hc_up_float)
            {
                retained_prefill::phasePrefillHCDownSiluFloatOnly(
                    live_rows, inv.low_rank, inv.hc_down.output, act_down, nullptr, 1, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            grid.sync();

            if (hc_up_float)
            {
                grouped_verifier::runVerifierFloatOperand(
                    act_down, inv.hc_up_float, inv.read_logits_out,
                    live_rows, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                grouped_verifier::verifierTwoTermUpQ8Fast(
                    inv.hc_up_weights, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.read_logits_out, sh.proj, cta_id, num_ctas);
            }
            grid.sync();

            auto *mix_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *mix_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
            grouped_verifier::verifierHCReadNormQ8(
                sh.proj, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                false, nullptr, 0.0f, false, nullptr,
                mix_codes, mix_scales, nullptr, nullptr, cta_id, num_ctas);
            grid.sync();
        }

        // Phase 2: Wq (with fused Q/fa_gate split), Wk, Wv, Indexer Key/Query (any {Float, Q8_0} mix)
        int prefix = 0;
        int cursor = 0;
        int cap = 0;
        int base_pos = 0;
        {
            auto *mix_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *mix_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
            const int q_dim = inv.local_q_heads << 8;

            if (inv.wq.isFloating())
            {
                const bool split_qgate = (inv.Q != nullptr && inv.fa_gate != nullptr);
                grouped_verifier::runVerifierFloatProjection(
                    inv.mixed_out, inv.wq,
                    split_qgate ? inv.Q : inv.wq.output,
                    split_qgate ? inv.fa_gate : nullptr,
                    live_rows, split_qgate ? q_dim : inv.wq.float_n,
                    cta_id, num_ctas, sh.norm_256,
                    split_qgate ? grouped_verifier::VerifierFloatEpilogue::QSASplitQGate
                                : grouped_verifier::VerifierFloatEpilogue::DirectStore);
            }
            else
            {
                const unsigned tiles = (static_cast<unsigned>(inv.wq.weights.n) + 15u) >> 4;
                for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTile16Dp4aRow8<19u, true, false>(
                        inv.wq, t << 4, live_rows, mix_codes, mix_scales, sh.proj, inv.Q, inv.fa_gate, q_dim);
            }
            __syncthreads();

            if (inv.wk.isFloating())
            {
                grouped_verifier::runVerifierFloatProjection(
                    inv.mixed_out, inv.wk, inv.wk.output, nullptr,
                    live_rows, inv.wk.float_n, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                const unsigned tiles = (static_cast<unsigned>(inv.wk.weights.n) + 15u) >> 4;
                for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                        inv.wk, t << 4, live_rows, mix_codes, mix_scales, sh.proj);
            }
            __syncthreads();

            if (inv.wv.isFloating())
            {
                grouped_verifier::runVerifierFloatProjection(
                    inv.mixed_out, inv.wv, inv.wv.output, nullptr,
                    live_rows, inv.wv.float_n, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                const unsigned tiles = (static_cast<unsigned>(inv.wv.weights.n) + 15u) >> 4;
                for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                        inv.wv, t << 4, live_rows, mix_codes, mix_scales, sh.proj);
            }
            __syncthreads();

            if (inv.qsa_key_out != nullptr)
            {
                if (retained_prefill::isFloatingWeightEncoding(inv.qsa_key_float.encoding))
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.mixed_out, inv.qsa_key_float, inv.qsa_key_out,
                        live_rows, cta_id, num_ctas, sh.norm_256);
                }
                else if (inv.qsa_key_quant.weights.n > 0)
                {
                    const unsigned tiles = (static_cast<unsigned>(inv.qsa_key_quant.weights.n) + 15u) >> 4;
                    for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                        grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                            inv.qsa_key_quant, t << 4, live_rows, mix_codes, mix_scales, sh.proj);
                }
                __syncthreads();
            }

            const bool run_query = (inv.qsa_query_out != nullptr) &&
                (!inv.qsa_query_ranking_only ||
                 (*inv.d_cached_tokens + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
            if (run_query)
            {
                if (retained_prefill::isFloatingWeightEncoding(inv.qsa_query_float.encoding))
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.mixed_out, inv.qsa_query_float, inv.qsa_query_out,
                        live_rows, cta_id, num_ctas, sh.norm_256);
                }
                else if (inv.qsa_query_quant.weights.n > 0)
                {
                    const unsigned tiles = (static_cast<unsigned>(inv.qsa_query_quant.weights.n) + 15u) >> 4;
                    for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                        grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                            inv.qsa_query_quant, t << 4, live_rows, mix_codes, mix_scales, sh.proj);
                }
            }

            prefix = *inv.d_cached_tokens;
            cursor = *inv.d_ring_head;
            cap = inv.kv_token_capacity;
            base_pos = inv.position_ids_device[0];
            grid.sync();
        }

        // Phase 3: Per-(row, head) Q/K RMSNorm + RoPE + FP16/Q8_1 Hadamard KV ring append
        {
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

            const int q_dim = inv.local_q_heads << 8;
            const int kv_dim = inv.local_kv_heads << 8;
            for (int task = cta_id; task < total_tasks; task += num_ctas)
            {
                const int r = task / heads_per_row;
                const int h = task - r * heads_per_row;
                const int pos_r = (inv.tree_meta != nullptr)
                    ? (base_pos + static_cast<int>(inv.tree_meta->logical_depth[r]))
                    : inv.position_ids_device[r];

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
                        val = verifierHeadRMSNorm256Float(val, inv.q_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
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
                        kval = verifierHeadRMSNorm256Float(kval, inv.k_norm_gamma, inv.qk_norm_eps, sh.post.warp_sums);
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
                    if (inv.kv_is_q8_1)
                    {
#pragma unroll 1
                        for (int is_v = 0; is_v < 2; ++is_v)
                        {
                            const float kv_val = is_v ? vval : kval;
                            const auto basis = is_v ? inv.kv_v_hadamard_basis : inv.kv_k_hadamard_basis;
                            const int rdim = is_v ? 0 : rotary_dim;
                            const float rot = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                                kv_val, sh.post.vals, static_cast<int>(tid), 256, basis, rdim);
                            auto *dst = reinterpret_cast<Q8_1Block *>(
                                static_cast<unsigned char *>(is_v ? inv.kv_values_data : inv.kv_keys_data) + byte_off);
                            llaminar2::kv_hadamard::quantizeWarp32ToQ81Block(
                                rot, dst + (tid >> 5), static_cast<int>(tid & 31u));
                        }
                    }
                    else
                    {
                        auto *k_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off);
                        auto *v_dst = reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off);
                        k_dst[tid] = __float2half_rn(kval);
                        v_dst[tid] = __float2half_rn(vval);
                    }
                }
            }
        }
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ >= 1200)
    __global__ __launch_bounds__(256, 1)
#else
    __global__ __launch_bounds__(256, 2)
#endif
    void cudaGroupedVerifierQSAPostFloatKernel(const __grid_constant__ GroupedVerifierQSAPostInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ VerifierQSAFloatShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const bool wo_float = inv.wo.isFloating();

        auto *sb = static_cast<unsigned char *>(inv.scratch);
        auto *q8_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
        auto *q8_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);

        // Phase 1: Exact fixed-order attention partial fold + sigmoid fa_gate (+ optional Q8 if !wo_float)
        {
            const int n_q = inv.local_q_heads;
            const int feature_dim = n_q * 256;
            const int blocks_per_row = feature_dim / 32;
            const int parts = inv.attention_parts;
            const int total_rh = live_rows * n_q;

            for (int task = cta_id; task < total_rh; task += num_ctas)
            {
                const int r = task / n_q;
                const int h = task - r * n_q;
                const std::size_t off = static_cast<std::size_t>(r) * feature_dim + h * 256u + tid;
                float attn_val = 0.0f;
                if (inv.gpu_partials != nullptr)
                {
                    const auto *pbase = inv.gpu_partials + (static_cast<std::size_t>(r) * n_q + h) * parts;
                    int fold_parts = 8;
                    if (parts == 33)
                    {
                        const int selected = inv.selected_count ? inv.selected_count[r] : 0;
                        if (selected <= 8 * 64) fold_parts = 8;
                        else if (selected <= 12 * 64) fold_parts = 12;
                        else if (selected <= 16 * 64) fold_parts = 16;
                        else if (selected <= 32 * 64) fold_parts = 32;
                        else fold_parts = 33;
                    }
                    if (static_cast<int>(tid) < fold_parts)
                    {
                        sh.post.vals[tid] = pbase[tid].maximum;
                        sh.post.vals[33u + tid] = pbase[tid].denominator;
                    }
                    __syncthreads();

                    float max_val = -INFINITY;
#pragma unroll 1
                    for (int p = 0; p < fold_parts; ++p)
                        max_val = fmaxf(max_val, sh.post.vals[p]);

                    float denom = 0.0f;
                    float num = 0.0f;
#pragma unroll 1
                    for (int p = 0; p < fold_parts; ++p)
                    {
                        const float pm = sh.post.vals[p];
                        const float pd = sh.post.vals[33 + p];
                        const float sc = (pd == 0.0f) ? 0.0f : expf(pm - max_val);
                        const float weighted = (pd == 0.0f) ? 0.0f : __ldg(&pbase[p].weighted[tid]);
                        denom = fmaf(pd, sc, denom);
                        num = fmaf(weighted, sc, num);
                    }
                    if (fold_parts < parts) num = fmaf(0.0f, 0.0f, num);
                    if (fold_parts + 1 < parts) num = fmaf(0.0f, 0.0f, num);
                    if (tid == 0u && inv.observations != nullptr)
                    {
                        llaminar2::qwen4exp::QwenSparseAttentionObservation obs{};
#pragma unroll 1
                        for (int p_obs = 0; p_obs < fold_parts; ++p_obs)
                        {
                            obs.key_elements += pbase[p_obs].key_elements;
                            obs.value_elements += pbase[p_obs].value_elements;
                        }
                        obs.selected_tokens = inv.selected_count ? inv.selected_count[r] : 0;
                        inv.observations[static_cast<std::size_t>(r) * n_q + h] = obs;
                    }
                    if (!(isfinite(denom) && denom > 0.0f))
                        __trap();
                    attn_val = num / denom;
                    if (inv.v_hadamard_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
                    {
                        __syncthreads();
                        attn_val = llaminar2::kv_hadamard::applyInverseHadamardBlockCoop(
                            attn_val, sh.post.vals, static_cast<int>(tid), 256,
                            inv.v_hadamard_basis, 0);
                    }
                    if (task + num_ctas < total_rh)
                        __syncthreads();
                }
                else
                {
                    attn_val = inv.attn_output[off];
                }
                const float gate = 1.0f / (1.0f + expf(-__ldg(inv.fa_gate + off)));
                const float gated = gate * attn_val;
                inv.attn_output[off] = gated;
                if (!wo_float)
                {
                    const std::size_t q_blk = static_cast<std::size_t>(r) * blocks_per_row +
                        static_cast<std::size_t>(h) * 8u + warp;
                    grouped_verifier::verifierQuantizeBlock32(
                        gated, q8_codes + q_blk * 32u, q8_scales + q_blk, lane);
                }
            }
        }
        grid.sync();

        // Phase 2: Wo -> attn_proj (Floating or Q8_0, strict 0-ULP M=1 == M=2..16)
        if (wo_float)
        {
            grouped_verifier::runVerifierFloatProjection(
                inv.attn_output, inv.wo, inv.wo.output, nullptr,
                live_rows, inv.wo.float_n, cta_id, num_ctas, sh.norm_256);
        }
        else
        {
            const unsigned wo_tiles = (static_cast<unsigned>(inv.wo.weights.n) + 15u) >> 4;
            for (unsigned t = static_cast<unsigned>(cta_id); t < wo_tiles; t += static_cast<unsigned>(num_ctas))
                grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                    inv.wo, t << 4, live_rows, q8_codes, q8_scales, sh.proj);
        }
    }
} // namespace

    const void *lookupVerifierQSAPreShardFloatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPreFloatKernel);
    }

    const void *lookupVerifierQSAPostShardFloatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaGroupedVerifierQSAPostFloatKernel);
    }
} // namespace llaminar2::cuda::grouped_verifier_qsa::detail
