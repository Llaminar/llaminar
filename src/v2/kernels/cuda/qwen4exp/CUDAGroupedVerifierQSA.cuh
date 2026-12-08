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
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierMma.cuh"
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
            grouped_verifier::VerifierProjectShared proj; // 20,992 B
            struct
            {
                float vals[256];
                float warp_sums[8];
                float s_sin[128];
                float s_cos[128];
            } post;
        };
        static_assert(sizeof(VerifierQSAShared) <= 24576u);

        __device__ __forceinline__ void prefetchGlobalL2(const void *p)
        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
#else
            (void)p;
#endif
        }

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
    __global__ __launch_bounds__(256, Mode == VerifierQSACodebookMode::GeneralCompat ? 1 : 2)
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

        auto *sb = static_cast<unsigned char *>(inv.scratch);

        // Phase 1: Roofline Weight-shared exact 0-ULP HC Prefix
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
            auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            grouped_verifier::verifierHCWriteNormQ8(
                sh.proj, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.norm_gain, inv.normalized_out,
                norm_codes, norm_scales, &inv.hc_down.weights, cta_id, num_ctas);
            grid.sync();

            const bool has_float_inj = (inv.injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::FP32 ||
                 inv.hc_injection.encoding == WeightEncoding::FP16 ||
                 inv.hc_injection.encoding == WeightEncoding::BF16);
            const bool has_quant_inj = (inv.injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);
            const unsigned inj_tasks = has_float_inj ? 4u : (has_quant_inj ? 1u : 0u);

            const unsigned hd_kb = static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = (static_cast<unsigned>(inv.local_q_heads) * 256u) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots2 = (inv.fa_gate != nullptr) ? hd_slots1 : 0u;
            const bool use_allwarp_hd = (inv.hc_down.weights.codebook_id == 19u) &&
                (hd_kb >= 8u) && ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u) &&
                (hd_kb <= hd_slots0 + hd_slots1 + hd_slots2) && (num_ctas >= 1);

            if constexpr (!kCompat)
            {
                // Wave-balanced HCDown || HC_Inj: preserves HCDown's exact wave count while hiding HC_Inj 100% in P1b!
                grouped_verifier::phaseVerifierHCDownAndInj<false>(
                    inv.hc_down, live_rows, inv.hidden, inv.low_rank,
                    hd_slots0, inv.read_logits_out, inv.Q, hd_slots1,
                    has_float_inj, has_quant_inj, inv.normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh.proj, cta_id, num_ctas, inv.fa_gate, hd_slots2);
            }
            else if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownAndInj<true>(
                    inv.hc_down, live_rows, inv.hidden, inv.low_rank,
                    hd_slots0, inv.read_logits_out, inv.Q, hd_slots1,
                    has_float_inj, has_quant_inj, inv.normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh.proj, cta_id, num_ctas, inv.fa_gate, hd_slots2);
            }
            else if (inv.hc_down.weights.codebook_id == 19u)
            {
                const unsigned down_tiles4 = (static_cast<unsigned>(inv.low_rank) + 3u) >> 2;
                for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tiles4; task += static_cast<unsigned>(num_ctas))
                {
                    if (task < inj_tasks)
                    {
                        if (has_float_inj)
                            grouped_verifier::verifierFloatingRowProjection(
                                inv.normalized_out, inv.hc_injection.floating_weights,
                                static_cast<std::uint8_t>(inv.hc_injection.encoding),
                                inv.injection_out, live_rows, 4, inv.hidden * 4, sh.proj,
                                static_cast<int>(task), 4);
                        else
                            grouped_verifier::verifierProjectTile32Dynamic(
                                inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                    else
                    {
                        const unsigned tile4 = task - inj_tasks;
                        grouped_verifier::verifierHCDownQ8SubWarp4Col(
                            inv.hc_down, tile4 << 2, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                }
            }
            else
            {
                const unsigned down_tiles = (static_cast<unsigned>(inv.low_rank) + 31u) >> 5;
                for (unsigned task = static_cast<unsigned>(cta_id); task < inj_tasks + down_tiles; task += static_cast<unsigned>(num_ctas))
                {
                    if (task < inj_tasks)
                    {
                        if (has_float_inj)
                            grouped_verifier::verifierFloatingRowProjection(
                                inv.normalized_out, inv.hc_injection.floating_weights,
                                static_cast<std::uint8_t>(inv.hc_injection.encoding),
                                inv.injection_out, live_rows, 4, inv.hidden * 4, sh.proj,
                                static_cast<int>(task), 4);
                        else
                            grouped_verifier::verifierProjectTile32Dynamic(
                                inv.hc_injection_quant, 0u, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                    else
                    {
                        const unsigned tile = task - inj_tasks;
                        grouped_verifier::verifierProjectTile32Dynamic(inv.hc_down, tile << 5, live_rows, norm_codes, norm_scales, sh.proj);
                    }
                }
            }
            grid.sync();

            auto *down_p_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[2]);
            auto *down_p_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[3]);
            auto *down_r_codes = reinterpret_cast<int8_t *>(sb + inv.scratch_off[4]);
            auto *down_r_sc    = reinterpret_cast<float *>(sb + inv.scratch_off[5]);
            if constexpr (!kCompat)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    live_rows, inv.low_rank, hd_kb, hd_slots0, inv.read_logits_out,
                    hd_slots1, inv.Q, inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    cta_id, num_ctas, hd_slots2, inv.fa_gate);
            }
            else if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    live_rows, inv.low_rank, hd_kb, hd_slots0, inv.read_logits_out,
                    hd_slots1, inv.Q, inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    cta_id, num_ctas, hd_slots2, inv.fa_gate);
            }
            else
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.hc_down.output, inv.activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            grid.sync();

            if constexpr (!kCompat)
            {
                grouped_verifier::verifierTwoTermUpQ8Fast(
                    inv.hc_up_weights, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.read_logits_out, sh.proj, cta_id, num_ctas);
            }
            else if (inv.hc_up_weights.codebook_id == 19u)
            {
                grouped_verifier::verifierTwoTermUpQ8Fast(
                    inv.hc_up_weights, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.read_logits_out, sh.proj, cta_id, num_ctas);
            }
            else
            {
                const unsigned up_tiles = (static_cast<unsigned>(inv.hidden * 4) + 255u) >> 8;
                for (unsigned tile = static_cast<unsigned>(cta_id); tile < up_tiles; tile += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTwoTermUpTile256Dynamic(
                        inv.hc_up_weights, tile << 8, live_rows,
                        down_p_codes, down_p_sc, down_r_codes, down_r_sc, inv.read_logits_out);
            }
            grid.sync();
        }

        int prefix = 0;
        int cursor = 0;
        int cap = 0;
        int base_pos = 0;
        {
            auto *mix_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
            auto *mix_scales = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
            grouped_verifier::verifierHCReadNormQ8(
                sh.proj, live_rows, inv.hidden, inv.normalized_out, inv.read_logits_out, inv.mixed_out,
                false, nullptr, 0.0f, false, nullptr,
                mix_codes, mix_scales, nullptr, nullptr, cta_id, num_ctas);
            grid.sync();

            // Phase 2: Roofline Wq(split)+Wk+Wv with Wave-2 16-col kb=16 IMMA tail & KV split (strict 0-ULP!)
            //          + Wave-2-hidden concurrent 4-col Indexer Key || Query on remaining CTAs.
            // Recompute wave remainders locally between sub-phases so zero extra scalars stay live across IMMA.
            auto compute_wq_rem = [&](unsigned gd) __attribute__((always_inline)) -> unsigned {
                const unsigned wq_n = static_cast<unsigned>(inv.wq.weights.n);
                const unsigned wq_tiles32 = (wq_n + 31u) >> 5;
                const unsigned wq_full_waves = wq_tiles32 / gd;
                const unsigned wq_rem32 = wq_tiles32 - wq_full_waves * gd;
                const bool split_tail =
                    (wq_rem32 > 0u) && (wq_rem32 * 2u <= gd) &&
                    (static_cast<unsigned>(inv.wq.k_partitions) >= 9u);
                if (!split_tail) return wq_rem32;
                const unsigned wq_tail16 = (wq_n - ((wq_full_waves * gd) << 5) + 15u) >> 4;
                return wq_tail16 % gd;
            };
            {
                unsigned cta2, gd2;
                asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cta2));
                asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(gd2));

                if constexpr (kCompat)
                {
                    const bool has_key_quant = (inv.qsa_key_out != nullptr &&
                        inv.qsa_key_float.encoding == WeightEncoding::Absent && inv.qsa_key_quant.weights.n > 0);
                    const bool run_query_q = (inv.qsa_query_out != nullptr) &&
                        (!inv.qsa_query_ranking_only || (*inv.d_cached_tokens + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
                    const bool has_qry_quant = (run_query_q &&
                        inv.qsa_query_float.encoding == WeightEncoding::Absent && inv.qsa_query_quant.weights.n > 0);
                    const int q_dim_p2 = inv.local_q_heads << 8;
                    const unsigned wq_tiles = (static_cast<unsigned>(inv.wq.weights.n) + 15u) >> 4;
                    const unsigned wk_tiles = (static_cast<unsigned>(inv.wk.weights.n) + 15u) >> 4;
                    const unsigned wv_tiles = (static_cast<unsigned>(inv.wv.weights.n) + 15u) >> 4;
                    const unsigned key_tasks = has_key_quant ? ((static_cast<unsigned>(inv.qsa_key_quant.weights.n) + 15u) >> 4) : 0u;
                    const unsigned qry_tasks = has_qry_quant ? ((static_cast<unsigned>(inv.qsa_query_quant.weights.n) + 15u) >> 4) : 0u;
                    const unsigned qkv_end = wq_tiles + wk_tiles + wv_tiles;
                    const unsigned key_end = qkv_end + key_tasks;
                    const unsigned total_p2 = key_end + qry_tasks;
                    for (unsigned tile = cta2; tile < total_p2; tile += gd2)
                    {
                        if (tile < wq_tiles)
                            grouped_verifier::verifierTile16Dp4aRow8Dynamic<true>(
                                inv.wq, tile << 4, live_rows, mix_codes, mix_scales, sh.proj, inv.Q, inv.fa_gate, q_dim_p2);
                        else if (tile < qkv_end)
                        {
                            const bool is_wk = (tile < wq_tiles + wk_tiles);
                            const unsigned local_t = is_wk ? (tile - wq_tiles) : (tile - wq_tiles - wk_tiles);
                            grouped_verifier::verifierTile16Dp4aRow8Dynamic(
                                is_wk ? inv.wk : inv.wv, local_t << 4, live_rows, mix_codes, mix_scales, sh.proj);
                        }
                        else if (tile < key_end)
                            grouped_verifier::verifierTile16Dp4aRow8Dynamic(
                                inv.qsa_key_quant, (tile - qkv_end) << 4, live_rows, mix_codes, mix_scales, sh.proj);
                        else
                            grouped_verifier::verifierTile16Dp4aRow8Dynamic(
                                inv.qsa_query_quant, (tile - key_end) << 4, live_rows, mix_codes, mix_scales, sh.proj);
                    }
                }
                else
                {
                    // Pass A: Direct __grid_constant__ Wq (SplitQGate=true).
                    // Full waves use 32-col ldmatrix IMMA; a partial trailing wave (<= gd2/2 tiles32)
                    // splits into 1-pass 16-col kb=16 IMMA tiles (strict 0-ULP ascending partition order).
                    {
                        const unsigned wq_n = static_cast<unsigned>(inv.wq.weights.n);
                        const unsigned wq_tiles32 = (wq_n + 31u) >> 5;
                        const unsigned wq_full_waves = wq_tiles32 / gd2;
                        const unsigned wq_rem32 = wq_tiles32 - wq_full_waves * gd2;
                        const bool split_wq_tail16 =
                            (wq_rem32 > 0u) && (wq_rem32 * 2u <= gd2) &&
                            (static_cast<unsigned>(inv.wq.k_partitions) >= 9u);
                        const unsigned wq_t32_count = split_wq_tail16 ? (wq_full_waves * gd2) : wq_tiles32;
#pragma unroll 1
                        for (unsigned tile = cta2; tile < wq_t32_count; tile += gd2)
                        {
                            grouped_verifier::verifierDenseTile32LdmTmma<kProjCb, true>(
                                inv.wq, tile << 5, live_rows, mix_codes, mix_scales, sh.proj,
                                inv.Q, inv.fa_gate, inv.local_q_heads << 8);
                        }
                    }
                    {
                        unsigned c_t, g_t;
                        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(c_t));
                        asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(g_t));
                        const unsigned wq_n = static_cast<unsigned>(inv.wq.weights.n);
                        const unsigned wq_tiles32 = (wq_n + 31u) >> 5;
                        const unsigned wq_full_waves = wq_tiles32 / g_t;
                        const unsigned wq_rem32 = wq_tiles32 - wq_full_waves * g_t;
                        if ((wq_rem32 > 0u) && (wq_rem32 * 2u <= g_t) &&
                            (static_cast<unsigned>(inv.wq.k_partitions) >= 9u))
                        {
                            const unsigned wq_tail_col0 = (wq_full_waves * g_t) << 5;
                            const unsigned wq_tail16 = (wq_n - wq_tail_col0 + 15u) >> 4;
                            if (c_t < wq_tail16)
                            {
                                grouped_verifier::verifierDenseTile16Kb16LdmTmma<kProjCb, true>(
                                    inv.wq, wq_tail_col0 + (c_t << 4), live_rows, mix_codes, mix_scales, sh.proj,
                                    inv.Q, inv.fa_gate, inv.local_q_heads << 8);
                            }
                        }
                    }
                    // Pass B: Direct __grid_constant__ 16-col kb=16 IMMA for Wk + Wv + optional quant Key/Query
                    // (shifted by wq_rem_ctas). Halves high-kb partition passes (e.g. Q6_K kb=80, bps=1: 10 -> 5 passes;
                    // Q8_0 kb=40: 5 -> 3 passes, strict 0-ULP!) while keeping 1 single IMMA family for small .text.
                    {
                        unsigned c_b, g_b;
                        asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(c_b));
                        asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(g_b));
                        const unsigned wq_rem_ctas = compute_wq_rem(g_b);
                        const unsigned cta_b = (c_b + g_b - wq_rem_ctas) % g_b;
                        const unsigned wk_tiles = (static_cast<unsigned>(inv.wk.weights.n) + 15u) >> 4;
                        const unsigned wv_tiles = (static_cast<unsigned>(inv.wv.weights.n) + 15u) >> 4;
                        const bool has_kq = (inv.qsa_key_out != nullptr &&
                            inv.qsa_key_float.encoding == WeightEncoding::Absent && inv.qsa_key_quant.weights.n > 0);
                        const bool run_qq = (inv.qsa_query_out != nullptr) &&
                            (!inv.qsa_query_ranking_only || (*inv.d_cached_tokens + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
                        const bool has_qq = (run_qq &&
                            inv.qsa_query_float.encoding == WeightEncoding::Absent && inv.qsa_query_quant.weights.n > 0);
                        const unsigned kv_end = wk_tiles + wv_tiles;
                        const unsigned key_end = kv_end + (has_kq ? ((static_cast<unsigned>(inv.qsa_key_quant.weights.n) + 15u) >> 4) : 0u);
                        const unsigned tot_b = key_end + (has_qq ? ((static_cast<unsigned>(inv.qsa_query_quant.weights.n) + 15u) >> 4) : 0u);
#pragma unroll 1
                        for (unsigned tile = cta_b; tile < tot_b; tile += g_b)
                        {
                            auto run_b_t16 = [&](const VerifierProjection &proj, unsigned col_b) __attribute__((always_inline)) {
                                if (proj.weights.codebook_id == kProjCb)
                                    grouped_verifier::verifierDenseTile16Kb16LdmTmma<kProjCb, false>(
                                        proj, col_b, live_rows, mix_codes, mix_scales, sh.proj);
                                else if constexpr (kProjCb != 19u)
                                {
                                    if (proj.weights.codebook_id == 19u)
                                        grouped_verifier::verifierDenseTile16Kb16LdmTmma<19, false>(
                                            proj, col_b, live_rows, mix_codes, mix_scales, sh.proj);
                                    else
                                        __trap();
                                }
                                else
                                    __trap();
                            };
                            if (tile < wk_tiles)
                                run_b_t16(inv.wk, tile << 4);
                            else if (tile < kv_end)
                                run_b_t16(inv.wv, (tile - wk_tiles) << 4);
                            else if (tile < key_end)
                                run_b_t16(inv.qsa_key_quant, (tile - kv_end) << 4);
                            else
                                run_b_t16(inv.qsa_query_quant, (tile - key_end) << 4);
                        }
                    }
                }
            }
            // Roofline concurrent 4-col Indexer Key || Query on the remaining Wave-2 CTAs
            const bool has_key_float = (inv.qsa_key_out != nullptr && inv.qsa_key_float.encoding != WeightEncoding::Absent);
            const bool run_query_f = (inv.qsa_query_out != nullptr) &&
                (!inv.qsa_query_ranking_only || (*inv.d_cached_tokens + live_rows) > llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);
            const bool has_qry_float = (run_query_f && inv.qsa_query_float.encoding != WeightEncoding::Absent);
            if (has_key_float || has_qry_float)
            {
                const unsigned nc_u = static_cast<unsigned>(num_ctas);
                const unsigned kv_t16 =
                    ((static_cast<unsigned>(inv.wk.weights.n) + 15u) >> 4) +
                    ((static_cast<unsigned>(inv.wv.weights.n) + 15u) >> 4);
                const unsigned wq_rem_f = kCompat
                    ? (((static_cast<unsigned>(inv.wq.weights.n) + 15u) >> 4) % nc_u)
                    : compute_wq_rem(nc_u);
                const unsigned p2_rem = (wq_rem_f + kv_t16) % nc_u;
                const int adj_cta = static_cast<int>(
                    (static_cast<unsigned>(cta_id) + nc_u - p2_rem) % nc_u);
                const int free_wave_ctas = (p2_rem > 0u) ? (num_ctas - static_cast<int>(p2_rem)) : num_ctas;
                const int key_need = has_key_float
                    ? ((live_rows >= 4 && (inv.qsa_key_float.n & 3) == 0)
                        ? (inv.qsa_key_float.n >> 2)
                        : max(1, (inv.qsa_key_float.n + 7) >> 3))
                    : 0;
                const int qry_need = has_qry_float
                    ? ((live_rows >= 4 && (inv.qsa_query_float.n & 3) == 0)
                        ? (inv.qsa_query_float.n >> 2)
                        : max(1, (inv.qsa_query_float.n + 7) >> 3))
                    : 0;
                const int total_need = key_need + qry_need;
                const bool split_kq = (has_key_float && has_qry_float && num_ctas >= 2);
                const int key_cap = (!has_qry_float && free_wave_ctas >= 16) ? free_wave_ctas : num_ctas;
                const int key_ctas = split_kq
                    ? ((total_need <= num_ctas) ? key_need : max(1, (num_ctas * key_need) / total_need))
                    : (has_key_float ? min(key_cap, key_need) : 0);
                const int qry_ctas = split_kq
                    ? ((total_need <= num_ctas) ? qry_need : (num_ctas - key_ctas))
                    : (has_qry_float ? min(num_ctas, qry_need) : 0);
                const int n_passes = split_kq ? 1 : 2;
#pragma unroll 1
                for (int fp = 0; fp < n_passes; ++fp)
                {
                    const bool is_q = split_kq ? (adj_cta >= key_ctas) : (fp == 1);
                    if (split_kq)
                    {
                        if (adj_cta >= key_ctas + qry_ctas) continue;
                    }
                    else
                    {
                        if (!(is_q ? has_qry_float : has_key_float)) continue;
                        if (adj_cta >= (is_q ? qry_ctas : key_ctas)) continue;
                    }
                    const auto &f_desc = is_q ? inv.qsa_query_float : inv.qsa_key_float;
                    float *f_out = is_q ? inv.qsa_query_out : inv.qsa_key_out;
                    const int eff_cta = (split_kq && is_q) ? (adj_cta - key_ctas) : adj_cta;
                    const int eff_nc  = is_q ? qry_ctas : key_ctas;
                    grouped_verifier::verifierFloatRouterProjection4Col<false>(
                        inv.mixed_out, f_desc.floating_weights,
                        static_cast<std::uint8_t>(f_desc.encoding),
                        f_out, live_rows, f_desc.n, inv.hidden, eff_cta, eff_nc);
                }
            }
            // Hoist read-only KV ring scalars BEFORE Phase 2 grid.sync() to eliminate Phase 3's extra grid.sync()!
            prefix = *inv.d_cached_tokens;
            cursor = *inv.d_ring_head;
            cap = inv.kv_token_capacity;
            base_pos = inv.position_ids_device[0];
            grid.sync();
        }

        // Phase 3: Per-(row, head) Q/K RMSNorm + 64-dim RoPE (chain or tree logical_depth) + FP16 KV append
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
    __global__ __launch_bounds__(
        256,
        Mode == VerifierQSACodebookMode::GeneralCompat ? 1 : (Mode == VerifierQSACodebookMode::Q8Only ? 2 : 3))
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
            const std::size_t off = static_cast<std::size_t>(r) * feature_dim + h * 256u + tid;
            float attn_val = 0.0f;
            if (inv.gpu_partials != nullptr)
            {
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

                // Stage per-partition maximum & denominator once per CTA in shared memory (0-ULP identical values).
                if (static_cast<int>(tid) < fold_parts)
                {
                    sh.post.vals[tid] = pbase[tid].maximum;
                    sh.post.vals[33u + tid] = pbase[tid].denominator;
                }
                __syncthreads();

                // Exact ascending online-max partial merge matching CUDARetainedQSAPostAttention (0-ULP!):
                // preserve zero-partition fmaf(0.0f, 0.0f, acc) so -0.0f canonicalizes identically
                // to +0.0f across trailing empty partitions, and fail closed on non-positive or
                // non-finite denominators just like qsaRequire(isfinite(sum) && sum > 0.0f).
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
                attn_val = num / denom;
                if (task + num_ctas < total_rh)
                    __syncthreads();
            }
            else
            {
                attn_val = inv.attn_output[off];
            }
            const float gate = 1.0f / (1.0f + expf(-inv.fa_gate[off]));
            const float gated = gate * attn_val;
            inv.attn_output[off] = gated;

            const std::size_t q_blk = static_cast<std::size_t>(r) * blocks_per_row + h * 8 + warp;
            grouped_verifier::verifierQuantizeBlock32(
                gated, q8_codes + q_blk * 32u, q8_scales + q_blk, lane);
        }
        if constexpr (!kCompat)
        {
            // Idle Phase-1 CTAs warm up to 4.5 MiB of Wo payload in L2 (<= 3 lines/thread).
            if (cta_id >= total_rh)
            {
                constexpr std::size_t kWoPayloadBytes =
                    static_cast<std::size_t>(::llaminar2::cuda_native_quantised::CodebookTraits<kWoCb>::payload_bytes);
                const std::size_t wo_bytes =
                    static_cast<std::size_t>(inv.wo.weights.blocks_per_row) *
                    static_cast<std::size_t>(inv.wo.weights.n) * kWoPayloadBytes;
                const std::size_t cap_lines = min(wo_bytes, std::size_t{9u << 19}) >> 7;
                const std::size_t stride_lines = static_cast<std::size_t>(num_ctas - total_rh) * 256u;
                std::size_t cl = static_cast<std::size_t>(cta_id - total_rh) * 256u + tid;
#pragma unroll
                for (int it = 0; it < 3; ++it)
                {
                    if (cl < cap_lines)
                        detail::prefetchGlobalL2(inv.wo.weights.payload + (cl << 7));
                    cl += stride_lines;
                }
            }
        }
        grid.sync();

        // Phase 2: Roofline 1-pass kb<=16 ldmatrix IMMA Wo -> attn_proj (160 tiles16 = 1.000 wave, 0-ULP!)
        const unsigned wo_tiles = (static_cast<unsigned>(inv.wo.weights.n) + 15u) >> 4;
        if constexpr (kCompat)
        {
            for (unsigned tile = static_cast<unsigned>(cta_id); tile < wo_tiles; tile += static_cast<unsigned>(num_ctas))
                grouped_verifier::verifierTile16Dp4aRow8Dynamic(inv.wo, tile << 4, live_rows, q8_codes, q8_scales, sh.proj);
        }
        else
        {
            for (unsigned tile = static_cast<unsigned>(cta_id); tile < wo_tiles; tile += static_cast<unsigned>(num_ctas))
                grouped_verifier::verifierDenseTile16Kb16LdmTmma<kWoCb>(inv.wo, tile << 4, live_rows, q8_codes, q8_scales, sh.proj);
        }
    }
} // namespace llaminar2::cuda::grouped_verifier_qsa
