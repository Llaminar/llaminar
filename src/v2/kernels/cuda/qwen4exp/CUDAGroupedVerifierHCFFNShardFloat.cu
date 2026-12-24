/**
 * @file CUDAGroupedVerifierHCFFNShardFloat.cu
 * @brief Roofline 2-CTA/SM persistent cooperative CUDA M = 1..16 Grouped Verifier HC+MoE FFN shard
 *        for arbitrary {BF16, FP16, FP32, Q8_0} mixes (e.g., UD-Q8_K_XL blk.0..40 and pure BF16).
 *
 * Covers BOTH:
 * - `UD-Q8_K_XL` `blk.0..39`: Q8_0 HC Down/Inj + BF16 HC Up + FP32 Router + BF16 Shared +
 *   **roofline Q8_0 Routed MoE** (`gvLargeQuantDualGateUpDp4a32<19>` / `gvDual32LdmTmmaSwiGLU<19>`
 *   + fused SMEM `gvColOwnedDownSlice16Body<19>` RouteFold+Combine)!
 * - `UD-Q8_K_XL` `blk.40` & pure `BF16`/`FP16`/`FP32`: 100% Floating HC + Router + Shared +
 *   **0-ULP streaming `uint4` Routed MoE** (`verifierFloatFusedGateUpSwiGLUBody` + `verifierFloatGemmBody`)
 *   with zero-copy `packed_rows` gather and `RoutedDownScatter`, distributed across all resident CTAs!
 */
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFN.h"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierFloat.cuh"
#include "kernels/cuda/qwen4exp/CUDAGroupedVerifierHCFFNRoofline.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillCommon.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedPrefillFloat.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
{
namespace
{
    struct VerifierHCFFNFloatShared
    {
        union
        {
            float norm_256[256];
            grouped_verifier::VerifierProjectShared proj; // <= 23,552 B
            struct
            {
                float top_val[16];
                int32_t top_idx[16];
                float warp_max[8];
                int32_t warp_idx[8];
                union
                {
                    uint32_t scan_cnt[512];
                    float probs[512];
                };
                uint32_t scan_act[512];
                uint32_t warp_cnt_sum[16];
                uint32_t warp_act_sum[16];
            } router;
        };
        int loop_meta[12]; // 48 B, outside union
    };
    static_assert(sizeof(VerifierHCFFNFloatShared) <= 24576u,
        "VerifierHCFFNFloatShared must stay <= 24576B for 2 CTAs/SM on sm_86");

    __device__ __forceinline__ int readLmFresh(const int *lm, int idx)
    {
        return static_cast<const volatile int *>(lm)[idx];
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890)
    __global__ __launch_bounds__(256, 2)
#else
    __global__ __launch_bounds__(256, 1)
#endif
    void cudaGroupedVerifierHCFFNFloatKernel(const __grid_constant__ GroupedVerifierHCFFNInvocation inv)
    {
        const int live_rows = inv.live_rows ? *inv.live_rows : inv.row_capacity;
        if (live_rows <= 0 || live_rows > kMaxVerifierRows)
            return;

        __shared__ VerifierHCFFNFloatShared sh;
        auto grid = cooperative_groups::this_grid();
        const int cta_id = static_cast<int>(blockIdx.x);
        const int num_ctas = static_cast<int>(gridDim.x);
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        auto *sb = static_cast<unsigned char *>(inv.scratch);

        // Zero expert_counts[0..E-1] & counters[0..7]
        {
            auto *expert_counts = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
            auto *counters      = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
            for (int e = cta_id * 256 + static_cast<int>(tid); e < inv.num_experts; e += num_ctas * 256)
                expert_counts[e] = 0u;
            if (cta_id == 0 && tid < 8u)
                counters[tid] = 0;
            if (tid == 0u)
                sh.loop_meta[7] = live_rows;
        }

        // ---------------------------------------------------------------------
        // Phase 1: HC Write + BranchRMSNorm + HC Down + HC Inj + /4-SiLU + HC Up + ResidualRead + FFN Norm
        // ---------------------------------------------------------------------
        {
            auto *norm_codes  = reinterpret_cast<int8_t *>(sb + inv.scratch_off[0]);
            auto *norm_scales = reinterpret_cast<float *>(sb + inv.scratch_off[1]);
            const bool hc_down_float = inv.hc_down.isFloating();
            const bool hc_up_float   = retained_prefill::isFloatingWeightEncoding(inv.hc_up_float.encoding);

            grouped_verifier::verifierHCWriteNormQ8(
                sh.proj, live_rows, inv.hidden, inv.hc_eps,
                inv.has_previous_write, inv.prev_write_residual, inv.prev_write_block, inv.prev_write_gates,
                inv.trunk_out, inv.hc_norm_gain, inv.hc_normalized_out,
                norm_codes, norm_scales,
                hc_down_float ? nullptr : &inv.hc_down.weights,
                cta_id, num_ctas);
            grid.sync();

            const bool has_float_inj = (inv.hc_injection_out != nullptr) &&
                retained_prefill::isFloatingWeightEncoding(inv.hc_injection.encoding);
            const bool has_quant_inj = (inv.hc_injection_out != nullptr) &&
                (inv.hc_injection.encoding == WeightEncoding::NativeQuantised);

            const unsigned hd_kb = hc_down_float ? 0u : static_cast<unsigned>(inv.hc_down.k_partitions);
            const unsigned hd_slots0 = static_cast<unsigned>(inv.hidden * 4) / static_cast<unsigned>(inv.low_rank);
            const unsigned hd_slots1 = (static_cast<unsigned>(inv.top_k) * static_cast<unsigned>(inv.hidden)) /
                                       static_cast<unsigned>(inv.low_rank);
            const bool use_allwarp_hd = (!hc_down_float) &&
                (inv.hc_down.weights.codebook_id == 19u) &&
                (hd_kb >= 8u) && ((static_cast<unsigned>(inv.low_rank) & 15u) == 0u) &&
                (hd_kb <= hd_slots0 + hd_slots1) && (num_ctas >= 1);

            if (hc_down_float)
            {
                grouped_verifier::runVerifierFloatProjection(
                    inv.hc_normalized_out, inv.hc_down, inv.hc_down.output, nullptr,
                    live_rows, inv.low_rank, cta_id, num_ctas, sh.norm_256);
                __syncthreads();
                if (has_float_inj)
                {
                    grouped_verifier::runVerifierFloatOperand(
                        inv.hc_normalized_out, inv.hc_injection, inv.hc_injection_out,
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
                    hd_slots0, inv.hc_read_logits_out, inv.route_partials, hd_slots1,
                    has_float_inj, has_quant_inj, inv.hc_normalized_out,
                    inv.hc_injection.floating_weights, static_cast<std::uint8_t>(inv.hc_injection.encoding),
                    inv.hc_injection_out, inv.hc_injection_quant, norm_codes, norm_scales,
                    sh.proj, cta_id, num_ctas);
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
                        inv.hc_normalized_out, inv.hc_injection, inv.hc_injection_out,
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
            float *act_down = inv.hc_activated_down_out ? inv.hc_activated_down_out : inv.hc_down.output;

            if (use_allwarp_hd)
            {
                grouped_verifier::phaseVerifierHCDownReduce2BufSiluTwoTerm(
                    live_rows, inv.low_rank, hd_kb, hd_slots0, inv.hc_read_logits_out,
                    hd_slots1, inv.route_partials, inv.hc_down.output, act_down,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            else if (hc_up_float)
            {
                retained_prefill::phasePrefillHCDownSiluFloatOnly(
                    live_rows, inv.low_rank, inv.hc_down.output, act_down, nullptr, 1, cta_id, num_ctas);
            }
            else
            {
                retained_prefill::phasePrefillHCDownSiluTwoTerm(
                    live_rows, inv.low_rank, inv.hc_down.output, inv.hc_activated_down_out,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc, cta_id, num_ctas);
            }
            grid.sync();

            if (hc_up_float)
            {
                grouped_verifier::runVerifierFloatOperand(
                    act_down, inv.hc_up_float, inv.hc_read_logits_out,
                    live_rows, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                grouped_verifier::verifierTwoTermUpQ8Fast(
                    inv.hc_up_weights, live_rows,
                    down_p_codes, down_p_sc, down_r_codes, down_r_sc,
                    inv.hc_read_logits_out, sh.proj, cta_id, num_ctas);
            }
            grid.sync();

            const bool apply_ffn_norm = (inv.ffn_norm_gain != nullptr);
            grouped_verifier::verifierHCReadNormQ8(
                sh.proj, live_rows, inv.hidden, inv.hc_normalized_out, inv.hc_read_logits_out, inv.hc_mixed_out,
                apply_ffn_norm, inv.ffn_norm_gain, inv.ffn_eps, inv.ffn_norm_subtract_one, inv.ffn_normalized_out,
                reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]),
                reinterpret_cast<float *>(sb + inv.scratch_off[7]),
                inv.shared_gate_inp,
                reinterpret_cast<float *>(sb + inv.scratch_off[9]),
                cta_id, num_ctas, nullptr);
            // When !apply_ffn_norm, verifierHCReadNormQ8 returns early without computing shared_gate_out.
            // Sync across the grid first so all CTAs have finished writing inv.hc_mixed_out before
            // verifierSharedGateDotWarp reads each full row (eliminates cross-CTA RAW race on sh_gate_fac!).
            grid.sync();
            if (!apply_ffn_norm && inv.shared_gate_inp != nullptr && warp == 0u)
            {
                auto *sh_gate_fac = reinterpret_cast<float *>(sb + inv.scratch_off[9]);
                for (int r = cta_id; r < live_rows; r += num_ctas)
                {
                    grouped_verifier::verifierSharedGateDotWarp(
                        inv.hc_mixed_out + static_cast<std::size_t>(r) * static_cast<unsigned>(inv.hidden),
                        inv.shared_gate_inp, sh_gate_fac + r, inv.hidden);
                }
            }
        }

        const bool apply_ffn_norm = (inv.ffn_norm_gain != nullptr);
        const float *ffn_in = apply_ffn_norm ? inv.ffn_normalized_out : inv.hc_mixed_out;

        // ---------------------------------------------------------------------
        // Phase 2: Router Projection -> Exact Deterministic Softmax + Top-K + Expert Compaction
        // ---------------------------------------------------------------------
        {
            auto *router_logits  = reinterpret_cast<float *>(sb + inv.scratch_off[10]);
            auto *expert_counts  = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[11]);
            auto *expert_offsets = reinterpret_cast<std::uint32_t *>(sb + inv.scratch_off[12]);
            auto *active_experts = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[13]);
            auto *counters       = reinterpret_cast<std::int32_t *>(sb + inv.scratch_off[14]);
            auto *packed_src     = counters + 8;

            grouped_verifier::runVerifierFloatOperand(
                ffn_in, inv.router_weights_alt, router_logits,
                live_rows, cta_id, num_ctas, sh.norm_256);
            grid.sync();

            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;

            if (inv.num_experts <= 512)
            {
                for (int r = cta_id; r < live_rows; r += num_ctas)
                {
                    const float *logits = router_logits + static_cast<std::size_t>(r) * inv.num_experts;
                    const int e0 = static_cast<int>(tid);
                    const int e1 = e0 + 256;
                    float v0 = (e0 < inv.num_experts) ? logits[e0] : -INFINITY;
                    float v1 = (e1 < inv.num_experts) ? logits[e1] : -INFINITY;
                    float rmax = fmaxf(v0, v1);
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                    if (lane == 0u) sh.router.warp_max[warp] = rmax;
                    __syncthreads();
                    float max_val = sh.router.warp_max[0];
#pragma unroll
                    for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                    __syncthreads();

                    v0 = (e0 < inv.num_experts) ? expf(v0 - max_val) : 0.0f;
                    v1 = (e1 < inv.num_experts) ? expf(v1 - max_val) : 0.0f;
                    float rsum = v0 + v1;
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                    if (lane == 0u) sh.router.warp_max[warp] = rsum;
                    __syncthreads();
                    float gs = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                    const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                    v0 = (e0 < inv.num_experts) ? (v0 * inv_sum) : -2.0f;
                    v1 = (e1 < inv.num_experts) ? (v1 * inv_sum) : -2.0f;

                    sh.router.probs[e0] = v0;
                    sh.router.probs[e1] = v1;
                    __syncthreads();
                    if (warp == 0u)
                    {
#pragma unroll 1
                        for (int k = 0; k < inv.top_k; ++k)
                        {
                            float bv = -2.0f;
                            int32_t bi = 0;
#pragma unroll 1
                            for (int i = 0; i < 16; ++i)
                            {
                                const int32_t ei = static_cast<int32_t>(lane) + i * 32;
                                const float pv = sh.router.probs[ei];
                                if (pv > bv || (pv == bv && ei < bi)) { bv = pv; bi = ei; }
                            }
#pragma unroll
                            for (int m = 16; m > 0; m >>= 1)
                            {
                                const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                            }
                            if (lane == 0u)
                            {
                                sh.router.top_val[k] = bv;
                                sh.router.top_idx[k] = bi;
                                sh.router.probs[bi] = -2.0f;
                            }
                            __syncwarp();
                        }
                    }
                    __syncthreads();

                    if (static_cast<int>(tid) < inv.top_k)
                    {
                        const int32_t eid = sh.router.top_idx[tid];
                        float w = sh.router.top_val[tid];
                        if (inv.norm_topk_prob)
                        {
                            float ts = 0.0f;
                            for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                            if (ts > 0.0f) w /= ts;
                        }
                        inv.routing_indices_out[static_cast<std::size_t>(r) * inv.top_k + tid] = static_cast<float>(eid);
                        inv.routing_weights_out[static_cast<std::size_t>(r) * inv.top_k + tid] = w;
                        if (live_rows > 1 && (local_mask == nullptr || local_mask[eid] != 0u))
                            atomicAdd(&expert_counts[eid], 1u);
                    }
                    __syncthreads();
                    if (live_rows == 1 && tid == 0u)
                    {
                        int n_active = 0;
                        for (int slot = 0; slot < inv.top_k; ++slot)
                        {
                            const int32_t eid = sh.router.top_idx[slot];
                            if (local_mask == nullptr || local_mask[eid] != 0u)
                            {
                                active_experts[n_active] = eid;
                                expert_offsets[eid] = static_cast<std::uint32_t>(n_active);
                                expert_counts[eid] = 1u;
                                packed_src[n_active] = slot;
                                ++n_active;
                            }
                        }
                        expert_offsets[inv.num_experts] = static_cast<std::uint32_t>(n_active);
                        counters[0] = n_active;
                    }
                }
            }
            else
            {
                for (int r = cta_id; r < live_rows; r += num_ctas)
                {
                    float *logits = router_logits + static_cast<std::size_t>(r) * inv.num_experts;
                    float rmax = -INFINITY;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                        rmax = fmaxf(rmax, logits[e]);
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, m));
                    if (lane == 0u) sh.router.warp_max[warp] = rmax;
                    __syncthreads();
                    float max_val = sh.router.warp_max[0];
#pragma unroll
                    for (int w = 1; w < 8; ++w) max_val = fmaxf(max_val, sh.router.warp_max[w]);
                    __syncthreads();

                    float rsum = 0.0f;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                    {
                        const float p = expf(logits[e] - max_val);
                        logits[e] = p;
                        rsum += p;
                    }
#pragma unroll
                    for (int m = 16; m > 0; m >>= 1)
                        rsum += __shfl_xor_sync(0xffffffffu, rsum, m);
                    if (lane == 0u) sh.router.warp_max[warp] = rsum;
                    __syncthreads();
                    float gs = 0.0f;
#pragma unroll
                    for (int w = 0; w < 8; ++w) gs += sh.router.warp_max[w];
                    const float inv_sum = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
                    for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                        logits[e] *= inv_sum;
                    __syncthreads();

                    for (int k = 0; k < inv.top_k; ++k)
                    {
                        float bv = -1.0f;
                        int32_t bi = inv.num_experts;
                        for (int e = static_cast<int>(tid); e < inv.num_experts; e += 256)
                        {
                            const float v = logits[e];
                            if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                        }
#pragma unroll
                        for (int m = 16; m > 0; m >>= 1)
                        {
                            const float ov = __shfl_xor_sync(0xffffffffu, bv, m);
                            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, m);
                            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                        }
                        if (lane == 0u) { sh.router.warp_max[warp] = bv; sh.router.warp_idx[warp] = bi; }
                        __syncthreads();
                        if (tid == 0u)
                        {
                            float gv = -1.0f; int32_t gi = inv.num_experts;
                            for (int w = 0; w < 8; ++w)
                            {
                                if (sh.router.warp_max[w] > gv || (sh.router.warp_max[w] == gv && sh.router.warp_idx[w] < gi))
                                { gv = sh.router.warp_max[w]; gi = sh.router.warp_idx[w]; }
                            }
                            sh.router.top_val[k] = gv;
                            sh.router.top_idx[k] = gi;
                            logits[gi] = -2.0f;
                        }
                        __syncthreads();
                    }

                    if (static_cast<int>(tid) < inv.top_k)
                    {
                        const int32_t eid = sh.router.top_idx[tid];
                        float w = sh.router.top_val[tid];
                        if (inv.norm_topk_prob)
                        {
                            float ts = 0.0f;
                            for (int k = 0; k < inv.top_k; ++k) ts += sh.router.top_val[k];
                            if (ts > 0.0f) w /= ts;
                        }
                        inv.routing_indices_out[static_cast<std::size_t>(r) * inv.top_k + tid] = static_cast<float>(eid);
                        inv.routing_weights_out[static_cast<std::size_t>(r) * inv.top_k + tid] = w;
                        if (live_rows > 1 && (local_mask == nullptr || local_mask[eid] != 0u))
                            atomicAdd(&expert_counts[eid], 1u);
                    }
                    __syncthreads();
                    if (live_rows == 1 && tid == 0u)
                    {
                        int n_active = 0;
                        for (int slot = 0; slot < inv.top_k; ++slot)
                        {
                            const int32_t eid = sh.router.top_idx[slot];
                            if (local_mask == nullptr || local_mask[eid] != 0u)
                            {
                                active_experts[n_active] = eid;
                                expert_offsets[eid] = static_cast<std::uint32_t>(n_active);
                                expert_counts[eid] = 1u;
                                packed_src[n_active] = slot;
                                ++n_active;
                            }
                        }
                        expert_offsets[inv.num_experts] = static_cast<std::uint32_t>(n_active);
                        counters[0] = n_active;
                    }
                }
            }
            grid.sync();

            if (live_rows > 1 && cta_id == 0)
            {
                if (inv.num_experts <= 512)
                {
                    const int E = inv.num_experts;
                    uint32_t c0 = (static_cast<int>(tid) < E) ? expert_counts[tid] : 0u;
                    uint32_t c1 = (static_cast<int>(tid + 256u) < E) ? expert_counts[tid + 256u] : 0u;
                    uint32_t a0 = (c0 > 0u) ? 1u : 0u;
                    uint32_t a1 = (c1 > 0u) ? 1u : 0u;
                    uint32_t sc0 = c0, sc1 = c1, sa0 = a0, sa1 = a1;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1)
                    {
                        const uint32_t vc0 = __shfl_up_sync(0xffffffffu, sc0, off);
                        const uint32_t vc1 = __shfl_up_sync(0xffffffffu, sc1, off);
                        const uint32_t va0 = __shfl_up_sync(0xffffffffu, sa0, off);
                        const uint32_t va1 = __shfl_up_sync(0xffffffffu, sa1, off);
                        if (lane >= static_cast<unsigned>(off))
                        {
                            sc0 += vc0; sc1 += vc1;
                            sa0 += va0; sa1 += va1;
                        }
                    }
                    if (lane == 31u)
                    {
                        sh.router.warp_cnt_sum[warp]      = sc0;
                        sh.router.warp_cnt_sum[warp + 8u] = sc1;
                        sh.router.warp_act_sum[warp]      = sa0;
                        sh.router.warp_act_sum[warp + 8u] = sa1;
                    }
                    __syncthreads();
                    if (tid == 0u)
                    {
                        uint32_t rc = 0u, ra = 0u;
                        for (int w = 0; w < 16; ++w)
                        {
                            const uint32_t vc = sh.router.warp_cnt_sum[w];
                            const uint32_t va = sh.router.warp_act_sum[w];
                            sh.router.warp_cnt_sum[w] = rc;
                            sh.router.warp_act_sum[w] = ra;
                            rc += vc;
                            ra += va;
                        }
                        expert_offsets[E] = rc;
                        counters[0] = static_cast<int32_t>(ra);
                    }
                    __syncthreads();
                    if (static_cast<int>(tid) < E)
                    {
                        expert_offsets[tid] = sh.router.warp_cnt_sum[warp] + (sc0 - c0);
                        if (c0 > 0u)
                            active_experts[sh.router.warp_act_sum[warp] + (sa0 - a0)] = static_cast<int32_t>(tid);
                        expert_counts[tid] = 0u;
                    }
                    if (static_cast<int>(tid + 256u) < E)
                    {
                        expert_offsets[tid + 256u] = sh.router.warp_cnt_sum[warp + 8u] + (sc1 - c1);
                        if (c1 > 0u)
                            active_experts[sh.router.warp_act_sum[warp + 8u] + (sa1 - a1)] = static_cast<int32_t>(tid + 256u);
                        expert_counts[tid + 256u] = 0u;
                    }
                    __syncthreads();
                    const int total_pairs = live_rows * inv.top_k;
                    for (int p = static_cast<int>(tid); p < total_pairs; p += 256)
                    {
                        const int r = p / inv.top_k;
                        const int slot = p - r * inv.top_k;
                        const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
                        if (local_mask == nullptr || local_mask[eid] != 0u)
                        {
                            const uint32_t pos = expert_offsets[eid] + atomicAdd(&expert_counts[eid], 1u);
                            packed_src[pos] = (r << 8) | slot;
                        }
                    }
                }
                else if (tid == 0u)
                {
                    std::uint32_t running = 0u;
                    int n_active = 0;
                    for (int e = 0; e < inv.num_experts; ++e)
                    {
                        expert_offsets[e] = running;
                        const std::uint32_t cnt = expert_counts[e];
                        if (cnt > 0u)
                        {
                            active_experts[n_active++] = e;
                            running += cnt;
                        }
                        expert_counts[e] = 0u;
                    }
                    expert_offsets[inv.num_experts] = running;
                    counters[0] = n_active;
                    for (int r = 0; r < live_rows; ++r)
                    {
                        for (int slot = 0; slot < inv.top_k; ++slot)
                        {
                            const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[r * inv.top_k + slot]);
                            if (local_mask == nullptr || local_mask[eid] != 0u)
                            {
                                const std::uint32_t pos = expert_offsets[eid] + expert_counts[eid]++;
                                packed_src[pos] = (r << 8) | slot;
                            }
                        }
                    }
                }
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3a: Shared Expert (complete before Routed so off[15..17] are 100% free!)
        // ---------------------------------------------------------------------
        if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
        {
            const int Fs = inv.shared_intermediate;
            auto *sh_buf = reinterpret_cast<float *>(sb + inv.scratch_off[17]);
            const bool sh_gu_float = inv.shared_gate.isFloating() && inv.shared_up.isFloating();
            const bool sh_dn_float = inv.shared_down.isFloating();

            if (sh_gu_float)
            {
                grouped_verifier::verifierFloatFusedGateUpSwiGLUBody(
                    ffn_in, inv.shared_gate.floating_weights, inv.shared_up.floating_weights,
                    static_cast<std::uint8_t>(inv.shared_gate.encoding),
                    static_cast<std::uint8_t>(inv.shared_up.encoding),
                    nullptr, false, sh_buf, live_rows, Fs, inv.hidden, cta_id, num_ctas, sh.norm_256);
                grid.sync();
            }
            else
            {
                auto *ffn_qc = reinterpret_cast<int8_t *>(sb + inv.scratch_off[6]);
                auto *ffn_qs = reinterpret_cast<float *>(sb + inv.scratch_off[7]);
                float *sh_g = sh_buf;
                float *sh_u = sh_buf + static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(Fs);
#pragma unroll 1
                for (int gu = 0; gu < 2; ++gu)
                {
                    const auto &proj_ref = (gu == 0) ? inv.shared_gate : inv.shared_up;
                    float *dst_p = (gu == 0) ? sh_g : sh_u;
                    if (proj_ref.isFloating())
                    {
                        grouped_verifier::runVerifierFloatProjection(
                            ffn_in, proj_ref, dst_p, nullptr, live_rows, Fs, cta_id, num_ctas, sh.norm_256);
                    }
                    else
                    {
                        grouped_verifier::VerifierProjection sp = proj_ref;
                        sp.output = dst_p;
                        const unsigned tiles = (static_cast<unsigned>(Fs) + 15u) >> 4;
                        for (unsigned t = static_cast<unsigned>(cta_id); t < tiles; t += static_cast<unsigned>(num_ctas))
                            grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                                sp, t << 4, live_rows, ffn_qc, ffn_qs, sh.proj);
                    }
                    __syncthreads();
                }
                grid.sync();
                retained_prefill::phasePrefillSwiGLUFloat(
                    sh_g, sh_u, sh_buf, static_cast<std::size_t>(live_rows) * static_cast<std::size_t>(Fs),
                    cta_id, num_ctas);
                grid.sync();
            }

            if (sh_dn_float)
            {
                grouped_verifier::runVerifierFloatProjection(
                    sh_buf, inv.shared_down, inv.shared_output, nullptr,
                    live_rows, inv.hidden, cta_id, num_ctas, sh.norm_256);
            }
            else
            {
                auto *sh_qc = reinterpret_cast<int8_t *>(sb + inv.scratch_off[15]);
                auto *sh_qs = reinterpret_cast<float *>(sb + inv.scratch_off[16]);
                const unsigned total_blks = static_cast<unsigned>(live_rows) * static_cast<unsigned>(Fs >> 5);
                const unsigned g_warp = static_cast<unsigned>(cta_id) * 8u + warp;
                const unsigned g_warps = static_cast<unsigned>(num_ctas) * 8u;
                for (unsigned bi = g_warp; bi < total_blks; bi += g_warps)
                {
                    const float y = sh_buf[static_cast<std::size_t>(bi) * 32u + lane];
                    grouped_verifier::verifierQuantizeBlock32(y, sh_qc + static_cast<std::size_t>(bi) * 32u, sh_qs + bi, lane);
                }
                grid.sync();
                const unsigned dn_tiles = (static_cast<unsigned>(inv.hidden) + 15u) >> 4;
                for (unsigned t = static_cast<unsigned>(cta_id); t < dn_tiles; t += static_cast<unsigned>(num_ctas))
                    grouped_verifier::verifierTile16Dp4aRow8<19u, false, false>(
                        inv.shared_down, t << 4, live_rows, sh_qc, sh_qs, sh.proj);
            }
            grid.sync();
        }

        // ---------------------------------------------------------------------
        // Phase 3b: Routed Experts (Roofline Q8_0 Fast-Path OR Roofline Floating Path!)
        // ---------------------------------------------------------------------
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Fast Roofline Q8_0 Routed Path (e.g., UD-Q8_K_XL blk.0..39 — 40 layers!):
        // Identical dual Gate+Up+SwiGLU-Q8 + fused SMEM Column-Owned Down+Fold+Combine as Q8_0 roofline!
        if (!inv.routed_has_floating &&
            ((inv.routed_intermediate & 31) == 0) &&
            ((inv.hidden & 15) == 0) &&
            (inv.routed_gate_up_k_partitions <= 16) &&
            (readLmFresh(sh.loop_meta, 7) <= 16) && (inv.top_k <= 16))
        {
            if (threadIdx.x == 0u)
            {
                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                const int n_act_q = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14])[0];
                const int rt_tiles32 = inv.routed_intermediate >> 5;
                sh.loop_meta[0] = rt_tiles32;
                sh.loop_meta[2] = n_act_q * rt_tiles32;
            }
            __syncthreads();
#pragma unroll 1
            while (true)
            {
                if (threadIdx.x == 0u)
                {
                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                    auto *ctrs = reinterpret_cast<std::int32_t *>(sbp + inv.scratch_off[14]);
                    const int tot_t32 = sh.loop_meta[2];
                    const int task = (tot_t32 > 0) ? atomicAdd(&ctrs[1], 1) : 0;
                    sh.loop_meta[3] = task;
                    sh.loop_meta[6] = 0;
                    if (task < tot_t32)
                    {
                        const auto *rt_exp_q = inv.runtime_layer
                            ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                        const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                        const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
                        const int rt_tiles32 = sh.loop_meta[0];
                        const int ae = task / rt_tiles32;
                        const unsigned blk = static_cast<unsigned>(task - ae * rt_tiles32);
                        const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                        const int r_cnt_gu = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                        const std::uint32_t start = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                        auto &a = *reinterpret_cast<roofline_detail::GvDualGuArgs *>(
                            reinterpret_cast<unsigned char *>(&sh.proj) + 23040u);
                        a.wg = rt_exp_q ? &rt_exp_q[eid].gate : &inv.direct_gate_descs[eid];
                        a.wu = rt_exp_q ? &rt_exp_q[eid].up   : &inv.direct_up_descs[eid];
                        a.packed_rows = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                        a.act_codes = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]);
                        a.act_scales = reinterpret_cast<const float *>(sbp + inv.scratch_off[7]);
                        a.act_sums = nullptr;
                        a.rt_q8_c = reinterpret_cast<int8_t *>(sbp + inv.scratch_off[15]);
                        a.rt_q8_s = reinterpret_cast<float *>(sbp + inv.scratch_off[16]);
                        a.rt_q8_asum = nullptr;
                        a.smem_iq3_lut = nullptr;
                        a.kb = kb_rt;
                        a.bps = bps_rt;
                        a.col_base32 = blk << 5;
                        a.start_row = start;
                        a.rt_tiles32 = static_cast<unsigned>(rt_tiles32);
                        a.blk_idx = blk;
                        a.r_cnt = r_cnt_gu;
                        sh.loop_meta[6] = (r_cnt_gu <= 4) ? 19 : 119;
                    }
                }
                __syncthreads();
                if (readLmFresh(sh.loop_meta, 3) >= readLmFresh(sh.loop_meta, 2))
                    break;
                if (readLmFresh(sh.loop_meta, 6) == 19)
                    roofline_detail::gvLargeQuantDualGateUpDp4a32<19, true, false, true>(&sh.proj);
                else
                    roofline_detail::gvDual32LdmTmmaSwiGLU<19>(&sh.proj);
                __syncthreads();
            }
            cooperative_groups::this_grid().sync();

            // Fused Column-Owned 16-col Q8_0 Routed Down + SMEM RouteFold + SharedGateAdd
            if (threadIdx.x == 0u)
            {
                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                const auto *rt_exp_q = inv.runtime_layer
                    ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                const bool has_sh_i = (inv.shared_intermediate > 0 && inv.shared_output != nullptr);
                auto &ctx = *reinterpret_cast<roofline_detail::GvColDownFoldCtx *>(
                    reinterpret_cast<unsigned char *>(&sh.proj) + 23040u);
                ctx.down_desc_base = rt_exp_q
                    ? reinterpret_cast<const unsigned char *>(&rt_exp_q[0].down)
                    : reinterpret_cast<const unsigned char *>(inv.direct_down_descs);
                ctx.down_desc_stride = rt_exp_q
                    ? static_cast<std::uint32_t>(sizeof(*rt_exp_q))
                    : static_cast<std::uint32_t>(sizeof(DeviceNativeQuantisedMatrixDesc));
                ctx.ctrs = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]);
                ctx.active_experts = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13]);
                ctx.expert_counts = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11]);
                ctx.expert_offsets = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12]);
                ctx.rt_q8_c = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15]);
                ctx.rt_q8_s = reinterpret_cast<const float *>(sbp + inv.scratch_off[16]);
                ctx.rt_q8_asum = nullptr;
                ctx.routing_weights = inv.routing_weights_out;
                ctx.shared_output = has_sh_i ? inv.shared_output : nullptr;
                ctx.sh_gate = has_sh_i ? reinterpret_cast<const float *>(sbp + inv.scratch_off[9]) : nullptr;
                ctx.routed_out = inv.routed_out;
                ctx.combined_out = inv.combined_out;
                ctx.hidden = inv.hidden;
                ctx.live_rows = readLmFresh(sh.loop_meta, 7);
                ctx.top_k = inv.top_k;
                *reinterpret_cast<volatile unsigned *>(reinterpret_cast<unsigned char *>(&sh.proj) + 21520u) =
                    blockIdx.x << 4;
            }
            __syncthreads();
            auto *col_base_sm = reinterpret_cast<volatile unsigned *>(
                reinterpret_cast<unsigned char *>(&sh.proj) + 21520u);
#pragma unroll 1
            while (*col_base_sm < static_cast<unsigned>(inv.hidden))
            {
                {
                    const unsigned tf = grouped_verifier::verifierReadTidFresh();
                    const unsigned hw0 = tf >> 4;
                    const unsigned c0 = tf & 15u;
                    if (static_cast<int>(hw0) < readLmFresh(sh.loop_meta, 7))
                    {
#pragma unroll 1
                        for (int sl = 0; sl < inv.top_k; ++sl)
                            sh.proj.q20_fold.partials[hw0][sl][c0] = 0.0f;
                    }
                    if (tf == 0u)
                        sh.proj.q20_fold.next_ae = 16u;
                }
                __syncthreads();
                roofline_detail::gvColOwnedDownSlice16Body<19>(&sh.proj);
                __syncthreads();
                {
                    const auto *ctx = reinterpret_cast<const roofline_detail::GvColDownFoldCtx *>(
                        reinterpret_cast<const unsigned char *>(&sh.proj) + 23040u);
                    const unsigned tf = grouped_verifier::verifierReadTidFresh();
                    const unsigned hw_id = tf >> 4;
                    const unsigned c16 = tf & 15u;
                    const unsigned col = (*col_base_sm) + c16;
                    if (static_cast<int>(hw_id) < ctx->live_rows && col < static_cast<unsigned>(ctx->hidden))
                    {
                        float sum = 0.0f;
                        const float *rw_r = ctx->routing_weights + static_cast<std::size_t>(hw_id) * static_cast<unsigned>(ctx->top_k);
#pragma unroll 1
                        for (int sl = 0; sl < ctx->top_k; ++sl)
                            sum = __fadd_rn(sum, __fmul_rn(rw_r[sl], sh.proj.q20_fold.partials[hw_id][sl][c16]));
                        const std::size_t oidx = static_cast<std::size_t>(hw_id) * static_cast<unsigned>(ctx->hidden) + col;
                        if (ctx->routed_out != nullptr)
                            ctx->routed_out[oidx] = sum;
                        if (ctx->shared_output != nullptr && ctx->sh_gate != nullptr)
                            sum = __fadd_rn(sum, __fmul_rn(ctx->sh_gate[hw_id], ctx->shared_output[oidx]));
                        ctx->combined_out[oidx] = sum;
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u)
                    *col_base_sm = (*col_base_sm) + (gridDim.x << 4);
                __syncthreads();
            }
            return;
        }
#endif

        // General Floating + Hybrid {Float, Q8_0} Routed MoE Path (blk.40 of UD-Q8_K_XL, full BF16, etc.)
        // Keep loop schedule in sh.loop_meta[0..6] -> 0 live LICM regs across inner GEMM bodies (2 CTAs/SM 0B spills!).
        {
            if (threadIdx.x == 0u)
            {
                auto *sbp = static_cast<unsigned char *>(inv.scratch);
                const int n_active = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14])[0];
                const int c_id = static_cast<int>(blockIdx.x);
                const int n_c = static_cast<int>(gridDim.x);
                int ae_beg = c_id, ae_end = n_active, ae_step = n_c, eff_cta = 0, eff_nc = 1;
                if (n_active > 0 && n_active <= n_c)
                {
                    const int base = n_c / n_active;
                    const int extra = n_c % n_active;
                    const int big = extra * (base + 1);
                    if (c_id < big)
                    {
                        eff_nc = base + 1;
                        ae_beg = c_id / eff_nc;
                        eff_cta = c_id - ae_beg * eff_nc;
                    }
                    else
                    {
                        eff_nc = base;
                        const int rem = c_id - big;
                        ae_beg = extra + rem / eff_nc;
                        eff_cta = rem - (ae_beg - extra) * eff_nc;
                    }
                    ae_end = ae_beg + 1;
                    ae_step = 1;
                }
                sh.loop_meta[0] = n_active;
                sh.loop_meta[1] = ae_beg;
                sh.loop_meta[2] = ae_end;
                sh.loop_meta[3] = ae_step;
                sh.loop_meta[4] = eff_cta;
                sh.loop_meta[5] = eff_nc;
            }
            __syncthreads();

            const std::uint8_t *local_mask = inv.runtime_layer
                ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].local_compute_mask
                : inv.direct_local_mask;
            if (local_mask != nullptr)
            {
                const int lr = readLmFresh(sh.loop_meta, 7);
                const int total_pairs = lr * inv.top_k;
                for (int p = static_cast<int>(blockIdx.x); p < total_pairs; p += static_cast<int>(gridDim.x))
                {
                    const int32_t eid = static_cast<int32_t>(inv.routing_indices_out[p]);
                    if (local_mask[eid] == 0u)
                    {
                        float *dst = inv.route_partials + static_cast<std::size_t>(p) * inv.hidden;
                        for (int c = static_cast<int>(threadIdx.x); c < inv.hidden; c += 256)
                            dst[c] = 0.0f;
                    }
                }
            }

            if (readLmFresh(sh.loop_meta, 0) > 0)
            {
                // Routed Gate + Up + SwiGLU
                if (threadIdx.x == 0u) sh.loop_meta[6] = sh.loop_meta[1];
                __syncthreads();
#pragma unroll 1
                while (readLmFresh(sh.loop_meta, 6) < readLmFresh(sh.loop_meta, 2))
                {
                    const int ae = readLmFresh(sh.loop_meta, 6);
                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                    const auto *rt_exp = inv.runtime_layer
                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                    const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                    const int r_cnt = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                    const std::uint32_t start = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                    const std::int32_t *pk = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                    const DeviceMoEWeightFormat e_fmt = rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format;
                    const int Fr = inv.routed_intermediate;
                    auto *rt_swiglu_f32 = reinterpret_cast<float *>(sbp + inv.scratch_off[17]);

                    if (deviceMoEWeightFormatIsFloating(e_fmt))
                    {
                        const auto enc_u8 = static_cast<std::uint8_t>(retained_prefill::moeWeightFormatToEncoding(e_fmt));
                        const auto &fg = rt_exp ? rt_exp[eid].floating_gate : inv.direct_floating_gate_descs[eid];
                        const auto &fu = rt_exp ? rt_exp[eid].floating_up   : inv.direct_floating_up_descs[eid];
                        const float *ffn_src = (inv.ffn_norm_gain != nullptr) ? inv.ffn_normalized_out : inv.hc_mixed_out;
                        grouped_verifier::verifierFloatFusedGateUpSwiGLUBody(
                            ffn_src, fg.data, fu.data, enc_u8, enc_u8, pk, true,
                            rt_swiglu_f32 + static_cast<std::size_t>(start) * Fr,
                            r_cnt, Fr, inv.hidden, readLmFresh(sh.loop_meta, 4), readLmFresh(sh.loop_meta, 5), sh.norm_256);
                    }
                    else
                    {
                        const unsigned tiles32 = (static_cast<unsigned>(Fr) + 31u) >> 5;
                        const unsigned eff_c = static_cast<unsigned>(readLmFresh(sh.loop_meta, 4));
                        const unsigned eff_n = static_cast<unsigned>(readLmFresh(sh.loop_meta, 5));
                        if (threadIdx.x == 0u) sh.loop_meta[8] = static_cast<int>(eff_c);
                        __syncthreads();
#pragma unroll 1
                        while (static_cast<unsigned>(readLmFresh(sh.loop_meta, 8)) < tiles32)
                        {
                            const unsigned t = static_cast<unsigned>(readLmFresh(sh.loop_meta, 8));
                            const auto &wg = rt_exp ? rt_exp[eid].gate : inv.direct_gate_descs[eid];
                            const auto &wu = rt_exp ? rt_exp[eid].up   : inv.direct_up_descs[eid];
                            const unsigned kb_rt = static_cast<unsigned>(inv.routed_gate_up_k_partitions);
                            const unsigned bps_rt = (static_cast<unsigned>(inv.hidden >> 5) + kb_rt - 1u) / kb_rt;
                            const auto *ffn_qc = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[6]);
                            const auto *ffn_qs = reinterpret_cast<const float *>(sbp + inv.scratch_off[7]);
                            float *u_dst = rt_swiglu_f32 + static_cast<std::size_t>(readLmFresh(sh.loop_meta, 7)) * inv.top_k * Fr;
#pragma unroll 1
                            for (unsigned sub = 0u; sub < 4u; ++sub)
                            {
                                const DeviceNativeQuantisedMatrixDesc &ws = (sub < 2u) ? wg : wu;
                                float *ds = (sub < 2u) ? rt_swiglu_f32 : u_dst;
                                grouped_verifier::verifierTile16BestRaw<19u, false, true, true, false, false, false>(
                                    ws, kb_rt, bps_rt, (t << 5) + ((sub & 1u) ? 16u : 0u),
                                    r_cnt, ffn_qc, ffn_qs, sh.proj, ds, start, pk);
                            }
                            __syncthreads();
                            const unsigned tf = threadIdx.x;
                            const unsigned wf = tf >> 5;
                            const unsigned lf = tf & 31u;
                            auto *rt_q8_c = reinterpret_cast<int8_t *>(sbp + inv.scratch_off[15]);
                            auto *rt_q8_s = reinterpret_cast<float *>(sbp + inv.scratch_off[16]);
                            for (int rr = static_cast<int>(wf); rr < r_cnt; rr += 8)
                            {
                                const std::size_t idx = static_cast<std::size_t>(start + rr) * Fr + (t << 5) + lf;
                                const float g0 = rt_swiglu_f32[idx], u0 = u_dst[idx];
                                const float y = (g0 / (1.0f + expf(-g0))) * u0;
                                const std::size_t bi = static_cast<std::size_t>(start + rr) * tiles32 + t;
                                grouped_verifier::verifierQuantizeBlock32(y, rt_q8_c + bi * 32u, rt_q8_s + bi, lf);
                            }
                            __syncthreads();
                            if (threadIdx.x == 0u) sh.loop_meta[8] = static_cast<int>(t + eff_n);
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u) sh.loop_meta[6] = ae + sh.loop_meta[3];
                    __syncthreads();
                }
                grid.sync();

                // Routed Down -> inv.route_partials (with RoutedDownScatter!)
                if (threadIdx.x == 0u) sh.loop_meta[6] = sh.loop_meta[1];
                __syncthreads();
#pragma unroll 1
                while (readLmFresh(sh.loop_meta, 6) < readLmFresh(sh.loop_meta, 2))
                {
                    const int ae = readLmFresh(sh.loop_meta, 6);
                    auto *sbp = static_cast<unsigned char *>(inv.scratch);
                    const auto *rt_exp = inv.runtime_layer
                        ? inv.runtime_layer->banks[inv.runtime_layer->active_bank & 1u].experts : nullptr;
                    const std::int32_t eid = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[13])[ae];
                    const int r_cnt = static_cast<int>(reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[11])[eid]);
                    const std::uint32_t start = reinterpret_cast<const std::uint32_t *>(sbp + inv.scratch_off[12])[eid];
                    const std::int32_t *pk = reinterpret_cast<const std::int32_t *>(sbp + inv.scratch_off[14]) + 8 + start;
                    const DeviceMoEWeightFormat e_fmt = rt_exp ? rt_exp[eid].weight_format : inv.direct_floating_format;
                    const int Fr = inv.routed_intermediate;

                    if (deviceMoEWeightFormatIsFloating(e_fmt))
                    {
                        const auto &fd = rt_exp ? rt_exp[eid].floating_down : inv.direct_floating_down_descs[eid];
                        grouped_verifier::VerifierFloatGemmArgs a{};
                        a.x = reinterpret_cast<const float *>(sbp + inv.scratch_off[17]) + static_cast<std::size_t>(start) * Fr;
                        a.w = fd.data;
                        a.out0 = inv.route_partials;
                        a.out1 = nullptr;
                        a.packed_rows = pk;
                        a.live_rows = r_cnt;
                        a.N = inv.hidden;
                        a.K = Fr;
                        a.out_ld = inv.hidden;
                        a.top_k = inv.top_k;
                        a.cta_id = readLmFresh(sh.loop_meta, 4);
                        a.num_ctas = readLmFresh(sh.loop_meta, 5);
                        a.encoding = static_cast<std::uint8_t>(retained_prefill::moeWeightFormatToEncoding(e_fmt));
                        a.epilogue = static_cast<std::uint8_t>(grouped_verifier::VerifierFloatEpilogue::RoutedDownScatter);
                        a.gather_input = 0u;
                        grouped_verifier::verifierFloatGemmBody(a, sh.norm_256);
                    }
                    else
                    {
                        const unsigned d64 = (static_cast<unsigned>(inv.hidden) + 63u) >> 6;
                        const unsigned eff_c = static_cast<unsigned>(readLmFresh(sh.loop_meta, 4));
                        const unsigned eff_n = static_cast<unsigned>(readLmFresh(sh.loop_meta, 5));
                        if (threadIdx.x == 0u) sh.loop_meta[8] = static_cast<int>(eff_c);
                        __syncthreads();
#pragma unroll 1
                        while (static_cast<unsigned>(readLmFresh(sh.loop_meta, 8)) < d64)
                        {
                            const unsigned t = static_cast<unsigned>(readLmFresh(sh.loop_meta, 8));
                            const auto &wd = rt_exp ? rt_exp[eid].down : inv.direct_down_descs[eid];
                            const unsigned kb_d = static_cast<unsigned>(inv.routed_down_k_partitions);
                            const unsigned bps_d = (static_cast<unsigned>(wd.blocks_per_row) + kb_d - 1u) / kb_d;
                            const int8_t *ac_e = reinterpret_cast<const int8_t *>(sbp + inv.scratch_off[15]) + static_cast<std::size_t>(start) * Fr;
                            const float *as_e  = reinterpret_cast<const float *>(sbp + inv.scratch_off[16]) + static_cast<std::size_t>(start) * (Fr >> 5);
                            float d_lo = 0.0f, d_hi = 0.0f;
                            grouped_verifier::verifierReduceOrDualWriteTile<19u, true, false>(
                                wd, t << 6, r_cnt, kb_d, bps_d, pk, false,
                                ac_e, as_e, Fr, Fr >> 5, sh.proj, d_lo, d_hi,
                                inv.route_partials, inv.hidden, true, inv.top_k);
                            __syncthreads();
                            if (threadIdx.x == 0u) sh.loop_meta[8] = static_cast<int>(t + eff_n);
                            __syncthreads();
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u) sh.loop_meta[6] = ae + sh.loop_meta[3];
                    __syncthreads();
                }
            }
        }
        grid.sync();

        // ---------------------------------------------------------------------
        // Phase 4: Exact Deterministic RouteFold (slot 0..top_k-1) + SharedGateAdd
        // ---------------------------------------------------------------------
        {
            const auto *sh_gate_fac = reinterpret_cast<const float *>(sb + inv.scratch_off[9]);
            const int total_elems = live_rows * inv.hidden;
            for (int idx = cta_id * 256 + static_cast<int>(tid); idx < total_elems; idx += num_ctas * 256)
            {
                const int r = idx / inv.hidden;
                const int col = idx - r * inv.hidden;
                float sum = 0.0f;
                for (int slot = 0; slot < inv.top_k; ++slot)
                {
                    const float w = inv.routing_weights_out[static_cast<std::size_t>(r) * inv.top_k + slot];
                    const float p = inv.route_partials[(static_cast<std::size_t>(r) * inv.top_k + slot) * inv.hidden + col];
                    sum = __fadd_rn(sum, __fmul_rn(w, p));
                }
                if (inv.routed_out != nullptr)
                    inv.routed_out[idx] = sum;
                if (inv.shared_intermediate > 0 && inv.shared_output != nullptr)
                    sum = __fadd_rn(sum, __fmul_rn(sh_gate_fac[r], inv.shared_output[idx]));
                inv.combined_out[idx] = sum;
            }
        }
    }
} // namespace

    const void *lookupVerifierHCFFNShardFloatEntry() noexcept
    {
        return reinterpret_cast<const void *>(&cudaGroupedVerifierHCFFNFloatKernel);
    }
} // namespace llaminar2::cuda::grouped_verifier_hc_ffn::detail
