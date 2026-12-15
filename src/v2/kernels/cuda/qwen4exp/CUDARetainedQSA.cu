/**
 * @file CUDARetainedQSA.cu
 * @brief Spill-free cooperative CUDA QSA Pre-Attention and Post-Attention megakernels.
 *
 * Pre-Attention fuses HC prefix + replay/row_params publication + Wq (with direct
 * Q/fa_gate split), Wk, Wv, qsa_key (+ optional ranking-guarded qsa_query) +
 * Q/K RMSNorm + 64-dim partial RoPE + FP16 KV ring append + metadata advance into
 * one cooperative kernel running at 4 CTAs/SM (Q8_0 fast path) or 2 CTAs/SM
 * (all-18-codebook general path) with zero register spills.
 *
 * Post-Attention fuses foldAttentionPrefix (Parts=33 or 8) + commitPartial +
 * sigmoid fa_gate + blockwise Q8 staging + Wo projection into one cooperative
 * kernel running directly after selectedAttentionFP16Tiles.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedQSA.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/common/NativeCounter64.h"
#include "kernels/cuda/moe/CUDARetainedHCPrefix.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedQuantisedSubTile.cuh"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace llaminar2::cuda::qwen4exp
{
namespace
{
    constexpr unsigned kHidden = 2560u;
    constexpr unsigned kLowRank = 320u;
    constexpr unsigned kThreads = 256u;
    constexpr unsigned kMaxKPartitions = 32u;
    constexpr unsigned kMaxOutElems = kMaxCUDARetainedQSAQHeads * 256u; // 6144
    constexpr unsigned kMaxOutBlocks = kMaxCUDARetainedQSAQHeads * 8u;  // 192

    constexpr std::size_t kScratchCodesOffset = 0u;
    constexpr std::size_t kScratchScalesOffset = (kMaxOutElems + 15u) & ~std::size_t(15u);
    constexpr std::size_t kScratchHcDownDoneOffset =
        ((kScratchScalesOffset + kMaxOutBlocks * sizeof(float)) + 15u) & ~std::size_t(15u);
    constexpr std::size_t kScratchTotalBytes =
        ((kScratchHcDownDoneOffset + 32u * sizeof(std::uint32_t)) + 15u) & ~std::size_t(15u);

    /** @brief Phase-exclusive SMEM for QSA Pre-Attention (<= 12,288 B -> 4 CTAs/SM). */
    union CUDARetainedQSAPreShared
    {
        moe::RetainedHCPrefixShared<kHidden> hc;
        struct
        {
            alignas(16) int8_t act_codes[kHidden];           // 2560 B
            alignas(16) float act_scales[kHidden / 32u];     // 320 B
            alignas(16) float partials[kMaxKPartitions][32]; // 4096 B
            alignas(16) float bp_tail[16][32];               // 2048 B
        } proj;                                              // 9024 B (<= sizeof(hc))
        struct
        {
            float warp_sums[32];                             // 128 B
            float s_cos[128];                                // 512 B
            float s_sin[128];                                // 512 B
            float vals[256];                                 // 1024 B
        } post;                                              // 2176 B
    };
    static_assert(sizeof(CUDARetainedQSAPreShared) <= 12288u,
        "CUDARetainedQSAPreShared must fit 4 CTAs/SM inside default 48 KB SMEM");

    /** @brief Phase-exclusive SMEM for QSA Post-Attention (<= 12,288 B -> 4 CTAs/SM). */
    union CUDARetainedQSAPostShared
    {
        struct
        {
            float scales[33];
            float denominator;
            float cached_maximum[33];
            float cached_denominator[33];
            std::uint32_t cached_keys[33];
            std::uint32_t cached_values[33];
        } fold;
        struct
        {
            alignas(16) int8_t act_codes[kMaxOutElems];      // 6144 B
            alignas(16) float act_scales[kMaxOutBlocks];     // 768 B
            alignas(16) float partials[kMaxKPartitions][16]; // 2048 B
        } wo;                                                // 8960 B
        float hadamard[256];                                 // 1024 B (<= sizeof(wo), phase-exclusive after fold)
    };
    static_assert(sizeof(CUDARetainedQSAPostShared) <= 12288u,
        "CUDARetainedQSAPostShared must fit 4 CTAs/SM inside default 48 KB SMEM");

    /** @brief Exact CUDA blockwise Q8 quantization matching quantize_activations_blockwise_kernel. */
    __device__ __forceinline__ void qsaQuantizeBlockwiseWarp32(
        float val, int8_t *dst_codes, float *dst_scale, unsigned lane)
    {
        float abs_val = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            abs_val = fmaxf(abs_val, __shfl_xor_sync(0xffffffffu, abs_val, mask));
        const float scale = (abs_val > 0.0f) ? (abs_val / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;
        if (lane == 0u)
            *dst_scale = scale;
        const float qval = val * inv_scale;
        const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, qval))));
        dst_codes[lane] = static_cast<int8_t>(q);
    }

    constexpr uint8_t kQSADynamicCodebook = 0xFFu;

    /** @brief Complete 32-column Q8_0 / Q6_K / Q5_K / General projection tile, optionally deinterleaving Wq directly into Q + fa_gate. */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void qsaCompleteTile32(
        const CUDARetainedQSAProjection &proj,
        unsigned col_base,
        const int8_t *act_codes,
        const float *act_scales,
        float (*partials)[32],
        float (*bp_tail)[32],
        bool split_q_gate,
        float *dst_q,
        float *dst_gate)
    {
        constexpr bool kGeneral = (CodebookId == kQSADynamicCodebook);
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);

        float total = 0.0f;
#pragma unroll 1
        for (unsigned p_base = 0u; p_base < kb; p_base += kMaxKPartitions)
        {
            const unsigned chunk = min(kMaxKPartitions, kb - p_base);
            if constexpr (!kGeneral)
            {
                const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                if constexpr (CodebookId == 19u)
                {
                    const unsigned col_in_sub = lane >> 1;
                    const unsigned half_part = lane & 1u;
                    const bool use_bp_q8 = (bp_tail != nullptr) && (chunk == 9u || chunk == 10u) &&
                        (bps <= 9u) && (blocks > (p_base + 8u) * bps) && (blocks - (p_base + 8u) * bps <= 16u);
                    if (use_bp_q8 || ((chunk & 3u) == 0u))
                    {
                        const unsigned main_tasks = use_bp_q8 ? 16u : (2u * chunk);
#pragma unroll 1
                        for (unsigned task = warp; task < main_tasks; task += 8u)
                        {
                            const unsigned dp = task >> 1;
                            const unsigned p = p_base + dp;
                            const unsigned st = task & 1u;
                            const unsigned blk_begin = p * bps;
                            const unsigned blk_end = min(blocks, blk_begin + bps);
                            const float sum = subtile_detail::accumulateQ8SubTile16LeanCs(
                                w, w_scales, act_codes, act_scales, col_base + st * 16u, 16u, blk_begin, blk_end, lane);
                            if (half_part == 0u)
                                partials[dp][st * 16u + col_in_sub] = sum;
                        }
                        if (use_bp_q8)
                        {
                            const unsigned tail_b0 = (p_base + 8u) * bps;
                            const unsigned tail_cnt = blocks - tail_b0;
#pragma unroll 1
                            for (unsigned tt = warp; tt < 2u * tail_cnt; tt += 8u)
                            {
                                const unsigned bi = tt >> 1;
                                const unsigned st = tt & 1u;
                                const unsigned b = tail_b0 + bi;
                                const float sum = subtile_detail::accumulateQ8SubTile16LeanCs(
                                    w, w_scales, act_codes, act_scales, col_base + st * 16u, 16u, b, b + 1u, lane);
                                if (half_part == 0u)
                                    bp_tail[bi][st * 16u + col_in_sub] = sum;
                            }
                            __syncthreads();
                            if (warp < (chunk - 8u))
                            {
                                const unsigned off = warp * bps;
                                const unsigned cnt = min(bps, tail_cnt - off);
                                float ps = 0.0f;
                                for (unsigned j = 0u; j < cnt; ++j)
                                    ps = __fadd_rn(ps, bp_tail[off + j][lane]);
                                partials[8u + warp][lane] = ps;
                            }
                        }
                    }
                    else
                    {
                        const unsigned col_in_8 = lane >> 2;
                        const unsigned q_part = lane & 3u;
                        const unsigned total_warp_tasks = 4u * chunk;
#pragma unroll 1
                        for (unsigned task = warp; task < total_warp_tasks; task += 8u)
                        {
                            const unsigned dp = task >> 2;
                            const unsigned p = p_base + dp;
                            const unsigned st = task & 3u;
                            const unsigned blk_begin = p * bps;
                            const unsigned blk_end = min(blocks, blk_begin + bps);
                            const float sum = subtile_detail::accumulateQ8SubTile8Lean(
                                w, w_scales, act_codes, act_scales, col_base + st * 8u, blk_begin, blk_end, lane);
                            if (q_part == 0u)
                                partials[dp][st * 8u + col_in_8] = sum;
                        }
                    }
                }
                else
                {
                    // 1-lane/col vectorized Q6_K / Q5_K (768B/640B coalesced across 32 contiguous
                    // cols/warp, 0 shuffles, 100% active metadata & FP32 publication, 4 CTAs/SM).
                    const unsigned col = col_base + lane;
                    const bool is_q8_indexer = (w.codebook_id == 19u);
#pragma unroll 1
                    for (unsigned dp = warp; dp < chunk; dp += 8u)
                    {
                        const unsigned p = p_base + dp;
                        const unsigned blk_begin = p * bps;
                        const unsigned blk_end = min(blocks, blk_begin + bps);
                        float sum = 0.0f;
                        if (is_q8_indexer)
                        {
                            if (col < n)
                            {
#pragma unroll 1
                                for (unsigned b = blk_begin; b < blk_end; ++b)
                                {
                                    const std::size_t lin = static_cast<std::size_t>(b) * n + col;
                                    const float ws = __half2float(__ushort_as_half(w_scales[lin]));
                                    sum = __fadd_rn(sum, moe::retainedHCQ8Contribution(
                                        w.payload + lin * 32u, act_codes + b * 32u, ws, act_scales[b]));
                                }
                            }
                        }
                        else if constexpr (CodebookId == 8u)
                        {
                            sum = subtile_detail::accumulateQ6KLaneRange(
                                w, act_codes, act_scales, col, blk_begin, blk_end);
                        }
                        else
                        {
                            static_assert(CodebookId == 7u);
                            sum = subtile_detail::accumulateQ5KLaneRange(
                                w, act_codes, act_scales, col, blk_begin, blk_end);
                        }
                        partials[dp][lane] = sum;
                    }
                }
            }
            else
            {
                const unsigned col = col_base + lane;
                const bool valid_col = col < n;
#pragma unroll 1
                for (unsigned dp = warp; dp < chunk; dp += 8u)
                {
                    const unsigned p = p_base + dp;
                    const unsigned blk_begin = p * bps;
                    const unsigned blk_end = min(blocks, blk_begin + bps);
                    float sum = 0.0f;
                    if (valid_col)
                    {
#pragma unroll 1
                        for (unsigned b = blk_begin; b < blk_end; ++b)
                        {
                            sum = __fadd_rn(sum, moe::retainedNativeQuantisedBlockDynamic(
                                w, b, col, act_codes + b * 32u, act_scales[b]));
                        }
                    }
                    partials[dp][lane] = sum;
                }
            }
            __syncthreads();

            if (warp == 0u && (col_base + lane) < n)
            {
#pragma unroll 1
                for (unsigned dp = 0u; dp < chunk; ++dp)
                    total = __fadd_rn(total, partials[dp][lane]);
            }
            __syncthreads();
        }

        if (warp == 0u)
        {
            const unsigned col = col_base + lane;
            if (col < n)
            {
                if (split_q_gate)
                {
                    const unsigned head = col >> 9;
                    const unsigned within = col & 511u;
                    if (within < 256u)
                        dst_q[head * 256u + within] = total;
                    else
                        dst_gate[head * 256u + (within - 256u)] = total;
                }
                else
                {
                    proj.output[col] = total;
                }
            }
        }
    }

    /** @brief Dynamic <=16-column single-wave Wo projection tile (Q8_0/Q6_K/Q5_K fast 2-lanes/col, or general all-19 codebooks). */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void qsaCompleteTileDynamic16(
        const CUDARetainedQSAProjection &proj,
        unsigned col_base,
        unsigned col_count,
        const int8_t *act_codes,
        const float *act_scales,
        float (*partials)[16])
    {
        constexpr bool kGeneral = (CodebookId == kQSADynamicCodebook);
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);

        float total = 0.0f;
#pragma unroll 1
        for (unsigned p_base = 0u; p_base < kb; p_base += kMaxKPartitions)
        {
            const unsigned chunk = min(kMaxKPartitions, kb - p_base);
            if constexpr (!kGeneral)
            {
                if constexpr (CodebookId == 19u)
                {
                    const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                    if (col_count <= 8u)
                    {
                        // 4 threads/col uint2 (8 cols/warp, 256B coalesced .cs + 1-blk prefetch; quad_mask safe for col_count < 8)
                        const unsigned col_in_tile = lane >> 2; // 0..7
                        const unsigned q4 = lane & 3u;          // 0..3
                        const unsigned quad_mask = 0xfu << (col_in_tile << 2);
                        const unsigned col = col_base + col_in_tile;
                        const bool valid_col = (col_in_tile < col_count) && (col < n);
                        const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
                        const auto *a_u2 = reinterpret_cast<const uint2 *>(act_codes);
#pragma unroll 1
                        for (unsigned dp = warp; dp < chunk; dp += 8u)
                        {
                            const unsigned p = p_base + dp;
                            const unsigned blk_begin = p * bps;
                            const unsigned blk_end = min(blocks, blk_begin + bps);
                            float sum = 0.0f;
                            if (valid_col && blk_begin < blk_end)
                            {
                                std::size_t elem = static_cast<std::size_t>(blk_begin) * n + col;
                                uint2 w_cur{};
                                uint16_t sc_cur = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                                             : "=r"(w_cur.x), "=r"(w_cur.y)
                                             : "l"(w_u2 + elem * 4u + q4));
                                if (q4 == 0u)
                                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(sc_cur) : "l"(w_scales + elem));
#else
                                w_cur = w_u2[elem * 4u + q4];
                                if (q4 == 0u) sc_cur = w_scales[elem];
#endif
#pragma unroll 1
                                for (unsigned b = blk_begin; b < blk_end; ++b)
                                {
                                    uint2 w_nxt{};
                                    uint16_t sc_nxt = 0u;
                                    if (b + 1u < blk_end)
                                    {
                                        const std::size_t e_nxt = elem + n;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                                                     : "=r"(w_nxt.x), "=r"(w_nxt.y)
                                                     : "l"(w_u2 + e_nxt * 4u + q4));
                                        if (q4 == 0u)
                                            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(sc_nxt) : "l"(w_scales + e_nxt));
#else
                                        w_nxt = w_u2[e_nxt * 4u + q4];
                                        if (q4 == 0u) sc_nxt = w_scales[e_nxt];
#endif
                                    }
                                    const uint2 av = a_u2[b * 4u + q4];
                                    int32_t d = __dp4a(static_cast<int32_t>(w_cur.y), static_cast<int32_t>(av.y),
                                                       __dp4a(static_cast<int32_t>(w_cur.x), static_cast<int32_t>(av.x), 0));
                                    d += __shfl_xor_sync(quad_mask, d, 1);
                                    d += __shfl_xor_sync(quad_mask, d, 2);
                                    if (q4 == 0u)
                                    {
                                        const float ws = __half2float(__ushort_as_half(sc_cur));
                                        sum = __fadd_rn(sum, device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
                                    }
                                    elem += n;
                                    w_cur = w_nxt;
                                    sc_cur = sc_nxt;
                                }
                            }
                            if (q4 == 0u && col_in_tile < col_count)
                                partials[dp][col_in_tile] = sum;
                        }
                    }
                    else
                    {
                        const unsigned col_in_tile = lane >> 1; // 0..15
                        const unsigned half_part = lane & 1u;   // 0..1
#pragma unroll 1
                        for (unsigned dp = warp; dp < chunk; dp += 8u)
                        {
                            const unsigned p = p_base + dp;
                            const unsigned blk_begin = p * bps;
                            const unsigned blk_end = min(blocks, blk_begin + bps);
                            const float sum = subtile_detail::accumulateQ8SubTile16Pipelined(
                                w, w_scales, act_codes, act_scales, col_base, col_count, blk_begin, blk_end, lane);
                            if (half_part == 0u && col_in_tile < col_count)
                                partials[dp][col_in_tile] = sum;
                        }
                    }
                }
                else
                {
                    const unsigned half_warp = tid >> 4;
                    const unsigned col_in_tile = tid & 15u;
                    const unsigned col = col_base + col_in_tile;
#pragma unroll 1
                    for (unsigned dp = half_warp; dp < chunk; dp += 16u)
                    {
                        const unsigned p = p_base + dp;
                        const unsigned blk_begin = p * bps;
                        const unsigned blk_end = min(blocks, blk_begin + bps);
                        float sum = 0.0f;
                        if (col_in_tile < col_count)
                        {
                            if constexpr (CodebookId == 8u)
                                sum = subtile_detail::accumulateQ6KLaneRange(w, act_codes, act_scales, col, blk_begin, blk_end);
                            else
                            {
                                static_assert(CodebookId == 7u);
                                sum = subtile_detail::accumulateQ5KLaneRange(w, act_codes, act_scales, col, blk_begin, blk_end);
                            }
                        }
                        if (col_in_tile < col_count)
                            partials[dp][col_in_tile] = sum;
                    }
                }
            }
            else
            {
                const unsigned col = col_base + lane;
                const bool valid_col = (lane < col_count) && (col < n);
#pragma unroll 1
                for (unsigned dp = warp; dp < chunk; dp += 8u)
                {
                    const unsigned p = p_base + dp;
                    const unsigned blk_begin = p * bps;
                    const unsigned blk_end = min(blocks, blk_begin + bps);
                    float sum = 0.0f;
                    if (valid_col)
                    {
#pragma unroll 1
                        for (unsigned b = blk_begin; b < blk_end; ++b)
                        {
                            sum = __fadd_rn(sum, moe::retainedNativeQuantisedBlockDynamic(
                                w, b, col, act_codes + b * 32u, act_scales[b]));
                        }
                    }
                    if (lane < col_count)
                        partials[dp][lane] = sum;
                }
            }
            __syncthreads();

            if (tid < col_count && (col_base + tid) < n)
            {
#pragma unroll 1
                for (unsigned dp = 0u; dp < chunk; ++dp)
                    total = __fadd_rn(total, partials[dp][tid]);
            }
            __syncthreads();
        }

        if (tid < col_count && (col_base + tid) < n)
            proj.output[col_base + tid] = total;
    }

    /** @brief Exact 256-dim per-head RMSNorm matching rmsnorm_fp32_kernel. */
    __device__ __forceinline__ float qsaHeadRMSNorm256(
        float val, const float *gamma, float eps, float *warp_sums)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp_id = tid >> 5;
        const unsigned lane_id = tid & 31u;
        float sum_sq = val * val;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1)
            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
        if (lane_id == 0u)
            warp_sums[warp_id] = sum_sq;
        __syncthreads();
        const float total =
            ((warp_sums[0] + warp_sums[1]) + (warp_sums[2] + warp_sums[3])) +
            ((warp_sums[4] + warp_sums[5]) + (warp_sums[6] + warp_sums[7]));
        const float inv_rms = rsqrtf(total / 256.0f + eps);
        return val * inv_rms * gamma[tid];
    }

    /** @brief Resident cooperative CUDA QSA Pre-Attention megakernel (4-CTA/SM for Q8/Q6_K/Q5_K, 2-CTA/SM General). */
    template <uint8_t ProjCodebook>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
    __global__ __launch_bounds__(kThreads, ProjCodebook == kQSADynamicCodebook ? 2 : 3)
#else
    __global__ __launch_bounds__(kThreads, ProjCodebook == kQSADynamicCodebook ? 2 : 4)
#endif
    void cudaRetainedQSAPreAttentionKernel(const __grid_constant__ CUDARetainedQSAPreInvocation inv)
    {
        constexpr bool kGeneral = (ProjCodebook == kQSADynamicCodebook);
        __shared__ CUDARetainedQSAPreShared shared;
        const auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned bid = blockIdx.x;
        const unsigned num_ctas = gridDim.x;

        // Publish pre-append replay & row_parameters[0] before any KV advance.
        // Zero race: publishRetainedHCPrefix concludes with a full grid.sync().
        if (bid == 0u && tid == 0u)
        {
            const int prefix = *inv.d_cached_tokens;
            const int cursor = *inv.d_ring_head;
            const int cap = inv.kv_token_capacity;
            const int pos = inv.position_ids_device[0];
            if (cursor < 0 || cursor >= cap || prefix < 0 || prefix >= cap || pos < prefix)
                asm volatile("trap;");
            const int origin = (cursor >= prefix) ? (cursor - prefix) : (cursor - prefix + cap);
            *inv.replay_out = {prefix, 1, pos - prefix};
            inv.row_params_out[0] = {prefix + 1, cap, pos, 0, origin, cap};
        }

        auto *hc_down_done = reinterpret_cast<std::uint32_t *>(
            static_cast<unsigned char *>(inv.scratch) + kScratchHcDownDoneOffset);
        if (bid == 0u && tid < 32u)
            hc_down_done[tid] = 0u;
        subtile_detail::publishRetainedHCPrefixFast320<false, false, kHidden, true, kGeneral>(
            inv.hc, shared.hc, grid, hc_down_done);

        // =====================================================================
        // Phase 1: Shared blockwise Q8 staging + Wq(split)/Wk/Wv + qsa_key/query
        // =====================================================================
        {
            const float *mixed = inv.hc.mixed;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const int prefix_tokens = inv.replay_out->prefix_tokens;
            const bool run_qsa_query =
                (inv.qsa_query.format != CUDARetainedQSAIndexerFormat::Absent) &&
                (!inv.qsa_query.ranking_only_guard ||
                 prefix_tokens >= llaminar2::qwen4exp::QwenSparseFirstRankingLogicalRow);

            const unsigned total_q_tiles =
                ((static_cast<unsigned>(inv.wq.weights.n) + 31u) >> 5) +
                ((static_cast<unsigned>(inv.wk.weights.n) + 31u) >> 5) +
                ((static_cast<unsigned>(inv.wv.weights.n) + 31u) >> 5) +
                ((inv.qsa_key.format == CUDARetainedQSAIndexerFormat::NativeQuantised)
                    ? ((static_cast<unsigned>(inv.qsa_key.n) + 31u) >> 5) : 0u) +
                ((run_qsa_query && inv.qsa_query.format == CUDARetainedQSAIndexerFormat::NativeQuantised)
                    ? ((static_cast<unsigned>(inv.qsa_query.n) + 31u) >> 5) : 0u);

            if (bid < total_q_tiles)
            {
#pragma unroll 1
                for (unsigned b = warp; b < kHidden / 32u; b += 8u)
                {
                    const float val = mixed[b * 32u + lane];
                    qsaQuantizeBlockwiseWarp32(
                        val, shared.proj.act_codes + b * 32u, shared.proj.act_scales + b, lane);
                }
                __syncthreads();
            }

#pragma unroll 1
            for (unsigned tile = bid; tile < total_q_tiles; tile += num_ctas)
            {
                const unsigned wq_tiles = (static_cast<unsigned>(inv.wq.weights.n) + 31u) >> 5;
                const unsigned wk_tiles = (static_cast<unsigned>(inv.wk.weights.n) + 31u) >> 5;
                const unsigned wv_tiles = (static_cast<unsigned>(inv.wv.weights.n) + 31u) >> 5;
                const unsigned key_q_tiles = (inv.qsa_key.format == CUDARetainedQSAIndexerFormat::NativeQuantised)
                    ? ((static_cast<unsigned>(inv.qsa_key.n) + 31u) >> 5) : 0u;
                const CUDARetainedQSAProjection *proj = nullptr;
                unsigned col_base = 0u;
                bool split_q = false;
                if (tile < wq_tiles)
                {
                    proj = &inv.wq;
                    col_base = tile << 5;
                    split_q = true;
                }
                else if (tile < wq_tiles + wk_tiles)
                {
                    proj = &inv.wk;
                    col_base = (tile - wq_tiles) << 5;
                }
                else if (tile < wq_tiles + wk_tiles + wv_tiles)
                {
                    proj = &inv.wv;
                    col_base = (tile - wq_tiles - wk_tiles) << 5;
                }
                else if (tile < wq_tiles + wk_tiles + wv_tiles + key_q_tiles)
                {
                    proj = &inv.qsa_key.quantised;
                    col_base = (tile - wq_tiles - wk_tiles - wv_tiles) << 5;
                }
                else
                {
                    proj = &inv.qsa_query.quantised;
                    col_base = (tile - wq_tiles - wk_tiles - wv_tiles - key_q_tiles) << 5;
                }
                qsaCompleteTile32<ProjCodebook>(
                    *proj, col_base, shared.proj.act_codes, shared.proj.act_scales,
                    shared.proj.partials, shared.proj.bp_tail, split_q, inv.Q, inv.fa_gate);
            }

            // Schedule floating BF16/FP16/FP32 indexer rows onto IDLE tail CTAs first so all
            // 384 indexer rows execute 100% in parallel with Wq/Wk/Wv (zero serialization!).
            const unsigned key_f_rows = (inv.qsa_key.format == CUDARetainedQSAIndexerFormat::FP32 ||
                                         inv.qsa_key.format == CUDARetainedQSAIndexerFormat::FP16 ||
                                         inv.qsa_key.format == CUDARetainedQSAIndexerFormat::BF16)
                ? static_cast<unsigned>(inv.qsa_key.n) : 0u;
            const unsigned qry_f_rows = (run_qsa_query &&
                                         (inv.qsa_query.format == CUDARetainedQSAIndexerFormat::FP32 ||
                                          inv.qsa_query.format == CUDARetainedQSAIndexerFormat::FP16 ||
                                          inv.qsa_query.format == CUDARetainedQSAIndexerFormat::BF16))
                ? static_cast<unsigned>(inv.qsa_query.n) : 0u;
            const unsigned total_f_rows = key_f_rows + qry_f_rows;
            if (total_f_rows > 0u)
            {
                const unsigned total_q_tiles_f =
                    ((static_cast<unsigned>(inv.wq.weights.n) + 31u) >> 5) +
                    ((static_cast<unsigned>(inv.wk.weights.n) + 31u) >> 5) +
                    ((static_cast<unsigned>(inv.wv.weights.n) + 31u) >> 5) +
                    ((inv.qsa_key.format == CUDARetainedQSAIndexerFormat::NativeQuantised)
                        ? ((static_cast<unsigned>(inv.qsa_key.n) + 31u) >> 5) : 0u) +
                    ((run_qsa_query && inv.qsa_query.format == CUDARetainedQSAIndexerFormat::NativeQuantised)
                        ? ((static_cast<unsigned>(inv.qsa_query.n) + 31u) >> 5) : 0u);
                const unsigned tail_shift = total_q_tiles_f % num_ctas;
                const unsigned shifted_bid = (bid + num_ctas - tail_shift) % num_ctas;
                const unsigned tail_ctas = (tail_shift > 0u) ? (num_ctas - tail_shift) : num_ctas;
                const bool tail_only = (tail_shift > 0u) && (tail_ctas * 8u >= total_f_rows);
                if (!tail_only || shifted_bid < tail_ctas)
                {
                    // Roofline 1-warp/col streaming float4 x uint2 BF16/FP16/FP32 Indexer Key & Query (0-ULP!).
                    const unsigned pool_ctas = tail_only ? tail_ctas : num_ctas;
                    const unsigned g_warp = warp * pool_ctas + shifted_bid;
                    const unsigned total_warps = pool_ctas * 8u;
                    constexpr unsigned k_vec4 = kHidden >> 2;
                    const float4 *xp = reinterpret_cast<const float4 *>(mixed);
#pragma unroll 1
                    for (unsigned r = g_warp; r < total_f_rows; r += total_warps)
                    {
                        const bool is_key = r < key_f_rows;
                        const void *fw = is_key ? inv.qsa_key.floating_weights : inv.qsa_query.floating_weights;
                        const auto fmt = is_key ? inv.qsa_key.format : inv.qsa_query.format;
                        const unsigned row_idx = is_key ? r : (r - key_f_rows);
                        float *fout = is_key ? inv.qsa_key.floating_output : inv.qsa_query.floating_output;
                        const std::size_t w_off = static_cast<std::size_t>(row_idx) * kHidden;
                        float s = 0.0f;
#pragma unroll 1
                        for (unsigned kv = lane; kv < k_vec4; kv += 32u)
                        {
                            float4 wf;
                            if (fmt == CUDARetainedQSAIndexerFormat::BF16)
                            {
                                uint2 w2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                                             : "=r"(w2.x), "=r"(w2.y)
                                             : "l"(reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(fw) + w_off) + kv));
#else
                                w2 = reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(fw) + w_off)[kv];
#endif
                                wf = make_float4(
                                    __uint_as_float((w2.x & 0xffffu) << 16), __uint_as_float(w2.x & 0xffff0000u),
                                    __uint_as_float((w2.y & 0xffffu) << 16), __uint_as_float(w2.y & 0xffff0000u));
                            }
                            else if (fmt == CUDARetainedQSAIndexerFormat::FP16)
                            {
                                uint2 w2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                                             : "=r"(w2.x), "=r"(w2.y)
                                             : "l"(reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(fw) + w_off) + kv));
#else
                                w2 = reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(fw) + w_off)[kv];
#endif
                                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.x));
                                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.y));
                                wf = make_float4(f0.x, f0.y, f1.x, f1.y);
                            }
                            else
                            {
                                wf = reinterpret_cast<const float4 *>(static_cast<const float *>(fw) + w_off)[kv];
                            }
                            const float4 xf = xp[kv];
                            s = fmaf(xf.x, wf.x, s);
                            s = fmaf(xf.y, wf.y, s);
                            s = fmaf(xf.z, wf.z, s);
                            s = fmaf(xf.w, wf.w, s);
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            s += __shfl_xor_sync(0xffffffffu, s, off);
                        if (lane == 0u)
                            fout[row_idx] = s;
                    }
                }
            }
        }

        grid.sync();

        // =====================================================================
        // Phase 2: Per-head Q/K RMSNorm + 64-dim partial RoPE + FP16 KV append
        //          + canonical device ring_head/cached_tokens advance
        // =====================================================================
        const int prefix_tokens = inv.replay_out->prefix_tokens;
        const int pos = inv.position_ids_device[0];
        const int cap = inv.kv_token_capacity;
        const int old_head = (inv.row_params_out[0].ring_row_origin + prefix_tokens) % cap;
        const unsigned n_q = static_cast<unsigned>(inv.local_q_heads);
        const unsigned n_kv = static_cast<unsigned>(inv.local_kv_heads);
        const unsigned total_heads = n_q + n_kv;
        const unsigned rotary_dim = static_cast<unsigned>(inv.rotary_dim);
        const unsigned half_rotary = rotary_dim >> 1;

        if (bid == 0u && tid == 0u)
        {
            *inv.d_ring_head = (old_head + 1) % cap;
            const int next_count = prefix_tokens + 1;
            *inv.d_cached_tokens = (next_count > cap) ? cap : next_count;
        }

        // Precompute sin/cos once per participating CTA (all heads share the same pos).
        if (bid < total_heads)
        {
            if (tid < half_rotary)
            {
                const float exponent = (2.0f * static_cast<float>(tid)) / static_cast<float>(rotary_dim);
                const float inv_freq = expf(inv.rope_neg_log_theta * exponent);
                __sincosf(static_cast<float>(pos) * inv_freq,
                          &shared.post.s_sin[tid], &shared.post.s_cos[tid]);
            }
            __syncthreads();
        }

#pragma unroll 1
        for (unsigned h = bid; h < total_heads; h += num_ctas)
        {
            if (h < n_q)
            {
                float *q_head = inv.Q + static_cast<std::size_t>(h) * 256u;
                float val = q_head[tid];
                if (inv.q_norm_gamma)
                    val = qsaHeadRMSNorm256(val, inv.q_norm_gamma, inv.qk_norm_eps, shared.post.warp_sums);
                shared.post.vals[tid] = val;
                __syncthreads();
                float out = val;
                if (tid < half_rotary)
                    out = shared.post.vals[tid] * shared.post.s_cos[tid] -
                          shared.post.vals[tid + half_rotary] * shared.post.s_sin[tid];
                else if (tid < rotary_dim)
                {
                    const unsigned p = tid - half_rotary;
                    out = shared.post.vals[p] * shared.post.s_sin[p] +
                          shared.post.vals[tid] * shared.post.s_cos[p];
                }
                q_head[tid] = out;
                __syncthreads();
            }
            else
            {
                const unsigned kv_h = h - n_q;
                float *k_head = inv.wk.output + static_cast<std::size_t>(kv_h) * 256u;
                const float *v_head = inv.wv.output + static_cast<std::size_t>(kv_h) * 256u;
                float kval = k_head[tid];
                const float vval = v_head[tid];
                if (inv.k_norm_gamma)
                    kval = qsaHeadRMSNorm256(kval, inv.k_norm_gamma, inv.qk_norm_eps, shared.post.warp_sums);
                if (!inv.skip_k_rope)
                {
                    shared.post.vals[tid] = kval;
                    __syncthreads();
                    if (tid < half_rotary)
                        kval = shared.post.vals[tid] * shared.post.s_cos[tid] -
                               shared.post.vals[tid + half_rotary] * shared.post.s_sin[tid];
                    else if (tid < rotary_dim)
                    {
                        const unsigned p = tid - half_rotary;
                        kval = shared.post.vals[p] * shared.post.s_sin[p] +
                               shared.post.vals[tid] * shared.post.s_cos[p];
                    }
                    __syncthreads();
                }
                k_head[tid] = kval;
                const std::size_t byte_off =
                    static_cast<std::size_t>(old_head) * inv.kv_token_stride_bytes +
                    static_cast<std::size_t>(kv_h) * inv.kv_head_stride_bytes;
                if (inv.kv_is_q8_1)
                {
#pragma unroll 1
                    for (int is_v = 0; is_v < 2; ++is_v)
                    {
                        const float kv_val = is_v ? vval : kval;
                        const auto basis = is_v ? inv.kv_v_hadamard_basis : inv.kv_k_hadamard_basis;
                        const int rdim = is_v ? 0 : inv.rotary_dim;
                        const float rot = llaminar2::kv_hadamard::applyForwardHadamardBlockCoop(
                            kv_val, shared.post.vals, static_cast<int>(tid), 256, basis, rdim);
                        auto *dst = reinterpret_cast<Q8_1Block *>(
                            static_cast<unsigned char *>(is_v ? inv.kv_values_data : inv.kv_keys_data) + byte_off);
                        llaminar2::kv_hadamard::quantizeWarp32ToQ81Block(
                            rot, dst + (tid >> 5), static_cast<int>(tid & 31u));
                    }
                }
                else
                {
                    reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_keys_data) + byte_off)[tid] =
                        __float2half_rn(kval);
                    reinterpret_cast<__half *>(static_cast<unsigned char *>(inv.kv_values_data) + byte_off)[tid] =
                        __float2half_rn(vval);
                }
            }
        }
    }

    /** @brief Fatal device validation matching QwenSparseGPU.cuh::require. */
    __device__ __forceinline__ void qsaRequire(bool cond)
    {
        if (!cond)
            asm volatile("trap;");
    }

    /** @brief Authenticate causal QSA replay without host readback. */
    __device__ __forceinline__ llaminar2::qwen4exp::QwenSparseReplay qsaLoadReplay(
        const llaminar2::qwen4exp::QwenSparseReplay *state, int rows, int tokens)
    {
        const auto r = *state;
        qsaRequire(r.prefix_tokens >= 0 && r.live_rows >= 0 && r.live_rows <= rows &&
                   static_cast<long long>(r.prefix_tokens) + r.live_rows <= tokens &&
                   r.position_origin >= 0 &&
                   static_cast<long long>(r.position_origin) + r.prefix_tokens + r.live_rows <= 0x7fffffff);
        return r;
    }

    /** @brief Exact CUDA foldAttentionPrefix matching QwenSparseGPU.cuh::foldAttentionPrefix. */
    template <int StorageParts>
    __device__ __forceinline__ float2 qsaFoldAttentionPrefixCUDA(
        const llaminar2::qwen4exp::QwenSparseAttention &p,
        const llaminar2::qwen4exp::QwenSparseAttentionPartial *parts,
        int fold_parts,
        CUDARetainedQSAPostShared &shared,
        int head,
        unsigned tid)
    {
        if constexpr (StorageParts == 33)
        {
            if (tid < static_cast<unsigned>(fold_parts))
            {
                shared.fold.cached_maximum[tid] = parts[tid].maximum;
                shared.fold.cached_denominator[tid] = parts[tid].denominator;
                if (p.observations)
                {
                    shared.fold.cached_keys[tid] = parts[tid].key_elements;
                    shared.fold.cached_values[tid] = parts[tid].value_elements;
                }
            }
            __syncthreads();
            if (tid < 32u)
            {
                float maximum = -INFINITY;
#pragma unroll 1
                for (int part = 0; part < fold_parts; ++part)
                    maximum = fmaxf(maximum, shared.fold.cached_maximum[part]);
                float localDenominator = 0.0f, localScale = 0.0f;
                if (tid < static_cast<unsigned>(fold_parts))
                {
                    localDenominator = shared.fold.cached_denominator[tid];
                    localScale = (localDenominator == 0.0f) ? 0.0f : expf(shared.fold.cached_maximum[tid] - maximum);
                    shared.fold.scales[tid] = localScale;
                }
                float sum = 0.0f;
                const int subgroup_parts = (fold_parts < 32) ? fold_parts : 32;
#pragma unroll 1
                for (int part = 0; part < subgroup_parts; ++part)
                {
                    const float pd = __shfl_sync(0xffffffffu, localDenominator, part, 32);
                    const float ps = __shfl_sync(0xffffffffu, localScale, part, 32);
                    sum = fmaf(pd, ps, sum);
                }
                if (fold_parts == 33)
                {
                    const float pd = shared.fold.cached_denominator[32];
                    const float ps = (pd == 0.0f) ? 0.0f : expf(shared.fold.cached_maximum[32] - maximum);
                    sum = fmaf(pd, ps, sum);
                    if (tid == 0u)
                        shared.fold.scales[32] = ps;
                }
                if (tid == 0u)
                {
                    qsaRequire(isfinite(sum) && sum > 0.0f);
                    shared.fold.denominator = sum;
                }
            }
        }
        if (tid == 0u)
        {
            if constexpr (StorageParts == 8)
            {
                float maximum = -INFINITY;
#pragma unroll 1
                for (int part = 0; part < fold_parts; ++part)
                    maximum = fmaxf(maximum, parts[part].maximum);
                float sum = 0.0f;
#pragma unroll 1
                for (int part = 0; part < fold_parts; ++part)
                {
                    const float pd = parts[part].denominator;
                    const float pm = parts[part].maximum;
                    shared.fold.scales[part] = (pd == 0.0f) ? 0.0f : expf(pm - maximum);
                    sum = fmaf(pd, shared.fold.scales[part], sum);
                }
                qsaRequire(isfinite(sum) && sum > 0.0f);
                shared.fold.denominator = sum;
            }
            if (p.observations)
            {
                llaminar2::qwen4exp::QwenSparseAttentionObservation obs{};
#pragma unroll 1
                for (int part = 0; part < fold_parts; ++part)
                {
                    obs.key_elements += (StorageParts == 33) ? shared.fold.cached_keys[part] : parts[part].key_elements;
                    obs.value_elements += (StorageParts == 33) ? shared.fold.cached_values[part] : parts[part].value_elements;
                }
                obs.selected_tokens = p.selected_count[0];
                p.observations[head] = obs;
            }
        }
        __syncthreads();
        float result = 0.0f;
        int part = 0;
#pragma unroll 1
        for (; part + 3 < fold_parts; part += 4)
        {
            const float pd0 = (StorageParts == 33) ? shared.fold.cached_denominator[part + 0] : __ldg(&parts[part + 0].denominator);
            const float pd1 = (StorageParts == 33) ? shared.fold.cached_denominator[part + 1] : __ldg(&parts[part + 1].denominator);
            const float pd2 = (StorageParts == 33) ? shared.fold.cached_denominator[part + 2] : __ldg(&parts[part + 2].denominator);
            const float pd3 = (StorageParts == 33) ? shared.fold.cached_denominator[part + 3] : __ldg(&parts[part + 3].denominator);
            const float w0 = (pd0 == 0.0f) ? 0.0f : __ldg(&parts[part + 0].weighted[tid]);
            const float w1 = (pd1 == 0.0f) ? 0.0f : __ldg(&parts[part + 1].weighted[tid]);
            const float w2 = (pd2 == 0.0f) ? 0.0f : __ldg(&parts[part + 2].weighted[tid]);
            const float w3 = (pd3 == 0.0f) ? 0.0f : __ldg(&parts[part + 3].weighted[tid]);
            const float s0 = shared.fold.scales[part + 0];
            const float s1 = shared.fold.scales[part + 1];
            const float s2 = shared.fold.scales[part + 2];
            const float s3 = shared.fold.scales[part + 3];
            result = fmaf(w0, s0, result);
            result = fmaf(w1, s1, result);
            result = fmaf(w2, s2, result);
            result = fmaf(w3, s3, result);
        }
#pragma unroll 1
        for (; part < fold_parts; ++part)
        {
            const float pd = (StorageParts == 33) ? shared.fold.cached_denominator[part] : __ldg(&parts[part].denominator);
            const float weighted = (pd == 0.0f) ? 0.0f : __ldg(&parts[part].weighted[tid]);
            result = fmaf(weighted, shared.fold.scales[part], result);
        }
        if (fold_parts < StorageParts)
            result = fmaf(0.0f, 0.0f, result);
        if (fold_parts + 1 < StorageParts)
            result = fmaf(0.0f, 0.0f, result);
        return make_float2(result, shared.fold.denominator);
    }

    /** @brief Resident cooperative CUDA QSA Post-Attention megakernel (fold + commit + gate + Wo). */
    template <int Parts, uint8_t WoCodebook>
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 800 || __CUDA_ARCH__ == 900)
    __global__ __launch_bounds__(kThreads, WoCodebook == kQSADynamicCodebook ? 2 : 3)
#else
    __global__ __launch_bounds__(kThreads, WoCodebook == kQSADynamicCodebook ? 2 : 4)
#endif
    void cudaRetainedQSAPostAttentionKernel(const __grid_constant__ CUDARetainedQSAPostInvocation inv)
    {
        static_assert(Parts == 8 || Parts == 33, "Closed CUDA FP16 QSA partition program");
        __shared__ CUDARetainedQSAPostShared shared;
        const auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned bid = blockIdx.x;
        const unsigned num_ctas = gridDim.x;
        const unsigned n_q = static_cast<unsigned>(inv.attention.query_heads);

        auto *scratch_bytes = static_cast<unsigned char *>(inv.scratch);
        auto *wo_codes_global = reinterpret_cast<int8_t *>(scratch_bytes + kScratchCodesOffset);
        auto *wo_scales_global = reinterpret_cast<float *>(scratch_bytes + kScratchScalesOffset);

        // =====================================================================
        // Phase 0: Per-head foldAttentionPrefix + sigmoid gate + Q8 staging,
        //          overlapped with commitPartial on CTA n_q % num_ctas.
        // =====================================================================
        const auto r = qsaLoadReplay(
            inv.attention.replay, inv.attention.row_capacity, inv.attention.token_capacity);
        const int live_rows = r.live_rows;

        const bool spread_heads = (num_ctas >= n_q * 13u);
        const unsigned h_start = spread_heads ? (((bid % 13u) == 0u) ? (bid / 13u) : n_q) : bid;
        const unsigned h_step = spread_heads ? n_q : num_ctas;
#pragma unroll 1
        for (unsigned head = h_start; head < n_q; head += h_step)
        {
            if (live_rows <= 0)
            {
                if (tid == 0u && inv.attention.observations)
                    inv.attention.observations[head] = {};
                continue;
            }
            const auto *parts = inv.attention.gpu_partials + static_cast<std::size_t>(head) * Parts;
            int fold_parts = 8;
            if constexpr (Parts == 33)
            {
                const int selected = inv.attention.selected_count[0];
                qsaRequire(selected > 0 && selected <= llaminar2::qwen4exp::QwenSparseSelected);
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
            const float2 folded = qsaFoldAttentionPrefixCUDA<Parts>(
                inv.attention, parts, fold_parts, shared, static_cast<int>(head), tid);

            float result = folded.x / folded.y;
            if (inv.attention.kv.values.codec == TensorType::Q8_1 &&
                inv.attention.kv.values.q81_hadamard_basis != llaminar2::kv_hadamard::KVHadamardBasis::None)
            {
                __syncthreads();
                result = llaminar2::kv_hadamard::applyInverseHadamardBlockCoop(
                    result, shared.hadamard, static_cast<int>(tid), 256,
                    inv.attention.kv.values.q81_hadamard_basis, 0);
            }
            const unsigned elem = head * 256u + tid;
            const float sig = 1.0f / (1.0f + expf(-inv.fa_gate[elem]));
            result = sig * result;
            inv.attention.output[elem] = result;

            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            qsaQuantizeBlockwiseWarp32(
                result, wo_codes_global + (head * 256u + warp * 32u),
                wo_scales_global + (head * 8u + warp), lane);
            __syncthreads();
        }

        if (inv.has_commit && bid == (n_q % num_ctas))
        {
            const auto &cp = inv.commit;
            const auto cr = qsaLoadReplay(
                cp.replay, cp.acceptance.candidates().rowsPerRequest(),
                cp.transaction_prior ? cp.token_capacity : 0x7fffffff);
            qsaRequire(!cp.transaction_prior ||
                       cp.transaction_prior->row_capacity == cp.acceptance.candidates().rowsPerRequest());
            const int accepted = cp.acceptance.resolveNative(0);
            qsaRequire(accepted >= 0 && accepted <= cr.live_rows);
            const bool active = !(cr.live_rows == 0 || (accepted == 0 && !cp.transaction_prior));
            const int total = cr.prefix_tokens + accepted;
            const int begin = (total / 4) * 4;
            const int rem = total % 4;
            float values[3];
            if (active && tid < 128u)
            {
                for (int member = 0; member < rem; ++member)
                {
                    const int token = begin + member;
                    values[member] = token < cr.prefix_tokens
                        ? cp.prior_partial[static_cast<std::size_t>(token - (cr.prefix_tokens / 4) * 4) * 128u + tid]
                        : cp.raw_keys[static_cast<std::size_t>(token - cr.prefix_tokens) * 128u + tid];
                }
            }
            __syncthreads();
            if (active && tid < 128u)
            {
                for (int member = 0; member < rem; ++member)
                    cp.partial_keys[static_cast<std::size_t>(member) * 128u + tid] = values[member];
                if (tid == 0u && cp.work_counters.bound())
                    qsaRequire(::llaminar2::addNativeCounter64(
                        cp.work_counters.metric(llaminar2::qwen4exp::QwenSparseWorkCounter::AcceptedPayload),
                        static_cast<std::uint64_t>(rem) * 128u * sizeof(float)));
            }
        }

        grid.sync();

        // =====================================================================
        // Phase 1: Full-warp coalesced 16-col Wo projection (100% lane efficiency!)
        // =====================================================================
        const unsigned wo_n = static_cast<unsigned>(inv.wo.weights.n);
        unsigned cols_per_cta = min(16u, max(1u, (wo_n + num_ctas - 1u) / num_ctas));
        // For Q6_K/Q5_K with kb <= 16, 16-col tiles run all 16 half-warp lanes at 100%
        // occupancy (384B = 3 exact cache lines/half-warp) with 2x less SMEM-copy traffic.
        if constexpr (WoCodebook == 8u || WoCodebook == 7u)
        {
            if (cols_per_cta < 16u && wo_n >= 16u && (wo_n & 15u) == 0u && inv.wo.k_partitions <= 16)
                cols_per_cta = 16u;
        }
        const unsigned wo_tiles = (wo_n + cols_per_cta - 1u) / cols_per_cta;
        if (bid >= wo_tiles)
            return;

        const unsigned wo_k = n_q * 256u;
        const unsigned wo_blocks = wo_k >> 5;
        const auto *src_v4 = reinterpret_cast<const int4 *>(wo_codes_global);
        auto *dst_v4 = reinterpret_cast<int4 *>(shared.wo.act_codes);
        for (unsigned v = tid; v < (wo_k >> 4); v += kThreads)
            dst_v4[v] = src_v4[v];
        if (tid < wo_blocks)
            shared.wo.act_scales[tid] = wo_scales_global[tid];
        __syncthreads();

#pragma unroll 1
        for (unsigned tile = bid; tile < wo_tiles; tile += num_ctas)
        {
            const unsigned col_base = tile * cols_per_cta;
            const unsigned col_count = min(cols_per_cta, wo_n - col_base);
            qsaCompleteTileDynamic16<WoCodebook>(
                inv.wo, col_base, col_count, shared.wo.act_codes, shared.wo.act_scales, shared.wo.partials);
        }
    }

    bool supportedCUDANativeCodebook(std::uint8_t cb) noexcept
    {
        switch (cb)
        {
        case 0u: case 4u: case 5u: case 6u: case 7u: case 8u: case 9u: case 10u:
        case 11u: case 12u: case 13u: case 14u: case 15u: case 16u: case 17u: case 19u:
        case kNativeQuantisedIQ4XSSourceScaleCodebook:
        case kNativeQuantisedMXFP4Codebook:
        case kNativeQuantisedQ2_0Codebook:
            return true;
        default:
            return false;
        }
    }

    bool validProj(const CUDARetainedQSAProjection &p, int expected_n, int expected_k, bool require_output) noexcept
    {
        return (!require_output || p.output != nullptr) &&
               p.weights.valid() && p.weights.n == expected_n && p.weights.k == expected_k &&
               p.weights.blocks_per_row == static_cast<unsigned>(expected_k / 32) &&
               p.weights.source_identity_present &&
               supportedCUDANativeCodebook(p.weights.codebook_id) &&
               p.k_partitions > 0 && p.k_partitions <= static_cast<int>(p.weights.blocks_per_row) &&
               p.blocks_per_partition > 0 &&
               (p.ordered_kpar || p.k_partitions == 1);
    }

    bool isQ8Proj(const CUDARetainedQSAProjection &p) noexcept
    {
        return p.weights.codebook_id == 19u && !p.weights.mins && !p.weights.emins;
    }

    bool validIndexerProj(const CUDARetainedQSAIndexerProj &p, int expected_n, bool optional) noexcept
    {
        if (p.format == CUDARetainedQSAIndexerFormat::Absent)
            return optional;
        if (p.n != expected_n)
            return false;
        if (p.format == CUDARetainedQSAIndexerFormat::NativeQuantised)
            return validProj(p.quantised, expected_n, static_cast<int>(kHidden), true);
        return p.floating_weights != nullptr && p.floating_output != nullptr;
    }

    bool isQ8OrFloatingIndexer(const CUDARetainedQSAIndexerProj &p) noexcept
    {
        return p.format != CUDARetainedQSAIndexerFormat::NativeQuantised || isQ8Proj(p.quantised);
    }
} // namespace

std::size_t retainedCUDAQSAScratchBytes() noexcept
{
    return kScratchTotalBytes;
}

CUDARetainedQSAPreAdmission prepareCUDARetainedQSAPreAttention(
    DeviceId device,
    const CUDARetainedQSAPreInvocation &invocation,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda())
        throw std::invalid_argument("CUDARetainedQSAPreAttention requires a CUDA device");
    const auto &hc = invocation.hc;
    constexpr int hc_packets = (4 * static_cast<int>(kHidden)) / 32;
    if (hc.norm.hidden != kHidden || !hc.norm.gain || !hc.norm.output ||
        !hc.mixed || !hc.raw_down || !hc.norm_codes || !hc.norm_scales ||
        !hc.down.valid() || !hc.up.weights.valid() ||
        !supportedCUDANativeCodebook(hc.down.codebook_id) ||
        !supportedCUDANativeCodebook(hc.up.weights.codebook_id) ||
        hc.down.n != static_cast<int>(kLowRank) || hc.down.k != static_cast<int>(4u * kHidden) ||
        hc.up.weights.n != static_cast<int>(4u * kHidden) || hc.up.weights.k != static_cast<int>(kLowRank) ||
        hc.down_partitions.count <= 0 || hc.down_partitions.count > hc_packets ||
        hc.down_partitions.blocks_per_partition != (hc_packets + hc.down_partitions.count - 1) / hc.down_partitions.count ||
        (hc.down_fold == moe::HCDownFold::Direct ? hc.down_partitions.count != 1 :
            hc.down_fold != moe::HCDownFold::OrderedPartitions || !hc.down_partials))
    {
        throw std::invalid_argument("CUDARetainedQSAPreAttention received invalid HC prefix operands");
    }
    if (invocation.local_q_heads < 1 ||
        static_cast<unsigned>(invocation.local_q_heads) > kMaxCUDARetainedQSAQHeads ||
        invocation.local_kv_heads < 1 ||
        static_cast<unsigned>(invocation.local_kv_heads) > kMaxCUDARetainedQSAKVHeads ||
        invocation.rotary_dim <= 0 || invocation.rotary_dim > 256 || (invocation.rotary_dim & 1) != 0 ||
        !invocation.Q || !invocation.fa_gate ||
        !invocation.position_ids_device || !invocation.d_ring_head || !invocation.d_cached_tokens ||
        invocation.kv_token_capacity <= 0 ||
        !invocation.kv_keys_data || !invocation.kv_values_data ||
        invocation.kv_token_stride_bytes == 0 || invocation.kv_head_stride_bytes == 0 ||
        !invocation.replay_out || !invocation.row_params_out ||
        !invocation.scratch || invocation.scratch_bytes < retainedCUDAQSAScratchBytes() ||
        (reinterpret_cast<std::uintptr_t>(invocation.scratch) & 15u) != 0u)
    {
        throw std::invalid_argument("CUDARetainedQSAPreAttention received invalid QSA geometry or pointers");
    }
    if (!validProj(invocation.wq, invocation.local_q_heads * 512, static_cast<int>(kHidden), false) ||
        !validProj(invocation.wk, invocation.local_kv_heads * 256, static_cast<int>(kHidden), true) ||
        !validProj(invocation.wv, invocation.local_kv_heads * 256, static_cast<int>(kHidden), true) ||
        !validIndexerProj(invocation.qsa_key, 128, false) ||
        !validIndexerProj(invocation.qsa_query, 512, true))
    {
        throw std::invalid_argument("CUDARetainedQSAPreAttention received invalid projection descriptors");
    }

    const bool hc_q8 =
        hc.down.codebook_id == 19u && !hc.down.mins && !hc.down.emins &&
        hc.up.weights.codebook_id == 19u && !hc.up.weights.mins && !hc.up.weights.emins;
    const auto indexer_matches = [](const CUDARetainedQSAIndexerProj &p, uint8_t target_cb) noexcept {
        return p.format != CUDARetainedQSAIndexerFormat::NativeQuantised ||
               isQ8Proj(p.quantised) ||
               p.quantised.weights.codebook_id == target_cb;
    };
    const bool all_q8 =
        hc_q8 && isQ8Proj(invocation.wq) && isQ8Proj(invocation.wk) && isQ8Proj(invocation.wv) &&
        isQ8OrFloatingIndexer(invocation.qsa_key) && isQ8OrFloatingIndexer(invocation.qsa_query);
    const bool all_q6 =
        hc_q8 &&
        invocation.wq.weights.codebook_id == 8u &&
        invocation.wk.weights.codebook_id == 8u &&
        invocation.wv.weights.codebook_id == 8u &&
        indexer_matches(invocation.qsa_key, 8u) &&
        indexer_matches(invocation.qsa_query, 8u);
    const bool all_q5 =
        hc_q8 &&
        invocation.wq.weights.codebook_id == 7u &&
        invocation.wk.weights.codebook_id == 7u &&
        invocation.wv.weights.codebook_id == 7u &&
        indexer_matches(invocation.qsa_key, 7u) &&
        indexer_matches(invocation.qsa_query, 7u);

    const bool is_compat = !all_q8 && !all_q6 && !all_q5;
    if (is_compat)
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDARetainedQSAPre",
            device.toString(),
            "hc=(" + std::to_string(int(hc.down.codebook_id)) + "," +
                std::to_string(int(hc.up.weights.codebook_id)) + ") wq=" +
                std::to_string(int(invocation.wq.weights.codebook_id)) + " wk=" +
                std::to_string(int(invocation.wk.weights.codebook_id)) + " wv=" +
                std::to_string(int(invocation.wv.weights.codebook_id)));
    }
    const void *fn = all_q8
        ? reinterpret_cast<const void *>(&cudaRetainedQSAPreAttentionKernel<19u>)
        : all_q6
            ? reinterpret_cast<const void *>(&cudaRetainedQSAPreAttentionKernel<8u>)
            : all_q5
                ? reinterpret_cast<const void *>(&cudaRetainedQSAPreAttentionKernel<7u>)
                : reinterpret_cast<const void *>(&cudaRetainedQSAPreAttentionKernel<kQSADynamicCodebook>);
    const auto &hw = cudaHardwareMetadata().at(device.ordinal);
    const unsigned sms = static_cast<unsigned>(std::max(1, hw.sm_count));
    const unsigned reserve = (sms > 16u) ? 2u : 0u;
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(reserve);

    auto native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, fn, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (native.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDARetainedQSAPreAttention must be zero-spill (localSizeBytes == 0)");
    const unsigned grid = native.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDARetainedQSAPreAttention requires at least 4 resident CTAs");
    return CUDARetainedQSAPreAdmission{invocation, native, grid};
}

void launchCUDARetainedQSAPreAttention(
    const CUDARetainedQSAPreAdmission &admission,
    void *stream,
    std::uint64_t workspace_generation)
{
    auto inv = admission.invocation;
    void *args[] = {&inv};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, args, admission.grid, static_cast<cudaStream_t>(stream), workspace_generation);
}

CUDARetainedQSAPostAdmission prepareCUDARetainedQSAPostAttention(
    DeviceId device,
    const CUDARetainedQSAPostInvocation &invocation,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda())
        throw std::invalid_argument("CUDARetainedQSAPostAttention requires a CUDA device");
    const auto &a = invocation.attention;
    const bool valid_arith =
        (a.arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals ||
         a.arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33 ||
         (a.arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::FixedFP32 &&
          a.kv.keys.codec == TensorType::Q8_1 && a.kv.values.codec == TensorType::Q8_1));
    if (a.row_capacity != 1 || a.query_heads < 1 ||
        static_cast<unsigned>(a.query_heads) > kMaxCUDARetainedQSAQHeads ||
        !valid_arith ||
        !a.replay || !a.selected_count || !a.gpu_partials || !a.output ||
        !invocation.fa_gate ||
        !validProj(invocation.wo, static_cast<int>(kHidden), a.query_heads * 256, true) ||
        !invocation.scratch || invocation.scratch_bytes < retainedCUDAQSAScratchBytes() ||
        (reinterpret_cast<std::uintptr_t>(invocation.scratch) & 15u) != 0u)
    {
        throw std::invalid_argument("CUDARetainedQSAPostAttention received invalid geometry or bindings");
    }

    const bool parts33 =
        a.arithmetic == llaminar2::qwen4exp::QwenSparseAttentionArithmetic::TileFP16WithFP32Totals33;
    const bool q8_wo = isQ8Proj(invocation.wo);
    const bool q6_wo = invocation.wo.weights.codebook_id == 8u;
    const bool q5_wo = invocation.wo.weights.codebook_id == 7u;
    if (!q8_wo && !q6_wo && !q5_wo)
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDARetainedQSAPost",
            device.toString(),
            "wo=" + std::to_string(int(invocation.wo.weights.codebook_id)));
    }
    auto select_post = [&]<int Parts>() -> const void * {
        if (q8_wo)
            return reinterpret_cast<const void *>(&cudaRetainedQSAPostAttentionKernel<Parts, 19u>);
        if (q6_wo)
            return reinterpret_cast<const void *>(&cudaRetainedQSAPostAttentionKernel<Parts, 8u>);
        if (q5_wo)
            return reinterpret_cast<const void *>(&cudaRetainedQSAPostAttentionKernel<Parts, 7u>);
        return reinterpret_cast<const void *>(&cudaRetainedQSAPostAttentionKernel<Parts, kQSADynamicCodebook>);
    };
    const void *fn = parts33
        ? select_post.template operator()<33>()
        : select_post.template operator()<8>();

    const auto &hw = cudaHardwareMetadata().at(device.ordinal);
    const unsigned sms = static_cast<unsigned>(std::max(1, hw.sm_count));
    const unsigned reserve = (sms > 16u) ? 2u : 0u;
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(reserve);

    auto native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, fn, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);
    if (native.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDARetainedQSAPostAttention must be zero-spill (localSizeBytes == 0)");
    const unsigned grid = std::max(1u, native.maximumGrid());
    return CUDARetainedQSAPostAdmission{invocation, native, grid};
}

void launchCUDARetainedQSAPostAttention(
    const CUDARetainedQSAPostAdmission &admission,
    void *stream,
    std::uint64_t workspace_generation)
{
    auto inv = admission.invocation;
    void *args[] = {&inv};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, args, admission.grid, static_cast<cudaStream_t>(stream), workspace_generation);
}
} // namespace llaminar2::cuda::qwen4exp
