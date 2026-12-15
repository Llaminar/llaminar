/**
 * @file CUDARetainedGDN.cu
 * @brief Spill-free cooperative CUDA Full GDN Attention megakernel implementation.
 *
 * Replaces all 25 participant-local CUDA GDN attention kernels (HC prefix,
 * QKV/Z/Alpha/Beta projections, ShortConv1d, GDN recurrence, GatedRMSNorm,
 * blockwise Q8 quantizers, and ssm_out projection) with one cooperative kernel
 * executing at 3-4 CTAs/SM with 8-SM co-residency reservation.
 *
 * QKV, Z, and ssm_out use 8-column warp sub-tiles (4 lanes/column, 256-byte
 * coalesced GDDR6X transactions, 2-block software pipelining) so every even
 * canonical K-partition count (kb=10, 14, 16, ...) achieves 100% warp balance
 * with zero register spills and exact bit-for-bit serial M=1 identity.
 */
#include "kernels/cuda/qwen4exp/CUDARetainedGDN.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "kernels/cuda/gemm/CUDARetainedKpartProjection.cuh"
#include "kernels/cuda/moe/CUDARetainedHCPrefix.cuh"
#include "kernels/cuda/qwen4exp/CUDARetainedQuantisedSubTile.cuh"
#include "kernels/common/GeneralCompatDispatchWarning.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <stdexcept>
#include <string>

namespace llaminar2::cuda::qwen4exp
{
namespace
{
    constexpr unsigned kHidden = 2560u;
    constexpr unsigned kLowRank = 320u;
    constexpr unsigned kThreads = 256u;
    constexpr unsigned kMaxKPartitions = 32u;
    constexpr unsigned kMaxOutElems = kMaxCUDARetainedGDNVHeads * 128u;      // 6144
    constexpr unsigned kMaxOutBlocks = kMaxCUDARetainedGDNVHeads * 4u;       // 192

    constexpr std::size_t kScratchCodesOffset = 0u;
    constexpr std::size_t kScratchScalesOffset = (kMaxOutElems + 15u) & ~std::size_t(15u);
    constexpr std::size_t kScratchHeadDoneOffset =
        ((kScratchScalesOffset + kMaxOutBlocks * sizeof(float)) + 15u) & ~std::size_t(15u);
    constexpr std::size_t kScratchHcDownDoneOffset =
        ((kScratchHeadDoneOffset + kMaxCUDARetainedGDNVHeads * sizeof(std::uint32_t)) + 15u) & ~std::size_t(15u);
    constexpr std::size_t kScratchTotalBytes =
        ((kScratchHcDownDoneOffset + 32u * sizeof(std::uint32_t)) + 15u) & ~std::size_t(15u);

    /** @brief Phase-exclusive CTA shared memory (12,096 B: fits 4 CTAs/SM in 48 KB SMEM). */
    union CUDARetainedGDNShared
    {
        moe::RetainedHCPrefixShared<kHidden> hc;
        struct
        {
            alignas(16) int8_t act_codes[kHidden];           // 2560 B
            alignas(16) float act_scales[kHidden / 32u];     // 320 B
            alignas(16) __half mixed_fp16[kHidden];          // 5120 B
            alignas(16) float partials[kMaxKPartitions][32]; // 4096 B
        } p2;                                                // 12096 B
        struct
        {
            alignas(16) float q_local[128];                  // 512 B
            alignas(16) float k_local[128];                  // 512 B
            alignas(16) float reduce_kv[256];                // 1024 B
            alignas(16) float reduce_out[256];               // 1024 B
            alignas(16) float state_lo[8][256];              // 8192 B (bank-conflict-free [r][tid])
            float warp_sums[8];                              // 32 B
            float decay;
            float beta_h;
            unsigned finished;
        } p3;                                                // ~11312 B (<= 12096 B!)
        struct
        {
            alignas(16) int8_t act_codes[kMaxOutElems];      // 6144 B
            alignas(16) float act_scales[kMaxOutBlocks];     // 768 B
            alignas(16) float partials[kMaxKPartitions][16]; // 2048 B
        } p4;                                                // 8960 B
    };

    static_assert(sizeof(CUDARetainedGDNShared) <= 12288u,
        "CUDARetainedGDNShared must fit 4 CTAs/SM inside default 48 KB SMEM");

    /** @brief Exact CUDA blockwise Q8 quantization matching quantize_activations_blockwise_kernel. */
    __device__ __forceinline__ void quantizeBlockwiseWarp32(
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

    using GDNCodebookMode = RetainedGDNCodebookMode;

    /**
     * @brief Zero-imbalance 32-column Q8_0 / Q6_K / Q5_K projection (4 sub-tiles x kb partitions across 8 warps).
     *
     * For QKV (kb=10): 40 warp-tasks / 8 warps = 5 tasks/warp (100% balanced).
     * For Z   (kb=14): 56 warp-tasks / 8 warps = 7 tasks/warp (100% balanced).
     * Optionally fuses causal 4-tap ShortConv1d + SiLU directly from registers.
     */
    template <uint8_t CodebookId, bool InlineConv>
    __device__ __forceinline__ void completeFastTile32(
        const CUDARetainedGDNProjection &proj,
        unsigned col_base,
        const int8_t *act_codes,
        const float *act_scales,
        float (*partials)[32],
        const float *conv_weight = nullptr,
        const float *conv_bias = nullptr,
        float *conv_state = nullptr,
        float *gdn_recurrence_in = nullptr)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);

        if constexpr (CodebookId == 19u)
        {
            const unsigned col_in_sub = lane >> 2;
            const unsigned q_part = lane & 3u;
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            const unsigned total_warp_tasks = 4u * kb;
            for (unsigned task = warp; task < total_warp_tasks; task += 8u)
            {
                const unsigned p = task >> 2;
                const unsigned st = task & 3u;
                const unsigned blk_begin = p * bps;
                const unsigned blk_end = min(blocks, blk_begin + bps);
                const float sum = subtile_detail::accumulateQ8SubTile8PipelinedCs(
                    w, w_scales, act_codes, act_scales, col_base + st * 8u, blk_begin, blk_end, lane);
                if (q_part == 0u)
                    partials[p][st * 8u + col_in_sub] = sum;
            }
        }
        else
        {
            // 1-lane/col vectorized Q6_K/Q5_K: 32 contiguous cols/warp (768B/640B coalesced,
            // 0 shuffles, 100% active metadata & FP32 publication, 4 CTAs/SM).
            const unsigned col = col_base + lane;
            for (unsigned p = warp; p < kb; p += 8u)
            {
                const unsigned blk_begin = p * bps;
                const unsigned blk_end = min(blocks, blk_begin + bps);
                float sum;
                if constexpr (CodebookId == 8u)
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
                partials[p][lane] = sum;
            }
        }
        __syncthreads();

        if (warp == 0u)
        {
            const unsigned col = col_base + lane;
            if (col < n)
            {
                float total = 0.0f;
                for (unsigned p = 0u; p < kb; ++p)
                    total = __fadd_rn(total, partials[p][lane]);
                proj.output[col] = total;

                if constexpr (InlineConv)
                {
                    const std::size_t s_base = static_cast<std::size_t>(col) * 3u;
                    const std::size_t w_base = static_cast<std::size_t>(col) * 4u;
                    const float c0 = conv_state[s_base + 0u];
                    const float c1 = conv_state[s_base + 1u];
                    const float c2 = conv_state[s_base + 2u];
                    float sum = 0.0f;
                    sum += c0 * conv_weight[w_base + 0u];
                    sum += c1 * conv_weight[w_base + 1u];
                    sum += c2 * conv_weight[w_base + 2u];
                    sum += total * conv_weight[w_base + 3u];
                    if (conv_bias)
                        sum += conv_bias[col];
                    gdn_recurrence_in[col] = sum / (1.0f + expf(-sum));
                    conv_state[s_base + 0u] = c1;
                    conv_state[s_base + 1u] = c2;
                    conv_state[s_base + 2u] = total;
                }
            }
        }
        __syncthreads();
    }

    /**
     * @brief Single-wave coalesced Q8_0 / Q6_K / Q5_K projection for up to 16 columns using
     *        2 lanes/col (1 warp covers all cols_per_cta <= 16 of 1 K-partition in 1 pass,
     *        with 2-block software pipelining on Q8_0).
     */
    template <uint8_t CodebookId>
    __device__ __forceinline__ void completeFastTileDynamic16(
        const CUDARetainedGDNProjection &proj,
        unsigned col_base,
        unsigned col_count,
        const int8_t *act_codes,
        const float *act_scales,
        float (*partials)[16])
    {
        const unsigned tid = threadIdx.x;
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);

        if constexpr (CodebookId == 19u)
        {
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const auto *w_scales = static_cast<const uint16_t *>(w.scales);
            if (col_count <= 8u)
            {
                // 4 threads/col uint2 (8 cols/warp = 100% active lanes across all 320 CTAs, 256B coalesced + 1-blk prefetch!)
                const unsigned col_in_tile = lane >> 2; // 0..7
                const unsigned q4 = lane & 3u;          // 0..3
                const unsigned col = col_base + col_in_tile;
                const bool valid_col = (col_in_tile < col_count) && (col < n);
                const auto *w_u2 = reinterpret_cast<const uint2 *>(w.payload);
                const auto *a_u2 = reinterpret_cast<const uint2 *>(act_codes);
#pragma unroll 1
                for (unsigned p = warp; p < kb; p += 8u)
                {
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
                            d += __shfl_xor_sync(0xffffffffu, d, 1);
                            d += __shfl_xor_sync(0xffffffffu, d, 2);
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
                        partials[p][col_in_tile] = sum;
                }
            }
            else
            {
                const unsigned col_in_tile = lane >> 1; // 0..15
                const unsigned half_part = lane & 1u;   // 0..1
                for (unsigned p = warp; p < kb; p += 8u)
                {
                    const unsigned blk_begin = p * bps;
                    const unsigned blk_end = min(blocks, blk_begin + bps);
                    const float sum = subtile_detail::accumulateQ8SubTile16Pipelined(
                        w, w_scales, act_codes, act_scales, col_base, col_count, blk_begin, blk_end, lane);
                    if (half_part == 0u && col_in_tile < col_count)
                        partials[p][col_in_tile] = sum;
                }
            }
        }
        else
        {
            if (col_count <= 8u && kb > 16u)
            {
                // 32 quarter-warps x 8 cols = 100% active threads in ONE single pass over kb <= 32!
                const unsigned qw = tid >> 3;
                const unsigned col_in_tile = tid & 7u;
                const unsigned col = col_base + col_in_tile;
                for (unsigned p = qw; p < kb; p += 32u)
                {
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
                        partials[p][col_in_tile] = sum;
                }
            }
            else
            {
                const unsigned half_warp = tid >> 4;
                const unsigned col_in_tile = tid & 15u;
                const unsigned col = col_base + col_in_tile;
                for (unsigned p = half_warp; p < kb; p += 16u)
                {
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
                        partials[p][col_in_tile] = sum;
                }
            }
        }
        __syncthreads();

        if (tid < col_count && (col_base + tid) < n)
        {
            float total = 0.0f;
            for (unsigned p = 0u; p < kb; ++p)
                total = __fadd_rn(total, partials[p][tid]);
            proj.output[col_base + tid] = total;
        }
        __syncthreads();
    }

    /**
     * @brief Exact floating alpha/beta dot product (FP16RNE, BF16, FP16, FP32) matching
     *        short_half_projection_group_kernel and verifierFloatingRowProjection (0-ULP).
     */
    __device__ __forceinline__ void completeHalfControlRow(
        const float *mixed_fp32,
        const __half *mixed_fp16,
        const void *weight_row,
        CUDARetainedGDNControlType ctrl_type,
        float *output,
        float *partials_flat)
    {
        const unsigned tid = threadIdx.x;
        float sum = 0.0f;
        if (ctrl_type == CUDARetainedGDNControlType::FP16RNE)
        {
            const auto *b = static_cast<const __half *>(weight_row);
            for (unsigned j = tid; j < kHidden; j += kThreads)
                sum += __half2float(mixed_fp16[j]) * __half2float(b[j]);
        }
        else if (ctrl_type == CUDARetainedGDNControlType::BF16)
        {
            const auto *b = static_cast<const std::uint16_t *>(weight_row);
            for (unsigned j = tid; j < kHidden; j += kThreads)
                sum += mixed_fp32[j] * __uint_as_float(static_cast<std::uint32_t>(b[j]) << 16);
        }
        else if (ctrl_type == CUDARetainedGDNControlType::FP16)
        {
            const auto *b = static_cast<const std::uint16_t *>(weight_row);
            for (unsigned j = tid; j < kHidden; j += kThreads)
                sum += mixed_fp32[j] * __half2float(__ushort_as_half(b[j]));
        }
        else
        {
            const auto *b = static_cast<const float *>(weight_row);
            for (unsigned j = tid; j < kHidden; j += kThreads)
                sum += mixed_fp32[j] * b[j];
        }
        partials_flat[tid] = sum;
        __syncthreads();
        if (tid < 32u)
        {
            const float low = (partials_flat[tid] + partials_flat[tid + 128u]) +
                              (partials_flat[tid + 64u] + partials_flat[tid + 192u]);
            const float high = (partials_flat[tid + 32u] + partials_flat[tid + 160u]) +
                               (partials_flat[tid + 96u] + partials_flat[tid + 224u]);
            float result = low + high;
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                result += __shfl_down_sync(0xffffffffu, result, stride);
            if (tid == 0u)
                *output = result;
        }
        __syncthreads();
    }

    /** @brief Load 16 state rows split across SMEM [0..7] and registers [8..15] for <=64 reg occupancy. */
    template <GDNRecurrenceStateLayout StateLayout>
    __device__ __forceinline__ void loadGDNStateSplit(
        const float *head, float (&state_lo)[8][256], float (&state_hi)[8],
        int row_begin, int vi, unsigned tid)
    {
        if constexpr (StateLayout == GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
        {
            const float *src = head + vi * 128 + row_begin;
            if ((reinterpret_cast<std::uintptr_t>(src) & 15u) == 0u)
            {
#pragma unroll
                for (int r = 0; r < 8; r += 4)
                {
                    const float4 v = *reinterpret_cast<const float4 *>(src + r);
                    state_lo[r + 0][tid] = v.x;
                    state_lo[r + 1][tid] = v.y;
                    state_lo[r + 2][tid] = v.z;
                    state_lo[r + 3][tid] = v.w;
                }
#pragma unroll
                for (int r = 0; r < 8; r += 4)
                {
                    const float4 v = *reinterpret_cast<const float4 *>(src + 8 + r);
                    state_hi[r + 0] = v.x;
                    state_hi[r + 1] = v.y;
                    state_hi[r + 2] = v.z;
                    state_hi[r + 3] = v.w;
                }
            }
            else
            {
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    state_lo[r][tid] = src[r];
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    state_hi[r] = src[8 + r];
            }
        }
        else
        {
#pragma unroll
            for (int r = 0; r < 8; ++r)
                state_lo[r][tid] = head[(row_begin + r) * 128 + vi];
#pragma unroll
            for (int r = 0; r < 8; ++r)
                state_hi[r] = head[(row_begin + 8 + r) * 128 + vi];
        }
    }

    /** @brief Store 16 state rows split across SMEM [0..7] and registers [8..15]. */
    template <GDNRecurrenceStateLayout StateLayout>
    __device__ __forceinline__ void storeGDNStateSplit(
        float *head, const float (&state_lo)[8][256], const float (&state_hi)[8],
        int row_begin, int vi, unsigned tid)
    {
        if constexpr (StateLayout == GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
        {
            float *dst = head + vi * 128 + row_begin;
            if ((reinterpret_cast<std::uintptr_t>(dst) & 15u) == 0u)
            {
#pragma unroll
                for (int r = 0; r < 8; r += 4)
                {
                    *reinterpret_cast<float4 *>(dst + r) = make_float4(
                        state_lo[r + 0][tid], state_lo[r + 1][tid],
                        state_lo[r + 2][tid], state_lo[r + 3][tid]);
                }
#pragma unroll
                for (int r = 0; r < 8; r += 4)
                {
                    *reinterpret_cast<float4 *>(dst + 8 + r) = make_float4(
                        state_hi[r + 0], state_hi[r + 1], state_hi[r + 2], state_hi[r + 3]);
                }
            }
            else
            {
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    dst[r] = state_lo[r][tid];
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    dst[8 + r] = state_hi[r];
            }
        }
        else
        {
#pragma unroll
            for (int r = 0; r < 8; ++r)
                head[(row_begin + r) * 128 + vi] = state_lo[r][tid];
#pragma unroll
            for (int r = 0; r < 8; ++r)
                head[(row_begin + 8 + r) * 128 + vi] = state_hi[r];
        }
    }

    /** @brief General all-18-codebook 32-column projection tile (supports every NativeQuantised codebook). */
    template <bool InlineConv>
    __device__ __forceinline__ void completeGeneralTile32(
        const CUDARetainedGDNProjection &proj,
        unsigned col_base,
        const int8_t *act_codes,
        const float *act_scales,
        float (*partials)[32],
        const float *conv_weight = nullptr,
        const float *conv_bias = nullptr,
        float *conv_state = nullptr,
        float *gdn_recurrence_in = nullptr)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
        const unsigned col = col_base + lane;

        for (unsigned p = warp; p < kb; p += 8u)
        {
            float sum = 0.0f;
            if (col < n)
            {
                const unsigned blk_begin = p * bps;
                const unsigned blk_end = min(blocks, blk_begin + bps);
#pragma unroll 1
                for (unsigned b = blk_begin; b < blk_end; ++b)
                {
                    sum = __fadd_rn(sum, retained_projection::retainedNativeQuantisedBlockDynamic(
                        w, b, col, act_codes + b * 32u, act_scales[b]));
                }
            }
            partials[p][lane] = sum;
        }
        __syncthreads();

        if (warp == 0u && col < n)
        {
            float total = 0.0f;
            for (unsigned p = 0u; p < kb; ++p)
                total = __fadd_rn(total, partials[p][lane]);
            proj.output[col] = total;

            if constexpr (InlineConv)
            {
                const std::size_t s_base = static_cast<std::size_t>(col) * 3u;
                const std::size_t w_base = static_cast<std::size_t>(col) * 4u;
                const float c0 = conv_state[s_base + 0u];
                const float c1 = conv_state[s_base + 1u];
                const float c2 = conv_state[s_base + 2u];
                float sum = 0.0f;
                sum += c0 * conv_weight[w_base + 0u];
                sum += c1 * conv_weight[w_base + 1u];
                sum += c2 * conv_weight[w_base + 2u];
                sum += total * conv_weight[w_base + 3u];
                if (conv_bias)
                    sum += conv_bias[col];
                gdn_recurrence_in[col] = sum / (1.0f + expf(-sum));
                conv_state[s_base + 0u] = c1;
                conv_state[s_base + 1u] = c2;
                conv_state[s_base + 2u] = total;
            }
        }
        __syncthreads();
    }

    /** @brief General all-18-codebook dynamic <=16-column ssm_out projection tile. */
    __device__ __forceinline__ void completeGeneralTileDynamic16(
        const CUDARetainedGDNProjection &proj,
        unsigned col_base,
        unsigned col_count,
        const int8_t *act_codes,
        const float *act_scales,
        float (*partials)[16])
    {
        const unsigned tid = threadIdx.x;
        const unsigned half_warp = tid >> 4;
        const unsigned col_in_tile = tid & 15u;
        const auto &w = proj.weights;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(proj.k_partitions);
        const unsigned bps = static_cast<unsigned>(proj.blocks_per_partition);
        const unsigned col = col_base + col_in_tile;

        for (unsigned p = half_warp; p < kb; p += 16u)
        {
            float sum = 0.0f;
            if (col_in_tile < col_count && col < n)
            {
                const unsigned blk_begin = p * bps;
                const unsigned blk_end = min(blocks, blk_begin + bps);
#pragma unroll 1
                for (unsigned b = blk_begin; b < blk_end; ++b)
                {
                    sum = __fadd_rn(sum, retained_projection::retainedNativeQuantisedBlockDynamic(
                        w, b, col, act_codes + b * 32u, act_scales[b]));
                }
            }
            if (col_in_tile < col_count)
                partials[p][col_in_tile] = sum;
        }
        __syncthreads();

        if (tid < col_count && (col_base + tid) < n)
        {
            float total = 0.0f;
            for (unsigned p = 0u; p < kb; ++p)
                total = __fadd_rn(total, partials[p][tid]);
            proj.output[col_base + tid] = total;
        }
        __syncthreads();
    }

    /**
     * @brief Complete cooperative CUDA Full GDN Attention megakernel.
     *
     * Specialized 4-CTA/SM (`<=64` regs, 0 spills) modes cover all 14 Unsloth mixes
     * (`Q8Only`, `Q6_Q8`, `Q5_Q8`, `Q6_Q6`, `Q5_Q5`) while keeping HC Prefix on the
     * 4-CTA/SM L2-prefetched Q8_0 path. `General` provides complete all-19-codebook coverage.
     */
    template <GDNRecurrenceStateLayout StateLayout, GDNCodebookMode Mode>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    __global__ __launch_bounds__(kThreads, Mode == GDNCodebookMode::General ? 2 : 3)
#else
    __global__ __launch_bounds__(kThreads, Mode == GDNCodebookMode::General ? 2 : 4)
#endif
    void cudaRetainedGDNKernel(const __grid_constant__ CUDARetainedGDNInvocation args)
    {
        constexpr bool kGeneral = (Mode == GDNCodebookMode::General);
        constexpr uint8_t kQkvCb =
            (Mode == GDNCodebookMode::Q8Only || Mode == GDNCodebookMode::Q8_Q6 ||
             Mode == GDNCodebookMode::Q8_Q6_Q8) ? 19u :
            (Mode == GDNCodebookMode::Q6_Q8 || Mode == GDNCodebookMode::Q6_Q6) ? 8u : 7u;
        constexpr uint8_t kZCb =
            (Mode == GDNCodebookMode::Q5_Q6_Q8 || Mode == GDNCodebookMode::Q5_Q6_Q5 ||
             Mode == GDNCodebookMode::Q5_Q6_Q6 || Mode == GDNCodebookMode::Q8_Q6_Q8) ? 8u : kQkvCb;
        constexpr uint8_t kOutCb =
            (Mode == GDNCodebookMode::Q6_Q6 || Mode == GDNCodebookMode::Q8_Q6 ||
             Mode == GDNCodebookMode::Q5_Q6_Q6) ? 8u :
            (Mode == GDNCodebookMode::Q5_Q5 || Mode == GDNCodebookMode::Q5_Q6_Q5) ? 7u : 19u;

        __shared__ CUDARetainedGDNShared shared;
        auto grid = cooperative_groups::this_grid();
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;

        // Zero HC Down atomic completion counters and GDN head_done counters before grid.sync() #1.
        auto *hc_down_done = reinterpret_cast<std::uint32_t *>(
            static_cast<unsigned char *>(args.scratch) + kScratchHcDownDoneOffset);
        if (blockIdx.x == 0u)
        {
            if (tid < 32u)
                hc_down_done[tid] = 0u;
            if (tid < static_cast<unsigned>(args.n_v_heads))
            {
                auto *head_done = reinterpret_cast<std::uint32_t *>(
                    static_cast<unsigned char *>(args.scratch) + kScratchHeadDoneOffset);
                head_done[tid] = 0u;
            }
        }

        // -----------------------------------------------------------------
        // Phase 1: Complete POST/HC prefix (Write or PublishedTrunk, Norm,
        //          single-sync HC Down + overlapped 4-CTA Injection, HC Up, Read).
        // -----------------------------------------------------------------
        subtile_detail::publishRetainedHCPrefixFast320<false, false, kHidden, true, kGeneral>(
            args.hc, shared.hc, grid, hc_down_done);

        // -----------------------------------------------------------------
        // Phase 2: Selectively stage Q8 (QKV/Z CTAs) and FP16RNE (Alpha/Beta CTAs),
        //          fitting all 256 TP2 QKV+Z tiles + 48 Alpha/Beta rows in 1 single wave!
        // -----------------------------------------------------------------
        {
            const float *mixed = args.hc.mixed;
            const unsigned qkv_tiles = (static_cast<unsigned>(args.qkv.weights.n) + 31u) >> 5;
            const unsigned z_tiles = (static_cast<unsigned>(args.z.weights.n) + 31u) >> 5;
            const unsigned total_tiles = qkv_tiles + z_tiles;

            const unsigned half_tasks = 2u * static_cast<unsigned>(args.half.heads);
            const unsigned tail_shift = total_tiles % gridDim.x;
            const unsigned shifted_bid = (blockIdx.x + gridDim.x - tail_shift) % gridDim.x;
            const unsigned tail_ctas = (tail_shift > 0u) ? (gridDim.x - tail_shift) : gridDim.x;
            const unsigned h_begin = (shifted_bid < tail_ctas) ? (shifted_bid * half_tasks / tail_ctas) : 0u;
            const unsigned h_end = (shifted_bid < tail_ctas) ? ((shifted_bid + 1u) * half_tasks / tail_ctas) : 0u;

            if (blockIdx.x < total_tiles)
            {
                constexpr unsigned blocks = kHidden / 32u;
                for (unsigned b = warp; b < blocks; b += 8u)
                {
                    const unsigned idx = b * 32u + lane;
                    quantizeBlockwiseWarp32(mixed[idx], shared.p2.act_codes + b * 32u,
                        shared.p2.act_scales + b, lane);
                }
                __syncthreads();

                for (unsigned tile = blockIdx.x; tile < total_tiles; tile += gridDim.x)
                {
                    if (tile < qkv_tiles)
                    {
                        if constexpr (kGeneral)
                        {
                            completeGeneralTile32<true>(
                                args.qkv, tile << 5, shared.p2.act_codes, shared.p2.act_scales,
                                shared.p2.partials, args.conv_weight, args.conv_bias,
                                args.conv_state, args.gdn_recurrence_in);
                        }
                        else
                        {
                            completeFastTile32<kQkvCb, true>(
                                args.qkv, tile << 5, shared.p2.act_codes, shared.p2.act_scales,
                                shared.p2.partials, args.conv_weight, args.conv_bias,
                                args.conv_state, args.gdn_recurrence_in);
                        }
                    }
                    else
                    {
                        if constexpr (kGeneral)
                        {
                            completeGeneralTile32<false>(
                                args.z, (tile - qkv_tiles) << 5, shared.p2.act_codes, shared.p2.act_scales,
                                shared.p2.partials);
                        }
                        else
                        {
                            completeFastTile32<kZCb, false>(
                                args.z, (tile - qkv_tiles) << 5, shared.p2.act_codes, shared.p2.act_scales,
                                shared.p2.partials);
                        }
                    }
                }
            }

            // 1-warp/col vectorized float4 x uint2 Alpha & Beta mapped onto IDLE tail CTAs first
            // so all 48 BF16/FP16 rows run 100% in parallel with QKV+Z!
            const bool any_fp16rne = (args.half.alpha_type == CUDARetainedGDNControlType::FP16RNE ||
                                      args.half.beta_type == CUDARetainedGDNControlType::FP16RNE);
            if (!any_fp16rne)
            {
                const bool tail_only = (tail_shift > 0u) && (tail_ctas * 8u >= half_tasks);
                if (!tail_only || shifted_bid < tail_ctas)
                {
                    const unsigned pool_ctas = tail_only ? tail_ctas : gridDim.x;
                    const unsigned g_warp = warp * pool_ctas + shifted_bid;
                    const unsigned total_warps = pool_ctas * 8u;
                    constexpr unsigned k_vec4 = kHidden >> 2;
                    const float4 *xp = reinterpret_cast<const float4 *>(mixed);
                    for (unsigned h = g_warp; h < half_tasks; h += total_warps)
                    {
                        const bool is_beta = h >= static_cast<unsigned>(args.half.heads);
                        const unsigned row = is_beta ? (h - static_cast<unsigned>(args.half.heads)) : h;
                        const auto ctrl_type = is_beta ? args.half.beta_type : args.half.alpha_type;
                        const std::size_t w_off = static_cast<std::size_t>(row) * kHidden;
                        const void *w_base = is_beta ? args.half.beta_weights : args.half.alpha_weights;
                        float s = 0.0f;
#pragma unroll 1
                        for (unsigned kv = lane; kv < k_vec4; kv += 32u)
                        {
                            float4 wf;
                            if (ctrl_type == CUDARetainedGDNControlType::BF16)
                            {
                                uint2 w2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                                             : "=r"(w2.x), "=r"(w2.y)
                                             : "l"(reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(w_base) + w_off) + kv));
#else
                                w2 = reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(w_base) + w_off)[kv];
#endif
                                wf = make_float4(
                                    __uint_as_float((w2.x & 0xffffu) << 16), __uint_as_float(w2.x & 0xffff0000u),
                                    __uint_as_float((w2.y & 0xffffu) << 16), __uint_as_float(w2.y & 0xffff0000u));
                            }
                            else if (ctrl_type == CUDARetainedGDNControlType::FP16)
                            {
                                uint2 w2;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                                             : "=r"(w2.x), "=r"(w2.y)
                                             : "l"(reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(w_base) + w_off) + kv));
#else
                                w2 = reinterpret_cast<const uint2 *>(static_cast<const std::uint16_t *>(w_base) + w_off)[kv];
#endif
                                const float2 f0 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.x));
                                const float2 f1 = __half22float2(*reinterpret_cast<const __half2 *>(&w2.y));
                                wf = make_float4(f0.x, f0.y, f1.x, f1.y);
                            }
                            else
                            {
                                wf = reinterpret_cast<const float4 *>(static_cast<const float *>(w_base) + w_off)[kv];
                            }
                            const float4 xf = __ldg(xp + kv);
                            s = fmaf(xf.x, wf.x, s);
                            s = fmaf(xf.y, wf.y, s);
                            s = fmaf(xf.z, wf.z, s);
                            s = fmaf(xf.w, wf.w, s);
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            s += __shfl_xor_sync(0xffffffffu, s, off);
                        if (lane == 0u)
                            (is_beta ? args.half.beta_output : args.half.alpha_output)[row] = s;
                    }
                }
            }
            else if (h_begin < h_end)
            {
                for (unsigned idx = tid; idx < kHidden; idx += kThreads)
                    shared.p2.mixed_fp16[idx] = __float2half_rn(mixed[idx]);
                __syncthreads();
                float *partials_flat = &shared.p2.partials[0][0];
                for (unsigned h = h_begin; h < h_end; ++h)
                {
                    const bool is_beta = h >= static_cast<unsigned>(args.half.heads);
                    const unsigned row = is_beta ? (h - static_cast<unsigned>(args.half.heads)) : h;
                    const auto ctrl_type = is_beta ? args.half.beta_type : args.half.alpha_type;
                    const std::size_t elem_bytes = (ctrl_type == CUDARetainedGDNControlType::FP32) ? 4u : 2u;
                    const void *w_row = static_cast<const unsigned char *>(
                        is_beta ? args.half.beta_weights : args.half.alpha_weights) +
                        static_cast<std::size_t>(row) * kHidden * elem_bytes;
                    float *out_ptr = (is_beta ? args.half.beta_output : args.half.alpha_output) + row;
                    completeHalfControlRow(mixed, shared.p2.mixed_fp16, w_row, ctrl_type, out_ptr, partials_flat);
                }
            }
        }
        grid.sync();

        // -----------------------------------------------------------------
        // Phase 3: Exact CUDA row-split GDN recurrence + last-chunk inline
        //          GatedRMSNorm + blockwise Q8 staging.
        //
        // For ValueMajorKeyContiguous ([128 V][128 K]), each warp owns 2
        // contiguous K-rows (16 V rows/CTA -> 8 chunks/head -> 192 CTAs on
        // TP2) and streams S[vi, 0..127] via 100% coalesced 512B float4
        // warp transactions (0 wasted sectors, 0 inner __syncthreads())
        // while preserving the exact 8-split x 16-element ascending FMA
        // order and 0..7 fold of serial decode.
        // -----------------------------------------------------------------
        {
            constexpr float kQueryScale = 0x1.6a09e6p-4f; // Exact 1/sqrt(128) FP32 constant.
            const int n_v = args.n_v_heads;
            const int n_k = args.n_k_heads;
            constexpr unsigned kChunksPerHead = 8u;
            const unsigned total_chunks = static_cast<unsigned>(n_v) * kChunksPerHead;
            const std::size_t key_span = static_cast<std::size_t>(n_k) * 128u;
            const int split_id = static_cast<int>(tid >> 5);
            const int row_begin = split_id * 16;

            for (unsigned chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x)
            {
                const int h = static_cast<int>(chunk / kChunksPerHead);
                const int c = static_cast<int>(chunk % kChunksPerHead);

                int source_head = (h + args.global_v_offset) % n_k;
                if (source_head < 0)
                    source_head += n_k;

                float *S_head = args.recurrence_state + static_cast<std::size_t>(h) * 128u * 128u;
                const int v_sub = static_cast<int>(lane & 15u);
                const int half_k = static_cast<int>(lane >> 4);
                const int vi_km = c * 16 + v_sub;
                float s_reg[8];
                if constexpr (StateLayout != GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
                {
                    // Issue all 8 cold KeyMajor S_head loads up front to overlap with Q/K/L2norm/expf.
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        const float *src = S_head + static_cast<std::size_t>(row_begin + half_k * 8 + r) * 128u + vi_km;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        asm volatile("ld.global.cs.f32 %0, [%1];" : "=f"(s_reg[r]) : "l"(src));
#else
                        s_reg[r] = *src;
#endif
                    }
                }

                if (tid < 128u)
                {
                    const float *q_head =
                        args.gdn_recurrence_in + static_cast<std::size_t>(source_head) * 128u;
                    const float *k_head =
                        args.gdn_recurrence_in + key_span + static_cast<std::size_t>(source_head) * 128u;
                    shared.p3.q_local[tid] = __ldg(q_head + tid);
                    shared.p3.k_local[tid] = __ldg(k_head + tid);
                }
                else if (tid == 128u)
                {
                    const float x = args.half.alpha_output[h] + args.dt_bias[h];
                    const float sp = (x > 20.0f) ? x : log1pf(expf(x));
                    shared.p3.decay = expf(args.A_log[h] * sp);
                    shared.p3.beta_h = 1.0f / (1.0f + expf(-args.half.beta_output[h]));
                }
                __syncthreads();

                if (args.use_qk_l2norm)
                {
                    if (warp == 0u)
                    {
                        float q_sum = 0.0f;
                        for (int i = static_cast<int>(lane); i < 128; i += 32)
                            q_sum += shared.p3.q_local[i] * shared.p3.q_local[i];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            q_sum += __shfl_xor_sync(0xffffffffu, q_sum, off);
                        if (lane == 0u)
                            shared.p3.warp_sums[0] = q_sum;
                    }
                    else if (warp == 1u)
                    {
                        float k_sum = 0.0f;
                        for (int i = static_cast<int>(lane); i < 128; i += 32)
                            k_sum += shared.p3.k_local[i] * shared.p3.k_local[i];
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            k_sum += __shfl_xor_sync(0xffffffffu, k_sum, off);
                        if (lane == 0u)
                            shared.p3.warp_sums[1] = k_sum;
                    }
                    __syncthreads();
                    if (tid < 128u)
                    {
                        const float q_inv = kQueryScale / sqrtf(shared.p3.warp_sums[0] + 1e-6f);
                        const float k_inv = 1.0f / sqrtf(shared.p3.warp_sums[1] + 1e-6f);
                        shared.p3.q_local[tid] *= q_inv;
                        shared.p3.k_local[tid] *= k_inv;
                    }
                    __syncthreads();
                }
                else
                {
                    if (tid < 128u)
                        shared.p3.q_local[tid] *= kQueryScale;
                    __syncthreads();
                }

                const float decay = shared.p3.decay;
                const float beta_h = shared.p3.beta_h;

                if constexpr (StateLayout == GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
                {
                    // Dual-row zero-dot-shuffle ValueMajor recurrence using unused shared.p3.state_lo[warp]
                    // (256 floats = transposed [16 r][2 rows x 8 splits]): lanes 0..7 (vi0) and 8..15 (vi1)
                    // evaluate both exact 8-split x 16-elem ascending FMA rows simultaneously with zero
                    // bank conflicts on dot reads, cutting shuffles from 82 -> 18 per warp.
                    const int vi0 = c * 16 + static_cast<int>(warp) * 2;
                    const int vi1 = vi0 + 1;
                    const unsigned w_sp = lane >> 2;  // 0..7
                    const unsigned w_sub = lane & 3u; // 0..3
                    const bool aligned16 = (reinterpret_cast<std::uintptr_t>(S_head) & 15u) == 0u;
                    const float4 kv4 = *reinterpret_cast<const float4 *>(shared.p3.k_local + lane * 4u);
                    float *wbuf = &shared.p3.state_lo[warp][0];

                    const auto load_row = [&](int vi) -> float4 {
                        const float *src = S_head + static_cast<std::size_t>(vi) * 128u + lane * 4u;
                        if (aligned16)
                        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                            float4 r;
                            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];"
                                         : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                                         : "l"(src));
                            return r;
#else
                            return *reinterpret_cast<const float4 *>(src);
#endif
                        }
                        return make_float4(src[0], src[1], src[2], src[3]);
                    };
                    const auto store_row = [&](int vi, float4 v) {
                        float *dst = S_head + static_cast<std::size_t>(vi) * 128u + lane * 4u;
                        if (aligned16)
                        {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                            asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                                         :: "l"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
                            *reinterpret_cast<float4 *>(dst) = v;
#endif
                        }
                        else
                        {
                            dst[0] = v.x;
                            dst[1] = v.y;
                            dst[2] = v.z;
                            dst[3] = v.w;
                        }
                    };

                    // Issue both 512-byte streaming coalesced warp loads up front to hide GDDR6X latency.
                    float4 sv0 = load_row(vi0);
                    float4 sv1 = load_row(vi1);
                    sv0.x *= decay; sv0.y *= decay; sv0.z *= decay; sv0.w *= decay;
                    sv1.x *= decay; sv1.y *= decay; sv1.z *= decay; sv1.w *= decay;

                    // Bank-conflict-free XOR-swizzled [16 r][16 col] transpose (0 extra SMEM, 0 conflicts!).
                    const unsigned wr_base = w_sub * 4u;
                    wbuf[(wr_base + 0u) * 16u + (w_sp ^ ((wr_base + 0u) & 7u))] = sv0.x;
                    wbuf[(wr_base + 1u) * 16u + (w_sp ^ ((wr_base + 1u) & 7u))] = sv0.y;
                    wbuf[(wr_base + 2u) * 16u + (w_sp ^ ((wr_base + 2u) & 7u))] = sv0.z;
                    wbuf[(wr_base + 3u) * 16u + (w_sp ^ ((wr_base + 3u) & 7u))] = sv0.w;
                    wbuf[(wr_base + 0u) * 16u + ((8u + w_sp) ^ ((wr_base + 0u) & 7u))] = sv1.x;
                    wbuf[(wr_base + 1u) * 16u + ((8u + w_sp) ^ ((wr_base + 1u) & 7u))] = sv1.y;
                    wbuf[(wr_base + 2u) * 16u + ((8u + w_sp) ^ ((wr_base + 2u) & 7u))] = sv1.z;
                    wbuf[(wr_base + 3u) * 16u + ((8u + w_sp) ^ ((wr_base + 3u) & 7u))] = sv1.w;
                    __syncwarp();

                    const unsigned d_row = lane >> 3; // 0 for vi0 (lanes 0..7), 1 for vi1 (lanes 8..15)
                    const unsigned d_sp = lane & 7u;  // 0..7
                    const int d_rbase = static_cast<int>(d_sp) * 16;
                    float pkv = 0.0f;
                    if (lane < 16u)
                    {
#pragma unroll
                        for (int r = 0; r < 16; ++r)
                            pkv += wbuf[static_cast<unsigned>(r) * 16u + (lane ^ (static_cast<unsigned>(r) & 7u))] * shared.p3.k_local[d_rbase + r];
                    }
                    const int fold_src_base = (lane < 8u) ? 0 : 8;
                    float kv = 0.0f;
#pragma unroll
                    for (int s = 0; s < 8; ++s)
                    {
                        const float ps = __shfl_sync(0xffffffffu, pkv, fold_src_base + s);
                        if (lane == 0u || lane == 8u)
                            kv += ps;
                    }
                    float my_delta = 0.0f;
                    if (lane == 0u || lane == 8u)
                    {
                        const int my_vi = (lane == 0u) ? vi0 : vi1;
                        const float v_val =
                            args.gdn_recurrence_in[2u * key_span + static_cast<std::size_t>(h) * 128u + my_vi];
                        my_delta = (v_val - kv) * beta_h;
                    }
                    const float delta0 = __shfl_sync(0xffffffffu, my_delta, 0);
                    const float delta1 = __shfl_sync(0xffffffffu, my_delta, 8);

                    sv0.x += kv4.x * delta0; sv0.y += kv4.y * delta0;
                    sv0.z += kv4.z * delta0; sv0.w += kv4.w * delta0;
                    sv1.x += kv4.x * delta1; sv1.y += kv4.y * delta1;
                    sv1.z += kv4.z * delta1; sv1.w += kv4.w * delta1;
                    store_row(vi0, sv0);
                    store_row(vi1, sv1);

                    wbuf[(wr_base + 0u) * 16u + (w_sp ^ ((wr_base + 0u) & 7u))] = sv0.x;
                    wbuf[(wr_base + 1u) * 16u + (w_sp ^ ((wr_base + 1u) & 7u))] = sv0.y;
                    wbuf[(wr_base + 2u) * 16u + (w_sp ^ ((wr_base + 2u) & 7u))] = sv0.z;
                    wbuf[(wr_base + 3u) * 16u + (w_sp ^ ((wr_base + 3u) & 7u))] = sv0.w;
                    wbuf[(wr_base + 0u) * 16u + ((8u + w_sp) ^ ((wr_base + 0u) & 7u))] = sv1.x;
                    wbuf[(wr_base + 1u) * 16u + ((8u + w_sp) ^ ((wr_base + 1u) & 7u))] = sv1.y;
                    wbuf[(wr_base + 2u) * 16u + ((8u + w_sp) ^ ((wr_base + 2u) & 7u))] = sv1.z;
                    wbuf[(wr_base + 3u) * 16u + ((8u + w_sp) ^ ((wr_base + 3u) & 7u))] = sv1.w;
                    __syncwarp();

                    float pout = 0.0f;
                    if (lane < 16u)
                    {
#pragma unroll
                        for (int r = 0; r < 16; ++r)
                            pout += wbuf[static_cast<unsigned>(r) * 16u + (lane ^ (static_cast<unsigned>(r) & 7u))] * shared.p3.q_local[d_rbase + r];
                    }
                    float out_vi = 0.0f;
#pragma unroll
                    for (int s = 0; s < 8; ++s)
                    {
                        const float ps = __shfl_sync(0xffffffffu, pout, fold_src_base + s);
                        if (lane == 0u || lane == 8u)
                            out_vi += ps;
                    }
                    if (lane == 0u || lane == 8u)
                    {
                        const int my_vi = (lane == 0u) ? vi0 : vi1;
                        args.attn_output[h * 128 + my_vi] = out_vi;
                    }
                    (void)d_row;
                }
                else
                {
                    // Register-resident 192-CTA KeyMajor recurrence (0 SMEM for state, exact ascending r=0..15 FMA 0-ULP).
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        s_reg[r] *= decay;
                    float partial_kv = 0.0f;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        partial_kv += s_reg[r] * shared.p3.k_local[row_begin + r];
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        const float s_hi = __shfl_xor_sync(0xffffffffu, s_reg[r], 16);
                        partial_kv += s_hi * shared.p3.k_local[row_begin + 8 + r];
                    }
                    if (half_k == 0)
                        shared.p3.reduce_kv[warp * 16u + v_sub] = partial_kv;
                    __syncthreads();

                    float delta = 0.0f;
                    if (half_k == 0)
                    {
                        float kv = 0.0f;
#pragma unroll
                        for (int sp_idx = 0; sp_idx < 8; ++sp_idx)
                            kv += shared.p3.reduce_kv[sp_idx * 16 + v_sub];
                        const float v_val =
                            args.gdn_recurrence_in[2u * key_span + static_cast<std::size_t>(h) * 128u + vi_km];
                        delta = (v_val - kv) * beta_h;
                    }
                    delta = __shfl_sync(0xffffffffu, delta, v_sub);

                    // Both half_k=0 and half_k=1 update their 8 state elements in parallel.
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        s_reg[r] += shared.p3.k_local[row_begin + half_k * 8 + r] * delta;

                    float partial_out = 0.0f;
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        partial_out += s_reg[r] * shared.p3.q_local[row_begin + r];
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        const float s_hi = __shfl_xor_sync(0xffffffffu, s_reg[r], 16);
                        partial_out += s_hi * shared.p3.q_local[row_begin + 8 + r];
                    }
                    if (half_k == 0)
                        shared.p3.reduce_out[warp * 16u + v_sub] = partial_out;
                    __syncthreads();

                    // Publish attn_output + fence BEFORE streaming S_head writes so __threadfence()
                    // never stalls on 1.57 MB state write-back.
                    if (warp == 0u && half_k == 0)
                    {
                        float out_vi = 0.0f;
#pragma unroll
                        for (int sp_idx = 0; sp_idx < 8; ++sp_idx)
                            out_vi += shared.p3.reduce_out[sp_idx * 16 + v_sub];
                        args.attn_output[h * 128 + vi_km] = out_vi;
                        __threadfence();
                    }
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        float *dst = S_head + static_cast<std::size_t>(row_begin + half_k * 8 + r) * 128u + vi_km;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        asm volatile("st.global.cs.f32 [%0], %1;" :: "l"(dst), "f"(s_reg[r]));
#else
                        *dst = s_reg[r];
#endif
                    }
                }

                // Publish attn_output to L2 before signaling head chunk completion (KeyMajor fenced above).
                if constexpr (StateLayout == GDNRecurrenceStateLayout::ValueMajorKeyContiguous)
                {
                    if (lane == 0u || lane == 8u)
                        __threadfence();
                }
                __syncthreads();
                if (tid == 0u)
                {
                    auto *head_done = reinterpret_cast<std::uint32_t *>(
                        static_cast<unsigned char *>(args.scratch) + kScratchHeadDoneOffset);
                    shared.p3.finished = atomicAdd(head_done + h, 1u) + 1u;
                }
                __syncthreads();

                if (shared.p3.finished == kChunksPerHead)
                {
                    // Exact 128-thread (4-warp) cuda_gated_rmsnorm_kernel + blockwise Q8 pack.
                    const unsigned head_off = static_cast<unsigned>(h) * 128u;
                    float val = 0.0f;
                    if (tid < 128u)
                    {
                        val = args.attn_output[head_off + tid];
                        float sum_sq = val * val;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1)
                            sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, off);
                        if (lane == 0u)
                            shared.p3.warp_sums[warp] = sum_sq;
                    }
                    __syncthreads();
                    if (tid == 0u)
                    {
                        float total = 0.0f;
                        for (int w = 0; w < 4; ++w)
                            total += shared.p3.warp_sums[w];
                        shared.p3.warp_sums[0] = total;
                    }
                    __syncthreads();

                    if (tid < 128u)
                    {
                        const float inv_rms = rsqrtf(shared.p3.warp_sums[0] / 128.0f + args.ssm_norm_eps);
                        const float normalized = val * inv_rms;
                        const float gamma_eff = args.ssm_norm_subtract_one
                            ? (1.0f + args.ssm_norm_gamma[tid]) : args.ssm_norm_gamma[tid];
                        const float gate_val = args.z.output[head_off + tid];
                        float gate_act;
                        if (args.ssm_norm_activation == GatedNormActivation::SiLU)
                            gate_act = gate_val / (1.0f + expf(-gate_val));
                        else if (args.ssm_norm_activation == GatedNormActivation::Sigmoid)
                            gate_act = 1.0f / (1.0f + expf(-gate_val));
                        else
                            gate_act = gate_val;
                        const float out_val = normalized * gamma_eff * gate_act;
                        args.attn_output[head_off + tid] = out_val;

                        auto *scratch_base = static_cast<unsigned char *>(args.scratch);
                        auto *out_q8_codes = reinterpret_cast<int8_t *>(scratch_base + kScratchCodesOffset);
                        auto *out_q8_scales = reinterpret_cast<float *>(scratch_base + kScratchScalesOffset);
                        const unsigned blk = static_cast<unsigned>(h) * 4u + warp;
                        quantizeBlockwiseWarp32(out_val, out_q8_codes + blk * 32u,
                            out_q8_scales + blk, lane);
                    }
                    __syncthreads();
                }
            }
        }
        grid.sync();

        // -----------------------------------------------------------------
        // Phase 4: Pull Q8 gated-norm output into SMEM, then zero-imbalance
        //          16-column ssm_out tiles (160 tiles in 1 single wave!).
        // -----------------------------------------------------------------
        {
            const unsigned ssm_n = static_cast<unsigned>(args.ssm_out.weights.n);
            const unsigned cols_per_cta = min(16u, max(1u, (ssm_n + gridDim.x - 1u) / gridDim.x));
            const unsigned ssm_tiles = (ssm_n + cols_per_cta - 1u) / cols_per_cta;
            if (blockIdx.x >= ssm_tiles)
                return;

            auto *scratch_base = static_cast<unsigned char *>(args.scratch);
            const auto *out_q8_codes = reinterpret_cast<const int8_t *>(scratch_base + kScratchCodesOffset);
            const auto *out_q8_scales = reinterpret_cast<const float *>(scratch_base + kScratchScalesOffset);
            const unsigned value_dim = static_cast<unsigned>(args.n_v_heads) * 128u;
            const unsigned v_blocks = value_dim >> 5;
            const auto *src_v4 = reinterpret_cast<const int4 *>(out_q8_codes);
            auto *dst_v4 = reinterpret_cast<int4 *>(shared.p4.act_codes);
            const unsigned code_v4s = value_dim >> 4;
            for (unsigned i = tid; i < code_v4s; i += kThreads)
                dst_v4[i] = src_v4[i];
            for (unsigned b = tid; b < v_blocks; b += kThreads)
                shared.p4.act_scales[b] = out_q8_scales[b];
            __syncthreads();

            for (unsigned tile = blockIdx.x; tile < ssm_tiles; tile += gridDim.x)
            {
                const unsigned col_base = tile * cols_per_cta;
                const unsigned col_count = min(cols_per_cta, ssm_n - col_base);
                if constexpr (kGeneral)
                {
                    completeGeneralTileDynamic16(args.ssm_out, col_base, col_count,
                        shared.p4.act_codes, shared.p4.act_scales, shared.p4.partials);
                }
                else
                {
                    completeFastTileDynamic16<kOutCb>(args.ssm_out, col_base, col_count,
                        shared.p4.act_codes, shared.p4.act_scales, shared.p4.partials);
                }
            }
        }
    }

    /** @brief Return whether codebook_id is one of the 18 compiled NativeQuantised decoders. */
    bool isSupportedNativeCodebook(std::uint8_t cb) noexcept
    {
        switch (cb)
        {
        case 0: case 4: case 5: case 6: case 7: case 8: case 9: case 10:
        case 11: case 12: case 13: case 14: case 15: case 16: case 17: case 19:
        case kNativeQuantisedIQ4XSSourceScaleCodebook:
        case kNativeQuantisedMXFP4Codebook:
        case kNativeQuantisedQ2_0Codebook:
            return true;
        default:
            return false;
        }
    }

    /** @brief Return whether a prepared matrix descriptor is canonical non-superblock Q8_0. */
    bool isCanonicalQ8Matrix(const DeviceNativeQuantisedMatrixDesc &w) noexcept
    {
        return w.codebook_id == 19 && w.source_identity_present &&
               w.source_codebook_id == 19 && !w.source_is_superblock &&
               !w.mins && !w.emins;
    }

    /** @brief Validate one NativeQuantised projection descriptor and its exact M1 K-partition schedule. */
    bool validNativeProjection(const CUDARetainedGDNProjection &p, int expected_n, int expected_k) noexcept
    {
        if (!p.output || expected_n <= 0 || expected_k <= 0 || (expected_k % 32) != 0)
            return false;
        const auto &w = p.weights;
        const int blocks = expected_k / 32;
        return w.valid() && w.n == expected_n && w.k == expected_k &&
               w.blocks_per_row == static_cast<unsigned>(blocks) &&
               w.source_identity_present && isSupportedNativeCodebook(w.codebook_id) &&
               p.k_partitions >= 1 && p.k_partitions <= static_cast<int>(kMaxKPartitions) &&
               p.k_partitions <= blocks &&
               p.blocks_per_partition == (blocks + p.k_partitions - 1) / p.k_partitions &&
               (p.ordered_kpar || p.k_partitions == 1);
    }
} // namespace

std::size_t retainedCUDAGDNScratchBytes() noexcept
{
    return kScratchTotalBytes;
}

CUDARetainedGDNAdmission prepareCUDARetainedGDN(
    DeviceId device,
    const CUDARetainedGDNInvocation &invocation,
    std::uint64_t workspace_generation)
{
    if (!device.is_cuda())
        throw std::invalid_argument("CUDARetainedGDN requires a CUDA device");
    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    const auto &hc = invocation.hc;
    const auto valid_hc_native = [](const DeviceNativeQuantisedMatrixDesc &d, int n, int k) {
        return d.valid() && d.n == n && d.k == k &&
               d.blocks_per_row == static_cast<unsigned>(k / 32) &&
               d.source_identity_present && isSupportedNativeCodebook(d.codebook_id);
    };

    if (hc.norm.extent.rows != 1 || hc.norm.extent.liveRows != nullptr ||
        hc.up.rows.capacity() != 1 || hc.up.rows.countOwner() != nullptr ||
        hc.down_publication.rows.capacity() != 1 || hc.down_publication.rows.countOwner() != nullptr ||
        hc.norm.hidden != static_cast<int>(kHidden) || hc.down_publication.columns != static_cast<int>(kLowRank) ||
        !valid_hc_native(hc.down, static_cast<int>(kLowRank), 4 * static_cast<int>(kHidden)) ||
        !valid_hc_native(hc.up.weights, 4 * static_cast<int>(kHidden), static_cast<int>(kLowRank)) ||
        !std::isfinite(hc.norm.epsilon) || hc.norm.epsilon <= 0.0f ||
        !hc.norm.input || !hc.norm.gain || !hc.norm.output ||
        !hc.norm_codes || !hc.norm_scales || !hc.raw_down || !hc.mixed ||
        !hc.up.primary || !hc.up.residual || !hc.up.primaryScales || !hc.up.residualScales ||
        hc.up.quantizer != Q8ResidualQuantizerPolicy::CUDAFloatScaleNativeReciprocal ||
        (static_cast<bool>(hc.injection_weights) != static_cast<bool>(hc.injection_output)))
    {
        throw std::invalid_argument("CUDARetainedGDN has invalid HC prefix operands");
    }

    if (hc.has_previous_write)
    {
        if (hc.write.extent.rows != 1 || hc.write.extent.liveRows != nullptr ||
            hc.write.hidden != static_cast<int>(kHidden) ||
            !hc.write.residual || !hc.write.block || !hc.write.gateLogits ||
            !hc.write.output || hc.norm.input != hc.write.output)
            throw std::invalid_argument("CUDARetainedGDN has invalid HC previous-write bindings");
    }

    constexpr int hc_packets = (4 * static_cast<int>(kHidden)) / 32;
    if (hc.down_partitions.count <= 0 || hc.down_partitions.count > hc_packets ||
        hc.down_partitions.blocks_per_partition != (hc_packets + hc.down_partitions.count - 1) / hc.down_partitions.count ||
        (hc.down_fold == moe::HCDownFold::Direct ? hc.down_partitions.count != 1 :
            hc.down_fold != moe::HCDownFold::OrderedPartitions || !hc.down_partials))
    {
        throw std::invalid_argument("CUDARetainedGDN has invalid HC Down partition schedule");
    }

    const int n_k = invocation.n_k_heads;
    const int n_v = invocation.n_v_heads;
    const int expected_qkv = 2 * n_k * 128 + n_v * 128;
    const int expected_z = n_v * 128;
    if (n_k <= 0 || n_v < 1 || static_cast<unsigned>(n_v) > kMaxCUDARetainedGDNVHeads ||
        invocation.half.heads != n_v ||
        !validNativeProjection(invocation.qkv, expected_qkv, static_cast<int>(kHidden)) ||
        !validNativeProjection(invocation.z, expected_z, static_cast<int>(kHidden)) ||
        !validNativeProjection(invocation.ssm_out, static_cast<int>(kHidden), expected_z) ||
        !invocation.half.alpha_weights || !invocation.half.beta_weights ||
        !invocation.half.alpha_output || !invocation.half.beta_output ||
        invocation.half.alpha_output == invocation.half.beta_output ||
        !invocation.conv_weight || !invocation.conv_state || !invocation.gdn_recurrence_in ||
        !invocation.A_log || !invocation.dt_bias || !invocation.recurrence_state || !invocation.attn_output ||
        !invocation.ssm_norm_gamma || !std::isfinite(invocation.ssm_norm_eps) || invocation.ssm_norm_eps <= 0.0f ||
        !validGatedNormActivation(invocation.ssm_norm_activation) ||
        !validGDNRecurrenceStateLayout(invocation.state_layout) ||
        !invocation.scratch || invocation.scratch_bytes < kScratchTotalBytes ||
        (reinterpret_cast<std::uintptr_t>(invocation.scratch) & 15u) != 0u)
    {
        throw std::invalid_argument("CUDARetainedGDN has invalid GDN operands or scratch");
    }

    const bool hc_q8 = isCanonicalQ8Matrix(hc.down) && isCanonicalQ8Matrix(hc.up.weights);
    const uint8_t qkv_cb = invocation.qkv.weights.codebook_id;
    const uint8_t z_cb = invocation.z.weights.codebook_id;
    const uint8_t out_cb = invocation.ssm_out.weights.codebook_id;
    const bool qkv_q8_ok = (qkv_cb != 19u) || isCanonicalQ8Matrix(invocation.qkv.weights);
    const bool z_q8_ok = (z_cb != 19u) || isCanonicalQ8Matrix(invocation.z.weights);
    const bool out_q8_ok = (out_cb != 19u) || isCanonicalQ8Matrix(invocation.ssm_out.weights);
    const bool common_fast_ok = hc_q8 && qkv_q8_ok && z_q8_ok && out_q8_ok;

    const GDNCodebookMode mode = selectRetainedGDNCodebookMode(
        hc.down.codebook_id, hc.up.weights.codebook_id, qkv_cb, z_cb, out_cb, common_fast_ok);

    if (isRetainedGDNCompatCodebookMode(mode))
    {
        llaminar2::kernels::warnGeneralCompatDispatch(
            "CUDARetainedGDN",
            device.toString(),
            "hc=(" + std::to_string(int(hc.down.codebook_id)) + "," +
                std::to_string(int(hc.up.weights.codebook_id)) + ") qkv=" +
                std::to_string(int(qkv_cb)) + " z=" + std::to_string(int(z_cb)) +
                " ssm_out=" + std::to_string(int(out_cb)));
        PerfStatsCollector::addCounter("qfn_cuda_megakernel",
            "cuda_retained_gdn_compat_codebook_dispatches", 1.0,
            "setup", device.toString(),
            {{"qkv_cb", std::to_string(qkv_cb)}, {"z_cb", std::to_string(z_cb)},
             {"out_cb", std::to_string(out_cb)}});
    }

    const bool value_major = (invocation.state_layout == GDNRecurrenceStateLayout::ValueMajorKeyContiguous);
    auto select_entry = [&]<GDNRecurrenceStateLayout Layout>() -> const void * {
        switch (mode)
        {
        case GDNCodebookMode::Q8Only:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::Q8Only>);
        case GDNCodebookMode::Q6_Q8:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::Q6_Q8>);
        case GDNCodebookMode::Q5_Q8:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::Q5_Q8>);
        case GDNCodebookMode::Q6_Q6:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::Q6_Q6>);
        case GDNCodebookMode::Q5_Q5:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::Q5_Q5>);
        case GDNCodebookMode::Q5_Q6_Q8:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::Q5_Q6_Q8>);
        case GDNCodebookMode::Q5_Q6_Q5:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::Q5_Q6_Q5>);
        case GDNCodebookMode::Q5_Q6_Q6:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::Q5_Q6_Q6>);
        case GDNCodebookMode::Q8_Q6:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::Q8_Q6>);
        case GDNCodebookMode::Q8_Q6_Q8:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::Q8_Q6_Q8>);
        default:
            return reinterpret_cast<const void *>(&cudaRetainedGDNKernel<Layout, GDNCodebookMode::General>);
        }
    };
    const void *entry = value_major
        ? select_entry.template operator()<GDNRecurrenceStateLayout::ValueMajorKeyContiguous>()
        : select_entry.template operator()<GDNRecurrenceStateLayout::KeyMajorValueContiguous>();

    // Reserve up to 8 SMs for co-resident graph services and collectives so cooperative grid.sync()
    // never starves or deadlocks under multi-rank/multi-stream overlap.
    const auto co_residency = NativeCoResidencyReservation::reserveProcessors(
        hardware.sm_count > 16 ? 2u : (hardware.sm_count > 4 ? 2u : 0u));
    const auto admitted = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::prepare(
        device, entry, kThreads, 0u, workspace_generation,
        NativeResidentLaunchPolicy::Cooperative, co_residency);

    if (admitted.resources().private_bytes != 0u)
        throw std::invalid_argument("CUDARetainedGDN requires zero register spills");

    const unsigned grid = admitted.maximumGrid();
    if (grid < 4u)
        throw std::invalid_argument("CUDARetainedGDN requires at least 4 resident CTAs");

    return {invocation, admitted, grid, mode};
}

void launchCUDARetainedGDN(
    const CUDARetainedGDNAdmission &admission,
    void *stream,
    std::uint64_t workspace_generation)
{
    const auto native = static_cast<cudaStream_t>(stream);
    if (!native || native == cudaStreamLegacy || native == cudaStreamPerThread ||
        workspace_generation != admission.native.generation() || admission.grid < 4u)
    {
        throw std::invalid_argument("CUDARetainedGDN received invalid stream, grid, or stale workspace generation");
    }
    auto args = admission.invocation;
    void *params[]{&args};
    NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>::launch(
        admission.native, params, admission.grid, native, workspace_generation);
}
} // namespace llaminar2::cuda::qwen4exp
