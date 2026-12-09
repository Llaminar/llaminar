/**
 * @file CUDALMHeadShadowScreen.cu
 * @brief CUDA sm_86 implementation of Track 70 Certified Q4_0_L2opt M=1 LMHead Shadow Screening.
 *
 * Kernels:
 *   1. `transposeNativeToRowMajorKernel`: cold startup transpose of block-major Q8_0 / Q6_K
 *      payload + metadata planes to coalesced row-major Pass 2 storage.
 *   2. `buildQ4L2OptShadowAndRadiiKernel`: cold startup warp-parallel 5-iteration L2-optimal
 *      Q4_0 shadow quantization (`[blocks_per_row, N, 16]` nibbles + `[blocks_per_row, N]`
 *      FP16 scales) and exact FP64 outward-rounded FP16 residual+rounding radii (`[N]`).
 *   3. `lmHeadShadowPass1Kernel`: hot coalesced streaming (`ld.global.cs.v4.u32`) Q4_0_L2opt
 *      upper-bound sweep with 1-block-ahead prefetch, matched blk32-Q8 activation norm in FP64,
 *      and self-resetting last-CTA Pass 1 argmax (`seed_local_idx`).
 *   4. `lmHeadShadowSeed1Kernel`: 1-CTA exact 0-ULP native row-major evaluation of `seed_local_idx`,
 *      publishing `(seed_val, __int_as_float(vocab_offset + seed_local_idx))` and resetting
 *      `survivor_count = 0` without any `cudaMemsetAsync` in the hot path.
 *   5. `lmHeadShadowCompactKernel`: `float4`-vectorized warp-aggregated survivor compaction
 *      against global gathered seed `tau*` (preserving exact ties and non-finite inputs).
 *   6. `lmHeadShadowPass2Kernel`: bounded persistent warp-parallel row-major native Q8_0 / Q6_K
 *      exact 0-ULP evaluation of surviving rows (matching canonical `kb`-split / `ordered_kpar`
 *      FP32 reduction order bit-for-bit) + self-resetting last-CTA shard-local argmax.
 */

#include "kernels/cuda/gemm/CUDALMHeadShadowScreen.h"

#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillHostPolicy.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda
{
    namespace
    {
        constexpr int kPass1ChunkBlocks = 80; ///< Covers K=2560 (80 blocks) in one single SMEM load per CTA.

        __device__ __forceinline__ uint32_t expandQ6HighByte(uint32_t b) noexcept
        {
            return ((b & 0x03u) << 4) | ((b & 0x0Cu) << 10) |
                   ((b & 0x30u) << 16) | ((b & 0xC0u) << 22);
        }

        __device__ __forceinline__ uint4 ldGlobalCsV4(const uint4 *ptr) noexcept
        {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(ptr));
            return v;
        }

        __device__ __forceinline__ uint16_t ldGlobalCsU16(const uint16_t *ptr) noexcept
        {
            uint16_t v;
            asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
            return v;
        }

        __device__ __forceinline__ double warpSumF64(double v) noexcept
        {
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
                v += __shfl_xor_sync(0xffffffffu, v, mask);
            return v;
        }

        __device__ __forceinline__ void updateBestPair(
            float &best_v, int32_t &best_i, float v, int32_t idx) noexcept
        {
            if (v > best_v || (v == best_v && idx < best_i))
            {
                best_v = v;
                best_i = idx;
            }
        }

        __device__ __forceinline__ void warpReduceBestPair(float &v, int32_t &idx) noexcept
        {
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1)
            {
                const float ov = __shfl_down_sync(0xffffffffu, v, offset);
                const int32_t oi = __shfl_down_sync(0xffffffffu, idx, offset);
                updateBestPair(v, idx, ov, oi);
            }
        }

        __device__ __forceinline__ uint16_t outwardRoundFP64ToFP16(double x) noexcept
        {
            if (!isfinite(x) || x > 65504.0)
                return 0x7C00u; // +inf sentinel -> row always retained for native Pass 2.
            if (x <= 0.0)
                return 0u;
            uint16_t h = __half_as_ushort(__float2half_rn(static_cast<float>(x)));
            while (h < 0x7C00u && static_cast<double>(__half2float(__ushort_as_half(h))) < x)
                ++h;
            return h;
        }

        // =====================================================================
        // Kernel 0a: Cold startup block-major -> row-major native transpose
        // =====================================================================
        __global__ __launch_bounds__(256, 4) void transposeNativeToRowMajorKernel(
            const uint8_t *__restrict__ src_pay,
            ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes src_meta,
            LMHeadShadowMutableDeviceView dst)
        {
            const std::size_t N = static_cast<std::size_t>(dst.N);
            const std::size_t bpr = static_cast<std::size_t>(dst.blocks_per_row);
            const std::size_t total_blocks = N * bpr;
            const std::size_t tid = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
            const bool is_q8 = (dst.native_codebook_id == kLMHeadShadowCodebookQ8_0);

            for (std::size_t idx = tid; idx < total_blocks; idx += stride)
            {
                const std::size_t col = idx / bpr;
                const std::size_t b = idx - col * bpr;
                const std::size_t bm_linear = b * N + col;

                if (is_q8)
                {
                    const uint4 *src4 = reinterpret_cast<const uint4 *>(src_pay + bm_linear * 32u);
                    uint4 *dst4 = reinterpret_cast<uint4 *>(dst.rm_native_pay + idx * 32u);
                    dst4[0] = src4[0];
                    dst4[1] = src4[1];
                    dst.rm_native_pri[idx] = src_meta.primary[bm_linear];
                }
                else
                {
                    const uint2 *src2 = reinterpret_cast<const uint2 *>(src_pay + bm_linear * 24u);
                    uint2 *dst2 = reinterpret_cast<uint2 *>(dst.rm_native_pay + idx * 24u);
                    dst2[0] = src2[0];
                    dst2[1] = src2[1];
                    dst2[2] = src2[2];

                    if (dst.native_meta_coded)
                    {
                        const uint32_t code = ::llaminar2::native_quantised_superblock::loadCode<8>(
                            src_meta.primary, bm_linear, src_meta.code_bit_shift);
                        dst.rm_native_pri[idx] = static_cast<uint16_t>(code);
                    }
                    else
                    {
                        dst.rm_native_pri[idx] = src_meta.primary[bm_linear];
                        dst.rm_native_sec[idx] =
                            static_cast<const uint16_t *>(src_meta.secondary)[bm_linear];
                    }
                }
            }

            if (!is_q8 && dst.native_meta_coded && dst.superblocks_per_row > 0)
            {
                const std::size_t sbpr = static_cast<std::size_t>(dst.superblocks_per_row);
                const std::size_t total_sb = N * sbpr;
                const auto *src_sec = static_cast<const uint16_t *>(src_meta.secondary);
                for (std::size_t sidx = tid; sidx < total_sb; sidx += stride)
                {
                    const std::size_t col = sidx / sbpr;
                    const std::size_t sb = sidx - col * sbpr;
                    dst.rm_native_sec[sidx] = src_sec[sb * N + col];
                }
            }
        }

        // =====================================================================
        // Kernel 0b: Cold startup Q4_0_L2opt shadow quantization + FP16 radii
        // =====================================================================
        __global__ __launch_bounds__(128, 4) void buildQ4L2OptShadowAndRadiiKernel(
            LMHeadShadowMutableDeviceView dst)
        {
            namespace sb = ::llaminar2::native_quantised_superblock;
            const unsigned warp_in_cta = threadIdx.x >> 5;
            const unsigned lane = threadIdx.x & 31u;
            const int col = static_cast<int>(blockIdx.x * 4u + warp_in_cta);
            if (col >= dst.N)
                return;

            const std::size_t N = static_cast<std::size_t>(dst.N);
            const int bpr = dst.blocks_per_row;
            const bool is_q8 = (dst.native_codebook_id == kLMHeadShadowCodebookQ8_0);

            double row_err2 = 0.0;
            double row_w2 = 0.0;
            double row_q2 = 0.0;
            bool row_nonfinite = false;

            for (int b = 0; b < bpr; ++b)
            {
                const std::size_t rm_idx = static_cast<std::size_t>(col) * static_cast<std::size_t>(bpr) +
                                           static_cast<std::size_t>(b);
                float w = 0.0f;
                if (is_q8)
                {
                    const int8_t q = reinterpret_cast<const int8_t *>(dst.rm_native_pay + rm_idx * 32u)[lane];
                    const float d = __half2float(__ushort_as_half(dst.rm_native_pri[rm_idx]));
                    w = d * static_cast<float>(q);
                }
                else
                {
                    const uint8_t *bp = dst.rm_native_pay + rm_idx * 24u;
                    sb::StagedBlockMetadata meta{};
                    if (dst.native_meta_coded)
                    {
                        const uint16_t code = dst.rm_native_pri[rm_idx];
                        const uint32_t sb_idx = (static_cast<uint32_t>(b) + dst.superblock_phase) >> 3;
                        const uint16_t sb_raw =
                            dst.rm_native_sec[static_cast<std::size_t>(col) *
                                                  static_cast<std::size_t>(dst.superblocks_per_row) +
                                              static_cast<std::size_t>(sb_idx)];
                        meta = sb::decodeSuperblockMetadata<8>(static_cast<uint32_t>(code), sb_raw);
                    }
                    else
                    {
                        meta.primary = dst.rm_native_pri[rm_idx];
                        meta.secondary = dst.rm_native_sec[rm_idx];
                    }
                    const auto ds =
                        ::llaminar2::cuda_native_quantised::native_quantised_dual_scales_rn<8>(
                            meta.primary, meta.secondary);
                    int q6 = 0;
                    if (lane < 16u)
                    {
                        const uint32_t lo4 = static_cast<uint32_t>(bp[lane]) & 0x0Fu;
                        const uint32_t hi2 =
                            (static_cast<uint32_t>(bp[16u + (lane >> 2)]) >> ((lane & 3u) * 2u)) & 3u;
                        q6 = static_cast<int>(lo4 | (hi2 << 4)) - 32;
                        w = ds.low * static_cast<float>(q6);
                    }
                    else
                    {
                        const unsigned k = lane - 16u;
                        const uint32_t lo4 = (static_cast<uint32_t>(bp[k]) >> 4) & 0x0Fu;
                        const uint32_t hi2 =
                            (static_cast<uint32_t>(bp[20u + (k >> 2)]) >> ((k & 3u) * 2u)) & 3u;
                        q6 = static_cast<int>(lo4 | (hi2 << 4)) - 32;
                        w = ds.high * static_cast<float>(q6);
                    }
                }

                if (__any_sync(0xffffffffu, !isfinite(w)))
                {
                    row_nonfinite = true;
                    const std::size_t bm_idx = static_cast<std::size_t>(b) * N + static_cast<std::size_t>(col);
                    if (lane < 16u)
                        dst.shadow_q4_qs[bm_idx * 16u + lane] = 0x88u;
                    if (lane == 0u)
                        dst.shadow_q4_ds[bm_idx] = 0u;
                    continue;
                }

                // Warp-wide amax and signed value at amax (tie-broken deterministically and broadcast from lane 0
                // so symmetric +max/-max blocks never split sign across lanes).
                float amax = fabsf(w);
                float max_signed = w;
#pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1)
                {
                    const float oa = __shfl_xor_sync(0xffffffffu, amax, offset);
                    const float os = __shfl_xor_sync(0xffffffffu, max_signed, offset);
                    if (oa > amax || (oa == amax && os > max_signed))
                    {
                        amax = oa;
                        max_signed = os;
                    }
                }
                amax = __shfl_sync(0xffffffffu, amax, 0);
                max_signed = __shfl_sync(0xffffffffu, max_signed, 0);

                uint16_t best_d_h = 0u;
                float best_d = 0.0f;
                int qi_final = 0;

                if (amax > 0.0f)
                {
                    // 4 initializations x 5 fixed-point L2 scale optimization iterations
                    const float seeds[4] = {
                        max_signed / -8.0f,
                        amax / 7.5f,
                        -amax / 7.5f,
                        amax / 6.5f,
                    };
                    double best_err = 1e300;
                    best_d_h = __half_as_ushort(__float2half_rn(seeds[0]));
                    best_d = __half2float(__ushort_as_half(best_d_h));

                    for (int s = 0; s < 4; ++s)
                    {
                        uint16_t cur_h = __half_as_ushort(__float2half_rn(seeds[s]));
                        float d_cur = __half2float(__ushort_as_half(cur_h));
                        for (int it = 0; it < 5 && d_cur != 0.0f && isfinite(d_cur); ++it)
                        {
                            const float id = __fdiv_rn(1.0f, d_cur);
                            const int qi = max(-8, min(7, __float2int_rn(w * id)));
                            const double diff = static_cast<double>(w) - static_cast<double>(qi) * static_cast<double>(d_cur);
                            const double err = warpSumF64(diff * diff);
                            const double num = warpSumF64(static_cast<double>(w) * static_cast<double>(qi));
                            const double den = warpSumF64(static_cast<double>(qi * qi));
                            if (lane == 0u && err < best_err)
                            {
                                best_err = err;
                                best_d_h = cur_h;
                            }
                            uint16_t next_h = 0u;
                            int stop_iter = 0;
                            if (lane == 0u)
                            {
                                if (den <= 0.0)
                                {
                                    stop_iter = 1;
                                }
                                else
                                {
                                    next_h = __half_as_ushort(__float2half_rn(static_cast<float>(num / den)));
                                    if (next_h == cur_h)
                                        stop_iter = 1;
                                }
                            }
                            stop_iter = __shfl_sync(0xffffffffu, stop_iter, 0);
                            if (stop_iter != 0)
                                break;
                            cur_h = static_cast<uint16_t>(__shfl_sync(0xffffffffu, static_cast<unsigned>(next_h), 0));
                            d_cur = __half2float(__ushort_as_half(cur_h));
                        }
                    }

                    // Broadcast winning FP16 scale uniformly from lane 0 before final encode & radius proof.
                    best_d_h = static_cast<uint16_t>(__shfl_sync(0xffffffffu, static_cast<unsigned>(best_d_h), 0));
                    best_d = __half2float(__ushort_as_half(best_d_h));

                    if (best_d != 0.0f && isfinite(best_d))
                    {
                        const float id = __fdiv_rn(1.0f, best_d);
                        qi_final = max(-8, min(7, __float2int_rn(w * id)));
                    }
                    else
                    {
                        best_d_h = 0u;
                        best_d = 0.0f;
                        qi_final = 0;
                    }
                }

                const double q_deq = static_cast<double>(qi_final) * static_cast<double>(best_d);
                const double diff = static_cast<double>(w) - q_deq;
                row_err2 += warpSumF64(diff * diff);
                row_w2 += warpSumF64(static_cast<double>(w) * static_cast<double>(w));
                row_q2 += warpSumF64(q_deq * q_deq);

                const uint32_t u_lo = static_cast<uint32_t>(qi_final + 8);
                const uint32_t u_hi = __shfl_down_sync(0xffffffffu, u_lo, 16);
                const std::size_t bm_idx = static_cast<std::size_t>(b) * N + static_cast<std::size_t>(col);
                if (lane < 16u)
                {
                    dst.shadow_q4_qs[bm_idx * 16u + lane] =
                        static_cast<uint8_t>((u_lo & 0x0Fu) | ((u_hi & 0x0Fu) << 4));
                }
                if (lane == 0u)
                {
                    dst.shadow_q4_ds[bm_idx] = best_d_h;
                }
            }

            if (lane == 0u)
            {
                if (row_nonfinite)
                {
                    dst.shadow_radii[col] = 0x7C00u;
                }
                else
                {
                    const double exact_r =
                        sqrt(row_err2) +
                        static_cast<double>(bpr + 4) * 1.2e-7 * (sqrt(row_w2) + sqrt(row_q2));
                    dst.shadow_radii[col] = outwardRoundFP64ToFP16(exact_r);
                }
            }
        }

        // =====================================================================
        // Shared Exact 0-ULP Warp-Parallel Row-Major Native Dot Evaluator
        // =====================================================================
        /**
         * @brief Evaluate one vocabulary row in exact canonical 1-pass M=1 FP32 order.
         *
         * All 32 lanes in a warp decode and dot 32 contiguous K-blocks in parallel into
         * `s_warp_blk[32]` (128 B/warp SMEM -> 0B spills for arbitrary K), then lane 0
         * accumulates `s_warp_blk[0..chunk_n-1]` in exact ascending `b` / `kb`-split order.
         */
        template <bool IsQ8, bool IsCoded>
        __device__ __forceinline__ float evalRowMajorNativeRowExact(
            int row,
            const int8_t *__restrict__ d_A_int8,
            const float *__restrict__ d_scales_A,
            const LMHeadShadowDeviceView &shadow,
            int kb,
            bool ordered_kpar,
            float *__restrict__ s_warp_blk) noexcept
        {
            namespace sb = ::llaminar2::native_quantised_superblock;
            const unsigned lane = threadIdx.x & 31u;
            const unsigned bpr = static_cast<unsigned>(shadow.blocks_per_row);
            const unsigned blocks_per_split =
                ordered_kpar ? ((bpr + static_cast<unsigned>(kb) - 1u) / static_cast<unsigned>(kb)) : bpr;

            float total_acc = 0.0f;
            float split_acc = 0.0f;
            unsigned cur_split_end = ordered_kpar ? min(bpr, blocks_per_split) : bpr;
            int splits_committed = 0;

            const std::size_t row_blk_base = static_cast<std::size_t>(row) * static_cast<std::size_t>(bpr);
            const std::size_t row_sb_base =
                static_cast<std::size_t>(row) * static_cast<std::size_t>(shadow.superblocks_per_row);

            for (unsigned b0 = 0u; b0 < bpr; b0 += 32u)
            {
                const unsigned b = b0 + lane;
                float c_b = 0.0f;
                if (b < bpr)
                {
                    const int4 *a4 = reinterpret_cast<const int4 *>(d_A_int8 + b * 32u);
                    const int4 al = __ldg(a4);
                    const int4 ah = __ldg(a4 + 1);
                    const float scale_a = __ldg(d_scales_A + b);
                    const std::size_t rm_idx = row_blk_base + static_cast<std::size_t>(b);

                    if constexpr (IsQ8)
                    {
                        const int4 *w4 = reinterpret_cast<const int4 *>(shadow.rm_native_pay + rm_idx * 32u);
                        const int4 wl = w4[0];
                        const int4 wh = w4[1];
                        int32_t d0 = __dp4a(al.x, wl.x, 0);
                        d0 = __dp4a(al.y, wl.y, d0);
                        d0 = __dp4a(al.z, wl.z, d0);
                        d0 = __dp4a(al.w, wl.w, d0);
                        int32_t d1 = __dp4a(ah.x, wh.x, 0);
                        d1 = __dp4a(ah.y, wh.y, d1);
                        d1 = __dp4a(ah.z, wh.z, d1);
                        d1 = __dp4a(ah.w, wh.w, d1);
                        const float ws = __half2float(__ushort_as_half(shadow.rm_native_pri[rm_idx]));
                        c_b = ::llaminar2::device_native_quantised_contract::singleScaleBlock(
                            d0 + d1, ws, scale_a);
                    }
                    else
                    {
                        const uint2 *p2 = reinterpret_cast<const uint2 *>(shadow.rm_native_pay + rm_idx * 24u);
                        const uint2 q0 = p2[0];
                        const uint2 q1 = p2[1];
                        const uint2 qh = p2[2];

                        sb::StagedBlockMetadata meta{};
                        if constexpr (IsCoded)
                        {
                            const uint16_t code_u16 = shadow.rm_native_pri[rm_idx];
                            const uint32_t sb_idx = (b + shadow.superblock_phase) >> 3;
                            const uint16_t sb_raw = shadow.rm_native_sec[row_sb_base + sb_idx];
                            meta = sb::decodeSuperblockMetadata<8>(static_cast<uint32_t>(code_u16), sb_raw);
                        }
                        else
                        {
                            meta.primary = shadow.rm_native_pri[rm_idx];
                            meta.secondary = shadow.rm_native_sec[rm_idx];
                        }
                        const auto ds =
                            ::llaminar2::cuda_native_quantised::native_quantised_dual_scales_rn<8>(
                                meta.primary, meta.secondary);

                        const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
                        int32_t ww[8];
#pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                            const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                            ww[g] = static_cast<int32_t>(
                                __vsub4((raw[g] & 0x0F0F0F0Fu) | expandQ6HighByte(qhl), 0x20202020u));
                            ww[g + 4] = static_cast<int32_t>(
                                __vsub4(((raw[g] >> 4) & 0x0F0F0F0Fu) | expandQ6HighByte(qhh), 0x20202020u));
                        }
                        const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                        const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                        c_b = ::llaminar2::device_native_quantised_contract::dualScaleBlock(
                            dl, dh, ds.low, ds.high, scale_a);
                    }
                }

                s_warp_blk[lane] = c_b;
                __syncwarp();

                if (lane == 0u)
                {
                    const unsigned chunk_n = min(32u, bpr - b0);
                    for (unsigned j = 0u; j < chunk_n; ++j)
                    {
                        split_acc = __fadd_rn(split_acc, s_warp_blk[j]);
                        if (ordered_kpar && (b0 + j + 1u) == cur_split_end)
                        {
                            total_acc = __fadd_rn(total_acc, __fmul_rn(1.0f, split_acc));
                            split_acc = 0.0f;
                            ++splits_committed;
                            cur_split_end = min(bpr, cur_split_end + blocks_per_split);
                        }
                    }
                }
                __syncwarp();
            }

            if (lane == 0u)
            {
                if (ordered_kpar)
                {
                    while (splits_committed < kb)
                    {
                        total_acc = __fadd_rn(total_acc, 0.0f);
                        ++splits_committed;
                    }
                    return total_acc;
                }
                return __fmul_rn(1.0f, split_acc);
            }
            return 0.0f;
        }

        // =====================================================================
        // Kernel 1: Hot Coalesced Streaming Q4_0_L2opt Pass 1 + Norm + Argmax
        // =====================================================================
        __global__ __launch_bounds__(128, 6) void lmHeadShadowPass1Kernel(
            const int8_t *__restrict__ d_A_int8,
            const float *__restrict__ d_scales_A,
            LMHeadShadowDeviceView shadow,
            LMHeadShadowLaunchWorkspace ws)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned n = static_cast<unsigned>(shadow.N);
            const unsigned bpr = static_cast<unsigned>(shadow.blocks_per_row);
            const unsigned num_tiles = (n + 127u) >> 7;

            __shared__ alignas(16) int4 s_a[kPass1ChunkBlocks * 2];
            __shared__ float s_scale[kPass1ChunkBlocks];
            __shared__ int32_t s_asum8[kPass1ChunkBlocks];
            __shared__ double s_warp_a2[4];
            __shared__ float s_anorm;
            __shared__ float s_warp_v[4];
            __shared__ int32_t s_warp_i[4];
            __shared__ uint32_t s_is_last;

            // Step 1: Compute exact FP64 outward-rounded ||a||_2 of blk32-Q8 activation AND
            // preload chunk 0 (up to 80 blocks -> all of K=2560 loaded once per CTA!).
            double local_a2 = 0.0;
            const bool fits_single_chunk = (bpr <= static_cast<unsigned>(kPass1ChunkBlocks));
            for (unsigned b = tid; b < bpr; b += 128u)
            {
                const int4 *a4 = reinterpret_cast<const int4 *>(d_A_int8 + b * 32u);
                const int4 al = __ldg(a4);
                const int4 ah = __ldg(a4 + 1);
                const float sb = __ldg(d_scales_A + b);

                int32_t sq = __dp4a(al.x, al.x, 0);
                sq = __dp4a(al.y, al.y, sq);
                sq = __dp4a(al.z, al.z, sq);
                sq = __dp4a(al.w, al.w, sq);
                sq = __dp4a(ah.x, ah.x, sq);
                sq = __dp4a(ah.y, ah.y, sq);
                sq = __dp4a(ah.z, ah.z, sq);
                sq = __dp4a(ah.w, ah.w, sq);
                const double sbd = static_cast<double>(sb);
                local_a2 += (sbd * sbd) * static_cast<double>(sq);

                if (b < static_cast<unsigned>(kPass1ChunkBlocks))
                {
                    s_a[b * 2u] = al;
                    s_a[b * 2u + 1u] = ah;
                    s_scale[b] = sb;
                    int32_t sm = __dp4a(0x01010101, al.x, 0);
                    sm = __dp4a(0x01010101, al.y, sm);
                    sm = __dp4a(0x01010101, al.z, sm);
                    sm = __dp4a(0x01010101, al.w, sm);
                    sm = __dp4a(0x01010101, ah.x, sm);
                    sm = __dp4a(0x01010101, ah.y, sm);
                    sm = __dp4a(0x01010101, ah.z, sm);
                    sm = __dp4a(0x01010101, ah.w, sm);
                    s_asum8[b] = sm << 3;
                }
            }
            const double w_a2 = warpSumF64(local_a2);
            if (lane == 0u)
                s_warp_a2[warp] = w_a2;
            __syncthreads();

            if (tid == 0u)
            {
                const double tot_a2 = s_warp_a2[0] + s_warp_a2[1] + s_warp_a2[2] + s_warp_a2[3];
                float anorm = 0.0f;
                if (!isfinite(tot_a2))
                {
                    anorm = __uint_as_float(0x7fc00000u); // qNaN -> keeps all rows for native Pass 2.
                }
                else if (tot_a2 > 0.0)
                {
                    // Exact FP64 sqrt + hardware round-upward to FP32 (immune to --use_fast_math / --ftz=true).
                    anorm = __double2float_ru(sqrt(tot_a2) * (1.0 + 1e-6));
                }
                s_anorm = anorm;
                if (blockIdx.x == 0u)
                    ws.d_control[kLMHeadShadowCtrlActNormBits] = __float_as_uint(anorm);
            }
            __syncthreads();
            const float anorm = s_anorm;

            float best_val = -FLT_MAX;
            int32_t best_idx = INT_MAX;

            const auto *qs_u4 = reinterpret_cast<const uint4 *>(shadow.shadow_q4_qs);

#pragma unroll 1
            for (unsigned tile = blockIdx.x; tile < num_tiles; tile += gridDim.x)
            {
                const unsigned col = tile * 128u + tid;
                const bool valid_col = (col < n);
                float z_hat = 0.0f;

                if (fits_single_chunk)
                {
                    if (valid_col && bpr > 0u)
                    {
                        uint4 cur_q = ldGlobalCsV4(qs_u4 + col);
                        uint16_t cur_d = ldGlobalCsU16(shadow.shadow_q4_ds + col);

#pragma unroll 1
                        for (unsigned b = 0u; b < bpr; ++b)
                        {
                            uint4 next_q{};
                            uint16_t next_d = 0u;
                            const unsigned bn = b + 1u;
                            if (bn < bpr)
                            {
                                const std::size_t off_n = static_cast<std::size_t>(bn) * n + col;
                                next_q = ldGlobalCsV4(qs_u4 + off_n);
                                next_d = ldGlobalCsU16(shadow.shadow_q4_ds + off_n);
                            }

                            const int4 al = s_a[b * 2u];
                            const int4 ah = s_a[b * 2u + 1u];

                            int32_t d = __dp4a(static_cast<int32_t>(cur_q.x & 0x0F0F0F0Fu), al.x, 0);
                            d = __dp4a(static_cast<int32_t>(cur_q.y & 0x0F0F0F0Fu), al.y, d);
                            d = __dp4a(static_cast<int32_t>(cur_q.z & 0x0F0F0F0Fu), al.z, d);
                            d = __dp4a(static_cast<int32_t>(cur_q.w & 0x0F0F0F0Fu), al.w, d);
                            d = __dp4a(static_cast<int32_t>((cur_q.x >> 4) & 0x0F0F0F0Fu), ah.x, d);
                            d = __dp4a(static_cast<int32_t>((cur_q.y >> 4) & 0x0F0F0F0Fu), ah.y, d);
                            d = __dp4a(static_cast<int32_t>((cur_q.z >> 4) & 0x0F0F0F0Fu), ah.z, d);
                            d = __dp4a(static_cast<int32_t>((cur_q.w >> 4) & 0x0F0F0F0Fu), ah.w, d);
                            d -= s_asum8[b];

                            const float dw = __half2float(__ushort_as_half(cur_d));
                            z_hat = __fadd_rn(
                                z_hat,
                                __fmul_rn(__fmul_rn(static_cast<float>(d), dw), s_scale[b]));

                            cur_q = next_q;
                            cur_d = next_d;
                        }
                    }
                }
                else
                {
                    // Arbitrary K > 2560 chunked path (zero spills, fixed 3.2 KB SMEM).
                    for (unsigned b0 = 0u; b0 < bpr; b0 += static_cast<unsigned>(kPass1ChunkBlocks))
                    {
                        const unsigned chunk_n = min(static_cast<unsigned>(kPass1ChunkBlocks), bpr - b0);
                        if (tid < chunk_n)
                        {
                            const unsigned bg = b0 + tid;
                            const int4 *a4 = reinterpret_cast<const int4 *>(d_A_int8 + bg * 32u);
                            const int4 al = __ldg(a4);
                            const int4 ah = __ldg(a4 + 1);
                            s_a[tid * 2u] = al;
                            s_a[tid * 2u + 1u] = ah;
                            s_scale[tid] = __ldg(d_scales_A + bg);
                            int32_t sm = __dp4a(0x01010101, al.x, 0);
                            sm = __dp4a(0x01010101, al.y, sm);
                            sm = __dp4a(0x01010101, al.z, sm);
                            sm = __dp4a(0x01010101, al.w, sm);
                            sm = __dp4a(0x01010101, ah.x, sm);
                            sm = __dp4a(0x01010101, ah.y, sm);
                            sm = __dp4a(0x01010101, ah.z, sm);
                            sm = __dp4a(0x01010101, ah.w, sm);
                            s_asum8[tid] = sm << 3;
                        }
                        __syncthreads();

                        if (valid_col)
                        {
#pragma unroll 1
                            for (unsigned bl = 0u; bl < chunk_n; ++bl)
                            {
                                const std::size_t off = static_cast<std::size_t>(b0 + bl) * n + col;
                                const uint4 q = ldGlobalCsV4(qs_u4 + off);
                                const uint16_t dh = ldGlobalCsU16(shadow.shadow_q4_ds + off);
                                const int4 al = s_a[bl * 2u];
                                const int4 ah = s_a[bl * 2u + 1u];

                                int32_t d = __dp4a(static_cast<int32_t>(q.x & 0x0F0F0F0Fu), al.x, 0);
                                d = __dp4a(static_cast<int32_t>(q.y & 0x0F0F0F0Fu), al.y, d);
                                d = __dp4a(static_cast<int32_t>(q.z & 0x0F0F0F0Fu), al.z, d);
                                d = __dp4a(static_cast<int32_t>(q.w & 0x0F0F0F0Fu), al.w, d);
                                d = __dp4a(static_cast<int32_t>((q.x >> 4) & 0x0F0F0F0Fu), ah.x, d);
                                d = __dp4a(static_cast<int32_t>((q.y >> 4) & 0x0F0F0F0Fu), ah.y, d);
                                d = __dp4a(static_cast<int32_t>((q.z >> 4) & 0x0F0F0F0Fu), ah.z, d);
                                d = __dp4a(static_cast<int32_t>((q.w >> 4) & 0x0F0F0F0Fu), ah.w, d);
                                d -= s_asum8[bl];

                                const float dw = __half2float(__ushort_as_half(dh));
                                z_hat = __fadd_rn(
                                    z_hat,
                                    __fmul_rn(__fmul_rn(static_cast<float>(d), dw), s_scale[bl]));
                            }
                        }
                        __syncthreads();
                    }
                }

                if (valid_col)
                {
                    const float r = __half2float(__ushort_as_half(ldGlobalCsU16(shadow.shadow_radii + col)));
                    // Hardware round-upward upper bound (strictly >= exact z_hat + r * anorm even under --use_fast_math).
                    const float ub = __fadd_ru(z_hat, __fmul_ru(r, anorm));
                    ws.d_ub[col] = ub;
                    updateBestPair(best_val, best_idx, z_hat, static_cast<int32_t>(col));
                }
            }

            // CTA-level argmax reduction -> global last-CTA self-resetting publish
            warpReduceBestPair(best_val, best_idx);
            if (lane == 0u)
            {
                s_warp_v[warp] = best_val;
                s_warp_i[warp] = best_idx;
            }
            __syncthreads();

            if (tid == 0u)
            {
                float cta_v = s_warp_v[0];
                int32_t cta_i = s_warp_i[0];
                for (int w = 1; w < 4; ++w)
                    updateBestPair(cta_v, cta_i, s_warp_v[w], s_warp_i[w]);
                ws.d_partial_vals[blockIdx.x] = cta_v;
                ws.d_partial_idxs[blockIdx.x] = cta_i;
                __threadfence();
                const uint32_t arrived = atomicAdd(&ws.d_control[kLMHeadShadowCtrlPass1RetireCtr], 1u) + 1u;
                s_is_last = (arrived == gridDim.x) ? 1u : 0u;
            }
            __syncthreads();

            if (s_is_last)
            {
                float gv = -FLT_MAX;
                int32_t gi = INT_MAX;
                for (unsigned p = tid; p < gridDim.x; p += 128u)
                    updateBestPair(gv, gi, ws.d_partial_vals[p], ws.d_partial_idxs[p]);
                warpReduceBestPair(gv, gi);
                if (lane == 0u)
                {
                    s_warp_v[warp] = gv;
                    s_warp_i[warp] = gi;
                }
                __syncthreads();
                if (tid == 0u)
                {
                    float fv = s_warp_v[0];
                    int32_t fi = s_warp_i[0];
                    for (int w = 1; w < 4; ++w)
                        updateBestPair(fv, fi, s_warp_v[w], s_warp_i[w]);
                    const uint32_t safe_seed =
                        (fi >= 0 && fi < shadow.N) ? static_cast<uint32_t>(fi) : 0u;
                    ws.d_control[kLMHeadShadowCtrlSeedLocalIdx] = safe_seed;
                    ws.d_control[kLMHeadShadowCtrlPass1RetireCtr] = 0u;
                }
            }
        }

        // =====================================================================
        // Kernel 2: 1-CTA Exact 0-ULP Native Seed 1 Evaluation
        // =====================================================================
        template <bool IsQ8, bool IsCoded>
        __global__ __launch_bounds__(32, 1) void lmHeadShadowSeed1Kernel(
            const int8_t *__restrict__ d_A_int8,
            const float *__restrict__ d_scales_A,
            LMHeadShadowDeviceView shadow,
            LMHeadShadowLaunchWorkspace ws,
            int kb,
            bool ordered_kpar,
            int vocab_offset,
            float *__restrict__ d_seed_pair_out)
        {
            __shared__ float s_blk[32];
            const int row = static_cast<int>(ws.d_control[kLMHeadShadowCtrlSeedLocalIdx]);
            const int safe_row = (row >= 0 && row < shadow.N) ? row : 0;

            const float seed_val = evalRowMajorNativeRowExact<IsQ8, IsCoded>(
                safe_row, d_A_int8, d_scales_A, shadow, kb, ordered_kpar, s_blk);

            if (threadIdx.x == 0u)
            {
                const int32_t global_id = vocab_offset + safe_row;
                ws.d_control[kLMHeadShadowCtrlSurvivorCount] = 0u;
                ws.d_control[kLMHeadShadowCtrlSeedTauBits] = __float_as_uint(seed_val);
                ws.d_control[kLMHeadShadowCtrlSeedGlobalIdx] = static_cast<uint32_t>(global_id);
                d_seed_pair_out[0] = seed_val;
                d_seed_pair_out[1] = __int_as_float(global_id);
            }
        }

        // =====================================================================
        // Kernel 3: Vectorized Warp-Aggregated Survivor Compaction
        // =====================================================================
        __global__ __launch_bounds__(256, 4) void lmHeadShadowCompactKernel(
            const float *__restrict__ d_gathered_seed_pairs,
            int seed_participants,
            int gather_offset_floats,
            int N,
            const float *__restrict__ d_ub,
            int32_t *__restrict__ d_survivor_ids,
            uint32_t *__restrict__ d_control)
        {
            const unsigned lane = threadIdx.x & 31u;
            const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
            const unsigned stride = gridDim.x * blockDim.x;

            // Compute exact global seed cutoff tau_global across all seed_participants.
            float tau_global = -FLT_MAX;
            bool any_nonfinite = (seed_participants <= 0);
            for (int r = 0; r < seed_participants; ++r)
            {
                const float v = __ldg(d_gathered_seed_pairs + gather_offset_floats + 2 * r);
                if (!isfinite(v))
                {
                    any_nonfinite = true;
                }
                else if (v > tau_global)
                {
                    tau_global = v;
                }
            }
            const bool keep_all = any_nonfinite || !isfinite(tau_global);

            const unsigned n_vec4 = static_cast<unsigned>(N) >> 2;
            const auto *ub4 = reinterpret_cast<const float4 *>(d_ub);
            const uint32_t lane_lt_mask = (1u << lane) - 1u;

            auto emit_warp_survivors = [&](bool keep, int32_t col_id) __attribute__((always_inline)) {
                const uint32_t mask = __ballot_sync(0xffffffffu, keep);
                if (mask != 0u)
                {
                    const int leader = __ffs(static_cast<int>(mask)) - 1;
                    uint32_t base = 0u;
                    if (static_cast<int>(lane) == leader)
                        base = atomicAdd(&d_control[kLMHeadShadowCtrlSurvivorCount], __popc(mask));
                    base = __shfl_sync(0xffffffffu, base, leader);
                    if (keep)
                        d_survivor_ids[base + __popc(mask & lane_lt_mask)] = col_id;
                }
            };

            // Round loop limit up to a full warp multiple so every warp executes __ballot_sync(0xffffffffu)
            // with all 32 lanes active even when (N / 4) is not a multiple of 32.
            const unsigned n_vec4_warp_aligned = (n_vec4 + 31u) & ~31u;
            for (unsigned idx4 = tid; idx4 < n_vec4_warp_aligned; idx4 += stride)
            {
                const bool in_bounds = (idx4 < n_vec4);
                const float4 u = in_bounds ? ub4[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                const int32_t base_col = static_cast<int32_t>(idx4 << 2);
                emit_warp_survivors(in_bounds && (keep_all || !(u.x < tau_global)), base_col + 0);
                emit_warp_survivors(in_bounds && (keep_all || !(u.y < tau_global)), base_col + 1);
                emit_warp_survivors(in_bounds && (keep_all || !(u.z < tau_global)), base_col + 2);
                emit_warp_survivors(in_bounds && (keep_all || !(u.w < tau_global)), base_col + 3);
            }

            // Scalar tail for N % 4 != 0
            const unsigned tail_start = n_vec4 << 2;
            if (tid < 32u && tail_start < static_cast<unsigned>(N))
            {
                const unsigned col = tail_start + lane;
                const bool in_bounds = (col < static_cast<unsigned>(N));
                const bool keep = in_bounds && (keep_all || !(d_ub[col] < tau_global));
                emit_warp_survivors(keep, static_cast<int32_t>(col));
            }
        }

        // =====================================================================
        // Kernel 4: Bounded Persistent Exact 0-ULP Native Row-Major Pass 2
        // =====================================================================
        template <bool IsQ8, bool IsCoded>
        __global__ __launch_bounds__(128, 6) void lmHeadShadowPass2Kernel(
            const int8_t *__restrict__ d_A_int8,
            const float *__restrict__ d_scales_A,
            LMHeadShadowDeviceView shadow,
            LMHeadShadowLaunchWorkspace ws,
            int kb,
            bool ordered_kpar,
            int vocab_offset,
            float *__restrict__ d_final_pair_out)
        {
            const unsigned tid = threadIdx.x;
            const unsigned warp = tid >> 5;
            const unsigned lane = tid & 31u;
            const unsigned global_warp = blockIdx.x * 4u + warp;
            const unsigned total_warps = gridDim.x * 4u;

            __shared__ float s_blk[4][32];
            __shared__ float s_warp_v[4];
            __shared__ int32_t s_warp_i[4];
            __shared__ uint32_t s_is_last;

            const int survivor_count = static_cast<int>(ws.d_control[kLMHeadShadowCtrlSurvivorCount]);
            float best_v = -FLT_MAX;
            int32_t best_i = INT_MAX;

            // Seed CTA 0 warp 0 lane 0 with the exact Seed 1 native pair so S == 0 on non-winning
            // shards still publishes a genuine exact score <= tau_global, while NaN inputs still
            // match 1-pass (-FLT_MAX, INT_MAX) via updateBestPair's strict comparison.
            if (global_warp == 0u && lane == 0u)
            {
                const float seed_v = __uint_as_float(ws.d_control[kLMHeadShadowCtrlSeedTauBits]);
                const int32_t seed_gid = static_cast<int32_t>(ws.d_control[kLMHeadShadowCtrlSeedGlobalIdx]);
                updateBestPair(best_v, best_i, seed_v, seed_gid);
            }

            for (int idx = static_cast<int>(global_warp); idx < survivor_count; idx += static_cast<int>(total_warps))
            {
                const int row = ws.d_survivor_ids[idx];
                const float val = evalRowMajorNativeRowExact<IsQ8, IsCoded>(
                    row, d_A_int8, d_scales_A, shadow, kb, ordered_kpar, s_blk[warp]);
                if (lane == 0u)
                    updateBestPair(best_v, best_i, val, vocab_offset + row);
            }

            if (lane == 0u)
            {
                s_warp_v[warp] = best_v;
                s_warp_i[warp] = best_i;
            }
            __syncthreads();

            if (tid == 0u)
            {
                float cta_v = s_warp_v[0];
                int32_t cta_i = s_warp_i[0];
                for (int w = 1; w < 4; ++w)
                    updateBestPair(cta_v, cta_i, s_warp_v[w], s_warp_i[w]);
                ws.d_partial_vals[blockIdx.x] = cta_v;
                ws.d_partial_idxs[blockIdx.x] = cta_i;
                __threadfence();
                const uint32_t arrived = atomicAdd(&ws.d_control[kLMHeadShadowCtrlPass2RetireCtr], 1u) + 1u;
                s_is_last = (arrived == gridDim.x) ? 1u : 0u;
            }
            __syncthreads();

            if (s_is_last)
            {
                float gv = -FLT_MAX;
                int32_t gi = INT_MAX;
                for (unsigned p = tid; p < gridDim.x; p += 128u)
                    updateBestPair(gv, gi, ws.d_partial_vals[p], ws.d_partial_idxs[p]);
                warpReduceBestPair(gv, gi);
                if (lane == 0u)
                {
                    s_warp_v[warp] = gv;
                    s_warp_i[warp] = gi;
                }
                __syncthreads();
                if (tid == 0u)
                {
                    float fv = s_warp_v[0];
                    int32_t fi = s_warp_i[0];
                    for (int w = 1; w < 4; ++w)
                        updateBestPair(fv, fi, s_warp_v[w], s_warp_i[w]);
                    d_final_pair_out[0] = fv;
                    d_final_pair_out[1] = __int_as_float(fi);
                    ws.d_control[kLMHeadShadowCtrlPass2RetireCtr] = 0u;
                }
            }
        }

        inline bool validateStream(void *raw_stream, cudaStream_t &out_stream) noexcept
        {
            out_stream = static_cast<cudaStream_t>(raw_stream);
            return out_stream != nullptr &&
                   out_stream != cudaStreamLegacy &&
                   out_stream != cudaStreamPerThread;
        }

        inline bool queryCanonicalShadowSchedule(
            const LMHeadShadowDeviceView &shadow,
            int cuda_device_id,
            int &out_num_sms,
            int &out_kb,
            bool &out_ordered_kpar) noexcept
        {
            const auto &hw = llaminar2::cudaHardwareMetadata().at(cuda_device_id);
            out_num_sms = std::max(1, hw.sm_count);
            int ordered_kpar = 0;
            int kb_capped = 0;
            if (!cudaNativeQuantisedGemvTuned_queryCanonicalM1Schedule(
                    shadow.arithmetic_policy_codebook_id,
                    shadow.N,
                    shadow.K,
                    out_num_sms,
                    &ordered_kpar,
                    &kb_capped) ||
                kb_capped <= 0)
            {
                return false;
            }
            out_kb = kb_capped;
            out_ordered_kpar = (ordered_kpar != 0);
            return true;
        }
    } // namespace

    bool cudaLMHeadShadow_buildWeights(
        const std::uint8_t *src_payload,
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &src_meta,
        const ::llaminar2::LMHeadShadowMutableDeviceView &dst,
        int cuda_device_id,
        void *raw_stream)
    {
        cudaStream_t stream = nullptr;
        if (!validateStream(raw_stream, stream) ||
            !src_payload || !src_meta.primary ||
            !dst.asConstView().valid() || cuda_device_id < 0)
        {
            return false;
        }
        if (dst.native_codebook_id == kLMHeadShadowCodebookQ6_K && !src_meta.secondary)
            return false;

        if (cudaSetDevice(cuda_device_id) != cudaSuccess)
            return false;

        const auto &hw = llaminar2::cudaHardwareMetadata().at(cuda_device_id);
        const int num_sms = std::max(1, hw.sm_count);

        const std::size_t total_blocks =
            static_cast<std::size_t>(dst.N) * static_cast<std::size_t>(dst.blocks_per_row);
        const unsigned transpose_grid = static_cast<unsigned>(
            std::min<std::size_t>((total_blocks + 255u) >> 8, static_cast<std::size_t>(num_sms) * 8u));
        transposeNativeToRowMajorKernel<<<std::max(1u, transpose_grid), 256u, 0u, stream>>>(
            src_payload, src_meta, dst);
        if (cudaGetLastError() != cudaSuccess)
            return false;

        const unsigned build_grid = static_cast<unsigned>((dst.N + 3) / 4);
        buildQ4L2OptShadowAndRadiiKernel<<<std::max(1u, build_grid), 128u, 0u, stream>>>(dst);
        return cudaGetLastError() == cudaSuccess;
    }

    int cudaLMHeadShadow_pass1AndSeed1(
        const std::int8_t *d_A_int8,
        const float *d_scales_A,
        const ::llaminar2::LMHeadShadowDeviceView &shadow,
        const ::llaminar2::LMHeadShadowLaunchWorkspace &ws,
        int vocab_offset,
        float *d_seed_pair_out,
        int cuda_device_id,
        void *raw_stream)
    {
        cudaStream_t stream = nullptr;
        if (!validateStream(raw_stream, stream) ||
            !d_A_int8 || !d_scales_A || !shadow.valid() || !ws.valid() ||
            vocab_offset < 0 || !d_seed_pair_out || cuda_device_id < 0)
        {
            return -1;
        }

        int num_sms = 1;
        int kb = 1;
        bool ordered_kpar = false;
        if (!queryCanonicalShadowSchedule(shadow, cuda_device_id, num_sms, kb, ordered_kpar))
            return 0;

        if (cudaSetDevice(cuda_device_id) != cudaSuccess)
            return -1;

        const int num_tiles = (shadow.N + 127) / 128;
        const int pass1_grid = std::max(1, std::min(num_tiles, std::min(num_sms * 6, ws.partial_capacity)));
        lmHeadShadowPass1Kernel<<<static_cast<unsigned>(pass1_grid), 128u, 0u, stream>>>(
            d_A_int8, d_scales_A, shadow, ws);
        if (cudaGetLastError() != cudaSuccess)
            return -1;

        if (shadow.native_codebook_id == kLMHeadShadowCodebookQ8_0)
        {
            lmHeadShadowSeed1Kernel<true, false><<<1u, 32u, 0u, stream>>>(
                d_A_int8, d_scales_A, shadow, ws, kb, ordered_kpar, vocab_offset, d_seed_pair_out);
        }
        else if (shadow.native_meta_coded)
        {
            lmHeadShadowSeed1Kernel<false, true><<<1u, 32u, 0u, stream>>>(
                d_A_int8, d_scales_A, shadow, ws, kb, ordered_kpar, vocab_offset, d_seed_pair_out);
        }
        else
        {
            lmHeadShadowSeed1Kernel<false, false><<<1u, 32u, 0u, stream>>>(
                d_A_int8, d_scales_A, shadow, ws, kb, ordered_kpar, vocab_offset, d_seed_pair_out);
        }
        return (cudaGetLastError() == cudaSuccess) ? 1 : -1;
    }

    int cudaLMHeadShadow_compactAndRefine(
        const std::int8_t *d_A_int8,
        const float *d_scales_A,
        const float *d_gathered_seed_pairs,
        int seed_participants,
        int gather_offset_floats,
        const ::llaminar2::LMHeadShadowDeviceView &shadow,
        const ::llaminar2::LMHeadShadowLaunchWorkspace &ws,
        int vocab_offset,
        float *d_final_pair_out,
        int cuda_device_id,
        void *raw_stream)
    {
        cudaStream_t stream = nullptr;
        if (!validateStream(raw_stream, stream) ||
            !d_A_int8 || !d_scales_A || !d_gathered_seed_pairs ||
            seed_participants < 1 || gather_offset_floats < 0 ||
            !shadow.valid() || !ws.valid() ||
            vocab_offset < 0 || !d_final_pair_out || cuda_device_id < 0)
        {
            return -1;
        }

        int num_sms = 1;
        int kb = 1;
        bool ordered_kpar = false;
        if (!queryCanonicalShadowSchedule(shadow, cuda_device_id, num_sms, kb, ordered_kpar))
            return 0;

        if (cudaSetDevice(cuda_device_id) != cudaSuccess)
            return -1;

        const int compact_grid = std::max(1, std::min((shadow.N + 1023) / 1024, num_sms * 4));
        lmHeadShadowCompactKernel<<<static_cast<unsigned>(compact_grid), 256u, 0u, stream>>>(
            d_gathered_seed_pairs,
            seed_participants,
            gather_offset_floats,
            shadow.N,
            ws.d_ub,
            ws.d_survivor_ids,
            ws.d_control);
        if (cudaGetLastError() != cudaSuccess)
            return -1;

        const int pass2_grid = std::max(1, std::min(num_sms * 2, ws.partial_capacity));
        if (shadow.native_codebook_id == kLMHeadShadowCodebookQ8_0)
        {
            lmHeadShadowPass2Kernel<true, false><<<static_cast<unsigned>(pass2_grid), 128u, 0u, stream>>>(
                d_A_int8, d_scales_A, shadow, ws, kb, ordered_kpar, vocab_offset, d_final_pair_out);
        }
        else if (shadow.native_meta_coded)
        {
            lmHeadShadowPass2Kernel<false, true><<<static_cast<unsigned>(pass2_grid), 128u, 0u, stream>>>(
                d_A_int8, d_scales_A, shadow, ws, kb, ordered_kpar, vocab_offset, d_final_pair_out);
        }
        else
        {
            lmHeadShadowPass2Kernel<false, false><<<static_cast<unsigned>(pass2_grid), 128u, 0u, stream>>>(
                d_A_int8, d_scales_A, shadow, ws, kb, ordered_kpar, vocab_offset, d_final_pair_out);
        }
        return (cudaGetLastError() == cudaSuccess) ? 1 : -1;
    }

} // namespace llaminar2::cuda
