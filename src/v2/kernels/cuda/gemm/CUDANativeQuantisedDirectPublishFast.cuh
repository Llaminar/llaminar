/**
 * @file CUDANativeQuantisedDirectPublishFast.cuh
 * @brief Zero-SMEM, direct-register `mma.sync.m16n8k32.s8` DirectPublish fast path
 *        for hot LMHead/dense codebooks (`Q6_K=8`, `Q8_0=19`, `Q5_K=7`, strict 0-ULP!).
 *
 * Eliminates `shared_a`, `shared_b`, `ldmatrix`, `shared_primary/secondary`, both
 * per-block `__syncwarp()` barriers, and per-block `loadBlockMetadata` basic-block splits,
 * replacing them with:
 * - Hoisted compile-time `NativeQuantisedMetadataReadForm` (`CodedByteAligned` / `Coded` / `PerBlock`).
 * - Continuous 1-block-ahead streaming `ld.global.cs` weight prefetch across all `kb` splits.
 * - Lanes-`0..7`-only scale decoding + warp shuffle (`8x` fewer scale decodes).
 * - `has_hi = (tile_m > 8)` guard (skips 50% of activation loads and FP32 updates for `M <= 8`).
 * - Exact canonical `split_index = 0..kb-1` `__fadd_rn` / `__fmul_rn(alpha, ...)` + `beta`/`d_bias` contract.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/NativeQuantisedScaleLoad.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace llaminar2::cuda_native_quantised_dp_fast
{
    __device__ __forceinline__ uint32_t dpExpandQ6HighByte(uint32_t b)
    {
        return ((b & 0x03u) << 4) | ((b & 0x0Cu) << 10) |
               ((b & 0x30u) << 16) | ((b & 0xC0u) << 22);
    }

    __device__ __forceinline__ void dpMmaM16N8K32(int32_t d[4], const uint32_t a[4], const uint32_t b[2])
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile(
            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
        (void)d; (void)a; (void)b;
#endif
    }

    template <uint8_t CB, class Rows>
    __device__ __forceinline__ void runDirectPublishFast(
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload,
        const ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes &d_meta,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias,
        int N,
        int K,
        int kb,
        float alpha,
        float beta,
        Rows rows)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        constexpr int kRows = 16;
        constexpr int kColumns = 8;
        constexpr int kWarpsPerBlock = 4;
        const unsigned warp = threadIdx.x >> 5;
        const unsigned lane = threadIdx.x & 31u;
        const unsigned col_base8 = static_cast<unsigned>((blockIdx.x * kWarpsPerBlock + static_cast<int>(warp)) * kColumns);
        if (col_base8 >= static_cast<unsigned>(N))
            return;

        const unsigned n = static_cast<unsigned>(N);
        const unsigned blocks_per_row = static_cast<unsigned>(K >> 5);
        const unsigned blocks_per_split = (blocks_per_row + static_cast<unsigned>(kb) - 1u) / static_cast<unsigned>(kb);
        const unsigned lane_row = lane >> 2;
        const unsigned kword = lane & 3u;
        const unsigned c_lo = kword * 2u;
        const unsigned c_hi = c_lo + 1u;
        const unsigned src_col = col_base8 + lane_row;
        const unsigned out_col = col_base8 + c_lo;
        const bool v_src = src_col < n;
        const bool v_lane8 = (lane < 8u) && ((col_base8 + lane) < n);
        const bool v_c0 = out_col < n;
        const bool v_c1 = (out_col + 1u) < n;
        const auto *act_w = reinterpret_cast<const uint32_t *>(d_A_int8);

        auto run_form = [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
            struct RawB
            {
                uint32_t r0, r1, r2;
                StagedBlockMetadata meta;
            };
            auto load_raw = [&](unsigned b) __attribute__((always_inline)) -> RawB {
                RawB br{};
                const std::size_t row_b = static_cast<std::size_t>(b) * n;
                if (v_lane8)
                    br.meta = loadBlockMetadataAs<CB, kForm>(d_meta, blockMajorAddress(d_meta, b, col_base8 + lane, n));
                if constexpr (CB == 19)
                {
                    if (v_src)
                    {
                        const uint32_t *wt = reinterpret_cast<const uint32_t *>(d_payload) + (row_b + src_col) * 8u + kword;
                        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(br.r0) : "l"(wt));
                        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(br.r1) : "l"(wt + 4u));
                    }
                }
                else if constexpr (CB == 8)
                {
                    if (v_src)
                    {
                        const uint32_t *p32 = reinterpret_cast<const uint32_t *>(d_payload + (row_b + src_col) * 24u);
                        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(br.r0) : "l"(p32 + kword));
                    }
                    if (v_lane8)
                    {
                        const uint32_t *p32 = reinterpret_cast<const uint32_t *>(d_payload + (row_b + col_base8 + lane) * 24u);
                        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(br.r1), "=r"(br.r2) : "l"(p32 + 4));
                    }
                }
                else if constexpr (CB == 7)
                {
                    if (v_src)
                    {
                        const uint32_t *p32 = reinterpret_cast<const uint32_t *>(d_payload + (row_b + src_col) * 20u);
                        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(br.r0) : "l"(p32 + kword));
                    }
                    if (v_lane8)
                    {
                        const uint32_t *p32 = reinterpret_cast<const uint32_t *>(d_payload + (row_b + col_base8 + lane) * 20u);
                        asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(br.r1) : "l"(p32 + 4));
                    }
                }
                return br;
            };

            ::llaminar2::ProjectionWorkCursor rowWork(rows, static_cast<int>(blockIdx.y), static_cast<int>(gridDim.y), kRows);
            int row_base, active_m;
            while (rowWork.next(row_base, active_m))
            {
                const int tile_m = min(kRows, active_m - row_base);
                const bool has_hi = (tile_m > 8);
                const int row0 = min(row_base + static_cast<int>(lane_row), active_m - 1);
                const int row1 = min(row_base + static_cast<int>(lane_row) + 8, active_m - 1);
                const std::size_t ab0 = static_cast<std::size_t>(row0) * (static_cast<unsigned>(K) >> 2) + kword;
                const std::size_t ab1 = static_cast<std::size_t>(row1) * (static_cast<unsigned>(K) >> 2) + kword;
                const std::size_t sb0 = static_cast<std::size_t>(row0) * blocks_per_row;
                const std::size_t sb1 = static_cast<std::size_t>(row1) * blocks_per_row;

                float total_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                if (blocks_per_row > 0u)
                {
                    unsigned b = 0u;
#pragma unroll 1
                    for (int split_index = 0; split_index < kb; ++split_index)
                    {
                        const unsigned b_end = min(blocks_per_row, static_cast<unsigned>(split_index + 1) * blocks_per_split);
                        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
                        for (; b < b_end; ++b)
                        {
                            const RawB cur = load_raw(b);

                            float my_s0 = 0.0f, my_s1 = 0.0f;
                            (void)my_s1;
                            if (v_lane8)
                            {
                                if constexpr (CB == 8)
                                {
                                    const auto ds = native_quantised_dual_scales_rn<8>(cur.meta.primary, cur.meta.secondary);
                                    my_s0 = ds.low; my_s1 = ds.high;
                                }
                                else if constexpr (CB == 19)
                                {
                                    my_s0 = fp16_bits_to_float(cur.meta.primary);
                                }
                                else if constexpr (CB == 7)
                                {
                                    my_s0 = native_quantised_single_scale_rn<7>(cur.meta.primary, cur.meta.secondary);
                                    my_s1 = fp16_bits_to_float(cur.meta.secondary);
                                }
                            }

                            const unsigned a_off = b * 8u;
                            const uint32_t a[4] = {
                                __ldg(act_w + ab0 + a_off),
                                has_hi ? __ldg(act_w + ab1 + a_off) : 0u,
                                __ldg(act_w + ab0 + a_off + 4u),
                                has_hi ? __ldg(act_w + ab1 + a_off + 4u) : 0u
                            };

                            uint32_t bm[2] = {0u, 0u};
                            if constexpr (CB == 19)
                            {
                                bm[0] = cur.r0; bm[1] = cur.r1;
                            }
                            else if constexpr (CB == 8)
                            {
                                const uint32_t qhl = __shfl_sync(0xffffffffu, cur.r1, lane_row);
                                const uint32_t qhh = __shfl_sync(0xffffffffu, cur.r2, lane_row);
                                const unsigned sh8 = kword * 8u;
                                if (v_src)
                                {
                                    bm[0] = __vsub4((cur.r0 & 0x0F0F0F0Fu) | dpExpandQ6HighByte((qhl >> sh8) & 0xFFu), 0x20202020u);
                                    bm[1] = __vsub4(((cur.r0 >> 4) & 0x0F0F0F0Fu) | dpExpandQ6HighByte((qhh >> sh8) & 0xFFu), 0x20202020u);
                                }
                            }
                            else if constexpr (CB == 7)
                            {
                                const uint32_t qh = __shfl_sync(0xffffffffu, cur.r1, lane_row);
                                const unsigned sh4 = kword * 4u;
                                if (v_src)
                                {
                                    bm[0] = (cur.r0 & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> sh4) & 0xFu);
                                    bm[1] = ((cur.r0 >> 4) & 0x0F0F0F0Fu) | ::llaminar2::native_quantised::q5HighBitsToPackedBytes((qh >> (sh4 + 16u)) & 0xFu);
                                }
                            }

                            int32_t dot_lo[4] = {0, 0, 0, 0}, dot_hi[4] = {0, 0, 0, 0};
                            (void)dot_hi;
                            if constexpr (CB == 8)
                            {
                                const uint32_t bl[2] = {bm[0], 0u}, bh[2] = {0u, bm[1]};
                                dpMmaM16N8K32(dot_lo, a, bl);
                                dpMmaM16N8K32(dot_hi, a, bh);
                            }
                            else
                            {
                                dpMmaM16N8K32(dot_lo, a, bm);
                            }

                            const float ws0_lo = __shfl_sync(0xffffffffu, my_s0, c_lo);
                            const float ws1_lo = __shfl_sync(0xffffffffu, my_s0, c_hi);
                            const float sc0 = __ldg(d_scales_A + sb0 + b);
                            const float sc1 = has_hi ? __ldg(d_scales_A + sb1 + b) : 0.0f;

                            if constexpr (CB == 8)
                            {
                                const float ws0_hi = __shfl_sync(0xffffffffu, my_s1, c_lo);
                                const float ws1_hi = __shfl_sync(0xffffffffu, my_s1, c_hi);
                                if (v_c0)
                                {
                                    acc[0] = __fadd_rn(acc[0], ::llaminar2::device_native_quantised_contract::dualScaleBlock(dot_lo[0], dot_hi[0], ws0_lo, ws0_hi, sc0));
                                    if (has_hi) acc[2] = __fadd_rn(acc[2], ::llaminar2::device_native_quantised_contract::dualScaleBlock(dot_lo[2], dot_hi[2], ws0_lo, ws0_hi, sc1));
                                }
                                if (v_c1)
                                {
                                    acc[1] = __fadd_rn(acc[1], ::llaminar2::device_native_quantised_contract::dualScaleBlock(dot_lo[1], dot_hi[1], ws1_lo, ws1_hi, sc0));
                                    if (has_hi) acc[3] = __fadd_rn(acc[3], ::llaminar2::device_native_quantised_contract::dualScaleBlock(dot_lo[3], dot_hi[3], ws1_lo, ws1_hi, sc1));
                                }
                            }
                            else if constexpr (CB == 19)
                            {
                                if (v_c0)
                                {
                                    acc[0] = __fadd_rn(acc[0], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot_lo[0], ws0_lo, sc0));
                                    if (has_hi) acc[2] = __fadd_rn(acc[2], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot_lo[2], ws0_lo, sc1));
                                }
                                if (v_c1)
                                {
                                    acc[1] = __fadd_rn(acc[1], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot_lo[1], ws1_lo, sc0));
                                    if (has_hi) acc[3] = __fadd_rn(acc[3], ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot_lo[3], ws1_lo, sc1));
                                }
                            }
                            else if constexpr (CB == 7)
                            {
                                const float wm0 = __shfl_sync(0xffffffffu, my_s1, c_lo);
                                const float wm1 = __shfl_sync(0xffffffffu, my_s1, c_hi);
                                {
                                    int32_t s = __dp4a(static_cast<int32_t>(a[0]), 0x01010101, 0) +
                                                __dp4a(static_cast<int32_t>(a[2]), 0x01010101, 0);
                                    s += __shfl_xor_sync(0xffffffffu, s, 1);
                                    s += __shfl_xor_sync(0xffffffffu, s, 2);
                                    if (v_c0)
                                    {
                                        float c = ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot_lo[0], ws0_lo, sc0);
                                        c = ::llaminar2::device_native_quantised_contract::accumulate(
                                            c, ::llaminar2::device_native_quantised_contract::singleScaleCorrection(s, wm0, sc0));
                                        acc[0] = __fadd_rn(acc[0], c);
                                    }
                                    if (v_c1)
                                    {
                                        float c = ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot_lo[1], ws1_lo, sc0);
                                        c = ::llaminar2::device_native_quantised_contract::accumulate(
                                            c, ::llaminar2::device_native_quantised_contract::singleScaleCorrection(s, wm1, sc0));
                                        acc[1] = __fadd_rn(acc[1], c);
                                    }
                                }
                                if (has_hi)
                                {
                                    int32_t s = __dp4a(static_cast<int32_t>(a[1]), 0x01010101, 0) +
                                                __dp4a(static_cast<int32_t>(a[3]), 0x01010101, 0);
                                    s += __shfl_xor_sync(0xffffffffu, s, 1);
                                    s += __shfl_xor_sync(0xffffffffu, s, 2);
                                    if (v_c0)
                                    {
                                        float c = ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot_lo[2], ws0_lo, sc1);
                                        c = ::llaminar2::device_native_quantised_contract::accumulate(
                                            c, ::llaminar2::device_native_quantised_contract::singleScaleCorrection(s, wm0, sc1));
                                        acc[2] = __fadd_rn(acc[2], c);
                                    }
                                    if (v_c1)
                                    {
                                        float c = ::llaminar2::device_native_quantised_contract::singleScaleBlock(dot_lo[3], ws1_lo, sc1);
                                        c = ::llaminar2::device_native_quantised_contract::accumulate(
                                            c, ::llaminar2::device_native_quantised_contract::singleScaleCorrection(s, wm1, sc1));
                                        acc[3] = __fadd_rn(acc[3], c);
                                    }
                                }
                            }
                        }
                        total_acc[0] = __fadd_rn(total_acc[0], __fmul_rn(alpha, acc[0]));
                        total_acc[1] = __fadd_rn(total_acc[1], __fmul_rn(alpha, acc[1]));
                        if (has_hi)
                        {
                            total_acc[2] = __fadd_rn(total_acc[2], __fmul_rn(alpha, acc[2]));
                            total_acc[3] = __fadd_rn(total_acc[3], __fmul_rn(alpha, acc[3]));
                        }
                    }
                }

                auto publish = [&](int r, unsigned col, float sum) __attribute__((always_inline)) {
                    const std::size_t out_idx = static_cast<std::size_t>(r) * n + col;
                    if (beta != 0.0f && d_C_existing)
                        sum = __fadd_rn(sum, __fmul_rn(beta, d_C_existing[out_idx]));
                    if (d_bias)
                        sum = __fadd_rn(sum, d_bias[col]);
                    d_C[out_idx] = sum;
                };

                const int r_lo = row_base + static_cast<int>(lane_row);
                if (r_lo < active_m)
                {
                    if (v_c0) publish(r_lo, out_col, total_acc[0]);
                    if (v_c1) publish(r_lo, out_col + 1u, total_acc[1]);
                }
                if (has_hi)
                {
                    const int r_hi = r_lo + 8;
                    if (r_hi < active_m)
                    {
                        if (v_c0) publish(r_hi, out_col, total_acc[2]);
                        if (v_c1) publish(r_hi, out_col + 1u, total_acc[3]);
                    }
                }
            }
        };

        if constexpr (::llaminar2::nativeQuantisedSuperblockCodable(CB))
        {
            if (d_meta.coded())
            {
                if constexpr (nativeQuantisedByteAlignedCodePlane(CB))
                {
                    if (d_meta.code_bit_shift == 0u)
                    {
                        run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::CodedByteAligned>{});
                        return;
                    }
                }
                run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::Coded>{});
                return;
            }
        }
        run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::PerBlock>{});
#else
        (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_C; (void)d_scales_A;
        (void)d_C_existing; (void)d_bias; (void)N; (void)K; (void)kb;
        (void)alpha; (void)beta; (void)rows;
#endif
    }

    /**
     * @brief Roofline 128-col/CTA warp-cooperative coalesced `ld.global.cs.v4.u32` Q6_K (`CB = 8`) M=1 DirectPublish (0-ULP!).
     *
     * Eliminates 24B-strided uncoalesced loads, global `kpar_partials` writes/reads, and the separate
     * `nativeQuantisedGemv_reduce` launch while preserving the exact canonical `split_index = 0..kb-1`
     * `__fadd_rn` / `__fmul_rn(alpha, acc)` reduction tree.
     *
     * Memory & SMEM layout (per warp, 32 cols × 24 B = 768 B = 48 × uint4):
     * - 1-block-ahead register-pipelined 100%-coalesced 16B streaming loads (`ld.global.cs.v4.u32`)
     *   staged into warp-private `s_pay[4][192]` (3 KB/CTA, zero `__syncthreads()`, 0 bank conflicts on
     *   both `st.shared.v4.u32` and `ld.shared.v2.u32` because `gcd(6, 32) = 2` maps each half-warp's
     *   16 lanes bijectively across all 32 banks).
     * - Superblock `sb_d` cached across 8-block runs (`8x` fewer superblock scale loads/conversions).
     */
    template <class Rows = ::llaminar2::DeviceRowRange>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
    __global__ __launch_bounds__(128, 6) void nativeQuantisedGemvDirectPublishQ6M1Coalesced(
#else
    __global__ __launch_bounds__(128, 8) void nativeQuantisedGemvDirectPublishQ6M1Coalesced(
#endif
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias,
        int N,
        int K,
        int kb,
        float alpha,
        float beta,
        Rows work)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        namespace sb = ::llaminar2::native_quantised_superblock;

        if constexpr (std::is_same_v<Rows, ::llaminar2::ProjectionRowWork>)
        {
            if (!::llaminar2::projectionWorkRowIsActiveUniform(work, 0))
                return;
        }

        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned col_base32 = static_cast<unsigned>(blockIdx.x) * 128u + warp * 32u;
        const unsigned col = col_base32 + lane;
        const unsigned n = static_cast<unsigned>(N);
        if (col_base32 >= n)
            return;

        const bool valid_col = col < n;
        const bool full_warp_coalesced =
            (col_base32 + 32u <= n) &&
            ((n & 1u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(d_payload) & 15u) == 0u);
        const unsigned blocks_per_row = static_cast<unsigned>(K >> 5);
        const unsigned blocks_per_split =
            (blocks_per_row + static_cast<unsigned>(kb) - 1u) / static_cast<unsigned>(kb);

        __shared__ alignas(16) uint32_t s_pay[4][192]; // 3,072 B (4 warps × 768 B, 0 bank conflicts)
        uint32_t *const w_pay = s_pay[warp];
        uint4 *const w_pay4 = reinterpret_cast<uint4 *>(w_pay);

        auto ld_cs_v4 = [](const uint4 *ptr) __attribute__((always_inline)) -> uint4 {
            uint4 v;
            asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(ptr));
            return v;
        };

        auto run_form = [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
            float total_acc = 0.0f;

            if (full_warp_coalesced)
            {
                [[maybe_unused]] std::size_t cached_sb_idx = ~std::size_t{0};
                [[maybe_unused]] uint16_t cached_sb_raw = 0u;

                auto load_meta_fast = [&](unsigned blk) __attribute__((always_inline)) -> StagedBlockMetadata {
                    const BlockAddress addr = blockMajorAddress(d_meta, blk, col, n);
                    if constexpr (kForm == NativeQuantisedMetadataReadForm::CodedByteAligned)
                    {
                        uint16_t code_u16;
                        const uint16_t *code_ptr =
                            static_cast<const uint16_t *>(static_cast<const void *>(d_meta.primary)) + addr.linear;
                        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(code_u16) : "l"(code_ptr));
                        if (addr.superblock != cached_sb_idx)
                        {
                            cached_sb_idx = addr.superblock;
                            cached_sb_raw = static_cast<const uint16_t *>(d_meta.secondary)[addr.superblock];
                        }
                        return sb::decodeSuperblockMetadata<8>(static_cast<uint32_t>(code_u16), cached_sb_raw);
                    }
                    else
                    {
                        return loadBlockMetadataAs<8, kForm>(d_meta, addr);
                    }
                };

                auto prefetch_pay = [&](unsigned blk, uint4 &p0, uint4 &p1) __attribute__((always_inline)) {
                    const std::size_t elem0 = static_cast<std::size_t>(blk) * n + col_base32;
                    const uint4 *base4 = reinterpret_cast<const uint4 *>(d_payload + elem0 * 24u);
                    p0 = ld_cs_v4(base4 + lane);
                    if (lane < 16u)
                        p1 = ld_cs_v4(base4 + 32u + lane);
                };

                unsigned b = 0u;
                uint4 cur_p0{}, cur_p1{};
                StagedBlockMetadata cur_meta{};
                if (blocks_per_row > 0u)
                {
                    prefetch_pay(0u, cur_p0, cur_p1);
                    cur_meta = load_meta_fast(0u);
                }

#pragma unroll 1
                for (int split_index = 0; split_index < kb; ++split_index)
                {
                    const unsigned b_end = min(blocks_per_row, static_cast<unsigned>(split_index + 1) * blocks_per_split);
                    float acc = 0.0f;
#pragma unroll 1
                    for (; b < b_end; ++b)
                    {
                        // Stage current coalesced payload into warp-private SMEM before issuing next prefetch.
                        w_pay4[lane] = cur_p0;
                        if (lane < 16u)
                            w_pay4[32u + lane] = cur_p1;
                        const StagedBlockMetadata meta = cur_meta;
                        __syncwarp();

                        const uint2 q0 = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 0u);
                        const uint2 q1 = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 2u);
                        const uint2 qh = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 4u);

                        // Issue 1-block-ahead streaming weight prefetch while computing current block.
                        const unsigned b_next = b + 1u;
                        if (b_next < blocks_per_row)
                        {
                            prefetch_pay(b_next, cur_p0, cur_p1);
                            cur_meta = load_meta_fast(b_next);
                        }

                        const int4 *a_ptr128 = reinterpret_cast<const int4 *>(d_A_int8 + b * 32u);
                        const int4 al = __ldg(a_ptr128);
                        const int4 ah = __ldg(a_ptr128 + 1);
                        const float scale_a = __ldg(d_scales_A + b);

                        const auto ds = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                        const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
                        int32_t ww[8];
#pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                            const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                            ww[g]     = static_cast<int32_t>(__vsub4((raw[g] & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhl), 0x20202020u));
                            ww[g + 4] = static_cast<int32_t>(__vsub4(((raw[g] >> 4) & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhh), 0x20202020u));
                        }
                        const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                        const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                        acc = __fadd_rn(acc,
                            ::llaminar2::device_native_quantised_contract::dualScaleBlock(dl, dh, ds.low, ds.high, scale_a));
                        __syncwarp();
                    }
                    total_acc = __fadd_rn(total_acc, __fmul_rn(alpha, acc));
                }
            }
            else if (valid_col)
            {
                unsigned b = 0u;
#pragma unroll 1
                for (int split_index = 0; split_index < kb; ++split_index)
                {
                    const unsigned b_end = min(blocks_per_row, static_cast<unsigned>(split_index + 1) * blocks_per_split);
                    float acc = 0.0f;
#pragma unroll 1
                    for (; b < b_end; ++b)
                    {
                        const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                        const uint2 *p2 = reinterpret_cast<const uint2 *>(d_payload + elem * 24u);
                        uint2 q0, q1, qh;
                        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(q0.x), "=r"(q0.y) : "l"(p2));
                        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(q1.x), "=r"(q1.y) : "l"(p2 + 1));
                        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(qh.x), "=r"(qh.y) : "l"(p2 + 2));
                        const StagedBlockMetadata meta =
                            loadBlockMetadataAs<8, kForm>(d_meta, blockMajorAddress(d_meta, b, col, n));
                        const auto ds = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                        const int4 *a_ptr128 = reinterpret_cast<const int4 *>(d_A_int8 + b * 32u);
                        const int4 al = __ldg(a_ptr128);
                        const int4 ah = __ldg(a_ptr128 + 1);
                        const float scale_a = __ldg(d_scales_A + b);
                        const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
                        int32_t ww[8];
#pragma unroll
                        for (int g = 0; g < 4; ++g)
                        {
                            const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                            const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                            ww[g]     = static_cast<int32_t>(__vsub4((raw[g] & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhl), 0x20202020u));
                            ww[g + 4] = static_cast<int32_t>(__vsub4(((raw[g] >> 4) & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhh), 0x20202020u));
                        }
                        const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                        const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                        acc = __fadd_rn(acc,
                            ::llaminar2::device_native_quantised_contract::dualScaleBlock(dl, dh, ds.low, ds.high, scale_a));
                    }
                    total_acc = __fadd_rn(total_acc, __fmul_rn(alpha, acc));
                }
            }

            if (valid_col)
            {
                float sum = total_acc;
                if (beta != 0.0f && d_C_existing)
                    sum = __fadd_rn(sum, __fmul_rn(beta, d_C_existing[col]));
                if (d_bias)
                    sum = __fadd_rn(sum, d_bias[col]);
                d_C[col] = sum;
            }
        };

        if (d_meta.coded())
        {
            if (d_meta.code_bit_shift == 0u)
            {
                run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::CodedByteAligned>{});
                return;
            }
            run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::Coded>{});
            return;
        }
        run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::PerBlock>{});
#else
        (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_C; (void)d_scales_A;
        (void)d_C_existing; (void)d_bias; (void)N; (void)K; (void)kb;
        (void)alpha; (void)beta; (void)work;
#endif
    }

    /**
     * @brief Roofline 128-col/CTA zero-sync DP4A DirectPublish for wide Q6_K (`CB = 8`, e.g. LMHead, M >= 2, 0-ULP!).
     *
     * Matches `Q6M1Coalesced` structure (3 KB warp-private `s_pay`, ZERO `__syncthreads()`, direct L1-broadcast
     * `__ldg` activations, `kMaxR <= 8` -> 0B STACK/LOCAL, 6+ CTAs/SM) and uses `dim3(row_tiles, col_tiles)`
     * launch order with L2-cached `ld.global.cg` so sibling row tiles at `M > 8` reuse the 434 MB Q6_K weights in L2!
     */
    template <class Rows = ::llaminar2::DeviceRowRange>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    __global__ __launch_bounds__(128, 4) void nativeQuantisedGemvDirectPublishQ6Dp4a(
#else
    __global__ __launch_bounds__(128, 2) void nativeQuantisedGemvDirectPublishQ6Dp4a(
#endif
        const int8_t *__restrict__ d_A_int8,
        const uint8_t *__restrict__ d_payload,
        ::llaminar2::native_quantised_scale::NativeQuantisedMetadataPlanes d_meta,
        float *__restrict__ d_C,
        const float *__restrict__ d_scales_A,
        const float *__restrict__ d_C_existing,
        const float *__restrict__ d_bias,
        int M,
        int N,
        int K,
        int kb,
        float alpha,
        float beta,
        Rows rows)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        using namespace ::llaminar2::cuda_native_quantised;
        using namespace ::llaminar2::native_quantised_scale;
        namespace sb = ::llaminar2::native_quantised_superblock;
        (void)M;
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned col_base32 = static_cast<unsigned>(blockIdx.y) * 128u + warp * 32u;
        const unsigned col = col_base32 + lane;
        const unsigned n = static_cast<unsigned>(N);
        if (col_base32 >= n)
            return;
        const bool valid_col = col < n;
        const bool full_warp_coalesced =
            (col_base32 + 32u <= n) &&
            ((n & 1u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(d_payload) & 15u) == 0u);
        const unsigned blocks_per_row = static_cast<unsigned>(K >> 5);
        const unsigned blocks_per_split = (blocks_per_row + static_cast<unsigned>(kb) - 1u) / static_cast<unsigned>(kb);
        const int4 *const act_i4 = reinterpret_cast<const int4 *>(d_A_int8);

        __shared__ alignas(16) uint32_t s_pay[4][192]; // 3,072 B (4 warps x 768 B, 0 bank conflicts, 0 CTA syncs)
        uint32_t *const w_pay = s_pay[warp];
        uint4 *const w_pay4 = reinterpret_cast<uint4 *>(w_pay);

        auto ld_cg_v4 = [](const uint4 *ptr) __attribute__((always_inline)) -> uint4 {
            uint4 v;
            asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                         : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                         : "l"(ptr));
            return v;
        };

        auto publish = [&](int r, float sum) __attribute__((always_inline)) {
            const std::size_t out_idx = static_cast<std::size_t>(r) * n + col;
            if (beta != 0.0f && d_C_existing)
                sum = __fadd_rn(sum, __fmul_rn(beta, d_C_existing[out_idx]));
            if (d_bias)
                sum = __fadd_rn(sum, d_bias[col]);
            d_C[out_idx] = sum;
        };

        auto run_form = [&](auto form_tag) __attribute__((always_inline)) {
            constexpr auto kForm = form_tag.value;
            auto run_tile = [&](auto max_r_tag, int row_base, int rc) __attribute__((always_inline)) {
                constexpr int kMaxR = max_r_tag.value;
                float total_acc[kMaxR];
#pragma unroll
                for (int r = 0; r < kMaxR; ++r) total_acc[r] = 0.0f;

                [[maybe_unused]] std::size_t cached_sb_idx = ~std::size_t{0};
                [[maybe_unused]] uint16_t cached_sb_raw = 0u;

                auto load_meta_fast = [&](unsigned blk) __attribute__((always_inline)) -> StagedBlockMetadata {
                    const BlockAddress addr = blockMajorAddress(d_meta, blk, col, n);
                    if constexpr (kForm == NativeQuantisedMetadataReadForm::CodedByteAligned)
                    {
                        uint16_t code_u16;
                        const uint16_t *code_ptr =
                            static_cast<const uint16_t *>(static_cast<const void *>(d_meta.primary)) + addr.linear;
                        asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(code_u16) : "l"(code_ptr));
                        if (addr.superblock != cached_sb_idx)
                        {
                            cached_sb_idx = addr.superblock;
                            cached_sb_raw = static_cast<const uint16_t *>(d_meta.secondary)[addr.superblock];
                        }
                        return sb::decodeSuperblockMetadata<8>(static_cast<uint32_t>(code_u16), cached_sb_raw);
                    }
                    else
                    {
                        return loadBlockMetadataAs<8, kForm>(d_meta, addr);
                    }
                };

                auto prefetch_pay = [&](unsigned blk, uint4 &p0, uint4 &p1) __attribute__((always_inline)) {
                    const std::size_t elem0 = static_cast<std::size_t>(blk) * n + col_base32;
                    const uint4 *base4 = reinterpret_cast<const uint4 *>(d_payload + elem0 * 24u);
                    p0 = ld_cg_v4(base4 + lane);
                    if (lane < 16u)
                        p1 = ld_cg_v4(base4 + 32u + lane);
                };

                const std::size_t row_stride_i4 = static_cast<std::size_t>(blocks_per_row) * 2u;
                const std::size_t row_stride_sc = static_cast<std::size_t>(blocks_per_row);
                const int4 *const a_base = act_i4 + static_cast<std::size_t>(row_base) * row_stride_i4;
                const float *const s_base = d_scales_A + static_cast<std::size_t>(row_base) * row_stride_sc;

                unsigned b = 0u;
                uint4 cur_p0{}, cur_p1{};
                StagedBlockMetadata cur_meta{};
                if (blocks_per_row > 0u && full_warp_coalesced)
                {
                    prefetch_pay(0u, cur_p0, cur_p1);
                    cur_meta = load_meta_fast(0u);
                }

#pragma unroll 1
                for (int split_index = 0; split_index < kb; ++split_index)
                {
                    const unsigned b_end = min(blocks_per_row, static_cast<unsigned>(split_index + 1) * blocks_per_split);
                    float acc[kMaxR];
#pragma unroll
                    for (int r = 0; r < kMaxR; ++r) acc[r] = 0.0f;
                    if (full_warp_coalesced)
                    {
#pragma unroll 1
                        for (; b < b_end; ++b)
                        {
                            w_pay4[lane] = cur_p0;
                            if (lane < 16u)
                                w_pay4[32u + lane] = cur_p1;
                            const StagedBlockMetadata meta = cur_meta;
                            __syncwarp();

                            const uint2 q0 = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 0u);
                            const uint2 q1 = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 2u);
                            const uint2 qh = *reinterpret_cast<const uint2 *>(w_pay + lane * 6u + 4u);
                            const auto ds = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                            const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
                            int32_t ww[8];
#pragma unroll
                            for (int g = 0; g < 4; ++g)
                            {
                                const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                                const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                                ww[g]     = static_cast<int32_t>(__vsub4((raw[g] & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhl), 0x20202020u));
                                ww[g + 4] = static_cast<int32_t>(__vsub4(((raw[g] >> 4) & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhh), 0x20202020u));
                            }

                            const unsigned b_next = b + 1u;
                            if (b_next < blocks_per_row)
                            {
                                prefetch_pay(b_next, cur_p0, cur_p1);
                                cur_meta = load_meta_fast(b_next);
                            }
                            const int4 *a_ptr = a_base + static_cast<std::size_t>(b) * 2u;
                            const float *s_ptr = s_base + b;
#pragma unroll
                            for (int r = 0; r < kMaxR; ++r)
                            {
                                if (r < rc)
                                {
                                    const int4 al = __ldg(a_ptr);
                                    const int4 ah = __ldg(a_ptr + 1);
                                    const float sc = __ldg(s_ptr);
                                    const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                                    const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                                    acc[r] = __fadd_rn(acc[r],
                                        ::llaminar2::device_native_quantised_contract::dualScaleBlock(dl, dh, ds.low, ds.high, sc));
                                }
                                a_ptr += row_stride_i4;
                                s_ptr += row_stride_sc;
                            }
                            __syncwarp();
                        }
                    }
                    else if (valid_col)
                    {
#pragma unroll 1
                        for (; b < b_end; ++b)
                        {
                            const std::size_t elem = static_cast<std::size_t>(b) * n + col;
                            const uint2 *p2 = reinterpret_cast<const uint2 *>(d_payload + elem * 24u);
                            uint2 q0, q1, qh;
                            asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(q0.x), "=r"(q0.y) : "l"(p2));
                            asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(q1.x), "=r"(q1.y) : "l"(p2 + 1));
                            asm volatile("ld.global.cg.v2.u32 {%0,%1}, [%2];" : "=r"(qh.x), "=r"(qh.y) : "l"(p2 + 2));
                            const StagedBlockMetadata meta =
                                loadBlockMetadataAs<8, kForm>(d_meta, blockMajorAddress(d_meta, b, col, n));
                            const auto ds = native_quantised_dual_scales_rn<8>(meta.primary, meta.secondary);
                            const uint32_t raw[4] = {q0.x, q0.y, q1.x, q1.y};
                            int32_t ww[8];
#pragma unroll
                            for (int g = 0; g < 4; ++g)
                            {
                                const uint32_t qhl = (qh.x >> (g * 8)) & 0xFFu;
                                const uint32_t qhh = (qh.y >> (g * 8)) & 0xFFu;
                                ww[g]     = static_cast<int32_t>(__vsub4((raw[g] & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhl), 0x20202020u));
                                ww[g + 4] = static_cast<int32_t>(__vsub4(((raw[g] >> 4) & 0x0F0F0F0Fu) | dpExpandQ6HighByte(qhh), 0x20202020u));
                            }
                            const int4 *a_ptr = a_base + static_cast<std::size_t>(b) * 2u;
                            const float *s_ptr = s_base + b;
#pragma unroll
                            for (int r = 0; r < kMaxR; ++r)
                            {
                                if (r < rc)
                                {
                                    const int4 al = __ldg(a_ptr);
                                    const int4 ah = __ldg(a_ptr + 1);
                                    const float sc = __ldg(s_ptr);
                                    const int32_t dl = __dp4a(ww[3], al.w, __dp4a(ww[2], al.z, __dp4a(ww[1], al.y, __dp4a(ww[0], al.x, 0))));
                                    const int32_t dh = __dp4a(ww[7], ah.w, __dp4a(ww[6], ah.z, __dp4a(ww[5], ah.y, __dp4a(ww[4], ah.x, 0))));
                                    acc[r] = __fadd_rn(acc[r],
                                        ::llaminar2::device_native_quantised_contract::dualScaleBlock(dl, dh, ds.low, ds.high, sc));
                                }
                                a_ptr += row_stride_i4;
                                s_ptr += row_stride_sc;
                            }
                        }
                    }
#pragma unroll
                    for (int r = 0; r < kMaxR; ++r)
                    {
                        if (r < rc)
                            total_acc[r] = __fadd_rn(total_acc[r], __fmul_rn(alpha, acc[r]));
                    }
                }
                if (valid_col)
                {
#pragma unroll
                    for (int r = 0; r < kMaxR; ++r)
                    {
                        if (r < rc)
                            publish(row_base + r, total_acc[r]);
                    }
                }
            };

            ::llaminar2::ProjectionWorkCursor rowWork(rows, int(blockIdx.x), int(gridDim.x), 8);
            int row_base, active_m;
            while (rowWork.next(row_base, active_m))
            {
                const int rc = min(8, active_m - row_base);
                if (rc <= 4)
                    run_tile(std::integral_constant<int, 4>{}, row_base, rc);
                else
                    run_tile(std::integral_constant<int, 8>{}, row_base, rc);
            }
        };

        if (d_meta.coded())
        {
            if (d_meta.code_bit_shift == 0u)
            {
                run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::CodedByteAligned>{});
                return;
            }
            run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::Coded>{});
            return;
        }
        run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::PerBlock>{});
#else
        (void)d_A_int8; (void)d_payload; (void)d_meta; (void)d_C; (void)d_scales_A;
        (void)d_C_existing; (void)d_bias; (void)M; (void)N; (void)K; (void)kb;
        (void)alpha; (void)beta; (void)rows;
#endif
    }
} // namespace llaminar2::cuda_native_quantised_dp_fast
