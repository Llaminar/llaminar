/**
 * @file CUDARetainedQuantisedSubTile.cuh
 * @brief Spill-free 4-CTA/SM coalesced Q8_0, Q6_K, and Q5_K/Q5_1 warp sub-tile
 *        accumulators for persistent CUDA GDN and QSA megakernels.
 *
 * All three formats preserve exact ascending K32 `__fadd_rn` accumulation order
 * and route every block contribution through the canonical NativeQuantised FP32
 * contract (`loadBlockMetadata` + `native_quantised_block_contribution_from_reduced_terms_rn`),
 * guaranteeing 0-ULP bit-for-bit identity across both per-block and superblock-coded
 * metadata planes while staying <= 64 registers/thread (4 CTAs/SM, 0B spills on sm_86).
 */
#pragma once

#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/cuda/moe/CUDARetainedHCPrefix.cuh"

#include <cooperative_groups.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace llaminar2::cuda::qwen4exp::subtile_detail
{
    /**
     * @brief 2-block software-pipelined 8-column Q8_0 sub-tile (4 lanes/col x int2 = 256B/warp).
     */
    __device__ __forceinline__ float accumulateQ8SubTile8Pipelined(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *w_scales,
        const int8_t *act_codes,
        const float *act_scales,
        unsigned col_sub,
        unsigned blk_begin,
        unsigned blk_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col_in_sub = lane >> 2;
        const unsigned q_part = lane & 3u;
        const unsigned col = col_sub + col_in_sub;
        const bool valid_col = col < n;
        if (blk_begin >= blk_end)
            return 0.0f;

        unsigned elem = blk_begin * n + col;
        int2 w_cur = valid_col
            ? reinterpret_cast<const int2 *>(w.payload + static_cast<std::size_t>(elem) * 32u)[q_part]
            : make_int2(0, 0);
        uint16_t sc_cur = (q_part == 0u && valid_col) ? w_scales[elem] : 0u;

        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = blk_begin; b < blk_end; ++b)
        {
            int2 w_next = make_int2(0, 0);
            uint16_t sc_next = 0u;
            if (b + 1u < blk_end && valid_col)
            {
                const unsigned next_elem = elem + n;
                w_next = reinterpret_cast<const int2 *>(
                    w.payload + static_cast<std::size_t>(next_elem) * 32u)[q_part];
                if (q_part == 0u)
                    sc_next = w_scales[next_elem];
            }
            const int2 a2 = reinterpret_cast<const int2 *>(act_codes + b * 32u)[q_part];
            int d = __dp4a(w_cur.x, a2.x, 0);
            d = __dp4a(w_cur.y, a2.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            if (q_part == 0u && valid_col)
            {
                const float ws = __half2float(__ushort_as_half(sc_cur));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            w_cur = w_next;
            sc_cur = sc_next;
            elem += n;
        }
        return sum;
    }

    /**
     * @brief 2-block software-pipelined 16-column Q8_0 sub-tile (2 lanes/col x int4 = 512B/warp).
     */
    __device__ __forceinline__ float accumulateQ8SubTile16Pipelined(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *w_scales,
        const int8_t *act_codes,
        const float *act_scales,
        unsigned col_sub,
        unsigned col_limit,
        unsigned blk_begin,
        unsigned blk_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col_in_sub = lane >> 1;
        const unsigned half_part = lane & 1u;
        const unsigned col = col_sub + col_in_sub;
        const bool valid_col = (col_in_sub < col_limit) && (col < n);
        if (blk_begin >= blk_end)
            return 0.0f;

        unsigned elem = blk_begin * n + col;
        int4 w_cur = valid_col
            ? reinterpret_cast<const int4 *>(w.payload + static_cast<std::size_t>(elem) * 32u)[half_part]
            : make_int4(0, 0, 0, 0);
        uint16_t sc_cur = (half_part == 0u && valid_col) ? w_scales[elem] : 0u;

        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = blk_begin; b < blk_end; ++b)
        {
            int4 w_next = make_int4(0, 0, 0, 0);
            uint16_t sc_next = 0u;
            if (b + 1u < blk_end && valid_col)
            {
                const unsigned next_elem = elem + n;
                w_next = reinterpret_cast<const int4 *>(
                    w.payload + static_cast<std::size_t>(next_elem) * 32u)[half_part];
                if (half_part == 0u)
                    sc_next = w_scales[next_elem];
            }
            const int4 a4 = reinterpret_cast<const int4 *>(act_codes + b * 32u)[half_part];
            int d = __dp4a(w_cur.x, a4.x, 0);
            d = __dp4a(w_cur.y, a4.y, d);
            d = __dp4a(w_cur.z, a4.z, d);
            d = __dp4a(w_cur.w, a4.w, d);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (half_part == 0u && valid_col)
            {
                const float ws = __half2float(__ushort_as_half(sc_cur));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            w_cur = w_next;
            sc_cur = sc_next;
            elem += n;
        }
        return sum;
    }

    /**
     * @brief Register-lean 8-column Q8_0 sub-tile (4 lanes/col x int2 = 256B/warp, 0 spills under 64-reg cap).
     */
    __device__ __forceinline__ float accumulateQ8SubTile8Lean(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *w_scales,
        const int8_t *act_codes,
        const float *act_scales,
        unsigned col_sub,
        unsigned blk_begin,
        unsigned blk_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col_in_sub = lane >> 2;
        const unsigned q_part = lane & 3u;
        const unsigned col = col_sub + col_in_sub;
        const bool valid_col = col < n;
        if (blk_begin >= blk_end)
            return 0.0f;

        unsigned elem = blk_begin * n + col;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = blk_begin; b < blk_end; ++b)
        {
            const int2 w2 = valid_col
                ? reinterpret_cast<const int2 *>(w.payload + static_cast<std::size_t>(elem) * 32u)[q_part]
                : make_int2(0, 0);
            const int2 a2 = reinterpret_cast<const int2 *>(act_codes + b * 32u)[q_part];
            int d = __dp4a(w2.x, a2.x, 0);
            d = __dp4a(w2.y, a2.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            if (q_part == 0u && valid_col)
            {
                const float ws = __half2float(__ushort_as_half(w_scales[elem]));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            elem += n;
        }
        return sum;
    }

    /**
     * @brief Register-lean 16-column Q8_0 sub-tile (2 lanes/col x int4 = 512B/warp, 0 spills under 64-reg cap).
     */
    __device__ __forceinline__ float accumulateQ8SubTile16Lean(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *w_scales,
        const int8_t *act_codes,
        const float *act_scales,
        unsigned col_sub,
        unsigned col_limit,
        unsigned blk_begin,
        unsigned blk_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col_in_sub = lane >> 1;
        const unsigned half_part = lane & 1u;
        const unsigned col = col_sub + col_in_sub;
        const bool valid_col = (col_in_sub < col_limit) && (col < n);
        if (blk_begin >= blk_end)
            return 0.0f;

        unsigned elem = blk_begin * n + col;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = blk_begin; b < blk_end; ++b)
        {
            const int4 w4 = valid_col
                ? reinterpret_cast<const int4 *>(w.payload + static_cast<std::size_t>(elem) * 32u)[half_part]
                : make_int4(0, 0, 0, 0);
            const int4 a4 = reinterpret_cast<const int4 *>(act_codes + b * 32u)[half_part];
            int d = __dp4a(w4.x, a4.x, 0);
            d = __dp4a(w4.y, a4.y, d);
            d = __dp4a(w4.z, a4.z, d);
            d = __dp4a(w4.w, a4.w, d);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (half_part == 0u && valid_col)
            {
                const float ws = __half2float(__ushort_as_half(w_scales[elem]));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            elem += n;
        }
        return sum;
    }

    /** @brief Expand 4 packed 2-bit high fields in one byte into bits 4..5 of 4 bytes. */
    __device__ __forceinline__ uint32_t expandQ6HighByte(uint32_t qh_byte)
    {
        return ((qh_byte & 0x03u) << 4) |
               ((qh_byte & 0x0Cu) << 10) |
               ((qh_byte & 0x30u) << 16) |
               ((qh_byte & 0xC0u) << 22);
    }

    /**
     * @brief Vectorized 1-lane/col Q6_K (codebook 8) K32 range accumulator (0 shuffles, 100% active lanes).
     *
     * Hoists `withMetadataRepresentation` outside the K-loop (eliminates per-block representation branch
     * and upgrades 8-bit code planes to `CodedByteAligned` single-byte loads!) and uses `ld.global.cs`
     * on streaming weight payloads to keep SMEM/L1 hot for Q8 activations.
     */
    __device__ __forceinline__ float accumulateQ6KLaneRange(
        const DeviceNativeQuantisedMatrixDesc &w,
        const int8_t *act_codes,
        const float *act_scales,
        unsigned col,
        unsigned blk_begin,
        unsigned blk_end)
    {
        constexpr uint8_t kQ6K = 8u;
        const unsigned n = static_cast<unsigned>(w.n);
        if (blk_begin >= blk_end || col >= n)
            return 0.0f;

        const auto meta = ::llaminar2::native_quantised_scale::metadataPlanes(w);
        auto run_form = [&](auto form_tag) __attribute__((always_inline)) -> float {
            constexpr auto kForm = form_tag.value;
            using namespace ::llaminar2::native_quantised_scale;
            namespace sb = ::llaminar2::native_quantised_superblock;
            [[maybe_unused]] std::size_t cached_sb_idx = ~std::size_t{0};
            [[maybe_unused]] uint16_t cached_sb_raw = 0u;
            float sum = 0.0f;
#pragma unroll 1
            for (unsigned b = blk_begin; b < blk_end; ++b)
            {
                const std::size_t linear = static_cast<std::size_t>(b) * n + col;
                const auto *p2 = reinterpret_cast<const uint2 *>(w.payload + linear * 24u);
                uint2 ql01, ql23, qh01;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(ql01.x), "=r"(ql01.y) : "l"(p2));
                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(ql23.x), "=r"(ql23.y) : "l"(p2 + 1));
                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(qh01.x), "=r"(qh01.y) : "l"(p2 + 2));
#else
                ql01 = p2[0]; ql23 = p2[1]; qh01 = p2[2];
#endif
                // Issue metadata loads IN PARALLEL with payload loads (before dp4a!) and cache superblock d!
                const BlockAddress addr = blockMajorAddress(meta, b, col, n);
                StagedBlockMetadata words{};
                if constexpr (kForm == NativeQuantisedMetadataReadForm::CodedByteAligned)
                {
                    uint16_t code_u16;
                    const uint16_t *code_ptr =
                        static_cast<const uint16_t *>(static_cast<const void *>(meta.primary)) + addr.linear;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(code_u16) : "l"(code_ptr));
#else
                    code_u16 = *code_ptr;
#endif
                    if (addr.superblock != cached_sb_idx)
                    {
                        cached_sb_idx = addr.superblock;
                        cached_sb_raw = sb::loadSuperblock<kQ6K>(meta.secondary, addr.superblock);
                    }
                    words = sb::decodeSuperblockMetadata<kQ6K>(static_cast<uint32_t>(code_u16), cached_sb_raw);
                }
                else
                {
                    words = loadBlockMetadataAs<kQ6K, kForm>(meta, addr);
                }

                const int4 a_lo = reinterpret_cast<const int4 *>(act_codes + b * 32u)[0];
                const int4 a_hi = reinterpret_cast<const int4 *>(act_codes + b * 32u)[1];

                const uint32_t qhl = qh01.x;
                const uint32_t qhh = qh01.y;
                using ::llaminar2::cuda_native_quantised::q6k_decode_4_signed;
                int d_lo = __dp4a(static_cast<int32_t>(q6k_decode_4_signed(ql01.x & 0x0F0F0F0Fu, qhl & 0xFFu)), a_lo.x, 0);
                d_lo = __dp4a(static_cast<int32_t>(q6k_decode_4_signed(ql01.y & 0x0F0F0F0Fu, (qhl >> 8) & 0xFFu)), a_lo.y, d_lo);
                d_lo = __dp4a(static_cast<int32_t>(q6k_decode_4_signed(ql23.x & 0x0F0F0F0Fu, (qhl >> 16) & 0xFFu)), a_lo.z, d_lo);
                d_lo = __dp4a(static_cast<int32_t>(q6k_decode_4_signed(ql23.y & 0x0F0F0F0Fu, qhl >> 24)), a_lo.w, d_lo);

                int d_hi = __dp4a(static_cast<int32_t>(q6k_decode_4_signed((ql01.x >> 4) & 0x0F0F0F0Fu, qhh & 0xFFu)), a_hi.x, 0);
                d_hi = __dp4a(static_cast<int32_t>(q6k_decode_4_signed((ql01.y >> 4) & 0x0F0F0F0Fu, (qhh >> 8) & 0xFFu)), a_hi.y, d_hi);
                d_hi = __dp4a(static_cast<int32_t>(q6k_decode_4_signed((ql23.x >> 4) & 0x0F0F0F0Fu, (qhh >> 16) & 0xFFu)), a_hi.z, d_hi);
                d_hi = __dp4a(static_cast<int32_t>(q6k_decode_4_signed((ql23.y >> 4) & 0x0F0F0F0Fu, qhh >> 24)), a_hi.w, d_hi);

                sum = __fadd_rn(sum,
                    ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<kQ6K>(
                        d_lo, d_hi, act_scales[b], words.primary, words.secondary,
                        0u, 0, 0, 0, 0u, 0, 0, 0, 0));
            }
            return sum;
        };

        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm;
        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadFormTag;
        if (meta.coded())
        {
            if (meta.code_bit_shift == 0u)
                return run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::CodedByteAligned>{});
            return run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::Coded>{});
        }
        return run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::PerBlock>{});
    }

    /**
     * @brief Vectorized 1-lane/col Q5_K/Q5_1 (codebook 7) K32 range accumulator (0 shuffles, 100% active lanes).
     *
     * Uses 5x streaming `ld.global.cs.u32` loads (20B/lane -> 640B coalesced across 32 contiguous cols),
     * `__dp4a` activation sum, and hoisted PerBlock metadata & FP32 publication.
     */
    __device__ __forceinline__ float accumulateQ5KLaneRange(
        const DeviceNativeQuantisedMatrixDesc &w,
        const int8_t *act_codes,
        const float *act_scales,
        unsigned col,
        unsigned blk_begin,
        unsigned blk_end,
        const int16_t *act_sums = nullptr)
    {
        constexpr uint8_t kQ5K = 7u;
        const unsigned n = static_cast<unsigned>(w.n);
        if (blk_begin >= blk_end || col >= n)
            return 0.0f;

        const auto meta = ::llaminar2::native_quantised_scale::metadataPlanes(w);
        auto run_form = [&](auto form_tag) __attribute__((always_inline)) -> float {
            constexpr auto kForm = form_tag.value;
            using namespace ::llaminar2::native_quantised_scale;
            namespace sb = ::llaminar2::native_quantised_superblock;
            [[maybe_unused]] std::size_t cached_sb_idx = ~std::size_t{0};
            [[maybe_unused]] uint32_t cached_sb_raw = 0u;
            float sum = 0.0f;
#pragma unroll 1
            for (unsigned b = blk_begin; b < blk_end; ++b)
            {
                const std::size_t linear = static_cast<std::size_t>(b) * n + col;
                const auto *p32 = reinterpret_cast<const uint32_t *>(w.payload + linear * 20u);
                uint32_t r0, r1, r2, r3, qh;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r0) : "l"(p32));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r1) : "l"(p32 + 1));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r2) : "l"(p32 + 2));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(r3) : "l"(p32 + 3));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(qh) : "l"(p32 + 4));
#else
                r0 = p32[0]; r1 = p32[1]; r2 = p32[2]; r3 = p32[3]; qh = p32[4];
#endif
                // Issue metadata loads IN PARALLEL with payload loads and cache superblock (d, dmin)!
                const BlockAddress addr = blockMajorAddress(meta, b, col, n);
                StagedBlockMetadata words{};
                if constexpr (kForm == NativeQuantisedMetadataReadForm::Coded)
                {
                    const uint32_t code = sb::loadCode<kQ5K>(meta.primary, addr.linear, meta.code_bit_shift);
                    if (addr.superblock != cached_sb_idx)
                    {
                        cached_sb_idx = addr.superblock;
                        cached_sb_raw = sb::loadSuperblock<kQ5K>(meta.secondary, addr.superblock);
                    }
                    words = sb::decodeSuperblockMetadata<kQ5K>(code, cached_sb_raw);
                }
                else
                {
                    words = loadBlockMetadataAs<kQ5K, kForm>(meta, addr);
                }

                const int4 a_lo = reinterpret_cast<const int4 *>(act_codes + b * 32u)[0];
                const int4 a_hi = reinterpret_cast<const int4 *>(act_codes + b * 32u)[1];

                using ::llaminar2::native_quantised::q5HighBitsToPackedBytes;
                int d = __dp4a(static_cast<int32_t>((r0 & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes(qh & 0xFu)), a_lo.x, 0);
                d = __dp4a(static_cast<int32_t>((r1 & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes((qh >> 4) & 0xFu)), a_lo.y, d);
                d = __dp4a(static_cast<int32_t>((r2 & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes((qh >> 8) & 0xFu)), a_lo.z, d);
                d = __dp4a(static_cast<int32_t>((r3 & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes((qh >> 12) & 0xFu)), a_lo.w, d);
                d = __dp4a(static_cast<int32_t>(((r0 >> 4) & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes((qh >> 16) & 0xFu)), a_hi.x, d);
                d = __dp4a(static_cast<int32_t>(((r1 >> 4) & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes((qh >> 20) & 0xFu)), a_hi.y, d);
                d = __dp4a(static_cast<int32_t>(((r2 >> 4) & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes((qh >> 24) & 0xFu)), a_hi.z, d);
                d = __dp4a(static_cast<int32_t>(((r3 >> 4) & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes(qh >> 28)), a_hi.w, d);

                int sum_a;
                if (act_sums != nullptr)
                {
                    sum_a = static_cast<int>(act_sums[b]);
                }
                else
                {
                    sum_a = __dp4a(a_lo.x, 0x01010101, 0);
                    sum_a = __dp4a(a_lo.y, 0x01010101, sum_a);
                    sum_a = __dp4a(a_lo.z, 0x01010101, sum_a);
                    sum_a = __dp4a(a_lo.w, 0x01010101, sum_a);
                    sum_a = __dp4a(a_hi.x, 0x01010101, sum_a);
                    sum_a = __dp4a(a_hi.y, 0x01010101, sum_a);
                    sum_a = __dp4a(a_hi.z, 0x01010101, sum_a);
                    sum_a = __dp4a(a_hi.w, 0x01010101, sum_a);
                }

                sum = __fadd_rn(sum,
                    ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<kQ5K>(
                        d, 0, act_scales[b], words.primary, words.secondary,
                        0u, sum_a, 0, 0, 0u, 0, 0, 0, 0));
            }
            return sum;
        };

        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm;
        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadFormTag;
        if (meta.coded())
            return run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::Coded>{});
        return run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::PerBlock>{});
    }

    /**
     * @brief 2-lane/col Q6_K (codebook 8) K32 range accumulator (100% active lanes on 8-col tiles, 0-ULP!).
     *        Lane `sub=0` evaluates elements [0..7, 16..23] and lane `sub=1` evaluates [8..15, 24..31];
     *        exact integer sums are combined via 1-hop xor shuffle before FP32 block scale multiply.
     */
    __device__ __forceinline__ float accumulateQ6KLaneRange2Lane(
        const DeviceNativeQuantisedMatrixDesc &w,
        const int8_t *act_codes,
        const float *act_scales,
        unsigned col,
        unsigned sub,
        unsigned blk_begin,
        unsigned blk_end)
    {
        constexpr uint8_t kQ6K = 8u;
        const unsigned n = static_cast<unsigned>(w.n);
        if (blk_begin >= blk_end || col >= n)
            return 0.0f;

        const auto meta = ::llaminar2::native_quantised_scale::metadataPlanes(w);
        auto run_form = [&](auto form_tag) __attribute__((always_inline)) -> float {
            constexpr auto kForm = form_tag.value;
            using namespace ::llaminar2::native_quantised_scale;
            namespace sb = ::llaminar2::native_quantised_superblock;
            [[maybe_unused]] std::size_t cached_sb_idx = ~std::size_t{0};
            [[maybe_unused]] uint16_t cached_sb_raw = 0u;
            const unsigned qh_sh = sub * 16u;
            float sum = 0.0f;
#pragma unroll 1
            for (unsigned b = blk_begin; b < blk_end; ++b)
            {
                const std::size_t linear = static_cast<std::size_t>(b) * n + col;
                const auto *p2 = reinterpret_cast<const uint2 *>(w.payload + linear * 24u);
                uint2 ql, qh01;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(ql.x), "=r"(ql.y) : "l"(p2 + sub));
                asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(qh01.x), "=r"(qh01.y) : "l"(p2 + 2));
#else
                ql = p2[sub]; qh01 = p2[2];
#endif
                StagedBlockMetadata words{};
                if (sub == 0u)
                {
                    const BlockAddress addr = blockMajorAddress(meta, b, col, n);
                    if constexpr (kForm == NativeQuantisedMetadataReadForm::CodedByteAligned)
                    {
                        uint16_t code_u16;
                        const uint16_t *code_ptr =
                            static_cast<const uint16_t *>(static_cast<const void *>(meta.primary)) + addr.linear;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(code_u16) : "l"(code_ptr));
#else
                        code_u16 = *code_ptr;
#endif
                        if (addr.superblock != cached_sb_idx)
                        {
                            cached_sb_idx = addr.superblock;
                            cached_sb_raw = sb::loadSuperblock<kQ6K>(meta.secondary, addr.superblock);
                        }
                        words = sb::decodeSuperblockMetadata<kQ6K>(static_cast<uint32_t>(code_u16), cached_sb_raw);
                    }
                    else
                    {
                        words = loadBlockMetadataAs<kQ6K, kForm>(meta, addr);
                    }
                }

                const int2 a_lo = reinterpret_cast<const int2 *>(act_codes + b * 32u)[sub];
                const int2 a_hi = reinterpret_cast<const int2 *>(act_codes + b * 32u + 16u)[sub];
                const uint32_t qhl = qh01.x >> qh_sh;
                const uint32_t qhh = qh01.y >> qh_sh;
                using ::llaminar2::cuda_native_quantised::q6k_decode_4_signed;
                int d_lo = __dp4a(static_cast<int32_t>(q6k_decode_4_signed(ql.x & 0x0F0F0F0Fu, qhl & 0xFFu)), a_lo.x, 0);
                d_lo = __dp4a(static_cast<int32_t>(q6k_decode_4_signed(ql.y & 0x0F0F0F0Fu, (qhl >> 8) & 0xFFu)), a_lo.y, d_lo);
                int d_hi = __dp4a(static_cast<int32_t>(q6k_decode_4_signed((ql.x >> 4) & 0x0F0F0F0Fu, qhh & 0xFFu)), a_hi.x, 0);
                d_hi = __dp4a(static_cast<int32_t>(q6k_decode_4_signed((ql.y >> 4) & 0x0F0F0F0Fu, (qhh >> 8) & 0xFFu)), a_hi.y, d_hi);
                d_lo += __shfl_xor_sync(0xffffffffu, d_lo, 1);
                d_hi += __shfl_xor_sync(0xffffffffu, d_hi, 1);
                if (sub == 0u)
                {
                    sum = __fadd_rn(sum,
                        ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<kQ6K>(
                            d_lo, d_hi, act_scales[b], words.primary, words.secondary,
                            0u, 0, 0, 0, 0u, 0, 0, 0, 0));
                }
            }
            return sum;
        };

        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm;
        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadFormTag;
        if (meta.coded())
        {
            if (meta.code_bit_shift == 0u)
                return run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::CodedByteAligned>{});
            return run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::Coded>{});
        }
        return run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::PerBlock>{});
    }

    /**
     * @brief 2-lane/col Q5_K/Q5_1 (codebook 7) K32 range accumulator (100% active lanes on 8-col tiles, 0-ULP!).
     */
    __device__ __forceinline__ float accumulateQ5KLaneRange2Lane(
        const DeviceNativeQuantisedMatrixDesc &w,
        const int8_t *act_codes,
        const float *act_scales,
        unsigned col,
        unsigned sub,
        unsigned blk_begin,
        unsigned blk_end,
        const int16_t *act_sums)
    {
        constexpr uint8_t kQ5K = 7u;
        const unsigned n = static_cast<unsigned>(w.n);
        if (blk_begin >= blk_end || col >= n)
            return 0.0f;

        const auto meta = ::llaminar2::native_quantised_scale::metadataPlanes(w);
        auto run_form = [&](auto form_tag) __attribute__((always_inline)) -> float {
            constexpr auto kForm = form_tag.value;
            using namespace ::llaminar2::native_quantised_scale;
            namespace sb = ::llaminar2::native_quantised_superblock;
            [[maybe_unused]] std::size_t cached_sb_idx = ~std::size_t{0};
            [[maybe_unused]] uint32_t cached_sb_raw = 0u;
            const unsigned qh_sh = sub * 8u;
            float sum = 0.0f;
#pragma unroll 1
            for (unsigned b = blk_begin; b < blk_end; ++b)
            {
                const std::size_t linear = static_cast<std::size_t>(b) * n + col;
                const auto *p32 = reinterpret_cast<const uint32_t *>(w.payload + linear * 20u);
                uint32_t ra, rb, qh;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(ra) : "l"(p32 + sub * 2u));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(rb) : "l"(p32 + sub * 2u + 1u));
                asm volatile("ld.global.cs.u32 %0, [%1];" : "=r"(qh) : "l"(p32 + 4u));
#else
                ra = p32[sub * 2u]; rb = p32[sub * 2u + 1u]; qh = p32[4u];
#endif
                StagedBlockMetadata words{};
                if (sub == 0u)
                {
                    const BlockAddress addr = blockMajorAddress(meta, b, col, n);
                    if constexpr (kForm == NativeQuantisedMetadataReadForm::Coded)
                    {
                        const uint32_t code = sb::loadCode<kQ5K>(meta.primary, addr.linear, meta.code_bit_shift);
                        if (addr.superblock != cached_sb_idx)
                        {
                            cached_sb_idx = addr.superblock;
                            cached_sb_raw = sb::loadSuperblock<kQ5K>(meta.secondary, addr.superblock);
                        }
                        words = sb::decodeSuperblockMetadata<kQ5K>(code, cached_sb_raw);
                    }
                    else
                    {
                        words = loadBlockMetadataAs<kQ5K, kForm>(meta, addr);
                    }
                }

                const int2 a_lo = reinterpret_cast<const int2 *>(act_codes + b * 32u)[sub];
                const int2 a_hi = reinterpret_cast<const int2 *>(act_codes + b * 32u + 16u)[sub];
                using ::llaminar2::native_quantised::q5HighBitsToPackedBytes;
                int d = __dp4a(static_cast<int32_t>((ra & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes((qh >> qh_sh) & 0xFu)), a_lo.x, 0);
                d = __dp4a(static_cast<int32_t>((rb & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes((qh >> (qh_sh + 4u)) & 0xFu)), a_lo.y, d);
                d = __dp4a(static_cast<int32_t>(((ra >> 4) & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes((qh >> (qh_sh + 16u)) & 0xFu)), a_hi.x, d);
                d = __dp4a(static_cast<int32_t>(((rb >> 4) & 0x0F0F0F0Fu) | q5HighBitsToPackedBytes((qh >> (qh_sh + 20u)) & 0xFu)), a_hi.y, d);
                d += __shfl_xor_sync(0xffffffffu, d, 1);
                if (sub == 0u)
                {
                    sum = __fadd_rn(sum,
                        ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<kQ5K>(
                            d, 0, act_scales[b], words.primary, words.secondary,
                            0u, static_cast<int>(act_sums[b]), 0, 0, 0u, 0, 0, 0, 0));
                }
            }
            return sum;
        };

        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadForm;
        using ::llaminar2::native_quantised_scale::NativeQuantisedMetadataReadFormTag;
        if (meta.coded())
            return run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::Coded>{});
        return run_form(NativeQuantisedMetadataReadFormTag<NativeQuantisedMetadataReadForm::PerBlock>{});
    }

    /** @brief Streaming L2-evicting 16-byte global load (`ld.global.cs.v4.u32`). */
    __device__ __forceinline__ uint4 ldCsU4(const uint4 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint4 v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    /** @brief Streaming L2-evicting 16-byte signed integer load. */
    __device__ __forceinline__ int4 ldCsI4(const int4 *p)
    {
        const uint4 v = ldCsU4(reinterpret_cast<const uint4 *>(p));
        return make_int4(static_cast<int>(v.x), static_cast<int>(v.y),
                         static_cast<int>(v.z), static_cast<int>(v.w));
    }

    /** @brief Streaming L2-evicting 8-byte global load (`ld.global.cs.v2.u32`). */
    __device__ __forceinline__ int2 ldCsI2(const int2 *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint2 v;
        asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];"
                     : "=r"(v.x), "=r"(v.y)
                     : "l"(p));
        return make_int2(static_cast<int>(v.x), static_cast<int>(v.y));
#else
        return *p;
#endif
    }

    /** @brief Streaming L2-evicting 2-byte global load (`ld.global.cs.u16`). */
    __device__ __forceinline__ uint16_t ldCsU16(const uint16_t *p)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        uint16_t v;
        asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
        return v;
#else
        return *p;
#endif
    }

    /** @brief Streaming L2-evicting 16-byte float4 global store (`st.global.cs.v4.f32`). */
    __device__ __forceinline__ void stCsF4(float4 *p, float4 v)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};"
                     :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
#else
        *p = v;
#endif
    }

    /**
     * @brief 1-ahead pipelined 8-column Q8_0 sub-tile with streaming `.cs` loads.
     *
     * Preserves exact ascending K32 `__fadd_rn` accumulation order while preventing
     * single-use M=1 weight matrices from polluting L2 activation/state cache lines.
     */
    __device__ __forceinline__ float accumulateQ8SubTile8PipelinedCs(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *w_scales,
        const int8_t *act_codes,
        const float *act_scales,
        unsigned col_sub,
        unsigned blk_begin,
        unsigned blk_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col_in_sub = lane >> 2;
        const unsigned q_part = lane & 3u;
        const unsigned col = col_sub + col_in_sub;
        if (blk_begin >= blk_end || col >= n)
            return 0.0f;
        std::size_t elem = static_cast<std::size_t>(blk_begin) * n + col;
        int2 w_cur = ldCsI2(reinterpret_cast<const int2 *>(w.payload + elem * 32u) + q_part);
        uint32_t sc_cur = (q_part == 0u) ? static_cast<uint32_t>(ldCsU16(w_scales + elem)) : 0u;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = blk_begin; b < blk_end; ++b)
        {
            int2 w_nxt{};
            uint32_t sc_nxt = 0u;
            if (b + 1u < blk_end)
            {
                const std::size_t e_nxt = elem + n;
                w_nxt = ldCsI2(reinterpret_cast<const int2 *>(w.payload + e_nxt * 32u) + q_part);
                if (q_part == 0u)
                    sc_nxt = static_cast<uint32_t>(ldCsU16(w_scales + e_nxt));
            }
            const int2 a2 = reinterpret_cast<const int2 *>(act_codes + b * 32u)[q_part];
            int d = __dp4a(w_cur.x, a2.x, 0);
            d = __dp4a(w_cur.y, a2.y, d);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            if (q_part == 0u)
            {
                const float ws = __half2float(__ushort_as_half(static_cast<uint16_t>(sc_cur)));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            elem += n;
            w_cur = w_nxt;
            sc_cur = sc_nxt;
        }
        return sum;
    }

    /**
     * @brief Lean streaming `.cs` 16-column Q8_0 sub-tile (2 lanes/col, 1 shuffle/block, <= 64 regs).
     */
    __device__ __forceinline__ float accumulateQ8SubTile16LeanCs(
        const DeviceNativeQuantisedMatrixDesc &w,
        const uint16_t *w_scales,
        const int8_t *act_codes,
        const float *act_scales,
        unsigned col_sub,
        unsigned col_limit,
        unsigned blk_begin,
        unsigned blk_end,
        unsigned lane)
    {
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned col_in_sub = lane >> 1;
        const unsigned half_part = lane & 1u;
        const unsigned col = col_sub + col_in_sub;
        const bool valid_col = (col_in_sub < col_limit) && (col < n);
        if (blk_begin >= blk_end)
            return 0.0f;
        std::size_t elem = static_cast<std::size_t>(blk_begin) * n + col;
        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = blk_begin; b < blk_end; ++b)
        {
            const int4 w4 = valid_col
                ? ldCsI4(reinterpret_cast<const int4 *>(w.payload + elem * 32u) + half_part)
                : make_int4(0, 0, 0, 0);
            const int4 a4 = reinterpret_cast<const int4 *>(act_codes + b * 32u)[half_part];
            int d = __dp4a(w4.x, a4.x, 0);
            d = __dp4a(w4.y, a4.y, d);
            d = __dp4a(w4.z, a4.z, d);
            d = __dp4a(w4.w, a4.w, d);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            if (half_part == 0u && valid_col)
            {
                const float ws = __half2float(__ushort_as_half(ldCsU16(w_scales + elem)));
                sum = __fadd_rn(sum,
                    device_native_quantised_contract::singleScaleBlock(d, ws, act_scales[b]));
            }
            elem += n;
        }
        return sum;
    }

    /**
     * @brief Roofline 320-CTA M=1 Retained HC Prefix for GDN & QSA megakernels (0-ULP, 0B spills).
     *
     * Combines:
     *   - P1a: 4-SM spread vectorized `float4` Write+RMSNorm+Q8 without DRAM prefetch contention;
     *   - P1b: Exact single-wave multi-partition HC Down + overlapped Injection + fused publication;
     *   - P1c: 320-CTA 8-channel/CTA 1-ahead `.cs` `int2` HC Up + Read (complete fallback for
     *          general codebooks or non-10-block widths).
     */
    template <bool PublishActivated, bool PublishUp, unsigned Hidden,
              bool SupportOptionalWriteAndInject = false, bool GeneralCodebooks = false>
    __device__ __forceinline__ void publishRetainedHCPrefixFast320(
        const ::llaminar2::cuda::moe::RetainedHCPrefix &prefix,
        ::llaminar2::cuda::moe::RetainedHCPrefixShared<Hidden> &shared,
        cooperative_groups::grid_group grid,
        uint32_t *hc_down_done = nullptr)
    {
        using namespace ::llaminar2::cuda::moe;
        using namespace ::llaminar2::qwen4exp::branch_norm_native;
        const unsigned tid = threadIdx.x;
        const unsigned lane = tid & 31u;
        const unsigned warp = tid >> 5;

        // P1a: Spread 4 branch CTAs across 4 distinct SMs (0, 80, 160, 240) with float4 streaming I/O.
        const unsigned spread_stride = (gridDim.x >= 241u) ? 80u : 1u;
        const bool is_p1a_cta = (spread_stride == 80u)
            ? ((blockIdx.x == 0u) || (blockIdx.x == 80u) || (blockIdx.x == 160u) || (blockIdx.x == 240u))
            : (blockIdx.x < 4u);
        if (is_p1a_cta)
        {
            const unsigned hidden = prefix.norm.hidden;
            const unsigned branch = (spread_stride == 80u) ? (blockIdx.x / 80u) : blockIdx.x;
            const unsigned offset = branch * hidden;
            static_assert(Hidden % 128 == 0);
            float partial = 0.0f;
            const bool aligned16 =
                ((reinterpret_cast<std::uintptr_t>(prefix.norm.input) & 15u) == 0u) &&
                (!SupportOptionalWriteAndInject || !prefix.has_previous_write ||
                 (((reinterpret_cast<std::uintptr_t>(prefix.write.residual) & 15u) == 0u) &&
                  ((reinterpret_cast<std::uintptr_t>(prefix.write.block) & 15u) == 0u) &&
                  ((reinterpret_cast<std::uintptr_t>(prefix.write.output) & 15u) == 0u)));
            if (aligned16)
            {
                constexpr unsigned kQuads = Hidden / 4u;
                auto *post4_w = reinterpret_cast<float4 *>(shared.post);
                if constexpr (SupportOptionalWriteAndInject)
                {
                    if (prefix.has_previous_write)
                    {
                        const float gb = residualGate(prefix.write.gateLogits[branch]);
                        const auto *pr4 = reinterpret_cast<const float4 *>(prefix.write.residual + offset);
                        const auto *pb4 = reinterpret_cast<const float4 *>(prefix.write.block);
                        auto *tr4 = reinterpret_cast<float4 *>(prefix.write.output + offset);
#pragma unroll
                        for (unsigned q = tid; q < kQuads; q += 256u)
                        {
                            const float4 rv = __ldg(pr4 + q);
                            const float4 bv = __ldg(pb4 + q);
                            const float4 ov = make_float4(
                                residualValue(rv.x, gb, bv.x), residualValue(rv.y, gb, bv.y),
                                residualValue(rv.z, gb, bv.z), residualValue(rv.w, gb, bv.w));
                            stCsF4(tr4 + q, ov);
                            post4_w[q] = ov;
                        }
                    }
                    else
                    {
                        const auto *tr4 = reinterpret_cast<const float4 *>(prefix.norm.input + offset);
#pragma unroll
                        for (unsigned q = tid; q < kQuads; q += 256u)
                            post4_w[q] = __ldg(tr4 + q);
                    }
                }
                else
                {
                    const float gb = residualGate(prefix.write.gateLogits[branch]);
                    const auto *pr4 = reinterpret_cast<const float4 *>(prefix.write.residual + offset);
                    const auto *pb4 = reinterpret_cast<const float4 *>(prefix.write.block);
                    auto *tr4 = reinterpret_cast<float4 *>(prefix.write.output + offset);
#pragma unroll
                    for (unsigned q = tid; q < kQuads; q += 256u)
                    {
                        const float4 rv = __ldg(pr4 + q);
                        const float4 bv = __ldg(pb4 + q);
                        const float4 ov = make_float4(
                            residualValue(rv.x, gb, bv.x), residualValue(rv.y, gb, bv.y),
                            residualValue(rv.z, gb, bv.z), residualValue(rv.w, gb, bv.w));
                        stCsF4(tr4 + q, ov);
                        post4_w[q] = ov;
                    }
                }
                __syncthreads();
#pragma unroll
                for (unsigned channel = tid; channel < Hidden; channel += 256u)
                {
                    const float value = shared.post[channel];
                    partial = fmaf(value, value, partial);
                }
            }
            else
            {
                if constexpr (SupportOptionalWriteAndInject)
                {
                    if (prefix.has_previous_write)
                    {
                        const ResidualBranchInput input{prefix.write.residual + offset, prefix.write.block,
                            prefix.write.output + offset, residualGate(prefix.write.gateLogits[branch])};
                        for (unsigned channel = tid; channel < Hidden; channel += 256u)
                        {
                            const float value = input.publish(channel);
                            shared.post[channel] = value;
                            partial = fmaf(value, value, partial);
                        }
                    }
                    else
                    {
                        const float *trunk = prefix.norm.input + offset;
                        for (unsigned channel = tid; channel < Hidden; channel += 256u)
                        {
                            const float value = trunk[channel];
                            shared.post[channel] = value;
                            partial = fmaf(value, value, partial);
                        }
                    }
                }
                else
                {
                    const ResidualBranchInput input{prefix.write.residual + offset, prefix.write.block,
                        prefix.write.output + offset, residualGate(prefix.write.gateLogits[branch])};
                    for (unsigned channel = tid; channel < Hidden; channel += 256u)
                    {
                        const float value = input.publish(channel);
                        shared.post[channel] = value;
                        partial = fmaf(value, value, partial);
                    }
                }
            }
            const float sum = squareSum(partial, shared.norm, tid, true);
            const float inverse = normalizationInverse(sum, prefix.norm.hidden, prefix.norm.epsilon);
            const auto *gain = reinterpret_cast<const float4 *>(prefix.norm.gain + offset);
            auto *normalized = reinterpret_cast<float4 *>(prefix.norm.output + offset);
            auto *codes = prefix.norm_codes + offset;
            auto *scales = prefix.norm_scales + offset / 32u;
            const auto *post4 = reinterpret_cast<const float4 *>(shared.post);
            for (unsigned quad = tid; quad < Hidden / 4u; quad += 256u)
            {
                const unsigned first = quad * 4u;
                const float4 raw = post4[quad];
                const float4 g = __ldg(gain + quad);
                const float4 output = make_float4(
                    normalizedElement(raw.x, inverse, g.x),
                    normalizedElement(raw.y, inverse, g.y),
                    normalizedElement(raw.z, inverse, g.z),
                    normalizedElement(raw.w, inverse, g.w));
                normalized[quad] = output;
                retainedHCNormQ8Quad(output, codes + first, scales + first / 32u, tid & 7u);
            }
        }
        grid.sync();

        // P1b: Single-wave multi-partition HC Down + overlapped Injection + fused publication.
        {
            const unsigned partitions = prefix.down_partitions.count;
            const unsigned columns = prefix.down.n;
            const bool ordered = prefix.down_fold == HCDownFold::OrderedPartitions;
            if (ordered)
            {
                if constexpr (!GeneralCodebooks)
                {
                    const unsigned bps = static_cast<unsigned>(prefix.down_partitions.blocks_per_partition);
                    const unsigned total_blocks = static_cast<unsigned>(prefix.down.blocks_per_row);
                    const bool has_inject = SupportOptionalWriteAndInject && (prefix.injection_weights != nullptr);
                    const unsigned inject_ctas = has_inject ? 4u : 0u;
                    const unsigned groups64 = columns >> 6;
                    const bool use_smem64_down =
                        ((columns & 63u) == 0u) && (groups64 > 0u) && (groups64 <= 32u) &&
                        (bps <= 16u) && (hc_down_done != nullptr) &&
                        (partitions * groups64 + inject_ctas <= gridDim.x);
                    if (use_smem64_down)
                    {
                        // 230-CTA 64-col SMEM-norm_codes HCDown (46x5, 4 lanes/col int2 1-ahead .cs,
                        // 1 CTA-level atom.acq_rel.gpu per 64-col group, strict 0-ULP!).
                        const unsigned hd_total = partitions * groups64;
                        if (blockIdx.x < hd_total)
                        {
                            const unsigned p = blockIdx.x / groups64;
                            const unsigned grp = blockIdx.x - p * groups64;
                            const unsigned b_begin = p * bps;
                            const unsigned b_end = min(total_blocks, b_begin + bps);
                            const unsigned b_cnt = (b_begin < b_end) ? (b_end - b_begin) : 0u;

                            auto *s_codes_i4 = reinterpret_cast<int4 *>(shared.post);
                            auto *s_scales = reinterpret_cast<float *>(shared.post + 128u);
                            auto *s_done = reinterpret_cast<uint32_t *>(shared.norm);
                            const auto *a_i4 = reinterpret_cast<const int4 *>(prefix.norm_codes + b_begin * 32u);
                            if (tid < b_cnt * 2u)
                                s_codes_i4[tid] = a_i4[tid];
                            if (tid < b_cnt)
                                s_scales[tid] = prefix.norm_scales[b_begin + tid];
                            __syncthreads();

                            const unsigned col_in_w = lane >> 2;
                            const unsigned qp = lane & 3u;
                            const unsigned col = grp * 64u + warp * 8u + col_in_w;
                            const auto *w_i2 = reinterpret_cast<const int2 *>(prefix.down.payload);
                            const auto *w_scales = static_cast<const uint16_t *>(prefix.down.scales);
                            const auto *sa_i2 = reinterpret_cast<const int2 *>(shared.post);

                            float s0 = 0.0f;
                            if (b_cnt > 0u)
                            {
                                std::size_t elem = static_cast<std::size_t>(b_begin) * columns + col;
                                int2 w_cur = ldCsI2(w_i2 + elem * 4u + qp);
                                uint16_t sc_cur = (qp == 0u) ? ldCsU16(w_scales + elem) : 0u;
#pragma unroll 1
                                for (unsigned bi = 0u; bi < b_cnt; ++bi)
                                {
                                    int2 w_nxt{};
                                    uint16_t sc_nxt = 0u;
                                    if (bi + 1u < b_cnt)
                                    {
                                        const std::size_t e_nxt = elem + columns;
                                        w_nxt = ldCsI2(w_i2 + e_nxt * 4u + qp);
                                        if (qp == 0u)
                                            sc_nxt = ldCsU16(w_scales + e_nxt);
                                    }
                                    const int2 av = sa_i2[bi * 4u + qp];
                                    int32_t d = __dp4a(w_cur.y, av.y, __dp4a(w_cur.x, av.x, 0));
                                    d += __shfl_xor_sync(0xffffffffu, d, 1);
                                    d += __shfl_xor_sync(0xffffffffu, d, 2);
                                    if (qp == 0u)
                                    {
                                        const float ws = __half2float(__ushort_as_half(sc_cur));
                                        s0 = __fadd_rn(s0, device_native_quantised_contract::singleScaleBlock(d, ws, s_scales[bi]));
                                    }
                                    elem += columns;
                                    w_cur = w_nxt;
                                    sc_cur = sc_nxt;
                                }
                            }
                            if (qp == 0u)
                                prefix.down_partials[static_cast<std::size_t>(p) * columns + col] = s0;
                            __syncthreads();
                            if (tid == 0u)
                            {
                                std::uint32_t prev = 0u;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                                             : "=r"(prev) : "l"(hc_down_done + grp) : "memory");
#else
                                __threadfence();
                                prev = atomicAdd(hc_down_done + grp, 1u);
#endif
                                s_done[0] = prev + 1u;
                            }
                            __syncthreads();
                            if (s_done[0] == partitions && warp < 2u)
                            {
                                const unsigned column = grp * 64u + warp * 32u + lane;
                                const float *dp_col = prefix.down_partials + column;
                                float total = 0.0f;
                                unsigned part = 0u;
#pragma unroll 1
                                for (; part + 4u <= partitions; part += 4u)
                                {
                                    const float v0 = __ldcg(dp_col + (part + 0u) * columns);
                                    const float v1 = __ldcg(dp_col + (part + 1u) * columns);
                                    const float v2 = __ldcg(dp_col + (part + 2u) * columns);
                                    const float v3 = __ldcg(dp_col + (part + 3u) * columns);
                                    total = __fadd_rn(total, v0);
                                    total = __fadd_rn(total, v1);
                                    total = __fadd_rn(total, v2);
                                    total = __fadd_rn(total, v3);
                                }
#pragma unroll 1
                                for (; part < partitions; ++part)
                                    total = __fadd_rn(total, __ldcg(dp_col + part * columns));
                                prefix.raw_down[column] = total;
                                hc_down_publication::publish<hc_down_publication::OriginalScalePublication, PublishActivated>(
                                    total, prefix.down_publication, column);
                            }
                        }
                        else if constexpr (SupportOptionalWriteAndInject)
                        {
                            if (has_inject && blockIdx.x < hd_total + inject_ctas)
                                retainedHCInjectionRow<Hidden>(prefix, blockIdx.x - hd_total, shared.norm);
                        }
                    }
                    else if (columns % 32u == 0u && prefix.down_partitions.blocks_per_partition <= 32u)
                    {
                        const unsigned col_tiles = columns >> 5;
                        const bool fuse_down_publish = (hc_down_done != nullptr && col_tiles <= 32u);
                        const unsigned half_lane = lane >> 1;
                        const unsigned half_part = lane & 1u;

                        unsigned *s_meta = reinterpret_cast<unsigned *>(shared.norm);
                        if (tid == 0u)
                        {
                            const unsigned avail_down_ctas = (gridDim.x > inject_ctas) ? (gridDim.x - inject_ctas) : 0u;
                            const unsigned cand_slices = (avail_down_ctas >= col_tiles)
                                ? min(partitions, avail_down_ctas / col_tiles) : 0u;
                            const unsigned cand_max_parts = (cand_slices > 0u)
                                ? ((partitions + cand_slices - 1u) / cand_slices) : 0u;
                            const unsigned eff_slices =
                                (fuse_down_publish && cand_slices > 0u && cand_max_parts * bps <= 32u)
                                    ? cand_slices : partitions;
                            const unsigned cta_tasks = eff_slices * col_tiles;
                            s_meta[5] = eff_slices;
                            s_meta[6] = cta_tasks;
                            s_meta[7] = cta_tasks + inject_ctas;
                        }
                        __syncthreads();
#pragma unroll 1
                        for (unsigned cta_task = blockIdx.x; cta_task < s_meta[7]; cta_task += gridDim.x)
                        {
                            if constexpr (SupportOptionalWriteAndInject)
                            {
                                if (cta_task >= s_meta[6])
                                {
                                    retainedHCInjectionRow<Hidden>(prefix, cta_task - s_meta[6], shared.norm);
                                    break;
                                }
                            }
                            if (tid == 0u)
                            {
                                const unsigned eff_slices = s_meta[5];
                                const unsigned slice = cta_task / col_tiles;
                                const unsigned col_tile = cta_task - slice * col_tiles;
                                const unsigned p_begin = (eff_slices == partitions) ? slice : ((slice * partitions) / eff_slices);
                                const unsigned p_end = (eff_slices == partitions) ? (slice + 1u) : (((slice + 1u) * partitions) / eff_slices);
                                const unsigned first = p_begin * bps;
                                const unsigned last = min(total_blocks, p_end * bps);
                                s_meta[0] = col_tile;
                                s_meta[1] = p_begin;
                                s_meta[2] = p_end;
                                s_meta[3] = first;
                                s_meta[4] = (last > first) ? (last - first) : 0u;
                            }
                            __syncthreads();
                            const unsigned col_base = s_meta[0] << 5;
                            const unsigned first = s_meta[3];
                            const unsigned count = s_meta[4];
#pragma unroll 1
                            for (unsigned b = warp; b < count; b += 8u)
                            {
                                const unsigned group = first + b;
                                const unsigned row_base = group * columns + col_base;
                                const int4 a4 = reinterpret_cast<const int4 *>(
                                    prefix.norm_codes + group * 32u)[half_part];
                                const int4 w0 = reinterpret_cast<const int4 *>(
                                    prefix.down.payload + row_base * 32u)[lane];
                                const int4 w1 = reinterpret_cast<const int4 *>(
                                    prefix.down.payload + (row_base + 16u) * 32u)[lane];
                                float act_scale = 0.0f;
                                uint16_t raw_ws0 = 0u, raw_ws1 = 0u;
                                if (half_part == 0u)
                                {
                                    const auto *weight_scales = static_cast<const uint16_t *>(prefix.down.scales);
                                    act_scale = prefix.norm_scales[group];
                                    raw_ws0 = weight_scales[row_base + half_lane];
                                    raw_ws1 = weight_scales[row_base + 16u + half_lane];
                                }
                                int d0 = __dp4a(w0.x, a4.x, 0);
                                int d1 = __dp4a(w1.x, a4.x, 0);
                                d0 = __dp4a(w0.y, a4.y, d0);
                                d1 = __dp4a(w1.y, a4.y, d1);
                                d0 = __dp4a(w0.z, a4.z, d0);
                                d1 = __dp4a(w1.z, a4.z, d1);
                                d0 = __dp4a(w0.w, a4.w, d0);
                                d1 = __dp4a(w1.w, a4.w, d1);
                                const int full0 = d0 + __shfl_xor_sync(0xffffffffu, d0, 1);
                                const int full1 = d1 + __shfl_xor_sync(0xffffffffu, d1, 1);
                                if (half_part == 0u)
                                {
                                    const float ws0 = __half2float(__ushort_as_half(raw_ws0));
                                    const float ws1 = __half2float(__ushort_as_half(raw_ws1));
                                    shared.down_blocks[b][half_lane] =
                                        device_native_quantised_contract::singleScaleBlock(full0, ws0, act_scale);
                                    shared.down_blocks[b][16u + half_lane] =
                                        device_native_quantised_contract::singleScaleBlock(full1, ws1, act_scale);
                                }
                            }
                            __syncthreads();
                            if (warp == 0u)
                            {
                                const unsigned col_tile = s_meta[0];
                                const unsigned p_begin = s_meta[1];
                                const unsigned p_end = s_meta[2];
                                const unsigned first_b = s_meta[3];
#pragma unroll 1
                                for (unsigned p = p_begin; p < p_end; ++p)
                                {
                                    const unsigned pf = p * bps;
                                    const unsigned pl = min(total_blocks, pf + bps);
                                    const unsigned b_off = pf - first_b;
                                    const unsigned b_cnt = (pl > pf) ? (pl - pf) : 0u;
                                    float sum = 0.0f;
#pragma unroll 1
                                    for (unsigned b = 0u; b < b_cnt; ++b)
                                        sum = __fadd_rn(sum, shared.down_blocks[b_off + b][lane]);
                                    prefix.down_partials[p * columns + col_base + lane] = sum;
                                }
                                if (fuse_down_publish)
                                {
                                    __threadfence();
                                    unsigned finished = (lane == 0u) ? (atomicAdd(hc_down_done + col_tile, 1u) + 1u) : 0u;
                                    finished = __shfl_sync(0xffffffffu, finished, 0);
                                    if (finished == s_meta[5])
                                    {
                                        const unsigned column = col_base + lane;
                                        const float *dp_col = prefix.down_partials + column;
                                        float total = 0.0f;
                                        unsigned part = 0u;
#pragma unroll 1
                                        for (; part + 4u <= partitions; part += 4u)
                                        {
                                            const float v0 = __ldcg(dp_col + (part + 0u) * columns);
                                            const float v1 = __ldcg(dp_col + (part + 1u) * columns);
                                            const float v2 = __ldcg(dp_col + (part + 2u) * columns);
                                            const float v3 = __ldcg(dp_col + (part + 3u) * columns);
                                            total = __fadd_rn(total, v0);
                                            total = __fadd_rn(total, v1);
                                            total = __fadd_rn(total, v2);
                                            total = __fadd_rn(total, v3);
                                        }
#pragma unroll 1
                                        for (; part < partitions; ++part)
                                            total = __fadd_rn(total, __ldcg(dp_col + part * columns));
                                        prefix.raw_down[column] = total;
                                        hc_down_publication::publish<hc_down_publication::OriginalScalePublication, PublishActivated>(
                                            total, prefix.down_publication, column);
                                    }
                                }
                            }
                            if (cta_task + gridDim.x < s_meta[7])
                                __syncthreads();
                        }
                    }
                    else
                    {
                        const unsigned global_thread = blockIdx.x * blockDim.x + tid;
                        const unsigned grid_threads = gridDim.x * blockDim.x;
                        for (unsigned task = global_thread; task < partitions * columns; task += grid_threads)
                        {
                            const unsigned column = task % columns;
                            const unsigned partition = task / columns;
                            prefix.down_partials[task] = retainedHCDownPartial(prefix, column, partition);
                        }
                        if constexpr (SupportOptionalWriteAndInject)
                        {
                            if (prefix.injection_weights != nullptr && blockIdx.x < 4u)
                                retainedHCInjectionRow<Hidden>(prefix, blockIdx.x, shared.norm);
                        }
                    }
                }
                else
                {
                    const unsigned global_thread = blockIdx.x * blockDim.x + tid;
                    const unsigned grid_threads = gridDim.x * blockDim.x;
                    for (unsigned task = global_thread; task < partitions * columns; task += grid_threads)
                    {
                        const unsigned column = task % columns;
                        const unsigned partition = task / columns;
                        prefix.down_partials[task] = retainedHCDownPartialGeneral(prefix, column, partition);
                    }
                    if constexpr (SupportOptionalWriteAndInject)
                    {
                        if (prefix.injection_weights != nullptr && blockIdx.x < 4u)
                            retainedHCInjectionRow<Hidden>(prefix, blockIdx.x, shared.norm);
                    }
                }
                grid.sync();
            }
            else if constexpr (SupportOptionalWriteAndInject)
            {
                if (prefix.injection_weights != nullptr && blockIdx.x < 4u)
                    retainedHCInjectionRow<Hidden>(prefix, blockIdx.x, shared.norm);
            }

            const bool down_already_published =
                (!GeneralCodebooks) &&
                (prefix.down_fold == HCDownFold::OrderedPartitions) &&
                (prefix.down.n % 32 == 0) &&
                (prefix.down_partitions.blocks_per_partition <= 32) &&
                (hc_down_done != nullptr) &&
                (static_cast<unsigned>(prefix.down.n) <= 1024u);
            if (!down_already_published)
            {
                const unsigned global_thread = blockIdx.x * blockDim.x + tid;
                const unsigned grid_threads = gridDim.x * blockDim.x;
                for (unsigned first = (global_thread / 32u) * 32u; first < columns; first += grid_threads)
                {
                    const unsigned column = first + lane;
                    float sum = 0.0f;
                    if (ordered)
                    {
                        for (unsigned part = 0u; part < partitions; ++part)
                            sum = __fadd_rn(sum, prefix.down_partials[part * columns + column]);
                    }
                    else
                    {
                        if constexpr (GeneralCodebooks)
                            sum = retainedHCDownPartialGeneral(prefix, column, 0);
                        else
                            sum = retainedHCDownPartial(prefix, column, 0);
                    }
                    prefix.raw_down[column] = sum;
                    hc_down_publication::publish<hc_down_publication::OriginalScalePublication, PublishActivated>(
                        sum, prefix.down_publication, column);
                }
                grid.sync();
            }
        }

        // P1c: 320-CTA 8-channel/CTA 100%-balanced 8-warp (4 branches x 2 K-halves = 5 contiguous blks/warp)
        //      1-ahead streaming `.cs` int2 HC Up + Read (ZERO division, strict 0-ULP!).
        const unsigned hidden = prefix.norm.hidden;
        if constexpr (!GeneralCodebooks)
        {
            if (prefix.up.weights.blocks_per_row == 10u && (hidden & 7u) == 0u)
            {
                const unsigned col_in_tile = lane >> 2;
                const unsigned q_part = lane & 3u;
                const unsigned channel_tiles = hidden >> 3;
                const unsigned up_n = static_cast<unsigned>(prefix.up.weights.n);
                const auto *up_scales = static_cast<const uint16_t *>(prefix.up.weights.scales);
                const unsigned bc = warp >> 1;      // 0..3 branch
                const unsigned bk0 = (warp & 1u) * 5u; // 0 or 5 (5 contiguous blocks/warp!)
                auto *s_prim = reinterpret_cast<float (*)[10][8]>(shared.up.primary);
                auto *s_res = reinterpret_cast<float (*)[10][8]>(shared.up.residual);
                auto *s_log = reinterpret_cast<float (*)[8]>(shared.up.logit);
#pragma unroll 1
                for (unsigned tile = blockIdx.x; tile < channel_tiles; tile += gridDim.x)
                {
                    const unsigned first_channel = tile << 3;
                    std::size_t elem = static_cast<std::size_t>(bk0) * up_n +
                                       bc * hidden + first_channel + col_in_tile;
                    int2 w_cur = ldCsI2(reinterpret_cast<const int2 *>(prefix.up.weights.payload + elem * 32u) + q_part);
                    uint32_t sc_cur = (q_part == 0u) ? static_cast<uint32_t>(ldCsU16(up_scales + elem)) : 0u;
#pragma unroll 1
                    for (unsigned step = 0u; step < 5u; ++step)
                    {
                        const unsigned gc = bk0 + step;
                        int2 w_next{};
                        uint32_t sc_next = 0u;
                        if (step + 1u < 5u)
                        {
                            const std::size_t elem_next = elem + up_n;
                            w_next = ldCsI2(reinterpret_cast<const int2 *>(prefix.up.weights.payload + elem_next * 32u) + q_part);
                            if (q_part == 0u)
                                sc_next = static_cast<uint32_t>(ldCsU16(up_scales + elem_next));
                        }
                        const int2 p2 = reinterpret_cast<const int2 *>(prefix.up.primary + gc * 32u)[q_part];
                        const int2 r2 = reinterpret_cast<const int2 *>(prefix.up.residual + gc * 32u)[q_part];
                        int pd = __dp4a(w_cur.x, p2.x, 0);
                        int rd = __dp4a(w_cur.x, r2.x, 0);
                        pd = __dp4a(w_cur.y, p2.y, pd);
                        rd = __dp4a(w_cur.y, r2.y, rd);
                        pd += __shfl_xor_sync(0xffffffffu, pd, 1);
                        rd += __shfl_xor_sync(0xffffffffu, rd, 1);
                        pd += __shfl_xor_sync(0xffffffffu, pd, 2);
                        rd += __shfl_xor_sync(0xffffffffu, rd, 2);
                        if (q_part == 0u)
                        {
                            const float ws = __half2float(__ushort_as_half(static_cast<uint16_t>(sc_cur)));
                            s_prim[bc][gc][col_in_tile] =
                                device_native_quantised_contract::singleScaleBlock(pd, ws, prefix.up.primaryScales[gc]);
                            s_res[bc][gc][col_in_tile] =
                                device_native_quantised_contract::singleScaleBlock(rd, ws, prefix.up.residualScales[gc]);
                        }
                        elem += up_n;
                        w_cur = w_next;
                        sc_cur = sc_next;
                    }
                    __syncthreads();
                    if (tid < 32u)
                    {
                        const unsigned branch = tid >> 3;
                        const unsigned ch = tid & 7u;
                        float primary = 0.0f, residual = 0.0f;
#pragma unroll
                        for (unsigned group = 0u; group < 10u; ++group)
                        {
                            primary = __fadd_rn(primary, s_prim[branch][group][ch]);
                            residual = __fadd_rn(residual, s_res[branch][group][ch]);
                        }
                        const float logit = __fadd_rn(primary, residual);
                        if constexpr (PublishUp)
                            prefix.up.output[branch * hidden + first_channel + ch] = logit;
                        s_log[branch][ch] = logit;
                    }
                    __syncthreads();
                    if (tid < 8u)
                    {
                        float mixed = 0.0f;
#pragma unroll
                        for (unsigned branch = 0u; branch < 4u; ++branch)
                            mixed = appendReadBranch(mixed, s_log[branch][tid],
                                prefix.norm.output[branch * hidden + first_channel + tid]);
                        prefix.mixed[first_channel + tid] = mixed * 0.25f;
                    }
                    if (tile + gridDim.x < channel_tiles)
                        __syncthreads();
                }
                grid.sync();
                return;
            }
        }

        // Complete general path for non-10-block HC Up widths or arbitrary codebooks.
        constexpr unsigned branch_width = retained_hc_read_warp_channels;
        const unsigned branch = lane / branch_width;
        const unsigned read_warp = (tid / 32u) * gridDim.x + blockIdx.x;
        const unsigned grid_threads = gridDim.x * blockDim.x;
        for (unsigned first = read_warp * branch_width; first < hidden;
             first += (grid_threads / 32u) * branch_width)
        {
            const unsigned channel = first + (lane % branch_width);
            const unsigned column = branch * hidden + channel;
            float logit;
            if constexpr (GeneralCodebooks)
                logit = retainedHCUpColumnGeneral(prefix.up, column);
            else
                logit = retainedHCUpColumn(prefix.up, column);
            if constexpr (PublishUp)
                prefix.up.output[column] = logit;
            float mixed = 0.0f;
#pragma unroll
            for (unsigned current = 0u; current < 4u; ++current)
            {
                const float term = __shfl_sync(0xffffffffu, logit, current * branch_width + (lane % branch_width));
                if (branch == 0u)
                    mixed = appendReadBranch(mixed, term, prefix.norm.output[current * hidden + channel]);
            }
            if (branch == 0u)
                prefix.mixed[channel] = mixed * 0.25f;
        }
        grid.sync();
    }
} // namespace llaminar2::cuda::qwen4exp::subtile_detail
