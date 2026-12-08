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
        unsigned blk_end)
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

                int sum_a = __dp4a(a_lo.x, 0x01010101, 0);
                sum_a = __dp4a(a_lo.y, 0x01010101, sum_a);
                sum_a = __dp4a(a_lo.z, 0x01010101, sum_a);
                sum_a = __dp4a(a_lo.w, 0x01010101, sum_a);
                sum_a = __dp4a(a_hi.x, 0x01010101, sum_a);
                sum_a = __dp4a(a_hi.y, 0x01010101, sum_a);
                sum_a = __dp4a(a_hi.z, 0x01010101, sum_a);
                sum_a = __dp4a(a_hi.w, 0x01010101, sum_a);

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
} // namespace llaminar2::cuda::qwen4exp::subtile_detail
