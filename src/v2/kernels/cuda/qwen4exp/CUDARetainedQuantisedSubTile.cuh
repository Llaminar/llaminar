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
     * Uses 3x 64-bit `uint2` loads (24B/lane -> 768B coalesced across 32 contiguous cols, 384B across
     * 16 contiguous cols) + packed `__vsub4` 6-bit expansion + 100% active metadata & FP32 publication.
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

        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = blk_begin; b < blk_end; ++b)
        {
            const std::size_t linear = static_cast<std::size_t>(b) * n + col;
            const uint8_t *p = w.payload + linear * 24u;
            const uint2 ql01 = reinterpret_cast<const uint2 *>(p)[0];
            const uint2 ql23 = reinterpret_cast<const uint2 *>(p)[1];
            const uint2 qh01 = reinterpret_cast<const uint2 *>(p)[2];
            const int4 a_lo = reinterpret_cast<const int4 *>(act_codes + b * 32u)[0];
            const int4 a_hi = reinterpret_cast<const int4 *>(act_codes + b * 32u)[1];

            const uint32_t qhl = qh01.x;
            const uint32_t qhh = qh01.y;
            int d_lo = __dp4a(static_cast<int32_t>(__vsub4((ql01.x & 0x0F0F0F0Fu) | expandQ6HighByte(qhl & 0xFFu), 0x20202020u)), a_lo.x, 0);
            d_lo = __dp4a(static_cast<int32_t>(__vsub4((ql01.y & 0x0F0F0F0Fu) | expandQ6HighByte((qhl >> 8) & 0xFFu), 0x20202020u)), a_lo.y, d_lo);
            d_lo = __dp4a(static_cast<int32_t>(__vsub4((ql23.x & 0x0F0F0F0Fu) | expandQ6HighByte((qhl >> 16) & 0xFFu), 0x20202020u)), a_lo.z, d_lo);
            d_lo = __dp4a(static_cast<int32_t>(__vsub4((ql23.y & 0x0F0F0F0Fu) | expandQ6HighByte(qhl >> 24), 0x20202020u)), a_lo.w, d_lo);

            int d_hi = __dp4a(static_cast<int32_t>(__vsub4(((ql01.x >> 4) & 0x0F0F0F0Fu) | expandQ6HighByte(qhh & 0xFFu), 0x20202020u)), a_hi.x, 0);
            d_hi = __dp4a(static_cast<int32_t>(__vsub4(((ql01.y >> 4) & 0x0F0F0F0Fu) | expandQ6HighByte((qhh >> 8) & 0xFFu), 0x20202020u)), a_hi.y, d_hi);
            d_hi = __dp4a(static_cast<int32_t>(__vsub4(((ql23.x >> 4) & 0x0F0F0F0Fu) | expandQ6HighByte((qhh >> 16) & 0xFFu), 0x20202020u)), a_hi.z, d_hi);
            d_hi = __dp4a(static_cast<int32_t>(__vsub4(((ql23.y >> 4) & 0x0F0F0F0Fu) | expandQ6HighByte(qhh >> 24), 0x20202020u)), a_hi.w, d_hi);

            const auto meta = ::llaminar2::native_quantised_scale::metadataPlanes(w);
            const auto addr = ::llaminar2::native_quantised_scale::blockMajorAddress(meta, b, col, n);
            const auto words = ::llaminar2::native_quantised_scale::loadBlockMetadata<kQ6K>(meta, addr);
            sum = __fadd_rn(sum,
                ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<kQ6K>(
                    d_lo, d_hi, act_scales[b], words.primary, words.secondary,
                    0u, 0, 0, 0, 0u, 0, 0, 0, 0));
        }
        return sum;
    }

    /**
     * @brief Vectorized 1-lane/col Q5_K/Q5_1 (codebook 7) K32 range accumulator (0 shuffles, 100% active lanes).
     *
     * Uses 5x 32-bit loads (20B/lane -> 640B coalesced across 32 contiguous cols, 320B across 16 cols),
     * `__dp4a` activation sum, and 100% active metadata & FP32 publication.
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

        float sum = 0.0f;
#pragma unroll 1
        for (unsigned b = blk_begin; b < blk_end; ++b)
        {
            const std::size_t linear = static_cast<std::size_t>(b) * n + col;
            const auto *p32 = reinterpret_cast<const uint32_t *>(w.payload + linear * 20u);
            const uint32_t r0 = p32[0], r1 = p32[1], r2 = p32[2], r3 = p32[3], qh = p32[4];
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

            const auto meta = ::llaminar2::native_quantised_scale::metadataPlanes(w);
            const auto addr = ::llaminar2::native_quantised_scale::blockMajorAddress(meta, b, col, n);
            const auto words = ::llaminar2::native_quantised_scale::loadBlockMetadata<kQ5K>(meta, addr);
            sum = __fadd_rn(sum,
                ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<kQ5K>(
                    d, 0, act_scales[b], words.primary, words.secondary,
                    0u, sum_a, 0, 0, 0u, 0, 0, 0, 0));
        }
        return sum;
    }
} // namespace llaminar2::cuda::qwen4exp::subtile_detail
