/**
 * @file CUDARetainedKpartProjection.cuh
 * @brief Shared resident native K32 decode and original ordered K-partition arithmetic.
 *
 * CUDA participant-local megakernels reuse the same prepared encoding and
 * ascending partition tree. This code never chooses a top-level launch, makes
 * a dense weight copy, or changes the serial dispatch's K partition schedule.
 * Callers supply the output publication; an attention-specific arrangement
 * (such as an interleaved output gate) is not a property of the projection.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedDecodeCommon.cuh"
#include "CUDADenseK32Activation.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace llaminar2::cuda::retained_projection
{
    /** @brief Fixed shared-memory batch of ascending K partitions, not a limit on native K. */
    inline constexpr unsigned kPartitionChunk = 32u;

    /** @brief Exact all-23-codebook K32 block dot contribution for one CUDA NativeQuantised matrix. */
    template<uint8_t CodebookId>
    __device__ __forceinline__ float retainedNativeQuantisedBlockContribution(
        const DeviceNativeQuantisedMatrixDesc& desc,
        unsigned block_idx,
        unsigned column,
        const int8_t* codes,
        float act_scale)
    {
        using Traits = ::llaminar2::cuda_native_quantised::CodebookTraits<CodebookId>;
        const auto* a4 = reinterpret_cast<const int4*>(codes);
        const int4 lo = a4[0], hi = a4[1];
        const int32_t a[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const auto meta = ::llaminar2::native_quantised_scale::metadataPlanes(desc);
        const auto addr = ::llaminar2::native_quantised_scale::blockMajorAddress(
            meta, block_idx, column, static_cast<unsigned>(desc.n));
        const uint8_t* payload = desc.payload + addr.linear * Traits::payload_bytes;
        int32_t w[8];
        ::llaminar2::cuda_native_quantised::decode_groups_vec<CodebookId>(payload, w);
        const auto words = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(meta, addr);
        const uint16_t primary = words.primary;
        const uint16_t secondary = Traits::requires_secondary_metadata ? words.secondary : 0u;
        const uint32_t emin = Traits::is_dual_scale_asym ? words.emin : 0u;

        if constexpr (Traits::is_dual_scale)
        {
            int dot_lo = 0, dot_hi = 0, sum_lo = 0, sum_hi = 0;
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                dot_lo = __dp4a(a[g], w[g], dot_lo);
                dot_hi = __dp4a(a[g + 4], w[g + 4], dot_hi);
                sum_lo = __dp4a(a[g], 0x01010101, sum_lo);
                sum_hi = __dp4a(a[g + 4], 0x01010101, sum_hi);
            }
            uint16_t iq1m_qh = 0u;
            int sg0 = 0, sg1 = 0, sg2 = 0, sg3 = 0;
            if constexpr (Traits::is_iq1_m)
            {
                iq1m_qh = static_cast<uint16_t>(payload[4]) | (static_cast<uint16_t>(payload[5]) << 8u);
                sg0 = __dp4a(a[0], 0x01010101, 0) + __dp4a(a[1], 0x01010101, 0);
                sg1 = __dp4a(a[2], 0x01010101, 0) + __dp4a(a[3], 0x01010101, 0);
                sg2 = __dp4a(a[4], 0x01010101, 0) + __dp4a(a[5], 0x01010101, 0);
                sg3 = __dp4a(a[6], 0x01010101, 0) + __dp4a(a[7], 0x01010101, 0);
            }
            return ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                dot_lo, dot_hi, act_scale, primary, secondary, emin,
                sum_lo + sum_hi, sum_lo, sum_hi, iq1m_qh, sg0, sg1, sg2, sg3);
        }
        else
        {
            int dot = 0, sum_a = 0;
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                dot = __dp4a(a[g], w[g], dot);
                if constexpr (Traits::is_asymmetric)
                    sum_a = __dp4a(a[g], 0x01010101, sum_a);
            }
            return ::llaminar2::cuda_native_quantised::native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                dot, 0, act_scale, primary, secondary, 0u, sum_a, 0, 0, 0u, 0, 0, 0, 0);
        }
    }

    /**
     * @brief Runtime-dispatched all-23-codebook K32 block dot contribution.
     * A template, so that only its callers need the IQ grid tables: some units
     * that include this header cannot link them.
     */
    template <class Matrix>
    __device__ __forceinline__ float retainedNativeQuantisedBlockDynamic(
        const Matrix& desc,
        unsigned block_idx,
        unsigned column,
        const int8_t* codes,
        float act_scale)
    {
        switch (desc.codebook_id)
        {
        case 0:  return retainedNativeQuantisedBlockContribution<0>(desc, block_idx, column, codes, act_scale);
        case 4:  return retainedNativeQuantisedBlockContribution<4>(desc, block_idx, column, codes, act_scale);
        case 5:  return retainedNativeQuantisedBlockContribution<5>(desc, block_idx, column, codes, act_scale);
        case 6:  return retainedNativeQuantisedBlockContribution<6>(desc, block_idx, column, codes, act_scale);
        case 7:  return retainedNativeQuantisedBlockContribution<7>(desc, block_idx, column, codes, act_scale);
        case 8:  return retainedNativeQuantisedBlockContribution<8>(desc, block_idx, column, codes, act_scale);
        case 9:  return retainedNativeQuantisedBlockContribution<9>(desc, block_idx, column, codes, act_scale);
        case 10: return retainedNativeQuantisedBlockContribution<10>(desc, block_idx, column, codes, act_scale);
        case 11: return retainedNativeQuantisedBlockContribution<11>(desc, block_idx, column, codes, act_scale);
        case 12: return retainedNativeQuantisedBlockContribution<12>(desc, block_idx, column, codes, act_scale);
        case 13: return retainedNativeQuantisedBlockContribution<13>(desc, block_idx, column, codes, act_scale);
        case 14: return retainedNativeQuantisedBlockContribution<14>(desc, block_idx, column, codes, act_scale);
        case 15: return retainedNativeQuantisedBlockContribution<15>(desc, block_idx, column, codes, act_scale);
        case 16: return retainedNativeQuantisedBlockContribution<16>(desc, block_idx, column, codes, act_scale);
        case 17: return retainedNativeQuantisedBlockContribution<17>(desc, block_idx, column, codes, act_scale);
        case 19: return retainedNativeQuantisedBlockContribution<19>(desc, block_idx, column, codes, act_scale);
        case ::llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook:
            return retainedNativeQuantisedBlockContribution<::llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook>(
                desc, block_idx, column, codes, act_scale);
        case ::llaminar2::kNativeQuantisedMXFP4Codebook:
            return retainedNativeQuantisedBlockContribution<::llaminar2::kNativeQuantisedMXFP4Codebook>(
                desc, block_idx, column, codes, act_scale);
        case ::llaminar2::kNativeQuantisedQ2_0Codebook:
            return retainedNativeQuantisedBlockContribution<::llaminar2::kNativeQuantisedQ2_0Codebook>(
                desc, block_idx, column, codes, act_scale);
        default:
            __trap();
            return 0.0f;
        }
    }

    /** @brief Coalesced 256B/warp 8-column Q8_0 sub-tile (zero register spills). */
    __device__ __forceinline__ float accumulateQ8SubTile8(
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

    /** @brief Coalesced 512B/warp 16-column Q8_0 sub-tile (2 lanes/col int4, zero register spills). */
    __device__ __forceinline__ float accumulateQ8SubTile16(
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
        const unsigned col_in_sub = lane >> 1; // 0..15
        const unsigned half_part = lane & 1u;  // 0..1 (16B int4 per lane)
        const unsigned col = col_sub + col_in_sub;
        const bool valid_col = col < n;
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

    /**
     * @brief Fold a native 32-column tile using its original public M1 arithmetic.
     * @tparam GeneralCodebooks Whether any tile in this resident program can have a non-Q8_0 encoding.
     * @param w Prepared, native-density weights in the original block-major layout.
     * @param kb Number of original ascending K partitions resolved by the backend dispatcher.
     * @param bps Original blocks per partition, including a possible last short partition.
     * @param col_base First live column of this tile.
     * @param act_codes Shared or arena-owned K32 codes for the current single row.
     * @param act_scales Matching FP32 row scales, unchanged from ordinary native GEMV.
     * @param partials CTA scratch for @ref kPartitionChunk original partition results.
     * @return The final value in the first warp's corresponding live column lane.
     * @details Exactly 256 CTA threads participate, including a partial final
     * tile. No block can see, publish or reduce a different block's partials.
     */
    template <bool GeneralCodebooks>
    __device__ __forceinline__ float foldTile32(const DeviceNativeQuantisedMatrixDesc &w,
        unsigned kb, unsigned bps, unsigned col_base, const int8_t *act_codes,
        const float *act_scales, float (*partials)[32])
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);

        float total = 0.0f;
#pragma unroll 1
        for (unsigned p_base = 0u; p_base < kb; p_base += kPartitionChunk)
        {
            const unsigned chunk = min(kPartitionChunk, kb - p_base);
            if constexpr (!GeneralCodebooks)
            {
                const auto *w_scales = static_cast<const uint16_t *>(w.scales);
                if ((chunk & 3u) == 0u)
                {
                    // 512B/warp LDG.E.128 path (2 sub-tiles x 16 cols, 1 shuffle/block).
                    const unsigned col_in_sub = lane >> 1;
                    const unsigned half_part = lane & 1u;
                    const unsigned total_warp_tasks = 2u * chunk;
#pragma unroll 1
                    for (unsigned task = warp; task < total_warp_tasks; task += 8u)
                    {
                        const unsigned dp = task >> 1;
                        const unsigned p = p_base + dp;
                        const unsigned st = task & 1u;
                        const unsigned blk_begin = p * bps;
                        const unsigned blk_end = min(blocks, blk_begin + bps);
                        const float sum = accumulateQ8SubTile16(
                            w, w_scales, act_codes, act_scales, col_base + st * 16u, blk_begin, blk_end, lane);
                        if (half_part == 0u)
                            partials[dp][st * 16u + col_in_sub] = sum;
                    }
                }
                else
                {
                    const unsigned col_in_sub = lane >> 2;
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
                        const float sum = accumulateQ8SubTile8(
                            w, w_scales, act_codes, act_scales, col_base + st * 8u, blk_begin, blk_end, lane);
                        if (q_part == 0u)
                            partials[dp][st * 8u + col_in_sub] = sum;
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
                            sum = __fadd_rn(sum, retainedNativeQuantisedBlockDynamic(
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

        return total;
    }
} // namespace llaminar2::cuda::retained_projection
