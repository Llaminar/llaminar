/**
 * @file ROCmRetainedKpartProjection.cuh
 * @brief Shared resident native K32 decode and original ordered K-partition arithmetic (HIP).
 *
 * ROCm participant-local megakernels reuse the same prepared encoding and
 * ascending partition tree as the CUDA retained projection. The canonical
 * decoder is the HIP adapter (rocm_q8_residual::NativeDecoder) that includes
 * the unchanged DeviceNativeQuantisedDecodeBody, so source formats, metadata
 * factors and correction trees cannot drift between the ordinary ROCm native
 * projection and this retained per-block authority. This code never chooses a
 * top-level launch, makes a dense weight copy, or changes the serial ROCm
 * dispatch's K partition schedule; callers supply the output publication.
 */
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"
#include "kernels/rocm/common/ROCmSignedDot4.h"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"
#include "kernels/rocm/gemm/ROCmDenseK32Activation.cuh"

namespace llaminar2::rocm::retained_projection
{
    /** @brief Fixed shared-memory batch of ascending K partitions, not a limit on native K. */
    inline constexpr unsigned kPartitionChunk = 32u;

    /** @brief Exact all-codebook K32 block dot contribution for one ROCm NativeQuantised matrix. */
    template <uint8_t CodebookId>
    __device__ __forceinline__ float retainedNativeQuantisedBlockContribution(
        const DeviceNativeQuantisedMatrixDesc &desc, unsigned block_idx, unsigned column,
        const int8_t *codes, float act_scale, ::llaminar2::rocm_q8_residual::NativeDecoder &decoder)
    {
        using Traits = ::llaminar2::rocm_q8_residual::NativeDecoder::CodebookTraits<CodebookId>;
        const auto *a4 = reinterpret_cast<const int4 *>(codes);
        const int4 lo = a4[0], hi = a4[1];
        const int32_t a[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
        const auto meta = ::llaminar2::native_quantised_scale::metadataPlanes(desc);
        const auto addr = ::llaminar2::native_quantised_scale::blockMajorAddress(
            meta, block_idx, column, static_cast<unsigned>(desc.n));
        const uint8_t *payload = desc.payload + addr.linear * Traits::payload_bytes;
        int32_t w[8];
        decoder.decode_groups<CodebookId>(payload, w);
        const auto words = ::llaminar2::native_quantised_scale::loadBlockMetadata<CodebookId>(meta, addr);
        const uint16_t primary = words.primary;
        const uint16_t secondary = Traits::requires_secondary_metadata ? words.secondary : 0u;
        const uint32_t emin = Traits::is_dual_scale_asym ? words.emin : 0u;
        namespace dot = ::llaminar2::rocm_integer_contract;

        if constexpr (Traits::is_dual_scale)
        {
            int dot_lo = 0, dot_hi = 0, sum_lo = 0, sum_hi = 0;
#pragma unroll
            for (int g = 0; g < 4; ++g)
            {
                dot_lo = dot::signedDot4(a[g], w[g], dot_lo);
                dot_hi = dot::signedDot4(a[g + 4], w[g + 4], dot_hi);
                sum_lo = dot::signedDot4(a[g], 0x01010101, sum_lo);
                sum_hi = dot::signedDot4(a[g + 4], 0x01010101, sum_hi);
            }
            uint16_t iq1m_qh = 0u;
            int sg0 = 0, sg1 = 0, sg2 = 0, sg3 = 0;
            if constexpr (Traits::is_iq1_m)
            {
                iq1m_qh = static_cast<uint16_t>(payload[4]) | (static_cast<uint16_t>(payload[5]) << 8u);
                sg0 = dot::signedDot4(a[0], 0x01010101, 0) + dot::signedDot4(a[1], 0x01010101, 0);
                sg1 = dot::signedDot4(a[2], 0x01010101, 0) + dot::signedDot4(a[3], 0x01010101, 0);
                sg2 = dot::signedDot4(a[4], 0x01010101, 0) + dot::signedDot4(a[5], 0x01010101, 0);
                sg3 = dot::signedDot4(a[6], 0x01010101, 0) + dot::signedDot4(a[7], 0x01010101, 0);
            }
            return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                dot_lo, dot_hi, act_scale, primary, secondary, emin, sum_lo + sum_hi, sum_lo, sum_hi,
                iq1m_qh, sg0, sg1, sg2, sg3);
        }
        else
        {
            int d = 0, sum_a = 0;
#pragma unroll
            for (int g = 0; g < 8; ++g)
            {
                d = dot::signedDot4(a[g], w[g], d);
                if constexpr (Traits::is_asymmetric)
                    sum_a = dot::signedDot4(a[g], 0x01010101, sum_a);
            }
            return decoder.template native_quantised_block_contribution_from_reduced_terms_rn<CodebookId>(
                d, 0, act_scale, primary, secondary, 0u, sum_a, 0, 0, 0u, 0, 0, 0, 0);
        }
    }

    /** @brief Runtime-dispatched all-codebook K32 block dot contribution. */
    static __device__ __forceinline__ float retainedNativeQuantisedBlockDynamic(
        const DeviceNativeQuantisedMatrixDesc &desc, unsigned block_idx, unsigned column,
        const int8_t *codes, float act_scale, ::llaminar2::rocm_q8_residual::NativeDecoder &decoder)
    {
        switch (desc.codebook_id)
        {
        case 0:  return retainedNativeQuantisedBlockContribution<0>(desc, block_idx, column, codes, act_scale, decoder);
        case 4:  return retainedNativeQuantisedBlockContribution<4>(desc, block_idx, column, codes, act_scale, decoder);
        case 5:  return retainedNativeQuantisedBlockContribution<5>(desc, block_idx, column, codes, act_scale, decoder);
        case 6:  return retainedNativeQuantisedBlockContribution<6>(desc, block_idx, column, codes, act_scale, decoder);
        case 7:  return retainedNativeQuantisedBlockContribution<7>(desc, block_idx, column, codes, act_scale, decoder);
        case 8:  return retainedNativeQuantisedBlockContribution<8>(desc, block_idx, column, codes, act_scale, decoder);
        case 9:  return retainedNativeQuantisedBlockContribution<9>(desc, block_idx, column, codes, act_scale, decoder);
        case 10: return retainedNativeQuantisedBlockContribution<10>(desc, block_idx, column, codes, act_scale, decoder);
        case 11: return retainedNativeQuantisedBlockContribution<11>(desc, block_idx, column, codes, act_scale, decoder);
        case 12: return retainedNativeQuantisedBlockContribution<12>(desc, block_idx, column, codes, act_scale, decoder);
        case 13: return retainedNativeQuantisedBlockContribution<13>(desc, block_idx, column, codes, act_scale, decoder);
        case 14: return retainedNativeQuantisedBlockContribution<14>(desc, block_idx, column, codes, act_scale, decoder);
        case 15: return retainedNativeQuantisedBlockContribution<15>(desc, block_idx, column, codes, act_scale, decoder);
        case 16: return retainedNativeQuantisedBlockContribution<16>(desc, block_idx, column, codes, act_scale, decoder);
        case 17: return retainedNativeQuantisedBlockContribution<17>(desc, block_idx, column, codes, act_scale, decoder);
        case 19: return retainedNativeQuantisedBlockContribution<19>(desc, block_idx, column, codes, act_scale, decoder);
        case ::llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook:
            return retainedNativeQuantisedBlockContribution<::llaminar2::kNativeQuantisedIQ4XSSourceScaleCodebook>(
                desc, block_idx, column, codes, act_scale, decoder);
        case ::llaminar2::kNativeQuantisedMXFP4Codebook:
            return retainedNativeQuantisedBlockContribution<::llaminar2::kNativeQuantisedMXFP4Codebook>(
                desc, block_idx, column, codes, act_scale, decoder);
        case ::llaminar2::kNativeQuantisedQ2_0Codebook:
            return retainedNativeQuantisedBlockContribution<::llaminar2::kNativeQuantisedQ2_0Codebook>(
                desc, block_idx, column, codes, act_scale, decoder);
        default:
            __builtin_trap();
            return 0.0f;
        }
    }

    /**
     * @brief Fold a native 32-column tile using its original public M1 arithmetic.
     * @tparam GeneralCodebooks Same contract as the CUDA retained fold (all codebooks).
     * @param w Prepared, native-density weights in the original block-major layout.
     * @param kb Number of original ascending K partitions resolved by the backend dispatcher.
     * @param bps Original blocks per partition, including a possible last short partition.
     * @param col_base First live column of this tile.
     * @param act_codes Shared or arena-owned K32 codes for the current single row.
     * @param act_scales Matching FP32 row scales, unchanged from ordinary native GEMV.
     * @param partials CTA scratch for @ref kPartitionChunk original partition results.
     * @return The final value in the first warp's corresponding live column lane.
     */
    template <bool GeneralCodebooks>
    __device__ __forceinline__ float foldTile32(const DeviceNativeQuantisedMatrixDesc &w,
        unsigned kb, unsigned bps, unsigned col_base, const int8_t *act_codes,
        const float *act_scales, float (*partials)[32],
        ::llaminar2::rocm_q8_residual::NativeDecoder &decoder)
    {
        const unsigned tid = threadIdx.x;
        const unsigned warp = tid >> 5;
        const unsigned lane = tid & 31u;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        // The canonical decoder authority is used for every encoding; the Q8
        // LDS-accelerated sub-tiles are a later measured optimization, never a
        // different numerical contract (integer dot is exact in either tree).
        float total = 0.0f;
#pragma unroll 1
        for (unsigned p_base = 0u; p_base < kb; p_base += kPartitionChunk)
        {
            const unsigned chunk = min(kPartitionChunk, kb - p_base);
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
                        sum = __fadd_rn(sum, retainedNativeQuantisedBlockDynamic(
                            w, b, col, act_codes + b * 32u, act_scales[b], decoder));
                }
                partials[dp][lane] = sum;
            }
            __syncthreads();
            if (warp == 0u && col < n)
            {
#pragma unroll 1
                for (unsigned dp = 0u; dp < chunk; ++dp)
                    total = __fadd_rn(total, partials[dp][lane]);
            }
            __syncthreads();
        }
        return total;
    }
} // namespace llaminar2::rocm::retained_projection
