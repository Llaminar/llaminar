/**
 * @file CPUNativeQuantisedCodebookPanelsAVX512.h
 * @brief Cache-adaptive, 1-half-at-a-time L1d-resident AVX-512 VNNI prefill panels
 *        for all 23 NativeQuantised codebooks (strictly zero AMX instructions).
 *
 * All tiling dimensions (`k_slice_depth` in {8, 16, 24}, `outer_band_rows` aligned to 6
 * in [12, 192], software prefetch lookahead, and L3-gated `_mm512_stream_ps` NT stores)
 * are computed at runtime from `CPUNativeQuantisedAVX512CachePlan.h`, never hardcoded to
 * any single microarchitecture.
 *
 * Packing ONE 32-column half at a time (`panel_h[k_slice_depth]`) alongside an L1d-bounded
 * 32-column stack output band (`half_out[outer_band_rows][32]`) eliminates all L1d thrashing
 * on large M (128/256+) and keeps BOTH families 100% spill-free in ZMM registers:
 *
 * - Family A (Single-Scale 32-col Half-Panel, 6-row x 2-ZMM VNNI = 27 ZMMs, 0 spills):
 *   Q8_Direct (Q8_0/Q8_1/Q8_K), Q4_K (5), Q5_K (7), IQ4_XS (4/SourceScale), IQ4_NL (4),
 *   Q4_0 (0), Q4_1 (5/asym), Q2_0 (21), Q5_0 (6), Q5_1 (6/asym), MXFP4 (20),
 *   IQ3_S (11), IQ3_XXS (12), IQ2_XXS (15), IQ1_S (16).
 * - Family B (Dual-Scale 32-col Half-Panel, 4-row x 2-ZMM VNNI = 27 ZMMs, 0 fp/lt spills):
 *   Q6_K (8), Q3_K (9), Q2_K (10), IQ2_S (13), IQ2_XS (14), IQ1_M (17).
 *
 * Shared between dense prefill (`CPUNativeQuantisedGemmKernel.cpp`) and grouped MoE /
 * shared-expert prefill (`CPUNativeQuantisedGroupedMoE.cpp`), maintaining 0-ULP bit-exact
 * parity with serial M=1 decode under both `BackendNative` and `GPUAlignedExpert`.
 */

#pragma once

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "CPUNativeAVX2Gemv.h"
#include "CPUNativeQuantisedAVX512CachePlan.h"
#include "CPUNativeQuantisedAVX512CompactKernels.h"
#include "CPUNativeQuantisedCodedMetadata.h"
#include "CPUNativeQuantisedContributionContract.h"
#include "CPUNativeQuantisedFP16.h"
#include "CPUNativeQuantisedGemv.h"
#include "CPUNativeQuantisedMultiScaleKernels.h"
#include "CPUNativeQuantisedPackedWeights.h"
#include "CPUNativeQuantisedQ5X86Kernels.h"
#include "CPUNativeQuantisedQ6Kernels.h"
#include "tensors/BlockStructures.h"

namespace llaminar2::cpu::native_quantised
{
    /** @brief Panel accumulation boundary across K slices and ordered K partitions. */
    enum class PanelAccumMode : uint8_t
    {
        Write,       ///< Start fresh from +0 and overwrite destination.
        Accumulate,  ///< Resume in-flight accumulation within the same K partition.
        FoldOrdered, ///< Start fresh from +0 and fold into existing earlier-partition destination.
    };

    namespace codebook_panels
    {
        inline constexpr int kPanelChunkCols = avx512_cache_plan::kPanelChunkColsAVX512;
        inline constexpr int kMaxPanelDepth = avx512_cache_plan::kMaxPanelDepthAVX512;
        inline constexpr int kMaxExtraPanelDepth = avx512_cache_plan::kMaxExtraPanelDepthAVX512;
        inline constexpr int kMaxOuterBand = avx512_cache_plan::kMaxOuterBandAVX512;
        inline constexpr int kPanelDepth = 8; // Compatibility alias for legacy references

        struct alignas(64) AlignedPanelChunkRow
        {
            float v[kPanelChunkCols];
        };

        /** @brief Enumerate exact compile-time AVX-512 codebook panel specializations (all 23 codebooks). */
        enum class PanelCodebookKind : uint8_t
        {
            None = 0,
            // Family A: Single-scale 32-col half-panel (6-row x 2-ZMM VNNI, 0 spills)
            Q8_Direct,
            Q4_K,
            Q5_K,
            IQ4_XS,
            IQ4_NL,
            Q4_0,
            Q4_1,
            Q2_0,
            Q5_0,
            Q5_1,
            MXFP4,
            IQ3_S,
            IQ3_XXS,
            IQ2_XXS,
            IQ1_S,
            // Family B: Dual-scale 32-col half-panel (4-row x 2-ZMM VNNI, 0 fp/lt spills)
            Q6_K,
            Q3_K,
            Q2_K,
            IQ2_S,
            IQ2_XS,
            IQ1_M,
        };

        /** @brief Classify any prepared NativeQuantised matrix into its exact AVX-512 panel family. */
        [[nodiscard]] inline PanelCodebookKind classifyCodebookPanelAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            if (p.usesQ6KNativeDualScale())
                return PanelCodebookKind::Q6_K;
            switch (p.encoding)
            {
            case CPUNativeQuantisedEncoding::SignedInt8SingleScale:
                if (!p.is_asymmetric && p.scaleEncoding() == CPUNativeQuantisedScaleEncoding::FP16)
                    return PanelCodebookKind::Q8_Direct;
                return PanelCodebookKind::None;
            case CPUNativeQuantisedEncoding::Q4KSuperblockCoded:
                return PanelCodebookKind::Q4_K;
            case CPUNativeQuantisedEncoding::NibbleLUTSourceScale:
                if (p.codebook_id == 4)
                    return PanelCodebookKind::IQ4_XS;
                return PanelCodebookKind::None;
            case CPUNativeQuantisedEncoding::NibbleLUT:
                if (p.codebook_id == kNativeQuantisedMXFP4Codebook &&
                    p.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0 &&
                    !p.is_asymmetric)
                    return PanelCodebookKind::MXFP4;
                if (p.scaleEncoding() != CPUNativeQuantisedScaleEncoding::FP16)
                    return PanelCodebookKind::None;
                if (p.codebook_id == kNativeQuantisedQ2_0Codebook && !p.is_asymmetric)
                    return PanelCodebookKind::Q2_0;
                if (p.codebook_id == 4 && !p.is_asymmetric)
                    return PanelCodebookKind::IQ4_NL;
                if (p.codebook_id == 0 && !p.is_asymmetric)
                    return PanelCodebookKind::Q4_0;
                if (p.codebook_id == 5 && p.is_asymmetric)
                    return PanelCodebookKind::Q4_1;
                return PanelCodebookKind::None;
            case CPUNativeQuantisedEncoding::Q5NativeSingleScale:
                return p.is_asymmetric ? PanelCodebookKind::Q5_1 : PanelCodebookKind::Q5_0;
            case CPUNativeQuantisedEncoding::CompactMultiScale:
                switch (p.codebook_id)
                {
                case 7:  return PanelCodebookKind::Q5_K;
                case 9:  return PanelCodebookKind::Q3_K;
                case 10: return PanelCodebookKind::Q2_K;
                case 11: return PanelCodebookKind::IQ3_S;
                case 12: return PanelCodebookKind::IQ3_XXS;
                case 13: return PanelCodebookKind::IQ2_S;
                case 14: return PanelCodebookKind::IQ2_XS;
                case 15: return PanelCodebookKind::IQ2_XXS;
                case 16: return PanelCodebookKind::IQ1_S;
                case 17: return PanelCodebookKind::IQ1_M;
                default: return PanelCodebookKind::None;
                }
            default:
                return PanelCodebookKind::None;
            }
        }

        /** @brief True when this prepared matrix is accelerated by the AVX-512 codebook panel engine. */
        [[nodiscard]] inline bool supportsCodebookPanelAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            return classifyCodebookPanelAVX512(p) != PanelCodebookKind::None;
        }

        /** @brief True when this codebook panel consumes precomputed per-block low-half Q8 activation sums. */
        [[nodiscard]] inline bool codebookPanelNeedsLowHalfSumAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            switch (classifyCodebookPanelAVX512(p))
            {
            case PanelCodebookKind::Q6_K:
            case PanelCodebookKind::Q3_K:
            case PanelCodebookKind::Q2_K:
            case PanelCodebookKind::IQ2_S:
            case PanelCodebookKind::IQ2_XS:
                return true;
            default:
                return false;
            }
        }

        /** @brief True when this codebook panel consumes per-block Q5_0 activation sums. */
        [[nodiscard]] inline bool codebookPanelNeedsQ5SumAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            return classifyCodebookPanelAVX512(p) == PanelCodebookKind::Q5_0;
        }

        /** @brief True when this codebook panel consumes per-block IQ1_M quarter activation sums. */
        [[nodiscard]] inline bool codebookPanelNeedsQuarterSumAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            return classifyCodebookPanelAVX512(p) == PanelCodebookKind::IQ1_M;
        }

        /** @brief True when this codebook panel consumes precomputed `float(sum_qs) * da` (`BackendNative` affine `HasMin`). */
        [[nodiscard]] inline bool codebookPanelNeedsSsaAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            if (p.numerical_policy != CPUProjectionNumericalPolicy::BackendNative)
                return false;
            switch (classifyCodebookPanelAVX512(p))
            {
            case PanelCodebookKind::Q4_K:
            case PanelCodebookKind::Q5_K:
            case PanelCodebookKind::Q4_1:
            case PanelCodebookKind::Q5_1:
                return true;
            default:
                return false;
            }
        }

        /** @brief True when this codebook panel consumes precomputed `float(sum_qs)` (`IQ1_S` or `GPUAlignedExpert` `HasMin`). */
        [[nodiscard]] inline bool codebookPanelNeedsSfAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            const auto kind = classifyCodebookPanelAVX512(p);
            if (kind == PanelCodebookKind::IQ1_S)
                return true;
            if (p.numerical_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert)
                return false;
            switch (kind)
            {
            case PanelCodebookKind::Q4_K:
            case PanelCodebookKind::Q5_K:
            case PanelCodebookKind::Q4_1:
            case PanelCodebookKind::Q5_1:
                return true;
            default:
                return false;
            }
        }

        /** @brief True when this codebook panel uses the Dual-Scale half-block path on AVX-512. */
        [[nodiscard]] inline bool codebookPanelIsDualScaleAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            switch (classifyCodebookPanelAVX512(p))
            {
            case PanelCodebookKind::Q6_K:
            case PanelCodebookKind::Q3_K:
            case PanelCodebookKind::Q2_K:
            case PanelCodebookKind::IQ2_S:
            case PanelCodebookKind::IQ2_XS:
            case PanelCodebookKind::IQ1_M:
                return true;
            default:
                return false;
            }
        }

        /** @brief Exact integer unsigned-bias center used by the AVX-512 VNNI panel for @p p. */
        [[nodiscard]] inline int codebookPanelCenterAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            switch (classifyCodebookPanelAVX512(p))
            {
            case PanelCodebookKind::Q4_0:    return 8;
            case PanelCodebookKind::Q2_0:
            case PanelCodebookKind::IQ1_S:
            case PanelCodebookKind::IQ1_M:   return 1;
            case PanelCodebookKind::Q5_0:    return 16;
            case PanelCodebookKind::Q6_K:    return 32;
            case PanelCodebookKind::Q3_K:    return 4;
            case PanelCodebookKind::Q4_K:
            case PanelCodebookKind::Q5_K:
            case PanelCodebookKind::Q4_1:
            case PanelCodebookKind::Q5_1:
            case PanelCodebookKind::Q2_K:    return 0;
            case PanelCodebookKind::Q8_Direct:
            case PanelCodebookKind::IQ4_XS:
            case PanelCodebookKind::IQ4_NL:
            case PanelCodebookKind::MXFP4:
            case PanelCodebookKind::IQ3_S:
            case PanelCodebookKind::IQ3_XXS:
            case PanelCodebookKind::IQ2_XXS:
            case PanelCodebookKind::IQ2_S:
            case PanelCodebookKind::IQ2_XS:  return 128;
            default:                         return 0;
            }
        }

        /** @brief True when this codebook panel needs precomputed float(sum0)/float(sum1) for Q2_K emin. */
        [[nodiscard]] inline bool codebookPanelNeedsQ2KSumsAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            return classifyCodebookPanelAVX512(p) == PanelCodebookKind::Q2_K;
        }

        /**
         * @brief Read-only view of prepacked 6-row-tiled Q8_1 activations and scalar aux metadata
         *        shared across every 32-column half-panel and projection in a prefill bundle.
         *
         * Eliminates 6-pointer strided Q8_1Block chasing, GPR pointer spilling, per-tile bias/aux
         * recomputation, and GPR-to-ZMM broadcasts in both SingleScale and DualScale AVX-512 R=6 loops.
         */
        struct PrepackedAVX512InputView
        {
            const int32_t *a_q8 = nullptr;            ///< [tile][kb][6][8], 64B-aligned
            const float *sa = nullptr;                ///< [tile][kb][6]
            const int32_t *bias0 = nullptr;           ///< [tile][kb][6] (-ss_center * sum_val, SingleScale)
            const int32_t *ds_bias0 = nullptr;        ///< [tile][kb][6] (-ds_center * sum0, DualScale)
            const int32_t *ds_bias1 = nullptr;        ///< [tile][kb][6] (-ds_center * sum1, DualScale)
            const float *ssa = nullptr;               ///< [tile][kb][6] (float(sum_qs) * da)
            const float *sf = nullptr;                ///< [tile][kb][6] (float(sum_qs))
            const float *f0 = nullptr;                ///< [tile][kb][6] (float(sum0), Q2_K only)
            const float *f1 = nullptr;                ///< [tile][kb][6] (float(sum1), Q2_K only)
            const std::array<float, 4> *qf = nullptr; ///< [tile][kb][6] (0.125f * qsum[0..3], IQ1_M only)
            int total_rows = 0;
            int k_blocks = 0;
            int row_tile_offset = 0;
            int ss_center = 0;
            int ds_center = 0;
            bool packed_q5_sum = false;
            const uint8_t *tile_inputs_safe = nullptr; ///< [tile] 1 iff all activation scales in tile are finite & < 65536.
        };

        /**
         * @brief Pack one 6-row tile (`m_tile` in [1, 6]) of indexed Q8_1 rows into the
         *        AVX-512 prepacked layout (`[kb][6][8]` + `[kb][6]` aux), zero-padding unused rows.
         * @return True iff every live activation scale in the tile is finite with `|da| < 65536.0f`.
         */
        inline bool packAVX512IndexedTile(
            const Q8_1Block *const *src_q8_rows,
            const int16_t *const *src_low_rows,
            const float *const *src_dr_rows,
            int m_tile,
            int k_blocks,
            int ss_center,
            int ds_center,
            bool use_q5_sum,
            int32_t *dst_a_q8,
            float *dst_sa,
            int32_t *dst_ss_bias,
            int32_t *dst_ds_bias0,
            int32_t *dst_ds_bias1,
            float *dst_ssa,
            float *dst_sf,
            float *dst_f0,
            float *dst_f1,
            std::array<float, 4> *dst_qf) noexcept
        {
            const bool need_ds_bias = (ds_center != 0 && dst_ds_bias0 != nullptr && dst_ds_bias1 != nullptr);
            const bool need_low = !dst_qf && (need_ds_bias || (dst_f0 != nullptr && dst_f1 != nullptr));
            uint32_t unsafe_da = 0u;
            for (int kb = 0; kb < k_blocks; ++kb)
            {
                int32_t *const a_kb = dst_a_q8 + static_cast<size_t>(kb) * 48u;
                const size_t s_off = static_cast<size_t>(kb) * 6u;
                for (int r = 0; r < m_tile; ++r)
                {
                    const Q8_1Block &blk = src_q8_rows[r][kb];
                    std::memcpy(a_kb + static_cast<size_t>(r) * 8u, blk.qs, 32u);
                    const float da = (src_dr_rows && src_dr_rows[r])
                        ? src_dr_rows[r][kb]
                        : nativeQuantisedFP16ScaleToFP32(blk.d);
                    unsafe_da |= ((std::bit_cast<uint32_t>(da) & 0x7FFFFFFFu) >= 0x47800000u) ? 1u : 0u;
                    dst_sa[s_off + static_cast<size_t>(r)] = da;
                    if (dst_ssa || dst_sf)
                    {
                        const float sf_val = static_cast<float>(static_cast<int>(blk.sum_qs));
                        if (dst_sf)
                            dst_sf[s_off + static_cast<size_t>(r)] = sf_val;
                        if (dst_ssa)
                            dst_ssa[s_off + static_cast<size_t>(r)] = sf_val * da;
                    }
                    if (dst_ss_bias)
                    {
                        const int sum_val = use_q5_sum
                            ? static_cast<int>(q5::sumQ8(blk.qs))
                            : static_cast<int>(blk.sum_qs);
                        dst_ss_bias[s_off + static_cast<size_t>(r)] = -ss_center * sum_val;
                    }
                    if (dst_qf)
                    {
                        const auto q = activationQuarterSums(blk.qs);
                        dst_qf[s_off + static_cast<size_t>(r)] = {
                            0.125f * static_cast<float>(q[0]),
                            0.125f * static_cast<float>(q[1]),
                            0.125f * static_cast<float>(q[2]),
                            0.125f * static_cast<float>(q[3]),
                        };
                        const int sum0 = q[0] + q[1];
                        const int sum1 = q[2] + q[3];
                        if (need_ds_bias)
                        {
                            dst_ds_bias0[s_off + static_cast<size_t>(r)] = -ds_center * sum0;
                            dst_ds_bias1[s_off + static_cast<size_t>(r)] = -ds_center * sum1;
                        }
                        if (dst_f0 && dst_f1)
                        {
                            dst_f0[s_off + static_cast<size_t>(r)] = static_cast<float>(sum0);
                            dst_f1[s_off + static_cast<size_t>(r)] = static_cast<float>(sum1);
                        }
                    }
                    else if (need_low)
                    {
                        const int sum0 = (src_low_rows && src_low_rows[r])
                            ? static_cast<int>(src_low_rows[r][kb])
                            : static_cast<int>(q6k_detail::activationLowHalfSum(blk));
                        const int sum1 = static_cast<int>(blk.sum_qs) - sum0;
                        if (need_ds_bias)
                        {
                            dst_ds_bias0[s_off + static_cast<size_t>(r)] = -ds_center * sum0;
                            dst_ds_bias1[s_off + static_cast<size_t>(r)] = -ds_center * sum1;
                        }
                        if (dst_f0 && dst_f1)
                        {
                            dst_f0[s_off + static_cast<size_t>(r)] = static_cast<float>(sum0);
                            dst_f1[s_off + static_cast<size_t>(r)] = static_cast<float>(sum1);
                        }
                    }
                }
                for (int r = m_tile; r < 6; ++r)
                {
                    std::memset(a_kb + static_cast<size_t>(r) * 8u, 0, 32u);
                    dst_sa[s_off + static_cast<size_t>(r)] = 0.0f;
                    if (dst_ss_bias)
                        dst_ss_bias[s_off + static_cast<size_t>(r)] = 0;
                    if (dst_ds_bias0)
                        dst_ds_bias0[s_off + static_cast<size_t>(r)] = 0;
                    if (dst_ds_bias1)
                        dst_ds_bias1[s_off + static_cast<size_t>(r)] = 0;
                    if (dst_ssa)
                        dst_ssa[s_off + static_cast<size_t>(r)] = 0.0f;
                    if (dst_sf)
                        dst_sf[s_off + static_cast<size_t>(r)] = 0.0f;
                    if (dst_f0)
                        dst_f0[s_off + static_cast<size_t>(r)] = 0.0f;
                    if (dst_f1)
                        dst_f1[s_off + static_cast<size_t>(r)] = 0.0f;
                    if (dst_qf)
                        dst_qf[s_off + static_cast<size_t>(r)] = {0.0f, 0.0f, 0.0f, 0.0f};
                }
            }
            return unsafe_da == 0u;
        }

        /**
         * @brief Pack one contiguous 6-row tile (`m_tile` in [1, 6]) of Q8_1 blocks into the
         *        AVX-512 prepacked layout (`[kb][6][8]` + `[kb][6]` aux), zero-padding unused rows.
         * @return True iff every live activation scale in the tile is finite with `|da| < 65536.0f`.
         */
        inline bool packAVX512ContiguousTile(
            const Q8_1Block *src_q8_tile,
            const int16_t *src_low_tile,
            const float *src_dr_tile,
            int m_tile,
            int k_blocks,
            int ss_center,
            int ds_center,
            bool use_q5_sum,
            int32_t *dst_a_q8,
            float *dst_sa,
            int32_t *dst_ss_bias,
            int32_t *dst_ds_bias0,
            int32_t *dst_ds_bias1,
            float *dst_ssa,
            float *dst_sf,
            float *dst_f0,
            float *dst_f1,
            std::array<float, 4> *dst_qf) noexcept
        {
            const size_t kb_stride = static_cast<size_t>(k_blocks);
            const Q8_1Block *q8_rows[6]{};
            const int16_t *low_rows[6]{};
            const float *dr_rows[6]{};
            for (int r = 0; r < m_tile; ++r)
            {
                const size_t off = static_cast<size_t>(r) * kb_stride;
                q8_rows[r] = src_q8_tile + off;
                if (src_low_tile) low_rows[r] = src_low_tile + off;
                if (src_dr_tile) dr_rows[r] = src_dr_tile + off;
            }
            return packAVX512IndexedTile(
                q8_rows, src_low_tile ? low_rows : nullptr, src_dr_tile ? dr_rows : nullptr,
                m_tile, k_blocks, ss_center, ds_center, use_q5_sum,
                dst_a_q8, dst_sa, dst_ss_bias, dst_ds_bias0, dst_ds_bias1,
                dst_ssa, dst_sf, dst_f0, dst_f1, dst_qf);
        }

        /** @brief Minimum strip row count where unpacking into a 1-half panel beats direct AVX-512 GEMV. */
        [[nodiscard]] inline int codebookPanelMinPrefillRowsAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            switch (classifyCodebookPanelAVX512(p))
            {
            case PanelCodebookKind::Q6_K:
            case PanelCodebookKind::Q3_K:
            case PanelCodebookKind::Q2_K:
            case PanelCodebookKind::Q5_K:
            case PanelCodebookKind::IQ3_S:
            case PanelCodebookKind::IQ3_XXS:
            case PanelCodebookKind::IQ2_S:
            case PanelCodebookKind::IQ2_XS:
            case PanelCodebookKind::IQ2_XXS:
            case PanelCodebookKind::IQ1_S:
            case PanelCodebookKind::IQ1_M:
                return 2;
            case PanelCodebookKind::Q4_0:
            case PanelCodebookKind::Q4_1:
            case PanelCodebookKind::IQ4_NL:
            case PanelCodebookKind::MXFP4:
            case PanelCodebookKind::Q2_0:
            case PanelCodebookKind::Q8_Direct:
                return 4;
            case PanelCodebookKind::Q4_K:
            case PanelCodebookKind::IQ4_XS:
            case PanelCodebookKind::Q5_0:
            case PanelCodebookKind::Q5_1:
                // Dedicated 4-row direct AVX-512 leaves hit 937-1075 GOPS at M=4 with zero
                // panel store overhead; the 1-half panel wins decisively from M>=5.
                return 5;
            default:
                return 0x7fffffff;
            }
        }

        // =====================================================================
        // Helper: Optional direct half-row epilogue (regular or NT store)
        // =====================================================================

        inline void publishHalfBandAVX512(
            const float (*half_out)[32],
            int band_rows,
            int zh,
            float (*out_buf)[kPanelChunkCols],
            float *dst_band,
            size_t dst_ldc,
            const float *bias_chunk,
            size_t col_offset,
            int cols_in_chunk,
            bool use_nt_store) noexcept
        {
            const int c_base = zh * 32;
            const int live = std::min(32, std::max(0, cols_in_chunk - c_base));
            if (live <= 0)
                return;

            if (out_buf)
            {
                for (int r = 0; r < band_rows; ++r)
                {
                    _mm512_storeu_ps(out_buf[r] + c_base + 0, _mm512_load_ps(half_out[r] + 0));
                    _mm512_storeu_ps(out_buf[r] + c_base + 16, _mm512_load_ps(half_out[r] + 16));
                }
                return;
            }

            const size_t dst_col = col_offset + static_cast<size_t>(c_base);
            const bool allow_nt = use_nt_store &&
                ((reinterpret_cast<uintptr_t>(dst_band + dst_col) & 63u) == 0u) &&
                (((dst_ldc * sizeof(float)) & 63u) == 0u);
            if (live == 32)
            {
                if (bias_chunk)
                {
                    const __m512 bv0 = _mm512_loadu_ps(bias_chunk + c_base + 0);
                    const __m512 bv1 = _mm512_loadu_ps(bias_chunk + c_base + 16);
                    if (allow_nt)
                    {
                        for (int r = 0; r < band_rows; ++r)
                        {
                            float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + dst_col;
                            _mm512_stream_ps(dst + 0, _mm512_add_ps(_mm512_load_ps(half_out[r] + 0), bv0));
                            _mm512_stream_ps(dst + 16, _mm512_add_ps(_mm512_load_ps(half_out[r] + 16), bv1));
                        }
                    }
                    else
                    {
                        for (int r = 0; r < band_rows; ++r)
                        {
                            float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + dst_col;
                            _mm512_storeu_ps(dst + 0, _mm512_add_ps(_mm512_load_ps(half_out[r] + 0), bv0));
                            _mm512_storeu_ps(dst + 16, _mm512_add_ps(_mm512_load_ps(half_out[r] + 16), bv1));
                        }
                    }
                }
                else if (allow_nt)
                {
                    for (int r = 0; r < band_rows; ++r)
                    {
                        float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + dst_col;
                        _mm512_stream_ps(dst + 0, _mm512_load_ps(half_out[r] + 0));
                        _mm512_stream_ps(dst + 16, _mm512_load_ps(half_out[r] + 16));
                    }
                }
                else
                {
                    for (int r = 0; r < band_rows; ++r)
                    {
                        float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + dst_col;
                        _mm512_storeu_ps(dst + 0, _mm512_load_ps(half_out[r] + 0));
                        _mm512_storeu_ps(dst + 16, _mm512_load_ps(half_out[r] + 16));
                    }
                }
            }
            else
            {
                for (int r = 0; r < band_rows; ++r)
                {
                    float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + dst_col;
                    if (bias_chunk)
                    {
                        for (int c = 0; c < live; ++c)
                            dst[c] = half_out[r][c] + bias_chunk[c_base + c];
                    }
                    else
                    {
                        std::memcpy(dst, half_out[r], static_cast<size_t>(live) * sizeof(float));
                    }
                }
            }
        }

        // =====================================================================
        // Family A: Single-Scale 32-Column Half-Panel (1 half packed at a time)
        // =====================================================================

        struct alignas(64) SingleScaleNoMinHalfPanelBlockAVX512
        {
            alignas(64) uint8_t q[8][2][64]; ///< [group 0..7][zl 0..1][64 unsigned bytes]
            alignas(64) float scale[2][16];  ///< [zl 0..1][16 FP32 scales]
        };

        struct alignas(64) SingleScaleMinHalfPanelBlockAVX512
        {
            alignas(64) uint8_t q[8][2][64]; ///< [group 0..7][zl 0..1][64 unsigned bytes]
            alignas(64) float scale[2][16];  ///< [zl 0..1][16 FP32 scales]
            alignas(64) float min[2][16];    ///< [zl 0..1][16 FP32 mins]
        };

#if defined(__AVX512VBMI__) && defined(__AVX512BITALG__)
        template <typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void packIQ3XXSHalfPanelVBMIBitalgAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int zh,
            int kb_begin,
            int kb_end,
            int prefetch_blocks,
            HalfBlock *panel_h,
            int l2_prefetch_blocks = 0) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            using Ops = multi_scale::SIMD<16>;
            using L = coded_metadata::Lanes<Ops>;
            constexpr int CB = 12;
            constexpr auto geom = preparedBlockGeometry(CPUNativeQuantisedEncoding::CompactMultiScale, false, CB, 0);
            const auto geo = packed.geometry();
            const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;
            const int total_chunks = (packed.N + 63) / 64;
            const int z_base = zh * 2;

            const __m512i sign80 = _mm512_set1_epi8(static_cast<char>(-128));
            const __m512i mask_7f = _mm512_set1_epi8(0x7F);
            const __m512i mask_80 = _mm512_set1_epi8(static_cast<char>(0x80u));
            const __m512i scale_weights = _mm512_set1_epi32(0x08040201);
            const __m512i m00ff = _mm512_set1_epi32(0x00FF00FF);
            const __m512i m0000ffff = _mm512_set1_epi32(0x0000FFFF);
            const __m512i rep_byte0 = _mm512_set4_epi32(0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000);
            const __m512i rep_byte1 = _mm512_set4_epi32(0x0d0d0d0d, 0x09090909, 0x05050505, 0x01010101);
            const __m512i rep_byte2 = _mm512_set4_epi32(0x0e0e0e0e, 0x0a0a0a0a, 0x06060606, 0x02020202);
            const __m512i rep_byte3 = _mm512_set4_epi32(0x0f0f0f0f, 0x0b0b0b0b, 0x07070707, 0x03030303);
            const __m512i sbit_lo = _mm512_set1_epi32(0x08040201);
            const __m512i sbit_hi = _mm512_set1_epi32(static_cast<int>(0x80402010u));
            const __m512i zero = _mm512_setzero_si512();
            const __m512i iq3xxs_mag_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                4, 12, 20, 28, 36, 44, 52, 62, 0, 0, 0, 0, 0, 0, 0, 0));
            const __m512 iq3xxs_scale_lut = _mm512_setr_ps(
                0.25f, 0.75f, 1.25f, 1.75f, 2.25f, 2.75f, 3.25f, 3.75f,
                4.25f, 4.75f, 5.25f, 5.75f, 6.25f, 6.75f, 7.25f, 7.75f);
            const __m512i t00 = _mm512_load_si512(multi_scale::kIQ3XXSNibbleTables[0].data() + 0);
            const __m512i t01 = _mm512_load_si512(multi_scale::kIQ3XXSNibbleTables[0].data() + 64);
            const __m512i t02 = _mm512_load_si512(multi_scale::kIQ3XXSNibbleTables[0].data() + 128);
            const __m512i t03 = _mm512_load_si512(multi_scale::kIQ3XXSNibbleTables[0].data() + 192);
            const __m512i t10 = _mm512_load_si512(multi_scale::kIQ3XXSNibbleTables[1].data() + 0);
            const __m512i t11 = _mm512_load_si512(multi_scale::kIQ3XXSNibbleTables[1].data() + 64);
            const __m512i t12 = _mm512_load_si512(multi_scale::kIQ3XXSNibbleTables[1].data() + 128);
            const __m512i t13 = _mm512_load_si512(multi_scale::kIQ3XXSNibbleTables[1].data() + 192);

            auto decode_pair = [&](
                __m512i tb0, __m512i tb1, __m512i tb2, __m512i tb3,
                __m512i w0, __mmask64 mh0, __m512i w1, __mmask64 mh1,
                __m512i &lo0, __m512i &hi0, __m512i &lo1, __m512i &hi1) __attribute__((always_inline)) {
                const __m512i p0 = _mm512_mask_mov_epi8(
                    _mm512_permutex2var_epi8(tb0, w0, tb1), mh0, _mm512_permutex2var_epi8(tb2, w0, tb3));
                const __m512i p1 = _mm512_mask_mov_epi8(
                    _mm512_permutex2var_epi8(tb0, w1, tb1), mh1, _mm512_permutex2var_epi8(tb2, w1, tb3));
                // Every nibble in kIQ3XXSNibbleTables is in {0..7} (bit 3 & bit 7 = 0 -> zero `& 0x0F`).
                const __m512i a0 = _mm512_shuffle_epi8(iq3xxs_mag_lut, p0);
                const __m512i b0 = _mm512_shuffle_epi8(iq3xxs_mag_lut, _mm512_srli_epi16(p0, 4));
                lo0 = _mm512_ternarylogic_epi32(a0, _mm512_slli_epi32(b0, 8), m00ff, 0xE4);
                hi0 = _mm512_ternarylogic_epi32(_mm512_srli_epi32(a0, 8), b0, m00ff, 0xE4);
                const __m512i a1 = _mm512_shuffle_epi8(iq3xxs_mag_lut, p1);
                const __m512i b1 = _mm512_shuffle_epi8(iq3xxs_mag_lut, _mm512_srli_epi16(p1, 4));
                lo1 = _mm512_ternarylogic_epi32(a1, _mm512_slli_epi32(b1, 8), m00ff, 0xE4);
                hi1 = _mm512_ternarylogic_epi32(_mm512_srli_epi32(a1, 8), b1, m00ff, 0xE4);
            };

            auto resolve_pf = [&](int target_kb) __attribute__((always_inline)) -> const char * {
                if (target_kb < packed.blocks_per_row)
                    return reinterpret_cast<const char *>(root + geo.blockOffset(0, target_kb));
                if (chunk + 1 < total_chunks)
                {
                    const int nkb = target_kb - packed.blocks_per_row;
                    if (nkb < packed.blocks_per_row)
                        return reinterpret_cast<const char *>(root + geo.rowBytes() + geo.blockOffset(0, nkb));
                }
                return nullptr;
            };

            int out_base = 0;
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                const int sb_len = next - k_sb;
                const auto *u = root + geo.blockOffset(0, k_sb);
                const auto *hdr = root + geo.headerOffset(0, k_sb);
                const __m512 d_vec[2] = {
                    std::bit_cast<__m512>(L::half(L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, (z_base + 0) * 16))),
                    std::bit_cast<__m512>(L::half(L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, (z_base + 1) * 16)))
                };
                for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                {
                    const size_t z_off = static_cast<size_t>(z_base * 16) * 4u;
                    if (l2_prefetch_blocks > 0)
                    {
                        if (const char *const pf_l2 = resolve_pf(k_sb + bi + l2_prefetch_blocks))
                        {
                            _mm_prefetch(pf_l2 + z_off, _MM_HINT_T1);
                            _mm_prefetch(pf_l2 + z_off + 64u, _MM_HINT_T1);
                            _mm_prefetch(pf_l2 + 256u + z_off, _MM_HINT_T1);
                            _mm_prefetch(pf_l2 + 256u + z_off + 64u, _MM_HINT_T1);
                            _mm_prefetch(pf_l2 + 512u + z_off, _MM_HINT_T1);
                            _mm_prefetch(pf_l2 + 512u + z_off + 64u, _MM_HINT_T1);
                        }
                    }
                    if (const char *const pf_u = resolve_pf(k_sb + bi + prefetch_blocks))
                    {
                        _mm_prefetch(pf_u + z_off, _MM_HINT_T0);
                        _mm_prefetch(pf_u + z_off + 64u, _MM_HINT_T0);
                        _mm_prefetch(pf_u + 256u + z_off, _MM_HINT_T0);
                        _mm_prefetch(pf_u + 256u + z_off + 64u, _MM_HINT_T0);
                        _mm_prefetch(pf_u + 512u + z_off, _MM_HINT_T0);
                        _mm_prefetch(pf_u + 512u + z_off + 64u, _MM_HINT_T0);
                    }

                    auto &dst = panel_h[out_base + bi];
                    for (int zl = 0; zl < 2; ++zl)
                    {
                        const int col = (z_base + zl) * 16;
                        const __m512i w0 = _mm512_loadu_si512(u + 0 * 256 + col * 4);
                        const __m512i w1 = _mm512_loadu_si512(u + 1 * 256 + col * 4);
                        const __m512i w2_raw = _mm512_loadu_si512(u + 2 * 256 + col * 4);
                        const __m512i low7 = _mm512_and_si512(w2_raw, mask_7f);
                        const __m512i w2 = _mm512_ternarylogic_epi32(
                            low7, _mm512_slli_epi16(_mm512_popcnt_epi8(low7), 7), mask_80, 0xF8);
                        const __m512i sbits = _mm512_srli_epi16(_mm512_and_si512(w2_raw, mask_80), 7);
                        const __m512i code = _mm512_dpbusd_epi32(zero, sbits, scale_weights);
                        _mm512_store_ps(dst.scale[zl], multi_scale::avx512_compact::stagedAVX512(
                            _mm512_mul_ps(d_vec[zl], _mm512_permutexvar_ps(code, iq3xxs_scale_lut))));
                        const __mmask64 mh0 = _mm512_movepi8_mask(w0);
                        const __mmask64 mh1 = _mm512_movepi8_mask(w1);
                        __m512i t01_lo0, t01_hi0, t01_lo1, t01_hi1;
                        __m512i t23_lo0, t23_hi0, t23_lo1, t23_hi1;
                        decode_pair(t00, t01, t02, t03, w0, mh0, w1, mh1, t01_lo0, t01_hi0, t01_lo1, t01_hi1);
                        decode_pair(t10, t11, t12, t13, w0, mh0, w1, mh1, t23_lo0, t23_hi0, t23_lo1, t23_hi1);
                        const __m512i r0 = _mm512_ternarylogic_epi32(t01_lo0, _mm512_slli_epi32(t23_lo0, 16), m0000ffff, 0xE4);
                        const __m512i r1 = _mm512_ternarylogic_epi32(t01_hi0, _mm512_slli_epi32(t23_hi0, 16), m0000ffff, 0xE4);
                        const __m512i r2 = _mm512_ternarylogic_epi32(_mm512_srli_epi32(t01_lo0, 16), t23_lo0, m0000ffff, 0xE4);
                        const __m512i r3 = _mm512_ternarylogic_epi32(_mm512_srli_epi32(t01_hi0, 16), t23_hi0, m0000ffff, 0xE4);
                        const __m512i sr0 = _mm512_shuffle_epi8(w2, rep_byte0);
                        const __m512i sr1 = _mm512_shuffle_epi8(w2, rep_byte1);
                        _mm512_store_si512(dst.q[0][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r0, _mm512_test_epi8_mask(sr0, sbit_lo), zero, r0), sign80));
                        _mm512_store_si512(dst.q[1][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r1, _mm512_test_epi8_mask(sr0, sbit_hi), zero, r1), sign80));
                        _mm512_store_si512(dst.q[2][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r2, _mm512_test_epi8_mask(sr1, sbit_lo), zero, r2), sign80));
                        _mm512_store_si512(dst.q[3][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r3, _mm512_test_epi8_mask(sr1, sbit_hi), zero, r3), sign80));
                        const __m512i r4 = _mm512_ternarylogic_epi32(t01_lo1, _mm512_slli_epi32(t23_lo1, 16), m0000ffff, 0xE4);
                        const __m512i r5 = _mm512_ternarylogic_epi32(t01_hi1, _mm512_slli_epi32(t23_hi1, 16), m0000ffff, 0xE4);
                        const __m512i r6 = _mm512_ternarylogic_epi32(_mm512_srli_epi32(t01_lo1, 16), t23_lo1, m0000ffff, 0xE4);
                        const __m512i r7 = _mm512_ternarylogic_epi32(_mm512_srli_epi32(t01_hi1, 16), t23_hi1, m0000ffff, 0xE4);
                        const __m512i sr2 = _mm512_shuffle_epi8(w2, rep_byte2);
                        const __m512i sr3 = _mm512_shuffle_epi8(w2, rep_byte3);
                        _mm512_store_si512(dst.q[4][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r4, _mm512_test_epi8_mask(sr2, sbit_lo), zero, r4), sign80));
                        _mm512_store_si512(dst.q[5][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r5, _mm512_test_epi8_mask(sr2, sbit_hi), zero, r5), sign80));
                        _mm512_store_si512(dst.q[6][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r6, _mm512_test_epi8_mask(sr3, sbit_lo), zero, r6), sign80));
                        _mm512_store_si512(dst.q[7][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r7, _mm512_test_epi8_mask(sr3, sbit_hi), zero, r7), sign80));
                    }
                }
                out_base += sb_len;
                k_sb = next;
            }
        }
#endif // __AVX512VBMI__ && __AVX512BITALG__

        /**
         * @brief Decode one K slice (`kb_end - kb_begin <= kMaxPanelDepth`) of ONE 32-col half
         *        (`zh` in {0, 1}) of any Family A codebook into an L1d-resident half-panel.
         */
        template <PanelCodebookKind Kind, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void packSingleScaleHalfPanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int zh,
            int kb_begin,
            int kb_end,
            int prefetch_blocks,
            HalfBlock *panel_h,
            int l2_prefetch_blocks = 0) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
#if defined(__AVX512VBMI__) && defined(__AVX512BITALG__)
            if constexpr (Kind == PanelCodebookKind::IQ3_XXS)
            {
                if (multi_scale::cpuSupportsAVX512VBMIBitalg())
                {
                    packIQ3XXSHalfPanelVBMIBitalgAVX512(
                        packed, chunk, zh, kb_begin, kb_end, prefetch_blocks, panel_h, l2_prefetch_blocks);
                    return;
                }
            }
#endif
            using Ops = multi_scale::SIMD<16>;
            using I = typename Ops::I;
            using L = coded_metadata::Lanes<Ops>;

            const int z_base = zh * 2;
            const int len = kb_end - kb_begin;

            if constexpr (Kind == PanelCodebookKind::Q8_Direct ||
                          Kind == PanelCodebookKind::Q4_0 ||
                          Kind == PanelCodebookKind::Q4_1 ||
                          Kind == PanelCodebookKind::IQ4_NL ||
                          Kind == PanelCodebookKind::MXFP4 ||
                          Kind == PanelCodebookKind::Q2_0 ||
                          Kind == PanelCodebookKind::Q5_0 ||
                          Kind == PanelCodebookKind::Q5_1)
            {
                const __m512i mask_0F = _mm512_set1_epi8(0x0F);
                const __m512i sign80 = _mm512_set1_epi8(static_cast<char>(-128));
                [[maybe_unused]] const __m512i iq4_lut = _mm512_xor_si512(
                    _mm512_broadcast_i32x4(_mm_load_si128(
                        reinterpret_cast<const __m128i *>(avx2_luts::IQ4_NL_DECODE_LUT))),
                    sign80);
                [[maybe_unused]] const __m512i mxfp4_lut = _mm512_xor_si512(
                    _mm512_broadcast_i32x4(_mm_load_si128(
                        reinterpret_cast<const __m128i *>(MXFP4_DECODE_LUT))),
                    sign80);
                const uint8_t *const base = packed.interleavedBase();
                const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
                const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
                const size_t data_off = static_cast<size_t>(packed.data_stride);

                const int total_chunks = (packed.N + 63) / 64;
                const int col0 = z_base * 16;
                const size_t col0_off = static_cast<size_t>(col0) * 4u;
                auto resolve_fixed_pf = [&](int kb, int dist) __attribute__((always_inline)) -> const char * {
                    const int pf_raw = kb + dist;
                    if (pf_raw < packed.blocks_per_row)
                        return reinterpret_cast<const char *>(base + (chunk_origin + static_cast<size_t>(pf_raw)) * block_stride);
                    if (chunk + 1 < total_chunks)
                    {
                        const int next_kb = pf_raw - packed.blocks_per_row;
                        if (next_kb < packed.blocks_per_row)
                            return reinterpret_cast<const char *>(
                                base + (static_cast<size_t>(chunk + 1) * static_cast<size_t>(packed.blocks_per_row) +
                                        static_cast<size_t>(next_kb)) * block_stride);
                    }
                    return nullptr;
                };
                auto issue_fixed_pf = [&]<enum _mm_hint Hint>(const char *pf_p) __attribute__((always_inline)) {
                    if constexpr (Kind == PanelCodebookKind::Q8_Direct)
                    {
                        for (int g = 0; g < 8; ++g)
                        {
                            _mm_prefetch(pf_p + static_cast<size_t>(g) * 256u + col0_off + 0u, Hint);
                            _mm_prefetch(pf_p + static_cast<size_t>(g) * 256u + col0_off + 64u, Hint);
                        }
                        _mm_prefetch(pf_p + data_off + static_cast<size_t>(col0) * 2u, Hint);
                    }
                    else if constexpr (Kind == PanelCodebookKind::Q2_0)
                    {
                        _mm_prefetch(pf_p + 0 * 256u + col0_off + 0u, Hint);
                        _mm_prefetch(pf_p + 0 * 256u + col0_off + 64u, Hint);
                        _mm_prefetch(pf_p + 1 * 256u + col0_off + 0u, Hint);
                        _mm_prefetch(pf_p + 1 * 256u + col0_off + 64u, Hint);
                        _mm_prefetch(pf_p + data_off + static_cast<size_t>(col0) * 2u, Hint);
                    }
                    else
                    {
                        for (int g = 0; g < 4; ++g)
                        {
                            _mm_prefetch(pf_p + static_cast<size_t>(g) * 256u + col0_off + 0u, Hint);
                            _mm_prefetch(pf_p + static_cast<size_t>(g) * 256u + col0_off + 64u, Hint);
                        }
                        if constexpr (Kind == PanelCodebookKind::Q5_0 || Kind == PanelCodebookKind::Q5_1)
                        {
                            _mm_prefetch(pf_p + 1024u + col0_off + 0u, Hint);
                            _mm_prefetch(pf_p + 1024u + col0_off + 64u, Hint);
                        }
                        if constexpr (Kind == PanelCodebookKind::MXFP4)
                            _mm_prefetch(pf_p + data_off + static_cast<size_t>(col0), Hint);
                        else
                            _mm_prefetch(pf_p + data_off + static_cast<size_t>(col0) * 2u, Hint);
                        if constexpr (Kind == PanelCodebookKind::Q4_1 || Kind == PanelCodebookKind::Q5_1)
                            _mm_prefetch(pf_p + data_off + 128u + static_cast<size_t>(col0) * 2u, Hint);
                    }
                };
                for (int bi = 0; bi < len; ++bi)
                {
                    const int kb = kb_begin + bi;
                    const uint8_t *const u = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                    if (l2_prefetch_blocks > 0)
                    {
                        if (const char *const pf_l2 = resolve_fixed_pf(kb, l2_prefetch_blocks))
                            issue_fixed_pf.template operator()<_MM_HINT_T1>(pf_l2);
                    }
                    if (const char *const pf_u = resolve_fixed_pf(kb, prefetch_blocks))
                        issue_fixed_pf.template operator()<_MM_HINT_T0>(pf_u);

                    auto &dst = panel_h[bi];
                    for (int zl = 0; zl < 2; ++zl)
                    {
                        const int col = (z_base + zl) * 16;
                        if constexpr (Kind == PanelCodebookKind::Q8_Direct)
                        {
#pragma GCC unroll 8
                            for (int g = 0; g < 8; ++g)
                            {
                                const __m512i raw = _mm512_loadu_si512(u + static_cast<size_t>(g) * 256u + static_cast<size_t>(col) * 4u);
                                _mm512_store_si512(dst.q[g][zl], _mm512_xor_si512(raw, sign80));
                            }
                        }
                        else if constexpr (Kind == PanelCodebookKind::Q2_0)
                        {
                            const __m512i raw0 = _mm512_loadu_si512(u + 0 * 256u + static_cast<size_t>(col) * 4u);
                            const __m512i raw1 = _mm512_loadu_si512(u + 1 * 256u + static_cast<size_t>(col) * 4u);
#pragma GCC unroll 4
                            for (int sub = 0; sub < 4; ++sub)
                            {
                                _mm512_store_si512(dst.q[sub][zl], unpackQ2_0SubgroupAVX512(raw0, sub));
                                _mm512_store_si512(dst.q[sub + 4][zl], unpackQ2_0SubgroupAVX512(raw1, sub));
                            }
                        }
                        else if constexpr (Kind == PanelCodebookKind::Q5_0 || Kind == PanelCodebookKind::Q5_1)
                        {
                            const __m512i fifth = _mm512_loadu_si512(u + Q5NativePayload::fifthOffset(0, col));
                            auto unpack_q5 = [&]<int G>() noexcept {
                                auto [l, h] = q5::decodeGroup16<G>(u, col, fifth);
                                _mm512_store_si512(dst.q[G][zl], l);
                                _mm512_store_si512(dst.q[G + 4][zl], h);
                            };
                            unpack_q5.template operator()<0>();
                            unpack_q5.template operator()<1>();
                            unpack_q5.template operator()<2>();
                            unpack_q5.template operator()<3>();
                        }
                        else
                        {
#pragma GCC unroll 4
                            for (int g = 0; g < 4; ++g)
                            {
                                const __m512i raw = _mm512_loadu_si512(u + static_cast<size_t>(g) * 256u + static_cast<size_t>(col) * 4u);
                                __m512i lo = _mm512_and_si512(raw, mask_0F);
                                __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_0F);
                                if constexpr (Kind == PanelCodebookKind::IQ4_NL)
                                {
                                    lo = _mm512_shuffle_epi8(iq4_lut, lo);
                                    hi = _mm512_shuffle_epi8(iq4_lut, hi);
                                }
                                else if constexpr (Kind == PanelCodebookKind::MXFP4)
                                {
                                    lo = _mm512_shuffle_epi8(mxfp4_lut, lo);
                                    hi = _mm512_shuffle_epi8(mxfp4_lut, hi);
                                }
                                _mm512_store_si512(dst.q[g][zl], lo);
                                _mm512_store_si512(dst.q[g + 4][zl], hi);
                            }
                        }

                        if constexpr (Kind == PanelCodebookKind::MXFP4)
                        {
                            const __m128i e = _mm_loadu_si128(reinterpret_cast<const __m128i *>(u + data_off + col));
                            const __m128i biased = _mm_subs_epu8(e, _mm_set1_epi8(1));
                            const __m512 sc = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(biased), 23));
                            _mm512_store_ps(dst.scale[zl], sc);
                        }
                        else
                        {
                            const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(reinterpret_cast<const uint16_t *>(u + data_off) + col)));
                            _mm512_store_ps(dst.scale[zl], sc);
                            if constexpr (Kind == PanelCodebookKind::Q4_1 || Kind == PanelCodebookKind::Q5_1)
                            {
                                const __m512 mn = _mm512_cvtph_ps(_mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(reinterpret_cast<const uint16_t *>(u + data_off + 128u) + col)));
                                _mm512_store_ps(dst.min[zl], mn);
                            }
                        }
                    }
                }
                return;
            }
            else
            {
                constexpr int CB =
                    (Kind == PanelCodebookKind::Q4_K)    ? 5  :
                    (Kind == PanelCodebookKind::Q5_K)    ? 7  :
                    (Kind == PanelCodebookKind::IQ4_XS)  ? 4  :
                    (Kind == PanelCodebookKind::IQ3_S)   ? 11 :
                    (Kind == PanelCodebookKind::IQ3_XXS) ? 12 :
                    (Kind == PanelCodebookKind::IQ2_XXS) ? 15 : 16;
                constexpr auto enc =
                    (Kind == PanelCodebookKind::Q4_K)   ? CPUNativeQuantisedEncoding::Q4KSuperblockCoded :
                    (Kind == PanelCodebookKind::IQ4_XS) ? CPUNativeQuantisedEncoding::NibbleLUTSourceScale :
                                                          CPUNativeQuantisedEncoding::CompactMultiScale;
                constexpr bool is_affine = (Kind == PanelCodebookKind::Q4_K || Kind == PanelCodebookKind::Q5_K);
                constexpr auto geom = preparedBlockGeometry(enc, is_affine, CB, 0);
                constexpr auto data_off = preparedDataStride(enc, CB);
                constexpr uint8_t meta_cb = (Kind == PanelCodebookKind::IQ4_XS)
                    ? kNativeQuantisedIQ4XSSourceScaleCodebook
                    : static_cast<uint8_t>(CB);

                const auto geo = packed.geometry();
                const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;
                const int total_chunks = (packed.N + 63) / 64;

                const __m512i sign80 = _mm512_set1_epi8(static_cast<char>(-128));
                [[maybe_unused]] const __m512i iq4_lut = _mm512_xor_si512(
                    _mm512_broadcast_i32x4(_mm_load_si128(
                        reinterpret_cast<const __m128i *>(avx2_luts::IQ4_NL_DECODE_LUT))),
                    sign80);
                [[maybe_unused]] const __m512i mask_ff = _mm512_set1_epi32(0xFF);
                [[maybe_unused]] const __m512i mask_0f = _mm512_set1_epi8(0x0F);
                [[maybe_unused]] const __m512i fifteen8 = _mm512_set1_epi8(15);
                [[maybe_unused]] const __m512i rep_byte0 = _mm512_set4_epi32(0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000);
                [[maybe_unused]] const __m512i rep_byte1 = _mm512_set4_epi32(0x0d0d0d0d, 0x09090909, 0x05050505, 0x01010101);
                [[maybe_unused]] const __m512i rep_byte2 = _mm512_set4_epi32(0x0e0e0e0e, 0x0a0a0a0a, 0x06060606, 0x02020202);
                [[maybe_unused]] const __m512i rep_byte3 = _mm512_set4_epi32(0x0f0f0f0f, 0x0b0b0b0b, 0x07070707, 0x03030303);
                [[maybe_unused]] const __m512i sbit_lo = _mm512_set1_epi32(0x08040201);
                [[maybe_unused]] const __m512i sbit_hi = _mm512_set1_epi32(static_cast<int>(0x80402010u));
                [[maybe_unused]] const __m512i zero = _mm512_setzero_si512();
                [[maybe_unused]] const __m512 odd16_lut = _mm512_setr_ps(
                    1.0f, 3.0f, 5.0f, 7.0f, 9.0f, 11.0f, 13.0f, 15.0f,
                    17.0f, 19.0f, 21.0f, 23.0f, 25.0f, 27.0f, 29.0f, 31.0f);
                [[maybe_unused]] const __m512 iq3xxs_scale_lut = _mm512_setr_ps(
                    0.25f, 0.75f, 1.25f, 1.75f, 2.25f, 2.75f, 3.25f, 3.75f,
                    4.25f, 4.75f, 5.25f, 5.75f, 6.25f, 6.75f, 7.25f, 7.75f);
                [[maybe_unused]] const __m512 iq2_scale_lut = _mm512_setr_ps(
                    0.125f, 0.375f, 0.625f, 0.875f, 1.125f, 1.375f, 1.625f, 1.875f,
                    2.125f, 2.375f, 2.625f, 2.875f, 3.125f, 3.375f, 3.625f, 3.875f);

                auto resolve_sb_pf = [&](int target_kb) __attribute__((always_inline)) -> const char * {
                    if (target_kb < packed.blocks_per_row)
                        return reinterpret_cast<const char *>(root + geo.blockOffset(0, target_kb));
                    if (chunk + 1 < total_chunks)
                    {
                        const int nkb = target_kb - packed.blocks_per_row;
                        if (nkb < packed.blocks_per_row)
                            return reinterpret_cast<const char *>(root + geo.rowBytes() + geo.blockOffset(0, nkb));
                    }
                    return nullptr;
                };

                int out_base = 0;
                for (int k_sb = kb_begin; k_sb < kb_end;)
                {
                    const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                    const int sb_len = next - k_sb;
                    const auto *u_sb = root + geo.blockOffset(0, k_sb);
                    const auto *hdr = root + geo.headerOffset(0, k_sb);

                    // Hoist both columns' superblock headers and FP32 base d once per superblock.
                    I sb_hdr[2];
                    typename Ops::F d_vec[2]{}, min_vec[2]{};
                    for (int zl = 0; zl < 2; ++zl)
                    {
                        const int col = (z_base + zl) * 16;
                        sb_hdr[zl] = L::template superblockWords<meta_cb>(hdr, col);
                        d_vec[zl] = L::half(sb_hdr[zl]);
                        if constexpr (is_affine)
                            min_vec[zl] = L::half(sb_hdr[zl] >> 16);
                    }

                    const auto *u = u_sb;
                    for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                    {
                        const size_t z_off = static_cast<size_t>(z_base * 16) * 4u;
                        if (l2_prefetch_blocks > 0)
                        {
                            if (const char *const pf_l2 = resolve_sb_pf(k_sb + bi + l2_prefetch_blocks))
                            {
                                _mm_prefetch(pf_l2 + z_off, _MM_HINT_T1);
                                _mm_prefetch(pf_l2 + z_off + 64u, _MM_HINT_T1);
                                if (geom.block_stride >= 512u)
                                {
                                    _mm_prefetch(pf_l2 + 256u + z_off, _MM_HINT_T1);
                                    _mm_prefetch(pf_l2 + 256u + z_off + 64u, _MM_HINT_T1);
                                }
                                if (geom.block_stride >= 768u)
                                {
                                    _mm_prefetch(pf_l2 + 512u + z_off, _MM_HINT_T1);
                                    _mm_prefetch(pf_l2 + 512u + z_off + 64u, _MM_HINT_T1);
                                }
                            }
                        }
                        if (const char *const pf_u = resolve_sb_pf(k_sb + bi + prefetch_blocks))
                        {
                            _mm_prefetch(pf_u + z_off, _MM_HINT_T0);
                            _mm_prefetch(pf_u + z_off + 64u, _MM_HINT_T0);
                            if (geom.block_stride >= 512u)
                            {
                                _mm_prefetch(pf_u + 256u + z_off, _MM_HINT_T0);
                                _mm_prefetch(pf_u + 256u + z_off + 64u, _MM_HINT_T0);
                            }
                            if (geom.block_stride >= 768u)
                            {
                                _mm_prefetch(pf_u + 512u + z_off, _MM_HINT_T0);
                                _mm_prefetch(pf_u + 512u + z_off + 64u, _MM_HINT_T0);
                            }
                        }

                        auto &dst = panel_h[out_base + bi];
                        for (int zl = 0; zl < 2; ++zl)
                        {
                            const int col = (z_base + zl) * 16;
                            if constexpr (Kind == PanelCodebookKind::Q4_K ||
                                          Kind == PanelCodebookKind::Q5_K ||
                                          Kind == PanelCodebookKind::IQ4_XS)
                            {
                                const __m512i z15 = _mm512_set1_epi8(15);
                                const __m512i z16 = _mm512_set1_epi8(16);
#pragma GCC unroll 4
                                for (int g = 0; g < 4; ++g)
                                {
                                    const __m512i raw = _mm512_loadu_si512(u + g * 256 + col * 4);
                                    __m512i lo = _mm512_and_si512(raw, z15);
                                    __m512i hi = _mm512_and_si512(_mm512_srli_epi32(raw, 4), z15);
                                    if constexpr (Kind == PanelCodebookKind::IQ4_XS)
                                    {
                                        lo = _mm512_shuffle_epi8(iq4_lut, lo);
                                        hi = _mm512_shuffle_epi8(iq4_lut, hi);
                                    }
                                    else if constexpr (Kind == PanelCodebookKind::Q5_K)
                                    {
                                        uint64_t b_lo, b_hi;
                                        std::memcpy(&b_lo, u + 1024 + g * 32 + col / 2, 8);
                                        std::memcpy(&b_hi, u + 1024 + (g + 4) * 32 + col / 2, 8);
                                        lo = _mm512_mask_add_epi8(lo, static_cast<__mmask64>(b_lo), lo, z16);
                                        hi = _mm512_mask_add_epi8(hi, static_cast<__mmask64>(b_hi), hi, z16);
                                    }
                                    _mm512_store_si512(dst.q[g][zl], lo);
                                    _mm512_store_si512(dst.q[g + 4][zl], hi);
                                }
                                if constexpr (Kind == PanelCodebookKind::Q4_K || Kind == PanelCodebookKind::Q5_K)
                                {
                                    const auto factors = coded_metadata::reconstruct<5, Ops>(
                                        L::template code<CB>(u + data_off, col), {d_vec[zl], min_vec[zl]});
                                    std::memcpy(dst.scale[zl], &factors.primary, 64);
                                    std::memcpy(dst.min[zl], &factors.secondary, 64);
                                }
                                else // IQ4_XS
                                {
                                    const auto sc = coded_metadata::sourceScaleFactors<meta_cb, Ops>(
                                        L::template code<meta_cb>(u + data_off, col), d_vec[zl]).primary;
                                    std::memcpy(dst.scale[zl], &sc, 64);
                                }
                            }
                            else if constexpr (Kind == PanelCodebookKind::IQ3_S)
                            {
                                const __m512i w0 = _mm512_loadu_si512(u + 0 * 256 + col * 4);
                                const __m512i w1 = _mm512_loadu_si512(u + 1 * 256 + col * 4);
                                const __m512i w2 = _mm512_loadu_si512(u + 2 * 256 + col * 4);
                                const __m512i w3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                    reinterpret_cast<const __m128i *>(u + 3 * 256 + col)));
                                const __m512i m256 = _mm512_set1_epi32(256);
                                auto iq3s_idx = [&]<int G>(const __m512i qs) __attribute__((always_inline)) -> __m512i {
                                    constexpr int sh = 8 * (G % 4);
                                    const __m512i lo8 = (sh == 24)
                                        ? _mm512_srli_epi32(qs, 24)
                                        : _mm512_and_si512(sh == 0 ? qs : _mm512_srli_epi32(qs, sh), mask_ff);
                                    return _mm512_or_si512(lo8, _mm512_and_si512(_mm512_slli_epi32(w2, 8 - G), m256));
                                };
                                const __m512i r0 = _mm512_i32gather_epi32(iq3s_idx.template operator()<0>(w0), iq3s_grid, 4);
                                const __m512i r1 = _mm512_i32gather_epi32(iq3s_idx.template operator()<1>(w0), iq3s_grid, 4);
                                const __m512i r2 = _mm512_i32gather_epi32(iq3s_idx.template operator()<2>(w0), iq3s_grid, 4);
                                const __m512i r3 = _mm512_i32gather_epi32(iq3s_idx.template operator()<3>(w0), iq3s_grid, 4);

                                const __m512i code = std::bit_cast<__m512i>(L::nibbles(u + data_off, col));
                                _mm512_store_ps(dst.scale[zl], _mm512_mul_ps(
                                    std::bit_cast<__m512>(d_vec[zl]), _mm512_permutexvar_ps(code, odd16_lut)));

                                const __m512i sr0 = _mm512_shuffle_epi8(w2, rep_byte1);
                                const __m512i sr1 = _mm512_shuffle_epi8(w2, rep_byte2);
                                _mm512_store_si512(dst.q[0][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r0, _mm512_test_epi8_mask(sr0, sbit_lo), zero, r0), sign80));
                                _mm512_store_si512(dst.q[1][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r1, _mm512_test_epi8_mask(sr0, sbit_hi), zero, r1), sign80));
                                _mm512_store_si512(dst.q[2][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r2, _mm512_test_epi8_mask(sr1, sbit_lo), zero, r2), sign80));
                                _mm512_store_si512(dst.q[3][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r3, _mm512_test_epi8_mask(sr1, sbit_hi), zero, r3), sign80));

                                const __m512i r4 = _mm512_i32gather_epi32(iq3s_idx.template operator()<4>(w1), iq3s_grid, 4);
                                const __m512i r5 = _mm512_i32gather_epi32(iq3s_idx.template operator()<5>(w1), iq3s_grid, 4);
                                const __m512i r6 = _mm512_i32gather_epi32(iq3s_idx.template operator()<6>(w1), iq3s_grid, 4);
                                const __m512i r7 = _mm512_i32gather_epi32(iq3s_idx.template operator()<7>(w1), iq3s_grid, 4);
                                const __m512i sr2 = _mm512_shuffle_epi8(w2, rep_byte3);
                                const __m512i sr3 = _mm512_shuffle_epi8(w3, rep_byte0);
                                _mm512_store_si512(dst.q[4][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r4, _mm512_test_epi8_mask(sr2, sbit_lo), zero, r4), sign80));
                                _mm512_store_si512(dst.q[5][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r5, _mm512_test_epi8_mask(sr2, sbit_hi), zero, r5), sign80));
                                _mm512_store_si512(dst.q[6][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r6, _mm512_test_epi8_mask(sr3, sbit_lo), zero, r6), sign80));
                                _mm512_store_si512(dst.q[7][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r7, _mm512_test_epi8_mask(sr3, sbit_hi), zero, r7), sign80));
                            }
                            else if constexpr (Kind == PanelCodebookKind::IQ3_XXS)
                            {
                                const __m512i w0 = _mm512_loadu_si512(u + 0 * 256 + col * 4);
                                const __m512i w1 = _mm512_loadu_si512(u + 1 * 256 + col * 4);
                                const __m512i w2_raw = _mm512_loadu_si512(u + 2 * 256 + col * 4);

                                const __m512i r0 = _mm512_i32gather_epi32(_mm512_and_si512(w0, mask_ff), llaminar2::iq3xxs_grid, 4);
                                const __m512i r1 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(w0, 8), mask_ff), llaminar2::iq3xxs_grid, 4);
                                const __m512i r2 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(w0, 16), mask_ff), llaminar2::iq3xxs_grid, 4);
                                const __m512i r3 = _mm512_i32gather_epi32(_mm512_srli_epi32(w0, 24), llaminar2::iq3xxs_grid, 4);

                                const __m512i w2 = multi_scale::avx512_compact::restoreSignParityAVX512(w2_raw);
                                const I w2_ri = std::bit_cast<I>(w2_raw);
                                const __m512i code = std::bit_cast<__m512i>(
                                    ((w2_ri >> 7) & 1) | ((w2_ri >> 14) & 2) | ((w2_ri >> 21) & 4) | ((w2_ri >> 28) & 8));
                                _mm512_store_ps(dst.scale[zl], multi_scale::avx512_compact::stagedAVX512(
                                    _mm512_mul_ps(std::bit_cast<__m512>(d_vec[zl]),
                                                  _mm512_permutexvar_ps(code, iq3xxs_scale_lut))));

                                const __m512i sr0 = _mm512_shuffle_epi8(w2, rep_byte0);
                                const __m512i sr1 = _mm512_shuffle_epi8(w2, rep_byte1);
                                _mm512_store_si512(dst.q[0][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r0, _mm512_test_epi8_mask(sr0, sbit_lo), zero, r0), sign80));
                                _mm512_store_si512(dst.q[1][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r1, _mm512_test_epi8_mask(sr0, sbit_hi), zero, r1), sign80));
                                _mm512_store_si512(dst.q[2][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r2, _mm512_test_epi8_mask(sr1, sbit_lo), zero, r2), sign80));
                                _mm512_store_si512(dst.q[3][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r3, _mm512_test_epi8_mask(sr1, sbit_hi), zero, r3), sign80));

                                const __m512i r4 = _mm512_i32gather_epi32(_mm512_and_si512(w1, mask_ff), llaminar2::iq3xxs_grid, 4);
                                const __m512i r5 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(w1, 8), mask_ff), llaminar2::iq3xxs_grid, 4);
                                const __m512i r6 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(w1, 16), mask_ff), llaminar2::iq3xxs_grid, 4);
                                const __m512i r7 = _mm512_i32gather_epi32(_mm512_srli_epi32(w1, 24), llaminar2::iq3xxs_grid, 4);
                                const __m512i sr2 = _mm512_shuffle_epi8(w2, rep_byte2);
                                const __m512i sr3 = _mm512_shuffle_epi8(w2, rep_byte3);
                                _mm512_store_si512(dst.q[4][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r4, _mm512_test_epi8_mask(sr2, sbit_lo), zero, r4), sign80));
                                _mm512_store_si512(dst.q[5][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r5, _mm512_test_epi8_mask(sr2, sbit_hi), zero, r5), sign80));
                                _mm512_store_si512(dst.q[6][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r6, _mm512_test_epi8_mask(sr3, sbit_lo), zero, r6), sign80));
                                _mm512_store_si512(dst.q[7][zl], _mm512_xor_si512(_mm512_mask_sub_epi8(r7, _mm512_test_epi8_mask(sr3, sbit_hi), zero, r7), sign80));
                            }
                            else if constexpr (Kind == PanelCodebookKind::IQ2_XXS)
                            {
                                const __m512i iq2_mag_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                                    8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
                                const __m512i w0 = _mm512_loadu_si512(u + 0 * 256 + col * 4);
                                const __m512i w1_raw = _mm512_loadu_si512(u + 1 * 256 + col * 4);

                                const __m512i p0 = _mm512_i32gather_epi32(_mm512_and_si512(w0, mask_ff), multi_scale::kIQ2XXSPack32.data(), 4);
                                const __m512i p1 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(w0, 8), mask_ff), multi_scale::kIQ2XXSPack32.data(), 4);
                                const __m512i p2 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(w0, 16), mask_ff), multi_scale::kIQ2XXSPack32.data(), 4);
                                const __m512i p3 = _mm512_i32gather_epi32(_mm512_srli_epi32(w0, 24), multi_scale::kIQ2XXSPack32.data(), 4);

                                const __m512i w1 = multi_scale::avx512_compact::restoreSignParityAVX512(w1_raw);
                                const I w1_ri = std::bit_cast<I>(w1_raw);
                                const __m512i code = std::bit_cast<__m512i>(
                                    ((w1_ri >> 7) & 1) | ((w1_ri >> 14) & 2) | ((w1_ri >> 21) & 4) | ((w1_ri >> 28) & 8));
                                _mm512_store_ps(dst.scale[zl], multi_scale::avx512_compact::stagedAVX512(
                                    _mm512_mul_ps(std::bit_cast<__m512>(d_vec[zl]),
                                                  _mm512_permutexvar_ps(code, iq2_scale_lut))));

                                auto store_iq2 = [&](int q, __m512i p, __m512i sr) __attribute__((always_inline)) {
                                    const __m512i raw_lo = _mm512_shuffle_epi8(iq2_mag_lut, _mm512_and_si512(p, mask_0f));
                                    const __m512i raw_hi = _mm512_shuffle_epi8(iq2_mag_lut, _mm512_and_si512(_mm512_srli_epi16(p, 4), mask_0f));
                                    _mm512_store_si512(dst.q[2 * q][zl], _mm512_xor_si512(
                                        _mm512_mask_sub_epi8(raw_lo, _mm512_test_epi8_mask(sr, sbit_lo), zero, raw_lo), sign80));
                                    _mm512_store_si512(dst.q[2 * q + 1][zl], _mm512_xor_si512(
                                        _mm512_mask_sub_epi8(raw_hi, _mm512_test_epi8_mask(sr, sbit_hi), zero, raw_hi), sign80));
                                };
                                store_iq2(0, p0, _mm512_shuffle_epi8(w1, rep_byte0));
                                store_iq2(1, p1, _mm512_shuffle_epi8(w1, rep_byte1));
                                store_iq2(2, p2, _mm512_shuffle_epi8(w1, rep_byte2));
                                store_iq2(3, p3, _mm512_shuffle_epi8(w1, rep_byte3));
                            }
                            else // IQ1_S (16): 4-way overlapped vpgatherdd -> unsigned {0,1,2} + LUT scale/min
                            {
                                const __m512i mask_700 = _mm512_set1_epi32(0x700);
                                const __m512i mask03 = _mm512_set1_epi8(0x03);
                                const __m512 odd8_rep_lut = _mm512_setr_ps(
                                    1.0f, 3.0f, 5.0f, 7.0f, 9.0f, 11.0f, 13.0f, 15.0f,
                                    1.0f, 3.0f, 5.0f, 7.0f, 9.0f, 11.0f, 13.0f, 15.0f);
                                const __m512i c_pos125 = _mm512_set1_epi32(0x3e000000);
                                const __m512i bit3_mask = _mm512_set1_epi32(8);
                                const __m512i w0 = _mm512_loadu_si512(u + 0 * 256 + col * 4);
                                const __m512i w1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(u + 1 * 256 + col * 2)));
                                const __m512i p0 = _mm512_i32gather_epi32(
                                    _mm512_or_si512(_mm512_and_si512(w0, mask_ff), _mm512_and_si512(_mm512_slli_epi32(w1, 8), mask_700)),
                                    multi_scale::kIQ1SPack32.data(), 4);
                                const __m512i p1 = _mm512_i32gather_epi32(
                                    _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(w0, 8), mask_ff), _mm512_and_si512(_mm512_slli_epi32(w1, 5), mask_700)),
                                    multi_scale::kIQ1SPack32.data(), 4);
                                const __m512i p2 = _mm512_i32gather_epi32(
                                    _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(w0, 16), mask_ff), _mm512_and_si512(_mm512_slli_epi32(w1, 2), mask_700)),
                                    multi_scale::kIQ1SPack32.data(), 4);
                                const __m512i p3 = _mm512_i32gather_epi32(
                                    _mm512_or_si512(_mm512_srli_epi32(w0, 24), _mm512_and_si512(_mm512_srli_epi32(w1, 1), mask_700)),
                                    multi_scale::kIQ1SPack32.data(), 4);

                                const __m512i code = _mm512_srli_epi32(w1, 12);
                                const __m512 dl = _mm512_mul_ps(std::bit_cast<__m512>(d_vec[zl]),
                                    _mm512_permutexvar_ps(code, odd8_rep_lut));
                                const __m512 delta = _mm512_castsi512_ps(_mm512_xor_si512(
                                    c_pos125, _mm512_slli_epi32(_mm512_and_si512(code, bit3_mask), 28)));
                                _mm512_store_ps(dst.scale[zl], multi_scale::avx512_compact::stagedAVX512(dl));
                                _mm512_store_ps(dst.min[zl], multi_scale::avx512_compact::stagedAVX512(_mm512_mul_ps(dl, delta)));

                                auto store_iq1 = [&](int q, __m512i p) __attribute__((always_inline)) {
                                    _mm512_store_si512(dst.q[2 * q][zl], _mm512_and_si512(p, mask03));
                                    _mm512_store_si512(dst.q[2 * q + 1][zl], _mm512_and_si512(_mm512_srli_epi16(p, 4), mask03));
                                };
                                store_iq1(0, p0);
                                store_iq1(1, p1);
                                store_iq1(2, p2);
                                store_iq1(3, p3);
                            }
                        }
                    }
                    out_base += sb_len;
                    k_sb = next;
                }
            }
        }

        /**
         * @brief Zero-spill 6-row x 2-ZMM VNNI consumer for all 17 Family A codebooks.
         *
         * Keeps 12 FP32 + 12 INT32 accumulators + 2 W + 1 X = 27 ZMMs strictly in registers
         * (zero stack spills) while consuming a cache-adaptive 32-col half-panel into an
         * L1d-resident `half_out[R][32]` slice.
         */
        template <CPUProjectionNumericalPolicy Policy, int Center, bool HasMin,
                  bool ExactMultiScaleFP, bool UseQ5Sum, int R, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        [[gnu::always_inline]] __attribute__((optimize("fp-contract=off", "no-associative-math")))
#endif
        inline void consumeSingleScaleHalfPanelTileAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const Q8_1Block *const *row_ptrs,
            const float *const *scale_ptrs,
            const int16_t *const *q5_sum_ptrs,
            const float *const *ssa_ptrs,
            const float *const *sf_ptrs,
            int kb_begin,
            float (*half_out)[32],
            PanelAccumMode mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(R >= 1 && R <= 6);
            constexpr bool kUseSsa =
                HasMin && !ExactMultiScaleFP && (Policy == CPUProjectionNumericalPolicy::BackendNative);
            constexpr bool kUseSf =
                HasMin && (ExactMultiScaleFP || (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert));
            const Q8_1Block *a[R];
            const float *sp[R];
            [[maybe_unused]] const int16_t *q5s[R];
            [[maybe_unused]] const float *ssap[R];
            [[maybe_unused]] const float *sfp[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                a[r] = row_ptrs[r] + kb_begin;
                sp[r] = scale_ptrs[r] + kb_begin;
                if constexpr (UseQ5Sum)
                    q5s[r] = q5_sum_ptrs[r] + kb_begin;
                if constexpr (kUseSsa)
                    ssap[r] = ssa_ptrs[r] + kb_begin;
                if constexpr (kUseSf)
                    sfp[r] = sf_ptrs[r] + kb_begin;
            }
            const bool load_init = (mode == PanelAccumMode::Accumulate);

            __m512 fp0[R], fp1[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                fp0[r] = load_init ? _mm512_load_ps(half_out[r] + 0) : _mm512_setzero_ps();
                fp1[r] = load_init ? _mm512_load_ps(half_out[r] + 16) : _mm512_setzero_ps();
            }

            for (int bi = 0; bi < panel_len; ++bi)
            {
                const auto &blk = half_panel[bi];
                __m512i d0[R], d1[R];
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    if constexpr (Center != 0)
                    {
                        const int sum_val = UseQ5Sum ? static_cast<int>(q5s[r][bi]) : static_cast<int>(a[r][bi].sum_qs);
                        const __m512i init = _mm512_set1_epi32(-Center * sum_val);
                        d0[r] = init;
                        d1[r] = init;
                    }
                    else
                    {
                        d0[r] = _mm512_setzero_si512();
                        d1[r] = _mm512_setzero_si512();
                    }
                }
#pragma GCC unroll 8
                for (int g = 0; g < 8; ++g)
                {
                    const __m512i w0 = _mm512_load_si512(blk.q[g][0]);
                    const __m512i w1 = _mm512_load_si512(blk.q[g][1]);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        int32_t word;
                        std::memcpy(&word, a[r][bi].qs + g * 4, 4);
                        const __m512i x = _mm512_set1_epi32(word);
                        d0[r] = _mm512_dpbusd_epi32(d0[r], w0, x);
                        d1[r] = _mm512_dpbusd_epi32(d1[r], w1, x);
                    }
                }
                const __m512 s0 = _mm512_load_ps(blk.scale[0]);
                const __m512 s1 = _mm512_load_ps(blk.scale[1]);
                [[maybe_unused]] __m512 m0{}, m1{};
                if constexpr (HasMin && !ExactMultiScaleFP)
                {
                    m0 = _mm512_load_ps(blk.min[0]);
                    m1 = _mm512_load_ps(blk.min[1]);
                }
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const float sa = sp[r][bi];
                    const __m512 va = _mm512_set1_ps(sa);
                    const __m512 df0 = _mm512_cvtepi32_ps(d0[r]);
                    const __m512 df1 = _mm512_cvtepi32_ps(d1[r]);
                    if constexpr (ExactMultiScaleFP)
                    {
                        __m512 c0v = _mm512_mul_ps(_mm512_mul_ps(va, s0), df0);
                        __m512 c1v = _mm512_mul_ps(_mm512_mul_ps(va, s1), df1);
                        if constexpr (HasMin)
                        {
                            // Read blk.min directly from L1d so IQ1_S avoids pinning 2 extra ZMMs.
                            const __m512 sum_f = _mm512_set1_ps(sfp[r][bi]);
                            const __m512 k0 = _mm512_mul_ps(_mm512_mul_ps(va, _mm512_load_ps(blk.min[0])), sum_f);
                            const __m512 k1 = _mm512_mul_ps(_mm512_mul_ps(va, _mm512_load_ps(blk.min[1])), sum_f);
                            c0v = addOrderedAVX512(c0v, k0);
                            c1v = addOrderedAVX512(c1v, k1);
                        }
                        fp0[r] = addOrderedAVX512(fp0[r], c0v);
                        fp1[r] = addOrderedAVX512(fp1[r], c1v);
                    }
                    else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        __m512 c0v = _mm512_mul_ps(_mm512_mul_ps(va, s0), df0);
                        __m512 c1v = _mm512_mul_ps(_mm512_mul_ps(va, s1), df1);
                        if constexpr (HasMin)
                        {
                            const __m512 sum_f = _mm512_set1_ps(sfp[r][bi]);
                            c0v = addOrderedAVX512(c0v, _mm512_mul_ps(_mm512_mul_ps(va, m0), sum_f));
                            c1v = addOrderedAVX512(c1v, _mm512_mul_ps(_mm512_mul_ps(va, m1), sum_f));
                        }
                        fp0[r] = addOrderedAVX512(fp0[r], c0v);
                        fp1[r] = addOrderedAVX512(fp1[r], c1v);
                    }
                    else // BackendNative: exact shared-va / precomputed vssa FMA (0-ULP identical)
                    {
                        fp0[r] = _mm512_fmadd_ps(df0, _mm512_mul_ps(va, s0), fp0[r]);
                        fp1[r] = _mm512_fmadd_ps(df1, _mm512_mul_ps(va, s1), fp1[r]);
                        if constexpr (HasMin)
                        {
                            const __m512 vssa = _mm512_set1_ps(ssap[r][bi]);
                            fp0[r] = _mm512_fmadd_ps(vssa, m0, fp0[r]);
                            fp1[r] = _mm512_fmadd_ps(vssa, m1, fp1[r]);
                        }
                    }
                }
            }

            if (mode == PanelAccumMode::FoldOrdered)
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const __m512 prev0 = _mm512_load_ps(half_out[r] + 0);
                    const __m512 prev1 = _mm512_load_ps(half_out[r] + 16);
                    _mm512_store_ps(half_out[r] + 0, addOrderedAVX512(prev0, fp0[r]));
                    _mm512_store_ps(half_out[r] + 16, addOrderedAVX512(prev1, fp1[r]));
                }
            }
            else
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    _mm512_store_ps(half_out[r] + 0, fp0[r]);
                    _mm512_store_ps(half_out[r] + 16, fp1[r]);
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy, int Center, bool HasMin,
                  bool ExactMultiScaleFP, bool UseQ5Sum, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void consumeSingleScaleHalfPanelRowsAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const Q8_1Block *const *row_ptrs,
            const float *const *scale_ptrs,
            const int16_t *const *q5_sum_ptrs,
            const float *const *ssa_ptrs,
            const float *const *sf_ptrs,
            int band_rows,
            int kb_begin,
            float (*half_out)[32],
            PanelAccumMode mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            int r = 0;
            for (; r + 6 <= band_rows; r += 6)
            {
                consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 6>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r, mode);
            }
            const int rem = band_rows - r;
            if (rem == 5)
                consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 5>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r, mode);
            else if (rem == 4)
                consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 4>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r, mode);
            else if (rem == 3)
                consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 3>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r, mode);
            else if (rem == 2)
                consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 2>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r, mode);
            else if (rem == 1)
                consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 1>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r, mode);
        }

        /**
         * @brief Fused multi-K-tile 6x32 VNNI consumer for `k_tiles > 1 && bpt < slice_depth`.
         *
         * Processes multiple small K-tiles (`bpt = 2` -> 8 tiles per 16-block slice) in one packed
         * half-panel pass while folding each K-tile boundary with exact `addOrderedAVX512` (0-ULP).
         */
        template <CPUProjectionNumericalPolicy Policy, int Center, bool HasMin,
                  bool ExactMultiScaleFP, bool UseQ5Sum, int R, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        [[gnu::always_inline]] __attribute__((optimize("fp-contract=off", "no-associative-math")))
#endif
        inline void consumeSingleScaleHalfPanelTileFusedBptAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const Q8_1Block *const *row_ptrs,
            const float *const *scale_ptrs,
            const int16_t *const *q5_sum_ptrs,
            const float *const *ssa_ptrs,
            const float *const *sf_ptrs,
            int kb_begin,
            float (*half_out)[32],
            bool is_first_group,
            int k_tile_bpt,
            bool append_zero_tail) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(R >= 1 && R <= 6);
            constexpr bool kUseSsa =
                HasMin && !ExactMultiScaleFP && (Policy == CPUProjectionNumericalPolicy::BackendNative);
            constexpr bool kUseSf =
                HasMin && (ExactMultiScaleFP || (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert));
            const Q8_1Block *a[R];
            const float *sp[R];
            [[maybe_unused]] const int16_t *q5s[R];
            [[maybe_unused]] const float *ssap[R];
            [[maybe_unused]] const float *sfp[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                a[r] = row_ptrs[r] + kb_begin;
                sp[r] = scale_ptrs[r] + kb_begin;
                if constexpr (UseQ5Sum)
                    q5s[r] = q5_sum_ptrs[r] + kb_begin;
                if constexpr (kUseSsa)
                    ssap[r] = ssa_ptrs[r] + kb_begin;
                if constexpr (kUseSf)
                    sfp[r] = sf_ptrs[r] + kb_begin;
            }

            alignas(64) float tot_mem[R][32];
            __m512 fp0[R], fp1[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                fp0[r] = _mm512_setzero_ps();
                fp1[r] = _mm512_setzero_ps();
                if (!is_first_group)
                {
                    _mm512_store_ps(tot_mem[r] + 0, _mm512_load_ps(half_out[r] + 0));
                    _mm512_store_ps(tot_mem[r] + 16, _mm512_load_ps(half_out[r] + 16));
                }
            }
            bool tot_init = !is_first_group;
            int in_tile = 0;

            for (int bi = 0; bi < panel_len; ++bi)
            {
                const auto &blk = half_panel[bi];
                __m512i d0[R], d1[R];
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    if constexpr (Center != 0)
                    {
                        const int sum_val = UseQ5Sum ? static_cast<int>(q5s[r][bi]) : static_cast<int>(a[r][bi].sum_qs);
                        const __m512i init = _mm512_set1_epi32(-Center * sum_val);
                        d0[r] = init;
                        d1[r] = init;
                    }
                    else
                    {
                        d0[r] = _mm512_setzero_si512();
                        d1[r] = _mm512_setzero_si512();
                    }
                }
#pragma GCC unroll 8
                for (int g = 0; g < 8; ++g)
                {
                    const __m512i w0 = _mm512_load_si512(blk.q[g][0]);
                    const __m512i w1 = _mm512_load_si512(blk.q[g][1]);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        int32_t word;
                        std::memcpy(&word, a[r][bi].qs + g * 4, 4);
                        const __m512i x = _mm512_set1_epi32(word);
                        d0[r] = _mm512_dpbusd_epi32(d0[r], w0, x);
                        d1[r] = _mm512_dpbusd_epi32(d1[r], w1, x);
                    }
                }
                const __m512 s0 = _mm512_load_ps(blk.scale[0]);
                const __m512 s1 = _mm512_load_ps(blk.scale[1]);
                [[maybe_unused]] __m512 m0{}, m1{};
                if constexpr (HasMin && !ExactMultiScaleFP)
                {
                    m0 = _mm512_load_ps(blk.min[0]);
                    m1 = _mm512_load_ps(blk.min[1]);
                }
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const float sa = sp[r][bi];
                    const __m512 va = _mm512_set1_ps(sa);
                    const __m512 df0 = _mm512_cvtepi32_ps(d0[r]);
                    const __m512 df1 = _mm512_cvtepi32_ps(d1[r]);
                    if constexpr (ExactMultiScaleFP)
                    {
                        __m512 c0v = _mm512_mul_ps(_mm512_mul_ps(va, s0), df0);
                        __m512 c1v = _mm512_mul_ps(_mm512_mul_ps(va, s1), df1);
                        if constexpr (HasMin)
                        {
                            const __m512 sum_f = _mm512_set1_ps(sfp[r][bi]);
                            const __m512 k0 = _mm512_mul_ps(_mm512_mul_ps(va, _mm512_load_ps(blk.min[0])), sum_f);
                            const __m512 k1 = _mm512_mul_ps(_mm512_mul_ps(va, _mm512_load_ps(blk.min[1])), sum_f);
                            c0v = addOrderedAVX512(c0v, k0);
                            c1v = addOrderedAVX512(c1v, k1);
                        }
                        fp0[r] = addOrderedAVX512(fp0[r], c0v);
                        fp1[r] = addOrderedAVX512(fp1[r], c1v);
                    }
                    else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        __m512 c0v = _mm512_mul_ps(_mm512_mul_ps(va, s0), df0);
                        __m512 c1v = _mm512_mul_ps(_mm512_mul_ps(va, s1), df1);
                        if constexpr (HasMin)
                        {
                            const __m512 sum_f = _mm512_set1_ps(sfp[r][bi]);
                            c0v = addOrderedAVX512(c0v, _mm512_mul_ps(_mm512_mul_ps(va, m0), sum_f));
                            c1v = addOrderedAVX512(c1v, _mm512_mul_ps(_mm512_mul_ps(va, m1), sum_f));
                        }
                        fp0[r] = addOrderedAVX512(fp0[r], c0v);
                        fp1[r] = addOrderedAVX512(fp1[r], c1v);
                    }
                    else
                    {
                        fp0[r] = _mm512_fmadd_ps(df0, _mm512_mul_ps(va, s0), fp0[r]);
                        fp1[r] = _mm512_fmadd_ps(df1, _mm512_mul_ps(va, s1), fp1[r]);
                        if constexpr (HasMin)
                        {
                            const __m512 vssa = _mm512_set1_ps(ssap[r][bi]);
                            fp0[r] = _mm512_fmadd_ps(vssa, m0, fp0[r]);
                            fp1[r] = _mm512_fmadd_ps(vssa, m1, fp1[r]);
                        }
                    }
                }
                ++in_tile;
                if (in_tile == k_tile_bpt || bi + 1 == panel_len)
                {
                    if (!tot_init)
                    {
#pragma GCC unroll 6
                        for (int r = 0; r < R; ++r)
                        {
                            _mm512_store_ps(tot_mem[r] + 0, fp0[r]);
                            _mm512_store_ps(tot_mem[r] + 16, fp1[r]);
                            fp0[r] = _mm512_setzero_ps();
                            fp1[r] = _mm512_setzero_ps();
                        }
                        tot_init = true;
                    }
                    else
                    {
#pragma GCC unroll 6
                        for (int r = 0; r < R; ++r)
                        {
                            const __m512 prev0 = _mm512_load_ps(tot_mem[r] + 0);
                            const __m512 prev1 = _mm512_load_ps(tot_mem[r] + 16);
                            if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            {
                                _mm512_store_ps(tot_mem[r] + 0, addOrderedAVX512(prev0, fp0[r]));
                                _mm512_store_ps(tot_mem[r] + 16, addOrderedAVX512(prev1, fp1[r]));
                            }
                            else
                            {
                                _mm512_store_ps(tot_mem[r] + 0, _mm512_add_ps(prev0, fp0[r]));
                                _mm512_store_ps(tot_mem[r] + 16, _mm512_add_ps(prev1, fp1[r]));
                            }
                            fp0[r] = _mm512_setzero_ps();
                            fp1[r] = _mm512_setzero_ps();
                        }
                    }
                    in_tile = 0;
                }
            }

            const __m512 z0 = _mm512_setzero_ps();
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                __m512 o0 = _mm512_load_ps(tot_mem[r] + 0);
                __m512 o1 = _mm512_load_ps(tot_mem[r] + 16);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    if (append_zero_tail)
                    {
                        o0 = addOrderedAVX512(o0, z0);
                        o1 = addOrderedAVX512(o1, z0);
                    }
                }
                _mm512_store_ps(half_out[r] + 0, o0);
                _mm512_store_ps(half_out[r] + 16, o1);
            }
        }

        template <CPUProjectionNumericalPolicy Policy, int Center, bool HasMin,
                  bool ExactMultiScaleFP, bool UseQ5Sum, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void consumeSingleScaleHalfPanelRowsFusedBptAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const Q8_1Block *const *row_ptrs,
            const float *const *scale_ptrs,
            const int16_t *const *q5_sum_ptrs,
            const float *const *ssa_ptrs,
            const float *const *sf_ptrs,
            int band_rows,
            int kb_begin,
            float (*half_out)[32],
            bool is_first_group,
            int k_tile_bpt,
            bool append_zero_tail) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            int r = 0;
            for (; r + 6 <= band_rows; r += 6)
            {
                consumeSingleScaleHalfPanelTileFusedBptAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 6>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r,
                    is_first_group, k_tile_bpt, append_zero_tail);
            }
            const int rem = band_rows - r;
            if (rem == 5)
                consumeSingleScaleHalfPanelTileFusedBptAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 5>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r,
                    is_first_group, k_tile_bpt, append_zero_tail);
            else if (rem == 4)
                consumeSingleScaleHalfPanelTileFusedBptAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 4>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r,
                    is_first_group, k_tile_bpt, append_zero_tail);
            else if (rem == 3)
                consumeSingleScaleHalfPanelTileFusedBptAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 3>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r,
                    is_first_group, k_tile_bpt, append_zero_tail);
            else if (rem == 2)
                consumeSingleScaleHalfPanelTileFusedBptAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 2>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r,
                    is_first_group, k_tile_bpt, append_zero_tail);
            else if (rem == 1)
                consumeSingleScaleHalfPanelTileFusedBptAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 1>(
                    half_panel, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                    ssa_ptrs ? (ssa_ptrs + r) : nullptr,
                    sf_ptrs ? (sf_ptrs + r) : nullptr,
                    kb_begin, half_out + r,
                    is_first_group, k_tile_bpt, append_zero_tail);
        }

        /**
         * @brief Zero-spill, zero-prologue 6-row x 32-col AVX-512 Single-Scale consumer operating
         *        on prepacked contiguous `[kb][6][8]` activations and precomputed `[kb][6]` aux.
         */
        /**
         * @brief Prove all packed panel weights' scales (and optional mins) are finite and `< 65536.0f`,
         *        run ONCE per packed K-slice (amortized across all row tiles).
         */
        template <bool HasMin, typename HalfBlock>
        [[nodiscard]] inline bool areSinglePanelScalesSafeAVX512(
            const HalfBlock *half_panel,
            int panel_len) noexcept
        {
            const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
            const __m512i scale_lim = _mm512_set1_epi32(0x47800000); // 65536.0f
            __m512i max_sc = _mm512_setzero_si512();
            for (int bi = 0; bi < panel_len; ++bi)
            {
                max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].scale[0]), abs_mask));
                max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].scale[1]), abs_mask));
                if constexpr (HasMin)
                {
                    max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].min[0]), abs_mask));
                    max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].min[1]), abs_mask));
                }
            }
            return _mm512_cmpge_epi32_mask(max_sc, scale_lim) == 0;
        }

        /**
         * @brief Prove tile activation scales and optional live outputs in an `lr`-row (`1..6`) single-scale
         *        panel tile are finite and bounded so `_mm512_add_ps` is 0-ULP bit-exact to `addOrderedAVX512`.
         */
        template <bool HasMin>
        [[nodiscard]] inline bool areSingleTileInputsSafeAVX512(
            int panel_len,
            int lr,
            const float (*sa_tile)[6],
            const float (*sf_tile)[6],
            const float (*half_out)[32],
            bool check_out) noexcept
        {
            for (int bi = 0; bi < panel_len; ++bi)
            {
                for (int r = 0; r < lr; ++r)
                {
                    if ((std::bit_cast<uint32_t>(sa_tile[bi][r]) & 0x7FFFFFFFu) >= 0x47800000u)
                        return false;
                    if constexpr (HasMin)
                    {
                        if ((std::bit_cast<uint32_t>(sf_tile[bi][r]) & 0x7FFFFFFFu) >= 0x47800000u)
                            return false;
                    }
                }
            }
            if (check_out)
            {
                const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
                const __m512i out_lim = _mm512_set1_epi32(0x7149F2CA); // 1e30f
                __m512i max_out = _mm512_setzero_si512();
                for (int r = 0; r < lr; ++r)
                {
                    max_out = _mm512_max_epi32(max_out, _mm512_and_si512(_mm512_load_si512(half_out[r] + 0), abs_mask));
                    max_out = _mm512_max_epi32(max_out, _mm512_and_si512(_mm512_load_si512(half_out[r] + 16), abs_mask));
                }
                if (_mm512_cmpge_epi32_mask(max_out, out_lim) != 0)
                    return false;
            }
            (void)sf_tile;
            return true;
        }

        template <CPUProjectionNumericalPolicy Policy, bool HasBias, bool HasMin,
                  bool ExactMultiScaleFP, bool SafeAdd, int FixedR, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void consumeSingleScaleHalfPanelTilePrepackedBodyAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const int32_t (*a_tile)[6][8],
            const float (*sa_tile)[6],
            const int32_t (*bias_tile)[6],
            const float (*ssa_tile)[6],
            const float (*sf_tile)[6],
            float (*half_out)[32],
            PanelAccumMode mode,
            int live_r = FixedR) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(FixedR >= 1 && FixedR <= 6);
            auto add_fn = [](__m512 a, __m512 b) __attribute__((always_inline)) -> __m512 {
                if constexpr (SafeAdd)
                    return _mm512_add_ps(a, b);
                else
                    return addOrderedAVX512(a, b);
            };
            const bool load_init = (mode == PanelAccumMode::Accumulate);
            __m512 fp0[FixedR], fp1[FixedR];
#pragma GCC unroll 6
            for (int r = 0; r < FixedR; ++r)
            {
                const bool live = SafeAdd || (r < live_r);
                fp0[r] = (load_init && live) ? _mm512_load_ps(half_out[r] + 0) : _mm512_setzero_ps();
                fp1[r] = (load_init && live) ? _mm512_load_ps(half_out[r] + 16) : _mm512_setzero_ps();
            }

            for (int bi = 0; bi < panel_len; ++bi)
            {
                const auto &blk = half_panel[bi];
                __m512i d0[FixedR], d1[FixedR];
#pragma GCC unroll 6
                for (int r = 0; r < FixedR; ++r)
                {
                    if constexpr (HasBias)
                    {
                        const __m512i init = _mm512_set1_epi32(bias_tile[bi][r]);
                        d0[r] = init;
                        d1[r] = init;
                    }
                    else
                    {
                        d0[r] = _mm512_setzero_si512();
                        d1[r] = _mm512_setzero_si512();
                    }
                }
#pragma GCC unroll 8
                for (int g = 0; g < 8; ++g)
                {
                    const __m512i w0 = _mm512_load_si512(blk.q[g][0]);
                    const __m512i w1 = _mm512_load_si512(blk.q[g][1]);
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512i x = _mm512_set1_epi32(a_tile[bi][r][g]);
                        d0[r] = _mm512_dpbusd_epi32(d0[r], w0, x);
                        d1[r] = _mm512_dpbusd_epi32(d1[r], w1, x);
                    }
                }
                const __m512 s0 = _mm512_load_ps(blk.scale[0]);
                const __m512 s1 = _mm512_load_ps(blk.scale[1]);
                if constexpr (!ExactMultiScaleFP && Policy == CPUProjectionNumericalPolicy::BackendNative)
                {
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512 va = _mm512_set1_ps(sa_tile[bi][r]);
                        fp0[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0[r]), _mm512_mul_ps(va, s0), fp0[r]);
                        fp1[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1[r]), _mm512_mul_ps(va, s1), fp1[r]);
                    }
                    if constexpr (HasMin)
                    {
                        const __m512 m0 = _mm512_load_ps(blk.min[0]);
                        const __m512 m1 = _mm512_load_ps(blk.min[1]);
#pragma GCC unroll 6
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m512 vssa = _mm512_set1_ps(ssa_tile[bi][r]);
                            fp0[r] = _mm512_fmadd_ps(vssa, m0, fp0[r]);
                            fp1[r] = _mm512_fmadd_ps(vssa, m1, fp1[r]);
                        }
                    }
                }
                else
                {
                    [[maybe_unused]] __m512 m0{}, m1{};
                    if constexpr (HasMin && !ExactMultiScaleFP)
                    {
                        m0 = _mm512_load_ps(blk.min[0]);
                        m1 = _mm512_load_ps(blk.min[1]);
                    }
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512 va = _mm512_set1_ps(sa_tile[bi][r]);
                        const __m512 df0 = _mm512_cvtepi32_ps(d0[r]);
                        const __m512 df1 = _mm512_cvtepi32_ps(d1[r]);
                        if constexpr (ExactMultiScaleFP)
                        {
                            __m512 c0v = _mm512_mul_ps(_mm512_mul_ps(va, s0), df0);
                            __m512 c1v = _mm512_mul_ps(_mm512_mul_ps(va, s1), df1);
                            if constexpr (HasMin)
                            {
                                const __m512 sum_f = _mm512_set1_ps(sf_tile[bi][r]);
                                const __m512 k0 = _mm512_mul_ps(_mm512_mul_ps(va, _mm512_load_ps(blk.min[0])), sum_f);
                                const __m512 k1 = _mm512_mul_ps(_mm512_mul_ps(va, _mm512_load_ps(blk.min[1])), sum_f);
                                c0v = add_fn(c0v, k0);
                                c1v = add_fn(c1v, k1);
                            }
                            fp0[r] = add_fn(fp0[r], c0v);
                            fp1[r] = add_fn(fp1[r], c1v);
                        }
                        else
                        {
                            __m512 c0v = _mm512_mul_ps(_mm512_mul_ps(va, s0), df0);
                            __m512 c1v = _mm512_mul_ps(_mm512_mul_ps(va, s1), df1);
                            if constexpr (HasMin)
                            {
                                const __m512 sum_f = _mm512_set1_ps(sf_tile[bi][r]);
                                c0v = add_fn(c0v, _mm512_mul_ps(_mm512_mul_ps(va, m0), sum_f));
                                c1v = add_fn(c1v, _mm512_mul_ps(_mm512_mul_ps(va, m1), sum_f));
                            }
                            fp0[r] = add_fn(fp0[r], c0v);
                            fp1[r] = add_fn(fp1[r], c1v);
                        }
                    }
                }
            }

            if (mode == PanelAccumMode::FoldOrdered)
            {
#pragma GCC unroll 6
                for (int r = 0; r < FixedR; ++r)
                {
                    if (!SafeAdd && r >= live_r)
                        continue;
                    const __m512 prev0 = _mm512_load_ps(half_out[r] + 0);
                    const __m512 prev1 = _mm512_load_ps(half_out[r] + 16);
                    _mm512_store_ps(half_out[r] + 0, add_fn(prev0, fp0[r]));
                    _mm512_store_ps(half_out[r] + 16, add_fn(prev1, fp1[r]));
                }
            }
            else
            {
#pragma GCC unroll 6
                for (int r = 0; r < FixedR; ++r)
                {
                    if (!SafeAdd && r >= live_r)
                        continue;
                    _mm512_store_ps(half_out[r] + 0, fp0[r]);
                    _mm512_store_ps(half_out[r] + 16, fp1[r]);
                }
            }
            (void)live_r;
            (void)bias_tile;
            (void)ssa_tile;
            (void)sf_tile;
        }

        template <CPUProjectionNumericalPolicy Policy, bool HasBias, bool HasMin,
                  bool ExactMultiScaleFP, typename HalfBlock>
        inline void consumeSingleScaleHalfPanelTilePrepackedAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const int32_t (*a_tile)[6][8],
            const float (*sa_tile)[6],
            const int32_t (*bias_tile)[6],
            const float (*ssa_tile)[6],
            const float (*sf_tile)[6],
            float (*half_out)[32],
            PanelAccumMode mode,
            bool panel_scales_safe,
            int lr,
            bool tile_inputs_preverified = false) noexcept
        {
            constexpr bool kNeedsOrdered = ExactMultiScaleFP || (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
            const bool check_out = (mode != PanelAccumMode::Write);
            const bool safe_add = (!kNeedsOrdered && mode != PanelAccumMode::FoldOrdered) ||
                tile_inputs_preverified ||
                (panel_scales_safe &&
                 areSingleTileInputsSafeAVX512<HasMin>(panel_len, lr, sa_tile, sf_tile, half_out, check_out));
            if (__builtin_expect(safe_add, 1))
            {
                switch (lr)
                {
                case 6: consumeSingleScaleHalfPanelTilePrepackedBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 6>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, mode); break;
                case 5: consumeSingleScaleHalfPanelTilePrepackedBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 5>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, mode); break;
                case 4: consumeSingleScaleHalfPanelTilePrepackedBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 4>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, mode); break;
                case 3: consumeSingleScaleHalfPanelTilePrepackedBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 3>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, mode); break;
                case 2: consumeSingleScaleHalfPanelTilePrepackedBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 2>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, mode); break;
                default: consumeSingleScaleHalfPanelTilePrepackedBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 1>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, mode); break;
                }
            }
            else
            {
                consumeSingleScaleHalfPanelTilePrepackedBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, false, 6>(
                    half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, mode, lr);
            }
        }

        template <CPUProjectionNumericalPolicy Policy, bool HasBias, bool HasMin,
                  bool ExactMultiScaleFP, bool SafeAdd, int FixedR, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void consumeSingleScaleHalfPanelTilePrepackedFusedBptBodyAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const int32_t (*a_tile)[6][8],
            const float (*sa_tile)[6],
            const int32_t (*bias_tile)[6],
            const float (*ssa_tile)[6],
            const float (*sf_tile)[6],
            float (*half_out)[32],
            bool is_first_group,
            int k_tile_bpt,
            bool append_zero_tail,
            int live_r = FixedR) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(FixedR >= 1 && FixedR <= 6);
            if (panel_len <= 0)
                return;
            auto add_fn = [](__m512 a, __m512 b) __attribute__((always_inline)) -> __m512 {
                if constexpr (SafeAdd)
                    return _mm512_add_ps(a, b);
                else
                    return addOrderedAVX512(a, b);
            };
            bool tot_init = !is_first_group;
            for (int bi0 = 0; bi0 < panel_len; bi0 += k_tile_bpt)
            {
                const int bi_end = std::min(bi0 + k_tile_bpt, panel_len);
                __m512 fp0[FixedR], fp1[FixedR];
#pragma GCC unroll 6
                for (int r = 0; r < FixedR; ++r)
                {
                    fp0[r] = _mm512_setzero_ps();
                    fp1[r] = _mm512_setzero_ps();
                }

                for (int bi = bi0; bi < bi_end; ++bi)
                {
                    const auto &blk = half_panel[bi];
                    __m512i d0[FixedR], d1[FixedR];
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        if constexpr (HasBias)
                        {
                            const __m512i init = _mm512_set1_epi32(bias_tile[bi][r]);
                            d0[r] = init;
                            d1[r] = init;
                        }
                        else
                        {
                            d0[r] = _mm512_setzero_si512();
                            d1[r] = _mm512_setzero_si512();
                        }
                    }
#pragma GCC unroll 8
                    for (int g = 0; g < 8; ++g)
                    {
                        const __m512i w0 = _mm512_load_si512(blk.q[g][0]);
                        const __m512i w1 = _mm512_load_si512(blk.q[g][1]);
#pragma GCC unroll 6
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m512i x = _mm512_set1_epi32(a_tile[bi][r][g]);
                            d0[r] = _mm512_dpbusd_epi32(d0[r], w0, x);
                            d1[r] = _mm512_dpbusd_epi32(d1[r], w1, x);
                        }
                    }
                    const __m512 s0 = _mm512_load_ps(blk.scale[0]);
                    const __m512 s1 = _mm512_load_ps(blk.scale[1]);
                    if constexpr (!ExactMultiScaleFP && Policy == CPUProjectionNumericalPolicy::BackendNative)
                    {
#pragma GCC unroll 6
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m512 va = _mm512_set1_ps(sa_tile[bi][r]);
                            fp0[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0[r]), _mm512_mul_ps(va, s0), fp0[r]);
                            fp1[r] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1[r]), _mm512_mul_ps(va, s1), fp1[r]);
                        }
                        if constexpr (HasMin)
                        {
                            const __m512 m0 = _mm512_load_ps(blk.min[0]);
                            const __m512 m1 = _mm512_load_ps(blk.min[1]);
#pragma GCC unroll 6
                            for (int r = 0; r < FixedR; ++r)
                            {
                                const __m512 vssa = _mm512_set1_ps(ssa_tile[bi][r]);
                                fp0[r] = _mm512_fmadd_ps(vssa, m0, fp0[r]);
                                fp1[r] = _mm512_fmadd_ps(vssa, m1, fp1[r]);
                            }
                        }
                    }
                    else
                    {
                        [[maybe_unused]] __m512 m0{}, m1{};
                        if constexpr (HasMin && !ExactMultiScaleFP)
                        {
                            m0 = _mm512_load_ps(blk.min[0]);
                            m1 = _mm512_load_ps(blk.min[1]);
                        }
#pragma GCC unroll 6
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m512 va = _mm512_set1_ps(sa_tile[bi][r]);
                            const __m512 df0 = _mm512_cvtepi32_ps(d0[r]);
                            const __m512 df1 = _mm512_cvtepi32_ps(d1[r]);
                            if constexpr (ExactMultiScaleFP)
                            {
                                __m512 c0v = _mm512_mul_ps(_mm512_mul_ps(va, s0), df0);
                                __m512 c1v = _mm512_mul_ps(_mm512_mul_ps(va, s1), df1);
                                if constexpr (HasMin)
                                {
                                    const __m512 sum_f = _mm512_set1_ps(sf_tile[bi][r]);
                                    c0v = add_fn(c0v, _mm512_mul_ps(_mm512_mul_ps(va, _mm512_load_ps(blk.min[0])), sum_f));
                                    c1v = add_fn(c1v, _mm512_mul_ps(_mm512_mul_ps(va, _mm512_load_ps(blk.min[1])), sum_f));
                                }
                                fp0[r] = add_fn(fp0[r], c0v);
                                fp1[r] = add_fn(fp1[r], c1v);
                            }
                            else
                            {
                                __m512 c0v = _mm512_mul_ps(_mm512_mul_ps(va, s0), df0);
                                __m512 c1v = _mm512_mul_ps(_mm512_mul_ps(va, s1), df1);
                                if constexpr (HasMin)
                                {
                                    const __m512 sum_f = _mm512_set1_ps(sf_tile[bi][r]);
                                    c0v = add_fn(c0v, _mm512_mul_ps(_mm512_mul_ps(va, m0), sum_f));
                                    c1v = add_fn(c1v, _mm512_mul_ps(_mm512_mul_ps(va, m1), sum_f));
                                }
                                fp0[r] = add_fn(fp0[r], c0v);
                                fp1[r] = add_fn(fp1[r], c1v);
                            }
                        }
                    }
                }

                const bool do_zero_tail = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert) &&
                    append_zero_tail && (bi_end >= panel_len);
                const __m512 z0 = _mm512_setzero_ps();
                if (!tot_init)
                {
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        if (!SafeAdd && r >= live_r)
                            continue;
                        __m512 o0 = fp0[r];
                        __m512 o1 = fp1[r];
                        if (do_zero_tail)
                        {
                            o0 = add_fn(o0, z0);
                            o1 = add_fn(o1, z0);
                        }
                        _mm512_store_ps(half_out[r] + 0, o0);
                        _mm512_store_ps(half_out[r] + 16, o1);
                    }
                    tot_init = true;
                }
                else
                {
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        if (!SafeAdd && r >= live_r)
                            continue;
                        __m512 o0 = add_fn(_mm512_load_ps(half_out[r] + 0), fp0[r]);
                        __m512 o1 = add_fn(_mm512_load_ps(half_out[r] + 16), fp1[r]);
                        if (do_zero_tail)
                        {
                            o0 = add_fn(o0, z0);
                            o1 = add_fn(o1, z0);
                        }
                        _mm512_store_ps(half_out[r] + 0, o0);
                        _mm512_store_ps(half_out[r] + 16, o1);
                    }
                }
            }
            (void)live_r;
            (void)bias_tile;
            (void)ssa_tile;
            (void)sf_tile;
        }

        template <CPUProjectionNumericalPolicy Policy, bool HasBias, bool HasMin,
                  bool ExactMultiScaleFP, typename HalfBlock>
        inline void consumeSingleScaleHalfPanelTilePrepackedFusedBptAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const int32_t (*a_tile)[6][8],
            const float (*sa_tile)[6],
            const int32_t (*bias_tile)[6],
            const float (*ssa_tile)[6],
            const float (*sf_tile)[6],
            float (*half_out)[32],
            bool is_first_group,
            int k_tile_bpt,
            bool append_zero_tail,
            bool panel_scales_safe,
            int lr,
            bool tile_inputs_preverified = false) noexcept
        {
            const bool safe_add = tile_inputs_preverified ||
                (panel_scales_safe &&
                 areSingleTileInputsSafeAVX512<HasMin>(panel_len, lr, sa_tile, sf_tile, half_out, !is_first_group));
            if (__builtin_expect(safe_add, 1))
            {
                switch (lr)
                {
                case 6: consumeSingleScaleHalfPanelTilePrepackedFusedBptBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 6>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                case 5: consumeSingleScaleHalfPanelTilePrepackedFusedBptBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 5>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                case 4: consumeSingleScaleHalfPanelTilePrepackedFusedBptBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 4>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                case 3: consumeSingleScaleHalfPanelTilePrepackedFusedBptBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 3>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                case 2: consumeSingleScaleHalfPanelTilePrepackedFusedBptBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 2>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                default: consumeSingleScaleHalfPanelTilePrepackedFusedBptBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, true, 1>(half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                }
            }
            else
            {
                consumeSingleScaleHalfPanelTilePrepackedFusedBptBodyAVX512<Policy, HasBias, HasMin, ExactMultiScaleFP, false, 6>(
                    half_panel, panel_len, a_tile, sa_tile, bias_tile, ssa_tile, sf_tile,
                    half_out, is_first_group, k_tile_bpt, append_zero_tail, lr);
            }
        }

        struct alignas(64) AlignedHalfRowAVX512
        {
            float v[32];
        };

        template <PanelCodebookKind Kind>
        __attribute__((noinline)) void runSingleScaleHalfBandEngineAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkCols],
            float *dst_band,
            size_t dst_ldc,
            const float *bias_chunk,
            int chunk,
            int kb_range_start,
            int k_blocks,
            int k_tiles,
            int bpt,
            int cols_in_chunk,
            const float *const *scale_ptrs,
            const int16_t *const *q5_sum_ptrs,
            const float *const *ssa_ptrs,
            const float *const *sf_ptrs,
            bool use_nt_store,
            const PrepackedAVX512InputView *prepacked_a = nullptr) noexcept
        {
            constexpr int Center =
                (Kind == PanelCodebookKind::Q4_0)      ? 8   :
                (Kind == PanelCodebookKind::Q2_0 ||
                 Kind == PanelCodebookKind::IQ1_S)     ? 1   :
                (Kind == PanelCodebookKind::Q5_0)      ? 16  :
                (Kind == PanelCodebookKind::Q8_Direct ||
                 Kind == PanelCodebookKind::IQ4_XS   ||
                 Kind == PanelCodebookKind::IQ4_NL   ||
                 Kind == PanelCodebookKind::MXFP4    ||
                 Kind == PanelCodebookKind::IQ3_S    ||
                 Kind == PanelCodebookKind::IQ3_XXS  ||
                 Kind == PanelCodebookKind::IQ2_XXS)   ? 128 : 0;
            constexpr bool HasMin =
                (Kind == PanelCodebookKind::Q4_K ||
                 Kind == PanelCodebookKind::Q5_K ||
                 Kind == PanelCodebookKind::Q4_1 ||
                 Kind == PanelCodebookKind::Q5_1 ||
                 Kind == PanelCodebookKind::IQ1_S);
            constexpr bool ExactMultiScaleFP =
                (Kind == PanelCodebookKind::IQ3_XXS ||
                 Kind == PanelCodebookKind::IQ2_XXS ||
                 Kind == PanelCodebookKind::IQ1_S);
            constexpr bool UseQ5Sum = (Kind == PanelCodebookKind::Q5_0);
            using HalfBlock = std::conditional_t<
                HasMin,
                SingleScaleMinHalfPanelBlockAVX512,
                SingleScaleNoMinHalfPanelBlockAVX512>;

            const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
            const bool need_ssa = HasMin && !ExactMultiScaleFP && !ordered;
            const bool need_sf = HasMin && (ExactMultiScaleFP || ordered);
            const int kb_range_end = kb_range_start + k_blocks;
            const bool use_prepacked =
                (prepacked_a != nullptr &&
                 prepacked_a->a_q8 != nullptr &&
                 prepacked_a->sa != nullptr &&
                 prepacked_a->total_rows >= strip_rows &&
                 prepacked_a->k_blocks >= kb_range_end &&
                 (Center == 0 || (prepacked_a->ss_center == Center && prepacked_a->bias0 != nullptr && prepacked_a->packed_q5_sum == UseQ5Sum)) &&
                 (!need_ssa || prepacked_a->ssa != nullptr) &&
                 (!need_sf || prepacked_a->sf != nullptr));

            const auto &cache = avx512_cache_plan::detectedCacheSizesAVX512();
            const bool smt_contended = avx512_cache_plan::isAVX512SmtContended();
            const auto plan = avx512_cache_plan::computeAVX512CacheTilingPlan(
                cache, k_blocks, /*is_dual_scale=*/false, /*is_extra_panel_block=*/false,
                smt_contended);
            const auto stream_pf = avx512_cache_plan::computePanelStreamPrefetchAVX512(cache, smt_contended);
            const int slice_depth = (use_prepacked && cache.l1d_bytes >= size_t{48u * 1024u})
                ? std::min(kMaxPanelDepth, std::max(16, plan.k_slice_depth))
                : std::clamp(plan.k_slice_depth, 8, kMaxPanelDepth);
            // Size outer_band to active K-slice L2 working set so large-K matrices (e.g. K=12288)
            // decode and unpack each weight block 1.0x across all rows up to 512 instead of 10+ times.
            const size_t eff_l2 = std::max<size_t>(size_t{256u * 1024u}, cache.l2_bytes);
            const size_t per_row_slice_bytes = static_cast<size_t>(slice_depth) * 40u + 32u * sizeof(float);
            const int slice_l2_band = (static_cast<int>((eff_l2 / 2u) / per_row_slice_bytes) / 6) * 6;
            const int outer_band = std::clamp(slice_l2_band, std::max(12, plan.outer_band_rows), 516);
            const int num_halves = (cols_in_chunk > 32) ? 2 : 1;
            const size_t col_offset = static_cast<size_t>(chunk) * 64u;

            const float *const *eff_scale_ptrs = scale_ptrs;
            const float *const *eff_ssa_ptrs = ssa_ptrs;
            const float *const *eff_sf_ptrs = sf_ptrs;
            const int16_t *const *eff_q5_ptrs = q5_sum_ptrs;
            if (!use_prepacked)
            {
                if (!eff_scale_ptrs)
                {
                    thread_local std::vector<float> fallback_scales;
                    thread_local std::vector<const float *> fallback_scale_ptrs;
                    const size_t total_row_kb = static_cast<size_t>(kb_range_end);
                    const size_t need = static_cast<size_t>(strip_rows) * total_row_kb;
                    if (fallback_scales.size() < need)
                        fallback_scales.resize(need);
                    if (fallback_scale_ptrs.size() < static_cast<size_t>(strip_rows))
                        fallback_scale_ptrs.resize(static_cast<size_t>(strip_rows));
                    for (int r = 0; r < strip_rows; ++r)
                    {
                        float *dst = fallback_scales.data() + static_cast<size_t>(r) * total_row_kb;
                        const Q8_1Block *src = row_ptrs[r];
                        for (int kb = kb_range_start; kb < kb_range_end; ++kb)
                            dst[kb] = nativeQuantisedFP16ScaleToFP32(src[kb].d);
                        fallback_scale_ptrs[static_cast<size_t>(r)] = dst;
                    }
                    eff_scale_ptrs = fallback_scale_ptrs.data();
                }

                if constexpr (HasMin && !ExactMultiScaleFP)
                {
                    if (!ordered && !eff_ssa_ptrs)
                    {
                        thread_local std::vector<float> fallback_ssa;
                        thread_local std::vector<const float *> fallback_ssa_ptrs;
                        const size_t total_row_kb = static_cast<size_t>(kb_range_end);
                        const size_t need = static_cast<size_t>(strip_rows) * total_row_kb;
                        if (fallback_ssa.size() < need)
                            fallback_ssa.resize(need);
                        if (fallback_ssa_ptrs.size() < static_cast<size_t>(strip_rows))
                            fallback_ssa_ptrs.resize(static_cast<size_t>(strip_rows));
                        for (int r = 0; r < strip_rows; ++r)
                        {
                            float *dst = fallback_ssa.data() + static_cast<size_t>(r) * total_row_kb;
                            const Q8_1Block *src = row_ptrs[r];
                            const float *sp_r = eff_scale_ptrs[r];
                            for (int kb = kb_range_start; kb < kb_range_end; ++kb)
                                dst[kb] = static_cast<float>(static_cast<int>(src[kb].sum_qs)) * sp_r[kb];
                            fallback_ssa_ptrs[static_cast<size_t>(r)] = dst;
                        }
                        eff_ssa_ptrs = fallback_ssa_ptrs.data();
                    }
                }

                if constexpr (HasMin)
                {
                    if ((ExactMultiScaleFP || ordered) && !eff_sf_ptrs)
                    {
                        thread_local std::vector<float> fallback_sf;
                        thread_local std::vector<const float *> fallback_sf_ptrs;
                        const size_t total_row_kb = static_cast<size_t>(kb_range_end);
                        const size_t need = static_cast<size_t>(strip_rows) * total_row_kb;
                        if (fallback_sf.size() < need)
                            fallback_sf.resize(need);
                        if (fallback_sf_ptrs.size() < static_cast<size_t>(strip_rows))
                            fallback_sf_ptrs.resize(static_cast<size_t>(strip_rows));
                        for (int r = 0; r < strip_rows; ++r)
                        {
                            float *dst = fallback_sf.data() + static_cast<size_t>(r) * total_row_kb;
                            const Q8_1Block *src = row_ptrs[r];
                            for (int kb = kb_range_start; kb < kb_range_end; ++kb)
                                dst[kb] = static_cast<float>(static_cast<int>(src[kb].sum_qs));
                            fallback_sf_ptrs[static_cast<size_t>(r)] = dst;
                        }
                        eff_sf_ptrs = fallback_sf_ptrs.data();
                    }
                }

                if constexpr (UseQ5Sum)
                {
                    if (!eff_q5_ptrs)
                    {
                        thread_local std::vector<int16_t> fallback_q5_sums;
                        thread_local std::vector<const int16_t *> fallback_q5_ptrs;
                        const size_t total_row_kb = static_cast<size_t>(kb_range_end);
                        const size_t need = static_cast<size_t>(strip_rows) * total_row_kb;
                        if (fallback_q5_sums.size() < need)
                            fallback_q5_sums.resize(need);
                        if (fallback_q5_ptrs.size() < static_cast<size_t>(strip_rows))
                            fallback_q5_ptrs.resize(static_cast<size_t>(strip_rows));
                        for (int r = 0; r < strip_rows; ++r)
                        {
                            int16_t *dst = fallback_q5_sums.data() + static_cast<size_t>(r) * total_row_kb;
                            const Q8_1Block *src = row_ptrs[r];
                            for (int kb = kb_range_start; kb < kb_range_end; ++kb)
                                dst[kb] = static_cast<int16_t>(q5::sumQ8(src[kb].qs));
                            fallback_q5_ptrs[static_cast<size_t>(r)] = dst;
                        }
                        eff_q5_ptrs = fallback_q5_ptrs.data();
                    }
                }
            }

            alignas(64) HalfBlock panel_h[kMaxPanelDepth];
            thread_local std::vector<AlignedHalfRowAVX512> half_out_vec;
            thread_local std::vector<AlignedHalfRowAVX512> half_part_vec;
            const int alloc_rows = std::min(strip_rows, outer_band);
            const int alloc_rows_pad = use_prepacked ? (((alloc_rows + 5) / 6) * 6) : alloc_rows;
            if (half_out_vec.size() < static_cast<size_t>(alloc_rows_pad))
                half_out_vec.resize(static_cast<size_t>(alloc_rows_pad));
            auto *const half_out = reinterpret_cast<float (*)[32]>(half_out_vec.data());

            const int parts = std::max(1, k_tiles);
            const bool can_fuse_small_bpt = (k_tiles > 1 && bpt > 0 && bpt < slice_depth && k_blocks > 0);

            for (int r0 = 0; r0 < strip_rows; r0 += outer_band)
            {
                const int br = std::min(outer_band, strip_rows - r0);
                const Q8_1Block *const *band_rows_ptr = row_ptrs ? (row_ptrs + r0) : nullptr;
                const float *const *band_scales_ptr = eff_scale_ptrs ? (eff_scale_ptrs + r0) : nullptr;
                const int16_t *const *band_q5_ptr = eff_q5_ptrs ? (eff_q5_ptrs + r0) : nullptr;
                const float *const *band_ssa_ptr = eff_ssa_ptrs ? (eff_ssa_ptrs + r0) : nullptr;
                const float *const *band_sf_ptr = eff_sf_ptrs ? (eff_sf_ptrs + r0) : nullptr;
                float *const band_dst = dst_band ? (dst_band + static_cast<size_t>(r0) * dst_ldc) : nullptr;
                float (*const band_out)[kPanelChunkCols] = out_buf ? (out_buf + r0) : nullptr;
                const int br_tiles = (br + 5) / 6;

                for (int zh = 0; zh < num_halves; ++zh)
                {
                    const bool k_count_safe = (k_blocks <= 65536);
                    const bool needs_panel_safe_check = ExactMultiScaleFP || ordered || (k_tiles > 1);
                    auto consume_slice = [&](int len, int kb_begin_local, float (*dst_h)[32], PanelAccumMode mode, bool &accum_panels_safe) {
                        if (use_prepacked)
                        {
                            const bool panel_safe = !needs_panel_safe_check ||
                                areSinglePanelScalesSafeAVX512<HasMin>(panel_h, len);
                            if (mode == PanelAccumMode::Write)
                                accum_panels_safe = k_count_safe && panel_safe;
                            else
                                accum_panels_safe = accum_panels_safe && panel_safe;
                            const uint8_t *const tile_safe_arr = prepacked_a->tile_inputs_safe;
                            const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
                            for (int t = 0; t < br_tiles; ++t)
                            {
                                const int gt = (r0 / 6) + t + prepacked_a->row_tile_offset;
                                const size_t blk_off = static_cast<size_t>(gt) * pk_stride + static_cast<size_t>(kb_begin_local);
                                const auto *a_t = reinterpret_cast<const int32_t (*)[6][8]>(prepacked_a->a_q8 + blk_off * 48u);
                                const auto *sa_t = reinterpret_cast<const float (*)[6]>(prepacked_a->sa + blk_off * 6u);
                                const auto *b_t = (Center != 0)
                                    ? reinterpret_cast<const int32_t (*)[6]>(prepacked_a->bias0 + blk_off * 6u)
                                    : nullptr;
                                const auto *ssa_t = need_ssa
                                    ? reinterpret_cast<const float (*)[6]>(prepacked_a->ssa + blk_off * 6u)
                                    : nullptr;
                                const auto *sf_t = need_sf
                                    ? reinterpret_cast<const float (*)[6]>(prepacked_a->sf + blk_off * 6u)
                                    : nullptr;
                                const int lr = std::min(6, br - t * 6);
                                const bool tile_preverified = accum_panels_safe && tile_safe_arr != nullptr && (tile_safe_arr[gt] != 0u);
                                if (ordered)
                                {
                                    consumeSingleScaleHalfPanelTilePrepackedAVX512<
                                        CPUProjectionNumericalPolicy::GPUAlignedExpert, (Center != 0), HasMin, ExactMultiScaleFP>(
                                        panel_h, len, a_t, sa_t, b_t, ssa_t, sf_t, dst_h + t * 6, mode, panel_safe, lr, tile_preverified);
                                }
                                else
                                {
                                    consumeSingleScaleHalfPanelTilePrepackedAVX512<
                                        CPUProjectionNumericalPolicy::BackendNative, (Center != 0), HasMin, ExactMultiScaleFP>(
                                        panel_h, len, a_t, sa_t, b_t, ssa_t, sf_t, dst_h + t * 6, mode, panel_safe, lr, tile_preverified);
                                }
                            }
                            return;
                        }
                        if (ordered)
                        {
                            consumeSingleScaleHalfPanelRowsAVX512<
                                CPUProjectionNumericalPolicy::GPUAlignedExpert, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                                panel_h, len, band_rows_ptr, band_scales_ptr, band_q5_ptr, band_ssa_ptr, band_sf_ptr,
                                br, kb_begin_local, dst_h, mode);
                        }
                        else
                        {
                            consumeSingleScaleHalfPanelRowsAVX512<
                                CPUProjectionNumericalPolicy::BackendNative, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                                panel_h, len, band_rows_ptr, band_scales_ptr, band_q5_ptr, band_ssa_ptr, band_sf_ptr,
                                br, kb_begin_local, dst_h, mode);
                        }
                    };

                    if (can_fuse_small_bpt)
                    {
                        const int fused_kb_end = std::min(kb_range_end, kb_range_start + parts * bpt);
                        const int active_parts = (fused_kb_end - kb_range_start + bpt - 1) / bpt;
                        const bool has_empty_tail = (active_parts < parts);
                        const int group_blocks = std::max(bpt, (slice_depth / bpt) * bpt);
                        bool all_panels_safe = k_count_safe;
                        for (int kb = kb_range_start; kb < fused_kb_end; kb += group_blocks)
                        {
                            const int end = std::min(kb + group_blocks, fused_kb_end);
                            const bool is_first = (kb == kb_range_start);
                            const bool append_z = has_empty_tail && (end >= fused_kb_end);
                            packSingleScaleHalfPanelAVX512<Kind>(packed, chunk, zh, kb, end, stream_pf.l1_blocks, panel_h, stream_pf.l2_blocks);
                            if (use_prepacked)
                            {
                                const bool panel_safe = areSinglePanelScalesSafeAVX512<HasMin>(panel_h, end - kb);
                                all_panels_safe = all_panels_safe && panel_safe;
                                const uint8_t *const tile_safe_arr = prepacked_a->tile_inputs_safe;
                                const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
                                for (int t = 0; t < br_tiles; ++t)
                                {
                                    const int gt = (r0 / 6) + t + prepacked_a->row_tile_offset;
                                    const size_t blk_off = static_cast<size_t>(gt) * pk_stride + static_cast<size_t>(kb);
                                    const auto *a_t = reinterpret_cast<const int32_t (*)[6][8]>(prepacked_a->a_q8 + blk_off * 48u);
                                    const auto *sa_t = reinterpret_cast<const float (*)[6]>(prepacked_a->sa + blk_off * 6u);
                                    const auto *b_t = (Center != 0)
                                        ? reinterpret_cast<const int32_t (*)[6]>(prepacked_a->bias0 + blk_off * 6u)
                                        : nullptr;
                                    const auto *ssa_t = need_ssa
                                        ? reinterpret_cast<const float (*)[6]>(prepacked_a->ssa + blk_off * 6u)
                                        : nullptr;
                                    const auto *sf_t = need_sf
                                        ? reinterpret_cast<const float (*)[6]>(prepacked_a->sf + blk_off * 6u)
                                        : nullptr;
                                    const int lr = std::min(6, br - t * 6);
                                    const bool tile_preverified = all_panels_safe && tile_safe_arr != nullptr && (tile_safe_arr[gt] != 0u);
                                    if (ordered)
                                    {
                                        consumeSingleScaleHalfPanelTilePrepackedFusedBptAVX512<
                                            CPUProjectionNumericalPolicy::GPUAlignedExpert, (Center != 0), HasMin, ExactMultiScaleFP>(
                                            panel_h, end - kb, a_t, sa_t, b_t, ssa_t, sf_t,
                                            half_out + t * 6, is_first, bpt, append_z, panel_safe, lr, tile_preverified);
                                    }
                                    else
                                    {
                                        consumeSingleScaleHalfPanelTilePrepackedFusedBptAVX512<
                                            CPUProjectionNumericalPolicy::BackendNative, (Center != 0), HasMin, ExactMultiScaleFP>(
                                            panel_h, end - kb, a_t, sa_t, b_t, ssa_t, sf_t,
                                            half_out + t * 6, is_first, bpt, append_z, panel_safe, lr, tile_preverified);
                                    }
                                }
                            }
                            else if (ordered)
                            {
                                consumeSingleScaleHalfPanelRowsFusedBptAVX512<
                                    CPUProjectionNumericalPolicy::GPUAlignedExpert, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                                    panel_h, end - kb, band_rows_ptr, band_scales_ptr, band_q5_ptr, band_ssa_ptr, band_sf_ptr,
                                    br, kb, half_out, is_first, bpt, append_z);
                            }
                            else
                            {
                                consumeSingleScaleHalfPanelRowsFusedBptAVX512<
                                    CPUProjectionNumericalPolicy::BackendNative, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                                    panel_h, end - kb, band_rows_ptr, band_scales_ptr, band_q5_ptr, band_ssa_ptr, band_sf_ptr,
                                    br, kb, half_out, is_first, bpt, append_z);
                            }
                        }
                        publishHalfBandAVX512(
                            half_out, br, zh, band_out, band_dst, dst_ldc, bias_chunk,
                            col_offset, cols_in_chunk, use_nt_store);
                        continue;
                    }

                    bool half_out_panels_safe = k_count_safe;
                    for (int kt = 0; kt < parts; ++kt)
                    {
                        const int kb_start = (k_tiles <= 1) ? kb_range_start : std::min(kb_range_start + kt * bpt, kb_range_end);
                        const int kb_end = (k_tiles <= 1) ? kb_range_end : std::min(kb_start + bpt, kb_range_end);
                        if (kb_start >= kb_end)
                        {
                            if (kt == 0)
                            {
                                for (int r = 0; r < br; ++r)
                                    std::memset(half_out[r], 0, 32u * sizeof(float));
                                half_out_panels_safe = k_count_safe;
                                break;
                            }
                            if (ordered)
                            {
                                const __m512 z = _mm512_setzero_ps();
                                for (int r = 0; r < br; ++r)
                                {
                                    _mm512_store_ps(half_out[r] + 0, addOrderedAVX512(_mm512_load_ps(half_out[r] + 0), z));
                                    _mm512_store_ps(half_out[r] + 16, addOrderedAVX512(_mm512_load_ps(half_out[r] + 16), z));
                                }
                            }
                            break;
                        }
                        const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= slice_depth);
                        if (kt == 0 || can_fold_direct)
                        {
                            for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                            {
                                const int end = std::min(kb + slice_depth, kb_end);
                                packSingleScaleHalfPanelAVX512<Kind>(packed, chunk, zh, kb, end, stream_pf.l1_blocks, panel_h, stream_pf.l2_blocks);
                                const PanelAccumMode mode = can_fold_direct
                                    ? PanelAccumMode::FoldOrdered
                                    : ((kb > kb_start) ? PanelAccumMode::Accumulate : PanelAccumMode::Write);
                                consume_slice(end - kb, kb, half_out, mode, half_out_panels_safe);
                            }
                        }
                        else
                        {
                            const int br_pad = use_prepacked ? (br_tiles * 6) : br;
                            if (half_part_vec.size() < static_cast<size_t>(br_pad))
                                half_part_vec.resize(static_cast<size_t>(br_pad));
                            auto *const half_part = reinterpret_cast<float (*)[32]>(half_part_vec.data());
                            bool half_part_panels_safe = k_count_safe;
                            for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                            {
                                const int end = std::min(kb + slice_depth, kb_end);
                                packSingleScaleHalfPanelAVX512<Kind>(packed, chunk, zh, kb, end, stream_pf.l1_blocks, panel_h, stream_pf.l2_blocks);
                                consume_slice(end - kb, kb, half_part,
                                              (kb > kb_start) ? PanelAccumMode::Accumulate : PanelAccumMode::Write,
                                              half_part_panels_safe);
                            }
                            half_out_panels_safe = half_out_panels_safe && half_part_panels_safe;
                            for (int r = 0; r < br; ++r)
                            {
                                const __m512 a0 = _mm512_load_ps(half_out[r] + 0);
                                const __m512 b0 = _mm512_load_ps(half_part[r] + 0);
                                const __m512 a1 = _mm512_load_ps(half_out[r] + 16);
                                const __m512 b1 = _mm512_load_ps(half_part[r] + 16);
                                _mm512_store_ps(half_out[r] + 0, addOrderedAVX512(a0, b0));
                                _mm512_store_ps(half_out[r] + 16, addOrderedAVX512(a1, b1));
                            }
                        }
                    }

                    publishHalfBandAVX512(
                        half_out, br, zh, band_out, band_dst, dst_ldc, bias_chunk,
                        col_offset, cols_in_chunk, use_nt_store);
                }
            }
        }

        // =====================================================================
        // Family B: Dual-Scale 32-Column Half-Panel (4-row x 2-ZMM = 27 ZMMs, ZERO spills!)
        // =====================================================================

        enum class DualScaleExtraKind : uint8_t
        {
            None = 0,
            Q2KEmin,
            IQ1MSigns,
        };

        /** @brief 1280 B/blk 1-half panel for Q6_K, Q3_K, IQ2_S, IQ2_XS. */
        struct alignas(64) DualScaleHalfPanelBlockAVX512
        {
            alignas(64) uint8_t q[8][2][64];     ///< [group 0..7][zl 0..1][64 unsigned bytes]
            alignas(64) float scale_low[2][16];  ///< [zl 0..1][16 FP32 scales for groups 0..3]
            alignas(64) float scale_high[2][16]; ///< [zl 0..1][16 FP32 scales for groups 4..7]
        };

        /** @brief 1536 B/blk 1-half panel with emin payloads for Q2_K. */
        struct alignas(64) DualScaleQ2KHalfPanelBlockAVX512
        {
            alignas(64) uint8_t q[8][2][64];
            alignas(64) float scale_low[2][16];
            alignas(64) float scale_high[2][16];
            alignas(64) float emin_low[2][16];
            alignas(64) float emin_high[2][16];
        };

        /** @brief 1344 B/blk 1-half panel with precomputed `__mmask16` sign masks for IQ1_M. */
        struct alignas(64) DualScaleIQ1MHalfPanelBlockAVX512
        {
            alignas(64) uint8_t q[8][2][64];
            alignas(64) float scale_low[2][16];
            alignas(64) float scale_high[2][16];
            alignas(64) uint16_t iq1m_neg[4][2]; ///< [quarter 0..3][zl 0..1] 16-lane sign mask for -0.125f
        };

        /** @brief Pack one K slice of ONE 32-col half (`zh` in {0,1}) of any Family B codebook. */
#if defined(__AVX512BITALG__)
        template <typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void packIQ2XSDualHalfPanelBitalgAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int zh,
            int kb_begin,
            int kb_end,
            int prefetch_blocks,
            HalfBlock *panel_h,
            int l2_prefetch_blocks = 0) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            using Ops = multi_scale::SIMD<16>;
            using L = coded_metadata::Lanes<Ops>;
            constexpr int CB = 14;
            constexpr auto geom = preparedBlockGeometry(CPUNativeQuantisedEncoding::CompactMultiScale, false, CB, 0);
            const auto geo = packed.geometry();
            const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;
            const int total_chunks = (packed.N + 63) / 64;
            const int z_base = zh * 2;
            const size_t z_off = static_cast<size_t>(z_base * 16) * 4u;
            const size_t z_meta_off = 512u + static_cast<size_t>(z_base) * 16u;

            auto resolve_sb_pf = [&](int target_kb) __attribute__((always_inline)) -> const char * {
                if (target_kb < packed.blocks_per_row)
                    return reinterpret_cast<const char *>(root + geo.blockOffset(0, target_kb));
                if (chunk + 1 < total_chunks)
                {
                    const int nkb = target_kb - packed.blocks_per_row;
                    if (nkb < packed.blocks_per_row)
                        return reinterpret_cast<const char *>(root + geo.rowBytes() + geo.blockOffset(0, nkb));
                }
                return nullptr;
            };

            const __m512i mask_ff = _mm512_set1_epi32(0xFF);
            const __m512i mask_7f = _mm512_set1_epi8(0x7F);
            const __m512i mask_80 = _mm512_set1_epi8(static_cast<char>(0x80u));
            const __m512i hi_mask = _mm512_set1_epi32(0x100);
            const __m512i sign80 = _mm512_set1_epi8(static_cast<char>(-128));
            const __m512i iq2_mag_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
            const __m512i rep_byte0 = _mm512_set4_epi32(0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000);
            const __m512i rep_byte1 = _mm512_set4_epi32(0x0d0d0d0d, 0x09090909, 0x05050505, 0x01010101);
            const __m512i rep_byte2 = _mm512_set4_epi32(0x0e0e0e0e, 0x0a0a0a0a, 0x06060606, 0x02020202);
            const __m512i rep_byte3 = _mm512_set4_epi32(0x0f0f0f0f, 0x0b0b0b0b, 0x07070707, 0x03030303);
            const __m512i sbit_lo = _mm512_set1_epi32(0x08040201);
            const __m512i sbit_hi = _mm512_set1_epi32(static_cast<int>(0x80402010u));
            const __m512i zero = _mm512_setzero_si512();
            const __m512 iq2_scale_lut = _mm512_setr_ps(
                0.125f, 0.375f, 0.625f, 0.875f, 1.125f, 1.375f, 1.625f, 1.875f,
                2.125f, 2.375f, 2.625f, 2.875f, 3.125f, 3.375f, 3.625f, 3.875f);
            const uint32_t *const pack32 = multi_scale::kIQ2XSPack32.data();

            int out_base = 0;
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                const int sb_len = next - k_sb;
                const auto *u = root + geo.blockOffset(0, k_sb);
                const auto *hdr = root + geo.headerOffset(0, k_sb);
                const __m512 d_sb_vec[2] = {
                    std::bit_cast<__m512>(L::half(L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, (z_base + 0) * 16))),
                    std::bit_cast<__m512>(L::half(L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, (z_base + 1) * 16)))
                };

                for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                {
                    if (l2_prefetch_blocks > 0)
                    {
                        if (const char *const pf_l2 = resolve_sb_pf(k_sb + bi + l2_prefetch_blocks))
                        {
                            _mm_prefetch(pf_l2 + z_off, _MM_HINT_T1);
                            _mm_prefetch(pf_l2 + z_off + 64u, _MM_HINT_T1);
                            _mm_prefetch(pf_l2 + 256u + z_off, _MM_HINT_T1);
                            _mm_prefetch(pf_l2 + 256u + z_off + 64u, _MM_HINT_T1);
                            _mm_prefetch(pf_l2 + z_meta_off, _MM_HINT_T1);
                        }
                    }
                    if (const char *const pf_u = resolve_sb_pf(k_sb + bi + prefetch_blocks))
                    {
                        _mm_prefetch(pf_u + z_off, _MM_HINT_T0);
                        _mm_prefetch(pf_u + z_off + 64u, _MM_HINT_T0);
                        _mm_prefetch(pf_u + 256u + z_off, _MM_HINT_T0);
                        _mm_prefetch(pf_u + 256u + z_off + 64u, _MM_HINT_T0);
                        _mm_prefetch(pf_u + z_meta_off, _MM_HINT_T0);
                    }

                    auto &dst = panel_h[out_base + bi];
                    for (int zl = 0; zl < 2; ++zl)
                    {
                        const int col = (z_base + zl) * 16;
                        const __m512 d_sb = d_sb_vec[zl];
                        const __m512i w0 = _mm512_loadu_si512(u + 0 * 256 + col * 4);
                        const __m512i w1_raw = _mm512_loadu_si512(u + 1 * 256 + col * 4);
                        const __m512i w2_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                            reinterpret_cast<const __m128i *>(u + 2 * 256 + col)));
                        auto iq2_idx = [&]<int Q>() __attribute__((always_inline)) -> __m512i {
                            const __m512i lo8 = (Q == 3)
                                ? _mm512_srli_epi32(w0, 24)
                                : _mm512_and_si512(Q == 0 ? w0 : _mm512_srli_epi32(w0, Q * 8), mask_ff);
                            return _mm512_or_si512(lo8, _mm512_and_si512(_mm512_slli_epi32(w1_raw, 8 - Q), hi_mask));
                        };
                        const __m512i p0 = _mm512_i32gather_epi32(iq2_idx.template operator()<0>(), pack32, 4);
                        const __m512i p1 = _mm512_i32gather_epi32(iq2_idx.template operator()<1>(), pack32, 4);
                        const __m512i p2 = _mm512_i32gather_epi32(iq2_idx.template operator()<2>(), pack32, 4);
                        const __m512i p3 = _mm512_i32gather_epi32(iq2_idx.template operator()<3>(), pack32, 4);

                        // Merge [s_Q0..s_Q3] once -> single vpopcntb + 3-op vpdpbusd scale code0.
                        const __m512i signs_raw = _mm512_or_si512(_mm512_srli_epi32(w1_raw, 8), _mm512_slli_epi32(w2_raw, 24));
                        const __m512i low7 = _mm512_and_si512(signs_raw, mask_7f);
                        const __m512i signs = _mm512_ternarylogic_epi32(
                            low7, _mm512_slli_epi16(_mm512_popcnt_epi8(low7), 7), mask_80, 0xF8);
                        const __m512i code0 = _mm512_dpbusd_epi32(
                            zero, _mm512_srli_epi16(_mm512_and_si512(signs_raw, mask_80), 7), sbit_lo);
                        _mm512_store_ps(dst.scale_low[zl], multi_scale::avx512_compact::stagedAVX512(
                            _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code0, iq2_scale_lut))));
                        _mm512_store_ps(dst.scale_high[zl], multi_scale::avx512_compact::stagedAVX512(
                            _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(_mm512_srli_epi32(w1_raw, 4), iq2_scale_lut))));

                        auto store_iq2 = [&](int q, __m512i p, __m512i sr) __attribute__((always_inline)) {
                            const __m512i raw_lo = _mm512_shuffle_epi8(iq2_mag_lut, p);
                            const __m512i raw_hi = _mm512_shuffle_epi8(iq2_mag_lut, _mm512_srli_epi16(p, 4));
                            _mm512_store_si512(dst.q[2 * q][zl], _mm512_xor_si512(
                                _mm512_mask_sub_epi8(raw_lo, _mm512_test_epi8_mask(sr, sbit_lo), zero, raw_lo), sign80));
                            _mm512_store_si512(dst.q[2 * q + 1][zl], _mm512_xor_si512(
                                _mm512_mask_sub_epi8(raw_hi, _mm512_test_epi8_mask(sr, sbit_hi), zero, raw_hi), sign80));
                        };
                        store_iq2(0, p0, _mm512_shuffle_epi8(signs, rep_byte0));
                        store_iq2(1, p1, _mm512_shuffle_epi8(signs, rep_byte1));
                        store_iq2(2, p2, _mm512_shuffle_epi8(signs, rep_byte2));
                        store_iq2(3, p3, _mm512_shuffle_epi8(signs, rep_byte3));
                    }
                }
                out_base += sb_len;
                k_sb = next;
            }
        }
#endif // __AVX512BITALG__

        template <PanelCodebookKind Kind, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void packDualScaleHalfPanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int zh,
            int kb_begin,
            int kb_end,
            int prefetch_blocks,
            HalfBlock *panel_h,
            int l2_prefetch_blocks = 0) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
#if defined(__AVX512BITALG__)
            if constexpr (Kind == PanelCodebookKind::IQ2_XS)
            {
                if (multi_scale::cpuSupportsAVX512VBMIBitalg())
                {
                    packIQ2XSDualHalfPanelBitalgAVX512(packed, chunk, zh, kb_begin, kb_end, prefetch_blocks, panel_h, l2_prefetch_blocks);
                    return;
                }
            }
#endif
            const int z_base = zh * 2;
            const int total_chunks = (packed.N + 63) / 64;
            if constexpr (Kind == PanelCodebookKind::Q6_K)
            {
                const auto geometry = packed.geometry();
                const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
                const size_t z_off = static_cast<size_t>(z_base) * 64u;
                auto resolve_q6_pf = [&](int target_kb) __attribute__((always_inline)) -> const char * {
                    if (target_kb < packed.blocks_per_row)
                        return reinterpret_cast<const char *>(data + geometry.blockOffset(0, target_kb));
                    if (chunk + 1 < total_chunks)
                    {
                        const int nkb = target_kb - packed.blocks_per_row;
                        if (nkb < packed.blocks_per_row)
                            return reinterpret_cast<const char *>(packed.interleavedBase() + geometry.blockOffset(chunk + 1, nkb));
                    }
                    return nullptr;
                };
                const __m512i nibble_mask = _mm512_set1_epi8(0x0F);
                const __m512i v10 = _mm512_set1_epi8(0x10);
                const __m512i v20 = _mm512_set1_epi8(0x20);
                int out_base = 0;
                for (int first = kb_begin; first < kb_end;)
                {
                    const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                    const int sb_len = last - first;
                    const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
                    const __m512 base_f32[2] = {
                        _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(bases + (z_base + 0) * 16))),
                        _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(bases + (z_base + 1) * 16)))
                    };
                    const auto *unit = data + geometry.blockOffset(0, first);
                    for (int bi = 0; bi < sb_len; ++bi, unit += geometry.block_stride)
                    {
                        if (l2_prefetch_blocks > 0)
                        {
                            if (const char *const pf_l2 = resolve_q6_pf(first + bi + l2_prefetch_blocks))
                            {
                                _mm_prefetch(pf_l2 + 0 * 256u + z_off, _MM_HINT_T1);
                                _mm_prefetch(pf_l2 + 1 * 256u + z_off, _MM_HINT_T1);
                                _mm_prefetch(pf_l2 + 2 * 256u + z_off, _MM_HINT_T1);
                                _mm_prefetch(pf_l2 + 3 * 256u + z_off, _MM_HINT_T1);
                                _mm_prefetch(pf_l2 + 1024u + static_cast<size_t>(z_base) * 16u, _MM_HINT_T1);
                                _mm_prefetch(pf_l2 + 1536u + static_cast<size_t>(z_base) * 32u, _MM_HINT_T1);
                            }
                        }
                        if (const char *const pf_u = resolve_q6_pf(first + bi + prefetch_blocks))
                        {
                            _mm_prefetch(pf_u + 0 * 256u + z_off, _MM_HINT_T0);
                            _mm_prefetch(pf_u + 1 * 256u + z_off, _MM_HINT_T0);
                            _mm_prefetch(pf_u + 2 * 256u + z_off, _MM_HINT_T0);
                            _mm_prefetch(pf_u + 3 * 256u + z_off, _MM_HINT_T0);
                            _mm_prefetch(pf_u + 1024u + static_cast<size_t>(z_base) * 16u, _MM_HINT_T0);
                            _mm_prefetch(pf_u + 1536u + static_cast<size_t>(z_base) * 32u, _MM_HINT_T0);
                        }

                        auto &dst = panel_h[out_base + bi];
                        for (int zl = 0; zl < 2; ++zl)
                        {
                            const int z = z_base + zl;
                            const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536) + z * 16;
                            const __m512i words = _mm512_cvtepu16_epi32(_mm256_load_si256(
                                reinterpret_cast<const __m256i *>(coefficients)));
                            const __m512 sc_low = _mm512_mul_ps(
                                base_f32[zl], _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 24), 24)));
                            const __m512 sc_high = _mm512_mul_ps(
                                base_f32[zl], _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 16), 24)));
                            _mm512_store_ps(dst.scale_low[zl], sc_low);
                            _mm512_store_ps(dst.scale_high[zl], sc_high);
#pragma GCC unroll 4
                            for (int group = 0; group < 4; ++group)
                            {
                                const __m512i raw = _mm512_load_si512(unit + group * 256 + z * 64);
                                __m512i low_nib = _mm512_and_si512(raw, nibble_mask);
                                __m512i high_nib = _mm512_and_si512(_mm512_srli_epi16(raw, 4), nibble_mask);
                                const uint8_t *ml_ptr = unit + 1024 + group * 64 + z * 16;
                                const uint8_t *mh_ptr = unit + 1024 + (group + 4) * 64 + z * 16;
                                uint64_t l0 = 0, l1 = 0, h0 = 0, h1 = 0;
                                std::memcpy(&l0, ml_ptr, 8);
                                std::memcpy(&l1, ml_ptr + 8, 8);
                                std::memcpy(&h0, mh_ptr, 8);
                                std::memcpy(&h1, mh_ptr + 8, 8);
                                low_nib = _mm512_mask_add_epi8(low_nib, static_cast<__mmask64>(l0), low_nib, v10);
                                low_nib = _mm512_mask_add_epi8(low_nib, static_cast<__mmask64>(l1), low_nib, v20);
                                high_nib = _mm512_mask_add_epi8(high_nib, static_cast<__mmask64>(h0), high_nib, v10);
                                high_nib = _mm512_mask_add_epi8(high_nib, static_cast<__mmask64>(h1), high_nib, v20);
                                _mm512_store_si512(dst.q[group][zl], low_nib);
                                _mm512_store_si512(dst.q[group + 4][zl], high_nib);
                            }
                        }
                    }
                    out_base += sb_len;
                    first = last;
                }
                return;
            }
            else
            {
                using Ops = multi_scale::SIMD<16>;
                using I = typename Ops::I;
                using F = typename Ops::F;
                using L = coded_metadata::Lanes<Ops>;
                constexpr int CB =
                    (Kind == PanelCodebookKind::Q3_K)   ? 9  :
                    (Kind == PanelCodebookKind::Q2_K)   ? 10 :
                    (Kind == PanelCodebookKind::IQ2_S)  ? 13 :
                    (Kind == PanelCodebookKind::IQ2_XS) ? 14 : 17;
                constexpr auto enc = CPUNativeQuantisedEncoding::CompactMultiScale;
                constexpr auto geom = preparedBlockGeometry(enc, /*affine=*/false, CB, 0);
                constexpr auto data_off = preparedDataStride(enc, CB);
                const auto geo = packed.geometry();
                const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;

                auto resolve_sb_pf = [&](int target_kb) __attribute__((always_inline)) -> const char * {
                    if (target_kb < packed.blocks_per_row)
                        return reinterpret_cast<const char *>(root + geo.blockOffset(0, target_kb));
                    if (chunk + 1 < total_chunks)
                    {
                        const int nkb = target_kb - packed.blocks_per_row;
                        if (nkb < packed.blocks_per_row)
                            return reinterpret_cast<const char *>(root + geo.rowBytes() + geo.blockOffset(0, nkb));
                    }
                    return nullptr;
                };

                [[maybe_unused]] const __m512i mask03 = _mm512_set1_epi8(0x03);
                [[maybe_unused]] const __m512i ones8 = _mm512_set1_epi8(1);
                [[maybe_unused]] const __m512i mask_ff = _mm512_set1_epi32(0xFF);
                [[maybe_unused]] const __m512i mask_0f = _mm512_set1_epi8(0x0F);
                [[maybe_unused]] const __m512i iq2_mag_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
                    8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
                [[maybe_unused]] const __m512i rep_byte0 = _mm512_set4_epi32(0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000);
                [[maybe_unused]] const __m512i rep_byte1 = _mm512_set4_epi32(0x0d0d0d0d, 0x09090909, 0x05050505, 0x01010101);
                [[maybe_unused]] const __m512i rep_byte2 = _mm512_set4_epi32(0x0e0e0e0e, 0x0a0a0a0a, 0x06060606, 0x02020202);
                [[maybe_unused]] const __m512i rep_byte3 = _mm512_set4_epi32(0x0f0f0f0f, 0x0b0b0b0b, 0x07070707, 0x03030303);
                [[maybe_unused]] const __m512i sbit_lo = _mm512_set1_epi32(0x08040201);
                [[maybe_unused]] const __m512i sbit_hi = _mm512_set1_epi32(static_cast<int>(0x80402010u));
                [[maybe_unused]] const __m512i zero = _mm512_setzero_si512();
                [[maybe_unused]] const __m512i sign80 = _mm512_set1_epi8(static_cast<char>(-128));
                [[maybe_unused]] const __m512 iq2_scale_lut = _mm512_setr_ps(
                    0.125f, 0.375f, 0.625f, 0.875f, 1.125f, 1.375f, 1.625f, 1.875f,
                    2.125f, 2.375f, 2.625f, 2.875f, 3.125f, 3.375f, 3.625f, 3.875f);
                [[maybe_unused]] const __m512 odd16_lut = _mm512_setr_ps(
                    1.0f, 3.0f, 5.0f, 7.0f, 9.0f, 11.0f, 13.0f, 15.0f,
                    17.0f, 19.0f, 21.0f, 23.0f, 25.0f, 27.0f, 29.0f, 31.0f);

                const size_t z_off = static_cast<size_t>(z_base * 16) * 4u;
                int out_base = 0;
                for (int k_sb = kb_begin; k_sb < kb_end;)
                {
                    const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                    const int sb_len = next - k_sb;
                    const auto *u = root + geo.blockOffset(0, k_sb);
                    const auto *hdr = root + geo.headerOffset(0, k_sb);

                    I sb_hdr[2] = {
                        L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, (z_base + 0) * 16),
                        L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, (z_base + 1) * 16)
                    };
                    [[maybe_unused]] const __m512 d_sb_vec[2] = {
                        std::bit_cast<__m512>(L::half(sb_hdr[0])),
                        std::bit_cast<__m512>(L::half(sb_hdr[1]))
                    };

                    for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                    {
                        if (l2_prefetch_blocks > 0)
                        {
                            if (const char *const pf_l2 = resolve_sb_pf(k_sb + bi + l2_prefetch_blocks))
                            {
                                _mm_prefetch(pf_l2 + z_off, _MM_HINT_T1);
                                _mm_prefetch(pf_l2 + z_off + 64u, _MM_HINT_T1);
                                if (geom.block_stride >= 512u)
                                {
                                    _mm_prefetch(pf_l2 + 256u + z_off, _MM_HINT_T1);
                                    _mm_prefetch(pf_l2 + 256u + z_off + 64u, _MM_HINT_T1);
                                }
                                if (geom.block_stride >= 768u)
                                {
                                    _mm_prefetch(pf_l2 + 512u + z_off, _MM_HINT_T1);
                                    _mm_prefetch(pf_l2 + 512u + z_off + 64u, _MM_HINT_T1);
                                }
                                else if (geom.block_stride > 512u)
                                {
                                    _mm_prefetch(pf_l2 + 512u + static_cast<size_t>(z_base) * 16u, _MM_HINT_T1);
                                }
                            }
                        }
                        if (const char *const pf_u = resolve_sb_pf(k_sb + bi + prefetch_blocks))
                        {
                            _mm_prefetch(pf_u + z_off, _MM_HINT_T0);
                            _mm_prefetch(pf_u + z_off + 64u, _MM_HINT_T0);
                            if (geom.block_stride >= 512u)
                            {
                                _mm_prefetch(pf_u + 256u + z_off, _MM_HINT_T0);
                                _mm_prefetch(pf_u + 256u + z_off + 64u, _MM_HINT_T0);
                            }
                            if (geom.block_stride >= 768u)
                            {
                                _mm_prefetch(pf_u + 512u + z_off, _MM_HINT_T0);
                                _mm_prefetch(pf_u + 512u + z_off + 64u, _MM_HINT_T0);
                            }
                            else if (geom.block_stride > 512u)
                            {
                                _mm_prefetch(pf_u + 512u + static_cast<size_t>(z_base) * 16u, _MM_HINT_T0);
                            }
                        }

                        auto &dst = panel_h[out_base + bi];
                        for (int zl = 0; zl < 2; ++zl)
                        {
                            const int col = (z_base + zl) * 16;
                            const __m512 d_sb = d_sb_vec[zl];
                            if constexpr (Kind == PanelCodebookKind::Q3_K)
                            {
                                const __m512i w0 = _mm512_loadu_si512(u + 0 * 256 + col * 4);
                                const __m512i w1 = _mm512_loadu_si512(u + 1 * 256 + col * 4);
                                const __m512i w2 = _mm512_loadu_si512(u + 2 * 256 + col * 4);
                                __m512i g0, g1, g2, g3, g4, g5, g6, g7;
                                multi_scale::avx512_compact::decodeQ3KGroupPairAVX512<0>(w0, w2, mask03, ones8, sbit_lo, sbit_hi, rep_byte0, g0, g1);
                                multi_scale::avx512_compact::decodeQ3KGroupPairAVX512<1>(w0, w2, mask03, ones8, sbit_lo, sbit_hi, rep_byte1, g2, g3);
                                multi_scale::avx512_compact::decodeQ3KGroupPairAVX512<2>(w1, w2, mask03, ones8, sbit_lo, sbit_hi, rep_byte2, g4, g5);
                                multi_scale::avx512_compact::decodeQ3KGroupPairAVX512<3>(w1, w2, mask03, ones8, sbit_lo, sbit_hi, rep_byte3, g6, g7);
                                _mm512_store_si512(dst.q[0][zl], g0);
                                _mm512_store_si512(dst.q[1][zl], g1);
                                _mm512_store_si512(dst.q[2][zl], g2);
                                _mm512_store_si512(dst.q[3][zl], g3);
                                _mm512_store_si512(dst.q[4][zl], g4);
                                _mm512_store_si512(dst.q[5][zl], g5);
                                _mm512_store_si512(dst.q[6][zl], g6);
                                _mm512_store_si512(dst.q[7][zl], g7);

                                const __m512i lo8 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                    reinterpret_cast<const __m128i *>(u + data_off + col)));
                                const __m512i hi4 = std::bit_cast<__m512i>(L::nibbles(u + data_off + 64, col));
                                const __m512i code = _mm512_or_si512(lo8, _mm512_slli_epi32(hi4, 8));
                                const __m512i mask63 = _mm512_set1_epi32(63);
                                const __m512i v32 = _mm512_set1_epi32(32);
                                _mm512_store_ps(dst.scale_low[zl], multi_scale::avx512_compact::stagedAVX512(
                                    _mm512_mul_ps(d_sb, _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(code, mask63), v32)))));
                                _mm512_store_ps(dst.scale_high[zl], multi_scale::avx512_compact::stagedAVX512(
                                    _mm512_mul_ps(d_sb, _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(_mm512_srli_epi32(code, 6), mask63), v32)))));
                            }
                            else if constexpr (Kind == PanelCodebookKind::Q2_K)
                            {
                                const __m512i w0 = _mm512_loadu_si512(u + 0 * 256 + col * 4);
                                const __m512i w1 = _mm512_loadu_si512(u + 1 * 256 + col * 4);
                                _mm512_store_si512(dst.q[0][zl], _mm512_and_si512(w0, mask03));
                                _mm512_store_si512(dst.q[1][zl], _mm512_and_si512(_mm512_srli_epi32(w0, 2), mask03));
                                _mm512_store_si512(dst.q[2][zl], _mm512_and_si512(_mm512_srli_epi32(w0, 4), mask03));
                                _mm512_store_si512(dst.q[3][zl], _mm512_and_si512(_mm512_srli_epi32(w0, 6), mask03));
                                _mm512_store_si512(dst.q[4][zl], _mm512_and_si512(w1, mask03));
                                _mm512_store_si512(dst.q[5][zl], _mm512_and_si512(_mm512_srli_epi32(w1, 2), mask03));
                                _mm512_store_si512(dst.q[6][zl], _mm512_and_si512(_mm512_srli_epi32(w1, 4), mask03));
                                _mm512_store_si512(dst.q[7][zl], _mm512_and_si512(_mm512_srli_epi32(w1, 6), mask03));

                                const auto code = multi_scale::compactCode<CB, Ops>(u, static_cast<int>(data_off), col);
                                const auto factors = coded_metadata::reconstruct<static_cast<uint8_t>(CB), Ops>(code, sb_hdr[zl]);
                                std::memcpy(dst.scale_low[zl], &factors.primary, 64);
                                std::memcpy(dst.scale_high[zl], &factors.secondary, 64);
                                std::memcpy(dst.emin_low[zl], &factors.emin_low, 64);
                                std::memcpy(dst.emin_high[zl], &factors.emin_high, 64);
                            }
                            else if constexpr (Kind == PanelCodebookKind::IQ2_S || Kind == PanelCodebookKind::IQ2_XS)
                            {
                                const __m512i w0 = _mm512_loadu_si512(u + 0 * 256 + col * 4);
                                const __m512i w1_raw = _mm512_loadu_si512(u + 1 * 256 + col * 4);
                                const __m512i w2_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                    reinterpret_cast<const __m128i *>(u + 2 * 256 + col)));
                                const uint32_t *const pack32 = (CB == 13)
                                    ? multi_scale::kIQ2SPack32.data()
                                    : multi_scale::kIQ2XSPack32.data();
                                const __m512i hi_mask = _mm512_set1_epi32(CB == 13 ? 0x300 : 0x100);
                                auto iq2_idx = [&]<int Q>() __attribute__((always_inline)) -> __m512i {
                                    const __m512i lo8 = (Q == 3)
                                        ? _mm512_srli_epi32(w0, 24)
                                        : _mm512_and_si512(Q == 0 ? w0 : _mm512_srli_epi32(w0, Q * 8), mask_ff);
                                    const __m512i hi_bits = (CB == 13)
                                        ? _mm512_and_si512(_mm512_slli_epi32(w1_raw, 8 - Q * 2), hi_mask)
                                        : _mm512_and_si512(_mm512_slli_epi32(w1_raw, 8 - Q), hi_mask);
                                    return _mm512_or_si512(lo8, hi_bits);
                                };
                                // Launch all 4 vpgatherdd first; hide parity + scale LUT decode behind gathers!
                                const __m512i p0 = _mm512_i32gather_epi32(iq2_idx.template operator()<0>(), pack32, 4);
                                const __m512i p1 = _mm512_i32gather_epi32(iq2_idx.template operator()<1>(), pack32, 4);
                                const __m512i p2 = _mm512_i32gather_epi32(iq2_idx.template operator()<2>(), pack32, 4);
                                const __m512i p3 = _mm512_i32gather_epi32(iq2_idx.template operator()<3>(), pack32, 4);

                                const __m512i w1 = (CB == 14)
                                    ? multi_scale::avx512_compact::restoreSignParityAVX512(w1_raw) : w1_raw;
                                const __m512i w2 = (CB == 14)
                                    ? multi_scale::avx512_compact::restoreSignParityAVX512(w2_raw) : w2_raw;

                                if constexpr (Kind == PanelCodebookKind::IQ2_S)
                                {
                                    const __m512i code = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                        reinterpret_cast<const __m128i *>(u + data_off + col)));
                                    _mm512_store_ps(dst.scale_low[zl], _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code, iq2_scale_lut)));
                                    _mm512_store_ps(dst.scale_high[zl], _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(_mm512_srli_epi32(code, 4), iq2_scale_lut)));
                                }
                                else
                                {
                                    const I w1_ri = std::bit_cast<I>(w1_raw);
                                    const I w2_ri = std::bit_cast<I>(w2_raw);
                                    const __m512i code0 = std::bit_cast<__m512i>(
                                        ((w1_ri >> 15) & 1) | ((w1_ri >> 22) & 2) |
                                        ((w1_ri >> 29) & 4) | ((w2_ri >> 4) & 8));
                                    _mm512_store_ps(dst.scale_low[zl], multi_scale::avx512_compact::stagedAVX512(
                                        _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code0, iq2_scale_lut))));
                                    _mm512_store_ps(dst.scale_high[zl], multi_scale::avx512_compact::stagedAVX512(
                                        _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(_mm512_srli_epi32(w1_raw, 4), iq2_scale_lut))));
                                }

                                auto store_iq2 = [&](int q, __m512i p, __m512i sr) __attribute__((always_inline)) {
                                    const __m512i raw_lo = _mm512_shuffle_epi8(iq2_mag_lut, _mm512_and_si512(p, mask_0f));
                                    const __m512i raw_hi = _mm512_shuffle_epi8(iq2_mag_lut, _mm512_and_si512(_mm512_srli_epi16(p, 4), mask_0f));
                                    _mm512_store_si512(dst.q[2 * q][zl], _mm512_xor_si512(
                                        _mm512_mask_sub_epi8(raw_lo, _mm512_test_epi8_mask(sr, sbit_lo), zero, raw_lo), sign80));
                                    _mm512_store_si512(dst.q[2 * q + 1][zl], _mm512_xor_si512(
                                        _mm512_mask_sub_epi8(raw_hi, _mm512_test_epi8_mask(sr, sbit_hi), zero, raw_hi), sign80));
                                };
                                store_iq2(0, p0, _mm512_shuffle_epi8(w1, rep_byte1));
                                store_iq2(1, p1, _mm512_shuffle_epi8(w1, rep_byte2));
                                store_iq2(2, p2, _mm512_shuffle_epi8(w1, rep_byte3));
                                store_iq2(3, p3, _mm512_shuffle_epi8(w2, rep_byte0));
                            }
                            else // IQ1_M (17): 4-way overlapped vpgatherdd + LUT scale decode
                            {
                                const __m512i mask_700 = _mm512_set1_epi32(0x700);
                                const __m512i w0 = _mm512_loadu_si512(u + 0 * 256 + col * 4);
                                const __m512i w1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(u + 1 * 256 + col * 2)));
                                auto iq1m_idx = [&]<int Q>() __attribute__((always_inline)) -> __m512i {
                                    const __m512i lo8 = (Q == 3)
                                        ? _mm512_srli_epi32(w0, 24)
                                        : _mm512_and_si512(Q == 0 ? w0 : _mm512_srli_epi32(w0, Q * 8), mask_ff);
                                    constexpr int sh = (Q / 2) * 8 + (Q % 2) * 4;
                                    const __m512i hi3 = (sh < 8)
                                        ? _mm512_and_si512(_mm512_slli_epi32(w1, 8 - sh), mask_700)
                                        : (sh == 8)
                                            ? _mm512_and_si512(w1, mask_700)
                                            : _mm512_and_si512(_mm512_srli_epi32(w1, sh - 8), mask_700);
                                    return _mm512_or_si512(lo8, hi3);
                                };
                                const __m512i p0 = _mm512_i32gather_epi32(iq1m_idx.template operator()<0>(), multi_scale::kIQ1SPack32.data(), 4);
                                const __m512i p1 = _mm512_i32gather_epi32(iq1m_idx.template operator()<1>(), multi_scale::kIQ1SPack32.data(), 4);
                                const __m512i p2 = _mm512_i32gather_epi32(iq1m_idx.template operator()<2>(), multi_scale::kIQ1SPack32.data(), 4);
                                const __m512i p3 = _mm512_i32gather_epi32(iq1m_idx.template operator()<3>(), multi_scale::kIQ1SPack32.data(), 4);

                                dst.iq1m_neg[0][zl] = static_cast<uint16_t>(_mm512_test_epi32_mask(w1, _mm512_set1_epi32(1 << 3)));
                                dst.iq1m_neg[1][zl] = static_cast<uint16_t>(_mm512_test_epi32_mask(w1, _mm512_set1_epi32(1 << 7)));
                                dst.iq1m_neg[2][zl] = static_cast<uint16_t>(_mm512_test_epi32_mask(w1, _mm512_set1_epi32(1 << 11)));
                                dst.iq1m_neg[3][zl] = static_cast<uint16_t>(_mm512_test_epi32_mask(w1, _mm512_set1_epi32(1 << 15)));
                                const __m512i code = std::bit_cast<__m512i>(L::template code<17>(u + data_off, col));
                                const __m512i m7 = _mm512_set1_epi32(7);
                                _mm512_store_ps(dst.scale_low[zl], multi_scale::avx512_compact::stagedAVX512(
                                    _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(_mm512_and_si512(code, m7), odd16_lut))));
                                _mm512_store_ps(dst.scale_high[zl], multi_scale::avx512_compact::stagedAVX512(
                                    _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(code, 3), m7), odd16_lut))));

                                auto store_iq1 = [&](int q, __m512i p) __attribute__((always_inline)) {
                                    _mm512_store_si512(dst.q[2 * q][zl], _mm512_and_si512(p, mask03));
                                    _mm512_store_si512(dst.q[2 * q + 1][zl], _mm512_and_si512(_mm512_srli_epi16(p, 4), mask03));
                                };
                                store_iq1(0, p0);
                                store_iq1(1, p1);
                                store_iq1(2, p2);
                                store_iq1(3, p3);
                            }
                        }
                    }
                    out_base += sb_len;
                    k_sb = next;
                }
            }
        }

        /**
         * @brief Zero-spill 6-row x 2-ZMM VNNI consumer for all 6 Family B dual-scale codebooks.
         *
         * Keeps `fp[6][2]` + `d[6][2]` + `w0, w1, x` = 27 ZMMs strictly in registers (12 VNNI chains
         * saturating both 512-bit VNNI pipelines), pre-biases `d0/d1 = -Center * sum0/sum1` before
         * VNNI accumulation, and stashes low-half scaled products in a 768 B L1d-hot `lt_tmp[R][2][16]`.
         */
        template <bool Ordered, int Center, DualScaleExtraKind ExtraKind, int R, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        [[gnu::always_inline]] __attribute__((optimize("fp-contract=off", "no-associative-math")))
#endif
        inline void consumeDualScaleHalfPanelTileAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_sum_ptrs,
            const float *const *scale_ptrs,
            const std::array<int16_t, 4> *const *qsums_ptrs,
            int kb_begin,
            float (*half_out)[32],
            PanelAccumMode mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(R >= 1 && R <= 6);
            constexpr int kTileCap = (ExtraKind == DualScaleExtraKind::Q2KEmin) ? kMaxExtraPanelDepth : kMaxPanelDepth;
            constexpr bool kQ2K = (ExtraKind == DualScaleExtraKind::Q2KEmin);
            constexpr bool kIQ1M = (ExtraKind == DualScaleExtraKind::IQ1MSigns);
            const Q8_1Block *a[R];
            const float *sp[R];
            [[maybe_unused]] int32_t bias0_tile[(Center != 0) ? R : 1][(Center != 0) ? kTileCap : 1];
            [[maybe_unused]] int32_t bias1_tile[(Center != 0) ? R : 1][(Center != 0) ? kTileCap : 1];
            [[maybe_unused]] float f0_tile[kQ2K ? R : 1][kQ2K ? kTileCap : 1];
            [[maybe_unused]] float f1_tile[kQ2K ? R : 1][kQ2K ? kTileCap : 1];
            [[maybe_unused]] float qf_tile[kIQ1M ? R : 1][kIQ1M ? kTileCap : 1][4];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                a[r] = row_ptrs[r] + kb_begin;
                sp[r] = scale_ptrs[r] + kb_begin;
                if constexpr (kIQ1M)
                {
                    const auto *const qsp = qsums_ptrs[r] + kb_begin;
                    for (int bi = 0; bi < panel_len; ++bi)
                    {
                        const auto &q4 = qsp[bi];
                        if constexpr (Center != 0)
                        {
                            bias0_tile[r][bi] = -Center * (static_cast<int>(q4[0]) + static_cast<int>(q4[1]));
                            bias1_tile[r][bi] = -Center * (static_cast<int>(q4[2]) + static_cast<int>(q4[3]));
                        }
                        qf_tile[r][bi][0] = 0.125f * static_cast<float>(q4[0]);
                        qf_tile[r][bi][1] = 0.125f * static_cast<float>(q4[1]);
                        qf_tile[r][bi][2] = 0.125f * static_cast<float>(q4[2]);
                        qf_tile[r][bi][3] = 0.125f * static_cast<float>(q4[3]);
                    }
                }
                else if constexpr (Center != 0 || kQ2K)
                {
                    const int16_t *const lsp = low_sum_ptrs[r] + kb_begin;
                    for (int bi = 0; bi < panel_len; ++bi)
                    {
                        const int sum0 = static_cast<int>(lsp[bi]);
                        const int sum1 = static_cast<int>(a[r][bi].sum_qs) - sum0;
                        if constexpr (Center != 0)
                        {
                            bias0_tile[r][bi] = -Center * sum0;
                            bias1_tile[r][bi] = -Center * sum1;
                        }
                        if constexpr (kQ2K)
                        {
                            f0_tile[r][bi] = static_cast<float>(sum0);
                            f1_tile[r][bi] = static_cast<float>(sum1);
                        }
                    }
                }
            }
            const bool load_init = (mode == PanelAccumMode::Accumulate);

            __m512 fp0[R], fp1[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                fp0[r] = load_init ? _mm512_load_ps(half_out[r] + 0) : _mm512_setzero_ps();
                fp1[r] = load_init ? _mm512_load_ps(half_out[r] + 16) : _mm512_setzero_ps();
            }
            alignas(64) float lt_tmp[R][2][16];

            for (int bi = 0; bi < panel_len; ++bi)
            {
                const auto &blk = half_panel[bi];

                // Low half (groups 0..3): pre-biased VNNI chains, 0 spills.
                __m512i d0[R], d1[R];
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    if constexpr (Center != 0)
                    {
                        const __m512i init = _mm512_set1_epi32(bias0_tile[r][bi]);
                        d0[r] = init;
                        d1[r] = init;
                    }
                    else
                    {
                        d0[r] = _mm512_setzero_si512();
                        d1[r] = _mm512_setzero_si512();
                    }
                }
#pragma GCC unroll 4
                for (int g = 0; g < 4; ++g)
                {
                    const __m512i w0 = _mm512_load_si512(blk.q[g][0]);
                    const __m512i w1 = _mm512_load_si512(blk.q[g][1]);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        int32_t word;
                        std::memcpy(&word, a[r][bi].qs + g * 4, 4);
                        const __m512i x = _mm512_set1_epi32(word);
                        d0[r] = _mm512_dpbusd_epi32(d0[r], w0, x);
                        d1[r] = _mm512_dpbusd_epi32(d1[r], w1, x);
                    }
                }
                {
                    const __m512 sl0 = _mm512_load_ps(blk.scale_low[0]);
                    const __m512 sl1 = _mm512_load_ps(blk.scale_low[1]);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        _mm512_store_ps(lt_tmp[r][0], _mm512_mul_ps(sl0, _mm512_cvtepi32_ps(d0[r])));
                        _mm512_store_ps(lt_tmp[r][1], _mm512_mul_ps(sl1, _mm512_cvtepi32_ps(d1[r])));
                    }
                }

                // High half (groups 4..7): pre-biased VNNI chains, 0 spills.
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    if constexpr (Center != 0)
                    {
                        const __m512i init = _mm512_set1_epi32(bias1_tile[r][bi]);
                        d0[r] = init;
                        d1[r] = init;
                    }
                    else
                    {
                        d0[r] = _mm512_setzero_si512();
                        d1[r] = _mm512_setzero_si512();
                    }
                }
#pragma GCC unroll 4
                for (int g = 0; g < 4; ++g)
                {
                    const __m512i w0 = _mm512_load_si512(blk.q[g + 4][0]);
                    const __m512i w1 = _mm512_load_si512(blk.q[g + 4][1]);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        int32_t word;
                        std::memcpy(&word, a[r][bi].qs + (g * 4 + 16), 4);
                        const __m512i x = _mm512_set1_epi32(word);
                        d0[r] = _mm512_dpbusd_epi32(d0[r], w0, x);
                        d1[r] = _mm512_dpbusd_epi32(d1[r], w1, x);
                    }
                }

                const __m512 sh0 = _mm512_load_ps(blk.scale_high[0]);
                const __m512 sh1 = _mm512_load_ps(blk.scale_high[1]);
                if constexpr (ExtraKind == DualScaleExtraKind::None)
                {
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        const __m512 act_scale = _mm512_set1_ps(sp[r][bi]);
                        const __m512 ht0 = _mm512_mul_ps(sh0, _mm512_cvtepi32_ps(d0[r]));
                        const __m512 ht1 = _mm512_mul_ps(sh1, _mm512_cvtepi32_ps(d1[r]));
                        const __m512 c0 = _mm512_mul_ps(act_scale, _mm512_add_ps(_mm512_load_ps(lt_tmp[r][0]), ht0));
                        const __m512 c1 = _mm512_mul_ps(act_scale, _mm512_add_ps(_mm512_load_ps(lt_tmp[r][1]), ht1));
                        fp0[r] = addOrderedAVX512(fp0[r], c0);
                        fp1[r] = addOrderedAVX512(fp1[r], c1);
                    }
                }
                else if constexpr (kQ2K)
                {
                    // At R <= 4, fp[8] + d[8] + sh[2] + emin[4] = 22 ZMMs: strictly register-resident, 0 spills.
                    const __m512 el0 = _mm512_load_ps(blk.emin_low[0]);
                    const __m512 el1 = _mm512_load_ps(blk.emin_low[1]);
                    const __m512 eh0 = _mm512_load_ps(blk.emin_high[0]);
                    const __m512 eh1 = _mm512_load_ps(blk.emin_high[1]);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m512 act_scale = _mm512_set1_ps(sp[r][bi]);
                        const __m512 fsum0 = _mm512_set1_ps(f0_tile[r][bi]);
                        const __m512 fsum1 = _mm512_set1_ps(f1_tile[r][bi]);
                        const __m512 ht0 = _mm512_mul_ps(sh0, _mm512_cvtepi32_ps(d0[r]));
                        const __m512 ht1 = _mm512_mul_ps(sh1, _mm512_cvtepi32_ps(d1[r]));
                        __m512 c0 = _mm512_mul_ps(act_scale, _mm512_add_ps(_mm512_load_ps(lt_tmp[r][0]), ht0));
                        __m512 c1 = _mm512_mul_ps(act_scale, _mm512_add_ps(_mm512_load_ps(lt_tmp[r][1]), ht1));
                        const __m512 corr0 = _mm512_mul_ps(act_scale, _mm512_add_ps(
                            _mm512_mul_ps(el0, fsum0),
                            _mm512_mul_ps(eh0, fsum1)));
                        const __m512 corr1 = _mm512_mul_ps(act_scale, _mm512_add_ps(
                            _mm512_mul_ps(el1, fsum0),
                            _mm512_mul_ps(eh1, fsum1)));
                        c0 = _mm512_add_ps(c0, corr0);
                        c1 = _mm512_add_ps(c1, corr1);
                        fp0[r] = addOrderedAVX512(fp0[r], c0);
                        fp1[r] = addOrderedAVX512(fp1[r], c1);
                    }
                }
                else // DualScaleExtraKind::IQ1MSigns (R <= 4: fp[8] + d[8] + sl[2] + sh[2] + sb = 21 ZMMs, 0 spills!)
                {
                    const __m512 sl0 = _mm512_load_ps(blk.scale_low[0]);
                    const __m512 sl1 = _mm512_load_ps(blk.scale_low[1]);
                    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
                    const __mmask16 m0_0 = blk.iq1m_neg[0][0], m0_1 = blk.iq1m_neg[0][1];
                    const __mmask16 m1_0 = blk.iq1m_neg[1][0], m1_1 = blk.iq1m_neg[1][1];
                    const __mmask16 m2_0 = blk.iq1m_neg[2][0], m2_1 = blk.iq1m_neg[2][1];
                    const __mmask16 m3_0 = blk.iq1m_neg[3][0], m3_1 = blk.iq1m_neg[3][1];
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const float *const qf = qf_tile[r][bi];
                        const __m512 act_scale = _mm512_set1_ps(sp[r][bi]);
                        const __m512 ht0 = _mm512_mul_ps(sh0, _mm512_cvtepi32_ps(d0[r]));
                        const __m512 ht1 = _mm512_mul_ps(sh1, _mm512_cvtepi32_ps(d1[r]));
                        __m512 c0 = _mm512_mul_ps(act_scale, _mm512_add_ps(_mm512_load_ps(lt_tmp[r][0]), ht0));
                        __m512 c1 = _mm512_mul_ps(act_scale, _mm512_add_ps(_mm512_load_ps(lt_tmp[r][1]), ht1));

                        const __m512i vq0 = _mm512_castps_si512(_mm512_set1_ps(qf[0]));
                        const __m512i vq1 = _mm512_castps_si512(_mm512_set1_ps(qf[1]));
                        const __m512 d_lo0 = _mm512_mul_ps(_mm512_add_ps(
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(vq0, m0_0, vq0, sign_bit)),
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(vq1, m1_0, vq1, sign_bit))), sl0);
                        const __m512 d_lo1 = _mm512_mul_ps(_mm512_add_ps(
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(vq0, m0_1, vq0, sign_bit)),
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(vq1, m1_1, vq1, sign_bit))), sl1);

                        const __m512i vq2 = _mm512_castps_si512(_mm512_set1_ps(qf[2]));
                        const __m512i vq3 = _mm512_castps_si512(_mm512_set1_ps(qf[3]));
                        const __m512 d_hi0 = _mm512_mul_ps(_mm512_add_ps(
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(vq2, m2_0, vq2, sign_bit)),
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(vq3, m3_0, vq3, sign_bit))), sh0);
                        const __m512 d_hi1 = _mm512_mul_ps(_mm512_add_ps(
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(vq2, m2_1, vq2, sign_bit)),
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(vq3, m3_1, vq3, sign_bit))), sh1);

                        c0 = _mm512_add_ps(c0, _mm512_mul_ps(act_scale, _mm512_add_ps(d_lo0, d_hi0)));
                        c1 = _mm512_add_ps(c1, _mm512_mul_ps(act_scale, _mm512_add_ps(d_lo1, d_hi1)));
                        fp0[r] = addOrderedAVX512(fp0[r], c0);
                        fp1[r] = addOrderedAVX512(fp1[r], c1);
                    }
                }
            }

            if (mode == PanelAccumMode::FoldOrdered)
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const __m512 prev0 = _mm512_load_ps(half_out[r] + 0);
                    const __m512 prev1 = _mm512_load_ps(half_out[r] + 16);
                    _mm512_store_ps(half_out[r] + 0, addOrderedAVX512(prev0, fp0[r]));
                    _mm512_store_ps(half_out[r] + 16, addOrderedAVX512(prev1, fp1[r]));
                }
            }
            else
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    _mm512_store_ps(half_out[r] + 0, fp0[r]);
                    _mm512_store_ps(half_out[r] + 16, fp1[r]);
                }
            }
            (void)Ordered;
        }

        template <bool Ordered, int Center, DualScaleExtraKind ExtraKind, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void consumeDualScaleHalfPanelRowsAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_sum_ptrs,
            const float *const *scale_ptrs,
            const std::array<int16_t, 4> *const *qsums_ptrs,
            int band_rows,
            int kb_begin,
            float (*half_out)[32],
            PanelAccumMode mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            // R=6 fits 0-spill for None (Q6_K/Q3_K/IQ2_S/IQ2_XS); R=4 keeps Q2_K and IQ1_M strictly 0-spill.
            constexpr int kMainR = (ExtraKind == DualScaleExtraKind::None) ? 6 : 4;
            int r = 0;
            for (; r + kMainR <= band_rows; r += kMainR)
            {
                consumeDualScaleHalfPanelTileAVX512<Ordered, Center, ExtraKind, kMainR>(
                    half_panel, panel_len, row_ptrs + r,
                    low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs + r,
                    qsums_ptrs ? (qsums_ptrs + r) : nullptr,
                    kb_begin, half_out + r, mode);
            }
            const int rem = band_rows - r;
            if constexpr (kMainR > 5)
            {
                if (rem == 5)
                {
                    consumeDualScaleHalfPanelTileAVX512<Ordered, Center, ExtraKind, 5>(
                        half_panel, panel_len, row_ptrs + r,
                        low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                        scale_ptrs + r,
                        qsums_ptrs ? (qsums_ptrs + r) : nullptr,
                        kb_begin, half_out + r, mode);
                    return;
                }
            }
            if constexpr (kMainR > 4)
            {
                if (rem == 4)
                {
                    consumeDualScaleHalfPanelTileAVX512<Ordered, Center, ExtraKind, 4>(
                        half_panel, panel_len, row_ptrs + r,
                        low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                        scale_ptrs + r,
                        qsums_ptrs ? (qsums_ptrs + r) : nullptr,
                        kb_begin, half_out + r, mode);
                    return;
                }
            }
            if (rem == 3)
                consumeDualScaleHalfPanelTileAVX512<Ordered, Center, ExtraKind, 3>(
                    half_panel, panel_len, row_ptrs + r,
                    low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs + r,
                    qsums_ptrs ? (qsums_ptrs + r) : nullptr,
                    kb_begin, half_out + r, mode);
            else if (rem == 2)
                consumeDualScaleHalfPanelTileAVX512<Ordered, Center, ExtraKind, 2>(
                    half_panel, panel_len, row_ptrs + r,
                    low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs + r,
                    qsums_ptrs ? (qsums_ptrs + r) : nullptr,
                    kb_begin, half_out + r, mode);
            else if (rem == 1)
                consumeDualScaleHalfPanelTileAVX512<Ordered, Center, ExtraKind, 1>(
                    half_panel, panel_len, row_ptrs + r,
                    low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs + r,
                    qsums_ptrs ? (qsums_ptrs + r) : nullptr,
                    kb_begin, half_out + r, mode);
        }

        /**
         * @brief Prove all packed dual-scale panel weights' scales (and Q2_K emins) are finite and
         *        `< 65536.0f`, run ONCE per packed K-slice (amortized across all row tiles).
         */
        template <DualScaleExtraKind ExtraKind, typename HalfBlock>
        [[nodiscard]] inline bool areDualPanelScalesSafeAVX512(
            const HalfBlock *half_panel,
            int panel_len) noexcept
        {
            const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
            const __m512i scale_lim = _mm512_set1_epi32(0x47800000); // 65536.0f
            __m512i max_sc = _mm512_setzero_si512();
            for (int bi = 0; bi < panel_len; ++bi)
            {
                max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].scale_low[0]), abs_mask));
                max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].scale_low[1]), abs_mask));
                max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].scale_high[0]), abs_mask));
                max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].scale_high[1]), abs_mask));
                if constexpr (ExtraKind == DualScaleExtraKind::Q2KEmin)
                {
                    max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].emin_low[0]), abs_mask));
                    max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].emin_low[1]), abs_mask));
                    max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].emin_high[0]), abs_mask));
                    max_sc = _mm512_max_epi32(max_sc, _mm512_and_si512(_mm512_load_si512(half_panel[bi].emin_high[1]), abs_mask));
                }
            }
            return _mm512_cmpge_epi32_mask(max_sc, scale_lim) == 0;
        }

        /**
         * @brief Prove tile activation scales, extra factors, and optional live outputs in an `lr`-row
         *        (`1..6`) dual-scale panel tile are finite and bounded so `_mm512_add_ps` is 0-ULP bit-exact
         *        to `addOrderedAVX512`.
         */
        template <DualScaleExtraKind ExtraKind>
        [[nodiscard]] inline bool areDualTileInputsSafeAVX512(
            int panel_len,
            int lr,
            const float (*sa_tile)[6],
            const float (*f0_tile)[6],
            const float (*f1_tile)[6],
            const std::array<float, 4> (*qf_tile)[6],
            const float (*half_out)[32],
            bool check_out) noexcept
        {
            for (int bi = 0; bi < panel_len; ++bi)
            {
                for (int r = 0; r < lr; ++r)
                {
                    if ((std::bit_cast<uint32_t>(sa_tile[bi][r]) & 0x7FFFFFFFu) >= 0x47800000u)
                        return false;
                    if constexpr (ExtraKind == DualScaleExtraKind::Q2KEmin)
                    {
                        if ((std::bit_cast<uint32_t>(f0_tile[bi][r]) & 0x7FFFFFFFu) >= 0x47800000u ||
                            (std::bit_cast<uint32_t>(f1_tile[bi][r]) & 0x7FFFFFFFu) >= 0x47800000u)
                            return false;
                    }
                    else if constexpr (ExtraKind == DualScaleExtraKind::IQ1MSigns)
                    {
                        const auto &qf = qf_tile[bi][r];
                        if ((std::bit_cast<uint32_t>(qf[0]) & 0x7FFFFFFFu) >= 0x47800000u ||
                            (std::bit_cast<uint32_t>(qf[1]) & 0x7FFFFFFFu) >= 0x47800000u ||
                            (std::bit_cast<uint32_t>(qf[2]) & 0x7FFFFFFFu) >= 0x47800000u ||
                            (std::bit_cast<uint32_t>(qf[3]) & 0x7FFFFFFFu) >= 0x47800000u)
                            return false;
                    }
                }
            }
            if (check_out)
            {
                const __m512i abs_mask = _mm512_set1_epi32(0x7FFFFFFF);
                const __m512i out_lim = _mm512_set1_epi32(0x7149F2CA); // 1e30f
                __m512i max_out = _mm512_setzero_si512();
                for (int r = 0; r < lr; ++r)
                {
                    max_out = _mm512_max_epi32(max_out, _mm512_and_si512(_mm512_load_si512(half_out[r] + 0), abs_mask));
                    max_out = _mm512_max_epi32(max_out, _mm512_and_si512(_mm512_load_si512(half_out[r] + 16), abs_mask));
                }
                if (_mm512_cmpge_epi32_mask(max_out, out_lim) != 0)
                    return false;
            }
            (void)f0_tile;
            (void)f1_tile;
            (void)qf_tile;
            return true;
        }

        template <bool HasBias, DualScaleExtraKind ExtraKind, bool SafeAdd, int FixedR, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void consumeDualScaleHalfPanelTilePrepackedBodyAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const int32_t (*a_tile)[6][8],
            const float (*sa_tile)[6],
            const int32_t (*b0_tile)[6],
            const int32_t (*b1_tile)[6],
            const float (*f0_tile)[6],
            const float (*f1_tile)[6],
            const std::array<float, 4> (*qf_tile)[6],
            float (*half_out)[32],
            PanelAccumMode mode,
            int live_r = FixedR) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(FixedR >= 1 && FixedR <= 6);
            constexpr bool kRegLt = (FixedR <= 4);
            auto add_fn = [](__m512 a, __m512 b) __attribute__((always_inline)) -> __m512 {
                if constexpr (SafeAdd)
                    return _mm512_add_ps(a, b);
                else
                    return addOrderedAVX512(a, b);
            };
            const bool load_init = (mode == PanelAccumMode::Accumulate);
            __m512 fp0[FixedR], fp1[FixedR];
#pragma GCC unroll 6
            for (int r = 0; r < FixedR; ++r)
            {
                const bool live = SafeAdd || (r < live_r);
                fp0[r] = (load_init && live) ? _mm512_load_ps(half_out[r] + 0) : _mm512_setzero_ps();
                fp1[r] = (load_init && live) ? _mm512_load_ps(half_out[r] + 16) : _mm512_setzero_ps();
            }

            alignas(64) float lt_tmp[kRegLt ? 1 : FixedR][2][16];
            for (int bi = 0; bi < panel_len; ++bi)
            {
                const HalfBlock &blk = half_panel[bi];
                __m512i d0[FixedR], d1[FixedR];
#pragma GCC unroll 6
                for (int r = 0; r < FixedR; ++r)
                {
                    const __m512i init = HasBias ? _mm512_set1_epi32(b0_tile[bi][r]) : _mm512_setzero_si512();
                    d0[r] = init;
                    d1[r] = init;
                }
#pragma GCC unroll 4
                for (int g = 0; g < 4; ++g)
                {
                    const __m512i w0 = _mm512_load_si512(blk.q[g][0]);
                    const __m512i w1 = _mm512_load_si512(blk.q[g][1]);
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512i va = _mm512_set1_epi32(a_tile[bi][r][g]);
                        d0[r] = _mm512_dpbusd_epi32(d0[r], w0, va);
                        d1[r] = _mm512_dpbusd_epi32(d1[r], w1, va);
                    }
                }
                __m512 lt0[kRegLt ? FixedR : 1], lt1[kRegLt ? FixedR : 1];
                {
                    const __m512 sl0 = _mm512_load_ps(blk.scale_low[0]);
                    const __m512 sl1 = _mm512_load_ps(blk.scale_low[1]);
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512 v0 = _mm512_mul_ps(sl0, _mm512_cvtepi32_ps(d0[r]));
                        const __m512 v1 = _mm512_mul_ps(sl1, _mm512_cvtepi32_ps(d1[r]));
                        if constexpr (kRegLt)
                        {
                            lt0[r] = v0;
                            lt1[r] = v1;
                        }
                        else
                        {
                            _mm512_store_ps(lt_tmp[r][0], v0);
                            _mm512_store_ps(lt_tmp[r][1], v1);
                        }
                    }
                }
#pragma GCC unroll 6
                for (int r = 0; r < FixedR; ++r)
                {
                    const __m512i init = HasBias ? _mm512_set1_epi32(b1_tile[bi][r]) : _mm512_setzero_si512();
                    d0[r] = init;
                    d1[r] = init;
                }
#pragma GCC unroll 4
                for (int g = 4; g < 8; ++g)
                {
                    const __m512i w0 = _mm512_load_si512(blk.q[g][0]);
                    const __m512i w1 = _mm512_load_si512(blk.q[g][1]);
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512i va = _mm512_set1_epi32(a_tile[bi][r][g]);
                        d0[r] = _mm512_dpbusd_epi32(d0[r], w0, va);
                        d1[r] = _mm512_dpbusd_epi32(d1[r], w1, va);
                    }
                }

                const __m512 sh0 = _mm512_load_ps(blk.scale_high[0]);
                const __m512 sh1 = _mm512_load_ps(blk.scale_high[1]);
                auto get_lt0 = [&](int r) __attribute__((always_inline)) -> __m512 {
                    if constexpr (kRegLt) return lt0[r];
                    else return _mm512_load_ps(lt_tmp[r][0]);
                };
                auto get_lt1 = [&](int r) __attribute__((always_inline)) -> __m512 {
                    if constexpr (kRegLt) return lt1[r];
                    else return _mm512_load_ps(lt_tmp[r][1]);
                };
                if constexpr (ExtraKind == DualScaleExtraKind::None)
                {
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512 va = _mm512_set1_ps(sa_tile[bi][r]);
                        const __m512 c0 = _mm512_mul_ps(va, _mm512_add_ps(
                            get_lt0(r), _mm512_mul_ps(sh0, _mm512_cvtepi32_ps(d0[r]))));
                        const __m512 c1 = _mm512_mul_ps(va, _mm512_add_ps(
                            get_lt1(r), _mm512_mul_ps(sh1, _mm512_cvtepi32_ps(d1[r]))));
                        fp0[r] = add_fn(fp0[r], c0);
                        fp1[r] = add_fn(fp1[r], c1);
                    }
                }
                else if constexpr (ExtraKind == DualScaleExtraKind::Q2KEmin)
                {
                    const __m512 el0 = _mm512_load_ps(blk.emin_low[0]);
                    const __m512 el1 = _mm512_load_ps(blk.emin_low[1]);
                    const __m512 eh0 = _mm512_load_ps(blk.emin_high[0]);
                    const __m512 eh1 = _mm512_load_ps(blk.emin_high[1]);
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512 va = _mm512_set1_ps(sa_tile[bi][r]);
                        const __m512 vf0 = _mm512_set1_ps(f0_tile[bi][r]);
                        const __m512 vf1 = _mm512_set1_ps(f1_tile[bi][r]);
                        __m512 c0 = _mm512_mul_ps(va, _mm512_add_ps(
                            get_lt0(r), _mm512_mul_ps(sh0, _mm512_cvtepi32_ps(d0[r]))));
                        __m512 c1 = _mm512_mul_ps(va, _mm512_add_ps(
                            get_lt1(r), _mm512_mul_ps(sh1, _mm512_cvtepi32_ps(d1[r]))));
                        c0 = _mm512_add_ps(c0, _mm512_mul_ps(va, _mm512_add_ps(
                            _mm512_mul_ps(el0, vf0), _mm512_mul_ps(eh0, vf1))));
                        c1 = _mm512_add_ps(c1, _mm512_mul_ps(va, _mm512_add_ps(
                            _mm512_mul_ps(el1, vf0), _mm512_mul_ps(eh1, vf1))));
                        fp0[r] = add_fn(fp0[r], c0);
                        fp1[r] = add_fn(fp1[r], c1);
                    }
                }
                else
                {
                    const __m512 sl0 = _mm512_load_ps(blk.scale_low[0]);
                    const __m512 sl1 = _mm512_load_ps(blk.scale_low[1]);
                    const __m512i sb = _mm512_set1_epi32(static_cast<int>(0x80000000u));
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512 va = _mm512_set1_ps(sa_tile[bi][r]);
                        const auto &qf = qf_tile[bi][r];
                        __m512 c0 = _mm512_mul_ps(va, _mm512_add_ps(
                            get_lt0(r), _mm512_mul_ps(sh0, _mm512_cvtepi32_ps(d0[r]))));
                        __m512 c1 = _mm512_mul_ps(va, _mm512_add_ps(
                            get_lt1(r), _mm512_mul_ps(sh1, _mm512_cvtepi32_ps(d1[r]))));
                        const __m512i q0 = _mm512_castps_si512(_mm512_set1_ps(qf[0]));
                        const __m512i q1 = _mm512_castps_si512(_mm512_set1_ps(qf[1]));
                        const __m512 d_lo0 = _mm512_mul_ps(_mm512_add_ps(
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(q0, blk.iq1m_neg[0][0], q0, sb)),
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(q1, blk.iq1m_neg[1][0], q1, sb))), sl0);
                        const __m512 d_lo1 = _mm512_mul_ps(_mm512_add_ps(
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(q0, blk.iq1m_neg[0][1], q0, sb)),
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(q1, blk.iq1m_neg[1][1], q1, sb))), sl1);
                        const __m512i q2 = _mm512_castps_si512(_mm512_set1_ps(qf[2]));
                        const __m512i q3 = _mm512_castps_si512(_mm512_set1_ps(qf[3]));
                        const __m512 d_hi0 = _mm512_mul_ps(_mm512_add_ps(
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(q2, blk.iq1m_neg[2][0], q2, sb)),
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(q3, blk.iq1m_neg[3][0], q3, sb))), sh0);
                        const __m512 d_hi1 = _mm512_mul_ps(_mm512_add_ps(
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(q2, blk.iq1m_neg[2][1], q2, sb)),
                            _mm512_castsi512_ps(_mm512_mask_xor_epi32(q3, blk.iq1m_neg[3][1], q3, sb))), sh1);
                        c0 = _mm512_add_ps(c0, _mm512_mul_ps(va, _mm512_add_ps(d_lo0, d_hi0)));
                        c1 = _mm512_add_ps(c1, _mm512_mul_ps(va, _mm512_add_ps(d_lo1, d_hi1)));
                        fp0[r] = add_fn(fp0[r], c0);
                        fp1[r] = add_fn(fp1[r], c1);
                    }
                }
            }

            if (mode == PanelAccumMode::FoldOrdered)
            {
#pragma GCC unroll 6
                for (int r = 0; r < FixedR; ++r)
                {
                    if (!SafeAdd && r >= live_r)
                        continue;
                    const __m512 prev0 = _mm512_load_ps(half_out[r] + 0);
                    const __m512 prev1 = _mm512_load_ps(half_out[r] + 16);
                    _mm512_store_ps(half_out[r] + 0, add_fn(prev0, fp0[r]));
                    _mm512_store_ps(half_out[r] + 16, add_fn(prev1, fp1[r]));
                }
            }
            else
            {
#pragma GCC unroll 6
                for (int r = 0; r < FixedR; ++r)
                {
                    if (!SafeAdd && r >= live_r)
                        continue;
                    _mm512_store_ps(half_out[r] + 0, fp0[r]);
                    _mm512_store_ps(half_out[r] + 16, fp1[r]);
                }
            }
            (void)live_r;
            (void)b0_tile;
            (void)b1_tile;
            (void)f0_tile;
            (void)f1_tile;
            (void)qf_tile;
        }

        template <bool HasBias, DualScaleExtraKind ExtraKind, typename HalfBlock>
        inline void consumeDualScaleHalfPanelTilePrepackedAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const int32_t (*a_tile)[6][8],
            const float (*sa_tile)[6],
            const int32_t (*b0_tile)[6],
            const int32_t (*b1_tile)[6],
            const float (*f0_tile)[6],
            const float (*f1_tile)[6],
            const std::array<float, 4> (*qf_tile)[6],
            float (*half_out)[32],
            PanelAccumMode mode,
            bool panel_scales_safe,
            int lr,
            bool tile_inputs_preverified = false) noexcept
        {
            const bool check_out = (mode != PanelAccumMode::Write);
            const bool safe_add = tile_inputs_preverified ||
                (panel_scales_safe &&
                 areDualTileInputsSafeAVX512<ExtraKind>(panel_len, lr, sa_tile, f0_tile, f1_tile, qf_tile, half_out, check_out));
            if (__builtin_expect(safe_add, 1))
            {
                switch (lr)
                {
                case 6: consumeDualScaleHalfPanelTilePrepackedBodyAVX512<HasBias, ExtraKind, true, 6>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, mode); break;
                case 5: consumeDualScaleHalfPanelTilePrepackedBodyAVX512<HasBias, ExtraKind, true, 5>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, mode); break;
                case 4: consumeDualScaleHalfPanelTilePrepackedBodyAVX512<HasBias, ExtraKind, true, 4>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, mode); break;
                case 3: consumeDualScaleHalfPanelTilePrepackedBodyAVX512<HasBias, ExtraKind, true, 3>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, mode); break;
                case 2: consumeDualScaleHalfPanelTilePrepackedBodyAVX512<HasBias, ExtraKind, true, 2>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, mode); break;
                default: consumeDualScaleHalfPanelTilePrepackedBodyAVX512<HasBias, ExtraKind, true, 1>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, mode); break;
                }
            }
            else
            {
                consumeDualScaleHalfPanelTilePrepackedBodyAVX512<HasBias, ExtraKind, false, 6>(
                    half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, mode, lr);
            }
        }

        template <bool HasBias, DualScaleExtraKind ExtraKind, bool SafeAdd, int FixedR, typename HalfBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void consumeDualScaleHalfPanelTilePrepackedFusedBptBodyAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const int32_t (*a_tile)[6][8],
            const float (*sa_tile)[6],
            const int32_t (*b0_tile)[6],
            const int32_t (*b1_tile)[6],
            const float (*f0_tile)[6],
            const float (*f1_tile)[6],
            const std::array<float, 4> (*qf_tile)[6],
            float (*half_out)[32],
            bool is_first_group,
            int k_tile_bpt,
            bool append_zero_tail,
            int live_r = FixedR) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(FixedR >= 1 && FixedR <= 6);
            if (panel_len <= 0)
                return;
            constexpr bool kRegLt = (FixedR <= 4);
            auto add_fn = [](__m512 a, __m512 b) __attribute__((always_inline)) -> __m512 {
                if constexpr (SafeAdd)
                    return _mm512_add_ps(a, b);
                else
                    return addOrderedAVX512(a, b);
            };
            alignas(64) float lt_tmp[kRegLt ? 1 : FixedR][2][16];
            bool tot_init = !is_first_group;

            for (int bi0 = 0; bi0 < panel_len; bi0 += k_tile_bpt)
            {
                const int bi_end = std::min(bi0 + k_tile_bpt, panel_len);
                __m512 fp0[FixedR], fp1[FixedR];
#pragma GCC unroll 6
                for (int r = 0; r < FixedR; ++r)
                {
                    fp0[r] = _mm512_setzero_ps();
                    fp1[r] = _mm512_setzero_ps();
                }

                for (int bi = bi0; bi < bi_end; ++bi)
                {
                    const HalfBlock &blk = half_panel[bi];
                    __m512i d0[FixedR], d1[FixedR];
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512i init = HasBias ? _mm512_set1_epi32(b0_tile[bi][r]) : _mm512_setzero_si512();
                        d0[r] = init;
                        d1[r] = init;
                    }
#pragma GCC unroll 4
                    for (int g = 0; g < 4; ++g)
                    {
                        const __m512i w0 = _mm512_load_si512(blk.q[g][0]);
                        const __m512i w1 = _mm512_load_si512(blk.q[g][1]);
#pragma GCC unroll 6
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m512i va = _mm512_set1_epi32(a_tile[bi][r][g]);
                            d0[r] = _mm512_dpbusd_epi32(d0[r], w0, va);
                            d1[r] = _mm512_dpbusd_epi32(d1[r], w1, va);
                        }
                    }
                    __m512 lt0[kRegLt ? FixedR : 1], lt1[kRegLt ? FixedR : 1];
                    {
                        const __m512 sl0 = _mm512_load_ps(blk.scale_low[0]);
                        const __m512 sl1 = _mm512_load_ps(blk.scale_low[1]);
#pragma GCC unroll 6
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m512 v0 = _mm512_mul_ps(sl0, _mm512_cvtepi32_ps(d0[r]));
                            const __m512 v1 = _mm512_mul_ps(sl1, _mm512_cvtepi32_ps(d1[r]));
                            if constexpr (kRegLt)
                            {
                                lt0[r] = v0;
                                lt1[r] = v1;
                            }
                            else
                            {
                                _mm512_store_ps(lt_tmp[r][0], v0);
                                _mm512_store_ps(lt_tmp[r][1], v1);
                            }
                        }
                    }
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m512i init = HasBias ? _mm512_set1_epi32(b1_tile[bi][r]) : _mm512_setzero_si512();
                        d0[r] = init;
                        d1[r] = init;
                    }
#pragma GCC unroll 4
                    for (int g = 4; g < 8; ++g)
                    {
                        const __m512i w0 = _mm512_load_si512(blk.q[g][0]);
                        const __m512i w1 = _mm512_load_si512(blk.q[g][1]);
#pragma GCC unroll 6
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m512i va = _mm512_set1_epi32(a_tile[bi][r][g]);
                            d0[r] = _mm512_dpbusd_epi32(d0[r], w0, va);
                            d1[r] = _mm512_dpbusd_epi32(d1[r], w1, va);
                        }
                    }

                    const __m512 sh0 = _mm512_load_ps(blk.scale_high[0]);
                    const __m512 sh1 = _mm512_load_ps(blk.scale_high[1]);
                    auto get_lt0 = [&](int r) __attribute__((always_inline)) -> __m512 {
                        if constexpr (kRegLt) return lt0[r];
                        else return _mm512_load_ps(lt_tmp[r][0]);
                    };
                    auto get_lt1 = [&](int r) __attribute__((always_inline)) -> __m512 {
                        if constexpr (kRegLt) return lt1[r];
                        else return _mm512_load_ps(lt_tmp[r][1]);
                    };
                    if constexpr (ExtraKind == DualScaleExtraKind::None)
                    {
#pragma GCC unroll 6
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m512 va = _mm512_set1_ps(sa_tile[bi][r]);
                            const __m512 c0 = _mm512_mul_ps(va, _mm512_add_ps(
                                get_lt0(r), _mm512_mul_ps(sh0, _mm512_cvtepi32_ps(d0[r]))));
                            const __m512 c1 = _mm512_mul_ps(va, _mm512_add_ps(
                                get_lt1(r), _mm512_mul_ps(sh1, _mm512_cvtepi32_ps(d1[r]))));
                            fp0[r] = add_fn(fp0[r], c0);
                            fp1[r] = add_fn(fp1[r], c1);
                        }
                    }
                    else if constexpr (ExtraKind == DualScaleExtraKind::Q2KEmin)
                    {
                        const __m512 el0 = _mm512_load_ps(blk.emin_low[0]);
                        const __m512 el1 = _mm512_load_ps(blk.emin_low[1]);
                        const __m512 eh0 = _mm512_load_ps(blk.emin_high[0]);
                        const __m512 eh1 = _mm512_load_ps(blk.emin_high[1]);
#pragma GCC unroll 6
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m512 va = _mm512_set1_ps(sa_tile[bi][r]);
                            const __m512 vf0 = _mm512_set1_ps(f0_tile[bi][r]);
                            const __m512 vf1 = _mm512_set1_ps(f1_tile[bi][r]);
                            __m512 c0 = _mm512_mul_ps(va, _mm512_add_ps(
                                get_lt0(r), _mm512_mul_ps(sh0, _mm512_cvtepi32_ps(d0[r]))));
                            __m512 c1 = _mm512_mul_ps(va, _mm512_add_ps(
                                get_lt1(r), _mm512_mul_ps(sh1, _mm512_cvtepi32_ps(d1[r]))));
                            c0 = _mm512_add_ps(c0, _mm512_mul_ps(va, _mm512_add_ps(
                                _mm512_mul_ps(el0, vf0), _mm512_mul_ps(eh0, vf1))));
                            c1 = _mm512_add_ps(c1, _mm512_mul_ps(va, _mm512_add_ps(
                                _mm512_mul_ps(el1, vf0), _mm512_mul_ps(eh1, vf1))));
                            fp0[r] = add_fn(fp0[r], c0);
                            fp1[r] = add_fn(fp1[r], c1);
                        }
                    }
                    else
                    {
                        const __m512 sl0 = _mm512_load_ps(blk.scale_low[0]);
                        const __m512 sl1 = _mm512_load_ps(blk.scale_low[1]);
                        const __m512i sb = _mm512_set1_epi32(static_cast<int>(0x80000000u));
#pragma GCC unroll 6
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m512 va = _mm512_set1_ps(sa_tile[bi][r]);
                            const auto &qf = qf_tile[bi][r];
                            __m512 c0 = _mm512_mul_ps(va, _mm512_add_ps(
                                get_lt0(r), _mm512_mul_ps(sh0, _mm512_cvtepi32_ps(d0[r]))));
                            __m512 c1 = _mm512_mul_ps(va, _mm512_add_ps(
                                get_lt1(r), _mm512_mul_ps(sh1, _mm512_cvtepi32_ps(d1[r]))));
                            const __m512i q0 = _mm512_castps_si512(_mm512_set1_ps(qf[0]));
                            const __m512i q1 = _mm512_castps_si512(_mm512_set1_ps(qf[1]));
                            const __m512 d_lo0 = _mm512_mul_ps(_mm512_add_ps(
                                _mm512_castsi512_ps(_mm512_mask_xor_epi32(q0, blk.iq1m_neg[0][0], q0, sb)),
                                _mm512_castsi512_ps(_mm512_mask_xor_epi32(q1, blk.iq1m_neg[1][0], q1, sb))), sl0);
                            const __m512 d_lo1 = _mm512_mul_ps(_mm512_add_ps(
                                _mm512_castsi512_ps(_mm512_mask_xor_epi32(q0, blk.iq1m_neg[0][1], q0, sb)),
                                _mm512_castsi512_ps(_mm512_mask_xor_epi32(q1, blk.iq1m_neg[1][1], q1, sb))), sl1);
                            const __m512i q2 = _mm512_castps_si512(_mm512_set1_ps(qf[2]));
                            const __m512i q3 = _mm512_castps_si512(_mm512_set1_ps(qf[3]));
                            const __m512 d_hi0 = _mm512_mul_ps(_mm512_add_ps(
                                _mm512_castsi512_ps(_mm512_mask_xor_epi32(q2, blk.iq1m_neg[2][0], q2, sb)),
                                _mm512_castsi512_ps(_mm512_mask_xor_epi32(q3, blk.iq1m_neg[3][0], q3, sb))), sh0);
                            const __m512 d_hi1 = _mm512_mul_ps(_mm512_add_ps(
                                _mm512_castsi512_ps(_mm512_mask_xor_epi32(q2, blk.iq1m_neg[2][1], q2, sb)),
                                _mm512_castsi512_ps(_mm512_mask_xor_epi32(q3, blk.iq1m_neg[3][1], q3, sb))), sh1);
                            c0 = _mm512_add_ps(c0, _mm512_mul_ps(va, _mm512_add_ps(d_lo0, d_hi0)));
                            c1 = _mm512_add_ps(c1, _mm512_mul_ps(va, _mm512_add_ps(d_lo1, d_hi1)));
                            fp0[r] = add_fn(fp0[r], c0);
                            fp1[r] = add_fn(fp1[r], c1);
                        }
                    }
                }

                const bool do_zero_tail = append_zero_tail && (bi_end >= panel_len);
                const __m512 z0 = _mm512_setzero_ps();
                if (!tot_init)
                {
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        if (!SafeAdd && r >= live_r)
                            continue;
                        __m512 o0 = fp0[r];
                        __m512 o1 = fp1[r];
                        if (do_zero_tail)
                        {
                            o0 = add_fn(o0, z0);
                            o1 = add_fn(o1, z0);
                        }
                        _mm512_store_ps(half_out[r] + 0, o0);
                        _mm512_store_ps(half_out[r] + 16, o1);
                    }
                    tot_init = true;
                }
                else
                {
#pragma GCC unroll 6
                    for (int r = 0; r < FixedR; ++r)
                    {
                        if (!SafeAdd && r >= live_r)
                            continue;
                        __m512 o0 = add_fn(_mm512_load_ps(half_out[r] + 0), fp0[r]);
                        __m512 o1 = add_fn(_mm512_load_ps(half_out[r] + 16), fp1[r]);
                        if (do_zero_tail)
                        {
                            o0 = add_fn(o0, z0);
                            o1 = add_fn(o1, z0);
                        }
                        _mm512_store_ps(half_out[r] + 0, o0);
                        _mm512_store_ps(half_out[r] + 16, o1);
                    }
                }
            }
            (void)live_r;
            (void)b0_tile;
            (void)b1_tile;
            (void)f0_tile;
            (void)f1_tile;
            (void)qf_tile;
        }

        template <bool HasBias, DualScaleExtraKind ExtraKind, typename HalfBlock>
        inline void consumeDualScaleHalfPanelTilePrepackedFusedBptAVX512(
            const HalfBlock *half_panel,
            int panel_len,
            const int32_t (*a_tile)[6][8],
            const float (*sa_tile)[6],
            const int32_t (*b0_tile)[6],
            const int32_t (*b1_tile)[6],
            const float (*f0_tile)[6],
            const float (*f1_tile)[6],
            const std::array<float, 4> (*qf_tile)[6],
            float (*half_out)[32],
            bool is_first_group,
            int k_tile_bpt,
            bool append_zero_tail,
            bool panel_scales_safe,
            int lr,
            bool tile_inputs_preverified = false) noexcept
        {
            const bool safe_add = tile_inputs_preverified ||
                (panel_scales_safe &&
                 areDualTileInputsSafeAVX512<ExtraKind>(panel_len, lr, sa_tile, f0_tile, f1_tile, qf_tile, half_out, !is_first_group));
            if (__builtin_expect(safe_add, 1))
            {
                switch (lr)
                {
                case 6: consumeDualScaleHalfPanelTilePrepackedFusedBptBodyAVX512<HasBias, ExtraKind, true, 6>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                case 5: consumeDualScaleHalfPanelTilePrepackedFusedBptBodyAVX512<HasBias, ExtraKind, true, 5>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                case 4: consumeDualScaleHalfPanelTilePrepackedFusedBptBodyAVX512<HasBias, ExtraKind, true, 4>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                case 3: consumeDualScaleHalfPanelTilePrepackedFusedBptBodyAVX512<HasBias, ExtraKind, true, 3>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                case 2: consumeDualScaleHalfPanelTilePrepackedFusedBptBodyAVX512<HasBias, ExtraKind, true, 2>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                default: consumeDualScaleHalfPanelTilePrepackedFusedBptBodyAVX512<HasBias, ExtraKind, true, 1>(half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile, half_out, is_first_group, k_tile_bpt, append_zero_tail); break;
                }
            }
            else
            {
                consumeDualScaleHalfPanelTilePrepackedFusedBptBodyAVX512<HasBias, ExtraKind, false, 6>(
                    half_panel, panel_len, a_tile, sa_tile, b0_tile, b1_tile, f0_tile, f1_tile, qf_tile,
                    half_out, is_first_group, k_tile_bpt, append_zero_tail, lr);
            }
        }

        template <PanelCodebookKind Kind>
        __attribute__((noinline)) void runDualScaleHalfBandEngineAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkCols],
            float *dst_band,
            size_t dst_ldc,
            const float *bias_chunk,
            int chunk,
            int kb_range_start,
            int k_blocks,
            int k_tiles,
            int bpt,
            int cols_in_chunk,
            const int16_t *const *low_sum_ptrs,
            const float *const *scale_ptrs,
            const std::array<int16_t, 4> *const *qsums_ptrs,
            bool use_nt_store,
            const PrepackedAVX512InputView *prepacked_a = nullptr) noexcept
        {
            constexpr int Center =
                (Kind == PanelCodebookKind::Q6_K)  ? 32 :
                (Kind == PanelCodebookKind::Q3_K)  ? 4  :
                (Kind == PanelCodebookKind::Q2_K)  ? 0  :
                (Kind == PanelCodebookKind::IQ1_M) ? 1  : 128;
            constexpr DualScaleExtraKind ExtraKind =
                (Kind == PanelCodebookKind::Q2_K)  ? DualScaleExtraKind::Q2KEmin :
                (Kind == PanelCodebookKind::IQ1_M) ? DualScaleExtraKind::IQ1MSigns :
                                                     DualScaleExtraKind::None;
            using HalfBlock = std::conditional_t<
                ExtraKind == DualScaleExtraKind::Q2KEmin,
                DualScaleQ2KHalfPanelBlockAVX512,
                std::conditional_t<
                    ExtraKind == DualScaleExtraKind::IQ1MSigns,
                    DualScaleIQ1MHalfPanelBlockAVX512,
                    DualScaleHalfPanelBlockAVX512>>;
            constexpr bool IsExtra = (ExtraKind == DualScaleExtraKind::Q2KEmin);
            constexpr int kMaxD = IsExtra ? kMaxExtraPanelDepth : kMaxPanelDepth;
            const int kb_range_end = kb_range_start + k_blocks;
            const bool use_prepacked =
                (prepacked_a != nullptr &&
                 prepacked_a->a_q8 != nullptr &&
                 prepacked_a->sa != nullptr &&
                 prepacked_a->total_rows >= strip_rows &&
                 prepacked_a->k_blocks >= kb_range_end &&
                 (Center == 0 || (prepacked_a->ds_center == Center &&
                                  prepacked_a->ds_bias0 != nullptr &&
                                  prepacked_a->ds_bias1 != nullptr)) &&
                 (ExtraKind != DualScaleExtraKind::Q2KEmin ||
                  (prepacked_a->f0 != nullptr && prepacked_a->f1 != nullptr)) &&
                 (ExtraKind != DualScaleExtraKind::IQ1MSigns || prepacked_a->qf != nullptr));

            const auto &cache = avx512_cache_plan::detectedCacheSizesAVX512();
            const bool smt_contended = avx512_cache_plan::isAVX512SmtContended();
            const auto plan = avx512_cache_plan::computeAVX512CacheTilingPlan(
                cache, k_blocks, /*is_dual_scale=*/true, /*is_extra_panel_block=*/IsExtra,
                smt_contended);
            const auto stream_pf = avx512_cache_plan::computePanelStreamPrefetchAVX512(cache, smt_contended);
            const int slice_depth = (use_prepacked && cache.l1d_bytes >= size_t{48u * 1024u})
                ? std::min(kMaxD, std::max(16, plan.k_slice_depth))
                : std::clamp(plan.k_slice_depth, 8, kMaxD);
            const size_t eff_l2 = std::max<size_t>(size_t{256u * 1024u}, cache.l2_bytes);
            const size_t per_row_slice_bytes = static_cast<size_t>(slice_depth) * 44u + 32u * sizeof(float);
            const int slice_l2_band = (static_cast<int>((eff_l2 / 2u) / per_row_slice_bytes) / 6) * 6;
            const int outer_band = std::clamp(slice_l2_band, std::max(12, plan.outer_band_rows), 516);
            const int num_halves = (cols_in_chunk > 32) ? 2 : 1;
            const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
            const size_t col_offset = static_cast<size_t>(chunk) * 64u;

            const float *const *eff_scale_ptrs = scale_ptrs;
            const int16_t *const *eff_low_ptrs = low_sum_ptrs;
            const std::array<int16_t, 4> *const *eff_qsums_ptrs = qsums_ptrs;
            if (!use_prepacked)
            {
                if (!eff_scale_ptrs)
                {
                    thread_local std::vector<float> fallback_ds_scales;
                    thread_local std::vector<const float *> fallback_ds_scale_ptrs;
                    const size_t total_row_kb = static_cast<size_t>(kb_range_end);
                    const size_t need = static_cast<size_t>(strip_rows) * total_row_kb;
                    if (fallback_ds_scales.size() < need)
                        fallback_ds_scales.resize(need);
                    if (fallback_ds_scale_ptrs.size() < static_cast<size_t>(strip_rows))
                        fallback_ds_scale_ptrs.resize(static_cast<size_t>(strip_rows));
                    for (int r = 0; r < strip_rows; ++r)
                    {
                        float *dst = fallback_ds_scales.data() + static_cast<size_t>(r) * total_row_kb;
                        const Q8_1Block *src = row_ptrs[r];
                        for (int kb = kb_range_start; kb < kb_range_end; ++kb)
                            dst[kb] = nativeQuantisedFP16ScaleToFP32(src[kb].d);
                        fallback_ds_scale_ptrs[static_cast<size_t>(r)] = dst;
                    }
                    eff_scale_ptrs = fallback_ds_scale_ptrs.data();
                }

                if constexpr (ExtraKind != DualScaleExtraKind::IQ1MSigns)
                {
                    if (!eff_low_ptrs)
                    {
                        thread_local std::vector<int16_t> fallback_low_sums;
                        thread_local std::vector<const int16_t *> fallback_low_ptrs;
                        const size_t total_row_kb = static_cast<size_t>(kb_range_end);
                        const size_t need = static_cast<size_t>(strip_rows) * total_row_kb;
                        if (fallback_low_sums.size() < need)
                            fallback_low_sums.resize(need);
                        if (fallback_low_ptrs.size() < static_cast<size_t>(strip_rows))
                            fallback_low_ptrs.resize(static_cast<size_t>(strip_rows));
                        for (int r = 0; r < strip_rows; ++r)
                        {
                            int16_t *dst = fallback_low_sums.data() + static_cast<size_t>(r) * total_row_kb;
                            const Q8_1Block *src = row_ptrs[r];
                            for (int kb = kb_range_start; kb < kb_range_end; ++kb)
                                dst[kb] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(src[kb]));
                            fallback_low_ptrs[static_cast<size_t>(r)] = dst;
                        }
                        eff_low_ptrs = fallback_low_ptrs.data();
                    }
                }

                if constexpr (ExtraKind == DualScaleExtraKind::IQ1MSigns)
                {
                    if (!eff_qsums_ptrs)
                    {
                        thread_local std::vector<std::array<int16_t, 4>> fallback_qsums;
                        thread_local std::vector<const std::array<int16_t, 4> *> fallback_qsums_ptrs;
                        const size_t total_row_kb = static_cast<size_t>(kb_range_end);
                        const size_t need = static_cast<size_t>(strip_rows) * total_row_kb;
                        if (fallback_qsums.size() < need)
                            fallback_qsums.resize(need);
                        if (fallback_qsums_ptrs.size() < static_cast<size_t>(strip_rows))
                            fallback_qsums_ptrs.resize(static_cast<size_t>(strip_rows));
                        for (int r = 0; r < strip_rows; ++r)
                        {
                            auto *dst = fallback_qsums.data() + static_cast<size_t>(r) * total_row_kb;
                            const Q8_1Block *src = row_ptrs[r];
                            for (int kb = kb_range_start; kb < kb_range_end; ++kb)
                            {
                                const auto qs = activationQuarterSums(src[kb].qs);
                                dst[kb] = {
                                    static_cast<int16_t>(qs[0]), static_cast<int16_t>(qs[1]),
                                    static_cast<int16_t>(qs[2]), static_cast<int16_t>(qs[3])
                                };
                            }
                            fallback_qsums_ptrs[static_cast<size_t>(r)] = dst;
                        }
                        eff_qsums_ptrs = fallback_qsums_ptrs.data();
                    }
                }
            }

            alignas(64) HalfBlock panel_h[kMaxD];
            thread_local std::vector<AlignedHalfRowAVX512> ds_half_out_vec;
            thread_local std::vector<AlignedHalfRowAVX512> ds_half_part_vec;
            const int alloc_rows = std::min(strip_rows, outer_band);
            const int alloc_rows_pad = use_prepacked ? (((alloc_rows + 5) / 6) * 6) : alloc_rows;
            if (ds_half_out_vec.size() < static_cast<size_t>(alloc_rows_pad))
                ds_half_out_vec.resize(static_cast<size_t>(alloc_rows_pad));
            auto *const half_out = reinterpret_cast<float (*)[32]>(ds_half_out_vec.data());

            for (int r0 = 0; r0 < strip_rows; r0 += outer_band)
            {
                const int br = std::min(outer_band, strip_rows - r0);
                const Q8_1Block *const *band_rows_ptr = row_ptrs ? (row_ptrs + r0) : nullptr;
                const int16_t *const *band_lows_ptr = eff_low_ptrs ? (eff_low_ptrs + r0) : nullptr;
                const float *const *band_scales_ptr = eff_scale_ptrs ? (eff_scale_ptrs + r0) : nullptr;
                const std::array<int16_t, 4> *const *band_qsums_ptr = eff_qsums_ptrs ? (eff_qsums_ptrs + r0) : nullptr;
                float *const band_dst = dst_band ? (dst_band + static_cast<size_t>(r0) * dst_ldc) : nullptr;
                float (*const band_out)[kPanelChunkCols] = out_buf ? (out_buf + r0) : nullptr;
                const int br_tiles = (br + 5) / 6;

                for (int zh = 0; zh < num_halves; ++zh)
                {
                    const bool k_count_safe = (k_blocks <= 65536);
                    auto consume_slice = [&](int len, int kb_begin_local, float (*dst_h)[32], PanelAccumMode mode, bool &accum_panels_safe) {
                        if (use_prepacked)
                        {
                            const bool panel_safe = areDualPanelScalesSafeAVX512<ExtraKind>(panel_h, len);
                            if (mode == PanelAccumMode::Write)
                                accum_panels_safe = k_count_safe && panel_safe;
                            else
                                accum_panels_safe = accum_panels_safe && panel_safe;
                            const uint8_t *const tile_safe_arr = prepacked_a->tile_inputs_safe;
                            const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
                            for (int t = 0; t < br_tiles; ++t)
                            {
                                const int gt = (r0 / 6) + t + prepacked_a->row_tile_offset;
                                const size_t blk_off = static_cast<size_t>(gt) * pk_stride + static_cast<size_t>(kb_begin_local);
                                const auto *a_t = reinterpret_cast<const int32_t (*)[6][8]>(prepacked_a->a_q8 + blk_off * 48u);
                                const auto *sa_t = reinterpret_cast<const float (*)[6]>(prepacked_a->sa + blk_off * 6u);
                                const auto *b0_t = (Center != 0)
                                    ? reinterpret_cast<const int32_t (*)[6]>(prepacked_a->ds_bias0 + blk_off * 6u)
                                    : nullptr;
                                const auto *b1_t = (Center != 0)
                                    ? reinterpret_cast<const int32_t (*)[6]>(prepacked_a->ds_bias1 + blk_off * 6u)
                                    : nullptr;
                                const auto *f0_t = (ExtraKind == DualScaleExtraKind::Q2KEmin)
                                    ? reinterpret_cast<const float (*)[6]>(prepacked_a->f0 + blk_off * 6u)
                                    : nullptr;
                                const auto *f1_t = (ExtraKind == DualScaleExtraKind::Q2KEmin)
                                    ? reinterpret_cast<const float (*)[6]>(prepacked_a->f1 + blk_off * 6u)
                                    : nullptr;
                                const auto *qf_t = (ExtraKind == DualScaleExtraKind::IQ1MSigns)
                                    ? reinterpret_cast<const std::array<float, 4> (*)[6]>(prepacked_a->qf + blk_off * 6u)
                                    : nullptr;
                                const int lr = std::min(6, br - t * 6);
                                const bool tile_preverified = accum_panels_safe && tile_safe_arr != nullptr && (tile_safe_arr[gt] != 0u);
                                consumeDualScaleHalfPanelTilePrepackedAVX512<(Center != 0), ExtraKind>(
                                    panel_h, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t, dst_h + t * 6, mode, panel_safe, lr, tile_preverified);
                            }
                            return;
                        }
                        if (ordered)
                        {
                            consumeDualScaleHalfPanelRowsAVX512<true, Center, ExtraKind>(
                                panel_h, len, band_rows_ptr, band_lows_ptr, band_scales_ptr,
                                band_qsums_ptr, br, kb_begin_local, dst_h, mode);
                        }
                        else
                        {
                            consumeDualScaleHalfPanelRowsAVX512<false, Center, ExtraKind>(
                                panel_h, len, band_rows_ptr, band_lows_ptr, band_scales_ptr,
                                band_qsums_ptr, br, kb_begin_local, dst_h, mode);
                        }
                    };

                    const int parts = std::max(1, k_tiles);
                    const bool can_fuse_small_bpt = (use_prepacked && k_tiles > 1 && bpt > 0 && bpt < slice_depth && k_blocks > 0);
                    if (can_fuse_small_bpt)
                    {
                        const int fused_kb_end = std::min(kb_range_end, kb_range_start + parts * bpt);
                        const int active_parts = (fused_kb_end - kb_range_start + bpt - 1) / bpt;
                        const bool has_empty_tail = (active_parts < parts);
                        const int group_blocks = std::max(bpt, (slice_depth / bpt) * bpt);
                        const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
                        const uint8_t *const tile_safe_arr = prepacked_a->tile_inputs_safe;
                        bool all_panels_safe = k_count_safe;
                        for (int kb = kb_range_start; kb < fused_kb_end; kb += group_blocks)
                        {
                            const int end = std::min(kb + group_blocks, fused_kb_end);
                            const bool is_first = (kb == kb_range_start);
                            const bool append_z = ordered && has_empty_tail && (end >= fused_kb_end);
                            packDualScaleHalfPanelAVX512<Kind>(packed, chunk, zh, kb, end, stream_pf.l1_blocks, panel_h, stream_pf.l2_blocks);
                            const bool panel_safe = areDualPanelScalesSafeAVX512<ExtraKind>(panel_h, end - kb);
                            all_panels_safe = all_panels_safe && panel_safe;
                            for (int t = 0; t < br_tiles; ++t)
                            {
                                const int gt = (r0 / 6) + t + prepacked_a->row_tile_offset;
                                const size_t blk_off = static_cast<size_t>(gt) * pk_stride + static_cast<size_t>(kb);
                                const auto *a_t = reinterpret_cast<const int32_t (*)[6][8]>(prepacked_a->a_q8 + blk_off * 48u);
                                const auto *sa_t = reinterpret_cast<const float (*)[6]>(prepacked_a->sa + blk_off * 6u);
                                const auto *b0_t = (Center != 0)
                                    ? reinterpret_cast<const int32_t (*)[6]>(prepacked_a->ds_bias0 + blk_off * 6u)
                                    : nullptr;
                                const auto *b1_t = (Center != 0)
                                    ? reinterpret_cast<const int32_t (*)[6]>(prepacked_a->ds_bias1 + blk_off * 6u)
                                    : nullptr;
                                const auto *f0_t = (ExtraKind == DualScaleExtraKind::Q2KEmin)
                                    ? reinterpret_cast<const float (*)[6]>(prepacked_a->f0 + blk_off * 6u)
                                    : nullptr;
                                const auto *f1_t = (ExtraKind == DualScaleExtraKind::Q2KEmin)
                                    ? reinterpret_cast<const float (*)[6]>(prepacked_a->f1 + blk_off * 6u)
                                    : nullptr;
                                const auto *qf_t = (ExtraKind == DualScaleExtraKind::IQ1MSigns)
                                    ? reinterpret_cast<const std::array<float, 4> (*)[6]>(prepacked_a->qf + blk_off * 6u)
                                    : nullptr;
                                const int lr = std::min(6, br - t * 6);
                                const bool tile_preverified = all_panels_safe && tile_safe_arr != nullptr && (tile_safe_arr[gt] != 0u);
                                consumeDualScaleHalfPanelTilePrepackedFusedBptAVX512<(Center != 0), ExtraKind>(
                                    panel_h, end - kb, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                                    half_out + t * 6, is_first, bpt, append_z, panel_safe, lr, tile_preverified);
                            }
                        }
                        publishHalfBandAVX512(
                            half_out, br, zh, band_out, band_dst, dst_ldc, bias_chunk,
                            col_offset, cols_in_chunk, use_nt_store);
                        continue;
                    }
                    bool half_out_panels_safe = k_count_safe;
                    for (int kt = 0; kt < parts; ++kt)
                    {
                        const int kb_start = (k_tiles <= 1) ? kb_range_start : std::min(kb_range_start + kt * bpt, kb_range_end);
                        const int kb_end = (k_tiles <= 1) ? kb_range_end : std::min(kb_start + bpt, kb_range_end);
                        if (kb_start >= kb_end)
                        {
                            if (kt == 0)
                            {
                                for (int r = 0; r < br; ++r)
                                    std::memset(half_out[r], 0, 32u * sizeof(float));
                                half_out_panels_safe = k_count_safe;
                            }
                            else if (ordered)
                            {
                                const __m512 z = _mm512_setzero_ps();
                                for (int r = 0; r < br; ++r)
                                {
                                    _mm512_store_ps(half_out[r] + 0, addOrderedAVX512(_mm512_load_ps(half_out[r] + 0), z));
                                    _mm512_store_ps(half_out[r] + 16, addOrderedAVX512(_mm512_load_ps(half_out[r] + 16), z));
                                }
                            }
                            continue;
                        }
                        const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= slice_depth);
                        if (kt == 0 || can_fold_direct)
                        {
                            for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                            {
                                const int end = std::min(kb + slice_depth, kb_end);
                                packDualScaleHalfPanelAVX512<Kind>(packed, chunk, zh, kb, end, stream_pf.l1_blocks, panel_h, stream_pf.l2_blocks);
                                const PanelAccumMode mode = can_fold_direct
                                    ? PanelAccumMode::FoldOrdered
                                    : ((kb > kb_start) ? PanelAccumMode::Accumulate : PanelAccumMode::Write);
                                consume_slice(end - kb, kb, half_out, mode, half_out_panels_safe);
                            }
                        }
                        else
                        {
                            const int br_pad = use_prepacked ? (br_tiles * 6) : br;
                            if (ds_half_part_vec.size() < static_cast<size_t>(br_pad))
                                ds_half_part_vec.resize(static_cast<size_t>(br_pad));
                            auto *const half_part = reinterpret_cast<float (*)[32]>(ds_half_part_vec.data());
                            bool half_part_panels_safe = k_count_safe;
                            for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                            {
                                const int end = std::min(kb + slice_depth, kb_end);
                                packDualScaleHalfPanelAVX512<Kind>(packed, chunk, zh, kb, end, stream_pf.l1_blocks, panel_h, stream_pf.l2_blocks);
                                consume_slice(end - kb, kb, half_part,
                                              (kb > kb_start) ? PanelAccumMode::Accumulate : PanelAccumMode::Write,
                                              half_part_panels_safe);
                            }
                            half_out_panels_safe = half_out_panels_safe && half_part_panels_safe;
                            for (int r = 0; r < br; ++r)
                            {
                                const __m512 a0 = _mm512_load_ps(half_out[r] + 0);
                                const __m512 b0 = _mm512_load_ps(half_part[r] + 0);
                                const __m512 a1 = _mm512_load_ps(half_out[r] + 16);
                                const __m512 b1 = _mm512_load_ps(half_part[r] + 16);
                                _mm512_store_ps(half_out[r] + 0, addOrderedAVX512(a0, b0));
                                _mm512_store_ps(half_out[r] + 16, addOrderedAVX512(a1, b1));
                            }
                        }
                    }

                    publishHalfBandAVX512(
                        half_out, br, zh, band_out, band_dst, dst_ldc, bias_chunk,
                        col_offset, cols_in_chunk, use_nt_store);
                }
            }
        }

        /** @brief Internal unified dispatcher shared by strip, K-range, and contiguous-band entrypoints. */
        inline bool dispatchCodebookHalfBandEngineAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkCols],
            float *dst_band,
            size_t dst_ldc,
            const float *bias_chunk,
            int chunk,
            int kb_range_start,
            int k_blocks,
            int k_tiles,
            int bpt,
            int cols_in_chunk,
            const int16_t *const *low_sum_ptrs,
            const float *const *scale_ptrs,
            bool use_nt_store,
            const int16_t *const *q5_sum_ptrs = nullptr,
            const std::array<int16_t, 4> *const *qsums_ptrs = nullptr,
            const float *const *ssa_ptrs = nullptr,
            const float *const *sf_ptrs = nullptr,
            const PrepackedAVX512InputView *prepacked_a = nullptr) noexcept
        {
            switch (classifyCodebookPanelAVX512(packed))
            {
#define LLAMINAR_AVX512_SS_CASE(K) \
            case PanelCodebookKind::K: \
                runSingleScaleHalfBandEngineAVX512<PanelCodebookKind::K>( \
                    packed, row_ptrs, strip_rows, out_buf, dst_band, dst_ldc, bias_chunk, \
                    chunk, kb_range_start, k_blocks, k_tiles, bpt, cols_in_chunk, scale_ptrs, q5_sum_ptrs, \
                    ssa_ptrs, sf_ptrs, use_nt_store, prepacked_a); \
                return true
#define LLAMINAR_AVX512_DS_CASE(K) \
            case PanelCodebookKind::K: \
                runDualScaleHalfBandEngineAVX512<PanelCodebookKind::K>( \
                    packed, row_ptrs, strip_rows, out_buf, dst_band, dst_ldc, bias_chunk, \
                    chunk, kb_range_start, k_blocks, k_tiles, bpt, cols_in_chunk, low_sum_ptrs, scale_ptrs, \
                    qsums_ptrs, use_nt_store, prepacked_a); \
                return true
            LLAMINAR_AVX512_SS_CASE(Q8_Direct);
            LLAMINAR_AVX512_SS_CASE(Q4_K);
            LLAMINAR_AVX512_SS_CASE(Q5_K);
            LLAMINAR_AVX512_SS_CASE(IQ4_XS);
            LLAMINAR_AVX512_SS_CASE(IQ4_NL);
            LLAMINAR_AVX512_SS_CASE(Q4_0);
            LLAMINAR_AVX512_SS_CASE(Q4_1);
            LLAMINAR_AVX512_SS_CASE(Q2_0);
            LLAMINAR_AVX512_SS_CASE(Q5_0);
            LLAMINAR_AVX512_SS_CASE(Q5_1);
            LLAMINAR_AVX512_SS_CASE(MXFP4);
            LLAMINAR_AVX512_SS_CASE(IQ3_S);
            LLAMINAR_AVX512_SS_CASE(IQ3_XXS);
            LLAMINAR_AVX512_SS_CASE(IQ2_XXS);
            LLAMINAR_AVX512_SS_CASE(IQ1_S);
            LLAMINAR_AVX512_DS_CASE(Q6_K);
            LLAMINAR_AVX512_DS_CASE(Q3_K);
            LLAMINAR_AVX512_DS_CASE(Q2_K);
            LLAMINAR_AVX512_DS_CASE(IQ2_S);
            LLAMINAR_AVX512_DS_CASE(IQ2_XS);
            LLAMINAR_AVX512_DS_CASE(IQ1_M);
#undef LLAMINAR_AVX512_SS_CASE
#undef LLAMINAR_AVX512_DS_CASE
            case PanelCodebookKind::None:
                return false;
            }
            return false;
        }

        /**
         * @brief Unified 0-ULP AVX-512 panel dispatcher for indexed rows across all 23 codebooks.
         */
        inline bool runCodebookStripChunkPanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkCols],
            int chunk,
            int k_blocks,
            int k_tiles,
            int bpt,
            const int16_t *const *low_sum_ptrs = nullptr,
            const float *const *scale_ptrs = nullptr,
            int kb_range_start = 0,
            int cols_in_chunk = kPanelChunkCols,
            const PrepackedAVX512InputView *prepacked_a = nullptr) noexcept
        {
            if (strip_rows <= 0 || cols_in_chunk <= 0)
                return true;
            return dispatchCodebookHalfBandEngineAVX512(
                packed, row_ptrs, strip_rows, out_buf, nullptr, 0, nullptr,
                chunk, kb_range_start, k_blocks, k_tiles, bpt, cols_in_chunk,
                low_sum_ptrs, scale_ptrs, /*use_nt_store=*/false,
                nullptr, nullptr, nullptr, nullptr, prepacked_a);
        }

        /**
         * @brief Contiguous K-range indexed-row AVX-512 panel runner for grouped MoE / split-K strips.
         */
        inline bool runCodebookStripChunkKRangePanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkCols],
            int chunk,
            int kb_start,
            int kb_end,
            int cols_in_chunk = kPanelChunkCols,
            const PrepackedAVX512InputView *prepacked_a = nullptr) noexcept
        {
            const int k_span = kb_end - kb_start;
            if (strip_rows <= 0 || cols_in_chunk <= 0)
                return true;
            if (k_span <= 0)
            {
                for (int r = 0; r < strip_rows; ++r)
                    std::memset(out_buf[r], 0, static_cast<size_t>(cols_in_chunk) * sizeof(float));
                return true;
            }
            return dispatchCodebookHalfBandEngineAVX512(
                packed, row_ptrs, strip_rows, out_buf, nullptr, 0, nullptr,
                chunk, kb_start, k_span, /*k_tiles=*/1, /*bpt=*/k_span, cols_in_chunk,
                nullptr, nullptr, /*use_nt_store=*/false, nullptr, nullptr, nullptr, nullptr, prepacked_a);
        }

        /**
         * @brief Contiguous dense-band 0-ULP AVX-512 panel runner with direct bias & optional NT-store epilogue.
         *
         * Writes each L1d-bounded 32-column half directly into @p dst_band with zero intermediate
         * heap output buffer and optional `_mm512_stream_ps` non-temporal stores.
         */
        inline void runCodebookContiguousBandPanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *A_q8_band,
            const int16_t *low_band,
            const float *scale_band,
            int band_rows,
            int k_blocks,
            float *dst_band,
            size_t dst_ldc,
            const float *bias_chunk,
            int chunk,
            int k_tiles,
            int bpt,
            int cols_in_chunk,
            bool use_nt_store = false,
            const int16_t *q5_sum_band = nullptr,
            const std::array<int16_t, 4> *qsums_band = nullptr,
            const float *ssa_band = nullptr,
            const float *sf_band = nullptr,
            const PrepackedAVX512InputView *prepacked_a = nullptr) noexcept
        {
            if (band_rows <= 0 || cols_in_chunk <= 0)
                return;
            if (prepacked_a != nullptr && A_q8_band == nullptr)
            {
                dispatchCodebookHalfBandEngineAVX512(
                    packed, nullptr, band_rows, nullptr, dst_band, dst_ldc, bias_chunk,
                    chunk, /*kb_range_start=*/0, k_blocks, k_tiles, bpt, cols_in_chunk,
                    nullptr, nullptr, use_nt_store && cols_in_chunk == 64,
                    nullptr, nullptr, nullptr, nullptr, prepacked_a);
                return;
            }
            thread_local std::vector<const Q8_1Block *> row_ptrs;
            thread_local std::vector<const int16_t *> low_ptrs;
            thread_local std::vector<const float *> scale_ptrs;
            thread_local std::vector<const int16_t *> q5_ptrs;
            thread_local std::vector<const std::array<int16_t, 4> *> qsums_ptrs;
            thread_local std::vector<const float *> ssa_ptrs;
            thread_local std::vector<const float *> sf_ptrs;

            const size_t rows_sz = static_cast<size_t>(band_rows);
            const size_t kb_stride = static_cast<size_t>(k_blocks);
            if (row_ptrs.size() < rows_sz)
                row_ptrs.resize(rows_sz);
            if (low_band && low_ptrs.size() < rows_sz)
                low_ptrs.resize(rows_sz);
            if (scale_band && scale_ptrs.size() < rows_sz)
                scale_ptrs.resize(rows_sz);
            if (q5_sum_band && q5_ptrs.size() < rows_sz)
                q5_ptrs.resize(rows_sz);
            if (qsums_band && qsums_ptrs.size() < rows_sz)
                qsums_ptrs.resize(rows_sz);
            if (ssa_band && ssa_ptrs.size() < rows_sz)
                ssa_ptrs.resize(rows_sz);
            if (sf_band && sf_ptrs.size() < rows_sz)
                sf_ptrs.resize(rows_sz);

            for (int r = 0; r < band_rows; ++r)
            {
                const size_t off = static_cast<size_t>(r) * kb_stride;
                row_ptrs[static_cast<size_t>(r)] = A_q8_band + off;
                if (low_band)
                    low_ptrs[static_cast<size_t>(r)] = low_band + off;
                if (scale_band)
                    scale_ptrs[static_cast<size_t>(r)] = scale_band + off;
                if (q5_sum_band)
                    q5_ptrs[static_cast<size_t>(r)] = q5_sum_band + off;
                if (qsums_band)
                    qsums_ptrs[static_cast<size_t>(r)] = qsums_band + off;
                if (ssa_band)
                    ssa_ptrs[static_cast<size_t>(r)] = ssa_band + off;
                if (sf_band)
                    sf_ptrs[static_cast<size_t>(r)] = sf_band + off;
            }

            dispatchCodebookHalfBandEngineAVX512(
                packed, row_ptrs.data(), band_rows, nullptr, dst_band, dst_ldc, bias_chunk,
                chunk, /*kb_range_start=*/0, k_blocks, k_tiles, bpt, cols_in_chunk,
                low_band ? low_ptrs.data() : nullptr,
                scale_band ? scale_ptrs.data() : nullptr,
                use_nt_store && cols_in_chunk == 64,
                q5_sum_band ? q5_ptrs.data() : nullptr,
                qsums_band ? qsums_ptrs.data() : nullptr,
                ssa_band ? ssa_ptrs.data() : nullptr,
                sf_band ? sf_ptrs.data() : nullptr,
                prepacked_a);
        }
    } // namespace codebook_panels
} // namespace llaminar2::cpu::native_quantised

#endif // __AVX512F__ && __AVX512VNNI__ && __AVX512BW__
