/**
 * @file CPUNativeQuantisedCodebookPanelsAVX2.h
 * @brief Cache-adaptive, decode-once L1d-resident zero-spill 4x16 AVX2 prefill &
 *        grouped-verifier panels for all 23 NativeQuantised codebooks.
 *
 * Uses runtime-detected L1d/L2/L3 and SMT topology (`CPUNativeQuantisedAVX2CachePlan.h`)
 * to unpack ONE 16-column quarter-panel at a time (`panel_q[k_slice_depth]`, `k_slice_depth`
 * in {8, 16, 24, 32} aligned to 8-block superblocks, `outer_band_rows` up to 192), keeping
 * active weight panels + 16-column outputs strictly L1d-resident and activations L2-resident
 * across all AVX2 microarchitectures (Haswell, Zen 2/3, Raptor Lake, Zen 4/5, SPR/EMR/GNR).
 *
 * Compute-roofline zero-spill 4x16 consumers achieving 0-ULP bit-exact serial M=1 equivalence
 * under both GPUAlignedExpert and BackendNative policies:
 * - Single-Scale U4 (1 vpmaddwd/blk, 72 p0/p1 ops): Q4_K, Q4_0, Q4_1, Q2_0, IQ1_S
 * - Single-Scale U5 (2 vpmaddwd/blk, 80 p0/p1 ops): Q5_K, Q5_0, Q5_1, MXFP4, IQ3_S
 * - Single-Scale U7 (+64 unsigned bias, 0 vpabsb/vpsignb, 128 p0/p1 ops): IQ2_XXS, IQ3_XXS
 * - Single-Scale NibbleU4x2 (2x U4_1wd, 0 vpabsb/vpsignb, 152 p0/p1 ops): IQ4_XS, IQ4_NL,
 *   and Q8_0/Q8_1/Q8_K (M >= 12; M < 12 streams zero-copy Q8_Direct)
 * - Dual-Scale U4Dual (2 vpmaddwd/blk): Q3_K, Q2_K, IQ1_M
 * - Dual-Scale U6Dual (4 vpmaddwd/blk, unconditionally -128 safe): Q6_K
 * - Dual-Scale U7Dual (+64 unsigned bias, 0 vpabsb/vpsignb, 128 p0/p1 ops): IQ2_S, IQ2_XS
 *
 * Shared between dense prefill (`CPUNativeQuantisedGemmKernel.cpp`) and grouped MoE /
 * MTP verifier stages (`CPUNativeQuantisedGroupedMoE.cpp`).
 */

#pragma once

#if defined(__AVX2__)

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
#include "CPUNativeQuantisedAVX2CachePlan.h"
#include "CPUNativeQuantisedAVX2CompactKernels.h"
#include "CPUNativeQuantisedCodedMetadata.h"
#include "CPUNativeQuantisedContributionContract.h"
#include "CPUNativeQuantisedFP16.h"
#include "CPUNativeQuantisedMultiScaleKernels.h"
#include "CPUNativeQuantisedPackedWeights.h"
#include "CPUNativeQuantisedQ5X86Kernels.h"
#include "CPUNativeQuantisedQ6Kernels.h"
#include "utils/CPUFeatures.h"
#include "tensors/BlockStructures.h"

namespace llaminar2::cpu::native_quantised::codebook_panels_avx2
{
#if defined(__GNUC__) && !defined(__clang__)
#define LLAMINAR_AVX2_PANEL_EXACT_NOINLINE \
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#define LLAMINAR_AVX2_PANEL_EXACT_INLINE \
    __attribute__((always_inline, optimize("fp-contract=off", "no-associative-math")))
#define LLAMINAR_AVX2_PANEL_COLD_NOINLINE \
    __attribute__((noinline, cold, optimize("fp-contract=off", "no-associative-math")))
#else
#define LLAMINAR_AVX2_PANEL_EXACT_NOINLINE __attribute__((noinline))
#define LLAMINAR_AVX2_PANEL_EXACT_INLINE __attribute__((always_inline))
#define LLAMINAR_AVX2_PANEL_COLD_NOINLINE __attribute__((noinline, cold))
#endif

    inline constexpr int kPanelChunkCols = avx2_cache_plan::kPanelChunkColsAVX2;
    inline constexpr int kPanelDepth = 8;
    inline constexpr int kMaxPanelDepth = avx2_cache_plan::kMaxPanelDepthAVX2;
    inline constexpr int kMaxExtraPanelDepth = avx2_cache_plan::kMaxExtraPanelDepthAVX2;
    inline constexpr int kMaxOuterBandAVX2 = avx2_cache_plan::kMaxOuterBandAVX2;

    using avx2_cache_plan::AVX2CacheTilingPlan;
    using avx2_cache_plan::DetectedCacheSizesAVX2;
    using avx2_cache_plan::computeAVX2CacheTilingPlan;
    using avx2_cache_plan::detectedCacheSizesAVX2;
    using avx2_cache_plan::isAVX2SmtContended;

    /** @brief Panel accumulation boundary across K slices and ordered K partitions. */
    enum class PanelAccumModeAVX2 : uint8_t
    {
        Write,       ///< Start fresh from +0 and overwrite destination.
        Accumulate,  ///< Resume in-flight accumulation within the same K partition.
        FoldOrdered, ///< Start fresh from +0 and fold into existing earlier-partition destination.
    };

    struct alignas(32) AlignedPanelChunkRowAVX2
    {
        float v[kPanelChunkCols];
    };

    /** @brief Exact compile-time AVX2 codebook panel specialization kinds (all 23 codebooks). */
    enum class PanelCodebookKindAVX2 : uint8_t
    {
        None = 0,
        // Signed INT8: NibbleU4x2 (M >= 12) or Zero-copy Q8_Direct (M < 12)
        Q8_Direct,
        // Single-Scale U4 (1 vpmaddwd/blk)
        Q4_K,
        Q4_0,
        Q4_1,
        Q2_0,
        IQ1_S,
        // Single-Scale U5 (2 vpmaddwd/blk)
        Q5_K,
        Q5_0,
        Q5_1,
        MXFP4,
        IQ3_S,
        // Single-Scale U7 (+64 unsigned bias, 0 vpabsb/vpsignb, 128 p0/p1 ops)
        IQ2_XXS,
        IQ3_XXS,
        // Single-Scale NibbleU4x2 (2x U4_1wd, 0 vpabsb/vpsignb, 152 p0/p1 ops)
        IQ4_XS,
        IQ4_NL,
        // Dual-Scale U4Dual (2 vpmaddwd/blk)
        Q3_K,
        Q2_K,
        IQ1_M,
        // Dual-Scale U6Dual (4 vpmaddwd/blk, unconditionally -128 safe)
        Q6_K,
        // Dual-Scale U7Dual (+64 unsigned bias, 0 vpabsb/vpsignb, 128 p0/p1 ops)
        IQ2_S,
        IQ2_XS,
    };

    /** @brief Classify any prepared NativeQuantised matrix into its exact AVX2 panel kind. */
    [[nodiscard]] inline PanelCodebookKindAVX2 classifyCodebookPanelAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        if (p.usesQ6KNativeDualScale())
            return PanelCodebookKindAVX2::Q6_K;
        switch (p.encoding)
        {
        case CPUNativeQuantisedEncoding::SignedInt8SingleScale:
            if (p.scaleEncoding() == CPUNativeQuantisedScaleEncoding::FP16)
                return PanelCodebookKindAVX2::Q8_Direct;
            return PanelCodebookKindAVX2::None;
        case CPUNativeQuantisedEncoding::Q4KSuperblockCoded:
            return PanelCodebookKindAVX2::Q4_K;
        case CPUNativeQuantisedEncoding::NibbleLUTSourceScale:
            if (p.codebook_id == 4)
                return PanelCodebookKindAVX2::IQ4_XS;
            return PanelCodebookKindAVX2::None;
        case CPUNativeQuantisedEncoding::NibbleLUT:
            if (p.codebook_id == kNativeQuantisedMXFP4Codebook &&
                p.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0 &&
                !p.is_asymmetric)
                return PanelCodebookKindAVX2::MXFP4;
            if (p.scaleEncoding() != CPUNativeQuantisedScaleEncoding::FP16)
                return PanelCodebookKindAVX2::None;
            if (p.codebook_id == kNativeQuantisedQ2_0Codebook && !p.is_asymmetric)
                return PanelCodebookKindAVX2::Q2_0;
            if (p.codebook_id == 4 && !p.is_asymmetric)
                return PanelCodebookKindAVX2::IQ4_NL;
            if (p.codebook_id == 0 && !p.is_asymmetric)
                return PanelCodebookKindAVX2::Q4_0;
            if (p.codebook_id == 5 && p.is_asymmetric)
                return PanelCodebookKindAVX2::Q4_1;
            return PanelCodebookKindAVX2::None;
        case CPUNativeQuantisedEncoding::Q5NativeSingleScale:
            return p.is_asymmetric ? PanelCodebookKindAVX2::Q5_1 : PanelCodebookKindAVX2::Q5_0;
        case CPUNativeQuantisedEncoding::CompactMultiScale:
            switch (p.codebook_id)
            {
            case 7:  return PanelCodebookKindAVX2::Q5_K;
            case 9:  return PanelCodebookKindAVX2::Q3_K;
            case 10: return PanelCodebookKindAVX2::Q2_K;
            case 11: return PanelCodebookKindAVX2::IQ3_S;
            case 12: return PanelCodebookKindAVX2::IQ3_XXS;
            case 13: return PanelCodebookKindAVX2::IQ2_S;
            case 14: return PanelCodebookKindAVX2::IQ2_XS;
            case 15: return PanelCodebookKindAVX2::IQ2_XXS;
            case 16: return PanelCodebookKindAVX2::IQ1_S;
            case 17: return PanelCodebookKindAVX2::IQ1_M;
            default: return PanelCodebookKindAVX2::None;
            }
        default:
            return PanelCodebookKindAVX2::None;
        }
    }

    [[nodiscard]] inline bool supportsCodebookPanelAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        return classifyCodebookPanelAVX2(p) != PanelCodebookKindAVX2::None;
    }

    [[nodiscard]] inline bool codebookPanelNeedsLowHalfSumAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        switch (classifyCodebookPanelAVX2(p))
        {
        case PanelCodebookKindAVX2::Q6_K:
        case PanelCodebookKindAVX2::Q3_K:
        case PanelCodebookKindAVX2::Q2_K:
        case PanelCodebookKindAVX2::IQ2_S:
        case PanelCodebookKindAVX2::IQ2_XS:
            return true;
        default:
            return false;
        }
    }

    [[nodiscard]] inline bool codebookPanelNeedsQ5SumAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        return classifyCodebookPanelAVX2(p) == PanelCodebookKindAVX2::Q5_0;
    }

    [[nodiscard]] inline bool codebookPanelNeedsQuarterSumAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        return classifyCodebookPanelAVX2(p) == PanelCodebookKindAVX2::IQ1_M;
    }

    /** @brief True when this codebook panel consumes precomputed `float(sum_qs) * da` (`BackendNative` affine `HasMin`). */
    [[nodiscard]] inline bool codebookPanelNeedsSsaAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        if (p.numerical_policy != CPUProjectionNumericalPolicy::BackendNative)
            return false;
        switch (classifyCodebookPanelAVX2(p))
        {
        case PanelCodebookKindAVX2::Q4_K:
        case PanelCodebookKindAVX2::Q5_K:
        case PanelCodebookKindAVX2::Q4_1:
        case PanelCodebookKindAVX2::Q5_1:
            return true;
        default:
            return false;
        }
    }

    /** @brief True when this codebook panel consumes precomputed `float(sum_qs)` (`IQ1_S` or `GPUAlignedExpert` `HasMin`). */
    [[nodiscard]] inline bool codebookPanelNeedsSfAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        const auto kind = classifyCodebookPanelAVX2(p);
        if (kind == PanelCodebookKindAVX2::IQ1_S)
            return true;
        if (p.numerical_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert)
            return false;
        switch (kind)
        {
        case PanelCodebookKindAVX2::Q4_K:
        case PanelCodebookKindAVX2::Q5_K:
        case PanelCodebookKindAVX2::Q4_1:
        case PanelCodebookKindAVX2::Q5_1:
            return true;
        default:
            return false;
        }
    }

    /** @brief True when this codebook panel uses the Dual-Scale quarter-panel path on AVX2. */
    [[nodiscard]] inline bool codebookPanelIsDualScaleAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        switch (classifyCodebookPanelAVX2(p))
        {
        case PanelCodebookKindAVX2::Q6_K:
        case PanelCodebookKindAVX2::Q3_K:
        case PanelCodebookKindAVX2::Q2_K:
        case PanelCodebookKindAVX2::IQ2_S:
        case PanelCodebookKindAVX2::IQ2_XS:
        case PanelCodebookKindAVX2::IQ1_M:
            return true;
        default:
            return false;
        }
    }

    /** @brief True when this codebook panel uses the NibbleU4x2 split path on AVX2 (already near ceiling). */
    [[nodiscard]] inline bool codebookPanelIsNibbleSplitAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        switch (classifyCodebookPanelAVX2(p))
        {
        case PanelCodebookKindAVX2::Q8_Direct:
        case PanelCodebookKindAVX2::IQ4_XS:
        case PanelCodebookKindAVX2::IQ4_NL:
            return true;
        default:
            return false;
        }
    }

    /** @brief Exact integer unsigned-bias center used by the AVX2 4x16 panel for @p p (positive for `vpsubd`). */
    [[nodiscard]] inline int codebookPanelCenterAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        switch (classifyCodebookPanelAVX2(p))
        {
        case PanelCodebookKindAVX2::Q4_0:    return 8;
        case PanelCodebookKindAVX2::Q5_0:
        case PanelCodebookKindAVX2::IQ3_S:   return 16;
        case PanelCodebookKindAVX2::MXFP4:   return 12;
        case PanelCodebookKindAVX2::Q2_0:
        case PanelCodebookKindAVX2::IQ1_S:
        case PanelCodebookKindAVX2::IQ1_M:   return 1;
        case PanelCodebookKindAVX2::Q3_K:    return 4;
        case PanelCodebookKindAVX2::Q6_K:
        case PanelCodebookKindAVX2::IQ3_XXS: return 32;
        case PanelCodebookKindAVX2::IQ2_XXS:
        case PanelCodebookKindAVX2::IQ2_S:
        case PanelCodebookKindAVX2::IQ2_XS:  return 64;
        default:                             return 0;
        }
    }

    /** @brief True when this codebook panel needs precomputed float(sum0)/float(sum1) for Q2_K emin. */
    [[nodiscard]] inline bool codebookPanelNeedsQ2KSumsAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        return classifyCodebookPanelAVX2(p) == PanelCodebookKindAVX2::Q2_K;
    }

    /**
     * @brief Read-only view of prepacked 4-row-tiled Q8_1 activations and scalar aux metadata
     *        shared across every 16-column quarter-panel and projection in an AVX2 prefill bundle.
     *
     * Eliminates per-tile `sa_tile/bias_tile/f0_tile/qf_tile` prologues (previously recomputed
     * 256x per row across N chunks), strided 4-pointer Q8_1 chasing, and redundant register copies.
     * Note: `bias0`/`bias1` store POSITIVE `+Center * sum` for `_mm256_sub_epi32`.
     */
    struct PrepackedAVX2InputView
    {
        const int32_t *a_q8 = nullptr;            ///< [tile][kb][4][8], 32B-aligned
        const float *sa = nullptr;                ///< [tile][kb][4]
        const int32_t *bias0 = nullptr;           ///< [tile][kb][4] (+ss_center * sum_val, SingleScale)
        const int32_t *ds_bias0 = nullptr;        ///< [tile][kb][4] (+ds_center * sum0, DualScale)
        const int32_t *ds_bias1 = nullptr;        ///< [tile][kb][4] (+ds_center * sum1, DualScale)
        const float *ssa = nullptr;               ///< [tile][kb][4] (float(sum_qs) * da)
        const float *sf = nullptr;                ///< [tile][kb][4] (float(sum_qs))
        const float *f0 = nullptr;                ///< [tile][kb][4] (float(sum0), Q2_K only)
        const float *f1 = nullptr;                ///< [tile][kb][4] (float(sum1), Q2_K only)
        const std::array<float, 4> *qf = nullptr; ///< [tile][kb][4] (0.125f * qsum[0..3], IQ1_M only)
        int total_rows = 0;
        int k_blocks = 0;
        int row_tile_offset = 0;
        int ss_center = 0;
        int ds_center = 0;
        bool packed_q5_sum = false;
    };

    /**
     * @brief Pack one 4-row tile (`m_tile` in [1, 4]) of indexed Q8_1 rows into the
     *        AVX2 prepacked layout (`[kb][4][8]` + `[kb][4]` aux), zero-padding unused rows.
     */
    inline void packAVX2IndexedTile(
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
        for (int kb = 0; kb < k_blocks; ++kb)
        {
            int32_t *const a_kb = dst_a_q8 + static_cast<size_t>(kb) * 32u;
            const size_t s_off = static_cast<size_t>(kb) * 4u;
            for (int r = 0; r < m_tile; ++r)
            {
                const Q8_1Block &blk = src_q8_rows[r][kb];
                std::memcpy(a_kb + static_cast<size_t>(r) * 8u, blk.qs, 32u);
                const float da = (src_dr_rows && src_dr_rows[r])
                    ? src_dr_rows[r][kb]
                    : nativeQuantisedFP16ScaleToFP32(blk.d);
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
                    dst_ss_bias[s_off + static_cast<size_t>(r)] = ss_center * sum_val;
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
                        dst_ds_bias0[s_off + static_cast<size_t>(r)] = ds_center * sum0;
                        dst_ds_bias1[s_off + static_cast<size_t>(r)] = ds_center * sum1;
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
                        dst_ds_bias0[s_off + static_cast<size_t>(r)] = ds_center * sum0;
                        dst_ds_bias1[s_off + static_cast<size_t>(r)] = ds_center * sum1;
                    }
                    if (dst_f0 && dst_f1)
                    {
                        dst_f0[s_off + static_cast<size_t>(r)] = static_cast<float>(sum0);
                        dst_f1[s_off + static_cast<size_t>(r)] = static_cast<float>(sum1);
                    }
                }
            }
            for (int r = m_tile; r < 4; ++r)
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
    }

    /**
     * @brief Pack one contiguous 4-row tile (`m_tile` in [1, 4]) of Q8_1 blocks into the
     *        AVX2 prepacked layout (`[kb][4][8]` + `[kb][4]` aux), zero-padding unused rows.
     */
    inline void packAVX2ContiguousTile(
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
        const Q8_1Block *q8_rows[4]{};
        const int16_t *low_rows[4]{};
        const float *dr_rows[4]{};
        for (int r = 0; r < m_tile; ++r)
        {
            const size_t off = static_cast<size_t>(r) * kb_stride;
            q8_rows[r] = src_q8_tile + off;
            if (src_low_tile) low_rows[r] = src_low_tile + off;
            if (src_dr_tile) dr_rows[r] = src_dr_tile + off;
        }
        packAVX2IndexedTile(
            q8_rows, src_low_tile ? low_rows : nullptr, src_dr_tile ? dr_rows : nullptr,
            m_tile, k_blocks, ss_center, ds_center, use_q5_sum,
            dst_a_q8, dst_sa, dst_ss_bias, dst_ds_bias0, dst_ds_bias1,
            dst_ssa, dst_sf, dst_f0, dst_f1, dst_qf);
    }

    [[nodiscard]] inline int codebookPanelMinRowsAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        switch (classifyCodebookPanelAVX2(p))
        {
        case PanelCodebookKindAVX2::None:
            return 0x7fffffff;
        case PanelCodebookKindAVX2::Q4_K:
        case PanelCodebookKindAVX2::MXFP4:
            return 7; // Direct 4-row streaming wins through M=6; 1-quarter panel wins M>=7.
        case PanelCodebookKindAVX2::Q4_0:
        case PanelCodebookKindAVX2::Q4_1:
        case PanelCodebookKindAVX2::IQ4_XS:
        case PanelCodebookKindAVX2::IQ4_NL:
        case PanelCodebookKindAVX2::Q2_0:
            return 5; // Direct 4-row streaming wins through M=4; zero-spill panel wins M>=5.
        case PanelCodebookKindAVX2::Q6_K:
            return 4; // Unconditionally -128-free Q6_K 1-quarter panel wins from M>=4.
        case PanelCodebookKindAVX2::Q8_Direct:
            return 1; // Zero-copy direct-stream panel for M<12, NibbleU4x2 panel for M>=12.
        default:
            return 3; // Q5_K, Q3_K, Q2_K, Q5_0/1, IQ3_S, IQ3_XXS, IQ2_S/XS/XXS, IQ1_S/M: panel wins M>=3.
        }
    }

    // =========================================================================
    // Runtime L1d/L2/L3/SMT cache-adaptive AVX2 tiling & NT-store policy
    // =========================================================================

    [[nodiscard]] inline bool shouldUseNTStoreAVX2(
        int total_rows,
        size_t ldc_elems,
        const void *aligned_ptr) noexcept
    {
        if (total_rows < 32 || ldc_elems < 4096u || (ldc_elems % 16u) != 0u ||
            (reinterpret_cast<uintptr_t>(aligned_ptr) & 31u) != 0u)
        {
            return false;
        }
        const auto plan = computeAVX2CacheTilingPlan(
            detectedCacheSizesAVX2(), 1, false, false, false, false);
        const size_t out_bytes = static_cast<size_t>(total_rows) * ldc_elems * sizeof(float);
        return out_bytes >= plan.nt_store_threshold_bytes;
    }

    // =========================================================================
    // Shared AVX2 register-pin, exact IQ3_XXS /2 grid, and IQ4 nibble-split helpers
    // =========================================================================

    template <int R>
    [[gnu::always_inline]] inline void pinAccPairsAVX2(__m256i (&s0)[R], __m256i (&s1)[R]) noexcept
    {
#if defined(__GNUC__) || defined(__clang__)
        if constexpr (R == 4)
        {
            asm volatile(""
                : "+x"(s0[0]), "+x"(s1[0]), "+x"(s0[1]), "+x"(s1[1]),
                  "+x"(s0[2]), "+x"(s1[2]), "+x"(s0[3]), "+x"(s1[3]));
        }
        else if constexpr (R == 3)
        {
            asm volatile(""
                : "+x"(s0[0]), "+x"(s1[0]), "+x"(s0[1]), "+x"(s1[1]),
                  "+x"(s0[2]), "+x"(s1[2]));
        }
        else if constexpr (R == 2)
        {
            asm volatile(""
                : "+x"(s0[0]), "+x"(s1[0]), "+x"(s0[1]), "+x"(s1[1]));
        }
        else
        {
            asm volatile("" : "+x"(s0[0]), "+x"(s1[0]));
        }
#else
        (void)s0;
        (void)s1;
#endif
    }

    [[gnu::always_inline]] inline void epilogueFenceAVX2() noexcept
    {
#if defined(__GNUC__) || defined(__clang__)
        asm volatile("" ::: "memory");
#endif
    }

    /**
     * @brief Exact halved IQ3_XXS grid (every byte in iq3xxs_grid is even in {4..62} -> {2..31}).
     *
     * Signed halved values lie in [-31, +31]; biasing by +32 maps them to unsigned [1, 63],
     * so 2 groups accumulate safely in INT16 (2 * 2 * 63 * 128 = 32,256 <= 32,767, unconditionally
     * -128 safe) with 4 vpmaddwd/blk instead of 8, then `(dot - 32 * sum_a) << 1` recovers the
     * exact integer dot product with 0-ULP bit-exact identity.
     */
    consteval std::array<uint32_t, 256> makeIQ3XXSHalfGrid() noexcept
    {
        std::array<uint32_t, 256> out{};
        for (size_t i = 0; i < 256; ++i)
        {
            const uint32_t g = iq3xxs_grid[i];
            uint32_t h = 0;
            for (int b = 0; b < 4; ++b)
            {
                const uint32_t v = (g >> (b * 8)) & 0xFFu;
                h |= (v >> 1) << (b * 8);
            }
            out[i] = h;
        }
        return out;
    }

    consteval bool verifyIQ3XXSHalfGrid(const std::array<uint32_t, 256> &half) noexcept
    {
        for (size_t i = 0; i < 256; ++i)
        {
            const uint32_t g = iq3xxs_grid[i];
            const uint32_t h = half[i];
            for (int b = 0; b < 4; ++b)
            {
                const uint32_t v = (g >> (b * 8)) & 0xFFu;
                const uint32_t hv = (h >> (b * 8)) & 0xFFu;
                if ((v & 1u) != 0u || hv > 31u || (hv << 1) != v)
                    return false;
            }
        }
        return true;
    }

    alignas(64) inline constexpr std::array<uint32_t, 256> kIQ3XXSHalfGrid = makeIQ3XXSHalfGrid();
    static_assert(verifyIQ3XXSHalfGrid(kIQ3XXSHalfGrid), "kIQ3XXSHalfGrid exactness proof failed");

    /** @brief Apply sign bits to halved IQ3_XXS grid bytes [2, 31] and add +32 -> unsigned [1, 63]. */
    template <int Half>
    [[nodiscard, gnu::always_inline]] inline __m256i signGridPlus32AVX2(__m256i u_half, __m256i signs) noexcept
    {
        const __m256i bits = _mm256_set1_epi32(0x08040201 << (Half * 4));
        const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bits), bits);
        const __m256i bias = _mm256_sub_epi8(_mm256_set1_epi8(32), neg);
        return _mm256_add_epi8(_mm256_xor_si256(u_half, neg), bias);
    }

    /** @brief Pre-split 16-byte vpshufb LUTs for IQ4_NL/IQ4_XS: u = w ^ 0x80 = lo + 16*hi (lo, hi in [0, 15]). */
    [[nodiscard, gnu::always_inline]] inline __m256i buildIQ4LoLutAVX2() noexcept
    {
        alignas(16) int8_t lut[16];
        for (int i = 0; i < 16; ++i)
        {
            const uint8_t u = static_cast<uint8_t>(avx2_luts::IQ4_NL_DECODE_LUT[i]) ^ 0x80u;
            lut[i] = static_cast<int8_t>(u & 0x0Fu);
        }
        return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(lut)));
    }

    [[nodiscard, gnu::always_inline]] inline __m256i buildIQ4HiLutAVX2() noexcept
    {
        alignas(16) int8_t lut[16];
        for (int i = 0; i < 16; ++i)
        {
            const uint8_t u = static_cast<uint8_t>(avx2_luts::IQ4_NL_DECODE_LUT[i]) ^ 0x80u;
            lut[i] = static_cast<int8_t>((u >> 4) & 0x0Fu);
        }
        return _mm256_broadcastsi128_si256(_mm_load_si128(reinterpret_cast<const __m128i *>(lut)));
    }

    // =========================================================================
    // Family 0A: Nibble-Split 2x U4_1wd 16-Col Quarter-Panel (Q8 M>=12, IQ4_NL, IQ4_XS)
    // =========================================================================
    // For any signed weight w in [-128, 127]: u = w ^ 0x80 = lo + 16*hi (lo, hi in [0, 15]).
    // 8*2*15*128 = 30,720 <= 32,767 -> unconditionally -128 safe, 0 vpabsb, 0 vpsignb,
    // 152 p0/p1 ops/tile vs 208 for S8_8wd (+37% compute roofline!).

    struct alignas(32) NibbleSplitQuarterPanelBlockAVX2
    {
        alignas(32) uint8_t q_lo[8][2][32]; ///< [group 0..7][sub 0..1][32 bytes], unsigned [0..15]
        alignas(32) uint8_t q_hi[8][2][32]; ///< [group 0..7][sub 0..1][32 bytes], unsigned [0..15]
        alignas(32) float scale[2][8];      ///< [sub 0..1][8 FP32 scales]
    };

    template <PanelCodebookKindAVX2 Kind>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void packNibbleSplitQuarterAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int qp,
        int kb_begin,
        int kb_end,
        int prefetch_blocks,
        NibbleSplitQuarterPanelBlockAVX2 *panel_q) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(Kind == PanelCodebookKindAVX2::Q8_Direct ||
                      Kind == PanelCodebookKindAVX2::IQ4_NL ||
                      Kind == PanelCodebookKindAVX2::IQ4_XS);
        const __m256i mask_0F = _mm256_set1_epi8(0x0F);

        if constexpr (Kind == PanelCodebookKindAVX2::Q8_Direct)
        {
            const __m256i sign_flip = _mm256_set1_epi8(static_cast<char>(0x80));
            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const size_t data_off = static_cast<size_t>(packed.data_stride);
            const int len = kb_end - kb_begin;
            const int col0 = qp * 16;
            const int total_chunks = (packed.N + 63) / 64;

            for (int bi = 0; bi < len; ++bi)
            {
                const int kb = kb_begin + bi;
                const uint8_t *const u = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                const int pf_raw = kb + prefetch_blocks;
                const char *pf = nullptr;
                if (pf_raw < packed.blocks_per_row)
                {
                    pf = reinterpret_cast<const char *>(
                        base + (chunk_origin + static_cast<size_t>(pf_raw)) * block_stride);
                }
                else if (chunk + 1 < total_chunks)
                {
                    const int next_kb = std::min(pf_raw - packed.blocks_per_row, packed.blocks_per_row - 1);
                    pf = reinterpret_cast<const char *>(
                        base + (static_cast<size_t>(chunk + 1) * static_cast<size_t>(packed.blocks_per_row) +
                                static_cast<size_t>(next_kb)) * block_stride);
                }
                if (pf != nullptr)
                {
                    for (int g = 0; g < 8; ++g)
                        _mm_prefetch(pf + static_cast<size_t>(g) * 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                    _mm_prefetch(pf + data_off + static_cast<size_t>(col0) * 2u, _MM_HINT_T0);
                }
                auto &dst = panel_q[bi];
                const uint16_t *const sp = reinterpret_cast<const uint16_t *>(u + data_off) + col0;
                _mm256_store_ps(dst.scale[0], loadPlainFP16Scales256(sp + 0));
                _mm256_store_ps(dst.scale[1], loadPlainFP16Scales256(sp + 8));
                const uint8_t *const gp = u + static_cast<size_t>(col0) * 4u;
                for (int g = 0; g < 8; ++g)
                {
                    const __m256i u0 = _mm256_xor_si256(
                        _mm256_load_si256(reinterpret_cast<const __m256i *>(gp + static_cast<size_t>(g) * 256u + 0u)),
                        sign_flip);
                    const __m256i u1 = _mm256_xor_si256(
                        _mm256_load_si256(reinterpret_cast<const __m256i *>(gp + static_cast<size_t>(g) * 256u + 32u)),
                        sign_flip);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_lo[g][0]), _mm256_and_si256(u0, mask_0F));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_hi[g][0]), _mm256_and_si256(_mm256_srli_epi16(u0, 4), mask_0F));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_lo[g][1]), _mm256_and_si256(u1, mask_0F));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_hi[g][1]), _mm256_and_si256(_mm256_srli_epi16(u1, 4), mask_0F));
                }
            }
        }
        else if constexpr (Kind == PanelCodebookKindAVX2::IQ4_NL)
        {
            const __m256i lut_lo = buildIQ4LoLutAVX2();
            const __m256i lut_hi = buildIQ4HiLutAVX2();
            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const size_t data_off = static_cast<size_t>(packed.data_stride);
            const int len = kb_end - kb_begin;
            const int col0 = qp * 16;

            for (int bi = 0; bi < len; ++bi)
            {
                const int kb = kb_begin + bi;
                const uint8_t *const u = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                if (bi + prefetch_blocks < len)
                {
                    const char *const pf = reinterpret_cast<const char *>(
                        base + (chunk_origin + static_cast<size_t>(kb + prefetch_blocks)) * block_stride);
                    for (int g = 0; g < 4; ++g)
                        _mm_prefetch(pf + static_cast<size_t>(g) * 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                    _mm_prefetch(pf + data_off + static_cast<size_t>(col0) * 2u, _MM_HINT_T0);
                }
                auto &dst = panel_q[bi];
                for (int sub = 0; sub < 2; ++sub)
                {
                    const int col = col0 + sub * 8;
                    for (int g = 0; g < 4; ++g)
                    {
                        const __m256i raw = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(u + static_cast<size_t>(g) * 256u + static_cast<size_t>(col) * 4u));
                        const __m256i n_lo = _mm256_and_si256(raw, mask_0F);
                        const __m256i n_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F);
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_lo[g][sub]), _mm256_shuffle_epi8(lut_lo, n_lo));
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_hi[g][sub]), _mm256_shuffle_epi8(lut_hi, n_lo));
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_lo[g + 4][sub]), _mm256_shuffle_epi8(lut_lo, n_hi));
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_hi[g + 4][sub]), _mm256_shuffle_epi8(lut_hi, n_hi));
                    }
                    const __m256 sc = _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(reinterpret_cast<const uint16_t *>(u + data_off) + col)));
                    _mm256_store_ps(dst.scale[sub], sc);
                }
            }
        }
        else // IQ4_XS
        {
            using Ops = multi_scale::SIMD<8>;
            using L = coded_metadata::Lanes<Ops>;
            constexpr auto enc = CPUNativeQuantisedEncoding::NibbleLUTSourceScale;
            constexpr auto geom = preparedBlockGeometry(enc, false, 4, 0);
            constexpr auto data_off = preparedDataStride(enc, 4);
            constexpr uint8_t meta_cb = kNativeQuantisedIQ4XSSourceScaleCodebook;
            const __m256i lut_lo = buildIQ4LoLutAVX2();
            const __m256i lut_hi = buildIQ4HiLutAVX2();

            const auto geo = packed.geometry();
            const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;
            const int col0 = qp * 16;

            int out_base = 0;
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                const int sb_len = next - k_sb;
                const auto *u_sb = root + geo.blockOffset(0, k_sb);
                const auto *hdr = root + geo.headerOffset(0, k_sb);
                const auto d0 = L::half(L::template superblockWords<meta_cb>(hdr, col0 + 0));
                const auto d1 = L::half(L::template superblockWords<meta_cb>(hdr, col0 + 8));

                const auto *u = u_sb;
                for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                {
                    if (bi + prefetch_blocks < sb_len)
                    {
                        const char *const pf = reinterpret_cast<const char *>(
                            u + static_cast<size_t>(prefetch_blocks) * geom.block_stride);
                        for (int g = 0; g < 4; ++g)
                            _mm_prefetch(pf + static_cast<size_t>(g) * 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                        _mm_prefetch(pf + data_off, _MM_HINT_T0);
                    }
                    auto &dst = panel_q[out_base + bi];
                    for (int sub = 0; sub < 2; ++sub)
                    {
                        const int col = col0 + sub * 8;
                        for (int g = 0; g < 4; ++g)
                        {
                            const __m256i raw = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(u + static_cast<size_t>(g) * 256u + static_cast<size_t>(col) * 4u));
                            const __m256i n_lo = _mm256_and_si256(raw, mask_0F);
                            const __m256i n_hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_lo[g][sub]), _mm256_shuffle_epi8(lut_lo, n_lo));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_hi[g][sub]), _mm256_shuffle_epi8(lut_hi, n_lo));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_lo[g + 4][sub]), _mm256_shuffle_epi8(lut_lo, n_hi));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_hi[g + 4][sub]), _mm256_shuffle_epi8(lut_hi, n_hi));
                        }
                        const auto sc = coded_metadata::sourceScaleFactors<meta_cb, Ops>(
                            L::template code<meta_cb>(u + data_off, col), (sub == 0) ? d0 : d1).primary;
                        std::memcpy(dst.scale[sub], &sc, 32);
                    }
                }
                out_base += sb_len;
                k_sb = next;
            }
        }
    }

    /** @brief Zero-spill 4x16 NibbleU4x2 consumer (2x U4_1wd, 0 vpabsb/vpsignb, unconditionally -128 safe). */
    template <CPUProjectionNumericalPolicy Policy, int R>
    LLAMINAR_AVX2_PANEL_EXACT_INLINE inline void consumeNibbleU4x2QuarterTileAVX2(
        const NibbleSplitQuarterPanelBlockAVX2 *qp_panel,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(R >= 1 && R <= 4);
        const Q8_1Block *a[R];
        float sa_tile[R][kMaxExtraPanelDepth];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            a[r] = row_ptrs[r] + kb_begin;
            if (scale_ptrs && scale_ptrs[r])
            {
                const float *const sp = scale_ptrs[r] + kb_begin;
                for (int bi = 0; bi < panel_len; ++bi)
                    sa_tile[r][bi] = sp[bi];
            }
            else
            {
                for (int bi = 0; bi < panel_len; ++bi)
                    sa_tile[r][bi] = nativeQuantisedFP16ScaleToFP32(a[r][bi].d);
            }
        }
        const bool load_init = (mode == PanelAccumModeAVX2::Accumulate);
        alignas(32) float fp_buf[R][2][8];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            _mm256_store_ps(fp_buf[r][0], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 0) : _mm256_setzero_ps());
            _mm256_store_ps(fp_buf[r][1], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 8) : _mm256_setzero_ps());
        }

        for (int bi = 0; bi < panel_len; ++bi)
        {
            const auto &blk = qp_panel[bi];
            alignas(32) int32_t d_lo0[R][8], d_lo1[R][8];

            // Pass 1: low nibbles [0..15], 8*2*15*128 = 30,720 <= 32,767 (exact even at -128!).
            {
                __m256i s0[R], s1[R];
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_lo[0][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_lo[0][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], 0));
                        s0[r] = _mm256_maddubs_epi16(w0, va);
                        s1[r] = _mm256_maddubs_epi16(w1, va);
                    }
                    pinAccPairsAVX2<R>(s0, s1);
                }
#pragma GCC unroll 7
                for (int g = 1; g < 8; ++g)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_lo[g][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_lo[g][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                        s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                        s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                    }
                    pinAccPairsAVX2<R>(s0, s1);
                }
                const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(d_lo0[r]), _mm256_madd_epi16(s0[r], ones));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(d_lo1[r]), _mm256_madd_epi16(s1[r], ones));
                }
            }
            epilogueFenceAVX2();

            // Pass 2: high nibbles [0..15] -> dot = d_lo + (d_hi << 4) - 128 * sum_qs.
            __m256i d0[R], d1[R];
            {
                __m256i s0[R], s1[R];
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_hi[0][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_hi[0][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], 0));
                        s0[r] = _mm256_maddubs_epi16(w0, va);
                        s1[r] = _mm256_maddubs_epi16(w1, va);
                    }
                    pinAccPairsAVX2<R>(s0, s1);
                }
#pragma GCC unroll 7
                for (int g = 1; g < 8; ++g)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_hi[g][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_hi[g][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                        s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                        s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                    }
                    pinAccPairsAVX2<R>(s0, s1);
                }
                const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    const __m256i hi0 = _mm256_slli_epi32(_mm256_madd_epi16(s0[r], ones), 4);
                    const __m256i hi1 = _mm256_slli_epi32(_mm256_madd_epi16(s1[r], ones), 4);
                    d0[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_lo0[r])), hi0);
                    d1[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_lo1[r])), hi1);
                }
            }

            epilogueFenceAVX2();
            const __m256 s0 = _mm256_load_ps(blk.scale[0]);
            const __m256 s1 = _mm256_load_ps(blk.scale[1]);
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                const __m256i bias = _mm256_set1_epi32(128 * static_cast<int>(a[r][bi].sum_qs));
                const __m256 dot0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(d0[r], bias));
                const __m256 dot1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(d1[r], bias));
                const __m256 va = _mm256_set1_ps(sa_tile[r][bi]);
                const __m256 prev0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 prev1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, _mm256_mul_ps(_mm256_mul_ps(va, s0), dot0)));
                    _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, _mm256_mul_ps(_mm256_mul_ps(va, s1), dot1)));
                }
                else
                {
                    _mm256_store_ps(fp_buf[r][0], _mm256_fmadd_ps(dot0, _mm256_mul_ps(va, s0), prev0));
                    _mm256_store_ps(fp_buf[r][1], _mm256_fmadd_ps(dot1, _mm256_mul_ps(va, s1), prev1));
                }
            }
            epilogueFenceAVX2();
        }

        if (mode == PanelAccumModeAVX2::FoldOrdered)
        {
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                const __m256 prev0 = _mm256_loadu_ps(dst_buf[r] + col_base + 0);
                const __m256 prev1 = _mm256_loadu_ps(dst_buf[r] + col_base + 8);
                const __m256 cur0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 cur1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, addOrderedAVX2(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, addOrderedAVX2(prev1, cur1));
                }
                else
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_add_ps(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_add_ps(prev1, cur1));
                }
            }
        }
        else
        {
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_load_ps(fp_buf[r][0]));
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_load_ps(fp_buf[r][1]));
            }
        }
    }

    template <CPUProjectionNumericalPolicy Policy>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeNibbleU4x2QuarterRowsAVX2(
        const NibbleSplitQuarterPanelBlockAVX2 *panel_q,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        int strip_rows,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode) noexcept
    {
        int r = 0;
        for (; r + 4 <= strip_rows; r += 4)
        {
            if (r + 4 < strip_rows)
            {
                const int pf_lim = std::min(r + 8, strip_rows);
                for (int pr = r + 4; pr < pf_lim; ++pr)
                    _mm_prefetch(reinterpret_cast<const char *>(row_ptrs[pr] + kb_begin), _MM_HINT_T0);
            }
            consumeNibbleU4x2QuarterTileAVX2<Policy, 4>(
                panel_q, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode);
        }
        const int rem = strip_rows - r;
        if (rem == 3)
            consumeNibbleU4x2QuarterTileAVX2<Policy, 3>(
                panel_q, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode);
        else if (rem == 2)
            consumeNibbleU4x2QuarterTileAVX2<Policy, 2>(
                panel_q, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode);
        else if (rem == 1)
            consumeNibbleU4x2QuarterTileAVX2<Policy, 1>(
                panel_q, panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode);
    }

    // =========================================================================
    // Family 0B: Small-M Zero-Copy Direct-Stream Signed INT8 (Q8_0/1/K, M < 12)
    // =========================================================================

    template <int R>
    LLAMINAR_AVX2_PANEL_COLD_NOINLINE void dotQ8DirectColdMin128AVX2(
        const uint8_t *unit,
        int col,
        const Q8_1Block *const (&a_blk)[R],
        int32_t (*d_out0)[8],
        int32_t (*d_out1)[8]) noexcept
    {
        std::array<const Q8_1Block *, R> arr{};
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
            arr[r] = a_blk[r];
        const auto lo = dotSignedQ8BlockAVX2<R>(unit + static_cast<size_t>(col) * 4u, arr);
        const auto hi = dotSignedQ8BlockAVX2<R>(unit + static_cast<size_t>(col + 8) * 4u, arr);
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            _mm256_store_si256(reinterpret_cast<__m256i *>(d_out0[r]), lo.values[r]);
            _mm256_store_si256(reinterpret_cast<__m256i *>(d_out1[r]), hi.values[r]);
        }
    }

    template <CPUProjectionNumericalPolicy Policy, int R>
    LLAMINAR_AVX2_PANEL_EXACT_INLINE inline void consumeQ8DirectTileAVX2(
        const uint8_t *const *units,
        const float (*scales)[2][8],
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        uint8_t tile_m128_mask) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(R >= 1 && R <= 4);
        const Q8_1Block *a[R];
        float sa_tile[R][kPanelDepth];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            a[r] = row_ptrs[r] + kb_begin;
            if (scale_ptrs && scale_ptrs[r])
            {
                const float *const sp = scale_ptrs[r] + kb_begin;
                for (int bi = 0; bi < panel_len; ++bi)
                    sa_tile[r][bi] = sp[bi];
            }
            else
            {
                for (int bi = 0; bi < panel_len; ++bi)
                    sa_tile[r][bi] = nativeQuantisedFP16ScaleToFP32(a[r][bi].d);
            }
        }
        const bool load_init = (mode == PanelAccumModeAVX2::Accumulate);
        alignas(32) float fp_buf[R][2][8];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            _mm256_store_ps(fp_buf[r][0], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 0) : _mm256_setzero_ps());
            _mm256_store_ps(fp_buf[r][1], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 8) : _mm256_setzero_ps());
        }
        const size_t col_byte_off = static_cast<size_t>(col_base) * 4u;
        const __m256i ones = _mm256_set1_epi16(1);

        for (int bi = 0; bi < panel_len; ++bi)
        {
            const uint8_t *const unit = units[bi];
            __m256i d0[R], d1[R];
            if (__builtin_expect((tile_m128_mask & static_cast<uint8_t>(1u << bi)) == 0u, 1))
            {
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    d0[r] = _mm256_setzero_si256();
                    d1[r] = _mm256_setzero_si256();
                }
                const uint8_t *const gp = unit + col_byte_off;
                // Keep g loop compact (unroll 1) to eliminate 8K-inst L1i bloat & stack spills.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int g = 0; g < 8; ++g)
                {
                    {
                        const __m256i w0 = _mm256_load_si256(
                            reinterpret_cast<const __m256i *>(gp + static_cast<size_t>(g) * 256u + 0u));
                        const __m256i aw0 = _mm256_abs_epi8(w0);
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                            d0[r] = _mm256_add_epi32(d0[r],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(aw0, _mm256_sign_epi8(va, w0)), ones));
                        }
                    }
                    {
                        const __m256i w1 = _mm256_load_si256(
                            reinterpret_cast<const __m256i *>(gp + static_cast<size_t>(g) * 256u + 32u));
                        const __m256i aw1 = _mm256_abs_epi8(w1);
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                            d1[r] = _mm256_add_epi32(d1[r],
                                _mm256_madd_epi16(_mm256_maddubs_epi16(aw1, _mm256_sign_epi8(va, w1)), ones));
                        }
                    }
                    pinAccPairsAVX2<R>(d0, d1);
                }
            }
            else
            {
                const Q8_1Block *a_blk[R];
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r) a_blk[r] = &a[r][bi];
                alignas(32) int32_t tmp0[R][8], tmp1[R][8];
                dotQ8DirectColdMin128AVX2<R>(unit, col_base, a_blk, tmp0, tmp1);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    d0[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(tmp0[r]));
                    d1[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(tmp1[r]));
                }
            }

            epilogueFenceAVX2();
            const __m256 s0 = _mm256_load_ps(scales[bi][0]);
            const __m256 s1 = _mm256_load_ps(scales[bi][1]);
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                const float sa = sa_tile[r][bi];
                _mm256_store_ps(fp_buf[r][0],
                    accumulateSingleScaleBlockAVX2Static<Policy>(_mm256_load_ps(fp_buf[r][0]), d0[r], s0, sa));
                _mm256_store_ps(fp_buf[r][1],
                    accumulateSingleScaleBlockAVX2Static<Policy>(_mm256_load_ps(fp_buf[r][1]), d1[r], s1, sa));
            }
            epilogueFenceAVX2();
        }

        if (mode == PanelAccumModeAVX2::FoldOrdered)
        {
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                const __m256 prev0 = _mm256_loadu_ps(dst_buf[r] + col_base + 0);
                const __m256 prev1 = _mm256_loadu_ps(dst_buf[r] + col_base + 8);
                const __m256 cur0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 cur1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, addOrderedAVX2(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, addOrderedAVX2(prev1, cur1));
                }
                else
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_add_ps(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_add_ps(prev1, cur1));
                }
            }
        }
        else
        {
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_load_ps(fp_buf[r][0]));
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_load_ps(fp_buf[r][1]));
            }
        }
    }

    template <CPUProjectionNumericalPolicy Policy>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeQ8DirectPanelRowsAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int kb_begin,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        int strip_rows,
        float (*dst_buf)[kPanelChunkCols],
        PanelAccumModeAVX2 mode,
        int active_qps = 4) noexcept
    {
        const uint8_t *const base = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
        const size_t data_off = static_cast<size_t>(packed.data_stride);

        const uint8_t *units[kPanelDepth];
        for (int bi = 0; bi < panel_len; ++bi)
            units[bi] = base + (chunk_origin + static_cast<size_t>(kb_begin + bi)) * block_stride;

        alignas(32) float all_scales[4][kPanelDepth][2][8];
        for (int qp = 0; qp < active_qps; ++qp)
        {
            const int col_base = qp * 16;
            for (int bi = 0; bi < panel_len; ++bi)
            {
                const uint16_t *const sp = reinterpret_cast<const uint16_t *>(units[bi] + data_off) + col_base;
                _mm256_store_ps(all_scales[qp][bi][0], loadPlainFP16Scales256(sp + 0));
                _mm256_store_ps(all_scales[qp][bi][1], loadPlainFP16Scales256(sp + 8));
            }
        }

        constexpr int kMaxSmallTiles = 4; // strip_rows < 12 on zero-copy path
        uint8_t tile_m128[kMaxSmallTiles];
        int nt = 0;
        for (int r = 0; r < strip_rows && nt < kMaxSmallTiles; r += 4, ++nt)
        {
            const int tr = std::min(4, strip_rows - r);
            uint8_t mask = 0u;
            for (int bi = 0; bi < panel_len; ++bi)
            {
                bool any = false;
                for (int i = 0; i < tr; ++i)
                    any = any || q8BlockHasInt8MinAVX2(row_ptrs[r + i][kb_begin + bi]);
                if (any)
                    mask |= static_cast<uint8_t>(1u << bi);
            }
            tile_m128[nt] = mask;
        }
        const bool has_next_panel = (kb_begin + panel_len < packed.blocks_per_row);
        const int next_panel_len = has_next_panel
            ? std::min(kPanelDepth, packed.blocks_per_row - (kb_begin + panel_len))
            : 0;
        for (int qp = 0; qp < active_qps; ++qp)
        {
            const int col_base = qp * 16;
            if (qp + 1 < active_qps)
            {
                for (int bi = 0; bi < panel_len; ++bi)
                {
                    const char *const p = reinterpret_cast<const char *>(units[bi]) + static_cast<size_t>(qp + 1) * 64u;
                    for (int g = 0; g < 8; ++g)
                        _mm_prefetch(p + static_cast<size_t>(g) * 256u, _MM_HINT_T0);
                }
            }
            else if (has_next_panel)
            {
                for (int bi = 0; bi < next_panel_len; ++bi)
                {
                    const char *const p = reinterpret_cast<const char *>(
                        base + (chunk_origin + static_cast<size_t>(kb_begin + panel_len + bi)) * block_stride);
                    for (int g = 0; g < 8; ++g)
                        _mm_prefetch(p + static_cast<size_t>(g) * 256u, _MM_HINT_T0);
                    _mm_prefetch(p + data_off, _MM_HINT_T0);
                }
            }
            int r = 0;
            int t = 0;
            for (; r + 4 <= strip_rows; r += 4, ++t)
            {
                const uint8_t m = (t < kMaxSmallTiles) ? tile_m128[t] : 0xFFu;
                consumeQ8DirectTileAVX2<Policy, 4>(
                    units, all_scales[qp], panel_len, row_ptrs + r,
                    scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, col_base, mode, m);
            }
            const int rem = strip_rows - r;
            const uint8_t rm = (t < kMaxSmallTiles) ? tile_m128[t] : 0xFFu;
            if (rem == 3)
                consumeQ8DirectTileAVX2<Policy, 3>(
                    units, all_scales[qp], panel_len, row_ptrs + r,
                    scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, col_base, mode, rm);
            else if (rem == 2)
                consumeQ8DirectTileAVX2<Policy, 2>(
                    units, all_scales[qp], panel_len, row_ptrs + r,
                    scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, col_base, mode, rm);
            else if (rem == 1)
                consumeQ8DirectTileAVX2<Policy, 1>(
                    units, all_scales[qp], panel_len, row_ptrs + r,
                    scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, col_base, mode, rm);
        }
    }

    template <PanelCodebookKindAVX2 Kind>
    __attribute__((noinline)) void runNibbleU4x2StripChunkPanelAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[kPanelChunkCols],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt,
        const float *const *scale_ptrs,
        int kb_range_start = 0,
        int cols_in_chunk = kPanelChunkCols) noexcept
    {
        const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        const int parts = std::max(1, k_tiles);
        const int active_qps = std::clamp((cols_in_chunk + 15) / 16, 1, 4);
        const int active_cols = active_qps * 16;
        const auto &cache = detectedCacheSizesAVX2();
        const auto plan = computeAVX2CacheTilingPlan(
            cache, k_blocks - kb_range_start,
            /*is_dual_scale=*/false, /*is_wide_panel_block=*/true,
            /*is_q8_direct=*/(Kind == PanelCodebookKindAVX2::Q8_Direct), isAVX2SmtContended());
        const int slice_depth = std::clamp(plan.k_slice_depth, 8, kMaxExtraPanelDepth);
        const size_t eff_l2 = std::max<size_t>(size_t{128u * 1024u}, cache.l2_bytes);
        const size_t per_row_slice_bytes = static_cast<size_t>(slice_depth) * 40u + static_cast<size_t>(kPanelChunkCols) * sizeof(float);
        const int slice_l2_band = (static_cast<int>((eff_l2 / 2u) / per_row_slice_bytes) / 4) * 4;
        const int outer_band = std::clamp(slice_l2_band, std::max(8, plan.outer_band_rows), 512);
        const int pf_blocks = plan.prefetch_blocks;

        alignas(32) NibbleSplitQuarterPanelBlockAVX2 panel_q[kMaxExtraPanelDepth];
        thread_local std::vector<AlignedPanelChunkRowAVX2> part_band_vec;

        for (int r0 = 0; r0 < strip_rows; r0 += outer_band)
        {
            const int rn = std::min(outer_band, strip_rows - r0);
            const Q8_1Block *const *r_ptrs = row_ptrs + r0;
            const float *const *s_ptrs = scale_ptrs ? (scale_ptrs + r0) : nullptr;
            float (*dst_band)[kPanelChunkCols] = out_buf + r0;
            const bool use_direct_q8 = (Kind == PanelCodebookKindAVX2::Q8_Direct) && (rn < 12);

            auto consume_q = [&](int len, int kb_begin, int qp, float (*dst)[kPanelChunkCols], PanelAccumModeAVX2 mode) {
                if (ordered)
                    consumeNibbleU4x2QuarterRowsAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                        panel_q, len, r_ptrs, s_ptrs, rn, kb_begin, dst, qp * 16, mode);
                else
                    consumeNibbleU4x2QuarterRowsAVX2<CPUProjectionNumericalPolicy::BackendNative>(
                        panel_q, len, r_ptrs, s_ptrs, rn, kb_begin, dst, qp * 16, mode);
            };
            auto consume_direct = [&](int kb, int len, float (*dst)[kPanelChunkCols], PanelAccumModeAVX2 mode) {
                if (ordered)
                    consumeQ8DirectPanelRowsAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                        packed, chunk, kb, len, r_ptrs, s_ptrs, rn, dst, mode, active_qps);
                else
                    consumeQ8DirectPanelRowsAVX2<CPUProjectionNumericalPolicy::BackendNative>(
                        packed, chunk, kb, len, r_ptrs, s_ptrs, rn, dst, mode, active_qps);
            };

            const int step = use_direct_q8 ? kPanelDepth : slice_depth;
            for (int kt = 0; kt < parts; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? kb_range_start : std::min(kb_range_start + kt * bpt, k_blocks);
                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                if (kb_start >= kb_end)
                {
                    if (kt == 0)
                    {
                        for (int r = 0; r < rn; ++r)
                            std::memset(dst_band[r], 0, kPanelChunkCols * sizeof(float));
                        break;
                    }
                    if (ordered)
                    {
                        const __m256 z = _mm256_setzero_ps();
                        for (int r = 0; r < rn; ++r)
                            for (int c = 0; c < active_cols; c += 8)
                                _mm256_storeu_ps(dst_band[r] + c, addOrderedAVX2(_mm256_loadu_ps(dst_band[r] + c), z));
                    }
                    break;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= step);
                auto run_span = [&](float (*dst)[kPanelChunkCols], bool direct_fold) {
                    for (int kb = kb_start; kb < kb_end; kb += step)
                    {
                        const int end = std::min(kb + step, kb_end);
                        const PanelAccumModeAVX2 mode = direct_fold
                            ? PanelAccumModeAVX2::FoldOrdered
                            : ((kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                        if (use_direct_q8)
                        {
                            consume_direct(kb, end - kb, dst, mode);
                        }
                        else
                        {
                            for (int qp = 0; qp < active_qps; ++qp)
                            {
                                packNibbleSplitQuarterAVX2<Kind>(packed, chunk, qp, kb, end, pf_blocks, panel_q);
                                consume_q(end - kb, kb, qp, dst, mode);
                            }
                        }
                    }
                };
                if (kt == 0 || can_fold_direct)
                {
                    run_span(dst_band, can_fold_direct);
                }
                else
                {
                    if (part_band_vec.size() < static_cast<size_t>(rn))
                        part_band_vec.resize(static_cast<size_t>(rn));
                    auto *const part_band = reinterpret_cast<float (*)[kPanelChunkCols]>(part_band_vec.data());
                    run_span(part_band, false);
                    for (int r = 0; r < rn; ++r)
                    {
                        for (int c = 0; c < active_cols; c += 8)
                        {
                            const __m256 a = _mm256_loadu_ps(dst_band[r] + c);
                            const __m256 b = _mm256_loadu_ps(part_band[r] + c);
                            _mm256_storeu_ps(dst_band[r] + c, ordered ? addOrderedAVX2(a, b) : _mm256_add_ps(a, b));
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // Family A: Single-Scale 16-Column 1-Quarter-at-a-Time Panel
    // =========================================================================

    enum class SingleDotModeAVX2 : uint8_t
    {
        U4_1wd,       ///< Unsigned [0..15]: all 8 groups in INT16 (1 vpmaddwd/blk, 72 p0/p1 ops)
        U5_2wd,       ///< Unsigned [0..31]: 4+4 groups in INT16 (2 vpmaddwd/blk, 80 p0/p1 ops)
        U6_4wd_Half2, ///< Halved unsigned [1..63] (+32 bias, IQ3_XXS): 2+2+2+2 groups in INT16 (4 vpmaddwd/blk), then <<1
        U7_8wd,       ///< Unsigned [21..107] (+64 bias, IQ2_XXS): direct INT32 (0 vpabsb/vpsignb, 128 p0/p1 ops)
    };

    struct alignas(32) SingleScaleQuarterPanelBlockAVX2
    {
        alignas(32) uint8_t q[8][2][32]; ///< [group 0..7][sub 0..1][32 bytes]
        alignas(32) float scale[2][8];   ///< [sub 0..1][8 FP32 scales]
        alignas(32) float min[2][8];     ///< [sub 0..1][8 FP32 mins (used when HasMin)]
    };

    /** @brief Decode `kb_end - kb_begin` blocks of one 16-column quarter `qp` into L1d `panel_q`. */
    template <PanelCodebookKindAVX2 Kind>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void packSingleScaleQuarterAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int qp,
        int kb_begin,
        int kb_end,
        int prefetch_blocks,
        bool use_gather,
        SingleScaleQuarterPanelBlockAVX2 *panel_q) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        (void)use_gather;
        using Ops = multi_scale::SIMD<8>;
        using I = typename Ops::I;
        using L = coded_metadata::Lanes<Ops>;
        namespace compact = multi_scale::avx2_compact;
        const int col0 = qp * 16;

        if constexpr (Kind == PanelCodebookKindAVX2::Q4_0 ||
                      Kind == PanelCodebookKindAVX2::Q4_1 ||
                      Kind == PanelCodebookKindAVX2::MXFP4 ||
                      Kind == PanelCodebookKindAVX2::Q2_0 ||
                      Kind == PanelCodebookKindAVX2::Q5_0 ||
                      Kind == PanelCodebookKindAVX2::Q5_1)
        {
            const __m256i mask_0F = _mm256_set1_epi8(0x0F);
            [[maybe_unused]] const __m256i lut_mxfp4 = (Kind == PanelCodebookKindAVX2::MXFP4)
                ? _mm256_add_epi8(isa::build_decode_lut_avx2(avx2_luts::MXFP4_DECODE_LUT), _mm256_set1_epi8(12))
                : _mm256_setzero_si256();

            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const size_t data_off = static_cast<size_t>(packed.data_stride);
            const int len = kb_end - kb_begin;
            const int total_chunks = (packed.N + 63) / 64;

            for (int bi = 0; bi < len; ++bi)
            {
                const int kb = kb_begin + bi;
                const uint8_t *const u = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                const int pf_raw = kb + prefetch_blocks;
                const char *pf = nullptr;
                if (pf_raw < packed.blocks_per_row)
                {
                    pf = reinterpret_cast<const char *>(
                        base + (chunk_origin + static_cast<size_t>(pf_raw)) * block_stride);
                }
                else if (chunk + 1 < total_chunks)
                {
                    const int next_kb = std::min(pf_raw - packed.blocks_per_row, packed.blocks_per_row - 1);
                    pf = reinterpret_cast<const char *>(
                        base + (static_cast<size_t>(chunk + 1) * static_cast<size_t>(packed.blocks_per_row) +
                                static_cast<size_t>(next_kb)) * block_stride);
                }
                if (pf != nullptr)
                {
                    const int ng = (Kind == PanelCodebookKindAVX2::Q2_0) ? 2 : 4;
                    for (int g = 0; g < ng; ++g)
                        _mm_prefetch(pf + static_cast<size_t>(g) * 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                    if constexpr (Kind == PanelCodebookKindAVX2::MXFP4)
                        _mm_prefetch(pf + data_off + static_cast<size_t>(col0), _MM_HINT_T0);
                    else
                        _mm_prefetch(pf + data_off + static_cast<size_t>(col0) * 2u, _MM_HINT_T0);
                }
                auto &dst = panel_q[bi];
                for (int sub = 0; sub < 2; ++sub)
                {
                    const int col = col0 + sub * 8;
                    if constexpr (Kind == PanelCodebookKindAVX2::Q2_0)
                    {
                        const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 0 * 256 + col * 4));
                        const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 1 * 256 + col * 4));
                        for (int sg = 0; sg < 4; ++sg)
                        {
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[sg][sub]), unpackQ2_0SubgroupAVX2(raw0, sg));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[sg + 4][sub]), unpackQ2_0SubgroupAVX2(raw1, sg));
                        }
                    }
                    else if constexpr (Kind == PanelCodebookKindAVX2::Q5_0 || Kind == PanelCodebookKindAVX2::Q5_1)
                    {
                        for (int g = 0; g < 4; ++g)
                        {
                            auto [l, h] = q5::decode8(u, col, g);
                            std::memcpy(dst.q[g][sub], &l, 32);
                            std::memcpy(dst.q[g + 4][sub], &h, 32);
                        }
                    }
                    else
                    {
                        for (int g = 0; g < 4; ++g)
                        {
                            const __m256i raw = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(u + static_cast<size_t>(g) * 256u + static_cast<size_t>(col) * 4u));
                            __m256i lo = _mm256_and_si256(raw, mask_0F);
                            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F);
                            if constexpr (Kind == PanelCodebookKindAVX2::MXFP4)
                            {
                                lo = _mm256_shuffle_epi8(lut_mxfp4, lo);
                                hi = _mm256_shuffle_epi8(lut_mxfp4, hi);
                            }
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g][sub]), lo);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g + 4][sub]), hi);
                        }
                    }
                    if constexpr (Kind == PanelCodebookKindAVX2::MXFP4)
                    {
                        const __m128i e = _mm_loadu_si64(u + data_off + col);
                        const __m128i biased = _mm_subs_epu8(e, _mm_set1_epi8(1));
                        const __m256 sc = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(biased), 23));
                        _mm256_store_ps(dst.scale[sub], sc);
                    }
                    else
                    {
                        const __m256 sc = _mm256_cvtph_ps(_mm_loadu_si128(
                            reinterpret_cast<const __m128i *>(reinterpret_cast<const uint16_t *>(u + data_off) + col)));
                        _mm256_store_ps(dst.scale[sub], sc);
                        if constexpr (Kind == PanelCodebookKindAVX2::Q4_1 || Kind == PanelCodebookKindAVX2::Q5_1)
                        {
                            const __m256 mn = _mm256_cvtph_ps(_mm_loadu_si128(
                                reinterpret_cast<const __m128i *>(packed.chunkMins(chunk, kb) + col)));
                            _mm256_store_ps(dst.min[sub], mn);
                        }
                    }
                }
            }
            return;
        }
        else
        {
            constexpr int CB =
                (Kind == PanelCodebookKindAVX2::Q4_K)    ? 5  :
                (Kind == PanelCodebookKindAVX2::Q5_K)    ? 7  :
                (Kind == PanelCodebookKindAVX2::IQ3_S)   ? 11 :
                (Kind == PanelCodebookKindAVX2::IQ3_XXS) ? 12 :
                (Kind == PanelCodebookKindAVX2::IQ2_XXS) ? 15 : 16;
            constexpr auto enc =
                (Kind == PanelCodebookKindAVX2::Q4_K) ? CPUNativeQuantisedEncoding::Q4KSuperblockCoded
                                                      : CPUNativeQuantisedEncoding::CompactMultiScale;
            constexpr bool is_affine = (Kind == PanelCodebookKindAVX2::Q4_K || Kind == PanelCodebookKindAVX2::Q5_K);
            constexpr auto geom = preparedBlockGeometry(enc, is_affine, CB, 0);
            constexpr auto data_off = preparedDataStride(enc, CB);
            constexpr uint8_t meta_cb = static_cast<uint8_t>(CB);

            const auto geo = packed.geometry();
            const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;

            int out_base = 0;
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                const int sb_len = next - k_sb;
                const auto *u_sb = root + geo.blockOffset(0, k_sb);
                const auto *hdr = root + geo.headerOffset(0, k_sb);

                for (int sub = 0; sub < 2; ++sub)
                {
                    const int col = col0 + sub * 8;
                    const auto header = L::template superblockWords<meta_cb>(hdr, col);
                    [[maybe_unused]] const auto d_vec = L::half(header);
                    [[maybe_unused]] const auto min_vec = [&]() {
                        if constexpr (is_affine)
                            return L::half(header >> 16);
                        else
                            return typename Ops::F{};
                    }();
                    const auto *u = u_sb;
                    for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                    {
                        if (sub == 0 && bi + prefetch_blocks < sb_len)
                        {
                            const char *const pf = reinterpret_cast<const char *>(
                                u + static_cast<size_t>(prefetch_blocks) * geom.block_stride);
                            _mm_prefetch(pf + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 256u)
                                _mm_prefetch(pf + 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 512u)
                                _mm_prefetch(pf + 512u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 768u)
                                _mm_prefetch(pf + 768u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                        }
                        auto &dst = panel_q[out_base + bi];
                        if constexpr (Kind == PanelCodebookKindAVX2::Q4_K || Kind == PanelCodebookKindAVX2::Q5_K)
                        {
                            const __m256i mask_0F = _mm256_set1_epi8(0x0F);
                            for (int g = 0; g < 4; ++g)
                            {
                                const __m256i raw = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(u + g * 256 + col * 4));
                                __m256i lo = _mm256_and_si256(raw, mask_0F);
                                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F);
                                if constexpr (Kind == PanelCodebookKindAVX2::Q5_K)
                                {
                                    lo = _mm256_or_si256(lo, std::bit_cast<__m256i>(
                                        Ops::template q5High<false>(u + 1024 + g * 32 + col / 2)));
                                    hi = _mm256_or_si256(hi, std::bit_cast<__m256i>(
                                        Ops::template q5High<false>(u + 1024 + (g + 4) * 32 + col / 2)));
                                }
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g][sub]), lo);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g + 4][sub]), hi);
                            }
                        }
                        else if constexpr (Kind == PanelCodebookKindAVX2::IQ3_S)
                        {
                            const uint8_t *const p0 = u + 0 * 256 + col * 4;
                            const uint8_t *const p1 = u + 1 * 256 + col * 4;
                            const uint8_t *const p2 = u + 2 * 256 + col * 4;
                            const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p2));
                            const __m256i w3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                                reinterpret_cast<const __m128i *>(u + 768 + col)));
                            if (use_gather)
                            {
                                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                                const __m256i mFF = _mm256_set1_epi32(0xFF);
                                const __m256i m100 = _mm256_set1_epi32(0x100);
                                const int *const g32 = reinterpret_cast<const int *>(multi_scale::x86::kIQ3SGridPlus16.data());
                                auto dec_pair = [&]<int Q>(__m256i pq_w, __m256i signs) noexcept {
                                    constexpr int g0 = 2 * Q, g1 = 2 * Q + 1;
                                    constexpr int o0 = g0 % 4, o1 = g1 % 4;
                                    const __m256i lo0 = (o0 == 0) ? _mm256_and_si256(pq_w, mFF)
                                                                  : _mm256_and_si256(_mm256_srli_epi32(pq_w, o0 * 8), mFF);
                                    const __m256i lo1 = _mm256_and_si256(_mm256_srli_epi32(pq_w, o1 * 8), mFF);
                                    const __m256i i0 = _mm256_or_si256(lo0, _mm256_and_si256(_mm256_slli_epi32(w2, 8 - g0), m100));
                                    const __m256i i1 = _mm256_or_si256(lo1, _mm256_and_si256(_mm256_slli_epi32(w2, 8 - g1), m100));
                                    const __m256i v0 = _mm256_i32gather_epi32(g32, i0, 4);
                                    const __m256i v1 = _mm256_i32gather_epi32(g32, i1, 4);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g0][sub]), compact::signGridIQ3SPlus16AVX2<0>(v0, signs));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g1][sub]), compact::signGridIQ3SPlus16AVX2<1>(v1, signs));
                                };
                                dec_pair.template operator()<0>(w0, compact::repLaneByteAVX2<1>(w2));
                                dec_pair.template operator()<1>(w0, compact::repLaneByteAVX2<2>(w2));
                                dec_pair.template operator()<2>(w1, compact::repLaneByteAVX2<3>(w2));
                                dec_pair.template operator()<3>(w1, compact::repLaneByteAVX2<0>(w3));
                            }
                            else
                            {
                                const __m256i qh_shuf = _mm256_setr_epi8(
                                    0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                    0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
                                const __m256i qh_v = _mm256_shuffle_epi8(w2, qh_shuf);
                                const uint64_t qh8 =
                                    static_cast<uint64_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(qh_v)))) |
                                    (static_cast<uint64_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(qh_v, 1)))) << 32);
                                auto dec_pair = [&]<int Q>(const uint8_t *pq, __m256i signs) noexcept {
                                    constexpr int g0 = 2 * Q, g1 = 2 * Q + 1;
                                    constexpr int o0 = g0 % 4, o1 = g1 % 4;
                                    auto i0 = [&](int c) noexcept -> uint32_t {
                                        return static_cast<uint32_t>(pq[c * 4 + o0]) |
                                               ((static_cast<uint32_t>(qh8 >> (c * 8)) << (8 - g0)) & 0x100u);
                                    };
                                    auto i1 = [&](int c) noexcept -> uint32_t {
                                        return static_cast<uint32_t>(pq[c * 4 + o1]) |
                                               ((static_cast<uint32_t>(qh8 >> (c * 8)) << (8 - g1)) & 0x100u);
                                    };
                                    const __m256i v0 = compact::loadGrid4DirectAVX2(
                                        multi_scale::x86::kIQ3SGridPlus16.data(),
                                        i0(0), i0(1), i0(2), i0(3), i0(4), i0(5), i0(6), i0(7));
                                    const __m256i v1 = compact::loadGrid4DirectAVX2(
                                        multi_scale::x86::kIQ3SGridPlus16.data(),
                                        i1(0), i1(1), i1(2), i1(3), i1(4), i1(5), i1(6), i1(7));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g0][sub]), compact::signGridIQ3SPlus16AVX2<0>(v0, signs));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g1][sub]), compact::signGridIQ3SPlus16AVX2<1>(v1, signs));
                                };
                                dec_pair.template operator()<0>(p0, compact::repLaneByteAVX2<1>(w2));
                                dec_pair.template operator()<1>(p0, compact::repLaneByteAVX2<2>(w2));
                                dec_pair.template operator()<2>(p1, compact::repLaneByteAVX2<3>(w2));
                                dec_pair.template operator()<3>(p1, compact::repLaneByteAVX2<0>(w3));
                            }
                        }
                        else if constexpr (Kind == PanelCodebookKindAVX2::IQ3_XXS)
                        {
                            // Exact halved +32 biased [1, 63] -> U6_4wd_Half2 consumer (4 vpmaddwd/blk, -128 safe!).
                            const uint8_t *const p0 = u + 0 * 256 + col * 4;
                            const uint8_t *const p1 = u + 1 * 256 + col * 4;
                            const __m256i w2_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 2 * 256 + col * 4));
                            const __m256i w2 = compact::restoreSignParityAVX2(w2_raw);
                            if (use_gather)
                            {
                                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                                const __m256i mFF = _mm256_set1_epi32(0xFF);
                                const int *const g32 = reinterpret_cast<const int *>(kIQ3XXSHalfGrid.data());
                                auto dec_pair = [&]<int Q>(__m256i pq_w, __m256i signs) noexcept {
                                    constexpr int g0 = 2 * Q, g1 = 2 * Q + 1;
                                    constexpr int o0 = g0 % 4, o1 = g1 % 4;
                                    const __m256i i0 = (o0 == 0) ? _mm256_and_si256(pq_w, mFF)
                                                                 : _mm256_and_si256(_mm256_srli_epi32(pq_w, o0 * 8), mFF);
                                    const __m256i i1 = _mm256_and_si256(_mm256_srli_epi32(pq_w, o1 * 8), mFF);
                                    const __m256i v0 = _mm256_i32gather_epi32(g32, i0, 4);
                                    const __m256i v1 = _mm256_i32gather_epi32(g32, i1, 4);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g0][sub]), signGridPlus32AVX2<0>(v0, signs));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g1][sub]), signGridPlus32AVX2<1>(v1, signs));
                                };
                                dec_pair.template operator()<0>(w0, compact::repLaneByteAVX2<0>(w2));
                                dec_pair.template operator()<1>(w0, compact::repLaneByteAVX2<1>(w2));
                                dec_pair.template operator()<2>(w1, compact::repLaneByteAVX2<2>(w2));
                                dec_pair.template operator()<3>(w1, compact::repLaneByteAVX2<3>(w2));
                            }
                            else
                            {
                                auto dec_pair = [&]<int Q>(const uint8_t *pq, __m256i signs) noexcept {
                                    constexpr int g0 = 2 * Q, g1 = 2 * Q + 1;
                                    constexpr int o0 = g0 % 4, o1 = g1 % 4;
                                    const __m256i v0 = compact::loadGrid4DirectAVX2(
                                        kIQ3XXSHalfGrid.data(), pq[0 * 4 + o0], pq[1 * 4 + o0], pq[2 * 4 + o0], pq[3 * 4 + o0],
                                        pq[4 * 4 + o0], pq[5 * 4 + o0], pq[6 * 4 + o0], pq[7 * 4 + o0]);
                                    const __m256i v1 = compact::loadGrid4DirectAVX2(
                                        kIQ3XXSHalfGrid.data(), pq[0 * 4 + o1], pq[1 * 4 + o1], pq[2 * 4 + o1], pq[3 * 4 + o1],
                                        pq[4 * 4 + o1], pq[5 * 4 + o1], pq[6 * 4 + o1], pq[7 * 4 + o1]);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g0][sub]), signGridPlus32AVX2<0>(v0, signs));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g1][sub]), signGridPlus32AVX2<1>(v1, signs));
                                };
                                dec_pair.template operator()<0>(p0, compact::repLaneByteAVX2<0>(w2));
                                dec_pair.template operator()<1>(p0, compact::repLaneByteAVX2<1>(w2));
                                dec_pair.template operator()<2>(p1, compact::repLaneByteAVX2<2>(w2));
                                dec_pair.template operator()<3>(p1, compact::repLaneByteAVX2<3>(w2));
                            }
                            const I rw = std::bit_cast<I>(w2_raw);
                            const I code = ((rw >> 7) & 1) | ((rw >> 14) & 2) | ((rw >> 21) & 4) | ((rw >> 28) & 8);
                            const auto factors = coded_metadata::reconstruct<12, Ops>(code, header);
                            std::memcpy(dst.scale[sub], &factors.primary, 32);
                            continue;
                        }
                        else if constexpr (Kind == PanelCodebookKindAVX2::IQ2_XXS)
                        {
                            // Compressed 32-bit kIQ2XXSPack32 (1 KiB) -> unsigned +64 biased [21, 107] (U7_8wd, -128 safe!).
                            const uint8_t *const p0 = u + 0 * 256 + col * 4;
                            const __m256i w1_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 1 * 256 + col * 4));
                            const __m256i w1 = compact::restoreSignParityAVX2(w1_raw);
                            const __m256i m0F = _mm256_set1_epi8(0x0F);
                            const __m256i iq2_lut = _mm256_broadcastsi128_si256(
                                _mm_setr_epi8(8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
                            if (use_gather)
                            {
                                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                                const __m256i mFF = _mm256_set1_epi32(0xFF);
                                const int *const g32 = reinterpret_cast<const int *>(multi_scale::kIQ2XXSPack32.data());
                                auto dec_q = [&]<int Q>() noexcept {
                                    const __m256i idx = (Q == 0)
                                        ? _mm256_and_si256(w0, mFF)
                                        : _mm256_and_si256(_mm256_srli_epi32(w0, Q * 8), mFF);
                                    const __m256i pk = _mm256_i32gather_epi32(g32, idx, 4);
                                    const __m256i lo = _mm256_shuffle_epi8(iq2_lut, _mm256_and_si256(pk, m0F));
                                    const __m256i hi = _mm256_shuffle_epi8(iq2_lut, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m0F));
                                    const __m256i signs = compact::repLaneByteAVX2<Q>(w1);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), compact::signGridPlus64AVX2<0>(lo, signs));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), compact::signGridPlus64AVX2<1>(hi, signs));
                                };
                                dec_q.template operator()<0>();
                                dec_q.template operator()<1>();
                                dec_q.template operator()<2>();
                                dec_q.template operator()<3>();
                            }
                            else
                            {
                                auto dec_q = [&]<int Q>() noexcept {
                                    const __m256i pk = compact::loadGrid4DirectAVX2(
                                        multi_scale::kIQ2XXSPack32.data(),
                                        p0[0 * 4 + Q], p0[1 * 4 + Q], p0[2 * 4 + Q], p0[3 * 4 + Q],
                                        p0[4 * 4 + Q], p0[5 * 4 + Q], p0[6 * 4 + Q], p0[7 * 4 + Q]);
                                    const __m256i lo = _mm256_shuffle_epi8(iq2_lut, _mm256_and_si256(pk, m0F));
                                    const __m256i hi = _mm256_shuffle_epi8(iq2_lut, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m0F));
                                    const __m256i signs = compact::repLaneByteAVX2<Q>(w1);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), compact::signGridPlus64AVX2<0>(lo, signs));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), compact::signGridPlus64AVX2<1>(hi, signs));
                                };
                                dec_q.template operator()<0>();
                                dec_q.template operator()<1>();
                                dec_q.template operator()<2>();
                                dec_q.template operator()<3>();
                            }
                            const I rw = std::bit_cast<I>(w1_raw);
                            const I code = ((rw >> 7) & 1) | ((rw >> 14) & 2) | ((rw >> 21) & 4) | ((rw >> 28) & 8);
                            const auto factors = coded_metadata::reconstruct<15, Ops>(code, header);
                            std::memcpy(dst.scale[sub], &factors.primary, 32);
                            continue;
                        }
                        else // IQ1_S (16): compressed 32-bit kIQ1SPack32 (8 KiB) -> unsigned {0, 1, 2} (+1 biased)
                        {
                            const __m256i h1v = _mm256_cvtepu16_epi32(
                                _mm_loadu_si128(reinterpret_cast<const __m128i *>(u + 256 + col * 2)));
                            const __m256i m03 = _mm256_set1_epi8(0x03);
                            if (use_gather)
                            {
                                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + col * 4));
                                const __m256i mFF = _mm256_set1_epi32(0xFF);
                                const __m256i m700 = _mm256_set1_epi32(0x700);
                                const int *const g32 = reinterpret_cast<const int *>(multi_scale::kIQ1SPack32.data());
                                auto dec_q = [&]<int Q>() noexcept {
                                    const __m256i lo8 = (Q == 0) ? _mm256_and_si256(w0, mFF)
                                                                 : _mm256_and_si256(_mm256_srli_epi32(w0, Q * 8), mFF);
                                    __m256i hi_bits;
                                    if constexpr (Q == 0) hi_bits = _mm256_and_si256(_mm256_slli_epi32(h1v, 8), m700);
                                    else if constexpr (Q == 1) hi_bits = _mm256_and_si256(_mm256_slli_epi32(h1v, 5), m700);
                                    else if constexpr (Q == 2) hi_bits = _mm256_and_si256(_mm256_slli_epi32(h1v, 2), m700);
                                    else hi_bits = _mm256_and_si256(_mm256_srli_epi32(h1v, 1), m700);
                                    const __m256i pk = _mm256_i32gather_epi32(g32, _mm256_or_si256(lo8, hi_bits), 4);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), _mm256_and_si256(pk, m03));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), _mm256_and_si256(_mm256_srli_epi16(pk, 4), m03));
                                };
                                dec_q.template operator()<0>();
                                dec_q.template operator()<1>();
                                dec_q.template operator()<2>();
                                dec_q.template operator()<3>();
                            }
                            else
                            {
                                const uint8_t *const p0 = u + col * 4;
                                uint16_t h16[8];
                                std::memcpy(h16, u + 256 + col * 2, 16);
                                uint32_t h[8];
#pragma GCC unroll 8
                                for (int c = 0; c < 8; ++c) h[c] = h16[c];
                                auto dec_q = [&]<int Q>() noexcept {
                                    auto idx_c = [&](int c) noexcept -> uint32_t {
                                        uint32_t hi_bits;
                                        if constexpr (Q == 0) hi_bits = (h[c] << 8) & 0x700u;
                                        else if constexpr (Q == 1) hi_bits = (h[c] << 5) & 0x700u;
                                        else if constexpr (Q == 2) hi_bits = (h[c] << 2) & 0x700u;
                                        else hi_bits = (h[c] >> 1) & 0x700u;
                                        return static_cast<uint32_t>(p0[c * 4 + Q]) | hi_bits;
                                    };
                                    const __m256i pk = compact::loadGrid4DirectAVX2(
                                        multi_scale::kIQ1SPack32.data(),
                                        idx_c(0), idx_c(1), idx_c(2), idx_c(3),
                                        idx_c(4), idx_c(5), idx_c(6), idx_c(7));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), _mm256_and_si256(pk, m03));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), _mm256_and_si256(_mm256_srli_epi16(pk, 4), m03));
                                };
                                dec_q.template operator()<0>();
                                dec_q.template operator()<1>();
                                dec_q.template operator()<2>();
                                dec_q.template operator()<3>();
                            }
                            const I code = std::bit_cast<I>(_mm256_and_si256(_mm256_srli_epi32(h1v, 12), _mm256_set1_epi32(15)));
                            const auto factors = coded_metadata::reconstruct<16, Ops>(code, header);
                            std::memcpy(dst.scale[sub], &factors.primary, 32);
                            std::memcpy(dst.min[sub], &factors.secondary, 32);
                            continue;
                        }

                        // Scale & optional min reconstruction for Q4_K / Q5_K / IQ3_S
                        if constexpr (Kind == PanelCodebookKindAVX2::Q4_K || Kind == PanelCodebookKindAVX2::Q5_K)
                        {
                            const auto factors = coded_metadata::reconstruct<5, Ops>(
                                L::template code<CB>(u + data_off, col), {d_vec, min_vec});
                            std::memcpy(dst.scale[sub], &factors.primary, 32);
                            std::memcpy(dst.min[sub], &factors.secondary, 32);
                        }
                        else if constexpr (Kind == PanelCodebookKindAVX2::IQ3_S)
                        {
                            const auto code = multi_scale::compactCode<11, Ops>(u, static_cast<int>(data_off), col);
                            const auto sc = multi_scale::iq3sSourceScale<Ops>(code, header);
                            std::memcpy(dst.scale[sub], &sc, 32);
                        }
                    }
                }
                out_base += sb_len;
                k_sb = next;
            }
        }
    }

    /** @brief Zero-spill 4-row x 16-col AVX2 consumer for all Single-Scale codebooks (all unconditionally -128 safe). */
    template <CPUProjectionNumericalPolicy Policy, SingleDotModeAVX2 DotMode, int Center,
              bool HasMin, bool ExactMultiScaleFP, bool UseQ5Sum, int R, bool FusedBpt = false>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeSingleScaleQuarterTileAVX2(
        const SingleScaleQuarterPanelBlockAVX2 *qp_panel,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        const int16_t *const *q5_sum_ptrs,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        bool is_first_group = true,
        int k_tile_bpt = 0,
        bool append_zero_tail = false) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(R >= 1 && R <= 4);
        if constexpr (!FusedBpt)
        {
            (void)is_first_group;
            (void)k_tile_bpt;
            (void)append_zero_tail;
        }
        if constexpr (!UseQ5Sum)
            (void)q5_sum_ptrs;
        constexpr bool kPrecomputeSsa =
            HasMin && !ExactMultiScaleFP && (Policy == CPUProjectionNumericalPolicy::BackendNative);
        constexpr bool kPrecomputeSf =
            HasMin && (ExactMultiScaleFP || (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert));
        const Q8_1Block *a[R];
        float sa_tile[R][kMaxPanelDepth];
        [[maybe_unused]] float ssa_tile[kPrecomputeSsa ? R : 1][kPrecomputeSsa ? kMaxPanelDepth : 1];
        [[maybe_unused]] float sf_tile[kPrecomputeSf ? R : 1][kPrecomputeSf ? kMaxPanelDepth : 1];
        [[maybe_unused]] int32_t bias_tile[(Center != 0) ? R : 1][(Center != 0) ? kMaxPanelDepth : 1];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            a[r] = row_ptrs[r] + kb_begin;
            const int16_t *const q5p = UseQ5Sum ? (q5_sum_ptrs[r] + kb_begin) : nullptr;
            const float *const sp = (scale_ptrs && scale_ptrs[r]) ? (scale_ptrs[r] + kb_begin) : nullptr;
            for (int bi = 0; bi < panel_len; ++bi)
            {
                const float sa = sp ? sp[bi] : nativeQuantisedFP16ScaleToFP32(a[r][bi].d);
                sa_tile[r][bi] = sa;
                if constexpr (kPrecomputeSsa)
                    ssa_tile[r][bi] = static_cast<float>(a[r][bi].sum_qs) * sa;
                if constexpr (kPrecomputeSf)
                    sf_tile[r][bi] = static_cast<float>(static_cast<int>(a[r][bi].sum_qs));
                if constexpr (Center != 0)
                {
                    const int sum_val = UseQ5Sum ? static_cast<int>(q5p[bi]) : static_cast<int>(a[r][bi].sum_qs);
                    bias_tile[r][bi] = Center * sum_val;
                }
            }
        }
        const bool load_init = (!FusedBpt) && (mode == PanelAccumModeAVX2::Accumulate);
        alignas(32) float fp_buf[R][2][8];
        alignas(32) float tot_buf[FusedBpt ? R : 1][2][8];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            _mm256_store_ps(fp_buf[r][0], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 0) : _mm256_setzero_ps());
            _mm256_store_ps(fp_buf[r][1], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 8) : _mm256_setzero_ps());
            if constexpr (FusedBpt)
            {
                if (!is_first_group)
                {
                    _mm256_store_ps(tot_buf[r][0], _mm256_loadu_ps(dst_buf[r] + col_base + 0));
                    _mm256_store_ps(tot_buf[r][1], _mm256_loadu_ps(dst_buf[r] + col_base + 8));
                }
            }
        }
        [[maybe_unused]] bool tot_init = !is_first_group;
        [[maybe_unused]] int in_tile = 0;

        for (int bi = 0; bi < panel_len; ++bi)
        {
            const auto &blk = qp_panel[bi];
            __m256i d0[R], d1[R];

            if constexpr (DotMode == SingleDotModeAVX2::U4_1wd)
            {
                __m256i s0[R], s1[R];
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[0][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[0][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], 0));
                        s0[r] = _mm256_maddubs_epi16(w0, va);
                        s1[r] = _mm256_maddubs_epi16(w1, va);
                    }
                    pinAccPairsAVX2<R>(s0, s1);
                }
#pragma GCC unroll 7
                for (int g = 1; g < 8; ++g)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                        s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                        s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                    }
                    pinAccPairsAVX2<R>(s0, s1);
                }
                const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    d0[r] = _mm256_madd_epi16(s0[r], ones);
                    d1[r] = _mm256_madd_epi16(s1[r], ones);
                }
            }
            else if constexpr (DotMode == SingleDotModeAVX2::U5_2wd)
            {
                alignas(32) int32_t d_lo0[R][8], d_lo1[R][8];
                {
                    __m256i s0[R], s1[R];
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[0][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[0][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], 0));
                            s0[r] = _mm256_maddubs_epi16(w0, va);
                            s1[r] = _mm256_maddubs_epi16(w1, va);
                        }
                        pinAccPairsAVX2<R>(s0, s1);
                    }
#pragma GCC unroll 3
                    for (int g = 1; g < 4; ++g)
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                            s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                            s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                        }
                        pinAccPairsAVX2<R>(s0, s1);
                    }
                    const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        _mm256_store_si256(reinterpret_cast<__m256i *>(d_lo0[r]), _mm256_madd_epi16(s0[r], ones));
                        _mm256_store_si256(reinterpret_cast<__m256i *>(d_lo1[r]), _mm256_madd_epi16(s1[r], ones));
                    }
                }
                {
                    __m256i s0[R], s1[R];
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[4][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[4][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], 16));
                            s0[r] = _mm256_maddubs_epi16(w0, va);
                            s1[r] = _mm256_maddubs_epi16(w1, va);
                        }
                        pinAccPairsAVX2<R>(s0, s1);
                    }
#pragma GCC unroll 3
                    for (int g = 5; g < 8; ++g)
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                            s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                            s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                        }
                        pinAccPairsAVX2<R>(s0, s1);
                    }
                    const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        d0[r] = _mm256_add_epi32(
                            _mm256_load_si256(reinterpret_cast<const __m256i *>(d_lo0[r])),
                            _mm256_madd_epi16(s0[r], ones));
                        d1[r] = _mm256_add_epi32(
                            _mm256_load_si256(reinterpret_cast<const __m256i *>(d_lo1[r])),
                            _mm256_madd_epi16(s1[r], ones));
                    }
                }
            }
            else if constexpr (DotMode == SingleDotModeAVX2::U6_4wd_Half2)
            {
                // Halved IQ3_XXS [1..63] (+32 bias): 2*2*63*128 = 32,256 <= 32,767 (unconditionally -128 safe!).
                alignas(32) int32_t d_tmp0[R][8], d_tmp1[R][8];
                auto run_pair = [&](auto p_begin_c, auto pair_idx_c) noexcept {
                    constexpr int p_begin = decltype(p_begin_c)::value;
                    constexpr int pair_idx = decltype(pair_idx_c)::value;
                    __m256i s0[R], s1[R];
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[p_begin][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[p_begin][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], p_begin * 4));
                            s0[r] = _mm256_maddubs_epi16(w0, va);
                            s1[r] = _mm256_maddubs_epi16(w1, va);
                        }
                        pinAccPairsAVX2<R>(s0, s1);
                    }
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[p_begin + 1][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[p_begin + 1][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], (p_begin + 1) * 4));
                            s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                            s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                        }
                        pinAccPairsAVX2<R>(s0, s1);
                    }
                    const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i v0 = _mm256_madd_epi16(s0[r], ones);
                        const __m256i v1 = _mm256_madd_epi16(s1[r], ones);
                        if constexpr (pair_idx == 0)
                        {
                            _mm256_store_si256(reinterpret_cast<__m256i *>(d_tmp0[r]), v0);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(d_tmp1[r]), v1);
                        }
                        else if constexpr (pair_idx < 3)
                        {
                            _mm256_store_si256(reinterpret_cast<__m256i *>(d_tmp0[r]),
                                _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_tmp0[r])), v0));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(d_tmp1[r]),
                                _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_tmp1[r])), v1));
                        }
                        else
                        {
                            d0[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_tmp0[r])), v0);
                            d1[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_tmp1[r])), v1);
                        }
                    }
                };
                run_pair(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
                run_pair(std::integral_constant<int, 2>{}, std::integral_constant<int, 1>{});
                run_pair(std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
                run_pair(std::integral_constant<int, 6>{}, std::integral_constant<int, 3>{});
            }
            else // U7_8wd (IQ2_XXS): unsigned [21..107], 2*107*128 = 27,392 <= 32,767 (exact even at -128!), 13 YMMs, 0 spills!
            {
                const __m256i ones = _mm256_set1_epi16(1);
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[0][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[0][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], 0));
                        d0[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones);
                        d1[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones);
                    }
                    pinAccPairsAVX2<R>(d0, d1);
                }
#pragma GCC unroll 7
                for (int g = 1; g < 8; ++g)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                        d0[r] = _mm256_add_epi32(d0[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones));
                        d1[r] = _mm256_add_epi32(d1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones));
                    }
                    pinAccPairsAVX2<R>(d0, d1);
                }
            }

            const __m256 s0 = _mm256_load_ps(blk.scale[0]);
            const __m256 s1 = _mm256_load_ps(blk.scale[1]);
            [[maybe_unused]] __m256 m0{}, m1{};
            if constexpr (HasMin && !ExactMultiScaleFP)
            {
                m0 = _mm256_load_ps(blk.min[0]);
                m1 = _mm256_load_ps(blk.min[1]);
            }
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                const __m256 va = _mm256_set1_ps(sa_tile[r][bi]);
                __m256i dot0 = d0[r];
                __m256i dot1 = d1[r];
                if constexpr (Center != 0)
                {
                    const __m256i bias = _mm256_set1_epi32(bias_tile[r][bi]);
                    dot0 = _mm256_sub_epi32(dot0, bias);
                    dot1 = _mm256_sub_epi32(dot1, bias);
                }
                if constexpr (DotMode == SingleDotModeAVX2::U6_4wd_Half2)
                {
                    dot0 = _mm256_slli_epi32(dot0, 1);
                    dot1 = _mm256_slli_epi32(dot1, 1);
                }
                const __m256 fdot0 = _mm256_cvtepi32_ps(dot0);
                const __m256 fdot1 = _mm256_cvtepi32_ps(dot1);
                const __m256 prev0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 prev1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (ExactMultiScaleFP)
                {
                    __m256 c0v = _mm256_mul_ps(_mm256_mul_ps(va, s0), fdot0);
                    __m256 c1v = _mm256_mul_ps(_mm256_mul_ps(va, s1), fdot1);
                    if constexpr (HasMin)
                    {
                        const __m256 sum_f = _mm256_set1_ps(sf_tile[r][bi]);
                        const __m256 k0 = _mm256_mul_ps(_mm256_mul_ps(va, _mm256_load_ps(blk.min[0])), sum_f);
                        const __m256 k1 = _mm256_mul_ps(_mm256_mul_ps(va, _mm256_load_ps(blk.min[1])), sum_f);
                        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        {
                            c0v = addOrderedAVX2(c0v, k0);
                            c1v = addOrderedAVX2(c1v, k1);
                        }
                        else
                        {
                            c0v = _mm256_add_ps(c0v, k0);
                            c1v = _mm256_add_ps(c1v, k1);
                        }
                    }
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, c0v));
                        _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, c1v));
                    }
                    else
                    {
                        _mm256_store_ps(fp_buf[r][0], _mm256_add_ps(prev0, c0v));
                        _mm256_store_ps(fp_buf[r][1], _mm256_add_ps(prev1, c1v));
                    }
                }
                else if constexpr (HasMin)
                {
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        const __m256 sum_f = _mm256_set1_ps(sf_tile[r][bi]);
                        const __m256 c0 = addOrderedAVX2(
                            _mm256_mul_ps(_mm256_mul_ps(va, s0), fdot0),
                            _mm256_mul_ps(_mm256_mul_ps(va, m0), sum_f));
                        const __m256 c1 = addOrderedAVX2(
                            _mm256_mul_ps(_mm256_mul_ps(va, s1), fdot1),
                            _mm256_mul_ps(_mm256_mul_ps(va, m1), sum_f));
                        _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, c0));
                        _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, c1));
                    }
                    else
                    {
                        const __m256 vssa = _mm256_set1_ps(ssa_tile[r][bi]);
                        __m256 a0 = _mm256_fmadd_ps(fdot0, _mm256_mul_ps(va, s0), prev0);
                        a0 = _mm256_fmadd_ps(vssa, m0, a0);
                        _mm256_store_ps(fp_buf[r][0], a0);
                        __m256 a1 = _mm256_fmadd_ps(fdot1, _mm256_mul_ps(va, s1), prev1);
                        a1 = _mm256_fmadd_ps(vssa, m1, a1);
                        _mm256_store_ps(fp_buf[r][1], a1);
                    }
                }
                else
                {
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, _mm256_mul_ps(_mm256_mul_ps(va, s0), fdot0)));
                        _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, _mm256_mul_ps(_mm256_mul_ps(va, s1), fdot1)));
                    }
                    else
                    {
                        _mm256_store_ps(fp_buf[r][0], _mm256_fmadd_ps(fdot0, _mm256_mul_ps(va, s0), prev0));
                        _mm256_store_ps(fp_buf[r][1], _mm256_fmadd_ps(fdot1, _mm256_mul_ps(va, s1), prev1));
                    }
                }
            }
            if constexpr (FusedBpt)
            {
                ++in_tile;
                if (in_tile == k_tile_bpt || bi + 1 == panel_len)
                {
                    const __m256 vzero = _mm256_setzero_ps();
                    if (!tot_init)
                    {
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            _mm256_store_ps(tot_buf[r][0], _mm256_load_ps(fp_buf[r][0]));
                            _mm256_store_ps(tot_buf[r][1], _mm256_load_ps(fp_buf[r][1]));
                            _mm256_store_ps(fp_buf[r][0], vzero);
                            _mm256_store_ps(fp_buf[r][1], vzero);
                        }
                        tot_init = true;
                    }
                    else
                    {
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256 p0 = _mm256_load_ps(tot_buf[r][0]);
                            const __m256 p1 = _mm256_load_ps(tot_buf[r][1]);
                            const __m256 c0 = _mm256_load_ps(fp_buf[r][0]);
                            const __m256 c1 = _mm256_load_ps(fp_buf[r][1]);
                            if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            {
                                _mm256_store_ps(tot_buf[r][0], addOrderedAVX2(p0, c0));
                                _mm256_store_ps(tot_buf[r][1], addOrderedAVX2(p1, c1));
                            }
                            else
                            {
                                _mm256_store_ps(tot_buf[r][0], _mm256_add_ps(p0, c0));
                                _mm256_store_ps(tot_buf[r][1], _mm256_add_ps(p1, c1));
                            }
                            _mm256_store_ps(fp_buf[r][0], vzero);
                            _mm256_store_ps(fp_buf[r][1], vzero);
                        }
                    }
                    in_tile = 0;
                }
            }
        }

        if constexpr (FusedBpt)
        {
            const __m256 vzero = _mm256_setzero_ps();
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                __m256 o0 = _mm256_load_ps(tot_buf[r][0]);
                __m256 o1 = _mm256_load_ps(tot_buf[r][1]);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    if (append_zero_tail)
                    {
                        o0 = addOrderedAVX2(o0, vzero);
                        o1 = addOrderedAVX2(o1, vzero);
                    }
                }
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, o0);
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, o1);
            }
            return;
        }

        if (mode == PanelAccumModeAVX2::FoldOrdered)
        {
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                const __m256 prev0 = _mm256_loadu_ps(dst_buf[r] + col_base + 0);
                const __m256 prev1 = _mm256_loadu_ps(dst_buf[r] + col_base + 8);
                const __m256 cur0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 cur1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, addOrderedAVX2(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, addOrderedAVX2(prev1, cur1));
                }
                else
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_add_ps(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_add_ps(prev1, cur1));
                }
            }
        }
        else
        {
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_load_ps(fp_buf[r][0]));
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_load_ps(fp_buf[r][1]));
            }
        }
    }

    template <CPUProjectionNumericalPolicy Policy, SingleDotModeAVX2 DotMode, int Center,
              bool HasMin, bool ExactMultiScaleFP, bool UseQ5Sum, bool FusedBpt = false>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeSingleScaleQuarterRowsAVX2(
        const SingleScaleQuarterPanelBlockAVX2 *panel_q,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        const int16_t *const *q5_sum_ptrs,
        int strip_rows,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        bool is_first_group = true,
        int k_tile_bpt = 0,
        bool append_zero_tail = false) noexcept
    {
        int r = 0;
        for (; r + 4 <= strip_rows; r += 4)
        {
            if (r + 4 < strip_rows)
            {
                const int pf_lim = std::min(r + 8, strip_rows);
                for (int pr = r + 4; pr < pf_lim; ++pr)
                    _mm_prefetch(reinterpret_cast<const char *>(row_ptrs[pr] + kb_begin), _MM_HINT_T0);
            }
            consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 4, FusedBpt>(
                panel_q, panel_len, row_ptrs + r,
                scale_ptrs ? (scale_ptrs + r) : nullptr,
                q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode, is_first_group, k_tile_bpt, append_zero_tail);
        }
        const int rem = strip_rows - r;
        if (rem == 3)
            consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 3, FusedBpt>(
                panel_q, panel_len, row_ptrs + r,
                scale_ptrs ? (scale_ptrs + r) : nullptr,
                q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode, is_first_group, k_tile_bpt, append_zero_tail);
        else if (rem == 2)
            consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 2, FusedBpt>(
                panel_q, panel_len, row_ptrs + r,
                scale_ptrs ? (scale_ptrs + r) : nullptr,
                q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode, is_first_group, k_tile_bpt, append_zero_tail);
        else if (rem == 1)
            consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 1, FusedBpt>(
                panel_q, panel_len, row_ptrs + r,
                scale_ptrs ? (scale_ptrs + r) : nullptr,
                q5_sum_ptrs ? (q5_sum_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode, is_first_group, k_tile_bpt, append_zero_tail);
    }

    template <CPUProjectionNumericalPolicy Policy, SingleDotModeAVX2 DotMode, bool HasBias,
              bool HasMin, bool ExactMultiScaleFP, bool FusedBpt = false>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeSingleScaleQuarterTilePrepackedAVX2(
        const SingleScaleQuarterPanelBlockAVX2 *qp_panel,
        int panel_len,
        const int32_t (*a_tile)[4][8],
        const float (*sa_tile)[4],
        const int32_t (*b0_tile)[4],
        const float (*ssa_tile)[4],
        const float (*sf_tile)[4],
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        bool is_first_group = true,
        int k_tile_bpt = 0,
        bool append_zero_tail = false) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        if constexpr (!FusedBpt)
        {
            (void)is_first_group;
            (void)k_tile_bpt;
            (void)append_zero_tail;
        }
        if constexpr (!HasBias)
            (void)b0_tile;
        const bool load_init = (!FusedBpt) && (mode == PanelAccumModeAVX2::Accumulate);
        alignas(32) float fp_buf[4][2][8];
        alignas(32) float tot_buf[FusedBpt ? 4 : 1][2][8];
        alignas(32) int32_t dtmp[4][2][8];
#pragma GCC unroll 4
        for (int r = 0; r < 4; ++r)
        {
            _mm256_store_ps(fp_buf[r][0], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 0) : _mm256_setzero_ps());
            _mm256_store_ps(fp_buf[r][1], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 8) : _mm256_setzero_ps());
            if constexpr (FusedBpt)
            {
                if (!is_first_group)
                {
                    _mm256_store_ps(tot_buf[r][0], _mm256_loadu_ps(dst_buf[r] + col_base + 0));
                    _mm256_store_ps(tot_buf[r][1], _mm256_loadu_ps(dst_buf[r] + col_base + 8));
                }
            }
        }
        [[maybe_unused]] bool tot_init = !is_first_group;
        [[maybe_unused]] int in_tile = 0;
        const __m256i ones = _mm256_set1_epi16(1);

        for (int bi = 0; bi < panel_len; ++bi)
        {
            const auto &blk = qp_panel[bi];
            __m256i d0[4], d1[4];

            auto run_groups_i16 = [&](int g0, int g1, __m256i (&out0)[4], __m256i (&out1)[4])
                __attribute__((always_inline)) {
                __m256i s0[4], s1[4];
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g0][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g0][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g0]);
                        s0[r] = _mm256_maddubs_epi16(w0, va);
                        s1[r] = _mm256_maddubs_epi16(w1, va);
                    }
                }
                for (int g = g0 + 1; g < g1; ++g)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g]);
                        s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                        s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                    }
                }
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
                {
                    out0[r] = _mm256_madd_epi16(s0[r], ones);
                    out1[r] = _mm256_madd_epi16(s1[r], ones);
                }
            };

            if constexpr (DotMode == SingleDotModeAVX2::U4_1wd)
            {
                run_groups_i16(0, 8, d0, d1);
            }
            else if constexpr (DotMode == SingleDotModeAVX2::U5_2wd)
            {
                run_groups_i16(0, 4, d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][0]), d0[r]);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][1]), d1[r]);
                }
                run_groups_i16(4, 8, d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
                {
                    d0[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0])), d0[r]);
                    d1[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1])), d1[r]);
                }
            }
            else if constexpr (DotMode == SingleDotModeAVX2::U6_4wd_Half2)
            {
                run_groups_i16(0, 2, d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][0]), d0[r]);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][1]), d1[r]);
                }
                run_groups_i16(2, 4, d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][0]),
                        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0])), d0[r]));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][1]),
                        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1])), d1[r]));
                }
                run_groups_i16(4, 6, d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][0]),
                        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0])), d0[r]));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][1]),
                        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1])), d1[r]));
                }
                run_groups_i16(6, 8, d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
                {
                    d0[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0])), d0[r]);
                    d1[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1])), d1[r]);
                }
            }
            else // U7_8wd
            {
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[0][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[0][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][0]);
                        d0[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones);
                        d1[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones);
                    }
                }
#pragma GCC unroll 7
                for (int g = 1; g < 8; ++g)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g]);
                        d0[r] = _mm256_add_epi32(d0[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones));
                        d1[r] = _mm256_add_epi32(d1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones));
                    }
                }
            }

            const __m256 s0 = _mm256_load_ps(blk.scale[0]);
            const __m256 s1 = _mm256_load_ps(blk.scale[1]);
            [[maybe_unused]] __m256 m0{}, m1{};
            if constexpr (HasMin && !ExactMultiScaleFP)
            {
                m0 = _mm256_load_ps(blk.min[0]);
                m1 = _mm256_load_ps(blk.min[1]);
            }
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r)
            {
                const __m256 va = _mm256_set1_ps(sa_tile[bi][r]);
                __m256i dot0 = d0[r];
                __m256i dot1 = d1[r];
                if constexpr (HasBias)
                {
                    const __m256i bias = _mm256_set1_epi32(b0_tile[bi][r]);
                    dot0 = _mm256_sub_epi32(dot0, bias);
                    dot1 = _mm256_sub_epi32(dot1, bias);
                }
                if constexpr (DotMode == SingleDotModeAVX2::U6_4wd_Half2)
                {
                    dot0 = _mm256_slli_epi32(dot0, 1);
                    dot1 = _mm256_slli_epi32(dot1, 1);
                }
                const __m256 fdot0 = _mm256_cvtepi32_ps(dot0);
                const __m256 fdot1 = _mm256_cvtepi32_ps(dot1);
                const __m256 prev0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 prev1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (ExactMultiScaleFP)
                {
                    __m256 c0v = _mm256_mul_ps(_mm256_mul_ps(va, s0), fdot0);
                    __m256 c1v = _mm256_mul_ps(_mm256_mul_ps(va, s1), fdot1);
                    if constexpr (HasMin)
                    {
                        const __m256 sum_f = _mm256_set1_ps(sf_tile[bi][r]);
                        const __m256 k0 = _mm256_mul_ps(_mm256_mul_ps(va, _mm256_load_ps(blk.min[0])), sum_f);
                        const __m256 k1 = _mm256_mul_ps(_mm256_mul_ps(va, _mm256_load_ps(blk.min[1])), sum_f);
                        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        {
                            c0v = addOrderedAVX2(c0v, k0);
                            c1v = addOrderedAVX2(c1v, k1);
                        }
                        else
                        {
                            c0v = _mm256_add_ps(c0v, k0);
                            c1v = _mm256_add_ps(c1v, k1);
                        }
                    }
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, c0v));
                        _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, c1v));
                    }
                    else
                    {
                        _mm256_store_ps(fp_buf[r][0], _mm256_add_ps(prev0, c0v));
                        _mm256_store_ps(fp_buf[r][1], _mm256_add_ps(prev1, c1v));
                    }
                }
                else if constexpr (HasMin)
                {
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        const __m256 sum_f = _mm256_set1_ps(sf_tile[bi][r]);
                        const __m256 c0 = addOrderedAVX2(
                            _mm256_mul_ps(_mm256_mul_ps(va, s0), fdot0),
                            _mm256_mul_ps(_mm256_mul_ps(va, m0), sum_f));
                        const __m256 c1 = addOrderedAVX2(
                            _mm256_mul_ps(_mm256_mul_ps(va, s1), fdot1),
                            _mm256_mul_ps(_mm256_mul_ps(va, m1), sum_f));
                        _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, c0));
                        _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, c1));
                    }
                    else
                    {
                        const __m256 vssa = _mm256_set1_ps(ssa_tile[bi][r]);
                        __m256 a0 = _mm256_fmadd_ps(fdot0, _mm256_mul_ps(va, s0), prev0);
                        a0 = _mm256_fmadd_ps(vssa, m0, a0);
                        _mm256_store_ps(fp_buf[r][0], a0);
                        __m256 a1 = _mm256_fmadd_ps(fdot1, _mm256_mul_ps(va, s1), prev1);
                        a1 = _mm256_fmadd_ps(vssa, m1, a1);
                        _mm256_store_ps(fp_buf[r][1], a1);
                    }
                }
                else
                {
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, _mm256_mul_ps(_mm256_mul_ps(va, s0), fdot0)));
                        _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, _mm256_mul_ps(_mm256_mul_ps(va, s1), fdot1)));
                    }
                    else
                    {
                        _mm256_store_ps(fp_buf[r][0], _mm256_fmadd_ps(fdot0, _mm256_mul_ps(va, s0), prev0));
                        _mm256_store_ps(fp_buf[r][1], _mm256_fmadd_ps(fdot1, _mm256_mul_ps(va, s1), prev1));
                    }
                }
            }
            if constexpr (FusedBpt)
            {
                ++in_tile;
                if (in_tile == k_tile_bpt || bi + 1 == panel_len)
                {
                    const __m256 vzero = _mm256_setzero_ps();
                    if (!tot_init)
                    {
#pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r)
                        {
                            _mm256_store_ps(tot_buf[r][0], _mm256_load_ps(fp_buf[r][0]));
                            _mm256_store_ps(tot_buf[r][1], _mm256_load_ps(fp_buf[r][1]));
                            _mm256_store_ps(fp_buf[r][0], vzero);
                            _mm256_store_ps(fp_buf[r][1], vzero);
                        }
                        tot_init = true;
                    }
                    else
                    {
#pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r)
                        {
                            const __m256 p0 = _mm256_load_ps(tot_buf[r][0]);
                            const __m256 p1 = _mm256_load_ps(tot_buf[r][1]);
                            const __m256 c0 = _mm256_load_ps(fp_buf[r][0]);
                            const __m256 c1 = _mm256_load_ps(fp_buf[r][1]);
                            if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            {
                                _mm256_store_ps(tot_buf[r][0], addOrderedAVX2(p0, c0));
                                _mm256_store_ps(tot_buf[r][1], addOrderedAVX2(p1, c1));
                            }
                            else
                            {
                                _mm256_store_ps(tot_buf[r][0], _mm256_add_ps(p0, c0));
                                _mm256_store_ps(tot_buf[r][1], _mm256_add_ps(p1, c1));
                            }
                            _mm256_store_ps(fp_buf[r][0], vzero);
                            _mm256_store_ps(fp_buf[r][1], vzero);
                        }
                    }
                    in_tile = 0;
                }
            }
        }

        if constexpr (FusedBpt)
        {
            const __m256 vzero = _mm256_setzero_ps();
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r)
            {
                __m256 o0 = _mm256_load_ps(tot_buf[r][0]);
                __m256 o1 = _mm256_load_ps(tot_buf[r][1]);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    if (append_zero_tail)
                    {
                        o0 = addOrderedAVX2(o0, vzero);
                        o1 = addOrderedAVX2(o1, vzero);
                    }
                }
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, o0);
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, o1);
            }
            return;
        }

        if (mode == PanelAccumModeAVX2::FoldOrdered)
        {
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r)
            {
                const __m256 prev0 = _mm256_loadu_ps(dst_buf[r] + col_base + 0);
                const __m256 prev1 = _mm256_loadu_ps(dst_buf[r] + col_base + 8);
                const __m256 cur0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 cur1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, addOrderedAVX2(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, addOrderedAVX2(prev1, cur1));
                }
                else
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_add_ps(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_add_ps(prev1, cur1));
                }
            }
        }
        else
        {
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r)
            {
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_load_ps(fp_buf[r][0]));
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_load_ps(fp_buf[r][1]));
            }
        }
    }

    template <PanelCodebookKindAVX2 Kind>
    __attribute__((noinline)) void runSingleScaleStripChunkPanelAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[kPanelChunkCols],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt,
        const float *const *scale_ptrs,
        int kb_range_start = 0,
        int cols_in_chunk = kPanelChunkCols,
        const int16_t *const *q5_sum_ptrs = nullptr,
        const PrepackedAVX2InputView *prepacked_a = nullptr) noexcept
    {
        constexpr SingleDotModeAVX2 DotMode =
            (Kind == PanelCodebookKindAVX2::Q4_K ||
             Kind == PanelCodebookKindAVX2::Q4_0 ||
             Kind == PanelCodebookKindAVX2::Q4_1 ||
             Kind == PanelCodebookKindAVX2::Q2_0 ||
             Kind == PanelCodebookKindAVX2::IQ1_S)   ? SingleDotModeAVX2::U4_1wd :
            (Kind == PanelCodebookKindAVX2::Q5_K ||
             Kind == PanelCodebookKindAVX2::Q5_0 ||
             Kind == PanelCodebookKindAVX2::Q5_1 ||
             Kind == PanelCodebookKindAVX2::MXFP4 ||
             Kind == PanelCodebookKindAVX2::IQ3_S)   ? SingleDotModeAVX2::U5_2wd :
            (Kind == PanelCodebookKindAVX2::IQ3_XXS) ? SingleDotModeAVX2::U6_4wd_Half2 :
                                                       SingleDotModeAVX2::U7_8wd;
        constexpr int Center =
            (Kind == PanelCodebookKindAVX2::Q4_0)    ? 8  :
            (Kind == PanelCodebookKindAVX2::Q5_0)    ? 16 :
            (Kind == PanelCodebookKindAVX2::MXFP4)   ? 12 :
            (Kind == PanelCodebookKindAVX2::Q2_0)    ? 1  :
            (Kind == PanelCodebookKindAVX2::IQ1_S)   ? 1  :
            (Kind == PanelCodebookKindAVX2::IQ3_S)   ? 16 :
            (Kind == PanelCodebookKindAVX2::IQ3_XXS) ? 32 :
            (Kind == PanelCodebookKindAVX2::IQ2_XXS) ? 64 : 0;
        constexpr bool HasMin =
            (Kind == PanelCodebookKindAVX2::Q4_K ||
             Kind == PanelCodebookKindAVX2::Q5_K ||
             Kind == PanelCodebookKindAVX2::Q4_1 ||
             Kind == PanelCodebookKindAVX2::Q5_1 ||
             Kind == PanelCodebookKindAVX2::IQ1_S);
        constexpr bool ExactMultiScaleFP =
            (Kind == PanelCodebookKindAVX2::IQ3_XXS ||
             Kind == PanelCodebookKindAVX2::IQ2_XXS ||
             Kind == PanelCodebookKindAVX2::IQ1_S);
        constexpr bool UseQ5Sum = (Kind == PanelCodebookKindAVX2::Q5_0);

        const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        const bool need_ssa = HasMin && !ExactMultiScaleFP && !ordered;
        const bool need_sf = HasMin && (ExactMultiScaleFP || ordered);
        const bool use_prepacked =
            (prepacked_a != nullptr &&
             prepacked_a->a_q8 != nullptr &&
             prepacked_a->sa != nullptr &&
             prepacked_a->total_rows >= strip_rows &&
             prepacked_a->k_blocks >= k_blocks &&
             (Center == 0 || (prepacked_a->ss_center == Center &&
                              prepacked_a->bias0 != nullptr &&
                              prepacked_a->packed_q5_sum == UseQ5Sum)) &&
             (!need_ssa || prepacked_a->ssa != nullptr) &&
             (!need_sf || prepacked_a->sf != nullptr));

        const auto &cache = detectedCacheSizesAVX2();
        const auto plan = computeAVX2CacheTilingPlan(
            cache, k_blocks - kb_range_start,
            /*is_dual_scale=*/false, /*is_wide_panel_block=*/false,
            /*is_q8_direct=*/false, isAVX2SmtContended());
        const int slice_depth = (use_prepacked && cache.l1d_bytes >= size_t{32u * 1024u})
            ? std::min(kMaxPanelDepth, std::max(16, plan.k_slice_depth))
            : std::clamp(plan.k_slice_depth, 8, kMaxPanelDepth);
        const size_t eff_l2 = std::max<size_t>(size_t{128u * 1024u}, cache.l2_bytes);
        const size_t per_row_slice_bytes = static_cast<size_t>(slice_depth) * 40u + static_cast<size_t>(kPanelChunkCols) * sizeof(float);
        const int slice_l2_band = (static_cast<int>((eff_l2 / 2u) / per_row_slice_bytes) / 4) * 4;
        const int outer_band = (std::clamp(slice_l2_band, std::max(8, plan.outer_band_rows), 512) / 4) * 4;
        const int pf_blocks = plan.prefetch_blocks;
        const int active_qps = std::clamp((cols_in_chunk + 15) / 16, 1, 4);
        const int active_cols = active_qps * 16;

        bool use_gather = false;
        if constexpr (Kind == PanelCodebookKindAVX2::IQ3_S ||
                      Kind == PanelCodebookKindAVX2::IQ3_XXS ||
                      Kind == PanelCodebookKindAVX2::IQ2_XXS ||
                      Kind == PanelCodebookKindAVX2::IQ1_S)
        {
            use_gather = avx2_cache_plan::fastAVX2GatherCaps().fast_gather32;
        }

        const int16_t *const *eff_q5_ptrs = q5_sum_ptrs;
        if constexpr (UseQ5Sum)
        {
            if (!use_prepacked && !eff_q5_ptrs)
            {
                thread_local std::vector<int16_t> fallback_q5_sums;
                thread_local std::vector<const int16_t *> fallback_q5_ptrs;
                const size_t total_row_kb = static_cast<size_t>(k_blocks);
                const size_t need = static_cast<size_t>(strip_rows) * total_row_kb;
                if (fallback_q5_sums.size() < need)
                    fallback_q5_sums.resize(need);
                if (fallback_q5_ptrs.size() < static_cast<size_t>(strip_rows))
                    fallback_q5_ptrs.resize(static_cast<size_t>(strip_rows));
                for (int r = 0; r < strip_rows; ++r)
                {
                    int16_t *dst = fallback_q5_sums.data() + static_cast<size_t>(r) * total_row_kb;
                    const Q8_1Block *src = row_ptrs[r];
                    for (int kb = kb_range_start; kb < k_blocks; ++kb)
                        dst[kb] = static_cast<int16_t>(q5::sumQ8(src[kb].qs));
                    fallback_q5_ptrs[static_cast<size_t>(r)] = dst;
                }
                eff_q5_ptrs = fallback_q5_ptrs.data();
            }
        }

        alignas(32) SingleScaleQuarterPanelBlockAVX2 panel_q[kMaxPanelDepth];
        thread_local std::vector<AlignedPanelChunkRowAVX2> ss_part_band_vec;
        const int parts = std::max(1, k_tiles);
        const bool can_fuse_small_bpt =
            (k_tiles > 1 && bpt > 0 && bpt < slice_depth && k_blocks > kb_range_start);

        for (int r0 = 0; r0 < strip_rows; r0 += outer_band)
        {
            const int rn = std::min(outer_band, strip_rows - r0);
            const Q8_1Block *const *r_ptrs = row_ptrs ? (row_ptrs + r0) : nullptr;
            const float *const *s_ptrs = scale_ptrs ? (scale_ptrs + r0) : nullptr;
            const int16_t *const *q5_ptrs = eff_q5_ptrs ? (eff_q5_ptrs + r0) : nullptr;
            float (*dst_band)[kPanelChunkCols] = out_buf + r0;
            const int rn_tiles = (rn + 3) / 4;

            auto consume_q = [&](int len, int kb_begin, int qp, float (*dst)[kPanelChunkCols], PanelAccumModeAVX2 mode) {
                if (use_prepacked)
                {
                    const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
                    for (int t = 0; t < rn_tiles; ++t)
                    {
                        const int gt = (r0 / 4) + t + prepacked_a->row_tile_offset;
                        const size_t blk_off = static_cast<size_t>(gt) * pk_stride + static_cast<size_t>(kb_begin);
                        const auto *a_t = reinterpret_cast<const int32_t (*)[4][8]>(prepacked_a->a_q8 + blk_off * 32u);
                        const auto *sa_t = reinterpret_cast<const float (*)[4]>(prepacked_a->sa + blk_off * 4u);
                        const auto *b0_t = (Center != 0)
                            ? reinterpret_cast<const int32_t (*)[4]>(prepacked_a->bias0 + blk_off * 4u)
                            : nullptr;
                        const auto *ssa_t = need_ssa
                            ? reinterpret_cast<const float (*)[4]>(prepacked_a->ssa + blk_off * 4u)
                            : nullptr;
                        const auto *sf_t = need_sf
                            ? reinterpret_cast<const float (*)[4]>(prepacked_a->sf + blk_off * 4u)
                            : nullptr;
                        if (ordered)
                        {
                            consumeSingleScaleQuarterTilePrepackedAVX2<
                                CPUProjectionNumericalPolicy::GPUAlignedExpert, DotMode, (Center != 0), HasMin, ExactMultiScaleFP>(
                                panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t, dst + t * 4, qp * 16, mode);
                        }
                        else
                        {
                            consumeSingleScaleQuarterTilePrepackedAVX2<
                                CPUProjectionNumericalPolicy::BackendNative, DotMode, (Center != 0), HasMin, ExactMultiScaleFP>(
                                panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t, dst + t * 4, qp * 16, mode);
                        }
                    }
                    return;
                }
                if (ordered)
                {
                    consumeSingleScaleQuarterRowsAVX2<
                        CPUProjectionNumericalPolicy::GPUAlignedExpert, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                        panel_q, len, r_ptrs, s_ptrs, q5_ptrs, rn, kb_begin, dst, qp * 16, mode);
                }
                else
                {
                    consumeSingleScaleQuarterRowsAVX2<
                        CPUProjectionNumericalPolicy::BackendNative, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                        panel_q, len, r_ptrs, s_ptrs, q5_ptrs, rn, kb_begin, dst, qp * 16, mode);
                }
            };

            if (can_fuse_small_bpt)
            {
                const int fused_kb_end = std::min(k_blocks, kb_range_start + parts * bpt);
                const int active_parts = (fused_kb_end - kb_range_start + bpt - 1) / bpt;
                const bool has_empty_tail = (active_parts < parts);
                const int group_blocks = std::max(bpt, (slice_depth / bpt) * bpt);
                for (int kb = kb_range_start; kb < fused_kb_end; kb += group_blocks)
                {
                    const int end = std::min(kb + group_blocks, fused_kb_end);
                    const bool is_first = (kb == kb_range_start);
                    const bool append_z = has_empty_tail && (end >= fused_kb_end);
                    for (int qp = 0; qp < active_qps; ++qp)
                    {
                        packSingleScaleQuarterAVX2<Kind>(packed, chunk, qp, kb, end, pf_blocks, use_gather, panel_q);
                        if (use_prepacked)
                        {
                            const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
                            for (int t = 0; t < rn_tiles; ++t)
                            {
                                const int gt = (r0 / 4) + t + prepacked_a->row_tile_offset;
                                const size_t blk_off = static_cast<size_t>(gt) * pk_stride + static_cast<size_t>(kb);
                                const auto *a_t = reinterpret_cast<const int32_t (*)[4][8]>(prepacked_a->a_q8 + blk_off * 32u);
                                const auto *sa_t = reinterpret_cast<const float (*)[4]>(prepacked_a->sa + blk_off * 4u);
                                const auto *b0_t = (Center != 0)
                                    ? reinterpret_cast<const int32_t (*)[4]>(prepacked_a->bias0 + blk_off * 4u)
                                    : nullptr;
                                const auto *ssa_t = need_ssa
                                    ? reinterpret_cast<const float (*)[4]>(prepacked_a->ssa + blk_off * 4u)
                                    : nullptr;
                                const auto *sf_t = need_sf
                                    ? reinterpret_cast<const float (*)[4]>(prepacked_a->sf + blk_off * 4u)
                                    : nullptr;
                                if (ordered)
                                {
                                    consumeSingleScaleQuarterTilePrepackedAVX2<
                                        CPUProjectionNumericalPolicy::GPUAlignedExpert, DotMode, (Center != 0), HasMin, ExactMultiScaleFP, true>(
                                        panel_q, end - kb, a_t, sa_t, b0_t, ssa_t, sf_t,
                                        dst_band + t * 4, qp * 16, PanelAccumModeAVX2::Write, is_first, bpt, append_z);
                                }
                                else
                                {
                                    consumeSingleScaleQuarterTilePrepackedAVX2<
                                        CPUProjectionNumericalPolicy::BackendNative, DotMode, (Center != 0), HasMin, ExactMultiScaleFP, true>(
                                        panel_q, end - kb, a_t, sa_t, b0_t, ssa_t, sf_t,
                                        dst_band + t * 4, qp * 16, PanelAccumModeAVX2::Write, is_first, bpt, append_z);
                                }
                            }
                        }
                        else if (ordered)
                        {
                            consumeSingleScaleQuarterRowsAVX2<
                                CPUProjectionNumericalPolicy::GPUAlignedExpert, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, true>(
                                panel_q, end - kb, r_ptrs, s_ptrs, q5_ptrs, rn, kb, dst_band, qp * 16,
                                PanelAccumModeAVX2::Write, is_first, bpt, append_z);
                        }
                        else
                        {
                            consumeSingleScaleQuarterRowsAVX2<
                                CPUProjectionNumericalPolicy::BackendNative, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, true>(
                                panel_q, end - kb, r_ptrs, s_ptrs, q5_ptrs, rn, kb, dst_band, qp * 16,
                                PanelAccumModeAVX2::Write, is_first, bpt, append_z);
                        }
                    }
                }
                continue;
            }

            for (int kt = 0; kt < parts; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? kb_range_start : std::min(kb_range_start + kt * bpt, k_blocks);
                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                if (kb_start >= kb_end)
                {
                    if (kt == 0)
                    {
                        for (int r = 0; r < rn; ++r)
                            std::memset(dst_band[r], 0, kPanelChunkCols * sizeof(float));
                        break;
                    }
                    if (ordered)
                    {
                        const __m256 z = _mm256_setzero_ps();
                        for (int r = 0; r < rn; ++r)
                            for (int c = 0; c < active_cols; c += 8)
                                _mm256_storeu_ps(dst_band[r] + c, addOrderedAVX2(_mm256_loadu_ps(dst_band[r] + c), z));
                    }
                    break;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= slice_depth);
                auto run_span = [&](float (*dst)[kPanelChunkCols], bool direct_fold) {
                    for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                    {
                        const int end = std::min(kb + slice_depth, kb_end);
                        const PanelAccumModeAVX2 mode = direct_fold
                            ? PanelAccumModeAVX2::FoldOrdered
                            : ((kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                        for (int qp = 0; qp < active_qps; ++qp)
                        {
                            packSingleScaleQuarterAVX2<Kind>(packed, chunk, qp, kb, end, pf_blocks, use_gather, panel_q);
                            consume_q(end - kb, kb, qp, dst, mode);
                        }
                    }
                };
                if (kt == 0 || can_fold_direct)
                {
                    run_span(dst_band, can_fold_direct);
                }
                else
                {
                    const int rn_pad = use_prepacked ? (rn_tiles * 4) : rn;
                    if (ss_part_band_vec.size() < static_cast<size_t>(rn_pad))
                        ss_part_band_vec.resize(static_cast<size_t>(rn_pad));
                    auto *const ss_part_band = reinterpret_cast<float (*)[kPanelChunkCols]>(ss_part_band_vec.data());
                    run_span(ss_part_band, false);
                    for (int r = 0; r < rn; ++r)
                    {
                        for (int c = 0; c < active_cols; c += 8)
                        {
                            const __m256 a = _mm256_loadu_ps(dst_band[r] + c);
                            const __m256 b = _mm256_loadu_ps(ss_part_band[r] + c);
                            _mm256_storeu_ps(dst_band[r] + c, ordered ? addOrderedAVX2(a, b) : _mm256_add_ps(a, b));
                        }
                    }
                }
            }
        }
    }

    // =========================================================================
    // Family B: Dual-Scale 16-Column 1-Quarter-at-a-Time Panel
    // =========================================================================

    enum class DualDotModeAVX2 : uint8_t
    {
        U4_2wd, ///< Unsigned [0..7]: 4 groups/half in INT16 (2 vpmaddwd/blk)
        U6_4wd, ///< Unsigned [0..63] (Q6_K): 2+2 groups/half in INT16 (2*2*63*128=32256 <= 32767, unconditionally -128 safe!)
        U7_8wd, ///< Unsigned [21..107] (+64 bias, IQ2_S/IQ2_XS): direct INT32 (0 vpabsb/vpsignb, 128 p0/p1 ops)
    };

    enum class DualScaleExtraKindAVX2 : uint8_t
    {
        None = 0,
        Q2KEmin,
        IQ1MSigns,
    };

    struct alignas(32) DualScaleQuarterPanelBlockAVX2
    {
        alignas(32) uint8_t q[8][2][32];    ///< [group 0..7][sub 0..1][32 bytes]
        alignas(32) float scale_low[2][8];  ///< [sub 0..1][8 FP32 scales for groups 0..3]
        alignas(32) float scale_high[2][8]; ///< [sub 0..1][8 FP32 scales for groups 4..7]
    };

    struct alignas(32) DualScaleExtraQuarterPanelBlockAVX2
    {
        alignas(32) uint8_t q[8][2][32];    ///< [group 0..7][sub 0..1][32 bytes]
        alignas(32) float scale_low[2][8];  ///< [sub 0..1][8 FP32 scales for groups 0..3]
        alignas(32) float scale_high[2][8]; ///< [sub 0..1][8 FP32 scales for groups 4..7]
        alignas(32) float extra0[2][8];     ///< Q2_K: emin_low; IQ1_M: delta0 (+/-0.125f)
        alignas(32) float extra1[2][8];     ///< Q2_K: emin_high; IQ1_M: delta1 (+/-0.125f)
        alignas(32) float extra2[2][8];     ///< IQ1_M: delta2 (+/-0.125f)
        alignas(32) float extra3[2][8];     ///< IQ1_M: delta3 (+/-0.125f)
    };

    /** @brief Decode `kb_end - kb_begin` blocks of one 16-column quarter `qp` of any Dual-Scale codebook. */
    template <PanelCodebookKindAVX2 Kind, typename PanelBlock>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void packDualScaleQuarterAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int qp,
        int kb_begin,
        int kb_end,
        int prefetch_blocks,
        bool use_gather,
        PanelBlock *panel_q) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        (void)use_gather;
        using Ops = multi_scale::SIMD<8>;
        using I = typename Ops::I;
        using F = typename Ops::F;
        using L = coded_metadata::Lanes<Ops>;
        namespace compact = multi_scale::avx2_compact;
        const int col0 = qp * 16;

        if constexpr (Kind == PanelCodebookKindAVX2::Q6_K)
        {
            const auto geometry = packed.geometry();
            const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
            const __m256i nibble_mask = _mm256_set1_epi8(0x0F);
            const __m256i bit_masks = _mm256_setr_epi8(
                0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, static_cast<char>(0x80),
                0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, static_cast<char>(0x80),
                0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, static_cast<char>(0x80),
                0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, static_cast<char>(0x80));
            const __m256i byte_dup = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
            const __m256i v10 = _mm256_set1_epi8(0x10);
            const __m256i v20 = _mm256_set1_epi8(0x20);
            auto expand_bits32 = [&](uint32_t mask, __m256i val) noexcept -> __m256i {
                const __m256i m = _mm256_set1_epi32(static_cast<int>(mask));
                const __m256i b = _mm256_shuffle_epi8(m, byte_dup);
                return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(b, bit_masks), bit_masks), val);
            };

            int out_base = 0;
            for (int first = kb_begin; first < kb_end;)
            {
                const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                const int sb_len = last - first;
                const auto *bases = reinterpret_cast<const uint16_t *>(data + geometry.headerOffset(0, first));
                const auto *unit_sb = data + geometry.blockOffset(0, first);

                const __m256 base0 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(bases + col0 + 0)));
                const __m256 base1 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(bases + col0 + 8)));
                const auto *unit = unit_sb;
                for (int bi = 0; bi < sb_len; ++bi, unit += geometry.block_stride)
                {
                    if (bi + prefetch_blocks < sb_len)
                    {
                        const char *const pf = reinterpret_cast<const char *>(
                            unit + static_cast<size_t>(prefetch_blocks) * geometry.block_stride);
                        for (int g = 0; g < 4; ++g)
                            _mm_prefetch(pf + static_cast<size_t>(g) * 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                        _mm_prefetch(pf + 1024u + static_cast<size_t>(qp) * 16u, _MM_HINT_T0);
                        _mm_prefetch(pf + 1536u + static_cast<size_t>(col0) * 2u, _MM_HINT_T0);
                    }
                    auto &dst = panel_q[out_base + bi];
                    for (int sub = 0; sub < 2; ++sub)
                    {
                        const int col = col0 + sub * 8;
                        const __m256 base_f32 = (sub == 0) ? base0 : base1;
                        const auto *coeffs = reinterpret_cast<const uint16_t *>(unit + 1536) + col;
                        const __m256i words = _mm256_cvtepu16_epi32(_mm_load_si128(
                            reinterpret_cast<const __m128i *>(coeffs)));
                        const __m256 sc_low = _mm256_mul_ps(
                            base_f32, _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(words, 24), 24)));
                        const __m256 sc_high = _mm256_mul_ps(
                            base_f32, _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(words, 16), 24)));
                        _mm256_store_ps(dst.scale_low[sub], sc_low);
                        _mm256_store_ps(dst.scale_high[sub], sc_high);

                        for (int g = 0; g < 4; ++g)
                        {
                            const __m256i raw = _mm256_load_si256(
                                reinterpret_cast<const __m256i *>(unit + g * 256 + col * 4));
                            __m256i lo = _mm256_and_si256(raw, nibble_mask);
                            __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), nibble_mask);
                            const uint8_t *ml_ptr = unit + 1024 + g * 64 + qp * 16;
                            const uint8_t *mh_ptr = unit + 1024 + (g + 4) * 64 + qp * 16;
                            uint32_t l0 = 0, l1 = 0, h0 = 0, h1 = 0;
                            std::memcpy(&l0, ml_ptr + sub * 4, 4);
                            std::memcpy(&l1, ml_ptr + 8 + sub * 4, 4);
                            std::memcpy(&h0, mh_ptr + sub * 4, 4);
                            std::memcpy(&h1, mh_ptr + 8 + sub * 4, 4);
                            lo = _mm256_or_si256(lo, _mm256_or_si256(expand_bits32(l0, v10), expand_bits32(l1, v20)));
                            hi = _mm256_or_si256(hi, _mm256_or_si256(expand_bits32(h0, v10), expand_bits32(h1, v20)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g][sub]), lo);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g + 4][sub]), hi);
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
            constexpr int CB =
                (Kind == PanelCodebookKindAVX2::Q3_K)   ? 9  :
                (Kind == PanelCodebookKindAVX2::Q2_K)   ? 10 :
                (Kind == PanelCodebookKindAVX2::IQ2_S)  ? 13 :
                (Kind == PanelCodebookKindAVX2::IQ2_XS) ? 14 : 17;
            constexpr auto enc = CPUNativeQuantisedEncoding::CompactMultiScale;
            constexpr auto geom = preparedBlockGeometry(enc, /*affine=*/false, CB, 0);
            constexpr auto data_off = preparedDataStride(enc, CB);
            const auto geo = packed.geometry();
            const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;

            int out_base = 0;
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                const int sb_len = next - k_sb;
                const auto *u_sb = root + geo.blockOffset(0, k_sb);
                const auto *hdr = root + geo.headerOffset(0, k_sb);

                for (int sub = 0; sub < 2; ++sub)
                {
                    const int col = col0 + sub * 8;
                    const auto header = L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, col);
                    const auto *u = u_sb;
                    for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                    {
                        if (sub == 0 && bi + prefetch_blocks < sb_len)
                        {
                            const char *const pf = reinterpret_cast<const char *>(
                                u + static_cast<size_t>(prefetch_blocks) * geom.block_stride);
                            _mm_prefetch(pf + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 256u)
                                _mm_prefetch(pf + 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 512u)
                                _mm_prefetch(pf + 512u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                        }
                        auto &dst = panel_q[out_base + bi];
                        if constexpr (Kind == PanelCodebookKindAVX2::Q2_K)
                        {
                            const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 0 * 256 + col * 4));
                            const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 1 * 256 + col * 4));
                            const __m256i m3 = _mm256_set1_epi32(0x03030303);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[0][sub]), _mm256_and_si256(w0, m3));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[1][sub]), _mm256_and_si256(_mm256_srli_epi32(w0, 2), m3));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2][sub]), _mm256_and_si256(_mm256_srli_epi32(w0, 4), m3));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[3][sub]), _mm256_and_si256(_mm256_srli_epi32(w0, 6), m3));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[4][sub]), _mm256_and_si256(w1, m3));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[5][sub]), _mm256_and_si256(_mm256_srli_epi32(w1, 2), m3));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[6][sub]), _mm256_and_si256(_mm256_srli_epi32(w1, 4), m3));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[7][sub]), _mm256_and_si256(_mm256_srli_epi32(w1, 6), m3));
                        }
                        else if constexpr (Kind == PanelCodebookKindAVX2::Q3_K)
                        {
                            const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 0 * 256 + col * 4));
                            const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 1 * 256 + col * 4));
                            const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 2 * 256 + col * 4));
                            const __m256i m3 = _mm256_set1_epi32(0x03030303);
                            const __m256i m4 = _mm256_set1_epi8(4);
                            const __m256i b_lo = _mm256_set1_epi32(0x08040201);
                            const __m256i b_hi = _mm256_set1_epi32(static_cast<int>(0x80402010u));
                            auto hi_bit = [&](__m256i rep, __m256i bits) noexcept -> __m256i {
                                return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep, bits), bits), m4);
                            };
                            const __m256i r0 = compact::repLaneByteAVX2<0>(w2);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[0][sub]), _mm256_or_si256(_mm256_and_si256(w0, m3), hi_bit(r0, b_lo)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[1][sub]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 2), m3), hi_bit(r0, b_hi)));
                            const __m256i r1 = compact::repLaneByteAVX2<1>(w2);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2][sub]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 4), m3), hi_bit(r1, b_lo)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[3][sub]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 6), m3), hi_bit(r1, b_hi)));
                            const __m256i r2 = compact::repLaneByteAVX2<2>(w2);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[4][sub]), _mm256_or_si256(_mm256_and_si256(w1, m3), hi_bit(r2, b_lo)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[5][sub]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 2), m3), hi_bit(r2, b_hi)));
                            const __m256i r3 = compact::repLaneByteAVX2<3>(w2);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[6][sub]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 4), m3), hi_bit(r3, b_lo)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[7][sub]), _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 6), m3), hi_bit(r3, b_hi)));
                        }
                        else if constexpr (Kind == PanelCodebookKindAVX2::IQ1_M)
                        {
                            // Compressed 32-bit kIQ1SPack32 (8 KiB) -> unsigned {0, 1, 2} (+1 biased)
                            const __m256i h1v = _mm256_cvtepu16_epi32(
                                _mm_loadu_si128(reinterpret_cast<const __m128i *>(u + 256 + col * 2)));
                            const __m256i m03 = _mm256_set1_epi8(0x03);
                            if (use_gather)
                            {
                                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + col * 4));
                                const __m256i mFF = _mm256_set1_epi32(0xFF);
                                const __m256i m700 = _mm256_set1_epi32(0x700);
                                const int *const g32 = reinterpret_cast<const int *>(multi_scale::kIQ1SPack32.data());
                                auto dec_q = [&]<int Q>() noexcept {
                                    const __m256i lo8 = (Q == 0) ? _mm256_and_si256(w0, mFF)
                                                                 : _mm256_and_si256(_mm256_srli_epi32(w0, Q * 8), mFF);
                                    __m256i hi_bits;
                                    if constexpr (Q == 0) hi_bits = _mm256_and_si256(_mm256_slli_epi32(h1v, 8), m700);
                                    else if constexpr (Q == 1) hi_bits = _mm256_and_si256(_mm256_slli_epi32(h1v, 4), m700);
                                    else if constexpr (Q == 2) hi_bits = _mm256_and_si256(h1v, m700);
                                    else hi_bits = _mm256_and_si256(_mm256_srli_epi32(h1v, 4), m700);
                                    const __m256i pk = _mm256_i32gather_epi32(g32, _mm256_or_si256(lo8, hi_bits), 4);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), _mm256_and_si256(pk, m03));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), _mm256_and_si256(_mm256_srli_epi16(pk, 4), m03));
                                };
                                dec_q.template operator()<0>();
                                dec_q.template operator()<1>();
                                dec_q.template operator()<2>();
                                dec_q.template operator()<3>();
                            }
                            else
                            {
                                const uint8_t *const p0 = u + col * 4;
                                uint16_t h16[8];
                                std::memcpy(h16, u + 256 + col * 2, 16);
                                uint32_t h[8];
#pragma GCC unroll 8
                                for (int c = 0; c < 8; ++c) h[c] = h16[c];
                                auto dec_q = [&]<int Q>() noexcept {
                                    auto idx_c = [&](int c) noexcept -> uint32_t {
                                        uint32_t hi_bits;
                                        if constexpr (Q == 0) hi_bits = (h[c] << 8) & 0x700u;
                                        else if constexpr (Q == 1) hi_bits = (h[c] << 4) & 0x700u;
                                        else if constexpr (Q == 2) hi_bits = h[c] & 0x700u;
                                        else hi_bits = (h[c] >> 4) & 0x700u;
                                        return static_cast<uint32_t>(p0[c * 4 + Q]) | hi_bits;
                                    };
                                    const __m256i pk = compact::loadGrid4DirectAVX2(
                                        multi_scale::kIQ1SPack32.data(),
                                        idx_c(0), idx_c(1), idx_c(2), idx_c(3),
                                        idx_c(4), idx_c(5), idx_c(6), idx_c(7));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), _mm256_and_si256(pk, m03));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), _mm256_and_si256(_mm256_srli_epi16(pk, 4), m03));
                                };
                                dec_q.template operator()<0>();
                                dec_q.template operator()<1>();
                                dec_q.template operator()<2>();
                                dec_q.template operator()<3>();
                            }
                            // Store pure FP32 sign-bit masks (0x00000000 / 0x80000000) so consumer applies
                            // exact (+/-0.125f) * qsum via 1-cycle vxorps(0.125f * float(qsum), sign_mask).
                            const __m256i one = _mm256_set1_epi32(1);
                            auto sign_mask = [&](int bit) noexcept -> __m256 {
                                return _mm256_castsi256_ps(_mm256_slli_epi32(
                                    _mm256_and_si256(_mm256_srli_epi32(h1v, bit), one), 31));
                            };
                            _mm256_store_ps(dst.extra0[sub], sign_mask(3));
                            _mm256_store_ps(dst.extra1[sub], sign_mask(7));
                            _mm256_store_ps(dst.extra2[sub], sign_mask(11));
                            _mm256_store_ps(dst.extra3[sub], sign_mask(15));
                        }
                        else // IQ2_S (13) or IQ2_XS (14): compressed kIQ2*Pack32 -> unsigned +64 biased [21, 107] (U7_8wd)
                        {
                            const uint8_t *const p0 = u + 0 * 256 + col * 4;
                            const uint8_t *const p1 = u + 1 * 256 + col * 4;
                            const __m256i w1_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                            const __m256i w1 = (CB == 13) ? w1_raw : compact::restoreSignParityAVX2(w1_raw);
                            const __m256i w2_raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                                reinterpret_cast<const __m128i *>(u + 512 + col)));
                            const __m256i w2 = (CB == 14) ? compact::restoreSignParityAVX2(w2_raw) : w2_raw;
                            const uint32_t *const table32 = (CB == 13)
                                ? multi_scale::kIQ2SPack32.data()
                                : multi_scale::kIQ2XSPack32.data();
                            const __m256i m0F = _mm256_set1_epi8(0x0F);
                            const __m256i iq2_lut = _mm256_broadcastsi128_si256(
                                _mm_setr_epi8(8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
                            if (use_gather)
                            {
                                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                                const __m256i mFF = _mm256_set1_epi32(0xFF);
                                const __m256i mHi = _mm256_set1_epi32((CB == 13) ? 0x300 : 0x100);
                                const int *const g32 = reinterpret_cast<const int *>(table32);
                                auto dec_q = [&]<int Q>() noexcept {
                                    const __m256i lo8 = (Q == 0) ? _mm256_and_si256(w0, mFF)
                                                                 : _mm256_and_si256(_mm256_srli_epi32(w0, Q * 8), mFF);
                                    constexpr int sh = (CB == 13) ? (8 - Q * 2) : (8 - Q);
                                    const __m256i idx = _mm256_or_si256(lo8, _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh), mHi));
                                    const __m256i pk = _mm256_i32gather_epi32(g32, idx, 4);
                                    const __m256i lo = _mm256_shuffle_epi8(iq2_lut, _mm256_and_si256(pk, m0F));
                                    const __m256i hi = _mm256_shuffle_epi8(iq2_lut, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m0F));
                                    constexpr int sb = 5 + Q;
                                    const __m256i sw = (sb < 8) ? w1 : w2;
                                    const __m256i signs = compact::repLaneByteAVX2<sb % 4>(sw);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), compact::signGridPlus64AVX2<0>(lo, signs));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), compact::signGridPlus64AVX2<1>(hi, signs));
                                };
                                dec_q.template operator()<0>();
                                dec_q.template operator()<1>();
                                dec_q.template operator()<2>();
                                dec_q.template operator()<3>();
                            }
                            else
                            {
                                uint32_t qh[8];
#pragma GCC unroll 8
                                for (int c = 0; c < 8; ++c) qh[c] = p1[c * 4];
                                auto dec_q = [&]<int Q>() noexcept {
                                    auto idx_c = [&](int c) noexcept -> uint32_t {
                                        uint32_t v = p0[c * 4 + Q];
                                        if constexpr (CB == 13) v |= (qh[c] << (8 - Q * 2)) & 0x300u;
                                        else v |= (qh[c] << (8 - Q)) & 0x100u;
                                        return v;
                                    };
                                    const __m256i pk = compact::loadGrid4DirectAVX2(
                                        table32,
                                        idx_c(0), idx_c(1), idx_c(2), idx_c(3),
                                        idx_c(4), idx_c(5), idx_c(6), idx_c(7));
                                    const __m256i lo = _mm256_shuffle_epi8(iq2_lut, _mm256_and_si256(pk, m0F));
                                    const __m256i hi = _mm256_shuffle_epi8(iq2_lut, _mm256_and_si256(_mm256_srli_epi16(pk, 4), m0F));
                                    constexpr int sb = 5 + Q;
                                    const __m256i sw = (sb < 8) ? w1 : w2;
                                    const __m256i signs = compact::repLaneByteAVX2<sb % 4>(sw);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), compact::signGridPlus64AVX2<0>(lo, signs));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), compact::signGridPlus64AVX2<1>(hi, signs));
                                };
                                dec_q.template operator()<0>();
                                dec_q.template operator()<1>();
                                dec_q.template operator()<2>();
                                dec_q.template operator()<3>();
                            }
                            if constexpr (CB == 14)
                            {
                                const I rw1 = std::bit_cast<I>(w1_raw);
                                const I rw2 = std::bit_cast<I>(w2_raw);
                                const I code = ((rw1 >> 15) & 1) | ((rw1 >> 22) & 2) | ((rw1 >> 29) & 4) | ((rw2 >> 4) & 8) | (rw1 & 0xF0);
                                const auto factors = coded_metadata::reconstruct<14, Ops>(code, header);
                                std::memcpy(dst.scale_low[sub], &factors.primary, 32);
                                std::memcpy(dst.scale_high[sub], &factors.secondary, 32);
                                continue;
                            }
                        }

                        const auto code = multi_scale::compactCode<CB, Ops>(u, static_cast<int>(data_off), col);
                        if constexpr (Kind == PanelCodebookKindAVX2::IQ2_S)
                        {
                            const F low_c = __builtin_convertvector(code & 15, F);
                            const F high_c = __builtin_convertvector((code >> 4) & 15, F);
                            const F base = L::half(header);
                            const F sc0 = (base * (low_c + 0.5f)) * 0.25f;
                            const F sc1 = (base * (high_c + 0.5f)) * 0.25f;
                            std::memcpy(dst.scale_low[sub], &sc0, 32);
                            std::memcpy(dst.scale_high[sub], &sc1, 32);
                        }
                        else
                        {
                            const auto factors = coded_metadata::reconstruct<static_cast<uint8_t>(CB), Ops>(code, header);
                            std::memcpy(dst.scale_low[sub], &factors.primary, 32);
                            std::memcpy(dst.scale_high[sub], &factors.secondary, 32);
                            if constexpr (Kind == PanelCodebookKindAVX2::Q2_K)
                            {
                                std::memcpy(dst.extra0[sub], &factors.emin_low, 32);
                                std::memcpy(dst.extra1[sub], &factors.emin_high, 32);
                            }
                        }
                    }
                }
                out_base += sb_len;
                k_sb = next;
            }
        }
    }

    /** @brief Zero-spill 4-row x 16-col AVX2 consumer for all 6 Dual-Scale codebooks (all unconditionally -128 safe!). */
    template <bool Ordered, DualDotModeAVX2 DotMode, int Center, DualScaleExtraKindAVX2 ExtraKind,
              int R, typename PanelBlock>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeDualScaleQuarterTileAVX2(
        const PanelBlock *qp_panel,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const int16_t *const *low_sum_ptrs,
        const float *const *scale_ptrs,
        const std::array<int16_t, 4> *const *qsums_ptrs,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(R >= 1 && R <= 4);
        constexpr int kSaCap = (ExtraKind == DualScaleExtraKindAVX2::None) ? kMaxPanelDepth : kMaxExtraPanelDepth;
        constexpr bool kQ2K = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin);
        constexpr bool kIQ1M = (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns);
        if constexpr (!kIQ1M)
            (void)qsums_ptrs;
        const Q8_1Block *a[R];
        float sa_tile[R][kSaCap];
        [[maybe_unused]] int32_t bias0_tile[(Center != 0) ? R : 1][(Center != 0) ? kSaCap : 1];
        [[maybe_unused]] int32_t bias1_tile[(Center != 0) ? R : 1][(Center != 0) ? kSaCap : 1];
        [[maybe_unused]] float f0_tile[kQ2K ? R : 1][kQ2K ? kSaCap : 1];
        [[maybe_unused]] float f1_tile[kQ2K ? R : 1][kQ2K ? kSaCap : 1];
        [[maybe_unused]] float qf_tile[kIQ1M ? R : 1][kIQ1M ? kSaCap : 1][4];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            a[r] = row_ptrs[r] + kb_begin;
            const int16_t *const lsp = (!kIQ1M && low_sum_ptrs) ? (low_sum_ptrs[r] + kb_begin) : nullptr;
            const std::array<int16_t, 4> *const qsp = kIQ1M ? (qsums_ptrs[r] + kb_begin) : nullptr;
            const float *const sp = (scale_ptrs && scale_ptrs[r]) ? (scale_ptrs[r] + kb_begin) : nullptr;
            for (int bi = 0; bi < panel_len; ++bi)
            {
                sa_tile[r][bi] = sp ? sp[bi] : nativeQuantisedFP16ScaleToFP32(a[r][bi].d);
                if constexpr (kIQ1M)
                {
                    const auto &q4 = qsp[bi];
                    const int sum0 = static_cast<int>(q4[0]) + static_cast<int>(q4[1]);
                    const int sum1 = static_cast<int>(q4[2]) + static_cast<int>(q4[3]);
                    if constexpr (Center != 0)
                    {
                        bias0_tile[r][bi] = Center * sum0;
                        bias1_tile[r][bi] = Center * sum1;
                    }
                    qf_tile[r][bi][0] = 0.125f * static_cast<float>(q4[0]);
                    qf_tile[r][bi][1] = 0.125f * static_cast<float>(q4[1]);
                    qf_tile[r][bi][2] = 0.125f * static_cast<float>(q4[2]);
                    qf_tile[r][bi][3] = 0.125f * static_cast<float>(q4[3]);
                }
                else
                {
                    const int sum0 = static_cast<int>(lsp[bi]);
                    const int sum1 = static_cast<int>(a[r][bi].sum_qs) - sum0;
                    if constexpr (Center != 0)
                    {
                        bias0_tile[r][bi] = Center * sum0;
                        bias1_tile[r][bi] = Center * sum1;
                    }
                    if constexpr (kQ2K)
                    {
                        f0_tile[r][bi] = static_cast<float>(sum0);
                        f1_tile[r][bi] = static_cast<float>(sum1);
                    }
                }
            }
        }
        const bool load_init = (mode == PanelAccumModeAVX2::Accumulate);
        alignas(32) float fp_buf[R][2][8];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            _mm256_store_ps(fp_buf[r][0], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 0) : _mm256_setzero_ps());
            _mm256_store_ps(fp_buf[r][1], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 8) : _mm256_setzero_ps());
        }

        for (int bi = 0; bi < panel_len; ++bi)
        {
            const auto &blk = qp_panel[bi];

            auto compute_half = [&](auto g_begin_c, __m256i (&d0)[R], __m256i (&d1)[R]) noexcept {
                constexpr int g_begin = decltype(g_begin_c)::value;
                if constexpr (DotMode == DualDotModeAVX2::U4_2wd)
                {
                    __m256i s0[R], s1[R];
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g_begin][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g_begin][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g_begin * 4));
                            s0[r] = _mm256_maddubs_epi16(w0, va);
                            s1[r] = _mm256_maddubs_epi16(w1, va);
                        }
                        pinAccPairsAVX2<R>(s0, s1);
                    }
#pragma GCC unroll 3
                    for (int g = g_begin + 1; g < g_begin + 4; ++g)
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                            s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                            s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                        }
                        pinAccPairsAVX2<R>(s0, s1);
                    }
                    const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        d0[r] = _mm256_madd_epi16(s0[r], ones);
                        d1[r] = _mm256_madd_epi16(s1[r], ones);
                    }
                }
                else if constexpr (DotMode == DualDotModeAVX2::U6_4wd)
                {
                    // Q6_K [0..63]: 2 * 2 * 63 * 128 = 32,256 <= 32,767 -> unconditionally -128 safe!
                    alignas(32) int32_t d_tmp0[R][8], d_tmp1[R][8];
                    auto run_pair = [&](auto p_begin_c, bool second) noexcept {
                        constexpr int p_begin = decltype(p_begin_c)::value;
                        __m256i s0[R], s1[R];
                        {
                            const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[p_begin][0]));
                            const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[p_begin][1]));
#pragma GCC unroll 4
                            for (int r = 0; r < R; ++r)
                            {
                                const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], p_begin * 4));
                                s0[r] = _mm256_maddubs_epi16(w0, va);
                                s1[r] = _mm256_maddubs_epi16(w1, va);
                            }
                            pinAccPairsAVX2<R>(s0, s1);
                        }
                        {
                            const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[p_begin + 1][0]));
                            const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[p_begin + 1][1]));
#pragma GCC unroll 4
                            for (int r = 0; r < R; ++r)
                            {
                                const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], (p_begin + 1) * 4));
                                s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                                s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                            }
                            pinAccPairsAVX2<R>(s0, s1);
                        }
                        const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i v0 = _mm256_madd_epi16(s0[r], ones);
                            const __m256i v1 = _mm256_madd_epi16(s1[r], ones);
                            if (!second)
                            {
                                _mm256_store_si256(reinterpret_cast<__m256i *>(d_tmp0[r]), v0);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(d_tmp1[r]), v1);
                            }
                            else
                            {
                                d0[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_tmp0[r])), v0);
                                d1[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_tmp1[r])), v1);
                            }
                        }
                    };
                    run_pair(std::integral_constant<int, g_begin>{}, false);
                    run_pair(std::integral_constant<int, g_begin + 2>{}, true);
                }
                else // U7_8wd (IQ2_S, IQ2_XS): unsigned [21..107] (+64 bias), direct INT32, 0 spills, unconditionally -128 safe!
                {
                    const __m256i ones = _mm256_set1_epi16(1);
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g_begin][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g_begin][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g_begin * 4));
                            d0[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones);
                            d1[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones);
                        }
                        pinAccPairsAVX2<R>(d0, d1);
                    }
#pragma GCC unroll 3
                    for (int g = g_begin + 1; g < g_begin + 4; ++g)
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                            d0[r] = _mm256_add_epi32(d0[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones));
                            d1[r] = _mm256_add_epi32(d1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones));
                        }
                        pinAccPairsAVX2<R>(d0, d1);
                    }
                }
            };

            // Pass 1: Low half (g = 0..3) -> compute lt_buf[r][0..1] in L1d.
            alignas(32) float lt_buf[R][2][8];
            {
                __m256i dl0[R], dl1[R];
                compute_half(std::integral_constant<int, 0>{}, dl0, dl1);
                const __m256 sl0 = _mm256_load_ps(blk.scale_low[0]);
                const __m256 sl1 = _mm256_load_ps(blk.scale_low[1]);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    __m256i c0 = dl0[r];
                    __m256i c1 = dl1[r];
                    if constexpr (Center != 0)
                    {
                        const __m256i bias0 = _mm256_set1_epi32(bias0_tile[r][bi]);
                        c0 = _mm256_sub_epi32(c0, bias0);
                        c1 = _mm256_sub_epi32(c1, bias0);
                    }
                    _mm256_store_ps(lt_buf[r][0], _mm256_mul_ps(sl0, _mm256_cvtepi32_ps(c0)));
                    _mm256_store_ps(lt_buf[r][1], _mm256_mul_ps(sl1, _mm256_cvtepi32_ps(c1)));
                }
            }

            // Pass 2: High half (g = 4..7) -> combine lt + ht and accumulate into fp_buf.
            {
                __m256i dh0[R], dh1[R];
                compute_half(std::integral_constant<int, 4>{}, dh0, dh1);
                [[maybe_unused]] const __m256 sh0 = (ExtraKind == DualScaleExtraKindAVX2::None)
                    ? _mm256_load_ps(blk.scale_high[0]) : _mm256_setzero_ps();
                [[maybe_unused]] const __m256 sh1 = (ExtraKind == DualScaleExtraKindAVX2::None)
                    ? _mm256_load_ps(blk.scale_high[1]) : _mm256_setzero_ps();
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    const __m256 act_scale = _mm256_set1_ps(sa_tile[r][bi]);
                    auto finish_sub = [&](int sub, __m256i d_hi) noexcept {
                        const __m256 sh = (ExtraKind == DualScaleExtraKindAVX2::None)
                            ? ((sub == 0) ? sh0 : sh1)
                            : _mm256_load_ps(blk.scale_high[sub]);
                        const __m256i centered = (Center == 0)
                            ? d_hi
                            : _mm256_sub_epi32(d_hi, _mm256_set1_epi32(bias1_tile[r][bi]));
                        const __m256 ht = _mm256_mul_ps(sh, _mm256_cvtepi32_ps(centered));
                        const __m256 lt = _mm256_load_ps(lt_buf[r][sub]);
                        __m256 contrib = _mm256_mul_ps(act_scale, _mm256_add_ps(lt, ht));
                        if constexpr (kQ2K)
                        {
                            const __m256 c0 = _mm256_mul_ps(_mm256_load_ps(blk.extra0[sub]), _mm256_set1_ps(f0_tile[r][bi]));
                            const __m256 c1 = _mm256_mul_ps(_mm256_load_ps(blk.extra1[sub]), _mm256_set1_ps(f1_tile[r][bi]));
                            const __m256 corr = _mm256_mul_ps(act_scale, _mm256_add_ps(c0, c1));
                            contrib = _mm256_add_ps(contrib, corr);
                        }
                        else if constexpr (kIQ1M)
                        {
                            const __m256 d0v = _mm256_xor_ps(_mm256_set1_ps(qf_tile[r][bi][0]), _mm256_load_ps(blk.extra0[sub]));
                            const __m256 d1v = _mm256_xor_ps(_mm256_set1_ps(qf_tile[r][bi][1]), _mm256_load_ps(blk.extra1[sub]));
                            const __m256 c0 = _mm256_mul_ps(_mm256_add_ps(d0v, d1v), _mm256_load_ps(blk.scale_low[sub]));
                            const __m256 d2v = _mm256_xor_ps(_mm256_set1_ps(qf_tile[r][bi][2]), _mm256_load_ps(blk.extra2[sub]));
                            const __m256 d3v = _mm256_xor_ps(_mm256_set1_ps(qf_tile[r][bi][3]), _mm256_load_ps(blk.extra3[sub]));
                            const __m256 c1 = _mm256_mul_ps(_mm256_add_ps(d2v, d3v), sh);
                            const __m256 corr = _mm256_mul_ps(act_scale, _mm256_add_ps(c0, c1));
                            contrib = _mm256_add_ps(contrib, corr);
                        }
                        const __m256 prev = _mm256_load_ps(fp_buf[r][sub]);
                        _mm256_store_ps(fp_buf[r][sub],
                            Ordered ? addOrderedAVX2(prev, contrib) : _mm256_add_ps(prev, contrib));
                    };
                    finish_sub(0, dh0[r]);
                    finish_sub(1, dh1[r]);
                }
            }
        }

        if (mode == PanelAccumModeAVX2::FoldOrdered)
        {
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                const __m256 prev0 = _mm256_loadu_ps(dst_buf[r] + col_base + 0);
                const __m256 prev1 = _mm256_loadu_ps(dst_buf[r] + col_base + 8);
                const __m256 cur0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 cur1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (Ordered)
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, addOrderedAVX2(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, addOrderedAVX2(prev1, cur1));
                }
                else
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_add_ps(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_add_ps(prev1, cur1));
                }
            }
        }
        else
        {
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_load_ps(fp_buf[r][0]));
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_load_ps(fp_buf[r][1]));
            }
        }
    }

    template <bool Ordered, DualDotModeAVX2 DotMode, int Center, DualScaleExtraKindAVX2 ExtraKind, typename PanelBlock>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeDualScaleQuarterRowsAVX2(
        const PanelBlock *panel_q,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const int16_t *const *low_sum_ptrs,
        const float *const *scale_ptrs,
        const std::array<int16_t, 4> *const *qsums_ptrs,
        int strip_rows,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode) noexcept
    {
        int r = 0;
        for (; r + 4 <= strip_rows; r += 4)
        {
            if (r + 4 < strip_rows)
            {
                const int pf_lim = std::min(r + 8, strip_rows);
                for (int pr = r + 4; pr < pf_lim; ++pr)
                    _mm_prefetch(reinterpret_cast<const char *>(row_ptrs[pr] + kb_begin), _MM_HINT_T0);
            }
            consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, 4>(
                panel_q, panel_len, row_ptrs + r,
                low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                scale_ptrs ? (scale_ptrs + r) : nullptr,
                qsums_ptrs ? (qsums_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode);
        }
        const int rem = strip_rows - r;
        if (rem == 3)
            consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, 3>(
                panel_q, panel_len, row_ptrs + r,
                low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                scale_ptrs ? (scale_ptrs + r) : nullptr,
                qsums_ptrs ? (qsums_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode);
        else if (rem == 2)
            consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, 2>(
                panel_q, panel_len, row_ptrs + r,
                low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                scale_ptrs ? (scale_ptrs + r) : nullptr,
                qsums_ptrs ? (qsums_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode);
        else if (rem == 1)
            consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, 1>(
                panel_q, panel_len, row_ptrs + r,
                low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                scale_ptrs ? (scale_ptrs + r) : nullptr,
                qsums_ptrs ? (qsums_ptrs + r) : nullptr,
                kb_begin, dst_buf + r, col_base, mode);
    }

    template <bool Ordered, DualDotModeAVX2 DotMode, bool HasBias, DualScaleExtraKindAVX2 ExtraKind, typename PanelBlock>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeDualScaleQuarterTilePrepackedAVX2(
        const PanelBlock *qp_panel,
        int panel_len,
        const int32_t (*a_tile)[4][8],
        const float (*sa_tile)[4],
        const int32_t (*b0_tile)[4],
        const int32_t (*b1_tile)[4],
        const float (*f0_tile)[4],
        const float (*f1_tile)[4],
        const std::array<float, 4> (*qf_tile)[4],
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        constexpr bool kQ2K = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin);
        constexpr bool kIQ1M = (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns);
        if constexpr (!HasBias)
        {
            (void)b0_tile;
            (void)b1_tile;
        }
        if constexpr (!kQ2K)
        {
            (void)f0_tile;
            (void)f1_tile;
        }
        if constexpr (!kIQ1M)
            (void)qf_tile;

        const bool load_init = (mode == PanelAccumModeAVX2::Accumulate);
        alignas(32) float fp_buf[4][2][8];
        alignas(32) float lt_buf[4][2][8];
        alignas(32) int32_t dtmp[4][2][8];
#pragma GCC unroll 4
        for (int r = 0; r < 4; ++r)
        {
            _mm256_store_ps(fp_buf[r][0], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 0) : _mm256_setzero_ps());
            _mm256_store_ps(fp_buf[r][1], load_init ? _mm256_loadu_ps(dst_buf[r] + col_base + 8) : _mm256_setzero_ps());
        }
        const __m256i ones = _mm256_set1_epi16(1);

        for (int bi = 0; bi < panel_len; ++bi)
        {
            const auto &blk = qp_panel[bi];

            auto run_groups_i16 = [&](int g0, int g1, __m256i (&out0)[4], __m256i (&out1)[4])
                __attribute__((always_inline)) {
                __m256i s0[4], s1[4];
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g0][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g0][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g0]);
                        s0[r] = _mm256_maddubs_epi16(w0, va);
                        s1[r] = _mm256_maddubs_epi16(w1, va);
                    }
                }
                for (int g = g0 + 1; g < g1; ++g)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g]);
                        s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                        s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                    }
                }
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
                {
                    out0[r] = _mm256_madd_epi16(s0[r], ones);
                    out1[r] = _mm256_madd_epi16(s1[r], ones);
                }
            };

            auto compute_half = [&](int g_begin, __m256i (&d0)[4], __m256i (&d1)[4])
                __attribute__((always_inline)) {
                if constexpr (DotMode == DualDotModeAVX2::U4_2wd)
                {
                    run_groups_i16(g_begin, g_begin + 4, d0, d1);
                }
                else if constexpr (DotMode == DualDotModeAVX2::U6_4wd)
                {
                    run_groups_i16(g_begin, g_begin + 2, d0, d1);
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
                    {
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][0]), d0[r]);
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][1]), d1[r]);
                    }
                    run_groups_i16(g_begin + 2, g_begin + 4, d0, d1);
#pragma GCC unroll 4
                    for (int r = 0; r < 4; ++r)
                    {
                        d0[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0])), d0[r]);
                        d1[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1])), d1[r]);
                    }
                }
                else // U7_8wd
                {
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g_begin][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g_begin][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g_begin]);
                            d0[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones);
                            d1[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones);
                        }
                    }
                    for (int g = g_begin + 1; g < g_begin + 4; ++g)
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g]);
                            d0[r] = _mm256_add_epi32(d0[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones));
                            d1[r] = _mm256_add_epi32(d1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones));
                        }
                    }
                }
            };

            __m256i d0[4], d1[4];
            compute_half(0, d0, d1);
            {
                const __m256 sl0 = _mm256_load_ps(blk.scale_low[0]);
                const __m256 sl1 = _mm256_load_ps(blk.scale_low[1]);
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
                {
                    __m256i c0 = d0[r];
                    __m256i c1 = d1[r];
                    if constexpr (HasBias)
                    {
                        const __m256i bias0 = _mm256_set1_epi32(b0_tile[bi][r]);
                        c0 = _mm256_sub_epi32(c0, bias0);
                        c1 = _mm256_sub_epi32(c1, bias0);
                    }
                    _mm256_store_ps(lt_buf[r][0], _mm256_mul_ps(sl0, _mm256_cvtepi32_ps(c0)));
                    _mm256_store_ps(lt_buf[r][1], _mm256_mul_ps(sl1, _mm256_cvtepi32_ps(c1)));
                }
            }

            compute_half(4, d0, d1);
            {
                const __m256 sh0 = _mm256_load_ps(blk.scale_high[0]);
                const __m256 sh1 = _mm256_load_ps(blk.scale_high[1]);
#pragma GCC unroll 4
                for (int r = 0; r < 4; ++r)
                {
                    const __m256 act_scale = _mm256_set1_ps(sa_tile[bi][r]);
                    for (int sub = 0; sub < 2; ++sub)
                    {
                        const __m256 sh = (sub == 0) ? sh0 : sh1;
                        __m256i dh = (sub == 0) ? d0[r] : d1[r];
                        if constexpr (HasBias)
                            dh = _mm256_sub_epi32(dh, _mm256_set1_epi32(b1_tile[bi][r]));
                        __m256 contrib = _mm256_mul_ps(act_scale,
                            _mm256_add_ps(_mm256_load_ps(lt_buf[r][sub]), _mm256_mul_ps(sh, _mm256_cvtepi32_ps(dh))));
                        if constexpr (kQ2K)
                        {
                            const __m256 c0 = _mm256_mul_ps(_mm256_load_ps(blk.extra0[sub]), _mm256_set1_ps(f0_tile[bi][r]));
                            const __m256 c1 = _mm256_mul_ps(_mm256_load_ps(blk.extra1[sub]), _mm256_set1_ps(f1_tile[bi][r]));
                            contrib = _mm256_add_ps(contrib, _mm256_mul_ps(act_scale, _mm256_add_ps(c0, c1)));
                        }
                        else if constexpr (kIQ1M)
                        {
                            const auto &qf = qf_tile[bi][r];
                            const __m256 c0 = _mm256_mul_ps(_mm256_add_ps(
                                _mm256_xor_ps(_mm256_set1_ps(qf[0]), _mm256_load_ps(blk.extra0[sub])),
                                _mm256_xor_ps(_mm256_set1_ps(qf[1]), _mm256_load_ps(blk.extra1[sub]))),
                                _mm256_load_ps(blk.scale_low[sub]));
                            const __m256 c1 = _mm256_mul_ps(_mm256_add_ps(
                                _mm256_xor_ps(_mm256_set1_ps(qf[2]), _mm256_load_ps(blk.extra2[sub])),
                                _mm256_xor_ps(_mm256_set1_ps(qf[3]), _mm256_load_ps(blk.extra3[sub]))),
                                sh);
                            contrib = _mm256_add_ps(contrib, _mm256_mul_ps(act_scale, _mm256_add_ps(c0, c1)));
                        }
                        const __m256 prev = _mm256_load_ps(fp_buf[r][sub]);
                        _mm256_store_ps(fp_buf[r][sub],
                            Ordered ? addOrderedAVX2(prev, contrib) : _mm256_add_ps(prev, contrib));
                    }
                }
            }
        }

        if (mode == PanelAccumModeAVX2::FoldOrdered)
        {
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r)
            {
                const __m256 prev0 = _mm256_loadu_ps(dst_buf[r] + col_base + 0);
                const __m256 prev1 = _mm256_loadu_ps(dst_buf[r] + col_base + 8);
                const __m256 cur0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 cur1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (Ordered)
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, addOrderedAVX2(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, addOrderedAVX2(prev1, cur1));
                }
                else
                {
                    _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_add_ps(prev0, cur0));
                    _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_add_ps(prev1, cur1));
                }
            }
        }
        else
        {
#pragma GCC unroll 4
            for (int r = 0; r < 4; ++r)
            {
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_load_ps(fp_buf[r][0]));
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_load_ps(fp_buf[r][1]));
            }
        }
    }

    template <PanelCodebookKindAVX2 Kind>
    __attribute__((noinline)) void runDualScaleStripChunkPanelAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[kPanelChunkCols],
        int chunk,
        int k_blocks,
        int k_tiles,
        int bpt,
        const int16_t *const *low_sum_ptrs,
        const float *const *scale_ptrs,
        int kb_range_start = 0,
        int cols_in_chunk = kPanelChunkCols,
        const std::array<int16_t, 4> *const *qsums_ptrs = nullptr,
        const PrepackedAVX2InputView *prepacked_a = nullptr) noexcept
    {
        constexpr DualDotModeAVX2 DotMode =
            (Kind == PanelCodebookKindAVX2::Q6_K) ? DualDotModeAVX2::U6_4wd :
            (Kind == PanelCodebookKindAVX2::IQ2_S ||
             Kind == PanelCodebookKindAVX2::IQ2_XS) ? DualDotModeAVX2::U7_8wd :
                                                      DualDotModeAVX2::U4_2wd;
        constexpr int Center =
            (Kind == PanelCodebookKindAVX2::Q6_K)   ? 32 :
            (Kind == PanelCodebookKindAVX2::Q3_K)   ? 4  :
            (Kind == PanelCodebookKindAVX2::IQ1_M)  ? 1  :
            (Kind == PanelCodebookKindAVX2::IQ2_S ||
             Kind == PanelCodebookKindAVX2::IQ2_XS) ? 64 : 0;
        constexpr DualScaleExtraKindAVX2 ExtraKind =
            (Kind == PanelCodebookKindAVX2::Q2_K)  ? DualScaleExtraKindAVX2::Q2KEmin :
            (Kind == PanelCodebookKindAVX2::IQ1_M) ? DualScaleExtraKindAVX2::IQ1MSigns :
                                                     DualScaleExtraKindAVX2::None;
        constexpr bool kIsWide = (ExtraKind != DualScaleExtraKindAVX2::None);
        constexpr int kPanelCap = kIsWide ? kMaxExtraPanelDepth : kMaxPanelDepth;
        using PanelBlock = std::conditional_t<
            ExtraKind == DualScaleExtraKindAVX2::None,
            DualScaleQuarterPanelBlockAVX2,
            DualScaleExtraQuarterPanelBlockAVX2>;

        const bool use_prepacked =
            (prepacked_a != nullptr &&
             prepacked_a->a_q8 != nullptr &&
             prepacked_a->sa != nullptr &&
             prepacked_a->total_rows >= strip_rows &&
             prepacked_a->k_blocks >= k_blocks &&
             (Center == 0 || (prepacked_a->ds_center == Center &&
                              prepacked_a->ds_bias0 != nullptr &&
                              prepacked_a->ds_bias1 != nullptr)) &&
             (ExtraKind != DualScaleExtraKindAVX2::Q2KEmin ||
              (prepacked_a->f0 != nullptr && prepacked_a->f1 != nullptr)) &&
             (ExtraKind != DualScaleExtraKindAVX2::IQ1MSigns || prepacked_a->qf != nullptr));

        const auto &cache = detectedCacheSizesAVX2();
        const auto plan = computeAVX2CacheTilingPlan(
            cache, k_blocks - kb_range_start,
            /*is_dual_scale=*/true, /*is_wide_panel_block=*/kIsWide,
            /*is_q8_direct=*/false, isAVX2SmtContended());
        const int slice_depth = (use_prepacked && cache.l1d_bytes >= size_t{32u * 1024u})
            ? std::min(kPanelCap, std::max(16, plan.k_slice_depth))
            : std::clamp(plan.k_slice_depth, 8, kPanelCap);
        const size_t eff_l2 = std::max<size_t>(size_t{128u * 1024u}, cache.l2_bytes);
        const size_t per_row_slice_bytes =
            static_cast<size_t>(slice_depth) * (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns ? 48u : 42u) +
            static_cast<size_t>(kPanelChunkCols) * sizeof(float);
        const int slice_l2_band = (static_cast<int>((eff_l2 / 2u) / per_row_slice_bytes) / 4) * 4;
        const int outer_band = (std::clamp(slice_l2_band, std::max(8, plan.outer_band_rows), 512) / 4) * 4;
        const int pf_blocks = plan.prefetch_blocks;
        const int active_qps = std::clamp((cols_in_chunk + 15) / 16, 1, 4);
        const int active_cols = active_qps * 16;

        bool use_gather = false;
        if constexpr (Kind == PanelCodebookKindAVX2::IQ1_M ||
                      Kind == PanelCodebookKindAVX2::IQ2_S ||
                      Kind == PanelCodebookKindAVX2::IQ2_XS)
        {
            use_gather = avx2_cache_plan::fastAVX2GatherCaps().fast_gather32;
        }

        alignas(32) PanelBlock panel_q[kPanelCap];
        thread_local std::vector<AlignedPanelChunkRowAVX2> ds_part_band_vec;
        thread_local std::vector<int16_t> fallback_low_sums;
        thread_local std::vector<const int16_t *> fallback_low_ptrs;

        const int16_t *const *eff_low_ptrs = low_sum_ptrs;
        const std::array<int16_t, 4> *const *eff_qsums_ptrs = qsums_ptrs;
        if (!use_prepacked)
        {
            if constexpr (ExtraKind != DualScaleExtraKindAVX2::IQ1MSigns)
            {
                if (!eff_low_ptrs)
                {
                    const size_t need = static_cast<size_t>(strip_rows) * static_cast<size_t>(k_blocks);
                    if (fallback_low_sums.size() < need)
                        fallback_low_sums.resize(need);
                    if (fallback_low_ptrs.size() < static_cast<size_t>(strip_rows))
                        fallback_low_ptrs.resize(static_cast<size_t>(strip_rows));
                    for (int r = 0; r < strip_rows; ++r)
                    {
                        int16_t *dst = fallback_low_sums.data() + static_cast<size_t>(r) * static_cast<size_t>(k_blocks);
                        const Q8_1Block *src = row_ptrs[r];
                        for (int kb = kb_range_start; kb < k_blocks; ++kb)
                            dst[kb] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(src[kb]));
                        fallback_low_ptrs[static_cast<size_t>(r)] = dst;
                    }
                    eff_low_ptrs = fallback_low_ptrs.data();
                }
            }

            if constexpr (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
            {
                if (!eff_qsums_ptrs)
                {
                    thread_local std::vector<std::array<int16_t, 4>> fallback_qsums;
                    thread_local std::vector<const std::array<int16_t, 4> *> fallback_qsums_ptrs;
                    const size_t total_row_kb = static_cast<size_t>(k_blocks);
                    const size_t need = static_cast<size_t>(strip_rows) * total_row_kb;
                    if (fallback_qsums.size() < need)
                        fallback_qsums.resize(need);
                    if (fallback_qsums_ptrs.size() < static_cast<size_t>(strip_rows))
                        fallback_qsums_ptrs.resize(static_cast<size_t>(strip_rows));
                    for (int r = 0; r < strip_rows; ++r)
                    {
                        auto *dst = fallback_qsums.data() + static_cast<size_t>(r) * total_row_kb;
                        const Q8_1Block *src = row_ptrs[r];
                        for (int kb = kb_range_start; kb < k_blocks; ++kb)
                        {
                            const auto q = activationQuarterSums(src[kb].qs);
                            dst[kb] = {
                                static_cast<int16_t>(q[0]), static_cast<int16_t>(q[1]),
                                static_cast<int16_t>(q[2]), static_cast<int16_t>(q[3])
                            };
                        }
                        fallback_qsums_ptrs[static_cast<size_t>(r)] = dst;
                    }
                    eff_qsums_ptrs = fallback_qsums_ptrs.data();
                }
            }
        }

        const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        const int parts = std::max(1, k_tiles);

        for (int r0 = 0; r0 < strip_rows; r0 += outer_band)
        {
            const int rn = std::min(outer_band, strip_rows - r0);
            const Q8_1Block *const *r_ptrs = row_ptrs ? (row_ptrs + r0) : nullptr;
            const int16_t *const *l_ptrs = eff_low_ptrs ? (eff_low_ptrs + r0) : nullptr;
            const float *const *s_ptrs = scale_ptrs ? (scale_ptrs + r0) : nullptr;
            const std::array<int16_t, 4> *const *q_ptrs = eff_qsums_ptrs ? (eff_qsums_ptrs + r0) : nullptr;
            float (*dst_band)[kPanelChunkCols] = out_buf + r0;
            const int rn_tiles = (rn + 3) / 4;

            auto consume_q = [&](int len, int kb_begin, int qp, float (*dst)[kPanelChunkCols], PanelAccumModeAVX2 mode) {
                if (use_prepacked)
                {
                    const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
                    for (int t = 0; t < rn_tiles; ++t)
                    {
                        const int gt = (r0 / 4) + t + prepacked_a->row_tile_offset;
                        const size_t blk_off = static_cast<size_t>(gt) * pk_stride + static_cast<size_t>(kb_begin);
                        const auto *a_t = reinterpret_cast<const int32_t (*)[4][8]>(prepacked_a->a_q8 + blk_off * 32u);
                        const auto *sa_t = reinterpret_cast<const float (*)[4]>(prepacked_a->sa + blk_off * 4u);
                        const auto *b0_t = (Center != 0)
                            ? reinterpret_cast<const int32_t (*)[4]>(prepacked_a->ds_bias0 + blk_off * 4u)
                            : nullptr;
                        const auto *b1_t = (Center != 0)
                            ? reinterpret_cast<const int32_t (*)[4]>(prepacked_a->ds_bias1 + blk_off * 4u)
                            : nullptr;
                        const auto *f0_t = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
                            ? reinterpret_cast<const float (*)[4]>(prepacked_a->f0 + blk_off * 4u)
                            : nullptr;
                        const auto *f1_t = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
                            ? reinterpret_cast<const float (*)[4]>(prepacked_a->f1 + blk_off * 4u)
                            : nullptr;
                        const auto *qf_t = (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
                            ? reinterpret_cast<const std::array<float, 4> (*)[4]>(prepacked_a->qf + blk_off * 4u)
                            : nullptr;
                        if (ordered)
                        {
                            consumeDualScaleQuarterTilePrepackedAVX2<true, DotMode, (Center != 0), ExtraKind>(
                                panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t, dst + t * 4, qp * 16, mode);
                        }
                        else
                        {
                            consumeDualScaleQuarterTilePrepackedAVX2<false, DotMode, (Center != 0), ExtraKind>(
                                panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t, dst + t * 4, qp * 16, mode);
                        }
                    }
                    return;
                }
                if (ordered)
                    consumeDualScaleQuarterRowsAVX2<true, DotMode, Center, ExtraKind>(
                        panel_q, len, r_ptrs, l_ptrs, s_ptrs, q_ptrs, rn, kb_begin, dst, qp * 16, mode);
                else
                    consumeDualScaleQuarterRowsAVX2<false, DotMode, Center, ExtraKind>(
                        panel_q, len, r_ptrs, l_ptrs, s_ptrs, q_ptrs, rn, kb_begin, dst, qp * 16, mode);
            };

            for (int kt = 0; kt < parts; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? kb_range_start : std::min(kb_range_start + kt * bpt, k_blocks);
                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                if (kb_start >= kb_end)
                {
                    if (kt == 0)
                    {
                        for (int r = 0; r < rn; ++r)
                            std::memset(dst_band[r], 0, kPanelChunkCols * sizeof(float));
                    }
                    else if (ordered)
                    {
                        const __m256 z = _mm256_setzero_ps();
                        for (int r = 0; r < rn; ++r)
                            for (int c = 0; c < active_cols; c += 8)
                                _mm256_storeu_ps(dst_band[r] + c, addOrderedAVX2(_mm256_loadu_ps(dst_band[r] + c), z));
                    }
                    continue;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= slice_depth);
                auto run_span = [&](float (*dst)[kPanelChunkCols], bool direct_fold) {
                    for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                    {
                        const int end = std::min(kb + slice_depth, kb_end);
                        const int len = end - kb;
                        const PanelAccumModeAVX2 mode = direct_fold
                            ? PanelAccumModeAVX2::FoldOrdered
                            : ((kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                        for (int qp = 0; qp < active_qps; ++qp)
                        {
                            packDualScaleQuarterAVX2<Kind>(packed, chunk, qp, kb, end, pf_blocks, use_gather, panel_q);
                            consume_q(len, kb, qp, dst, mode);
                        }
                    }
                };
                if (kt == 0 || can_fold_direct)
                {
                    run_span(dst_band, can_fold_direct);
                }
                else
                {
                    const int rn_pad = use_prepacked ? (rn_tiles * 4) : rn;
                    if (ds_part_band_vec.size() < static_cast<size_t>(rn_pad))
                        ds_part_band_vec.resize(static_cast<size_t>(rn_pad));
                    auto *const ds_part_band = reinterpret_cast<float (*)[kPanelChunkCols]>(ds_part_band_vec.data());
                    run_span(ds_part_band, false);
                    for (int r = 0; r < rn; ++r)
                    {
                        for (int c = 0; c < active_cols; c += 8)
                        {
                            const __m256 a = _mm256_loadu_ps(dst_band[r] + c);
                            const __m256 b = _mm256_loadu_ps(ds_part_band[r] + c);
                            _mm256_storeu_ps(dst_band[r] + c, ordered ? addOrderedAVX2(a, b) : _mm256_add_ps(a, b));
                        }
                    }
                }
            }
        }
    }

    /**
     * @brief Unified 0-ULP AVX2 4x16 panel dispatcher for indexed rows across all 23 codebooks.
     */
    inline bool runCodebookStripChunkPanelAVX2(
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
        const int16_t *const *q5_sum_ptrs = nullptr,
        const std::array<int16_t, 4> *const *qsums_ptrs = nullptr,
        const PrepackedAVX2InputView *prepacked_a = nullptr) noexcept
    {
        switch (classifyCodebookPanelAVX2(packed))
        {
        case PanelCodebookKindAVX2::Q8_Direct:
            runNibbleU4x2StripChunkPanelAVX2<PanelCodebookKindAVX2::Q8_Direct>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ4_XS:
            runNibbleU4x2StripChunkPanelAVX2<PanelCodebookKindAVX2::IQ4_XS>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ4_NL:
            runNibbleU4x2StripChunkPanelAVX2<PanelCodebookKindAVX2::IQ4_NL>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q4_K:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q4_K>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::Q5_K:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q5_K>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::Q4_0:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q4_0>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::Q4_1:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q4_1>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::MXFP4:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::MXFP4>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::Q2_0:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q2_0>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::Q5_0:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q5_0>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, q5_sum_ptrs, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::Q5_1:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q5_1>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::IQ3_S:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ3_S>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::IQ3_XXS:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ3_XXS>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::IQ2_XXS:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ2_XXS>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::IQ1_S:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ1_S>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::Q6_K:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q6_K>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::Q3_K:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q3_K>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::Q2_K:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q2_K>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::IQ2_S:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ2_S>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::IQ2_XS:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ2_XS>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk, nullptr, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::IQ1_M:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ1_M>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk, qsums_ptrs, prepacked_a);
            return true;
        case PanelCodebookKindAVX2::None:
            return false;
        }
        return false;
    }

    /**
     * @brief Contiguous dense-band 0-ULP AVX2 4x16 panel runner with optional bias & NT stores.
     */
    inline void runCodebookContiguousBandPanelAVX2(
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
        int total_m_rows = 0,
        const int16_t *q5_sum_band = nullptr,
        const std::array<int16_t, 4> *qsums_band = nullptr,
        const PrepackedAVX2InputView *prepacked_a = nullptr) noexcept
    {
        if (band_rows <= 0 || cols_in_chunk <= 0)
            return;
        thread_local std::vector<AlignedPanelChunkRowAVX2> out_buf;
        const size_t rows_sz = static_cast<size_t>(band_rows);
        const size_t rows_pad_sz = static_cast<size_t>(((band_rows + 3) / 4) * 4);
        if (out_buf.size() < rows_pad_sz)
            out_buf.resize(rows_pad_sz);
        auto *out_rows = reinterpret_cast<float (*)[kPanelChunkCols]>(out_buf.data());

        if (prepacked_a != nullptr && A_q8_band == nullptr)
        {
            runCodebookStripChunkPanelAVX2(
                packed, nullptr, band_rows, out_rows, chunk, k_blocks, k_tiles, bpt,
                nullptr, nullptr, 0, cols_in_chunk, nullptr, nullptr, prepacked_a);
        }
        else
        {
            thread_local std::vector<const Q8_1Block *> row_ptrs;
            thread_local std::vector<const int16_t *> low_ptrs;
            thread_local std::vector<const float *> scale_ptrs;
            thread_local std::vector<const int16_t *> q5_ptrs;
            thread_local std::vector<const std::array<int16_t, 4> *> qsums_ptrs;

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
            }

            runCodebookStripChunkPanelAVX2(
                packed,
                row_ptrs.data(),
                band_rows,
                out_rows,
                chunk,
                k_blocks,
                k_tiles,
                bpt,
                low_band ? low_ptrs.data() : nullptr,
                scale_band ? scale_ptrs.data() : nullptr,
                0,
                cols_in_chunk,
                q5_sum_band ? q5_ptrs.data() : nullptr,
                qsums_band ? qsums_ptrs.data() : nullptr,
                prepacked_a);
        }

        const size_t col_offset = static_cast<size_t>(chunk) * 64u;
        if (cols_in_chunk == 64)
        {
            const int eff_total_rows = (total_m_rows > 0) ? total_m_rows : band_rows;
            const bool use_nt = (band_rows >= 16) &&
                shouldUseNTStoreAVX2(eff_total_rows, dst_ldc, dst_band + col_offset);
            if (bias_chunk)
            {
                __m256 bv[8];
                for (int s = 0; s < 8; ++s)
                    bv[s] = _mm256_loadu_ps(bias_chunk + s * 8);
                for (int r = 0; r < band_rows; ++r)
                {
                    float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + col_offset;
                    for (int s = 0; s < 8; ++s)
                    {
                        const __m256 v = _mm256_add_ps(_mm256_load_ps(out_rows[r] + s * 8), bv[s]);
                        if (use_nt) _mm256_stream_ps(dst + s * 8, v);
                        else _mm256_storeu_ps(dst + s * 8, v);
                    }
                }
            }
            else
            {
                for (int r = 0; r < band_rows; ++r)
                {
                    float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + col_offset;
                    for (int s = 0; s < 8; ++s)
                    {
                        const __m256 v = _mm256_load_ps(out_rows[r] + s * 8);
                        if (use_nt) _mm256_stream_ps(dst + s * 8, v);
                        else _mm256_storeu_ps(dst + s * 8, v);
                    }
                }
            }
            if (use_nt)
                _mm_sfence();
        }
        else
        {
            for (int r = 0; r < band_rows; ++r)
            {
                float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + col_offset;
                if (bias_chunk)
                {
                    for (int c = 0; c < cols_in_chunk; ++c)
                        dst[c] = out_rows[r][c] + bias_chunk[c];
                }
                else
                {
                    std::memcpy(dst, out_rows[r], static_cast<size_t>(cols_in_chunk) * sizeof(float));
                }
            }
        }
    }

    /** @brief Range-bounded 0-ULP AVX2 4x16 panel dispatcher for `project_multi_row_chunk_krange`. */
    inline bool runCodebookStripChunkKRangePanelAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[kPanelChunkCols],
        int chunk,
        int kb_start,
        int kb_end,
        int cols_in_chunk = kPanelChunkCols,
        const PrepackedAVX2InputView *prepacked_a = nullptr) noexcept
    {
        return runCodebookStripChunkPanelAVX2(
            packed, row_ptrs, strip_rows, out_buf, chunk, kb_end, 1, kb_end - kb_start,
            nullptr, nullptr, kb_start, cols_in_chunk, nullptr, nullptr, prepacked_a);
    }

#undef LLAMINAR_AVX2_PANEL_EXACT_NOINLINE
#undef LLAMINAR_AVX2_PANEL_EXACT_INLINE
#undef LLAMINAR_AVX2_PANEL_COLD_NOINLINE
} // namespace llaminar2::cpu::native_quantised::codebook_panels_avx2

#endif // __AVX2__
