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
        case PanelCodebookKindAVX2::Q6_K:    return 32;
        case PanelCodebookKindAVX2::IQ3_XXS: return 31;
        case PanelCodebookKindAVX2::IQ2_XXS:
        case PanelCodebookKindAVX2::IQ2_S:
        case PanelCodebookKindAVX2::IQ2_XS:  return 43;
        default:                             return 0;
        }
    }

    /** @brief True when this codebook panel needs precomputed float(sum0)/float(sum1) for Q2_K emin. */
    [[nodiscard]] inline bool codebookPanelNeedsQ2KSumsAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        return classifyCodebookPanelAVX2(p) == PanelCodebookKindAVX2::Q2_K;
    }

    /** @brief Per-(tile, kb) exact 0-ULP, -128-safe INT16 & finite-scale flags precomputed once during activation prepack. */
    inline constexpr uint16_t kPrepackFlagSaSafe    = 1u << 0;  ///< All active rows have finite |sa| < 65536
    inline constexpr uint16_t kPrepackFlagSfSafe    = 1u << 1;  ///< All active rows have finite |sf| < 65536
    inline constexpr uint16_t kPrepackFlagF01Safe   = 1u << 2;  ///< All active rows have finite |f0|,|f1| < 65536
    inline constexpr uint16_t kPrepackFlagQfSafe    = 1u << 3;  ///< All active rows have finite |qf[0..3]| < 65536
    inline constexpr uint16_t kPrepackFlagIQ2U4     = 1u << 4;  ///< max_half <= 381 (IQ2_S/XS/XXS 4-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagIQ2U6     = 1u << 5;  ///< max_pair <= 381 (IQ2_S/XS/XXS 2-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagIQ2Full   = 1u << 6;  ///< max_full <= 381 (IQ2_XXS 8-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagQ6KU4     = 1u << 7;  ///< max_half <= 520 (Q6_K 4-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagIQ3XXSU4  = 1u << 8;  ///< max_full <= 528 (IQ3_XXS 8-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagIQ3XXSU5  = 1u << 9;  ///< max_half <= 528 (IQ3_XXS 4-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagQ5U4      = 1u << 10; ///< max_full <= 1057 (Q5_K/Q5_0/Q5_1/IQ3_S 8-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagMXFP4U4   = 1u << 11; ///< max_full <= 1365 (MXFP4 8-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagIQ2U4Lo   = 1u << 12; ///< max_half_lo <= 381 (IQ2_S/XS low half 4-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagIQ2U4Hi   = 1u << 13; ///< max_half_hi <= 381 (IQ2_S/XS high half 4-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagQ6KU4Lo   = 1u << 14; ///< max_half_lo <= 520 (Q6_K low half 4-group INT16 safe)
    inline constexpr uint16_t kPrepackFlagQ6KU4Hi   = 1u << 15; ///< max_half_hi <= 520 (Q6_K high half 4-group INT16 safe)

    /** @brief SIMD bitwise-AND reduction of `len` per-block uint16_t prepack flags (~3 ns for len=16). */
    [[nodiscard, gnu::always_inline]] inline uint16_t andBlockFlagsAVX2(
        const uint16_t *flags, int len) noexcept
    {
        uint16_t acc = 0xFFFFu;
        int bi = 0;
        if (len >= 16)
        {
            __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(flags));
            for (bi = 16; bi + 16 <= len; bi += 16)
                v = _mm256_and_si256(v, _mm256_loadu_si256(reinterpret_cast<const __m256i *>(flags + bi)));
            __m128i lo = _mm_and_si128(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
            lo = _mm_and_si128(lo, _mm_srli_si128(lo, 8));
            lo = _mm_and_si128(lo, _mm_srli_si128(lo, 4));
            lo = _mm_and_si128(lo, _mm_srli_si128(lo, 2));
            acc = static_cast<uint16_t>(_mm_cvtsi128_si32(lo) & 0xFFFF);
        }
        for (; bi < len; ++bi)
            acc &= flags[bi];
        return acc;
    }

    /** @brief SIMD popcount of how many blocks in `[0, len)` have `bit` set in `flags`. */
    [[nodiscard, gnu::always_inline]] inline int countBlockFlagAVX2(
        const uint16_t *flags, int len, uint16_t bit) noexcept
    {
        int cnt = 0;
        int bi = 0;
        if (len >= 16)
        {
            const __m256i mask = _mm256_set1_epi16(static_cast<short>(bit));
            for (; bi + 16 <= len; bi += 16)
            {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(flags + bi));
                const __m256i eq = _mm256_cmpeq_epi16(_mm256_and_si256(v, mask), mask);
                cnt += __builtin_popcount(static_cast<unsigned>(_mm256_movemask_epi8(eq))) >> 1;
            }
        }
        for (; bi < len; ++bi)
            cnt += ((flags[bi] & bit) != 0) ? 1 : 0;
        return cnt;
    }

    /** @brief Single-pass SIMD popcount sum of blocks with `bit0` set plus blocks with `bit1` set. */
    [[nodiscard, gnu::always_inline]] inline int countTwoBlockFlagsAVX2(
        const uint16_t *flags, int len, uint16_t bit0, uint16_t bit1) noexcept
    {
        int cnt = 0;
        int bi = 0;
        if (len >= 16)
        {
            const __m256i m0 = _mm256_set1_epi16(static_cast<short>(bit0));
            const __m256i m1 = _mm256_set1_epi16(static_cast<short>(bit1));
            for (; bi + 16 <= len; bi += 16)
            {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(flags + bi));
                const __m256i eq0 = _mm256_cmpeq_epi16(_mm256_and_si256(v, m0), m0);
                const __m256i eq1 = _mm256_cmpeq_epi16(_mm256_and_si256(v, m1), m1);
                cnt += (__builtin_popcount(static_cast<unsigned>(_mm256_movemask_epi8(eq0))) +
                        __builtin_popcount(static_cast<unsigned>(_mm256_movemask_epi8(eq1)))) >> 1;
            }
        }
        for (; bi < len; ++bi)
        {
            const uint16_t f = flags[bi];
            cnt += ((f & bit0) != 0) ? 1 : 0;
            cnt += ((f & bit1) != 0) ? 1 : 0;
        }
        return cnt;
    }

    /**
     * @brief Read-only view of prepacked 4-row-tiled Q8_1 activations, optional pre-widened INT16
     *        activations (for Q8_Direct), per-(tile,kb) exact INT16/safety flags, and scalar aux
     *        metadata shared across every 16-column quarter-panel and projection in an AVX2 bundle.
     *
     * Note: `bias0`/`bias1` store POSITIVE `+Center * sum` for `_mm256_sub_epi32`.
     * When `a_i16_slice_tiles > 0`, `a_i16` is laid out slice-major `[kb / 16][tile][kb % 16][4][16]`
     * with `a_i16_slice_tiles` tiles per 16-block slice (eliminating 64 KiB L2 conflicts & DTLB misses).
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
        const int32_t *a_i16 = nullptr;           ///< [tile][kb][4][16] or slice-major [kb/16][tile][kb%16][4][16]
        const uint16_t *blk_flags = nullptr;      ///< [tile][kb], precomputed kPrepackFlag* bitmask
        int total_rows = 0;
        int k_blocks = 0;
        int row_tile_offset = 0;
        int ss_center = 0;
        int ds_center = 0;
        bool packed_q5_sum = false;
        int a_i16_slice_tiles = 0;
    };

    /**
     * @brief Pack one 4-row tile (`m_tile` in [1, 4]) of indexed Q8_1 rows into the
     *        AVX2 prepacked layout (`[kb][4][8]` + `[kb][4]` aux + optional `[kb][4][16]` INT16
     *        + `[kb]` exact INT16/safety flags), zero-padding unused rows.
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
        std::array<float, 4> *dst_qf,
        int32_t *dst_a_i16 = nullptr,
        uint16_t *dst_blk_flags = nullptr,
        size_t a_i16_slice_stride_i32 = 0) noexcept
    {
        const bool need_ds_bias = (ds_center != 0 && dst_ds_bias0 != nullptr && dst_ds_bias1 != nullptr);
        const bool need_low = !dst_qf && (need_ds_bias || (dst_f0 != nullptr && dst_f1 != nullptr));
        const bool need_bounds = (dst_blk_flags != nullptr && dst_a_q8 != nullptr);
        const __m256i zero = _mm256_setzero_si256();
        const __m256i m_even = _mm256_set1_epi32(0x0000FFFF);
        const __m256i m_odd = _mm256_set1_epi32(static_cast<int>(0xFFFF0000u));
        auto hmax_u16_128 = [](__m128i x) noexcept -> uint16_t {
            x = _mm_max_epu16(x, _mm_srli_si128(x, 8));
            x = _mm_max_epu16(x, _mm_srli_si128(x, 4));
            x = _mm_max_epu16(x, _mm_srli_si128(x, 2));
            return static_cast<uint16_t>(_mm_cvtsi128_si32(x) & 0xFFFF);
        };
        auto hmax_u16_256 = [&](__m256i x) noexcept -> uint16_t {
            return hmax_u16_128(_mm_max_epu16(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1)));
        };

        for (int kb = 0; kb < k_blocks; ++kb)
        {
            int32_t *const a_kb = dst_a_q8 ? (dst_a_q8 + static_cast<size_t>(kb) * 32u) : nullptr;
            int32_t *const a16_kb = dst_a_i16
                ? (a_i16_slice_stride_i32 > 0
                    ? (dst_a_i16 + static_cast<size_t>(kb >> 4) * a_i16_slice_stride_i32 + static_cast<size_t>(kb & 15) * 64u)
                    : (dst_a_i16 + static_cast<size_t>(kb) * 64u))
                : nullptr;
            const size_t s_off = static_cast<size_t>(kb) * 4u;
            bool sa_safe = true;
            bool sf_safe = true;
            bool f01_safe = true;
            bool qf_safe = true;
            __m256i max_pair_v = zero;
            __m256i max_half_v = zero;
            __m128i max_full_128 = _mm_setzero_si128();

            for (int r = 0; r < m_tile; ++r)
            {
                const Q8_1Block &blk = src_q8_rows[r][kb];
                if (a_kb || a16_kb || need_bounds)
                {
                    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk.qs));
                    if (a_kb)
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(a_kb + static_cast<size_t>(r) * 8u), v);
                    if (a16_kb)
                    {
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(a16_kb + static_cast<size_t>(r) * 16u + 0),
                                            _mm256_cvtepi8_epi16(_mm256_castsi256_si128(v)));
                        _mm256_storeu_si256(reinterpret_cast<__m256i *>(a16_kb + static_cast<size_t>(r) * 16u + 8),
                                            _mm256_cvtepi8_epi16(_mm256_extracti128_si256(v, 1)));
                    }
                    if (need_bounds)
                    {
                        const __m256i pos = _mm256_max_epi8(v, zero);
                        const __m256i neg = _mm256_sub_epi8(zero, _mm256_min_epi8(v, zero)); // exact uint8 128 for -128!
                        const __m256i pe = _mm256_sad_epu8(_mm256_and_si256(pos, m_even), zero);
                        const __m256i po = _mm256_sad_epu8(_mm256_and_si256(pos, m_odd), zero);
                        const __m256i ne = _mm256_sad_epu8(_mm256_and_si256(neg, m_even), zero);
                        const __m256i no = _mm256_sad_epu8(_mm256_and_si256(neg, m_odd), zero);
                        const __m256i pn = _mm256_or_si256(
                            _mm256_or_si256(pe, _mm256_slli_epi64(po, 16)),
                            _mm256_or_si256(_mm256_slli_epi64(ne, 32), _mm256_slli_epi64(no, 48)));
                        max_pair_v = _mm256_max_epu16(max_pair_v, pn);
                        const __m256i half_sum = _mm256_add_epi16(pn, _mm256_srli_si256(pn, 8));
                        max_half_v = _mm256_max_epu16(max_half_v, half_sum);
                        const __m128i f128 = _mm_add_epi16(
                            _mm256_castsi256_si128(half_sum), _mm256_extracti128_si256(half_sum, 1));
                        max_full_128 = _mm_max_epu16(max_full_128, f128);
                    }
                }
                const float da = (src_dr_rows && src_dr_rows[r])
                    ? src_dr_rows[r][kb]
                    : nativeQuantisedFP16ScaleToFP32(blk.d);
                dst_sa[s_off + static_cast<size_t>(r)] = da;
                if ((std::bit_cast<uint32_t>(da) & 0x7FFFFFFFu) >= 0x47800000u)
                    sa_safe = false;
                if (dst_ssa || dst_sf)
                {
                    const float sf_val = static_cast<float>(static_cast<int>(blk.sum_qs));
                    if (dst_sf)
                    {
                        dst_sf[s_off + static_cast<size_t>(r)] = sf_val;
                        if ((std::bit_cast<uint32_t>(sf_val) & 0x7FFFFFFFu) >= 0x47800000u)
                            sf_safe = false;
                    }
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
                    const std::array<float, 4> qv = {
                        0.125f * static_cast<float>(q[0]),
                        0.125f * static_cast<float>(q[1]),
                        0.125f * static_cast<float>(q[2]),
                        0.125f * static_cast<float>(q[3]),
                    };
                    dst_qf[s_off + static_cast<size_t>(r)] = qv;
                    for (int qi = 0; qi < 4; ++qi)
                    {
                        if ((std::bit_cast<uint32_t>(qv[static_cast<size_t>(qi)]) & 0x7FFFFFFFu) >= 0x47800000u)
                            qf_safe = false;
                    }
                    const int sum0 = q[0] + q[1];
                    const int sum1 = q[2] + q[3];
                    if (need_ds_bias)
                    {
                        dst_ds_bias0[s_off + static_cast<size_t>(r)] = ds_center * sum0;
                        dst_ds_bias1[s_off + static_cast<size_t>(r)] = ds_center * sum1;
                    }
                    if (dst_f0 && dst_f1)
                    {
                        const float f0v = static_cast<float>(sum0);
                        const float f1v = static_cast<float>(sum1);
                        dst_f0[s_off + static_cast<size_t>(r)] = f0v;
                        dst_f1[s_off + static_cast<size_t>(r)] = f1v;
                        if ((std::bit_cast<uint32_t>(f0v) & 0x7FFFFFFFu) >= 0x47800000u ||
                            (std::bit_cast<uint32_t>(f1v) & 0x7FFFFFFFu) >= 0x47800000u)
                            f01_safe = false;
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
                        const float f0v = static_cast<float>(sum0);
                        const float f1v = static_cast<float>(sum1);
                        dst_f0[s_off + static_cast<size_t>(r)] = f0v;
                        dst_f1[s_off + static_cast<size_t>(r)] = f1v;
                        if ((std::bit_cast<uint32_t>(f0v) & 0x7FFFFFFFu) >= 0x47800000u ||
                            (std::bit_cast<uint32_t>(f1v) & 0x7FFFFFFFu) >= 0x47800000u)
                            f01_safe = false;
                    }
                }
            }
            for (int r = m_tile; r < 4; ++r)
            {
                if (a_kb)
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(a_kb + static_cast<size_t>(r) * 8u), zero);
                if (a16_kb)
                {
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(a16_kb + static_cast<size_t>(r) * 16u + 0), zero);
                    _mm256_storeu_si256(reinterpret_cast<__m256i *>(a16_kb + static_cast<size_t>(r) * 16u + 8), zero);
                }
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
            if (dst_blk_flags)
            {
                uint16_t flags = 0;
                if (sa_safe) flags |= kPrepackFlagSaSafe;
                if (sf_safe) flags |= kPrepackFlagSfSafe;
                if (f01_safe) flags |= kPrepackFlagF01Safe;
                if (qf_safe) flags |= kPrepackFlagQfSafe;
                if (need_bounds)
                {
                    const uint16_t mp = hmax_u16_256(max_pair_v);
                    const uint16_t mh_lo = hmax_u16_128(_mm256_castsi256_si128(max_half_v));
                    const uint16_t mh_hi = hmax_u16_128(_mm256_extracti128_si256(max_half_v, 1));
                    const uint16_t mh = std::max(mh_lo, mh_hi);
                    const uint16_t mf = hmax_u16_128(max_full_128);
                    if (mh <= 381u)    flags |= kPrepackFlagIQ2U4;
                    if (mh_lo <= 381u) flags |= kPrepackFlagIQ2U4Lo;
                    if (mh_hi <= 381u) flags |= kPrepackFlagIQ2U4Hi;
                    if (mp <= 381u)    flags |= kPrepackFlagIQ2U6;
                    if (mf <= 381u)    flags |= kPrepackFlagIQ2Full;
                    if (mh <= 520u)    flags |= kPrepackFlagQ6KU4;
                    if (mh_lo <= 520u) flags |= kPrepackFlagQ6KU4Lo;
                    if (mh_hi <= 520u) flags |= kPrepackFlagQ6KU4Hi;
                    if (mf <= 528u)    flags |= kPrepackFlagIQ3XXSU4;
                    if (mh <= 528u)    flags |= kPrepackFlagIQ3XXSU5;
                    if (mf <= 1057u)   flags |= kPrepackFlagQ5U4;
                    if (mf <= 1365u)   flags |= kPrepackFlagMXFP4U4;
                }
                dst_blk_flags[kb] = flags;
            }
        }
    }

    /**
     * @brief Pack one contiguous 4-row tile (`m_tile` in [1, 4]) of Q8_1 blocks into the
     *        AVX2 prepacked layout (`[kb][4][8]` + `[kb][4]` aux + optional INT16/flags), zero-padding unused rows.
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
        std::array<float, 4> *dst_qf,
        int32_t *dst_a_i16 = nullptr,
        uint16_t *dst_blk_flags = nullptr,
        size_t a_i16_slice_stride_i32 = 0) noexcept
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
            dst_ssa, dst_sf, dst_f0, dst_f1, dst_qf, dst_a_i16, dst_blk_flags,
            a_i16_slice_stride_i32);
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
        const auto &cache = detectedCacheSizesAVX2();
        const auto plan = computeAVX2CacheTilingPlan(
            cache, 1, false, false, false, false);
        const size_t ldc_bytes = ldc_elems * sizeof(float);
        const size_t out_bytes = static_cast<size_t>(total_rows) * ldc_bytes;
        if (out_bytes >= plan.nt_store_threshold_bytes)
            return true;
        // Wide 4 KiB-multiple strides (e.g. attn_q_b N=32768 -> 128 KiB stride) alias all rows
        // into the same L1d/L2 sets and evict L2-resident prepacked activations under write-allocate.
        const size_t eff_l2 = cache.l2_bytes > 0 ? cache.l2_bytes : size_t{512u * 1024u};
        const size_t conflict_thresh = std::max<size_t>(size_t{8u * 1024u * 1024u}, eff_l2 * 8u);
        return total_rows >= 64 && ldc_bytes >= size_t{65536u} && ((ldc_bytes & 4095u) == 0u) &&
               out_bytes >= conflict_thresh;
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

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    // Zero-spill, zero-copy 4x16 AVX2 integer dot micro-kernels (13-14 YMMs, 0 stack spills, 0 vmovdqa copies).
    // Uses "x" constraints (ymm0..15) so VEX encoding stays strictly AVX2-pure even in AVX-512/AMX builds.

    [[gnu::always_inline]] inline void dotQ8I16Block4x16AVX2(
        const int16_t (*w_blk)[2][16],
        const int32_t (*a_blk)[16],
        __m256i (&d0)[4],
        __m256i (&d1)[4]) noexcept
    {
        const void *wp = w_blk;
        const void *ap = a_blk;
        intptr_t cnt = 7;
        __m256i w0, w1, va, t0, t1;
        asm volatile(
            "vmovdqa 0(%[w]), %[w0]\n\t"
            "vmovdqa 32(%[w]), %[w1]\n\t"
            "vpbroadcastd 0(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[d00]\n\t"
            "vpmaddwd %[va], %[w1], %[d10]\n\t"
            "vpbroadcastd 64(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[d01]\n\t"
            "vpmaddwd %[va], %[w1], %[d11]\n\t"
            "vpbroadcastd 128(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[d02]\n\t"
            "vpmaddwd %[va], %[w1], %[d12]\n\t"
            "vpbroadcastd 192(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[d03]\n\t"
            "vpmaddwd %[va], %[w1], %[d13]\n\t"
            "vmovdqa 64(%[w]), %[w0]\n\t"
            "vmovdqa 96(%[w]), %[w1]\n\t"
            "vpbroadcastd 4(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d00], %[d00]\n\t"
            "vpaddd %[t1], %[d10], %[d10]\n\t"
            "vpbroadcastd 68(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d01], %[d01]\n\t"
            "vpaddd %[t1], %[d11], %[d11]\n\t"
            "vpbroadcastd 132(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d02], %[d02]\n\t"
            "vpaddd %[t1], %[d12], %[d12]\n\t"
            "vpbroadcastd 196(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d03], %[d03]\n\t"
            "vpaddd %[t1], %[d13], %[d13]\n\t"
            "add $128, %[w]\n\t"
            "add $8, %[a]\n\t"
            "1:\n\t"
            "vmovdqa 0(%[w]), %[w0]\n\t"
            "vmovdqa 32(%[w]), %[w1]\n\t"
            "vpbroadcastd 0(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d00], %[d00]\n\t"
            "vpaddd %[t1], %[d10], %[d10]\n\t"
            "vpbroadcastd 64(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d01], %[d01]\n\t"
            "vpaddd %[t1], %[d11], %[d11]\n\t"
            "vpbroadcastd 128(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d02], %[d02]\n\t"
            "vpaddd %[t1], %[d12], %[d12]\n\t"
            "vpbroadcastd 192(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d03], %[d03]\n\t"
            "vpaddd %[t1], %[d13], %[d13]\n\t"
            "vmovdqa 64(%[w]), %[w0]\n\t"
            "vmovdqa 96(%[w]), %[w1]\n\t"
            "vpbroadcastd 4(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d00], %[d00]\n\t"
            "vpaddd %[t1], %[d10], %[d10]\n\t"
            "vpbroadcastd 68(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d01], %[d01]\n\t"
            "vpaddd %[t1], %[d11], %[d11]\n\t"
            "vpbroadcastd 132(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d02], %[d02]\n\t"
            "vpaddd %[t1], %[d12], %[d12]\n\t"
            "vpbroadcastd 196(%[a]), %[va]\n\t"
            "vpmaddwd %[va], %[w0], %[t0]\n\t"
            "vpmaddwd %[va], %[w1], %[t1]\n\t"
            "vpaddd %[t0], %[d03], %[d03]\n\t"
            "vpaddd %[t1], %[d13], %[d13]\n\t"
            "add $128, %[w]\n\t"
            "add $8, %[a]\n\t"
            "sub $1, %[cnt]\n\t"
            "jnz 1b\n\t"
            : [d00] "=&x"(d0[0]), [d10] "=&x"(d1[0]),
              [d01] "=&x"(d0[1]), [d11] "=&x"(d1[1]),
              [d02] "=&x"(d0[2]), [d12] "=&x"(d1[2]),
              [d03] "=&x"(d0[3]), [d13] "=&x"(d1[3]),
              [w0] "=&x"(w0), [w1] "=&x"(w1), [va] "=&x"(va),
              [t0] "=&x"(t0), [t1] "=&x"(t1),
              [w] "+r"(wp), [a] "+r"(ap), [cnt] "+r"(cnt)
            :
            : "cc", "memory");
    }

#define LLAMINAR_AVX2_U8S8_INIT(WOFF, AOFF) \
    "vmovdqa " #WOFF "(%[w]), %[w0]\n\t" \
    "vmovdqa " #WOFF "+32(%[w]), %[w1]\n\t" \
    "vpbroadcastd " #AOFF "(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[d00]\n\t" \
    "vpmaddubsw %[va], %[w1], %[d10]\n\t" \
    "vpbroadcastd " #AOFF "+32(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[d01]\n\t" \
    "vpmaddubsw %[va], %[w1], %[d11]\n\t" \
    "vpbroadcastd " #AOFF "+64(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[d02]\n\t" \
    "vpmaddubsw %[va], %[w1], %[d12]\n\t" \
    "vpbroadcastd " #AOFF "+96(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[d03]\n\t" \
    "vpmaddubsw %[va], %[w1], %[d13]\n\t"

#define LLAMINAR_AVX2_U8S8_ADD(WOFF, AOFF) \
    "vmovdqa " #WOFF "(%[w]), %[w0]\n\t" \
    "vmovdqa " #WOFF "+32(%[w]), %[w1]\n\t" \
    "vpbroadcastd " #AOFF "(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpaddw %[t0], %[d00], %[d00]\n\t" \
    "vpaddw %[t1], %[d10], %[d10]\n\t" \
    "vpbroadcastd " #AOFF "+32(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpaddw %[t0], %[d01], %[d01]\n\t" \
    "vpaddw %[t1], %[d11], %[d11]\n\t" \
    "vpbroadcastd " #AOFF "+64(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpaddw %[t0], %[d02], %[d02]\n\t" \
    "vpaddw %[t1], %[d12], %[d12]\n\t" \
    "vpbroadcastd " #AOFF "+96(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpaddw %[t0], %[d03], %[d03]\n\t" \
    "vpaddw %[t1], %[d13], %[d13]\n\t"

#define LLAMINAR_AVX2_WIDEN_ALL \
    "vpmaddwd %[ones], %[d00], %[d00]\n\t" \
    "vpmaddwd %[ones], %[d10], %[d10]\n\t" \
    "vpmaddwd %[ones], %[d01], %[d01]\n\t" \
    "vpmaddwd %[ones], %[d11], %[d11]\n\t" \
    "vpmaddwd %[ones], %[d02], %[d02]\n\t" \
    "vpmaddwd %[ones], %[d12], %[d12]\n\t" \
    "vpmaddwd %[ones], %[d03], %[d03]\n\t" \
    "vpmaddwd %[ones], %[d13], %[d13]\n\t"

#define LLAMINAR_AVX2_DTMP_STORE \
    "vmovdqa %[d00], 0(%[dt])\n\t" \
    "vmovdqa %[d10], 32(%[dt])\n\t" \
    "vmovdqa %[d01], 64(%[dt])\n\t" \
    "vmovdqa %[d11], 96(%[dt])\n\t" \
    "vmovdqa %[d02], 128(%[dt])\n\t" \
    "vmovdqa %[d12], 160(%[dt])\n\t" \
    "vmovdqa %[d03], 192(%[dt])\n\t" \
    "vmovdqa %[d13], 224(%[dt])\n\t"

#define LLAMINAR_AVX2_DTMP_ADD \
    "vpaddd 0(%[dt]), %[d00], %[d00]\n\t" \
    "vpaddd 32(%[dt]), %[d10], %[d10]\n\t" \
    "vpaddd 64(%[dt]), %[d01], %[d01]\n\t" \
    "vpaddd 96(%[dt]), %[d11], %[d11]\n\t" \
    "vpaddd 128(%[dt]), %[d02], %[d02]\n\t" \
    "vpaddd 160(%[dt]), %[d12], %[d12]\n\t" \
    "vpaddd 192(%[dt]), %[d03], %[d03]\n\t" \
    "vpaddd 224(%[dt]), %[d13], %[d13]\n\t"

#define LLAMINAR_AVX2_U7_INIT(WOFF, AOFF) \
    "vmovdqa " #WOFF "(%[w]), %[w0]\n\t" \
    "vmovdqa " #WOFF "+32(%[w]), %[w1]\n\t" \
    "vpbroadcastd " #AOFF "(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpmaddwd %[ones], %[t0], %[d00]\n\t" \
    "vpmaddwd %[ones], %[t1], %[d10]\n\t" \
    "vpbroadcastd " #AOFF "+32(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpmaddwd %[ones], %[t0], %[d01]\n\t" \
    "vpmaddwd %[ones], %[t1], %[d11]\n\t" \
    "vpbroadcastd " #AOFF "+64(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpmaddwd %[ones], %[t0], %[d02]\n\t" \
    "vpmaddwd %[ones], %[t1], %[d12]\n\t" \
    "vpbroadcastd " #AOFF "+96(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpmaddwd %[ones], %[t0], %[d03]\n\t" \
    "vpmaddwd %[ones], %[t1], %[d13]\n\t"

#define LLAMINAR_AVX2_U7_ADD(WOFF, AOFF) \
    "vmovdqa " #WOFF "(%[w]), %[w0]\n\t" \
    "vmovdqa " #WOFF "+32(%[w]), %[w1]\n\t" \
    "vpbroadcastd " #AOFF "(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpmaddwd %[ones], %[t0], %[t0]\n\t" \
    "vpmaddwd %[ones], %[t1], %[t1]\n\t" \
    "vpaddd %[t0], %[d00], %[d00]\n\t" \
    "vpaddd %[t1], %[d10], %[d10]\n\t" \
    "vpbroadcastd " #AOFF "+32(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpmaddwd %[ones], %[t0], %[t0]\n\t" \
    "vpmaddwd %[ones], %[t1], %[t1]\n\t" \
    "vpaddd %[t0], %[d01], %[d01]\n\t" \
    "vpaddd %[t1], %[d11], %[d11]\n\t" \
    "vpbroadcastd " #AOFF "+64(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpmaddwd %[ones], %[t0], %[t0]\n\t" \
    "vpmaddwd %[ones], %[t1], %[t1]\n\t" \
    "vpaddd %[t0], %[d02], %[d02]\n\t" \
    "vpaddd %[t1], %[d12], %[d12]\n\t" \
    "vpbroadcastd " #AOFF "+96(%[a]), %[va]\n\t" \
    "vpmaddubsw %[va], %[w0], %[t0]\n\t" \
    "vpmaddubsw %[va], %[w1], %[t1]\n\t" \
    "vpmaddwd %[ones], %[t0], %[t0]\n\t" \
    "vpmaddwd %[ones], %[t1], %[t1]\n\t" \
    "vpaddd %[t0], %[d03], %[d03]\n\t" \
    "vpaddd %[t1], %[d13], %[d13]\n\t"

    [[gnu::always_inline]] inline void dotU4Quad4x16AVX2(
        const uint8_t *w_base,
        const int32_t *a_base,
        __m256i ones,
        __m256i (&d0)[4],
        __m256i (&d1)[4]) noexcept
    {
        __m256i w0, w1, va, t0, t1;
        asm volatile(
            LLAMINAR_AVX2_U8S8_INIT(0, 0)
            LLAMINAR_AVX2_U8S8_ADD(64, 4)
            LLAMINAR_AVX2_U8S8_ADD(128, 8)
            LLAMINAR_AVX2_U8S8_ADD(192, 12)
            LLAMINAR_AVX2_WIDEN_ALL
            : [d00] "=&x"(d0[0]), [d10] "=&x"(d1[0]),
              [d01] "=&x"(d0[1]), [d11] "=&x"(d1[1]),
              [d02] "=&x"(d0[2]), [d12] "=&x"(d1[2]),
              [d03] "=&x"(d0[3]), [d13] "=&x"(d1[3]),
              [w0] "=&x"(w0), [w1] "=&x"(w1), [va] "=&x"(va),
              [t0] "=&x"(t0), [t1] "=&x"(t1)
            : [w] "r"(w_base), [a] "r"(a_base), [ones] "x"(ones)
            : "memory");
    }

    [[gnu::always_inline]] inline void dotU4Oct4x16AVX2(
        const uint8_t *w_base,
        const int32_t *a_base,
        __m256i ones,
        __m256i (&d0)[4],
        __m256i (&d1)[4]) noexcept
    {
        __m256i w0, w1, va, t0, t1;
        asm volatile(
            LLAMINAR_AVX2_U8S8_INIT(0, 0)
            LLAMINAR_AVX2_U8S8_ADD(64, 4)
            LLAMINAR_AVX2_U8S8_ADD(128, 8)
            LLAMINAR_AVX2_U8S8_ADD(192, 12)
            LLAMINAR_AVX2_U8S8_ADD(256, 16)
            LLAMINAR_AVX2_U8S8_ADD(320, 20)
            LLAMINAR_AVX2_U8S8_ADD(384, 24)
            LLAMINAR_AVX2_U8S8_ADD(448, 28)
            LLAMINAR_AVX2_WIDEN_ALL
            : [d00] "=&x"(d0[0]), [d10] "=&x"(d1[0]),
              [d01] "=&x"(d0[1]), [d11] "=&x"(d1[1]),
              [d02] "=&x"(d0[2]), [d12] "=&x"(d1[2]),
              [d03] "=&x"(d0[3]), [d13] "=&x"(d1[3]),
              [w0] "=&x"(w0), [w1] "=&x"(w1), [va] "=&x"(va),
              [t0] "=&x"(t0), [t1] "=&x"(t1)
            : [w] "r"(w_base), [a] "r"(a_base), [ones] "x"(ones)
            : "memory");
    }

    [[gnu::always_inline]] inline void dotU5Full4x16AVX2(
        const uint8_t *w_base,
        const int32_t *a_base,
        __m256i ones,
        int32_t (*dtmp)[2][8],
        __m256i (&d0)[4],
        __m256i (&d1)[4]) noexcept
    {
        __m256i w0, w1, va, t0, t1;
        asm volatile(
            LLAMINAR_AVX2_U8S8_INIT(0, 0)
            LLAMINAR_AVX2_U8S8_ADD(64, 4)
            LLAMINAR_AVX2_U8S8_ADD(128, 8)
            LLAMINAR_AVX2_U8S8_ADD(192, 12)
            LLAMINAR_AVX2_WIDEN_ALL
            LLAMINAR_AVX2_DTMP_STORE
            LLAMINAR_AVX2_U8S8_INIT(256, 16)
            LLAMINAR_AVX2_U8S8_ADD(320, 20)
            LLAMINAR_AVX2_U8S8_ADD(384, 24)
            LLAMINAR_AVX2_U8S8_ADD(448, 28)
            LLAMINAR_AVX2_WIDEN_ALL
            LLAMINAR_AVX2_DTMP_ADD
            : [d00] "=&x"(d0[0]), [d10] "=&x"(d1[0]),
              [d01] "=&x"(d0[1]), [d11] "=&x"(d1[1]),
              [d02] "=&x"(d0[2]), [d12] "=&x"(d1[2]),
              [d03] "=&x"(d0[3]), [d13] "=&x"(d1[3]),
              [w0] "=&x"(w0), [w1] "=&x"(w1), [va] "=&x"(va),
              [t0] "=&x"(t0), [t1] "=&x"(t1)
            : [w] "r"(w_base), [a] "r"(a_base), [dt] "r"(dtmp), [ones] "x"(ones)
            : "memory");
    }

    [[gnu::always_inline]] inline void dotU6Half4x16AVX2(
        const uint8_t *w_base,
        const int32_t *a_base,
        __m256i ones,
        int32_t (*dtmp)[2][8],
        __m256i (&d0)[4],
        __m256i (&d1)[4]) noexcept
    {
        __m256i w0, w1, va, t0, t1;
        asm volatile(
            LLAMINAR_AVX2_U8S8_INIT(0, 0)
            LLAMINAR_AVX2_U8S8_ADD(64, 4)
            LLAMINAR_AVX2_WIDEN_ALL
            LLAMINAR_AVX2_DTMP_STORE
            LLAMINAR_AVX2_U8S8_INIT(128, 8)
            LLAMINAR_AVX2_U8S8_ADD(192, 12)
            LLAMINAR_AVX2_WIDEN_ALL
            LLAMINAR_AVX2_DTMP_ADD
            : [d00] "=&x"(d0[0]), [d10] "=&x"(d1[0]),
              [d01] "=&x"(d0[1]), [d11] "=&x"(d1[1]),
              [d02] "=&x"(d0[2]), [d12] "=&x"(d1[2]),
              [d03] "=&x"(d0[3]), [d13] "=&x"(d1[3]),
              [w0] "=&x"(w0), [w1] "=&x"(w1), [va] "=&x"(va),
              [t0] "=&x"(t0), [t1] "=&x"(t1)
            : [w] "r"(w_base), [a] "r"(a_base), [dt] "r"(dtmp), [ones] "x"(ones)
            : "memory");
    }

    [[gnu::always_inline]] inline void dotU6Full4x16AVX2(
        const uint8_t *w_base,
        const int32_t *a_base,
        __m256i ones,
        int32_t (*dtmp)[2][8],
        __m256i (&d0)[4],
        __m256i (&d1)[4]) noexcept
    {
        __m256i w0, w1, va, t0, t1;
        asm volatile(
            LLAMINAR_AVX2_U8S8_INIT(0, 0)
            LLAMINAR_AVX2_U8S8_ADD(64, 4)
            LLAMINAR_AVX2_WIDEN_ALL
            LLAMINAR_AVX2_DTMP_STORE
            LLAMINAR_AVX2_U8S8_INIT(128, 8)
            LLAMINAR_AVX2_U8S8_ADD(192, 12)
            LLAMINAR_AVX2_WIDEN_ALL
            LLAMINAR_AVX2_DTMP_ADD
            LLAMINAR_AVX2_DTMP_STORE
            LLAMINAR_AVX2_U8S8_INIT(256, 16)
            LLAMINAR_AVX2_U8S8_ADD(320, 20)
            LLAMINAR_AVX2_WIDEN_ALL
            LLAMINAR_AVX2_DTMP_ADD
            LLAMINAR_AVX2_DTMP_STORE
            LLAMINAR_AVX2_U8S8_INIT(384, 24)
            LLAMINAR_AVX2_U8S8_ADD(448, 28)
            LLAMINAR_AVX2_WIDEN_ALL
            LLAMINAR_AVX2_DTMP_ADD
            : [d00] "=&x"(d0[0]), [d10] "=&x"(d1[0]),
              [d01] "=&x"(d0[1]), [d11] "=&x"(d1[1]),
              [d02] "=&x"(d0[2]), [d12] "=&x"(d1[2]),
              [d03] "=&x"(d0[3]), [d13] "=&x"(d1[3]),
              [w0] "=&x"(w0), [w1] "=&x"(w1), [va] "=&x"(va),
              [t0] "=&x"(t0), [t1] "=&x"(t1)
            : [w] "r"(w_base), [a] "r"(a_base), [dt] "r"(dtmp), [ones] "x"(ones)
            : "memory");
    }

    template <int NGroups>
    [[gnu::always_inline]] inline void dotU7_4x16AVX2(
        const uint8_t *w_base,
        const int32_t *a_base,
        __m256i ones,
        __m256i (&d0)[4],
        __m256i (&d1)[4]) noexcept
    {
        static_assert(NGroups == 4 || NGroups == 8);
        __m256i w0, w1, va, t0, t1;
        if constexpr (NGroups == 4)
        {
            asm volatile(
                LLAMINAR_AVX2_U7_INIT(0, 0)
                LLAMINAR_AVX2_U7_ADD(64, 4)
                LLAMINAR_AVX2_U7_ADD(128, 8)
                LLAMINAR_AVX2_U7_ADD(192, 12)
                : [d00] "=&x"(d0[0]), [d10] "=&x"(d1[0]),
                  [d01] "=&x"(d0[1]), [d11] "=&x"(d1[1]),
                  [d02] "=&x"(d0[2]), [d12] "=&x"(d1[2]),
                  [d03] "=&x"(d0[3]), [d13] "=&x"(d1[3]),
                  [w0] "=&x"(w0), [w1] "=&x"(w1), [va] "=&x"(va),
                  [t0] "=&x"(t0), [t1] "=&x"(t1)
                : [w] "r"(w_base), [a] "r"(a_base), [ones] "x"(ones)
                : "memory");
        }
        else
        {
            asm volatile(
                LLAMINAR_AVX2_U7_INIT(0, 0)
                LLAMINAR_AVX2_U7_ADD(64, 4)
                LLAMINAR_AVX2_U7_ADD(128, 8)
                LLAMINAR_AVX2_U7_ADD(192, 12)
                LLAMINAR_AVX2_U7_ADD(256, 16)
                LLAMINAR_AVX2_U7_ADD(320, 20)
                LLAMINAR_AVX2_U7_ADD(384, 24)
                LLAMINAR_AVX2_U7_ADD(448, 28)
                : [d00] "=&x"(d0[0]), [d10] "=&x"(d1[0]),
                  [d01] "=&x"(d0[1]), [d11] "=&x"(d1[1]),
                  [d02] "=&x"(d0[2]), [d12] "=&x"(d1[2]),
                  [d03] "=&x"(d0[3]), [d13] "=&x"(d1[3]),
                  [w0] "=&x"(w0), [w1] "=&x"(w1), [va] "=&x"(va),
                  [t0] "=&x"(t0), [t1] "=&x"(t1)
                : [w] "r"(w_base), [a] "r"(a_base), [ones] "x"(ones)
                : "memory");
        }
    }

    LLAMINAR_AVX2_PANEL_COLD_NOINLINE inline void dotU6FullCold4x16AVX2(
        const uint8_t *w_base,
        const int32_t *a_base,
        int32_t (*out_dtmp)[2][8]) noexcept
    {
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i d0[4], d1[4];
        dotU6Full4x16AVX2(w_base, a_base, ones, out_dtmp, d0, d1);
#pragma GCC unroll 4
        for (int r = 0; r < 4; ++r)
        {
            _mm256_store_si256(reinterpret_cast<__m256i *>(out_dtmp[r][0]), d0[r]);
            _mm256_store_si256(reinterpret_cast<__m256i *>(out_dtmp[r][1]), d1[r]);
        }
    }

    LLAMINAR_AVX2_PANEL_COLD_NOINLINE inline void dotU7HalfCold4x16AVX2(
        const uint8_t *w_base,
        const int32_t *a_base,
        int32_t (*out_dtmp)[2][8]) noexcept
    {
        const __m256i ones = _mm256_set1_epi16(1);
        __m256i d0[4], d1[4];
        dotU7_4x16AVX2<4>(w_base, a_base, ones, d0, d1);
#pragma GCC unroll 4
        for (int r = 0; r < 4; ++r)
        {
            _mm256_store_si256(reinterpret_cast<__m256i *>(out_dtmp[r][0]), d0[r]);
            _mm256_store_si256(reinterpret_cast<__m256i *>(out_dtmp[r][1]), d1[r]);
        }
    }

#undef LLAMINAR_AVX2_U8S8_INIT
#undef LLAMINAR_AVX2_U8S8_ADD
#undef LLAMINAR_AVX2_WIDEN_ALL
#undef LLAMINAR_AVX2_DTMP_STORE
#undef LLAMINAR_AVX2_DTMP_ADD
#undef LLAMINAR_AVX2_U7_INIT
#undef LLAMINAR_AVX2_U7_ADD
#endif // (__GNUC__ || __clang__) && __x86_64__

    /**
     * @brief Exact halved IQ3_XXS grid (every byte in iq3xxs_grid is even in {4..62} -> {2..31}).
     *
     * Signed halved values lie in [-31, +31]; biasing by +31 maps them to unsigned [0, 62]
     * (U_max = 62, exact -128-safe INT16 limit floor(32767/62) = 528), enabling adaptive
     * U4_1wd_Half2 (1 vpmaddwd/blk) / U5_2wd_Half2 (2 vpmaddwd/blk) / U6_4wd_Half2 (4 vpmaddwd/blk,
     * unconditionally -128 safe: 2*2*62*128 = 31,744 <= 32,767), then `(dot - 31 * sum_a) << 1`
     * recovers the exact integer dot product with 0-ULP bit-exact identity.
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

    /** @brief Apply sign bits to halved IQ3_XXS grid bytes [2, 31] and add +31 -> unsigned [0, 62] (4 uops, 0 vpblendvb). */
    template <int Half>
    [[nodiscard, gnu::always_inline]] inline __m256i signGridPlus31AVX2(__m256i u_half, __m256i signs) noexcept
    {
        return _mm256_add_epi8(
            _mm256_sign_epi8(u_half, multi_scale::avx2_compact::signMaskFromBitsAVX2<Half>(signs)),
            _mm256_set1_epi8(31));
    }

    /** @brief Apply sign bits to IQ2 grid bytes {8, 25, 43} and add +43 -> unsigned {0, 18, 35, 51, 68, 86} (4 uops, 0 vpblendvb). */
    template <int Half>
    [[nodiscard, gnu::always_inline]] inline __m256i signGridPlus43AVX2(__m256i u, __m256i signs) noexcept
    {
        return _mm256_add_epi8(
            _mm256_sign_epi8(u, multi_scale::avx2_compact::signMaskFromBitsAVX2<Half>(signs)),
            _mm256_set1_epi8(43));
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
    // Family 0A: Q8I16 INT16 vpmaddwd (Q8 M>=12) & Nibble-Split 2x U4_1wd (IQ4_NL, IQ4_XS)
    // =========================================================================
    // Q8_Direct M>=12 uses exact signed INT16 vpmaddwd (49.55 ops/cyc/core AVX2 silicon ceiling,
    // 0 bias subtraction, 0 d_lo spill, unconditionally -128 safe, identical 1088 B/blk L1d footprint).
    // IQ4_NL/IQ4_XS use Nibble-Split 2x U4_1wd (u = w ^ 0x80 = lo + 16*hi in [0, 15], -128 safe).

    struct alignas(32) Q8I16QuarterPanelBlockAVX2
    {
        alignas(32) int16_t q_i16[16][2][16]; ///< [pair 0..15][sub 0..1][16 signed int16s]
        alignas(32) float scale[2][8];        ///< [sub 0..1][8 FP32 scales]
    };

    struct alignas(32) NibbleSplitQuarterPanelBlockAVX2
    {
        alignas(32) uint8_t q_lo[8][2][32]; ///< [group 0..7][sub 0..1][32 bytes], unsigned [0..15]
        alignas(32) uint8_t q_hi[8][2][32]; ///< [group 0..7][sub 0..1][32 bytes], unsigned [0..15]
        alignas(32) float scale[2][8];      ///< [sub 0..1][8 FP32 scales]
    };

    template <typename PanelBlock>
    [[nodiscard]] inline bool areSimplePanelScalesSafeAVX2(
        const PanelBlock *panel_q,
        int panel_len) noexcept
    {
        const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256i scale_lim = _mm256_set1_epi32(0x477FFFFF); // < 65536.0f
        __m256i max_sc = _mm256_setzero_si256();
        for (int bi = 0; bi < panel_len; ++bi)
        {
            max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].scale[0])), abs_mask));
            max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].scale[1])), abs_mask));
        }
        return _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(max_sc, scale_lim))) == 0;
    }

    [[nodiscard]] inline bool areQuarterDstRowsSafeAVX2(
        const float (*dst_buf)[kPanelChunkCols],
        int col_base,
        int lr) noexcept
    {
        const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256i out_lim = _mm256_set1_epi32(0x7149F2C9); // < 1e30f
        __m256i max_out = _mm256_setzero_si256();
        for (int r = 0; r < lr; ++r)
        {
            max_out = _mm256_max_epi32(max_out, _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst_buf[r] + col_base + 0)), abs_mask));
            max_out = _mm256_max_epi32(max_out, _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(dst_buf[r] + col_base + 8)), abs_mask));
        }
        return _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(max_out, out_lim))) == 0;
    }

    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE inline void packQ8I16QuarterAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int qp,
        int kb_begin,
        int kb_end,
        int prefetch_blocks,
        Q8I16QuarterPanelBlockAVX2 *panel_q) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const uint8_t *const base = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
        const size_t data_off = static_cast<size_t>(packed.data_stride);
        const int len = kb_end - kb_begin;
        const int col0 = qp * 16;
        const int total_chunks = (packed.N + 63) / 64;
        const __m256i shuf_pairs = _mm256_setr_epi8(
            0, 1, 4, 5, 8, 9, 12, 13,   2, 3, 6, 7, 10, 11, 14, 15,
            0, 1, 4, 5, 8, 9, 12, 13,   2, 3, 6, 7, 10, 11, 14, 15);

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
                const __m256i p0 = _mm256_permute4x64_epi64(
                    _mm256_shuffle_epi8(
                        _mm256_load_si256(reinterpret_cast<const __m256i *>(gp + static_cast<size_t>(g) * 256u + 0u)),
                        shuf_pairs),
                    0xD8);
                const __m256i p1 = _mm256_permute4x64_epi64(
                    _mm256_shuffle_epi8(
                        _mm256_load_si256(reinterpret_cast<const __m256i *>(gp + static_cast<size_t>(g) * 256u + 32u)),
                        shuf_pairs),
                    0xD8);
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_i16[2 * g + 0][0]),
                                   _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p0)));
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_i16[2 * g + 1][0]),
                                   _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p0, 1)));
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_i16[2 * g + 0][1]),
                                   _mm256_cvtepi8_epi16(_mm256_castsi256_si128(p1)));
                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q_i16[2 * g + 1][1]),
                                   _mm256_cvtepi8_epi16(_mm256_extracti128_si256(p1, 1)));
            }
        }
    }

    /** @brief Zero-spill 4x16 INT16 `vpmaddwd` Q8_Direct consumer (49.55 ops/cyc/core, 0 bias, -128 safe). */
    template <CPUProjectionNumericalPolicy Policy, bool SafeAdd, int R>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeQ8I16QuarterTileAVX2(
        const Q8I16QuarterPanelBlockAVX2 *qp_panel,
        int panel_len,
        const int32_t (*a_i16)[4][16],
        const float (*sa_tile)[4],
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(R >= 1 && R <= 4);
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
            __m256i d0[R], d1[R];
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
            if constexpr (R == 4)
            {
                dotQ8I16Block4x16AVX2(blk.q_i16, a_i16[bi], d0, d1);
            }
            else
#endif
            {
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_i16[0][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_i16[0][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_i16[bi][r][0]);
                        d0[r] = _mm256_madd_epi16(w0, va);
                        d1[r] = _mm256_madd_epi16(w1, va);
                    }
                    pinAccPairsAVX2<R>(d0, d1);
                }
#pragma GCC unroll 1
                for (int p = 1; p < 16; ++p)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_i16[p][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q_i16[p][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_i16[bi][r][p]);
                        d0[r] = _mm256_add_epi32(d0[r], _mm256_madd_epi16(w0, va));
                        d1[r] = _mm256_add_epi32(d1[r], _mm256_madd_epi16(w1, va));
                    }
                    pinAccPairsAVX2<R>(d0, d1);
                }
            }

            epilogueFenceAVX2();
            const __m256 s0 = _mm256_load_ps(blk.scale[0]);
            const __m256 s1 = _mm256_load_ps(blk.scale[1]);
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                const __m256 dot0 = _mm256_cvtepi32_ps(d0[r]);
                const __m256 dot1 = _mm256_cvtepi32_ps(d1[r]);
                const __m256 va = _mm256_set1_ps(sa_tile[bi][r]);
                const __m256 prev0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 prev1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    const __m256 c0 = _mm256_mul_ps(_mm256_mul_ps(va, s0), dot0);
                    const __m256 c1 = _mm256_mul_ps(_mm256_mul_ps(va, s1), dot1);
                    if constexpr (SafeAdd)
                    {
                        _mm256_store_ps(fp_buf[r][0], _mm256_add_ps(prev0, c0));
                        _mm256_store_ps(fp_buf[r][1], _mm256_add_ps(prev1, c1));
                    }
                    else
                    {
                        _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, c0));
                        _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, c1));
                    }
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
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert && !SafeAdd)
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

    struct alignas(32) Q8I16TileBufAVX2
    {
        alignas(32) int32_t a_i16[kMaxExtraPanelDepth][4][16];
        alignas(32) float sa[kMaxExtraPanelDepth][4];
        bool sa_safe = true;
    };

    template <bool Ordered>
    inline void packQ8I16BandAVX2(
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        int strip_rows,
        int kb_begin,
        int panel_len,
        Q8I16TileBufAVX2 *tiles) noexcept
    {
        const int rn_tiles = (strip_rows + 3) / 4;
        for (int t = 0; t < rn_tiles; ++t)
        {
            const int r0 = t * 4;
            const int lr = std::min(4, strip_rows - r0);
            if (t + 1 < rn_tiles)
            {
                const int pr_end = std::min(r0 + 8, strip_rows);
                for (int pr = r0 + 4; pr < pr_end; ++pr)
                    _mm_prefetch(reinterpret_cast<const char *>(row_ptrs[pr] + kb_begin), _MM_HINT_T0);
            }
            auto &tb = tiles[t];
            bool sa_safe = true;
            for (int r = 0; r < lr; ++r)
            {
                const Q8_1Block *const ar = row_ptrs[r0 + r] + kb_begin;
                const float *const sp = (scale_ptrs && scale_ptrs[r0 + r]) ? (scale_ptrs[r0 + r] + kb_begin) : nullptr;
                for (int bi = 0; bi < panel_len; ++bi)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(tb.a_i16[bi][r] + 0),
                                       _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ar[bi].qs + 0))));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(tb.a_i16[bi][r] + 8),
                                       _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i *>(ar[bi].qs + 16))));
                    const float sa = sp ? sp[bi] : nativeQuantisedFP16ScaleToFP32(ar[bi].d);
                    tb.sa[bi][r] = sa;
                    if constexpr (Ordered)
                    {
                        if ((std::bit_cast<uint32_t>(sa) & 0x7FFFFFFFu) >= 0x47800000u)
                            sa_safe = false;
                    }
                }
            }
            tb.sa_safe = sa_safe;
        }
    }

    template <CPUProjectionNumericalPolicy Policy>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeQ8I16QuarterRowsPrepackedAVX2(
        const Q8I16QuarterPanelBlockAVX2 *panel_q,
        int panel_len,
        bool panel_safe,
        const Q8I16TileBufAVX2 *tiles,
        int strip_rows,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode) noexcept
    {
        const bool check_dst = (mode != PanelAccumModeAVX2::Write);
        auto run_tile = [&]<int R>(int t, int r0) noexcept {
            const auto &tb = tiles[t];
            if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            {
                const bool safe = panel_safe && tb.sa_safe &&
                    (!check_dst || areQuarterDstRowsSafeAVX2(dst_buf + r0, col_base, R));
                if (__builtin_expect(safe, 1))
                    consumeQ8I16QuarterTileAVX2<Policy, true, R>(panel_q, panel_len, tb.a_i16, tb.sa, dst_buf + r0, col_base, mode);
                else
                    consumeQ8I16QuarterTileAVX2<Policy, false, R>(panel_q, panel_len, tb.a_i16, tb.sa, dst_buf + r0, col_base, mode);
            }
            else
            {
                (void)panel_safe;
                (void)check_dst;
                consumeQ8I16QuarterTileAVX2<Policy, true, R>(panel_q, panel_len, tb.a_i16, tb.sa, dst_buf + r0, col_base, mode);
            }
        };

        int r = 0;
        int t = 0;
        for (; r + 4 <= strip_rows; r += 4, ++t)
            run_tile.template operator()<4>(t, r);
        const int rem = strip_rows - r;
        if (rem == 3) run_tile.template operator()<3>(t, r);
        else if (rem == 2) run_tile.template operator()<2>(t, r);
        else if (rem == 1) run_tile.template operator()<1>(t, r);
    }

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
        static_assert(Kind == PanelCodebookKindAVX2::IQ4_NL ||
                      Kind == PanelCodebookKindAVX2::IQ4_XS);
        const __m256i mask_0F = _mm256_set1_epi8(0x0F);

        if constexpr (Kind == PanelCodebookKindAVX2::IQ4_NL)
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
    template <CPUProjectionNumericalPolicy Policy, bool SafeAdd, int R>
    LLAMINAR_AVX2_PANEL_EXACT_INLINE inline void consumeNibbleU4x2QuarterTileAVX2(
        const NibbleSplitQuarterPanelBlockAVX2 *qp_panel,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const float (*sa_tile)[kMaxExtraPanelDepth],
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
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
            a[r] = row_ptrs[r] + kb_begin;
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
                    const __m256 c0 = _mm256_mul_ps(_mm256_mul_ps(va, s0), dot0);
                    const __m256 c1 = _mm256_mul_ps(_mm256_mul_ps(va, s1), dot1);
                    if constexpr (SafeAdd)
                    {
                        _mm256_store_ps(fp_buf[r][0], _mm256_add_ps(prev0, c0));
                        _mm256_store_ps(fp_buf[r][1], _mm256_add_ps(prev1, c1));
                    }
                    else
                    {
                        _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, c0));
                        _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, c1));
                    }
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
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert && !SafeAdd)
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
        bool panel_safe,
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        int strip_rows,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode) noexcept
    {
        const bool check_dst = (mode != PanelAccumModeAVX2::Write);
        auto run_tile = [&]<int R>(int r0) noexcept {
            float sa_tile[R][kMaxExtraPanelDepth];
            bool sa_safe = panel_safe;
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                const Q8_1Block *const ar = row_ptrs[r0 + r] + kb_begin;
                const float *const sp = (scale_ptrs && scale_ptrs[r0 + r]) ? (scale_ptrs[r0 + r] + kb_begin) : nullptr;
                for (int bi = 0; bi < panel_len; ++bi)
                {
                    const float sa = sp ? sp[bi] : nativeQuantisedFP16ScaleToFP32(ar[bi].d);
                    sa_tile[r][bi] = sa;
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        if ((std::bit_cast<uint32_t>(sa) & 0x7FFFFFFFu) >= 0x47800000u)
                            sa_safe = false;
                    }
                }
            }
            if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            {
                const bool safe = sa_safe && (!check_dst || areQuarterDstRowsSafeAVX2(dst_buf + r0, col_base, R));
                if (__builtin_expect(safe, 1))
                    consumeNibbleU4x2QuarterTileAVX2<Policy, true, R>(panel_q, panel_len, row_ptrs + r0, sa_tile, kb_begin, dst_buf + r0, col_base, mode);
                else
                    consumeNibbleU4x2QuarterTileAVX2<Policy, false, R>(panel_q, panel_len, row_ptrs + r0, sa_tile, kb_begin, dst_buf + r0, col_base, mode);
            }
            else
            {
                (void)check_dst;
                consumeNibbleU4x2QuarterTileAVX2<Policy, true, R>(panel_q, panel_len, row_ptrs + r0, sa_tile, kb_begin, dst_buf + r0, col_base, mode);
            }
        };

        int r = 0;
        for (; r + 4 <= strip_rows; r += 4)
        {
            if (r + 4 < strip_rows)
            {
                const int pf_lim = std::min(r + 8, strip_rows);
                for (int pr = r + 4; pr < pf_lim; ++pr)
                    _mm_prefetch(reinterpret_cast<const char *>(row_ptrs[pr] + kb_begin), _MM_HINT_T0);
            }
            run_tile.template operator()<4>(r);
        }
        const int rem = strip_rows - r;
        if (rem == 3) run_tile.template operator()<3>(r);
        else if (rem == 2) run_tile.template operator()<2>(r);
        else if (rem == 1) run_tile.template operator()<1>(r);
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

    template <CPUProjectionNumericalPolicy Policy, int R, bool NoMinWeight, bool HasPrefetch>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeQ8DirectTileAVX2(
        const uint8_t *const *units,
        const float (*scales)[2][8],
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        uint8_t tile_m128_mask,
        const uint8_t *const *pf_units,
        size_t pf_col_byte_off) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(R >= 1 && R <= 4);
        if constexpr (!HasPrefetch)
        {
            (void)pf_units;
            (void)pf_col_byte_off;
        }
        if constexpr (NoMinWeight)
            (void)tile_m128_mask;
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
            [[maybe_unused]] const char *const pf_gp =
                (HasPrefetch && pf_units[bi] != nullptr)
                    ? reinterpret_cast<const char *>(pf_units[bi] + pf_col_byte_off)
                    : nullptr;
            __m256i d0[R], d1[R];
            if constexpr (NoMinWeight)
            {
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    d0[r] = _mm256_setzero_si256();
                    d1[r] = _mm256_setzero_si256();
                }
                const uint8_t *const gp = unit + col_byte_off;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int g = 0; g < 8; ++g)
                {
                    if constexpr (HasPrefetch)
                    {
                        if (pf_gp != nullptr)
                            _mm_prefetch(pf_gp + static_cast<size_t>(g) * 256u, _MM_HINT_T0);
                    }
                    const __m256i w0 = _mm256_load_si256(
                        reinterpret_cast<const __m256i *>(gp + static_cast<size_t>(g) * 256u + 0u));
                    const __m256i w1 = _mm256_load_si256(
                        reinterpret_cast<const __m256i *>(gp + static_cast<size_t>(g) * 256u + 32u));
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                        const __m256i ava = _mm256_abs_epi8(va);
                        d0[r] = _mm256_add_epi32(d0[r],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ava, _mm256_sign_epi8(w0, va)), ones));
                        d1[r] = _mm256_add_epi32(d1[r],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(ava, _mm256_sign_epi8(w1, va)), ones));
                    }
                    pinAccPairsAVX2<R>(d0, d1);
                }
            }
            else if (__builtin_expect((tile_m128_mask & static_cast<uint8_t>(1u << bi)) == 0u, 1))
            {
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    d0[r] = _mm256_setzero_si256();
                    d1[r] = _mm256_setzero_si256();
                }
                const uint8_t *const gp = unit + col_byte_off;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int g = 0; g < 8; ++g)
                {
                    if constexpr (HasPrefetch)
                    {
                        if (pf_gp != nullptr)
                            _mm_prefetch(pf_gp + static_cast<size_t>(g) * 256u, _MM_HINT_T0);
                    }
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
        const bool no_min_w = (packed.workspace_data_ == nullptr) && !packed.has_int8_min_weight;

        const uint8_t *units[kPanelDepth];
        const uint8_t *next_units[kPanelDepth];
        const int next_kb_base = kb_begin + panel_len;
        for (int bi = 0; bi < panel_len; ++bi)
        {
            units[bi] = base + (chunk_origin + static_cast<size_t>(kb_begin + bi)) * block_stride;
            next_units[bi] = (next_kb_base + bi < packed.blocks_per_row)
                ? (base + (chunk_origin + static_cast<size_t>(next_kb_base + bi)) * block_stride)
                : nullptr;
        }

        constexpr int kMaxSmallTiles = 4; // strip_rows < 12 on zero-copy path
        uint8_t tile_m128[kMaxSmallTiles]{};
        if (!no_min_w)
        {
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
        }

        alignas(32) float qp_scales[kPanelDepth][2][8];
        for (int qp = 0; qp < active_qps; ++qp)
        {
            const int col_base = qp * 16;
            const uint8_t *const *pf_u = (qp + 1 < active_qps) ? units : next_units;
            const size_t pf_off = (qp + 1 < active_qps) ? (static_cast<size_t>(qp + 1) * 64u) : 0u;
            for (int bi = 0; bi < panel_len; ++bi)
            {
                const uint16_t *const sp = reinterpret_cast<const uint16_t *>(units[bi] + data_off) + col_base;
                _mm256_store_ps(qp_scales[bi][0], loadPlainFP16Scales256(sp + 0));
                _mm256_store_ps(qp_scales[bi][1], loadPlainFP16Scales256(sp + 8));
                if (qp + 1 == active_qps && next_units[bi] != nullptr)
                    _mm_prefetch(reinterpret_cast<const char *>(next_units[bi] + data_off), _MM_HINT_T0);
            }
            auto call_tile = [&]<int R>(int r, int t) noexcept {
                const uint8_t m = (t < kMaxSmallTiles) ? tile_m128[t] : 0xFFu;
                const bool do_pf = (t == 0);
                if (no_min_w)
                {
                    if (do_pf)
                        consumeQ8DirectTileAVX2<Policy, R, true, true>(
                            units, qp_scales, panel_len, row_ptrs + r,
                            scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, col_base, mode, m, pf_u, pf_off);
                    else
                        consumeQ8DirectTileAVX2<Policy, R, true, false>(
                            units, qp_scales, panel_len, row_ptrs + r,
                            scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, col_base, mode, m, nullptr, 0u);
                }
                else
                {
                    if (do_pf)
                        consumeQ8DirectTileAVX2<Policy, R, false, true>(
                            units, qp_scales, panel_len, row_ptrs + r,
                            scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, col_base, mode, m, pf_u, pf_off);
                    else
                        consumeQ8DirectTileAVX2<Policy, R, false, false>(
                            units, qp_scales, panel_len, row_ptrs + r,
                            scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, col_base, mode, m, nullptr, 0u);
                }
            };
            int r = 0;
            int t = 0;
            for (; r + 4 <= strip_rows; r += 4, ++t)
                call_tile.template operator()<4>(r, t);
            const int rem = strip_rows - r;
            if (rem == 3)
                call_tile.template operator()<3>(r, t);
            else if (rem == 2)
                call_tile.template operator()<2>(r, t);
            else if (rem == 1)
                call_tile.template operator()<1>(r, t);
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
        int cols_in_chunk = kPanelChunkCols,
        const PrepackedAVX2InputView *prepacked_a = nullptr) noexcept
    {
        const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        const bool has_prepacked_q8 =
            (Kind == PanelCodebookKindAVX2::Q8_Direct &&
             prepacked_a != nullptr &&
             prepacked_a->a_i16 != nullptr &&
             prepacked_a->sa != nullptr &&
             prepacked_a->total_rows >= strip_rows &&
             prepacked_a->k_blocks >= k_blocks);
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
        const size_t per_row_slice_bytes =
            (Kind == PanelCodebookKindAVX2::Q8_Direct
                ? static_cast<size_t>(slice_depth) * 68u
                : static_cast<size_t>(slice_depth) * 40u) +
            static_cast<size_t>(kPanelChunkCols) * sizeof(float);
        const int slice_l2_band = (static_cast<int>((eff_l2 / 2u) / per_row_slice_bytes) / 4) * 4;
        const int outer_band = (std::clamp(slice_l2_band, std::max(8, plan.outer_band_rows), 512) / 4) * 4;
        const int pf_blocks = plan.prefetch_blocks;

        using PanelBlock = std::conditional_t<
            Kind == PanelCodebookKindAVX2::Q8_Direct,
            Q8I16QuarterPanelBlockAVX2,
            NibbleSplitQuarterPanelBlockAVX2>;
        alignas(32) PanelBlock panel_q[kMaxExtraPanelDepth];
        thread_local std::vector<AlignedPanelChunkRowAVX2> part_band_vec;
        thread_local std::vector<Q8I16TileBufAVX2> q8_tiles_vec;

        for (int r0 = 0; r0 < strip_rows; r0 += outer_band)
        {
            const int rn = std::min(outer_band, strip_rows - r0);
            const Q8_1Block *const *r_ptrs = row_ptrs ? (row_ptrs + r0) : nullptr;
            const float *const *s_ptrs = scale_ptrs ? (scale_ptrs + r0) : nullptr;
            float (*dst_band)[kPanelChunkCols] = out_buf + r0;
            const bool use_direct_q8 =
                (Kind == PanelCodebookKindAVX2::Q8_Direct) && (r_ptrs != nullptr) && (rn < 12);
            const bool use_prepacked_q8 = has_prepacked_q8 && !use_direct_q8;

            auto consume_q = [&](int len, bool panel_safe, int kb_begin, int qp, float (*dst)[kPanelChunkCols], PanelAccumModeAVX2 mode) {
                if constexpr (Kind == PanelCodebookKindAVX2::Q8_Direct)
                {
                    if (use_prepacked_q8)
                    {
                        const int full_tiles = rn / 4;
                        const int rem_rows = rn - full_tiles * 4;
                        const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
                        const bool check_dst = (mode != PanelAccumModeAVX2::Write);
                        const bool use_slice_i16 =
                            (prepacked_a->a_i16_slice_tiles > 0) && ((kb_begin & 15) + len <= 16);
                        const int32_t *const a16_slice_base = use_slice_i16
                            ? (prepacked_a->a_i16 +
                               static_cast<size_t>(kb_begin >> 4) * static_cast<size_t>(prepacked_a->a_i16_slice_tiles) * 1024u +
                               static_cast<size_t>(kb_begin & 15) * 64u)
                            : nullptr;
                        auto run_q8_tile = [&]<int FixedR>(int t) noexcept __attribute__((always_inline)) {
                            const int gt = (r0 / 4) + t + prepacked_a->row_tile_offset;
                            const size_t blk_off = static_cast<size_t>(gt) * pk_stride + static_cast<size_t>(kb_begin);
                            const auto *a16_t = use_slice_i16
                                ? reinterpret_cast<const int32_t (*)[4][16]>(a16_slice_base + static_cast<size_t>(gt) * 1024u)
                                : reinterpret_cast<const int32_t (*)[4][16]>(prepacked_a->a_i16 + blk_off * 64u);
                            const auto *sa_t = reinterpret_cast<const float (*)[4]>(prepacked_a->sa + blk_off * 4u);
                            if (ordered)
                            {
                                const uint16_t *bf_t = prepacked_a->blk_flags ? (prepacked_a->blk_flags + blk_off) : nullptr;
                                bool sa_safe = true;
                                if (bf_t)
                                {
                                    sa_safe = (andBlockFlagsAVX2(bf_t, len) & kPrepackFlagSaSafe) != 0;
                                }
                                else
                                {
                                    for (int bi = 0; bi < len && sa_safe; ++bi)
                                        for (int r = 0; r < FixedR; ++r)
                                            if ((std::bit_cast<uint32_t>(sa_t[bi][r]) & 0x7FFFFFFFu) >= 0x47800000u)
                                                sa_safe = false;
                                }
                                const bool safe = panel_safe && sa_safe &&
                                    (!check_dst || areQuarterDstRowsSafeAVX2(dst + t * 4, qp * 16, FixedR));
                                if (__builtin_expect(safe, 1))
                                    consumeQ8I16QuarterTileAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert, true, FixedR>(
                                        panel_q, len, a16_t, sa_t, dst + t * 4, qp * 16, mode);
                                else
                                    consumeQ8I16QuarterTileAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert, false, FixedR>(
                                        panel_q, len, a16_t, sa_t, dst + t * 4, qp * 16, mode);
                            }
                            else
                            {
                                consumeQ8I16QuarterTileAVX2<CPUProjectionNumericalPolicy::BackendNative, true, FixedR>(
                                    panel_q, len, a16_t, sa_t, dst + t * 4, qp * 16, mode);
                            }
                        };
                        for (int t = 0; t < full_tiles; ++t)
                            run_q8_tile.template operator()<4>(t);
                        if (rem_rows == 3) run_q8_tile.template operator()<3>(full_tiles);
                        else if (rem_rows == 2) run_q8_tile.template operator()<2>(full_tiles);
                        else if (rem_rows == 1) run_q8_tile.template operator()<1>(full_tiles);
                        return;
                    }
                    if (ordered)
                        consumeQ8I16QuarterRowsPrepackedAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                            panel_q, len, panel_safe, q8_tiles_vec.data(), rn, dst, qp * 16, mode);
                    else
                        consumeQ8I16QuarterRowsPrepackedAVX2<CPUProjectionNumericalPolicy::BackendNative>(
                            panel_q, len, panel_safe, q8_tiles_vec.data(), rn, dst, qp * 16, mode);
                }
                else
                {
                    if (ordered)
                        consumeNibbleU4x2QuarterRowsAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                            panel_q, len, panel_safe, r_ptrs, s_ptrs, rn, kb_begin, dst, qp * 16, mode);
                    else
                        consumeNibbleU4x2QuarterRowsAVX2<CPUProjectionNumericalPolicy::BackendNative>(
                            panel_q, len, panel_safe, r_ptrs, s_ptrs, rn, kb_begin, dst, qp * 16, mode);
                }
            };
            auto consume_direct = [&](int kb, int len, float (*dst)[kPanelChunkCols], PanelAccumModeAVX2 mode) {
                if constexpr (Kind == PanelCodebookKindAVX2::Q8_Direct)
                {
                    if (ordered)
                        consumeQ8DirectPanelRowsAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                            packed, chunk, kb, len, r_ptrs, s_ptrs, rn, dst, mode, active_qps);
                    else
                        consumeQ8DirectPanelRowsAVX2<CPUProjectionNumericalPolicy::BackendNative>(
                            packed, chunk, kb, len, r_ptrs, s_ptrs, rn, dst, mode, active_qps);
                }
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
                            if constexpr (Kind == PanelCodebookKindAVX2::Q8_Direct)
                            {
                                if (!use_prepacked_q8)
                                {
                                    const int rn_tiles = (rn + 3) / 4;
                                    if (q8_tiles_vec.size() < static_cast<size_t>(rn_tiles))
                                        q8_tiles_vec.resize(static_cast<size_t>(rn_tiles));
                                    if (ordered)
                                        packQ8I16BandAVX2<true>(r_ptrs, s_ptrs, rn, kb, end - kb, q8_tiles_vec.data());
                                    else
                                        packQ8I16BandAVX2<false>(r_ptrs, s_ptrs, rn, kb, end - kb, q8_tiles_vec.data());
                                }
                            }
                            for (int qp = 0; qp < active_qps; ++qp)
                            {
                                if constexpr (Kind == PanelCodebookKindAVX2::Q8_Direct)
                                    packQ8I16QuarterAVX2(packed, chunk, qp, kb, end, pf_blocks, panel_q);
                                else
                                    packNibbleSplitQuarterAVX2<Kind>(packed, chunk, qp, kb, end, pf_blocks, panel_q);
                                const bool panel_safe = !ordered || areSimplePanelScalesSafeAVX2(panel_q, end - kb);
                                consume_q(end - kb, panel_safe, kb, qp, dst, mode);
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
        U4_1wd,         ///< All 8 groups in INT16 (1 vpmaddwd/blk, 72 p0/p1 ops)
        U4_1wd_Half2,   ///< Halved IQ3_XXS [0..62] (+31 bias): 8 groups in INT16 when max_full<=528, then <<1
        U5_2wd,         ///< 4+4 groups in INT16 (2 vpmaddwd/blk, 80 p0/p1 ops)
        U5_2wd_Half2,   ///< Halved IQ3_XXS [0..62] (+31 bias): 4+4 groups in INT16 when max_half<=528, then <<1
        U6_4wd,         ///< 2+2+2+2 groups in INT16 (4 vpmaddwd/blk, e.g. IQ2_XXS when max_pair<=381)
        U6_4wd_Half2,   ///< Halved IQ3_XXS [0..62] (+31 bias): 2+2+2+2 groups in INT16 (uncond. -128 safe), then <<1
        AdaptiveIQ3XXS, ///< Per-bi adaptive U4_1wd_Half2 / U5_2wd_Half2 / U6_4wd_Half2 via precomputed blk_flags
        U7_8wd,         ///< Unsigned [0..86] (+43 bias, IQ2_XXS): direct INT32 (0 vpabsb/vpsignb, 128 p0/p1 ops)
    };

    struct alignas(32) SingleScaleQuarterPanelBlockAVX2
    {
        alignas(32) uint8_t q[8][2][32]; ///< [group 0..7][sub 0..1][32 bytes]
        alignas(32) float scale[2][8];   ///< [sub 0..1][8 FP32 scales]
        alignas(32) float min[2][8];     ///< [sub 0..1][8 FP32 mins (used when HasMin)]
    };

    template <PanelCodebookKindAVX2 Kind, bool UseGather>
    LLAMINAR_AVX2_PANEL_COLD_NOINLINE void packIQSingleScaleSuperblockColdAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const uint8_t *root,
        const uint8_t *u_sb,
        int k_sb,
        int next,
        int sb_len,
        int kb_end,
        int col0,
        int prefetch_blocks,
        const __m256 (&d_sb_scaled)[2],
        const bool (&sb_nonneg)[2],
        SingleScaleQuarterPanelBlockAVX2 *dst_sb) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        namespace compact = multi_scale::avx2_compact;
        constexpr int CB = (Kind == PanelCodebookKindAVX2::IQ3_XXS) ? 12 : 15;
        constexpr auto geom = preparedBlockGeometry(CPUNativeQuantisedEncoding::CompactMultiScale, false, CB, 0);
        const auto geo = packed.geometry();
        const __m256i ones16 = _mm256_set1_epi16(1);
        const auto *u = u_sb;
        for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
        {
            const int pf_kb = k_sb + bi + prefetch_blocks;
            if (pf_kb < kb_end)
            {
                const char *const pf = reinterpret_cast<const char *>(root + geo.blockOffset(0, pf_kb));
                _mm_prefetch(pf + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                if constexpr (geom.block_stride > 256u)
                    _mm_prefetch(pf + 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                if constexpr (geom.block_stride > 512u)
                    _mm_prefetch(pf + 512u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                if (pf_kb == next)
                    _mm_prefetch(reinterpret_cast<const char *>(root + geo.headerOffset(0, next)), _MM_HINT_T0);
            }
            auto &dst = dst_sb[bi];
            for (int sub = 0; sub < 2; ++sub)
            {
                const int col = col0 + sub * 8;
                if constexpr (Kind == PanelCodebookKindAVX2::IQ3_XXS)
                {
                    const uint8_t *const p0 = u + 0 * 256 + col * 4;
                    const uint8_t *const p1 = u + 1 * 256 + col * 4;
                    const __m256i w2_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 2 * 256 + col * 4));
                    const __m256i code_v = compact::extractBit7CodeAVX2(w2_raw, 0x08040201, ones16);
                    const __m256 prod = _mm256_mul_ps(
                        d_sb_scaled[sub], _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_cvtepi32_ps(code_v)));
                    _mm256_store_ps(dst.scale[sub],
                        sb_nonneg[sub] ? compact::stagedAVX2<true>(prod) : compact::stagedAVX2<false>(prod));
                    const __m256i w2 = compact::restoreSignParityAVX2(w2_raw);
                    if constexpr (UseGather)
                    {
                        const __m256i mFF = _mm256_set1_epi32(0xFF);
                        const int *const g32 = reinterpret_cast<const int *>(kIQ3XXSHalfGrid.data());
                        {
                            const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                            const __m256i v0 = _mm256_i32gather_epi32(g32, _mm256_and_si256(w0, mFF), 4);
                            const __m256i v1 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w0, 8), mFF), 4);
                            const __m256i v2 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w0, 16), mFF), 4);
                            const __m256i v3 = _mm256_i32gather_epi32(g32, _mm256_srli_epi32(w0, 24), 4);
                            const __m256i s0 = compact::repLaneByteAVX2<0>(w2);
                            const __m256i s1 = compact::repLaneByteAVX2<1>(w2);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[0][sub]), signGridPlus31AVX2<0>(v0, s0));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[1][sub]), signGridPlus31AVX2<1>(v1, s0));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2][sub]), signGridPlus31AVX2<0>(v2, s1));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[3][sub]), signGridPlus31AVX2<1>(v3, s1));
                        }
                        {
                            const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                            const __m256i v4 = _mm256_i32gather_epi32(g32, _mm256_and_si256(w1, mFF), 4);
                            const __m256i v5 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w1, 8), mFF), 4);
                            const __m256i v6 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w1, 16), mFF), 4);
                            const __m256i v7 = _mm256_i32gather_epi32(g32, _mm256_srli_epi32(w1, 24), 4);
                            const __m256i s2 = compact::repLaneByteAVX2<2>(w2);
                            const __m256i s3 = compact::repLaneByteAVX2<3>(w2);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[4][sub]), signGridPlus31AVX2<0>(v4, s2));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[5][sub]), signGridPlus31AVX2<1>(v5, s2));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[6][sub]), signGridPlus31AVX2<0>(v6, s3));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[7][sub]), signGridPlus31AVX2<1>(v7, s3));
                        }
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
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g0][sub]), signGridPlus31AVX2<0>(v0, signs));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g1][sub]), signGridPlus31AVX2<1>(v1, signs));
                        };
                        dec_pair.template operator()<0>(p0, compact::repLaneByteAVX2<0>(w2));
                        dec_pair.template operator()<1>(p0, compact::repLaneByteAVX2<1>(w2));
                        dec_pair.template operator()<2>(p1, compact::repLaneByteAVX2<2>(w2));
                        dec_pair.template operator()<3>(p1, compact::repLaneByteAVX2<3>(w2));
                    }
                }
                else // IQ2_XXS
                {
                    const uint8_t *const p0 = u + 0 * 256 + col * 4;
                    const __m256i w1_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 1 * 256 + col * 4));
                    const __m256i code_v = compact::extractBit7CodeAVX2(w1_raw, 0x08040201, ones16);
                    const __m256 prod = _mm256_mul_ps(
                        d_sb_scaled[sub], _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_cvtepi32_ps(code_v)));
                    _mm256_store_ps(dst.scale[sub],
                        sb_nonneg[sub] ? compact::stagedAVX2<true>(prod) : compact::stagedAVX2<false>(prod));
                    const __m256i iq2_lut = _mm256_broadcastsi128_si256(
                        _mm_setr_epi8(8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
                    const __m256i w1 = compact::restoreSignParityAVX2(w1_raw);
                    if constexpr (UseGather)
                    {
                        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                        const __m256i mFF = _mm256_set1_epi32(0xFF);
                        const int *const g32 = reinterpret_cast<const int *>(multi_scale::kIQ2XXSPack32.data());
                        auto store_q = [&]<int Q>(__m256i pk) noexcept {
                            const __m256i lo = _mm256_shuffle_epi8(iq2_lut, pk);
                            const __m256i hi = _mm256_shuffle_epi8(iq2_lut, _mm256_srli_epi16(pk, 4));
                            const __m256i signs = compact::repLaneByteAVX2<Q>(w1);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), signGridPlus43AVX2<0>(lo, signs));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), signGridPlus43AVX2<1>(hi, signs));
                        };
                        {
                            const __m256i pk0 = _mm256_i32gather_epi32(g32, _mm256_and_si256(w0, mFF), 4);
                            const __m256i pk1 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w0, 8), mFF), 4);
                            store_q.template operator()<0>(pk0);
                            store_q.template operator()<1>(pk1);
                        }
                        {
                            const __m256i pk2 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w0, 16), mFF), 4);
                            const __m256i pk3 = _mm256_i32gather_epi32(g32, _mm256_srli_epi32(w0, 24), 4);
                            store_q.template operator()<2>(pk2);
                            store_q.template operator()<3>(pk3);
                        }
                    }
                    else
                    {
                        auto dec_q = [&]<int Q>() noexcept {
                            const __m256i pk = compact::loadGrid4DirectAVX2(
                                multi_scale::kIQ2XXSPack32.data(),
                                p0[0 * 4 + Q], p0[1 * 4 + Q], p0[2 * 4 + Q], p0[3 * 4 + Q],
                                p0[4 * 4 + Q], p0[5 * 4 + Q], p0[6 * 4 + Q], p0[7 * 4 + Q]);
                            const __m256i lo = _mm256_shuffle_epi8(iq2_lut, pk);
                            const __m256i hi = _mm256_shuffle_epi8(iq2_lut, _mm256_srli_epi16(pk, 4));
                            const __m256i signs = compact::repLaneByteAVX2<Q>(w1);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), signGridPlus43AVX2<0>(lo, signs));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), signGridPlus43AVX2<1>(hi, signs));
                        };
                        dec_q.template operator()<0>();
                        dec_q.template operator()<1>();
                        dec_q.template operator()<2>();
                        dec_q.template operator()<3>();
                    }
                }
            }
        }
    }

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
            [[maybe_unused]] const __m256i ones16 = _mm256_set1_epi16(1);

            int out_base = 0;
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                const int sb_len = next - k_sb;
                const auto *u_sb = root + geo.blockOffset(0, k_sb);
                const auto *hdr = root + geo.headerOffset(0, k_sb);

                if constexpr (Kind == PanelCodebookKindAVX2::IQ3_XXS ||
                              Kind == PanelCodebookKindAVX2::IQ2_XXS)
                {
                    __m256 d_sb_scaled[2];
                    bool sb_nonneg[2];
                    for (int sub = 0; sub < 2; ++sub)
                    {
                        const int col = col0 + sub * 8;
                        const auto header = L::template superblockWords<meta_cb>(hdr, col);
                        const __m256 d_sb = std::bit_cast<__m256>(L::half(header));
                        sb_nonneg[sub] = (_mm256_movemask_ps(d_sb) == 0);
                        d_sb_scaled[sub] = (Kind == PanelCodebookKindAVX2::IQ3_XXS)
                            ? _mm256_mul_ps(d_sb, _mm256_set1_ps(0.5f))
                            : _mm256_mul_ps(d_sb, _mm256_set1_ps(0.25f));
                    }
                    if (__builtin_expect(use_gather && sb_nonneg[0] && sb_nonneg[1], 1))
                    {
                        const int pf_init = std::min(sb_len, std::max(0, prefetch_blocks));
                        for (int pbi = 0; pbi < pf_init; ++pbi)
                        {
                            const char *const pf = reinterpret_cast<const char *>(u_sb + static_cast<size_t>(pbi) * geom.block_stride);
                            _mm_prefetch(pf + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 256u)
                                _mm_prefetch(pf + 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 512u)
                                _mm_prefetch(pf + 512u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                        }
                        const auto *u = u_sb;
                        for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                        {
                            const int pf_kb = k_sb + bi + prefetch_blocks;
                            if (pf_kb < kb_end)
                            {
                                const char *const pf = reinterpret_cast<const char *>(root + geo.blockOffset(0, pf_kb));
                                _mm_prefetch(pf + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                                if constexpr (geom.block_stride > 256u)
                                    _mm_prefetch(pf + 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                                if constexpr (geom.block_stride > 512u)
                                    _mm_prefetch(pf + 512u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                                if (pf_kb == next)
                                    _mm_prefetch(reinterpret_cast<const char *>(root + geo.headerOffset(0, next)), _MM_HINT_T0);
                            }
                            auto &dst = panel_q[out_base + bi];
                            for (int sub = 0; sub < 2; ++sub)
                            {
                                const int col = col0 + sub * 8;
                                if constexpr (Kind == PanelCodebookKindAVX2::IQ3_XXS)
                                {
                                    // Exact halved +31 biased [0, 62] (U_max=62, exact INT16 bound 528) with scale-first live range.
                                    const uint8_t *const p0 = u + 0 * 256 + col * 4;
                                    const uint8_t *const p1 = u + 1 * 256 + col * 4;
                                    const __m256i w2_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 2 * 256 + col * 4));
                                    const __m256i code_v = compact::extractBit7CodeAVX2(w2_raw, 0x08040201, ones16);
                                    const __m256 prod = _mm256_mul_ps(
                                        d_sb_scaled[sub], _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_cvtepi32_ps(code_v)));
                                    _mm256_store_ps(dst.scale[sub], compact::stagedAVX2<true>(prod));
                                    const __m256i mFF = _mm256_set1_epi32(0xFF);
                                    const int *const g32 = reinterpret_cast<const int *>(kIQ3XXSHalfGrid.data());
                                    __m256i w2;
                                    {
                                        const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                                        const __m256i v0 = _mm256_i32gather_epi32(g32, _mm256_and_si256(w0, mFF), 4);
                                        const __m256i v1 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w0, 8), mFF), 4);
                                        const __m256i v2 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w0, 16), mFF), 4);
                                        const __m256i v3 = _mm256_i32gather_epi32(g32, _mm256_srli_epi32(w0, 24), 4);
                                        w2 = compact::restoreSignParityAVX2(w2_raw);
                                        const __m256i s0 = compact::repLaneByteAVX2<0>(w2);
                                        const __m256i s1 = compact::repLaneByteAVX2<1>(w2);
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[0][sub]), signGridPlus31AVX2<0>(v0, s0));
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[1][sub]), signGridPlus31AVX2<1>(v1, s0));
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2][sub]), signGridPlus31AVX2<0>(v2, s1));
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[3][sub]), signGridPlus31AVX2<1>(v3, s1));
                                    }
                                    {
                                        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                                        const __m256i v4 = _mm256_i32gather_epi32(g32, _mm256_and_si256(w1, mFF), 4);
                                        const __m256i v5 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w1, 8), mFF), 4);
                                        const __m256i v6 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w1, 16), mFF), 4);
                                        const __m256i v7 = _mm256_i32gather_epi32(g32, _mm256_srli_epi32(w1, 24), 4);
                                        const __m256i s2 = compact::repLaneByteAVX2<2>(w2);
                                        const __m256i s3 = compact::repLaneByteAVX2<3>(w2);
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[4][sub]), signGridPlus31AVX2<0>(v4, s2));
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[5][sub]), signGridPlus31AVX2<1>(v5, s2));
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[6][sub]), signGridPlus31AVX2<0>(v6, s3));
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[7][sub]), signGridPlus31AVX2<1>(v7, s3));
                                    }
                                }
                                else // IQ2_XXS: unsigned +43 biased {0,18,35,51,68,86} (U_max=86, exact INT16 bound 381)
                                {
                                    const uint8_t *const p0 = u + 0 * 256 + col * 4;
                                    const __m256i w1_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 1 * 256 + col * 4));
                                    const __m256i code_v = compact::extractBit7CodeAVX2(w1_raw, 0x08040201, ones16);
                                    const __m256 prod = _mm256_mul_ps(
                                        d_sb_scaled[sub], _mm256_add_ps(_mm256_set1_ps(0.5f), _mm256_cvtepi32_ps(code_v)));
                                    _mm256_store_ps(dst.scale[sub], compact::stagedAVX2<true>(prod));
                                    const __m256i iq2_lut = _mm256_broadcastsi128_si256(
                                        _mm_setr_epi8(8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
                                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                                    const __m256i mFF = _mm256_set1_epi32(0xFF);
                                    const int *const g32 = reinterpret_cast<const int *>(multi_scale::kIQ2XXSPack32.data());
                                    __m256i w1 = compact::restoreSignParityAVX2(w1_raw);
#if defined(__GNUC__) || defined(__clang__)
                                    asm volatile("" : "+x"(w1));
#endif
                                    auto store_q = [&]<int Q>(__m256i pk) noexcept {
                                        const __m256i lo = _mm256_shuffle_epi8(iq2_lut, pk);
                                        const __m256i hi = _mm256_shuffle_epi8(iq2_lut, _mm256_srli_epi16(pk, 4));
                                        const __m256i signs = compact::repLaneByteAVX2<Q>(w1);
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), signGridPlus43AVX2<0>(lo, signs));
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), signGridPlus43AVX2<1>(hi, signs));
                                    };
                                    {
                                        const __m256i pk0 = _mm256_i32gather_epi32(g32, _mm256_and_si256(w0, mFF), 4);
                                        const __m256i pk1 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w0, 8), mFF), 4);
                                        store_q.template operator()<0>(pk0);
                                        store_q.template operator()<1>(pk1);
                                    }
                                    {
                                        const __m256i pk2 = _mm256_i32gather_epi32(g32, _mm256_and_si256(_mm256_srli_epi32(w0, 16), mFF), 4);
                                        const __m256i pk3 = _mm256_i32gather_epi32(g32, _mm256_srli_epi32(w0, 24), 4);
                                        store_q.template operator()<2>(pk2);
                                        store_q.template operator()<3>(pk3);
                                    }
                                }
                            }
                        }
                    }
                    else if (use_gather)
                    {
                        packIQSingleScaleSuperblockColdAVX2<Kind, true>(
                            packed, root, u_sb, k_sb, next, sb_len, kb_end, col0, prefetch_blocks,
                            d_sb_scaled, sb_nonneg, panel_q + out_base);
                    }
                    else
                    {
                        packIQSingleScaleSuperblockColdAVX2<Kind, false>(
                            packed, root, u_sb, k_sb, next, sb_len, kb_end, col0, prefetch_blocks,
                            d_sb_scaled, sb_nonneg, panel_q + out_base);
                    }
                }
                else
                {
                for (int sub = 0; sub < 2; ++sub)
                {
                    const int col = col0 + sub * 8;
                    const auto header = L::template superblockWords<meta_cb>(hdr, col);
                    [[maybe_unused]] const auto d_vec = L::half(header);
                    [[maybe_unused]] const __m256 d_sb = std::bit_cast<__m256>(d_vec);
                    [[maybe_unused]] const bool sb_nonneg = (_mm256_movemask_ps(d_sb) == 0);
                    [[maybe_unused]] const auto min_vec = [&]() {
                        if constexpr (is_affine)
                            return L::half(header >> 16);
                        else
                            return typename Ops::F{};
                    }();
                    const auto *u = u_sb;
                    for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                    {
                        const int pf_kb = k_sb + bi + prefetch_blocks;
                        if (sub == 0 && pf_kb < kb_end)
                        {
                            const char *const pf = reinterpret_cast<const char *>(root + geo.blockOffset(0, pf_kb));
                            _mm_prefetch(pf + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 256u)
                                _mm_prefetch(pf + 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 512u)
                                _mm_prefetch(pf + 512u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 768u)
                                _mm_prefetch(pf + 768u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if (pf_kb == next)
                                _mm_prefetch(reinterpret_cast<const char *>(root + geo.headerOffset(0, next)), _MM_HINT_T0);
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
                                const __m256i i0 = _mm256_or_si256(_mm256_and_si256(w0, mFF), _mm256_and_si256(_mm256_slli_epi32(w2, 8), m100));
                                const __m256i i1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 8), mFF), _mm256_and_si256(_mm256_slli_epi32(w2, 7), m100));
                                const __m256i i2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 16), mFF), _mm256_and_si256(_mm256_slli_epi32(w2, 6), m100));
                                const __m256i i3 = _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_and_si256(_mm256_slli_epi32(w2, 5), m100));
                                const __m256i v0 = _mm256_i32gather_epi32(g32, i0, 4);
                                const __m256i v1 = _mm256_i32gather_epi32(g32, i1, 4);
                                const __m256i v2 = _mm256_i32gather_epi32(g32, i2, 4);
                                const __m256i v3 = _mm256_i32gather_epi32(g32, i3, 4);
                                const __m256i s0 = compact::repLaneByteAVX2<1>(w2);
                                const __m256i s1 = compact::repLaneByteAVX2<2>(w2);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[0][sub]), compact::signGridIQ3SPlus16AVX2<0>(v0, s0));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[1][sub]), compact::signGridIQ3SPlus16AVX2<1>(v1, s0));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2][sub]), compact::signGridIQ3SPlus16AVX2<0>(v2, s1));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[3][sub]), compact::signGridIQ3SPlus16AVX2<1>(v3, s1));
                                const __m256i i4 = _mm256_or_si256(_mm256_and_si256(w1, mFF), _mm256_and_si256(_mm256_slli_epi32(w2, 4), m100));
                                const __m256i i5 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 8), mFF), _mm256_and_si256(_mm256_slli_epi32(w2, 3), m100));
                                const __m256i i6 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 16), mFF), _mm256_and_si256(_mm256_slli_epi32(w2, 2), m100));
                                const __m256i i7 = _mm256_or_si256(_mm256_srli_epi32(w1, 24), _mm256_and_si256(_mm256_slli_epi32(w2, 1), m100));
                                const __m256i v4 = _mm256_i32gather_epi32(g32, i4, 4);
                                const __m256i v5 = _mm256_i32gather_epi32(g32, i5, 4);
                                const __m256i v6 = _mm256_i32gather_epi32(g32, i6, 4);
                                const __m256i v7 = _mm256_i32gather_epi32(g32, i7, 4);
                                const __m256i s2 = compact::repLaneByteAVX2<3>(w2);
                                const __m256i s3 = compact::repLaneByteAVX2<0>(w3);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[4][sub]), compact::signGridIQ3SPlus16AVX2<0>(v4, s2));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[5][sub]), compact::signGridIQ3SPlus16AVX2<1>(v5, s2));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[6][sub]), compact::signGridIQ3SPlus16AVX2<0>(v6, s3));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[7][sub]), compact::signGridIQ3SPlus16AVX2<1>(v7, s3));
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
                                const __m256i i0 = _mm256_or_si256(_mm256_and_si256(w0, mFF), _mm256_and_si256(_mm256_slli_epi32(h1v, 8), m700));
                                const __m256i i1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 8), mFF), _mm256_and_si256(_mm256_slli_epi32(h1v, 5), m700));
                                const __m256i i2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 16), mFF), _mm256_and_si256(_mm256_slli_epi32(h1v, 2), m700));
                                const __m256i i3 = _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_and_si256(_mm256_srli_epi32(h1v, 1), m700));
                                const __m256i pk0 = _mm256_i32gather_epi32(g32, i0, 4);
                                const __m256i pk1 = _mm256_i32gather_epi32(g32, i1, 4);
                                const __m256i pk2 = _mm256_i32gather_epi32(g32, i2, 4);
                                const __m256i pk3 = _mm256_i32gather_epi32(g32, i3, 4);
                                auto store_q = [&]<int Q>(__m256i pk) noexcept {
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), _mm256_and_si256(pk, m03));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), _mm256_and_si256(_mm256_srli_epi16(pk, 4), m03));
                                };
                                store_q.template operator()<0>(pk0);
                                store_q.template operator()<1>(pk1);
                                store_q.template operator()<2>(pk2);
                                store_q.template operator()<3>(pk3);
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
                            const __m256i code_v = _mm256_and_si256(_mm256_srli_epi32(h1v, 12), _mm256_set1_epi32(15));
                            const __m256i c2p1 = _mm256_add_epi32(
                                _mm256_slli_epi32(_mm256_and_si256(code_v, _mm256_set1_epi32(7)), 1), _mm256_set1_epi32(1));
                            const __m256 dl = _mm256_mul_ps(d_sb, _mm256_cvtepi32_ps(c2p1));
                            const __m256 delta = _mm256_castsi256_ps(_mm256_xor_si256(
                                _mm256_set1_epi32(0x3e000000),
                                _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(code_v, 3), _mm256_set1_epi32(1)), 31)));
                            _mm256_store_ps(dst.scale[sub],
                                sb_nonneg ? compact::stagedAVX2<true>(dl) : compact::stagedAVX2<false>(dl));
                            _mm256_store_ps(dst.min[sub], compact::stagedAVX2<false>(_mm256_mul_ps(dl, delta)));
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
                            const __m256i code_v = std::bit_cast<__m256i>(
                                multi_scale::compactCode<11, Ops>(u, static_cast<int>(data_off), col));
                            const __m256i c2p1 = _mm256_add_epi32(
                                _mm256_slli_epi32(_mm256_and_si256(code_v, _mm256_set1_epi32(15)), 1), _mm256_set1_epi32(1));
                            _mm256_store_ps(dst.scale[sub], _mm256_mul_ps(d_sb, _mm256_cvtepi32_ps(c2p1)));
                        }
                    }
                }
                }
                out_base += sb_len;
                k_sb = next;
            }
        }
    }

    /** @brief Overlap cold-DRAM weight fetches for the next quarter/slice into L2 (`_MM_HINT_T1`) during ALU consume. */
    template <PanelCodebookKindAVX2 Kind>
    [[gnu::always_inline]] inline void prefetchSingleScaleQuarterL2AVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int qp,
        int kb_begin,
        int kb_end) noexcept
    {
        if (kb_begin >= kb_end)
            return;
        const size_t col_off = static_cast<size_t>(qp * 16) * 4u;
        if constexpr (Kind == PanelCodebookKindAVX2::IQ3_XXS ||
                      Kind == PanelCodebookKindAVX2::IQ2_XXS ||
                      Kind == PanelCodebookKindAVX2::IQ3_S ||
                      Kind == PanelCodebookKindAVX2::IQ1_S ||
                      Kind == PanelCodebookKindAVX2::Q5_K ||
                      Kind == PanelCodebookKindAVX2::Q4_K)
        {
            const auto geo = packed.geometry();
            const auto *root = packed.interleavedBase() + geo.rowBytes() * chunk;
            constexpr int CB =
                (Kind == PanelCodebookKindAVX2::Q4_K)    ? 5  :
                (Kind == PanelCodebookKindAVX2::Q5_K)    ? 7  :
                (Kind == PanelCodebookKindAVX2::IQ3_S)   ? 11 :
                (Kind == PanelCodebookKindAVX2::IQ3_XXS) ? 12 :
                (Kind == PanelCodebookKindAVX2::IQ2_XXS) ? 15 : 16;
            constexpr auto enc = (Kind == PanelCodebookKindAVX2::Q4_K)
                ? CPUNativeQuantisedEncoding::Q4KSuperblockCoded
                : CPUNativeQuantisedEncoding::CompactMultiScale;
            constexpr auto geom = preparedBlockGeometry(enc, (Kind == PanelCodebookKindAVX2::Q4_K || Kind == PanelCodebookKindAVX2::Q5_K), CB, 0);
            constexpr auto data_off = preparedDataStride(enc, CB);
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                if (qp == 0)
                    _mm_prefetch(reinterpret_cast<const char *>(root + geo.headerOffset(0, k_sb)), _MM_HINT_T1);
                const char *u = reinterpret_cast<const char *>(root + geo.blockOffset(0, k_sb));
                for (int kb = k_sb; kb < next; ++kb, u += geom.block_stride)
                {
                    _mm_prefetch(u + col_off, _MM_HINT_T1);
                    if constexpr (Kind == PanelCodebookKindAVX2::IQ1_S)
                    {
                        if ((qp & 1) == 0)
                            _mm_prefetch(u + 256u + (col_off >> 1), _MM_HINT_T1);
                    }
                    else if constexpr (Kind == PanelCodebookKindAVX2::IQ2_XXS)
                    {
                        _mm_prefetch(u + 256u + col_off, _MM_HINT_T1);
                    }
                    else if constexpr (Kind == PanelCodebookKindAVX2::IQ3_XXS)
                    {
                        _mm_prefetch(u + 256u + col_off, _MM_HINT_T1);
                        _mm_prefetch(u + 512u + col_off, _MM_HINT_T1);
                    }
                    else if constexpr (Kind == PanelCodebookKindAVX2::IQ3_S)
                    {
                        _mm_prefetch(u + 256u + col_off, _MM_HINT_T1);
                        _mm_prefetch(u + 512u + col_off, _MM_HINT_T1);
                        if (qp == 0)
                            _mm_prefetch(u + 768u, _MM_HINT_T1);
                    }
                    else // Q4_K / Q5_K
                    {
                        _mm_prefetch(u + 256u + col_off, _MM_HINT_T1);
                        _mm_prefetch(u + 512u + col_off, _MM_HINT_T1);
                        _mm_prefetch(u + 768u + col_off, _MM_HINT_T1);
                        if constexpr (Kind == PanelCodebookKindAVX2::Q5_K)
                        {
                            if (qp == 0)
                            {
                                _mm_prefetch(u + 1024u, _MM_HINT_T1);
                                _mm_prefetch(u + 1088u, _MM_HINT_T1);
                                _mm_prefetch(u + 1152u, _MM_HINT_T1);
                                _mm_prefetch(u + 1216u, _MM_HINT_T1);
                            }
                        }
                        if (qp == 0)
                            _mm_prefetch(u + data_off, _MM_HINT_T1);
                    }
                }
                k_sb = next;
            }
        }
    }

    /** @brief Prove all packed single-scale panel weights' scales (and optional mins) are finite and `< 65536.0f`. */
    template <bool HasMin>
    [[nodiscard]] inline bool areSinglePanelScalesSafeAVX2(
        const SingleScaleQuarterPanelBlockAVX2 *panel_q,
        int panel_len) noexcept
    {
        const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256i scale_lim = _mm256_set1_epi32(0x477FFFFF); // < 65536.0f
        __m256i max_sc = _mm256_setzero_si256();
        for (int bi = 0; bi < panel_len; ++bi)
        {
            max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].scale[0])), abs_mask));
            max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].scale[1])), abs_mask));
            if constexpr (HasMin)
            {
                max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].min[0])), abs_mask));
                max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].min[1])), abs_mask));
            }
        }
        return _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(max_sc, scale_lim))) == 0;
    }

    /** @brief Prove prepacked tile activation scales and live outputs in an `lr`-row (`1..4`) single-scale tile are finite and bounded. */
    template <bool HasMin>
    [[nodiscard]] inline bool areSingleTileInputsSafeAVX2(
        int panel_len,
        int lr,
        const float (*sa_tile)[4],
        const float (*sf_tile)[4],
        const float (*dst_buf)[kPanelChunkCols],
        int col_base,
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
                    if (sf_tile != nullptr && (std::bit_cast<uint32_t>(sf_tile[bi][r]) & 0x7FFFFFFFu) >= 0x47800000u)
                        return false;
                }
            }
        }
        if (check_out && !areQuarterDstRowsSafeAVX2(dst_buf, col_base, lr))
            return false;
        (void)sf_tile;
        return true;
    }

    /** @brief Zero-spill 4-row x 16-col AVX2 consumer for all Single-Scale codebooks (all unconditionally -128 safe). */
    template <CPUProjectionNumericalPolicy Policy, SingleDotModeAVX2 DotMode, int Center,
              bool HasMin, bool ExactMultiScaleFP, bool UseQ5Sum, bool SafeAdd, int R, bool FusedBpt = false>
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

            if constexpr (DotMode == SingleDotModeAVX2::U4_1wd || DotMode == SingleDotModeAVX2::U4_1wd_Half2)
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
            else if constexpr (DotMode == SingleDotModeAVX2::U5_2wd || DotMode == SingleDotModeAVX2::U5_2wd_Half2)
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
            else if constexpr (DotMode == SingleDotModeAVX2::U6_4wd || DotMode == SingleDotModeAVX2::U6_4wd_Half2)
            {
                // Halved IQ3_XXS [0..62] (+31 bias): 2*2*62*128 = 31,744 <= 32,767 (unconditionally -128 safe!).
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

            epilogueFenceAVX2();
            const __m256 s0 = _mm256_load_ps(blk.scale[0]);
            const __m256 s1 = _mm256_load_ps(blk.scale[1]);
            [[maybe_unused]] __m256 m0{}, m1{};
            if constexpr (HasMin && !ExactMultiScaleFP)
            {
                m0 = _mm256_load_ps(blk.min[0]);
                m1 = _mm256_load_ps(blk.min[1]);
            }
            constexpr bool kNeedOrderedAsm = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert) && !SafeAdd;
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
                if constexpr (DotMode == SingleDotModeAVX2::U4_1wd_Half2 ||
                              DotMode == SingleDotModeAVX2::U5_2wd_Half2 ||
                              DotMode == SingleDotModeAVX2::U6_4wd_Half2)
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
                        if constexpr (kNeedOrderedAsm)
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
                    if constexpr (kNeedOrderedAsm)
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
                        const __m256 d_t0 = _mm256_mul_ps(_mm256_mul_ps(va, s0), fdot0);
                        const __m256 m_t0 = _mm256_mul_ps(_mm256_mul_ps(va, m0), sum_f);
                        const __m256 d_t1 = _mm256_mul_ps(_mm256_mul_ps(va, s1), fdot1);
                        const __m256 m_t1 = _mm256_mul_ps(_mm256_mul_ps(va, m1), sum_f);
                        if constexpr (kNeedOrderedAsm)
                        {
                            _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, addOrderedAVX2(d_t0, m_t0)));
                            _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, addOrderedAVX2(d_t1, m_t1)));
                        }
                        else
                        {
                            _mm256_store_ps(fp_buf[r][0], _mm256_add_ps(prev0, _mm256_add_ps(d_t0, m_t0)));
                            _mm256_store_ps(fp_buf[r][1], _mm256_add_ps(prev1, _mm256_add_ps(d_t1, m_t1)));
                        }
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
                        const __m256 c0 = _mm256_mul_ps(_mm256_mul_ps(va, s0), fdot0);
                        const __m256 c1 = _mm256_mul_ps(_mm256_mul_ps(va, s1), fdot1);
                        if constexpr (kNeedOrderedAsm)
                        {
                            _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, c0));
                            _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, c1));
                        }
                        else
                        {
                            _mm256_store_ps(fp_buf[r][0], _mm256_add_ps(prev0, c0));
                            _mm256_store_ps(fp_buf[r][1], _mm256_add_ps(prev1, c1));
                        }
                    }
                    else
                    {
                        _mm256_store_ps(fp_buf[r][0], _mm256_fmadd_ps(fdot0, _mm256_mul_ps(va, s0), prev0));
                        _mm256_store_ps(fp_buf[r][1], _mm256_fmadd_ps(fdot1, _mm256_mul_ps(va, s1), prev1));
                    }
                }
            }
            epilogueFenceAVX2();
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
                            if constexpr (kNeedOrderedAsm)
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
                        if constexpr (SafeAdd)
                        {
                            o0 = _mm256_add_ps(o0, vzero);
                            o1 = _mm256_add_ps(o1, vzero);
                        }
                        else
                        {
                            o0 = addOrderedAVX2(o0, vzero);
                            o1 = addOrderedAVX2(o1, vzero);
                        }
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
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert && !SafeAdd)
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
        bool panel_safe,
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
        const bool check_dst = FusedBpt ? !is_first_group : (mode != PanelAccumModeAVX2::Write);
        auto run_tile = [&]<int R>(int r0) noexcept {
            bool safe = panel_safe;
            if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            {
                for (int r = 0; r < R && safe; ++r)
                {
                    const Q8_1Block *const ar = row_ptrs[r0 + r] + kb_begin;
                    const float *const sp = (scale_ptrs && scale_ptrs[r0 + r]) ? (scale_ptrs[r0 + r] + kb_begin) : nullptr;
                    for (int bi = 0; bi < panel_len; ++bi)
                    {
                        const float sa = sp ? sp[bi] : nativeQuantisedFP16ScaleToFP32(ar[bi].d);
                        if ((std::bit_cast<uint32_t>(sa) & 0x7FFFFFFFu) >= 0x47800000u)
                        {
                            safe = false;
                            break;
                        }
                    }
                }
                if (safe && check_dst)
                    safe = areQuarterDstRowsSafeAVX2(dst_buf + r0, col_base, R);
                if (__builtin_expect(safe, 1))
                {
                    consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, true, R, FusedBpt>(
                        panel_q, panel_len, row_ptrs + r0,
                        scale_ptrs ? (scale_ptrs + r0) : nullptr,
                        q5_sum_ptrs ? (q5_sum_ptrs + r0) : nullptr,
                        kb_begin, dst_buf + r0, col_base, mode, is_first_group, k_tile_bpt, append_zero_tail);
                }
                else
                {
                    consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, false, R, FusedBpt>(
                        panel_q, panel_len, row_ptrs + r0,
                        scale_ptrs ? (scale_ptrs + r0) : nullptr,
                        q5_sum_ptrs ? (q5_sum_ptrs + r0) : nullptr,
                        kb_begin, dst_buf + r0, col_base, mode, is_first_group, k_tile_bpt, append_zero_tail);
                }
            }
            else
            {
                (void)safe;
                (void)check_dst;
                consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, true, R, FusedBpt>(
                    panel_q, panel_len, row_ptrs + r0,
                    scale_ptrs ? (scale_ptrs + r0) : nullptr,
                    q5_sum_ptrs ? (q5_sum_ptrs + r0) : nullptr,
                    kb_begin, dst_buf + r0, col_base, mode, is_first_group, k_tile_bpt, append_zero_tail);
            }
        };

        int r = 0;
        for (; r + 4 <= strip_rows; r += 4)
        {
            if (r + 4 < strip_rows)
            {
                const int pf_lim = std::min(r + 8, strip_rows);
                for (int pr = r + 4; pr < pf_lim; ++pr)
                    _mm_prefetch(reinterpret_cast<const char *>(row_ptrs[pr] + kb_begin), _MM_HINT_T0);
            }
            run_tile.template operator()<4>(r);
        }
        const int rem = strip_rows - r;
        if (rem == 3) run_tile.template operator()<3>(r);
        else if (rem == 2) run_tile.template operator()<2>(r);
        else if (rem == 1) run_tile.template operator()<1>(r);
    }

    template <CPUProjectionNumericalPolicy Policy, SingleDotModeAVX2 DotMode, bool HasBias,
              bool HasMin, bool ExactMultiScaleFP, bool SafeAdd, int FixedR, bool FusedBpt = false>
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
        bool append_zero_tail = false,
        const uint16_t *bf_tile = nullptr,
        uint16_t u4_mask = 0) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(FixedR >= 1 && FixedR <= 4);
        if constexpr (DotMode != SingleDotModeAVX2::AdaptiveIQ3XXS)
        {
            (void)bf_tile;
            (void)u4_mask;
        }
        if constexpr (!FusedBpt)
        {
            (void)is_first_group;
            (void)k_tile_bpt;
            (void)append_zero_tail;
        }
        if constexpr (!HasBias)
            (void)b0_tile;
        const bool load_init = (!FusedBpt) && (mode == PanelAccumModeAVX2::Accumulate);
        constexpr bool kNeedOrderedAsm = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert) && !SafeAdd;
        alignas(32) float fp_buf[FixedR][2][8];
        alignas(32) float tot_buf[FusedBpt ? FixedR : 1][2][8];
        [[maybe_unused]] alignas(32) int32_t dtmp[FixedR][2][8];
#pragma GCC unroll 4
        for (int r = 0; r < FixedR; ++r)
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
            __m256i d0[FixedR], d1[FixedR];

            auto run_groups_i16 = [&]<int G0, int G1>(__m256i (&out0)[FixedR], __m256i (&out1)[FixedR])
                __attribute__((always_inline)) {
                __m256i s0[FixedR], s1[FixedR];
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[G0][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[G0][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][G0]);
                        s0[r] = _mm256_maddubs_epi16(w0, va);
                        s1[r] = _mm256_maddubs_epi16(w1, va);
                    }
                    pinAccPairsAVX2<FixedR>(s0, s1);
                }
#pragma GCC unroll 7
                for (int g = G0 + 1; g < G1; ++g)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g]);
                        s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                        s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                    }
                    if (g + 1 < G1)
                        pinAccPairsAVX2<FixedR>(s0, s1);
                }
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
                {
                    out0[r] = _mm256_madd_epi16(s0[r], ones);
                    out1[r] = _mm256_madd_epi16(s1[r], ones);
                }
            };

            auto run_u4 = [&]() __attribute__((always_inline)) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
                if constexpr (FixedR == 4)
                {
                    dotU4Oct4x16AVX2(blk.q[0][0], &a_tile[bi][0][0], ones, d0, d1);
                    return;
                }
#endif
                run_groups_i16.template operator()<0, 8>(d0, d1);
            };
            auto run_u5 = [&]() __attribute__((always_inline)) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
                if constexpr (FixedR == 4)
                {
                    dotU5Full4x16AVX2(blk.q[0][0], &a_tile[bi][0][0], ones, dtmp, d0, d1);
                    return;
                }
#endif
                run_groups_i16.template operator()<0, 4>(d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][0]), d0[r]);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][1]), d1[r]);
                }
                epilogueFenceAVX2();
                run_groups_i16.template operator()<4, 8>(d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
                {
                    d0[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0])), d0[r]);
                    d1[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1])), d1[r]);
                }
            };
            auto run_u6 = [&]() __attribute__((always_inline)) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
                if constexpr (FixedR == 4)
                {
                    dotU6Full4x16AVX2(blk.q[0][0], &a_tile[bi][0][0], ones, dtmp, d0, d1);
                    return;
                }
#endif
                run_groups_i16.template operator()<0, 2>(d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][0]), d0[r]);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][1]), d1[r]);
                }
                epilogueFenceAVX2();
                run_groups_i16.template operator()<2, 4>(d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][0]),
                        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0])), d0[r]));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][1]),
                        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1])), d1[r]));
                }
                epilogueFenceAVX2();
                run_groups_i16.template operator()<4, 6>(d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][0]),
                        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0])), d0[r]));
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][1]),
                        _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1])), d1[r]));
                }
                epilogueFenceAVX2();
                run_groups_i16.template operator()<6, 8>(d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
                {
                    d0[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0])), d0[r]);
                    d1[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1])), d1[r]);
                }
            };

            if constexpr (DotMode == SingleDotModeAVX2::U4_1wd || DotMode == SingleDotModeAVX2::U4_1wd_Half2)
            {
                run_u4();
            }
            else if constexpr (DotMode == SingleDotModeAVX2::U5_2wd || DotMode == SingleDotModeAVX2::U5_2wd_Half2)
            {
                run_u5();
            }
            else if constexpr (DotMode == SingleDotModeAVX2::U6_4wd || DotMode == SingleDotModeAVX2::U6_4wd_Half2)
            {
                run_u6();
            }
            else if constexpr (DotMode == SingleDotModeAVX2::AdaptiveIQ3XXS)
            {
                const uint16_t bf = bf_tile[bi];
                if (u4_mask && (bf & u4_mask))
                    run_u4();
                else if (__builtin_expect((bf & kPrepackFlagIQ3XXSU5) != 0, 1))
                    run_u5();
                else
                {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
                    if constexpr (FixedR == 4)
                    {
                        dotU6FullCold4x16AVX2(blk.q[0][0], &a_tile[bi][0][0], dtmp);
#pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r)
                        {
                            d0[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0]));
                            d1[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1]));
                        }
                    }
                    else
#endif
                    {
                        run_u6();
                    }
                }
            }
            else // U7_8wd
            {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
                if constexpr (FixedR == 4)
                {
                    dotU7_4x16AVX2<8>(blk.q[0][0], &a_tile[bi][0][0], ones, d0, d1);
                }
                else
#endif
                {
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[0][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[0][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(a_tile[bi][r][0]);
                            d0[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones);
                            d1[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones);
                        }
                        pinAccPairsAVX2<FixedR>(d0, d1);
                    }
#pragma GCC unroll 7
                    for (int g = 1; g < 8; ++g)
                    {
                        const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                        const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g]);
                            d0[r] = _mm256_add_epi32(d0[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones));
                            d1[r] = _mm256_add_epi32(d1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones));
                        }
                        if (g + 1 < 8)
                            pinAccPairsAVX2<FixedR>(d0, d1);
                    }
                }
            }

            epilogueFenceAVX2();
            const __m256 s0 = _mm256_load_ps(blk.scale[0]);
            const __m256 s1 = _mm256_load_ps(blk.scale[1]);
            [[maybe_unused]] __m256 m0{}, m1{};
            if constexpr (HasMin && !ExactMultiScaleFP)
            {
                m0 = _mm256_load_ps(blk.min[0]);
                m1 = _mm256_load_ps(blk.min[1]);
            }
#pragma GCC unroll 4
            for (int r = 0; r < FixedR; ++r)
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
                if constexpr (DotMode == SingleDotModeAVX2::U4_1wd_Half2 ||
                              DotMode == SingleDotModeAVX2::U5_2wd_Half2 ||
                              DotMode == SingleDotModeAVX2::U6_4wd_Half2 ||
                              DotMode == SingleDotModeAVX2::AdaptiveIQ3XXS)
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
                        if constexpr (kNeedOrderedAsm)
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
                    if constexpr (kNeedOrderedAsm)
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
                        const __m256 d_t0 = _mm256_mul_ps(_mm256_mul_ps(va, s0), fdot0);
                        const __m256 m_t0 = _mm256_mul_ps(_mm256_mul_ps(va, m0), sum_f);
                        const __m256 d_t1 = _mm256_mul_ps(_mm256_mul_ps(va, s1), fdot1);
                        const __m256 m_t1 = _mm256_mul_ps(_mm256_mul_ps(va, m1), sum_f);
                        if constexpr (kNeedOrderedAsm)
                        {
                            _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, addOrderedAVX2(d_t0, m_t0)));
                            _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, addOrderedAVX2(d_t1, m_t1)));
                        }
                        else
                        {
                            _mm256_store_ps(fp_buf[r][0], _mm256_add_ps(prev0, _mm256_add_ps(d_t0, m_t0)));
                            _mm256_store_ps(fp_buf[r][1], _mm256_add_ps(prev1, _mm256_add_ps(d_t1, m_t1)));
                        }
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
                        const __m256 c0 = _mm256_mul_ps(_mm256_mul_ps(va, s0), fdot0);
                        const __m256 c1 = _mm256_mul_ps(_mm256_mul_ps(va, s1), fdot1);
                        if constexpr (kNeedOrderedAsm)
                        {
                            _mm256_store_ps(fp_buf[r][0], addOrderedAVX2(prev0, c0));
                            _mm256_store_ps(fp_buf[r][1], addOrderedAVX2(prev1, c1));
                        }
                        else
                        {
                            _mm256_store_ps(fp_buf[r][0], _mm256_add_ps(prev0, c0));
                            _mm256_store_ps(fp_buf[r][1], _mm256_add_ps(prev1, c1));
                        }
                    }
                    else
                    {
                        _mm256_store_ps(fp_buf[r][0], _mm256_fmadd_ps(fdot0, _mm256_mul_ps(va, s0), prev0));
                        _mm256_store_ps(fp_buf[r][1], _mm256_fmadd_ps(fdot1, _mm256_mul_ps(va, s1), prev1));
                    }
                }
            }
            epilogueFenceAVX2();
            if constexpr (FusedBpt)
            {
                ++in_tile;
                if (in_tile == k_tile_bpt || bi + 1 == panel_len)
                {
                    const __m256 vzero = _mm256_setzero_ps();
                    if (!tot_init)
                    {
#pragma GCC unroll 4
                        for (int r = 0; r < FixedR; ++r)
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
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m256 p0 = _mm256_load_ps(tot_buf[r][0]);
                            const __m256 p1 = _mm256_load_ps(tot_buf[r][1]);
                            const __m256 c0 = _mm256_load_ps(fp_buf[r][0]);
                            const __m256 c1 = _mm256_load_ps(fp_buf[r][1]);
                            if constexpr (kNeedOrderedAsm)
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
            for (int r = 0; r < FixedR; ++r)
            {
                __m256 o0 = _mm256_load_ps(tot_buf[r][0]);
                __m256 o1 = _mm256_load_ps(tot_buf[r][1]);
                if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    if (append_zero_tail)
                    {
                        if constexpr (SafeAdd)
                        {
                            o0 = _mm256_add_ps(o0, vzero);
                            o1 = _mm256_add_ps(o1, vzero);
                        }
                        else
                        {
                            o0 = addOrderedAVX2(o0, vzero);
                            o1 = addOrderedAVX2(o1, vzero);
                        }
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
            for (int r = 0; r < FixedR; ++r)
            {
                const __m256 prev0 = _mm256_loadu_ps(dst_buf[r] + col_base + 0);
                const __m256 prev1 = _mm256_loadu_ps(dst_buf[r] + col_base + 8);
                const __m256 cur0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 cur1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (kNeedOrderedAsm)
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
            for (int r = 0; r < FixedR; ++r)
            {
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_load_ps(fp_buf[r][0]));
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_load_ps(fp_buf[r][1]));
            }
        }
    }

    inline constexpr int kMaxBandTilesAVX2 = 128;

    template <PanelCodebookKindAVX2 Kind, bool HasMin>
    [[gnu::always_inline]] inline void planSingleScaleSliceAVX2(
        const PrepackedAVX2InputView *prepacked_a,
        int r0,
        int rn,
        int rn_tiles,
        int kb_begin,
        int len,
        bool ordered,
        uint8_t *tile_mode,
        uint8_t *tile_in_safe) noexcept
    {
        constexpr bool kHasDynamicMode =
            (Kind == PanelCodebookKindAVX2::Q5_K ||
             Kind == PanelCodebookKindAVX2::Q5_0 ||
             Kind == PanelCodebookKindAVX2::Q5_1 ||
             Kind == PanelCodebookKindAVX2::MXFP4 ||
             Kind == PanelCodebookKindAVX2::IQ3_S ||
             Kind == PanelCodebookKindAVX2::IQ3_XXS ||
             Kind == PanelCodebookKindAVX2::IQ2_XXS);
        if (!kHasDynamicMode && !ordered)
            return;

        const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
        const int base_gt = (r0 / 4) + prepacked_a->row_tile_offset;
        const uint16_t *const bf_base = prepacked_a->blk_flags;
        constexpr uint16_t kReqSafe = kPrepackFlagSaSafe | (HasMin ? kPrepackFlagSfSafe : 0u);

        for (int t = 0; t < rn_tiles; ++t)
        {
            const size_t blk_off = static_cast<size_t>(base_gt + t) * pk_stride + static_cast<size_t>(kb_begin);
            const uint16_t *const bf_t = bf_base ? (bf_base + blk_off) : nullptr;
            const uint16_t all_f = bf_t ? andBlockFlagsAVX2(bf_t, len) : 0u;

            if (ordered)
            {
                if (__builtin_expect(bf_t != nullptr, 1))
                {
                    tile_in_safe[t] = ((all_f & kReqSafe) == kReqSafe) ? 1u : 0u;
                }
                else
                {
                    const int lr = std::min(4, rn - t * 4);
                    const auto *sa_t = reinterpret_cast<const float (*)[4]>(prepacked_a->sa + blk_off * 4u);
                    const auto *sf_t = HasMin
                        ? reinterpret_cast<const float (*)[4]>(prepacked_a->sf + blk_off * 4u)
                        : nullptr;
                    tile_in_safe[t] = areSingleTileInputsSafeAVX2<HasMin>(
                        len, lr, sa_t, sf_t, nullptr, 0, /*check_out=*/false) ? 1u : 0u;
                }
            }

            if constexpr (Kind == PanelCodebookKindAVX2::Q5_K ||
                          Kind == PanelCodebookKindAVX2::Q5_0 ||
                          Kind == PanelCodebookKindAVX2::Q5_1 ||
                          Kind == PanelCodebookKindAVX2::MXFP4 ||
                          Kind == PanelCodebookKindAVX2::IQ3_S)
            {
                constexpr uint16_t kBit = (Kind == PanelCodebookKindAVX2::MXFP4)
                    ? kPrepackFlagMXFP4U4 : kPrepackFlagQ5U4;
                tile_mode[t] = ((all_f & kBit) != 0) ? 0u : 1u;
            }
            else if constexpr (Kind == PanelCodebookKindAVX2::IQ3_XXS)
            {
                if ((all_f & kPrepackFlagIQ3XXSU4) != 0)
                    tile_mode[t] = 0u;
                else if (bf_t && len >= 4 && countBlockFlagAVX2(bf_t, len, kPrepackFlagIQ3XXSU4) >= len / 4)
                    tile_mode[t] = 4u;
                else if (__builtin_expect((all_f & kPrepackFlagIQ3XXSU5) != 0, 1))
                    tile_mode[t] = 1u;
                else if (bf_t && len >= 4 && countBlockFlagAVX2(bf_t, len, kPrepackFlagIQ3XXSU5) >= len / 2)
                    tile_mode[t] = 5u;
                else
                    tile_mode[t] = 2u;
            }
            else if constexpr (Kind == PanelCodebookKindAVX2::IQ2_XXS)
            {
                if ((all_f & kPrepackFlagIQ2Full) != 0)
                    tile_mode[t] = 0u;
                else if ((all_f & kPrepackFlagIQ2U4) != 0)
                    tile_mode[t] = 1u;
                else if (__builtin_expect((all_f & kPrepackFlagIQ2U6) != 0, 1))
                    tile_mode[t] = 2u;
                else
                    tile_mode[t] = 3u;
            }
        }
    }

    template <PanelCodebookKindAVX2 Kind, CPUProjectionNumericalPolicy Policy, SingleDotModeAVX2 DotMode,
              int Center, bool HasMin, bool ExactMultiScaleFP, bool SafeAdd, int FixedR, bool FusedBpt>
    [[gnu::always_inline]] inline void invokeSingleScaleTileByModeAVX2(
        uint8_t mode_code,
        const SingleScaleQuarterPanelBlockAVX2 *panel_q,
        int len,
        const int32_t (*a_t)[4][8],
        const float (*sa_t)[4],
        const int32_t (*b0_t)[4],
        const float (*ssa_t)[4],
        const float (*sf_t)[4],
        float (*dst_tile)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        bool is_first,
        int k_tile_bpt,
        bool append_z,
        const uint16_t *bf_t) noexcept
    {
        constexpr CPUProjectionNumericalPolicy EffPolicy =
            (ExactMultiScaleFP && SafeAdd && !FusedBpt)
                ? CPUProjectionNumericalPolicy::BackendNative
                : Policy;
        if constexpr (Kind == PanelCodebookKindAVX2::Q5_K ||
                      Kind == PanelCodebookKindAVX2::Q5_0 ||
                      Kind == PanelCodebookKindAVX2::Q5_1 ||
                      Kind == PanelCodebookKindAVX2::MXFP4 ||
                      Kind == PanelCodebookKindAVX2::IQ3_S)
        {
            if (__builtin_expect(mode_code == 0u, 1))
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::U4_1wd, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
            else
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::U5_2wd, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
        }
        else if constexpr (Kind == PanelCodebookKindAVX2::IQ3_XXS)
        {
            if (mode_code == 4u)
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::AdaptiveIQ3XXS, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, kPrepackFlagIQ3XXSU4);
            }
            else if (mode_code == 1u)
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::U5_2wd_Half2, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
            else if (mode_code == 0u)
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::U4_1wd_Half2, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
            else if (mode_code == 5u)
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::AdaptiveIQ3XXS, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
            else
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::U6_4wd_Half2, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
        }
        else if constexpr (Kind == PanelCodebookKindAVX2::IQ2_XXS)
        {
            if (mode_code == 2u)
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::U6_4wd, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
            else if (mode_code == 1u)
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::U5_2wd, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
            else if (mode_code == 0u)
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::U4_1wd, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
            else
            {
                consumeSingleScaleQuarterTilePrepackedAVX2<
                    EffPolicy, SingleDotModeAVX2::U7_8wd, (Center != 0),
                    HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
        }
        else
        {
            (void)mode_code;
            consumeSingleScaleQuarterTilePrepackedAVX2<
                EffPolicy, DotMode, (Center != 0),
                HasMin, ExactMultiScaleFP, SafeAdd, FixedR, FusedBpt>(
                panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
        }
    }

    template <PanelCodebookKindAVX2 Kind, SingleDotModeAVX2 DotMode,
              int Center, bool HasMin, bool ExactMultiScaleFP, int FixedR, bool FusedBpt>
    LLAMINAR_AVX2_PANEL_COLD_NOINLINE void consumeSingleScaleTileUnsafeAVX2(
        uint8_t mode_code,
        const SingleScaleQuarterPanelBlockAVX2 *panel_q,
        int len,
        const int32_t (*a_t)[4][8],
        const float (*sa_t)[4],
        const int32_t (*b0_t)[4],
        const float (*ssa_t)[4],
        const float (*sf_t)[4],
        float (*dst_tile)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        bool is_first,
        int k_tile_bpt,
        bool append_z,
        const uint16_t *bf_t) noexcept
    {
        invokeSingleScaleTileByModeAVX2<
            Kind, CPUProjectionNumericalPolicy::GPUAlignedExpert, DotMode,
            Center, HasMin, ExactMultiScaleFP, false, FixedR, FusedBpt>(
            mode_code, panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
            dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
    }

    template <PanelCodebookKindAVX2 Kind, CPUProjectionNumericalPolicy Policy, SingleDotModeAVX2 DotMode,
              int Center, bool HasMin, bool ExactMultiScaleFP, bool FusedBpt>
    [[gnu::always_inline]] inline void dispatchSingleScaleQuarterTilesPrepackedAVX2(
        const SingleScaleQuarterPanelBlockAVX2 *panel_q,
        const PrepackedAVX2InputView *prepacked_a,
        int r0,
        int rn,
        int kb_begin,
        int len,
        int col_base,
        bool panel_safe,
        bool allow_inductive_dst,
        const uint8_t *tile_mode,
        const uint8_t *tile_in_safe,
        uint8_t *qp_dst_safe,
        float (*dst)[kPanelChunkCols],
        PanelAccumModeAVX2 mode,
        bool is_first,
        int k_tile_bpt,
        bool append_z) noexcept
    {
        constexpr bool kOrdered = (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        constexpr bool kNeedSsa = HasMin && !ExactMultiScaleFP && !kOrdered;
        constexpr bool kNeedSf = HasMin && (ExactMultiScaleFP || kOrdered);
        constexpr bool kHasDynamicMode =
            (Kind == PanelCodebookKindAVX2::Q5_K ||
             Kind == PanelCodebookKindAVX2::Q5_0 ||
             Kind == PanelCodebookKindAVX2::Q5_1 ||
             Kind == PanelCodebookKindAVX2::MXFP4 ||
             Kind == PanelCodebookKindAVX2::IQ3_S ||
             Kind == PanelCodebookKindAVX2::IQ3_XXS ||
             Kind == PanelCodebookKindAVX2::IQ2_XXS);
        const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
        const int base_gt = (r0 / 4) + prepacked_a->row_tile_offset;
        const bool check_out = FusedBpt ? !is_first : (mode != PanelAccumModeAVX2::Write);
        const bool can_induct = allow_inductive_dst && (mode != PanelAccumModeAVX2::FoldOrdered);
        const int full_tiles = rn >> 2;
        const int rem_rows = rn & 3;
        if constexpr (!kHasDynamicMode)
            (void)tile_mode;

        for (int t = 0; t < full_tiles; ++t)
        {
            const size_t blk_off = static_cast<size_t>(base_gt + t) * pk_stride + static_cast<size_t>(kb_begin);
            const auto *a_t = reinterpret_cast<const int32_t (*)[4][8]>(prepacked_a->a_q8 + blk_off * 32u);
            const auto *sa_t = reinterpret_cast<const float (*)[4]>(prepacked_a->sa + blk_off * 4u);
            const auto *b0_t = (Center != 0)
                ? reinterpret_cast<const int32_t (*)[4]>(prepacked_a->bias0 + blk_off * 4u) : nullptr;
            const auto *ssa_t = kNeedSsa
                ? reinterpret_cast<const float (*)[4]>(prepacked_a->ssa + blk_off * 4u) : nullptr;
            const auto *sf_t = kNeedSf
                ? reinterpret_cast<const float (*)[4]>(prepacked_a->sf + blk_off * 4u) : nullptr;
            const uint16_t *bf_t = prepacked_a->blk_flags ? (prepacked_a->blk_flags + blk_off) : nullptr;
            const uint8_t m = kHasDynamicMode ? tile_mode[t] : 0u;
            float (*dst_tile)[kPanelChunkCols] = dst + t * 4;

            if constexpr (kOrdered)
            {
                bool tile_safe = panel_safe && (tile_in_safe[t] != 0u);
                if (!check_out)
                {
                    qp_dst_safe[t] = (can_induct && tile_safe) ? 1u : 0u;
                }
                else
                {
                    if (tile_safe && (!can_induct || qp_dst_safe[t] == 0u))
                        tile_safe = areQuarterDstRowsSafeAVX2(dst_tile, col_base, 4);
                    if (!tile_safe || !can_induct)
                        qp_dst_safe[t] = 0u;
                }
                if (__builtin_expect(tile_safe, 1))
                {
                    invokeSingleScaleTileByModeAVX2<
                        Kind, Policy, DotMode, Center, HasMin, ExactMultiScaleFP, true, 4, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                        dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                }
                else
                {
                    consumeSingleScaleTileUnsafeAVX2<
                        Kind, DotMode, Center, HasMin, ExactMultiScaleFP, 4, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                        dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                }
            }
            else
            {
                (void)panel_safe;
                (void)allow_inductive_dst;
                (void)tile_in_safe;
                (void)qp_dst_safe;
                (void)check_out;
                (void)can_induct;
                invokeSingleScaleTileByModeAVX2<
                    Kind, Policy, DotMode, Center, HasMin, ExactMultiScaleFP, true, 4, FusedBpt>(
                    m, panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
            }
        }

        if (rem_rows > 0)
        {
            const int t = full_tiles;
            const size_t blk_off = static_cast<size_t>(base_gt + t) * pk_stride + static_cast<size_t>(kb_begin);
            const auto *a_t = reinterpret_cast<const int32_t (*)[4][8]>(prepacked_a->a_q8 + blk_off * 32u);
            const auto *sa_t = reinterpret_cast<const float (*)[4]>(prepacked_a->sa + blk_off * 4u);
            const auto *b0_t = (Center != 0)
                ? reinterpret_cast<const int32_t (*)[4]>(prepacked_a->bias0 + blk_off * 4u) : nullptr;
            const auto *ssa_t = kNeedSsa
                ? reinterpret_cast<const float (*)[4]>(prepacked_a->ssa + blk_off * 4u) : nullptr;
            const auto *sf_t = kNeedSf
                ? reinterpret_cast<const float (*)[4]>(prepacked_a->sf + blk_off * 4u) : nullptr;
            const uint16_t *bf_t = prepacked_a->blk_flags ? (prepacked_a->blk_flags + blk_off) : nullptr;
            const uint8_t m = kHasDynamicMode ? tile_mode[t] : 0u;
            float (*dst_tile)[kPanelChunkCols] = dst + t * 4;

            bool tile_safe = true;
            if constexpr (kOrdered)
            {
                tile_safe = panel_safe && (tile_in_safe[t] != 0u);
                if (!check_out)
                {
                    qp_dst_safe[t] = (can_induct && tile_safe) ? 1u : 0u;
                }
                else
                {
                    if (tile_safe && (!can_induct || qp_dst_safe[t] == 0u))
                        tile_safe = areQuarterDstRowsSafeAVX2(dst_tile, col_base, rem_rows);
                    if (!tile_safe || !can_induct)
                        qp_dst_safe[t] = 0u;
                }
            }

            if (__builtin_expect(tile_safe, 1))
            {
                if (rem_rows == 3)
                    invokeSingleScaleTileByModeAVX2<Kind, Policy, DotMode, Center, HasMin, ExactMultiScaleFP, true, 3, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t, dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                else if (rem_rows == 2)
                    invokeSingleScaleTileByModeAVX2<Kind, Policy, DotMode, Center, HasMin, ExactMultiScaleFP, true, 2, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t, dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                else
                    invokeSingleScaleTileByModeAVX2<Kind, Policy, DotMode, Center, HasMin, ExactMultiScaleFP, true, 1, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t, dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
            }
            else if constexpr (kOrdered)
            {
                if (rem_rows == 3)
                    consumeSingleScaleTileUnsafeAVX2<Kind, DotMode, Center, HasMin, ExactMultiScaleFP, 3, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t, dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                else if (rem_rows == 2)
                    consumeSingleScaleTileUnsafeAVX2<Kind, DotMode, Center, HasMin, ExactMultiScaleFP, 2, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t, dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                else
                    consumeSingleScaleTileUnsafeAVX2<Kind, DotMode, Center, HasMin, ExactMultiScaleFP, 1, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, ssa_t, sf_t, dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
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
            (Kind == PanelCodebookKindAVX2::IQ3_XXS) ? 31 :
            (Kind == PanelCodebookKindAVX2::IQ2_XXS) ? 43 : 0;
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
        const bool enable_l2_pf = (eff_l2 >= size_t{512u * 1024u});
        const size_t per_row_slice_bytes = static_cast<size_t>(slice_depth) * 40u + static_cast<size_t>(kPanelChunkCols) * sizeof(float);
        const int slice_l2_band = (static_cast<int>((eff_l2 / 2u) / per_row_slice_bytes) / 4) * 4;
        const int outer_band = (std::clamp(slice_l2_band, std::max(8, plan.outer_band_rows), kMaxBandTilesAVX2 * 4) / 4) * 4;
        const int pf_blocks = plan.prefetch_blocks;
        const int active_qps = std::clamp((cols_in_chunk + 15) / 16, 1, 4);
        const int active_cols = active_qps * 16;
        const bool allow_inductive_dst = (k_blocks <= 16384);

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
        uint8_t tile_mode[kMaxBandTilesAVX2];
        uint8_t tile_in_safe[kMaxBandTilesAVX2];
        uint8_t dst_safe[4][kMaxBandTilesAVX2];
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

            if (can_fuse_small_bpt)
            {
                const int fused_kb_end = std::min(k_blocks, kb_range_start + parts * bpt);
                const int active_parts = (fused_kb_end - kb_range_start + bpt - 1) / bpt;
                const bool has_empty_tail = (active_parts < parts);
                const int group_blocks = std::max(bpt, (slice_depth / bpt) * bpt);
                for (int kb = kb_range_start; kb < fused_kb_end; kb += group_blocks)
                {
                    const int end = std::min(kb + group_blocks, fused_kb_end);
                    const int len = end - kb;
                    const bool is_first = (kb == kb_range_start);
                    const bool append_z = has_empty_tail && (end >= fused_kb_end);
                    if (use_prepacked)
                    {
                        planSingleScaleSliceAVX2<Kind, HasMin>(
                            prepacked_a, r0, rn, rn_tiles, kb, len, ordered, tile_mode, tile_in_safe);
                    }
                    for (int qp = 0; qp < active_qps; ++qp)
                    {
                        packSingleScaleQuarterAVX2<Kind>(packed, chunk, qp, kb, end, pf_blocks, use_gather, panel_q);
                        if (enable_l2_pf)
                        {
                            if (qp + 1 < active_qps)
                                prefetchSingleScaleQuarterL2AVX2<Kind>(packed, chunk, qp + 1, kb, end);
                            else if (end < fused_kb_end)
                                prefetchSingleScaleQuarterL2AVX2<Kind>(packed, chunk, 0, end, std::min(end + group_blocks, fused_kb_end));
                        }
                        const bool panel_safe = !ordered || areSinglePanelScalesSafeAVX2<HasMin>(panel_q, len);
                        if (use_prepacked)
                        {
                            if (ordered)
                            {
                                dispatchSingleScaleQuarterTilesPrepackedAVX2<
                                    Kind, CPUProjectionNumericalPolicy::GPUAlignedExpert, DotMode,
                                    Center, HasMin, ExactMultiScaleFP, true>(
                                    panel_q, prepacked_a, r0, rn, kb, len, qp * 16,
                                    panel_safe, allow_inductive_dst, tile_mode, tile_in_safe, dst_safe[qp],
                                    dst_band, PanelAccumModeAVX2::Write, is_first, bpt, append_z);
                            }
                            else
                            {
                                dispatchSingleScaleQuarterTilesPrepackedAVX2<
                                    Kind, CPUProjectionNumericalPolicy::BackendNative, DotMode,
                                    Center, HasMin, ExactMultiScaleFP, true>(
                                    panel_q, prepacked_a, r0, rn, kb, len, qp * 16,
                                    panel_safe, false, tile_mode, tile_in_safe, dst_safe[qp],
                                    dst_band, PanelAccumModeAVX2::Write, is_first, bpt, append_z);
                            }
                        }
                        else if (ordered)
                        {
                            consumeSingleScaleQuarterRowsAVX2<
                                CPUProjectionNumericalPolicy::GPUAlignedExpert, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, true>(
                                panel_q, len, panel_safe, r_ptrs, s_ptrs, q5_ptrs, rn, kb, dst_band, qp * 16,
                                PanelAccumModeAVX2::Write, is_first, bpt, append_z);
                        }
                        else
                        {
                            consumeSingleScaleQuarterRowsAVX2<
                                CPUProjectionNumericalPolicy::BackendNative, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, true>(
                                panel_q, len, panel_safe, r_ptrs, s_ptrs, q5_ptrs, rn, kb, dst_band, qp * 16,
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
                auto run_span = [&](float (*dst)[kPanelChunkCols], bool direct_fold) __attribute__((always_inline)) {
                    for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                    {
                        const int end = std::min(kb + slice_depth, kb_end);
                        const int len = end - kb;
                        const PanelAccumModeAVX2 mode = direct_fold
                            ? PanelAccumModeAVX2::FoldOrdered
                            : ((kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                        if (use_prepacked)
                        {
                            planSingleScaleSliceAVX2<Kind, HasMin>(
                                prepacked_a, r0, rn, rn_tiles, kb, len, ordered, tile_mode, tile_in_safe);
                        }
                        for (int qp = 0; qp < active_qps; ++qp)
                        {
                            packSingleScaleQuarterAVX2<Kind>(packed, chunk, qp, kb, end, pf_blocks, use_gather, panel_q);
                            if (enable_l2_pf)
                            {
                                if (qp + 1 < active_qps)
                                    prefetchSingleScaleQuarterL2AVX2<Kind>(packed, chunk, qp + 1, kb, end);
                                else if (end < kb_end)
                                    prefetchSingleScaleQuarterL2AVX2<Kind>(packed, chunk, 0, end, std::min(end + slice_depth, kb_end));
                            }
                            const bool panel_safe = !ordered || areSinglePanelScalesSafeAVX2<HasMin>(panel_q, len);
                            if (use_prepacked)
                            {
                                if (ordered)
                                {
                                    dispatchSingleScaleQuarterTilesPrepackedAVX2<
                                        Kind, CPUProjectionNumericalPolicy::GPUAlignedExpert, DotMode,
                                        Center, HasMin, ExactMultiScaleFP, false>(
                                        panel_q, prepacked_a, r0, rn, kb, len, qp * 16,
                                        panel_safe, allow_inductive_dst, tile_mode, tile_in_safe, dst_safe[qp],
                                        dst, mode, true, 0, false);
                                }
                                else
                                {
                                    dispatchSingleScaleQuarterTilesPrepackedAVX2<
                                        Kind, CPUProjectionNumericalPolicy::BackendNative, DotMode,
                                        Center, HasMin, ExactMultiScaleFP, false>(
                                        panel_q, prepacked_a, r0, rn, kb, len, qp * 16,
                                        panel_safe, false, tile_mode, tile_in_safe, dst_safe[qp],
                                        dst, mode, true, 0, false);
                                }
                            }
                            else if (ordered)
                            {
                                consumeSingleScaleQuarterRowsAVX2<
                                    CPUProjectionNumericalPolicy::GPUAlignedExpert, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                                    panel_q, len, panel_safe, r_ptrs, s_ptrs, q5_ptrs, rn, kb, dst, qp * 16, mode);
                            }
                            else
                            {
                                consumeSingleScaleQuarterRowsAVX2<
                                    CPUProjectionNumericalPolicy::BackendNative, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                                    panel_q, len, panel_safe, r_ptrs, s_ptrs, q5_ptrs, rn, kb, dst, qp * 16, mode);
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
        U4_2wd,           ///< Unsigned [0..7]: 4 groups/half in INT16 (2 vpmaddwd/blk)
        U6_4wd,           ///< 2+2 groups/half in INT16 (4 vpmaddwd/blk; Q6_K uncond. -128 safe, IQ2_S/XS when max_pair<=381)
        AdaptiveIQ2_U4U6, ///< Per-half adaptive U4_2wd / U6_4wd when all blocks in slice satisfy U6 (0 U7 bloat)
        AdaptiveIQ2,      ///< Per-half adaptive U4_2wd / U6_4wd / U7_8wd via precomputed blk_flags
        U7_8wd,           ///< Unsigned [0..86] (+43 bias, IQ2_S/IQ2_XS): direct INT32 (0 vpabsb/vpsignb, 128 p0/p1 ops)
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

    template <PanelCodebookKindAVX2 Kind, bool UseGather, typename PanelBlock>
    LLAMINAR_AVX2_PANEL_COLD_NOINLINE void packIQDualScaleSuperblockColdAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const uint8_t *root,
        const uint8_t *u_sb,
        int k_sb,
        int next,
        int sb_len,
        int kb_end,
        int col0,
        int prefetch_blocks,
        const __m256 (&d_sb_qtr)[2],
        const bool (&sb_nonneg)[2],
        PanelBlock *dst_sb) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        using Ops = multi_scale::SIMD<8>;
        namespace compact = multi_scale::avx2_compact;
        constexpr int CB = (Kind == PanelCodebookKindAVX2::IQ2_S) ? 13 : 14;
        constexpr auto enc = CPUNativeQuantisedEncoding::CompactMultiScale;
        constexpr auto geom = preparedBlockGeometry(enc, /*affine=*/false, CB, 0);
        constexpr auto data_off = preparedDataStride(enc, CB);
        const auto geo = packed.geometry();
        const __m256i ones16 = _mm256_set1_epi16(1);
        const uint32_t *const table32 = (CB == 13)
            ? multi_scale::kIQ2SPack32.data()
            : multi_scale::kIQ2XSPack32.data();
        const __m256i iq2_lut = _mm256_broadcastsi128_si256(
            _mm_setr_epi8(8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
        const auto *u = u_sb;
        for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
        {
            const int pf_kb = k_sb + bi + prefetch_blocks;
            if (pf_kb < kb_end)
            {
                const char *const pf = reinterpret_cast<const char *>(root + geo.blockOffset(0, pf_kb));
                _mm_prefetch(pf + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                _mm_prefetch(pf + 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                _mm_prefetch(pf + 512u, _MM_HINT_T0);
                if constexpr (CB == 13)
                    _mm_prefetch(pf + 576u, _MM_HINT_T0);
                if (pf_kb == next)
                    _mm_prefetch(reinterpret_cast<const char *>(root + geo.headerOffset(0, next)), _MM_HINT_T0);
            }
            auto &dst = dst_sb[bi];
            for (int sub = 0; sub < 2; ++sub)
            {
                const int col = col0 + sub * 8;
                const uint8_t *const p0 = u + 0 * 256 + col * 4;
                const uint8_t *const p1 = u + 1 * 256 + col * 4;
                const __m256i w1_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                const __m256i w2_raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    reinterpret_cast<const __m128i *>(u + 512 + col)));
                const __m256i w12_raw = _mm256_or_si256(
                    _mm256_and_si256(w1_raw, _mm256_set1_epi32(static_cast<int>(0xFFFFFF00u))), w2_raw);
                if constexpr (CB == 14)
                {
                    const __m256i m15 = _mm256_set1_epi32(15);
                    const __m256 half_ps = _mm256_set1_ps(0.5f);
                    const __m256i lc_i = compact::extractBit7CodeAVX2(w12_raw, 0x04020108, ones16);
                    const __m256i hc_i = _mm256_and_si256(_mm256_srli_epi32(w1_raw, 4), m15);
                    const __m256 p0v = _mm256_mul_ps(d_sb_qtr[sub], _mm256_add_ps(half_ps, _mm256_cvtepi32_ps(lc_i)));
                    const __m256 p1v = _mm256_mul_ps(d_sb_qtr[sub], _mm256_add_ps(half_ps, _mm256_cvtepi32_ps(hc_i)));
                    _mm256_store_ps(dst.scale_low[sub],
                        sb_nonneg[sub] ? compact::stagedAVX2<true>(p0v) : compact::stagedAVX2<false>(p0v));
                    _mm256_store_ps(dst.scale_high[sub],
                        sb_nonneg[sub] ? compact::stagedAVX2<true>(p1v) : compact::stagedAVX2<false>(p1v));
                }
                else
                {
                    const auto code = multi_scale::compactCode<13, Ops>(u, static_cast<int>(data_off), col);
                    const __m256i code_v = std::bit_cast<__m256i>(code);
                    const __m256i m15 = _mm256_set1_epi32(15);
                    const __m256 half_ps = _mm256_set1_ps(0.5f);
                    const __m256 lc = _mm256_cvtepi32_ps(_mm256_and_si256(code_v, m15));
                    const __m256 hc = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(code_v, 4), m15));
                    _mm256_store_ps(dst.scale_low[sub], _mm256_mul_ps(d_sb_qtr[sub], _mm256_add_ps(lc, half_ps)));
                    _mm256_store_ps(dst.scale_high[sub], _mm256_mul_ps(d_sb_qtr[sub], _mm256_add_ps(hc, half_ps)));
                }
                __m256i w12 = (CB == 14) ? compact::restoreSignParityAVX2(w12_raw) : w12_raw;
                if constexpr (UseGather)
                {
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                    const __m256i mFF = _mm256_set1_epi32(0xFF);
                    const __m256i mHi = _mm256_set1_epi32((CB == 13) ? 0x300 : 0x100);
                    const int *const g32 = reinterpret_cast<const int *>(table32);
                    constexpr int sh0 = 8;
                    constexpr int sh1 = (CB == 13) ? 6 : 7;
                    constexpr int sh2 = (CB == 13) ? 4 : 6;
                    constexpr int sh3 = (CB == 13) ? 2 : 5;
#if defined(__GNUC__) || defined(__clang__)
                    asm volatile("" : "+x"(w12));
#endif
                    auto store_q = [&]<int Q>(__m256i pk) noexcept {
                        const __m256i lo = _mm256_shuffle_epi8(iq2_lut, pk);
                        const __m256i hi = _mm256_shuffle_epi8(iq2_lut, _mm256_srli_epi16(pk, 4));
                        const __m256i signs = compact::repLaneByteAVX2<(5 + Q) % 4>(w12);
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), signGridPlus43AVX2<0>(lo, signs));
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), signGridPlus43AVX2<1>(hi, signs));
                    };
                    {
                        const __m256i i0 = _mm256_or_si256(_mm256_and_si256(w0, mFF), _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh0), mHi));
                        const __m256i i1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 8), mFF), _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh1), mHi));
                        const __m256i pk0 = _mm256_i32gather_epi32(g32, i0, 4);
                        const __m256i pk1 = _mm256_i32gather_epi32(g32, i1, 4);
                        store_q.template operator()<0>(pk0);
                        store_q.template operator()<1>(pk1);
                    }
                    {
                        const __m256i i2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 16), mFF), _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh2), mHi));
                        const __m256i i3 = _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh3), mHi));
                        const __m256i pk2 = _mm256_i32gather_epi32(g32, i2, 4);
                        const __m256i pk3 = _mm256_i32gather_epi32(g32, i3, 4);
                        store_q.template operator()<2>(pk2);
                        store_q.template operator()<3>(pk3);
                    }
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
                        const __m256i lo = _mm256_shuffle_epi8(iq2_lut, pk);
                        const __m256i hi = _mm256_shuffle_epi8(iq2_lut, _mm256_srli_epi16(pk, 4));
                        const __m256i signs = compact::repLaneByteAVX2<(5 + Q) % 4>(w12);
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), signGridPlus43AVX2<0>(lo, signs));
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), signGridPlus43AVX2<1>(hi, signs));
                    };
                    dec_q.template operator()<0>();
                    dec_q.template operator()<1>();
                    dec_q.template operator()<2>();
                    dec_q.template operator()<3>();
                }
            }
        }
    }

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
                    const int pf_kb = first + bi + prefetch_blocks;
                    if (pf_kb < kb_end)
                    {
                        const char *const pf = reinterpret_cast<const char *>(data + geometry.blockOffset(0, pf_kb));
                        for (int g = 0; g < 4; ++g)
                            _mm_prefetch(pf + static_cast<size_t>(g) * 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                        _mm_prefetch(pf + 1024u + static_cast<size_t>(qp) * 16u, _MM_HINT_T0);
                        _mm_prefetch(pf + 1536u + static_cast<size_t>(col0) * 2u, _MM_HINT_T0);
                        if (pf_kb == last)
                            _mm_prefetch(reinterpret_cast<const char *>(data + geometry.headerOffset(0, last)), _MM_HINT_T0);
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
            [[maybe_unused]] const __m256i ones16 = _mm256_set1_epi16(1);

            int out_base = 0;
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                const int sb_len = next - k_sb;
                const auto *u_sb = root + geo.blockOffset(0, k_sb);
                const auto *hdr = root + geo.headerOffset(0, k_sb);

                if constexpr (Kind == PanelCodebookKindAVX2::IQ2_S ||
                              Kind == PanelCodebookKindAVX2::IQ2_XS)
                {
                    __m256 d_sb_qtr[2];
                    bool sb_nonneg[2];
                    for (int sub = 0; sub < 2; ++sub)
                    {
                        const int col = col0 + sub * 8;
                        const auto header = L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, col);
                        const __m256 d_sb = std::bit_cast<__m256>(L::half(header));
                        sb_nonneg[sub] = (_mm256_movemask_ps(d_sb) == 0);
                        d_sb_qtr[sub] = _mm256_mul_ps(d_sb, _mm256_set1_ps(0.25f));
                    }
                    const uint32_t *const table32 = (CB == 13)
                        ? multi_scale::kIQ2SPack32.data()
                        : multi_scale::kIQ2XSPack32.data();
                    const __m256i iq2_lut = _mm256_broadcastsi128_si256(
                        _mm_setr_epi8(8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
                    if (__builtin_expect(use_gather && sb_nonneg[0] && sb_nonneg[1], 1))
                    {
                        const int pf_init = std::min(sb_len, std::max(0, prefetch_blocks));
                        for (int pbi = 0; pbi < pf_init; ++pbi)
                        {
                            const char *const pf = reinterpret_cast<const char *>(u_sb + static_cast<size_t>(pbi) * geom.block_stride);
                            _mm_prefetch(pf + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            _mm_prefetch(pf + 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            _mm_prefetch(pf + 512u, _MM_HINT_T0);
                            if constexpr (CB == 13)
                                _mm_prefetch(pf + 576u, _MM_HINT_T0);
                        }
                        const auto *u = u_sb;
                        for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                        {
                            const int pf_kb = k_sb + bi + prefetch_blocks;
                            if (pf_kb < kb_end)
                            {
                                const char *const pf = reinterpret_cast<const char *>(root + geo.blockOffset(0, pf_kb));
                                _mm_prefetch(pf + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                                _mm_prefetch(pf + 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                                _mm_prefetch(pf + 512u, _MM_HINT_T0);
                                if constexpr (CB == 13)
                                    _mm_prefetch(pf + 576u, _MM_HINT_T0);
                                if (pf_kb == next)
                                    _mm_prefetch(reinterpret_cast<const char *>(root + geo.headerOffset(0, next)), _MM_HINT_T0);
                            }
                            auto &dst = panel_q[out_base + bi];
                            for (int sub = 0; sub < 2; ++sub)
                            {
                                const int col = col0 + sub * 8;
                                const uint8_t *const p0 = u + 0 * 256 + col * 4;
                                const uint8_t *const p1 = u + 1 * 256 + col * 4;
                                const __m256i w1_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                                const __m256i w2_raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                                    reinterpret_cast<const __m128i *>(u + 512 + col)));
                                const __m256i w12_raw = _mm256_or_si256(
                                    _mm256_and_si256(w1_raw, _mm256_set1_epi32(static_cast<int>(0xFFFFFF00u))), w2_raw);
                                if constexpr (CB == 14)
                                {
                                    const __m256i m15 = _mm256_set1_epi32(15);
                                    const __m256 half_ps = _mm256_set1_ps(0.5f);
                                    const __m256i lc_i = compact::extractBit7CodeAVX2(w12_raw, 0x04020108, ones16);
                                    const __m256i hc_i = _mm256_and_si256(_mm256_srli_epi32(w1_raw, 4), m15);
                                    const __m256 p0v = _mm256_mul_ps(d_sb_qtr[sub], _mm256_add_ps(half_ps, _mm256_cvtepi32_ps(lc_i)));
                                    const __m256 p1v = _mm256_mul_ps(d_sb_qtr[sub], _mm256_add_ps(half_ps, _mm256_cvtepi32_ps(hc_i)));
                                    _mm256_store_ps(dst.scale_low[sub], compact::stagedAVX2<true>(p0v));
                                    _mm256_store_ps(dst.scale_high[sub], compact::stagedAVX2<true>(p1v));
                                }
                                else
                                {
                                    const auto code = multi_scale::compactCode<13, Ops>(u, static_cast<int>(data_off), col);
                                    const __m256i code_v = std::bit_cast<__m256i>(code);
                                    const __m256i m15 = _mm256_set1_epi32(15);
                                    const __m256 half_ps = _mm256_set1_ps(0.5f);
                                    const __m256 lc = _mm256_cvtepi32_ps(_mm256_and_si256(code_v, m15));
                                    const __m256 hc = _mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srli_epi32(code_v, 4), m15));
                                    _mm256_store_ps(dst.scale_low[sub], _mm256_mul_ps(d_sb_qtr[sub], _mm256_add_ps(lc, half_ps)));
                                    _mm256_store_ps(dst.scale_high[sub], _mm256_mul_ps(d_sb_qtr[sub], _mm256_add_ps(hc, half_ps)));
                                }
                                // Unsigned +43 biased {0,18,35,51,68,86} (U_max=86, exact INT16 bound 381).
                                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                                const __m256i mFF = _mm256_set1_epi32(0xFF);
                                const __m256i mHi = _mm256_set1_epi32((CB == 13) ? 0x300 : 0x100);
                                const int *const g32 = reinterpret_cast<const int *>(table32);
                                constexpr int sh0 = 8;
                                constexpr int sh1 = (CB == 13) ? 6 : 7;
                                constexpr int sh2 = (CB == 13) ? 4 : 6;
                                constexpr int sh3 = (CB == 13) ? 2 : 5;
                                __m256i w12 = (CB == 14) ? compact::restoreSignParityAVX2(w12_raw) : w12_raw;
#if defined(__GNUC__) || defined(__clang__)
                                asm volatile("" : "+x"(w12));
#endif
                                auto store_q = [&]<int Q>(__m256i pk) noexcept {
                                    const __m256i lo = _mm256_shuffle_epi8(iq2_lut, pk);
                                    const __m256i hi = _mm256_shuffle_epi8(iq2_lut, _mm256_srli_epi16(pk, 4));
                                    const __m256i signs = compact::repLaneByteAVX2<(5 + Q) % 4>(w12);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), signGridPlus43AVX2<0>(lo, signs));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), signGridPlus43AVX2<1>(hi, signs));
                                };
                                // 2+2 gather pairs keep live YMMs <= 13 (zero stack spills) while saturating gather ports.
                                {
                                    const __m256i i0 = _mm256_or_si256(_mm256_and_si256(w0, mFF), _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh0), mHi));
                                    const __m256i i1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 8), mFF), _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh1), mHi));
                                    const __m256i pk0 = _mm256_i32gather_epi32(g32, i0, 4);
                                    const __m256i pk1 = _mm256_i32gather_epi32(g32, i1, 4);
                                    store_q.template operator()<0>(pk0);
                                    store_q.template operator()<1>(pk1);
                                }
                                {
                                    const __m256i i2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 16), mFF), _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh2), mHi));
                                    const __m256i i3 = _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh3), mHi));
                                    const __m256i pk2 = _mm256_i32gather_epi32(g32, i2, 4);
                                    const __m256i pk3 = _mm256_i32gather_epi32(g32, i3, 4);
                                    store_q.template operator()<2>(pk2);
                                    store_q.template operator()<3>(pk3);
                                }
                            }
                        }
                    }
                    else if (use_gather)
                    {
                        packIQDualScaleSuperblockColdAVX2<Kind, true>(
                            packed, root, u_sb, k_sb, next, sb_len, kb_end, col0, prefetch_blocks,
                            d_sb_qtr, sb_nonneg, panel_q + out_base);
                    }
                    else
                    {
                        packIQDualScaleSuperblockColdAVX2<Kind, false>(
                            packed, root, u_sb, k_sb, next, sb_len, kb_end, col0, prefetch_blocks,
                            d_sb_qtr, sb_nonneg, panel_q + out_base);
                    }
                }
                else
                {
                for (int sub = 0; sub < 2; ++sub)
                {
                    const int col = col0 + sub * 8;
                    const auto header = L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, col);
                    const auto *u = u_sb;
                    for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                    {
                        const int pf_kb = k_sb + bi + prefetch_blocks;
                        if (sub == 0 && pf_kb < kb_end)
                        {
                            const char *const pf = reinterpret_cast<const char *>(root + geo.blockOffset(0, pf_kb));
                            _mm_prefetch(pf + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 256u)
                                _mm_prefetch(pf + 256u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if constexpr (geom.block_stride > 512u)
                                _mm_prefetch(pf + 512u + static_cast<size_t>(col0) * 4u, _MM_HINT_T0);
                            if (pf_kb == next)
                                _mm_prefetch(reinterpret_cast<const char *>(root + geo.headerOffset(0, next)), _MM_HINT_T0);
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
                                const __m256i i0 = _mm256_or_si256(_mm256_and_si256(w0, mFF), _mm256_and_si256(_mm256_slli_epi32(h1v, 8), m700));
                                const __m256i i1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 8), mFF), _mm256_and_si256(_mm256_slli_epi32(h1v, 4), m700));
                                const __m256i i2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 16), mFF), _mm256_and_si256(h1v, m700));
                                const __m256i i3 = _mm256_or_si256(_mm256_srli_epi32(w0, 24), _mm256_and_si256(_mm256_srli_epi32(h1v, 4), m700));
                                const __m256i pk0 = _mm256_i32gather_epi32(g32, i0, 4);
                                const __m256i pk1 = _mm256_i32gather_epi32(g32, i1, 4);
                                const __m256i pk2 = _mm256_i32gather_epi32(g32, i2, 4);
                                const __m256i pk3 = _mm256_i32gather_epi32(g32, i3, 4);
                                auto store_q = [&]<int Q>(__m256i pk) noexcept {
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), _mm256_and_si256(pk, m03));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), _mm256_and_si256(_mm256_srli_epi16(pk, 4), m03));
                                };
                                store_q.template operator()<0>(pk0);
                                store_q.template operator()<1>(pk1);
                                store_q.template operator()<2>(pk2);
                                store_q.template operator()<3>(pk3);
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

                        const auto code = multi_scale::compactCode<CB, Ops>(u, static_cast<int>(data_off), col);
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

    /** @brief Overlap cold-DRAM weight fetches for the next dual-scale quarter/slice into L2 (`_MM_HINT_T1`) during ALU consume. */
    template <PanelCodebookKindAVX2 Kind>
    [[gnu::always_inline]] inline void prefetchDualScaleQuarterL2AVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int qp,
        int kb_begin,
        int kb_end) noexcept
    {
        if (kb_begin >= kb_end)
            return;
        const size_t col_off = static_cast<size_t>(qp * 16) * 4u;
        if constexpr (Kind == PanelCodebookKindAVX2::Q6_K)
        {
            const auto geometry = packed.geometry();
            const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
            for (int first = kb_begin; first < kb_end;)
            {
                const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                if (qp == 0)
                    _mm_prefetch(reinterpret_cast<const char *>(data + geometry.headerOffset(0, first)), _MM_HINT_T1);
                const char *unit = reinterpret_cast<const char *>(data + geometry.blockOffset(0, first));
                for (int kb = first; kb < last; ++kb, unit += geometry.block_stride)
                {
                    _mm_prefetch(unit + col_off, _MM_HINT_T1);
                    _mm_prefetch(unit + 256u + col_off, _MM_HINT_T1);
                    _mm_prefetch(unit + 512u + col_off, _MM_HINT_T1);
                    _mm_prefetch(unit + 768u + col_off, _MM_HINT_T1);
                    if (qp == 0)
                    {
                        for (int g = 0; g < 8; ++g)
                            _mm_prefetch(unit + 1024u + static_cast<size_t>(g) * 64u, _MM_HINT_T1);
                    }
                    if ((qp & 1) == 0)
                        _mm_prefetch(unit + 1536u + (col_off >> 1), _MM_HINT_T1);
                }
                first = last;
            }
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
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                if (qp == 0)
                    _mm_prefetch(reinterpret_cast<const char *>(root + geo.headerOffset(0, k_sb)), _MM_HINT_T1);
                const char *u = reinterpret_cast<const char *>(root + geo.blockOffset(0, k_sb));
                for (int kb = k_sb; kb < next; ++kb, u += geom.block_stride)
                {
                    _mm_prefetch(u + col_off, _MM_HINT_T1);
                    if constexpr (Kind == PanelCodebookKindAVX2::IQ1_M)
                    {
                        if ((qp & 1) == 0)
                            _mm_prefetch(u + 256u + (col_off >> 1), _MM_HINT_T1);
                    }
                    else if constexpr (Kind == PanelCodebookKindAVX2::IQ2_XS)
                    {
                        _mm_prefetch(u + 256u + col_off, _MM_HINT_T1);
                        if (qp == 0)
                            _mm_prefetch(u + 512u, _MM_HINT_T1);
                    }
                    else if constexpr (Kind == PanelCodebookKindAVX2::IQ2_S)
                    {
                        _mm_prefetch(u + 256u + col_off, _MM_HINT_T1);
                        if (qp == 0)
                        {
                            _mm_prefetch(u + 512u, _MM_HINT_T1);
                            _mm_prefetch(u + 576u, _MM_HINT_T1);
                        }
                    }
                    else if constexpr (Kind == PanelCodebookKindAVX2::Q2_K)
                    {
                        _mm_prefetch(u + 256u + col_off, _MM_HINT_T1);
                        if (qp == 0)
                            _mm_prefetch(u + data_off, _MM_HINT_T1);
                    }
                    else // Q3_K
                    {
                        _mm_prefetch(u + 256u + col_off, _MM_HINT_T1);
                        _mm_prefetch(u + 512u + col_off, _MM_HINT_T1);
                        if (qp == 0)
                            _mm_prefetch(u + data_off, _MM_HINT_T1);
                    }
                }
                k_sb = next;
            }
        }
    }

    /** @brief Prove all packed dual-scale panel weights' scales (and Q2_K emins) are finite and `< 65536.0f`. */
    template <DualScaleExtraKindAVX2 ExtraKind, typename PanelBlock>
    [[nodiscard]] inline bool areDualPanelScalesSafeAVX2(
        const PanelBlock *panel_q,
        int panel_len) noexcept
    {
        const __m256i abs_mask = _mm256_set1_epi32(0x7FFFFFFF);
        const __m256i scale_lim = _mm256_set1_epi32(0x477FFFFF); // < 65536.0f
        __m256i max_sc = _mm256_setzero_si256();
        for (int bi = 0; bi < panel_len; ++bi)
        {
            max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].scale_low[0])), abs_mask));
            max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].scale_low[1])), abs_mask));
            max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].scale_high[0])), abs_mask));
            max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].scale_high[1])), abs_mask));
            if constexpr (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
            {
                max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].extra0[0])), abs_mask));
                max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].extra0[1])), abs_mask));
                max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].extra1[0])), abs_mask));
                max_sc = _mm256_max_epi32(max_sc, _mm256_and_si256(_mm256_load_si256(reinterpret_cast<const __m256i *>(panel_q[bi].extra1[1])), abs_mask));
            }
        }
        return _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpgt_epi32(max_sc, scale_lim))) == 0;
    }

    /** @brief Prove prepacked tile activation scales, extra factors, and live outputs in an `lr`-row (`1..4`) dual-scale tile are finite and bounded. */
    template <DualScaleExtraKindAVX2 ExtraKind>
    [[nodiscard]] inline bool areDualTileInputsSafeAVX2(
        int panel_len,
        int lr,
        const float (*sa_tile)[4],
        const float (*f0_tile)[4],
        const float (*f1_tile)[4],
        const std::array<float, 4> (*qf_tile)[4],
        const float (*dst_buf)[kPanelChunkCols],
        int col_base,
        bool check_out) noexcept
    {
        for (int bi = 0; bi < panel_len; ++bi)
        {
            for (int r = 0; r < lr; ++r)
            {
                if ((std::bit_cast<uint32_t>(sa_tile[bi][r]) & 0x7FFFFFFFu) >= 0x47800000u)
                    return false;
                if constexpr (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
                {
                    if ((std::bit_cast<uint32_t>(f0_tile[bi][r]) & 0x7FFFFFFFu) >= 0x47800000u ||
                        (std::bit_cast<uint32_t>(f1_tile[bi][r]) & 0x7FFFFFFFu) >= 0x47800000u)
                        return false;
                }
                else if constexpr (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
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
        if (check_out && !areQuarterDstRowsSafeAVX2(dst_buf, col_base, lr))
            return false;
        (void)f0_tile;
        (void)f1_tile;
        (void)qf_tile;
        return true;
    }

    /** @brief Zero-spill 4-row x 16-col AVX2 consumer for all 6 Dual-Scale codebooks (all unconditionally -128 safe!). */
    template <bool Ordered, DualDotModeAVX2 DotMode, int Center, DualScaleExtraKindAVX2 ExtraKind,
              bool SafeAdd, int R, bool FusedBpt = false, typename PanelBlock>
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
                        constexpr bool kNeedOrderedAsm = Ordered && !SafeAdd;
                        _mm256_store_ps(fp_buf[r][sub],
                            kNeedOrderedAsm ? addOrderedAVX2(prev, contrib) : _mm256_add_ps(prev, contrib));
                    };
                    finish_sub(0, dh0[r]);
                    finish_sub(1, dh1[r]);
                }
            }
            epilogueFenceAVX2();
            if constexpr (FusedBpt)
            {
                ++in_tile;
                if (in_tile == k_tile_bpt || bi + 1 == panel_len)
                {
                    const __m256 vzero = _mm256_setzero_ps();
                    constexpr bool kNeedOrderedAsm = Ordered && !SafeAdd;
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
                            if constexpr (kNeedOrderedAsm)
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
                if constexpr (Ordered)
                {
                    if (append_zero_tail)
                    {
                        if constexpr (SafeAdd)
                        {
                            o0 = _mm256_add_ps(o0, vzero);
                            o1 = _mm256_add_ps(o1, vzero);
                        }
                        else
                        {
                            o0 = addOrderedAVX2(o0, vzero);
                            o1 = addOrderedAVX2(o1, vzero);
                        }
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
                if constexpr (Ordered && !SafeAdd)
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

    template <bool Ordered, DualDotModeAVX2 DotMode, int Center, DualScaleExtraKindAVX2 ExtraKind,
              bool FusedBpt = false, typename PanelBlock>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeDualScaleQuarterRowsAVX2(
        const PanelBlock *panel_q,
        int panel_len,
        bool panel_safe,
        const Q8_1Block *const *row_ptrs,
        const int16_t *const *low_sum_ptrs,
        const float *const *scale_ptrs,
        const std::array<int16_t, 4> *const *qsums_ptrs,
        int strip_rows,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        bool is_first_group = true,
        int k_tile_bpt = 0,
        bool append_zero_tail = false) noexcept
    {
        const bool check_dst = FusedBpt ? !is_first_group : (mode != PanelAccumModeAVX2::Write);
        auto run_tile = [&]<int R>(int r0) noexcept {
            bool safe = panel_safe;
            if constexpr (Ordered)
            {
                for (int r = 0; r < R && safe; ++r)
                {
                    const Q8_1Block *const ar = row_ptrs[r0 + r] + kb_begin;
                    const float *const sp = (scale_ptrs && scale_ptrs[r0 + r]) ? (scale_ptrs[r0 + r] + kb_begin) : nullptr;
                    for (int bi = 0; bi < panel_len; ++bi)
                    {
                        const float sa = sp ? sp[bi] : nativeQuantisedFP16ScaleToFP32(ar[bi].d);
                        if ((std::bit_cast<uint32_t>(sa) & 0x7FFFFFFFu) >= 0x47800000u)
                        {
                            safe = false;
                            break;
                        }
                    }
                }
                if (safe && check_dst)
                    safe = areQuarterDstRowsSafeAVX2(dst_buf + r0, col_base, R);
                if (__builtin_expect(safe, 1))
                {
                    consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, true, R, FusedBpt>(
                        panel_q, panel_len, row_ptrs + r0,
                        low_sum_ptrs ? (low_sum_ptrs + r0) : nullptr,
                        scale_ptrs ? (scale_ptrs + r0) : nullptr,
                        qsums_ptrs ? (qsums_ptrs + r0) : nullptr,
                        kb_begin, dst_buf + r0, col_base, mode, is_first_group, k_tile_bpt, append_zero_tail);
                }
                else
                {
                    consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, false, R, FusedBpt>(
                        panel_q, panel_len, row_ptrs + r0,
                        low_sum_ptrs ? (low_sum_ptrs + r0) : nullptr,
                        scale_ptrs ? (scale_ptrs + r0) : nullptr,
                        qsums_ptrs ? (qsums_ptrs + r0) : nullptr,
                        kb_begin, dst_buf + r0, col_base, mode, is_first_group, k_tile_bpt, append_zero_tail);
                }
            }
            else
            {
                (void)safe;
                (void)check_dst;
                consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, true, R, FusedBpt>(
                    panel_q, panel_len, row_ptrs + r0,
                    low_sum_ptrs ? (low_sum_ptrs + r0) : nullptr,
                    scale_ptrs ? (scale_ptrs + r0) : nullptr,
                    qsums_ptrs ? (qsums_ptrs + r0) : nullptr,
                    kb_begin, dst_buf + r0, col_base, mode, is_first_group, k_tile_bpt, append_zero_tail);
            }
        };

        int r = 0;
        for (; r + 4 <= strip_rows; r += 4)
        {
            if (r + 4 < strip_rows)
            {
                const int pf_lim = std::min(r + 8, strip_rows);
                for (int pr = r + 4; pr < pf_lim; ++pr)
                    _mm_prefetch(reinterpret_cast<const char *>(row_ptrs[pr] + kb_begin), _MM_HINT_T0);
            }
            run_tile.template operator()<4>(r);
        }
        const int rem = strip_rows - r;
        if (rem == 3) run_tile.template operator()<3>(r);
        else if (rem == 2) run_tile.template operator()<2>(r);
        else if (rem == 1) run_tile.template operator()<1>(r);
    }

    template <bool Ordered, DualDotModeAVX2 DotMode, bool HasBias, DualScaleExtraKindAVX2 ExtraKind,
              bool SafeAdd, int FixedR, bool FusedBpt = false, typename PanelBlock>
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
        PanelAccumModeAVX2 mode,
        bool is_first_group = true,
        int k_tile_bpt = 0,
        bool append_zero_tail = false,
        const uint16_t *bf_tile = nullptr,
        uint16_t u4_mask = 0) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(FixedR >= 1 && FixedR <= 4);
        static_assert((kPrepackFlagIQ2U4Lo << 1) == kPrepackFlagIQ2U4Hi &&
                      (kPrepackFlagQ6KU4Lo << 1) == kPrepackFlagQ6KU4Hi);
        if constexpr (DotMode != DualDotModeAVX2::AdaptiveIQ2 &&
                      DotMode != DualDotModeAVX2::AdaptiveIQ2_U4U6)
        {
            (void)bf_tile;
            (void)u4_mask;
        }
        if constexpr (!FusedBpt)
        {
            (void)is_first_group;
            (void)k_tile_bpt;
            (void)append_zero_tail;
        }
        constexpr bool kQ2K = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin);
        constexpr bool kIQ1M = (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns);
        constexpr bool kNeedOrderedAsm = Ordered && !SafeAdd;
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

        const bool load_init = (!FusedBpt) && (mode == PanelAccumModeAVX2::Accumulate);
        alignas(32) float fp_buf[FixedR][2][8];
        alignas(32) float tot_buf[FusedBpt ? FixedR : 1][2][8];
        alignas(32) float lt_buf[FixedR][2][8];
        [[maybe_unused]] alignas(32) int32_t dtmp[FixedR][2][8];
#pragma GCC unroll 4
        for (int r = 0; r < FixedR; ++r)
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

            auto run_groups_i16 = [&]<int G0, int G1>(__m256i (&out0)[FixedR], __m256i (&out1)[FixedR])
                __attribute__((always_inline)) {
                __m256i s0[FixedR], s1[FixedR];
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[G0][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[G0][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][G0]);
                        s0[r] = _mm256_maddubs_epi16(w0, va);
                        s1[r] = _mm256_maddubs_epi16(w1, va);
                    }
                    pinAccPairsAVX2<FixedR>(s0, s1);
                }
#pragma GCC unroll 3
                for (int g = G0 + 1; g < G1; ++g)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g]);
                        s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                        s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                    }
                    if (g + 1 < G1)
                        pinAccPairsAVX2<FixedR>(s0, s1);
                }
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
                {
                    out0[r] = _mm256_madd_epi16(s0[r], ones);
                    out1[r] = _mm256_madd_epi16(s1[r], ones);
                }
            };

            auto run_u4_half = [&]<int GBegin>(__m256i (&d0)[FixedR], __m256i (&d1)[FixedR])
                __attribute__((always_inline)) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
                if constexpr (FixedR == 4)
                {
                    dotU4Quad4x16AVX2(blk.q[GBegin][0], &a_tile[bi][0][GBegin], ones, d0, d1);
                    return;
                }
#endif
                run_groups_i16.template operator()<GBegin, GBegin + 4>(d0, d1);
            };

            auto run_u6_half = [&]<int GBegin>(__m256i (&d0)[FixedR], __m256i (&d1)[FixedR])
                __attribute__((always_inline)) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
                if constexpr (FixedR == 4)
                {
                    dotU6Half4x16AVX2(blk.q[GBegin][0], &a_tile[bi][0][GBegin], ones, dtmp, d0, d1);
                    return;
                }
#endif
                run_groups_i16.template operator()<GBegin, GBegin + 2>(d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][0]), d0[r]);
                    _mm256_store_si256(reinterpret_cast<__m256i *>(dtmp[r][1]), d1[r]);
                }
                epilogueFenceAVX2();
                run_groups_i16.template operator()<GBegin + 2, GBegin + 4>(d0, d1);
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
                {
                    d0[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0])), d0[r]);
                    d1[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1])), d1[r]);
                }
            };

            auto run_u7_half = [&]<int GBegin>(__m256i (&d0)[FixedR], __m256i (&d1)[FixedR])
                __attribute__((always_inline)) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
                if constexpr (FixedR == 4)
                {
                    dotU7_4x16AVX2<4>(blk.q[GBegin][0], &a_tile[bi][0][GBegin], ones, d0, d1);
                    return;
                }
#endif
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[GBegin][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[GBegin][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][GBegin]);
                        d0[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones);
                        d1[r] = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones);
                    }
                    pinAccPairsAVX2<FixedR>(d0, d1);
                }
#pragma GCC unroll 3
                for (int g = GBegin + 1; g < GBegin + 4; ++g)
                {
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
#pragma GCC unroll 4
                    for (int r = 0; r < FixedR; ++r)
                    {
                        const __m256i va = _mm256_set1_epi32(a_tile[bi][r][g]);
                        d0[r] = _mm256_add_epi32(d0[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones));
                        d1[r] = _mm256_add_epi32(d1[r], _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones));
                    }
                    if (g + 1 < GBegin + 4)
                        pinAccPairsAVX2<FixedR>(d0, d1);
                }
            };

            auto store_low = [&](const __m256i (&d0)[FixedR], const __m256i (&d1)[FixedR])
                __attribute__((always_inline)) {
                epilogueFenceAVX2();
                const __m256 sl0 = _mm256_load_ps(blk.scale_low[0]);
                const __m256 sl1 = _mm256_load_ps(blk.scale_low[1]);
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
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
                epilogueFenceAVX2();
            };

            __m256i d0[FixedR], d1[FixedR];
            if constexpr (DotMode == DualDotModeAVX2::U4_2wd)
            {
                run_u4_half.template operator()<0>(d0, d1);
                store_low(d0, d1);
                run_u4_half.template operator()<4>(d0, d1);
            }
            else if constexpr (DotMode == DualDotModeAVX2::U6_4wd)
            {
                run_u6_half.template operator()<0>(d0, d1);
                store_low(d0, d1);
                run_u6_half.template operator()<4>(d0, d1);
            }
            else if constexpr (DotMode == DualDotModeAVX2::AdaptiveIQ2_U4U6)
            {
                const uint16_t bf = bf_tile[bi];
                const uint16_t hi_mask = static_cast<uint16_t>(u4_mask << 1);
                if ((bf & u4_mask) != 0)
                    run_u4_half.template operator()<0>(d0, d1);
                else
                    run_u6_half.template operator()<0>(d0, d1);
                store_low(d0, d1);
                if ((bf & hi_mask) != 0)
                    run_u4_half.template operator()<4>(d0, d1);
                else
                    run_u6_half.template operator()<4>(d0, d1);
            }
            else if constexpr (DotMode == DualDotModeAVX2::AdaptiveIQ2)
            {
                const uint16_t bf = bf_tile[bi];
                const uint16_t hi_mask = static_cast<uint16_t>(u4_mask << 1);
                if (u4_mask && (bf & u4_mask))
                    run_u4_half.template operator()<0>(d0, d1);
                else if (__builtin_expect((bf & kPrepackFlagIQ2U6) != 0, 1))
                    run_u6_half.template operator()<0>(d0, d1);
                else
                {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
                    if constexpr (FixedR == 4)
                    {
                        dotU7HalfCold4x16AVX2(blk.q[0][0], &a_tile[bi][0][0], dtmp);
#pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r)
                        {
                            d0[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0]));
                            d1[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1]));
                        }
                    }
                    else
#endif
                    {
                        run_u7_half.template operator()<0>(d0, d1);
                    }
                }
                store_low(d0, d1);
                if (hi_mask && (bf & hi_mask))
                    run_u4_half.template operator()<4>(d0, d1);
                else if (__builtin_expect((bf & kPrepackFlagIQ2U6) != 0, 1))
                    run_u6_half.template operator()<4>(d0, d1);
                else
                {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
                    if constexpr (FixedR == 4)
                    {
                        dotU7HalfCold4x16AVX2(blk.q[4][0], &a_tile[bi][0][4], dtmp);
#pragma GCC unroll 4
                        for (int r = 0; r < 4; ++r)
                        {
                            d0[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][0]));
                            d1[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(dtmp[r][1]));
                        }
                    }
                    else
#endif
                    {
                        run_u7_half.template operator()<4>(d0, d1);
                    }
                }
            }
            else // U7_8wd
            {
                run_u7_half.template operator()<0>(d0, d1);
                store_low(d0, d1);
                run_u7_half.template operator()<4>(d0, d1);
            }

            epilogueFenceAVX2();
            {
                const __m256 sh0 = _mm256_load_ps(blk.scale_high[0]);
                const __m256 sh1 = _mm256_load_ps(blk.scale_high[1]);
#pragma GCC unroll 4
                for (int r = 0; r < FixedR; ++r)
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
                            kNeedOrderedAsm ? addOrderedAVX2(prev, contrib) : _mm256_add_ps(prev, contrib));
                    }
                }
            }
            epilogueFenceAVX2();
            if constexpr (FusedBpt)
            {
                ++in_tile;
                if (in_tile == k_tile_bpt || bi + 1 == panel_len)
                {
                    const __m256 vzero = _mm256_setzero_ps();
                    if (!tot_init)
                    {
#pragma GCC unroll 4
                        for (int r = 0; r < FixedR; ++r)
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
                        for (int r = 0; r < FixedR; ++r)
                        {
                            const __m256 p0 = _mm256_load_ps(tot_buf[r][0]);
                            const __m256 p1 = _mm256_load_ps(tot_buf[r][1]);
                            const __m256 c0 = _mm256_load_ps(fp_buf[r][0]);
                            const __m256 c1 = _mm256_load_ps(fp_buf[r][1]);
                            if constexpr (kNeedOrderedAsm)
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
            for (int r = 0; r < FixedR; ++r)
            {
                __m256 o0 = _mm256_load_ps(tot_buf[r][0]);
                __m256 o1 = _mm256_load_ps(tot_buf[r][1]);
                if constexpr (Ordered)
                {
                    if (append_zero_tail)
                    {
                        if constexpr (SafeAdd)
                        {
                            o0 = _mm256_add_ps(o0, vzero);
                            o1 = _mm256_add_ps(o1, vzero);
                        }
                        else
                        {
                            o0 = addOrderedAVX2(o0, vzero);
                            o1 = addOrderedAVX2(o1, vzero);
                        }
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
            for (int r = 0; r < FixedR; ++r)
            {
                const __m256 prev0 = _mm256_loadu_ps(dst_buf[r] + col_base + 0);
                const __m256 prev1 = _mm256_loadu_ps(dst_buf[r] + col_base + 8);
                const __m256 cur0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 cur1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (kNeedOrderedAsm)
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
            for (int r = 0; r < FixedR; ++r)
            {
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, _mm256_load_ps(fp_buf[r][0]));
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, _mm256_load_ps(fp_buf[r][1]));
            }
        }
    }

    template <PanelCodebookKindAVX2 Kind, DualScaleExtraKindAVX2 ExtraKind>
    [[gnu::always_inline]] inline void planDualScaleSliceAVX2(
        const PrepackedAVX2InputView *prepacked_a,
        int r0,
        int rn,
        int rn_tiles,
        int kb_begin,
        int len,
        bool ordered,
        uint8_t *tile_mode,
        uint8_t *tile_in_safe) noexcept
    {
        constexpr bool kHasDynamicMode =
            (Kind == PanelCodebookKindAVX2::Q6_K ||
             Kind == PanelCodebookKindAVX2::IQ2_S ||
             Kind == PanelCodebookKindAVX2::IQ2_XS);
        if (!kHasDynamicMode && !ordered)
            return;

        const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
        const int base_gt = (r0 / 4) + prepacked_a->row_tile_offset;
        const uint16_t *const bf_base = prepacked_a->blk_flags;
        constexpr uint16_t kReqSafe =
            kPrepackFlagSaSafe |
            (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin ? kPrepackFlagF01Safe : 0u) |
            (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns ? kPrepackFlagQfSafe : 0u);

        for (int t = 0; t < rn_tiles; ++t)
        {
            const size_t blk_off = static_cast<size_t>(base_gt + t) * pk_stride + static_cast<size_t>(kb_begin);
            const uint16_t *const bf_t = bf_base ? (bf_base + blk_off) : nullptr;
            const uint16_t all_f = bf_t ? andBlockFlagsAVX2(bf_t, len) : 0u;

            if (ordered)
            {
                if (__builtin_expect(bf_t != nullptr, 1))
                {
                    tile_in_safe[t] = ((all_f & kReqSafe) == kReqSafe) ? 1u : 0u;
                }
                else
                {
                    const int lr = std::min(4, rn - t * 4);
                    const auto *sa_t = reinterpret_cast<const float (*)[4]>(prepacked_a->sa + blk_off * 4u);
                    const auto *f0_t = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
                        ? reinterpret_cast<const float (*)[4]>(prepacked_a->f0 + blk_off * 4u) : nullptr;
                    const auto *f1_t = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
                        ? reinterpret_cast<const float (*)[4]>(prepacked_a->f1 + blk_off * 4u) : nullptr;
                    const auto *qf_t = (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
                        ? reinterpret_cast<const std::array<float, 4> (*)[4]>(prepacked_a->qf + blk_off * 4u) : nullptr;
                    tile_in_safe[t] = areDualTileInputsSafeAVX2<ExtraKind>(
                        len, lr, sa_t, f0_t, f1_t, qf_t, nullptr, 0, /*check_out=*/false) ? 1u : 0u;
                }
            }

            if constexpr (Kind == PanelCodebookKindAVX2::Q6_K)
            {
                if (__builtin_expect((all_f & kPrepackFlagQ6KU4) != 0, 1))
                    tile_mode[t] = 0u;
                else if (bf_t && len >= 4 &&
                         countTwoBlockFlagsAVX2(bf_t, len, kPrepackFlagQ6KU4Lo, kPrepackFlagQ6KU4Hi) >= len / 2)
                    tile_mode[t] = 3u;
                else
                    tile_mode[t] = 1u;
            }
            else if constexpr (Kind == PanelCodebookKindAVX2::IQ2_S ||
                               Kind == PanelCodebookKindAVX2::IQ2_XS)
            {
                if ((all_f & kPrepackFlagIQ2U4) != 0)
                    tile_mode[t] = 0u;
                else if (__builtin_expect((all_f & kPrepackFlagIQ2U6) != 0, 1))
                {
                    if (bf_t && len >= 4 &&
                        countTwoBlockFlagsAVX2(bf_t, len, kPrepackFlagIQ2U4Lo, kPrepackFlagIQ2U4Hi) >= len / 2)
                        tile_mode[t] = 3u;
                    else
                        tile_mode[t] = 1u;
                }
                else if (bf_t && len >= 4 && countBlockFlagAVX2(bf_t, len, kPrepackFlagIQ2U6) >= len / 2)
                    tile_mode[t] = 4u;
                else
                    tile_mode[t] = 2u;
            }
        }
    }

    template <PanelCodebookKindAVX2 Kind, bool Ordered, DualDotModeAVX2 DotMode,
              int Center, DualScaleExtraKindAVX2 ExtraKind, bool SafeAdd, int FixedR, bool FusedBpt, typename PanelBlock>
    [[gnu::always_inline]] inline void invokeDualScaleTileByModeAVX2(
        uint8_t mode_code,
        const PanelBlock *panel_q,
        int len,
        const int32_t (*a_t)[4][8],
        const float (*sa_t)[4],
        const int32_t (*b0_t)[4],
        const int32_t (*b1_t)[4],
        const float (*f0_t)[4],
        const float (*f1_t)[4],
        const std::array<float, 4> (*qf_t)[4],
        float (*dst_tile)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        bool is_first,
        int k_tile_bpt,
        bool append_z,
        const uint16_t *bf_t) noexcept
    {
        // When SafeAdd && !FusedBpt, Ordered=true and Ordered=false emit identical code.
        constexpr bool EffOrdered = Ordered && (!SafeAdd || FusedBpt);
        if constexpr (Kind == PanelCodebookKindAVX2::Q6_K)
        {
            if (__builtin_expect(mode_code == 0u, 1))
            {
                consumeDualScaleQuarterTilePrepackedAVX2<
                    EffOrdered, DualDotModeAVX2::U4_2wd, (Center != 0), ExtraKind, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
            else if (mode_code == 3u)
            {
                consumeDualScaleQuarterTilePrepackedAVX2<
                    EffOrdered, DualDotModeAVX2::AdaptiveIQ2_U4U6, (Center != 0), ExtraKind, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, kPrepackFlagQ6KU4Lo);
            }
            else
            {
                consumeDualScaleQuarterTilePrepackedAVX2<
                    EffOrdered, DualDotModeAVX2::U6_4wd, (Center != 0), ExtraKind, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
        }
        else if constexpr (Kind == PanelCodebookKindAVX2::IQ2_S ||
                           Kind == PanelCodebookKindAVX2::IQ2_XS)
        {
            if (mode_code == 3u)
            {
                consumeDualScaleQuarterTilePrepackedAVX2<
                    EffOrdered, DualDotModeAVX2::AdaptiveIQ2_U4U6, (Center != 0), ExtraKind, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, kPrepackFlagIQ2U4Lo);
            }
            else if (mode_code == 4u)
            {
                consumeDualScaleQuarterTilePrepackedAVX2<
                    EffOrdered, DualDotModeAVX2::AdaptiveIQ2, (Center != 0), ExtraKind, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, kPrepackFlagIQ2U4Lo);
            }
            else if (mode_code == 0u)
            {
                consumeDualScaleQuarterTilePrepackedAVX2<
                    EffOrdered, DualDotModeAVX2::U4_2wd, (Center != 0), ExtraKind, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
            else if (mode_code == 1u)
            {
                consumeDualScaleQuarterTilePrepackedAVX2<
                    EffOrdered, DualDotModeAVX2::U6_4wd, (Center != 0), ExtraKind, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
            else
            {
                consumeDualScaleQuarterTilePrepackedAVX2<
                    EffOrdered, DualDotModeAVX2::U7_8wd, (Center != 0), ExtraKind, SafeAdd, FixedR, FusedBpt>(
                    panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
            }
        }
        else
        {
            (void)mode_code;
            consumeDualScaleQuarterTilePrepackedAVX2<
                EffOrdered, DotMode, (Center != 0), ExtraKind, SafeAdd, FixedR, FusedBpt>(
                panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t, 0u);
        }
    }

    template <PanelCodebookKindAVX2 Kind, DualDotModeAVX2 DotMode,
              int Center, DualScaleExtraKindAVX2 ExtraKind, int FixedR, bool FusedBpt, typename PanelBlock>
    LLAMINAR_AVX2_PANEL_COLD_NOINLINE void consumeDualScaleTileUnsafeAVX2(
        uint8_t mode_code,
        const PanelBlock *panel_q,
        int len,
        const int32_t (*a_t)[4][8],
        const float (*sa_t)[4],
        const int32_t (*b0_t)[4],
        const int32_t (*b1_t)[4],
        const float (*f0_t)[4],
        const float (*f1_t)[4],
        const std::array<float, 4> (*qf_t)[4],
        float (*dst_tile)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        bool is_first,
        int k_tile_bpt,
        bool append_z,
        const uint16_t *bf_t) noexcept
    {
        invokeDualScaleTileByModeAVX2<
            Kind, true, DotMode, Center, ExtraKind, false, FixedR, FusedBpt>(
            mode_code, panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
            dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
    }

    template <PanelCodebookKindAVX2 Kind, bool Ordered, DualDotModeAVX2 DotMode,
              int Center, DualScaleExtraKindAVX2 ExtraKind, bool FusedBpt, typename PanelBlock>
    [[gnu::always_inline]] inline void dispatchDualScaleQuarterTilesPrepackedAVX2(
        const PanelBlock *panel_q,
        const PrepackedAVX2InputView *prepacked_a,
        int r0,
        int rn,
        int kb_begin,
        int len,
        int col_base,
        bool panel_safe,
        bool allow_inductive_dst,
        const uint8_t *tile_mode,
        const uint8_t *tile_in_safe,
        uint8_t *qp_dst_safe,
        float (*dst)[kPanelChunkCols],
        PanelAccumModeAVX2 mode,
        bool is_first,
        int k_tile_bpt,
        bool append_z) noexcept
    {
        constexpr bool kHasDynamicMode =
            (Kind == PanelCodebookKindAVX2::Q6_K ||
             Kind == PanelCodebookKindAVX2::IQ2_S ||
             Kind == PanelCodebookKindAVX2::IQ2_XS);
        const size_t pk_stride = static_cast<size_t>(prepacked_a->k_blocks);
        const int base_gt = (r0 / 4) + prepacked_a->row_tile_offset;
        const bool check_out = FusedBpt ? !is_first : (mode != PanelAccumModeAVX2::Write);
        const bool can_induct = allow_inductive_dst && (mode != PanelAccumModeAVX2::FoldOrdered);
        const int full_tiles = rn >> 2;
        const int rem_rows = rn & 3;
        if constexpr (!kHasDynamicMode)
            (void)tile_mode;

        for (int t = 0; t < full_tiles; ++t)
        {
            const size_t blk_off = static_cast<size_t>(base_gt + t) * pk_stride + static_cast<size_t>(kb_begin);
            const auto *a_t = reinterpret_cast<const int32_t (*)[4][8]>(prepacked_a->a_q8 + blk_off * 32u);
            const auto *sa_t = reinterpret_cast<const float (*)[4]>(prepacked_a->sa + blk_off * 4u);
            const auto *b0_t = (Center != 0)
                ? reinterpret_cast<const int32_t (*)[4]>(prepacked_a->ds_bias0 + blk_off * 4u) : nullptr;
            const auto *b1_t = (Center != 0)
                ? reinterpret_cast<const int32_t (*)[4]>(prepacked_a->ds_bias1 + blk_off * 4u) : nullptr;
            const auto *f0_t = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
                ? reinterpret_cast<const float (*)[4]>(prepacked_a->f0 + blk_off * 4u) : nullptr;
            const auto *f1_t = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
                ? reinterpret_cast<const float (*)[4]>(prepacked_a->f1 + blk_off * 4u) : nullptr;
            const auto *qf_t = (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
                ? reinterpret_cast<const std::array<float, 4> (*)[4]>(prepacked_a->qf + blk_off * 4u) : nullptr;
            const uint16_t *bf_t = prepacked_a->blk_flags ? (prepacked_a->blk_flags + blk_off) : nullptr;
            const uint8_t m = kHasDynamicMode ? tile_mode[t] : 0u;
            float (*dst_tile)[kPanelChunkCols] = dst + t * 4;

            if constexpr (Ordered)
            {
                bool tile_safe = panel_safe && (tile_in_safe[t] != 0u);
                if (!check_out)
                {
                    qp_dst_safe[t] = (can_induct && tile_safe) ? 1u : 0u;
                }
                else
                {
                    if (tile_safe && (!can_induct || qp_dst_safe[t] == 0u))
                        tile_safe = areQuarterDstRowsSafeAVX2(dst_tile, col_base, 4);
                    if (!tile_safe || !can_induct)
                        qp_dst_safe[t] = 0u;
                }
                if (__builtin_expect(tile_safe, 1))
                {
                    invokeDualScaleTileByModeAVX2<
                        Kind, true, DotMode, Center, ExtraKind, true, 4, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                        dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                }
                else
                {
                    consumeDualScaleTileUnsafeAVX2<
                        Kind, DotMode, Center, ExtraKind, 4, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                        dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                }
            }
            else
            {
                (void)panel_safe;
                (void)allow_inductive_dst;
                (void)tile_in_safe;
                (void)qp_dst_safe;
                (void)check_out;
                (void)can_induct;
                invokeDualScaleTileByModeAVX2<
                    Kind, false, DotMode, Center, ExtraKind, true, 4, FusedBpt>(
                    m, panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                    dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
            }
        }

        if (rem_rows > 0)
        {
            const int t = full_tiles;
            const size_t blk_off = static_cast<size_t>(base_gt + t) * pk_stride + static_cast<size_t>(kb_begin);
            const auto *a_t = reinterpret_cast<const int32_t (*)[4][8]>(prepacked_a->a_q8 + blk_off * 32u);
            const auto *sa_t = reinterpret_cast<const float (*)[4]>(prepacked_a->sa + blk_off * 4u);
            const auto *b0_t = (Center != 0)
                ? reinterpret_cast<const int32_t (*)[4]>(prepacked_a->ds_bias0 + blk_off * 4u) : nullptr;
            const auto *b1_t = (Center != 0)
                ? reinterpret_cast<const int32_t (*)[4]>(prepacked_a->ds_bias1 + blk_off * 4u) : nullptr;
            const auto *f0_t = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
                ? reinterpret_cast<const float (*)[4]>(prepacked_a->f0 + blk_off * 4u) : nullptr;
            const auto *f1_t = (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
                ? reinterpret_cast<const float (*)[4]>(prepacked_a->f1 + blk_off * 4u) : nullptr;
            const auto *qf_t = (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
                ? reinterpret_cast<const std::array<float, 4> (*)[4]>(prepacked_a->qf + blk_off * 4u) : nullptr;
            const uint16_t *bf_t = prepacked_a->blk_flags ? (prepacked_a->blk_flags + blk_off) : nullptr;
            const uint8_t m = kHasDynamicMode ? tile_mode[t] : 0u;
            float (*dst_tile)[kPanelChunkCols] = dst + t * 4;

            bool tile_safe = true;
            if constexpr (Ordered)
            {
                tile_safe = panel_safe && (tile_in_safe[t] != 0u);
                if (!check_out)
                {
                    qp_dst_safe[t] = (can_induct && tile_safe) ? 1u : 0u;
                }
                else
                {
                    if (tile_safe && (!can_induct || qp_dst_safe[t] == 0u))
                        tile_safe = areQuarterDstRowsSafeAVX2(dst_tile, col_base, rem_rows);
                    if (!tile_safe || !can_induct)
                        qp_dst_safe[t] = 0u;
                }
            }

            if (__builtin_expect(tile_safe, 1))
            {
                if (rem_rows == 3)
                    invokeDualScaleTileByModeAVX2<Kind, Ordered, DotMode, Center, ExtraKind, true, 3, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                        dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                else if (rem_rows == 2)
                    invokeDualScaleTileByModeAVX2<Kind, Ordered, DotMode, Center, ExtraKind, true, 2, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                        dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                else
                    invokeDualScaleTileByModeAVX2<Kind, Ordered, DotMode, Center, ExtraKind, true, 1, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                        dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
            }
            else if constexpr (Ordered)
            {
                if (rem_rows == 3)
                    consumeDualScaleTileUnsafeAVX2<Kind, DotMode, Center, ExtraKind, 3, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                        dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                else if (rem_rows == 2)
                    consumeDualScaleTileUnsafeAVX2<Kind, DotMode, Center, ExtraKind, 2, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                        dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
                else
                    consumeDualScaleTileUnsafeAVX2<Kind, DotMode, Center, ExtraKind, 1, FusedBpt>(
                        m, panel_q, len, a_t, sa_t, b0_t, b1_t, f0_t, f1_t, qf_t,
                        dst_tile, col_base, mode, is_first, k_tile_bpt, append_z, bf_t);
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
             Kind == PanelCodebookKindAVX2::IQ2_XS) ? 43 : 0;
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
        const bool enable_l2_pf = (eff_l2 >= size_t{512u * 1024u});
        const size_t per_row_slice_bytes =
            static_cast<size_t>(slice_depth) * (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns ? 48u : 42u) +
            static_cast<size_t>(kPanelChunkCols) * sizeof(float);
        const int slice_l2_band = (static_cast<int>((eff_l2 / 2u) / per_row_slice_bytes) / 4) * 4;
        const int outer_band = (std::clamp(slice_l2_band, std::max(8, plan.outer_band_rows), kMaxBandTilesAVX2 * 4) / 4) * 4;
        const int pf_blocks = plan.prefetch_blocks;
        const int active_qps = std::clamp((cols_in_chunk + 15) / 16, 1, 4);
        const int active_cols = active_qps * 16;
        const bool allow_inductive_dst = (k_blocks <= 16384);

        bool use_gather = false;
        if constexpr (Kind == PanelCodebookKindAVX2::IQ1_M ||
                      Kind == PanelCodebookKindAVX2::IQ2_S ||
                      Kind == PanelCodebookKindAVX2::IQ2_XS)
        {
            use_gather = avx2_cache_plan::fastAVX2GatherCaps().fast_gather32;
        }

        alignas(32) PanelBlock panel_q[kPanelCap];
        uint8_t tile_mode[kMaxBandTilesAVX2];
        uint8_t tile_in_safe[kMaxBandTilesAVX2];
        uint8_t dst_safe[4][kMaxBandTilesAVX2];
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
        const bool can_fuse_small_bpt =
            (k_tiles > 1 && bpt > 0 && bpt < slice_depth && k_blocks > kb_range_start);

        for (int r0 = 0; r0 < strip_rows; r0 += outer_band)
        {
            const int rn = std::min(outer_band, strip_rows - r0);
            const Q8_1Block *const *r_ptrs = row_ptrs ? (row_ptrs + r0) : nullptr;
            const int16_t *const *l_ptrs = eff_low_ptrs ? (eff_low_ptrs + r0) : nullptr;
            const float *const *s_ptrs = scale_ptrs ? (scale_ptrs + r0) : nullptr;
            const std::array<int16_t, 4> *const *q_ptrs = eff_qsums_ptrs ? (eff_qsums_ptrs + r0) : nullptr;
            float (*dst_band)[kPanelChunkCols] = out_buf + r0;
            const int rn_tiles = (rn + 3) / 4;

            if (can_fuse_small_bpt)
            {
                const int fused_kb_end = std::min(k_blocks, kb_range_start + parts * bpt);
                const int active_parts = (fused_kb_end - kb_range_start + bpt - 1) / bpt;
                const bool has_empty_tail = (active_parts < parts);
                const int group_blocks = std::max(bpt, (slice_depth / bpt) * bpt);
                for (int kb = kb_range_start; kb < fused_kb_end; kb += group_blocks)
                {
                    const int end = std::min(kb + group_blocks, fused_kb_end);
                    const int len = end - kb;
                    const bool is_first = (kb == kb_range_start);
                    const bool append_z = has_empty_tail && (end >= fused_kb_end);
                    if (use_prepacked)
                    {
                        planDualScaleSliceAVX2<Kind, ExtraKind>(
                            prepacked_a, r0, rn, rn_tiles, kb, len, ordered, tile_mode, tile_in_safe);
                    }
                    for (int qp = 0; qp < active_qps; ++qp)
                    {
                        packDualScaleQuarterAVX2<Kind>(packed, chunk, qp, kb, end, pf_blocks, use_gather, panel_q);
                        if (enable_l2_pf)
                        {
                            if (qp + 1 < active_qps)
                                prefetchDualScaleQuarterL2AVX2<Kind>(packed, chunk, qp + 1, kb, end);
                            else if (end < fused_kb_end)
                                prefetchDualScaleQuarterL2AVX2<Kind>(packed, chunk, 0, end, std::min(end + group_blocks, fused_kb_end));
                        }
                        const bool panel_safe = !ordered || areDualPanelScalesSafeAVX2<ExtraKind>(panel_q, len);
                        if (use_prepacked)
                        {
                            if (ordered)
                            {
                                dispatchDualScaleQuarterTilesPrepackedAVX2<
                                    Kind, true, DotMode, Center, ExtraKind, true>(
                                    panel_q, prepacked_a, r0, rn, kb, len, qp * 16,
                                    panel_safe, allow_inductive_dst, tile_mode, tile_in_safe, dst_safe[qp],
                                    dst_band, PanelAccumModeAVX2::Write, is_first, bpt, append_z);
                            }
                            else
                            {
                                dispatchDualScaleQuarterTilesPrepackedAVX2<
                                    Kind, false, DotMode, Center, ExtraKind, true>(
                                    panel_q, prepacked_a, r0, rn, kb, len, qp * 16,
                                    panel_safe, false, tile_mode, tile_in_safe, dst_safe[qp],
                                    dst_band, PanelAccumModeAVX2::Write, is_first, bpt, append_z);
                            }
                        }
                        else if (ordered)
                        {
                            consumeDualScaleQuarterRowsAVX2<true, DotMode, Center, ExtraKind, true>(
                                panel_q, len, panel_safe, r_ptrs, l_ptrs, s_ptrs, q_ptrs, rn, kb, dst_band, qp * 16,
                                PanelAccumModeAVX2::Write, is_first, bpt, append_z);
                        }
                        else
                        {
                            consumeDualScaleQuarterRowsAVX2<false, DotMode, Center, ExtraKind, true>(
                                panel_q, len, panel_safe, r_ptrs, l_ptrs, s_ptrs, q_ptrs, rn, kb, dst_band, qp * 16,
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
                auto run_span = [&](float (*dst)[kPanelChunkCols], bool direct_fold) __attribute__((always_inline)) {
                    for (int kb = kb_start; kb < kb_end; kb += slice_depth)
                    {
                        const int end = std::min(kb + slice_depth, kb_end);
                        const int len = end - kb;
                        const PanelAccumModeAVX2 mode = direct_fold
                            ? PanelAccumModeAVX2::FoldOrdered
                            : ((kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                        if (use_prepacked)
                        {
                            planDualScaleSliceAVX2<Kind, ExtraKind>(
                                prepacked_a, r0, rn, rn_tiles, kb, len, ordered, tile_mode, tile_in_safe);
                        }
                        for (int qp = 0; qp < active_qps; ++qp)
                        {
                            packDualScaleQuarterAVX2<Kind>(packed, chunk, qp, kb, end, pf_blocks, use_gather, panel_q);
                            if (enable_l2_pf)
                            {
                                if (qp + 1 < active_qps)
                                    prefetchDualScaleQuarterL2AVX2<Kind>(packed, chunk, qp + 1, kb, end);
                                else if (end < kb_end)
                                    prefetchDualScaleQuarterL2AVX2<Kind>(packed, chunk, 0, end, std::min(end + slice_depth, kb_end));
                            }
                            const bool panel_safe = !ordered || areDualPanelScalesSafeAVX2<ExtraKind>(panel_q, len);
                            if (use_prepacked)
                            {
                                if (ordered)
                                {
                                    dispatchDualScaleQuarterTilesPrepackedAVX2<
                                        Kind, true, DotMode, Center, ExtraKind, false>(
                                        panel_q, prepacked_a, r0, rn, kb, len, qp * 16,
                                        panel_safe, allow_inductive_dst, tile_mode, tile_in_safe, dst_safe[qp],
                                        dst, mode, true, 0, false);
                                }
                                else
                                {
                                    dispatchDualScaleQuarterTilesPrepackedAVX2<
                                        Kind, false, DotMode, Center, ExtraKind, false>(
                                        panel_q, prepacked_a, r0, rn, kb, len, qp * 16,
                                        panel_safe, false, tile_mode, tile_in_safe, dst_safe[qp],
                                        dst, mode, true, 0, false);
                                }
                            }
                            else if (ordered)
                            {
                                consumeDualScaleQuarterRowsAVX2<true, DotMode, Center, ExtraKind>(
                                    panel_q, len, panel_safe, r_ptrs, l_ptrs, s_ptrs, q_ptrs, rn, kb, dst, qp * 16, mode);
                            }
                            else
                            {
                                consumeDualScaleQuarterRowsAVX2<false, DotMode, Center, ExtraKind>(
                                    panel_q, len, panel_safe, r_ptrs, l_ptrs, s_ptrs, q_ptrs, rn, kb, dst, qp * 16, mode);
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
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk, prepacked_a);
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
