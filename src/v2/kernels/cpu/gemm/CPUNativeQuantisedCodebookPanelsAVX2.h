/**
 * @file CPUNativeQuantisedCodebookPanelsAVX2.h
 * @brief Decode-once L1d-resident zero-spill 4x16 AVX2 prefill & grouped-verifier panels
 *        for all 23 NativeQuantised codebooks.
 *
 * Unpacks each <=8-block K slice once into four L1d-resident 16-column quarter-panels
 * (4.6-6.1 KiB each; Q8_0/Q8_1/Q8_K stream directly with zero weight copy) and consumes
 * them with zero-spill 4-row x 16-column AVX2 microkernels achieving 0-ULP bit-exact
 * serial M=1 equivalence under both GPUAlignedExpert and BackendNative policies:
 *
 * - Single-Scale U4 (1 vpmaddwd/blk): Q4_K, Q4_0, Q4_1, Q2_0, IQ1_S
 * - Single-Scale U5 (2 vpmaddwd/blk): Q5_K, Q5_0, Q5_1, MXFP4, IQ3_S
 * - Single-Scale S6 (3-4 vpmaddwd/blk, cold -128): IQ2_XXS (3 wd), IQ3_XXS (4 wd)
 * - Single-Scale S8 (8 vpmaddwd/blk, cold -128): IQ4_XS, IQ4_NL, Q8_0/Q8_1/Q8_K (direct)
 * - Dual-Scale U4Dual (2 vpmaddwd/blk): Q3_K, Q2_K, IQ1_M
 * - Dual-Scale U6Dual (4 vpmaddwd/blk, cold -128): Q6_K
 * - Dual-Scale S6Dual (4 vpmaddwd/blk, cold -128): IQ2_S, IQ2_XS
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
#include <vector>

#include "CPUNativeAVX2Gemv.h"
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

    inline constexpr int kPanelChunkCols = 64;
    inline constexpr int kPanelDepth = 8;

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
        // Direct-stream Signed INT8 (zero weight copy, 4x16 S8)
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
        // Single-Scale S6 (3-4 vpmaddwd/blk, signed w in [-62, 62])
        IQ2_XXS,
        IQ3_XXS,
        // Single-Scale S8 (8 vpmaddwd/blk, signed w in [-127, 113])
        IQ4_XS,
        IQ4_NL,
        // Dual-Scale U4Dual (2 vpmaddwd/blk)
        Q3_K,
        Q2_K,
        IQ1_M,
        // Dual-Scale U6Dual (4 vpmaddwd/blk, unsigned w in [0, 63])
        Q6_K,
        // Dual-Scale S6Dual (4 vpmaddwd/blk, signed w in [-43, 43])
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

    [[nodiscard]] inline int codebookPanelMinRowsAVX2(
        const CPUNativeQuantisedPackedWeights &p) noexcept
    {
        switch (classifyCodebookPanelAVX2(p))
        {
        case PanelCodebookKindAVX2::None:
            return 0x7fffffff;
        case PanelCodebookKindAVX2::Q4_K:
        case PanelCodebookKindAVX2::MXFP4:
            return 7; // Direct 4-row streaming wins through M=6 (10-35% faster); panel wins M>=7.
        case PanelCodebookKindAVX2::Q4_0:
        case PanelCodebookKindAVX2::Q4_1:
        case PanelCodebookKindAVX2::IQ4_XS:
        case PanelCodebookKindAVX2::IQ4_NL:
        case PanelCodebookKindAVX2::Q2_0:
        case PanelCodebookKindAVX2::Q6_K:
        case PanelCodebookKindAVX2::IQ3_XXS:
            return 5; // Direct 4-row/2-row streaming wins through M=4; zero-spill panel wins M>=5.
        case PanelCodebookKindAVX2::Q8_Direct:
            return 1; // Zero-copy direct-stream panel matches M=2 and beats multi-row on M=1 (+23%), M=3 (+10%), M=4 (+8%).
        default:
            return 3; // Q5_K, Q3_K, Q2_K, Q5_0/1, IQ3_S, IQ2_S/XS/XXS, IQ1_S/M: direct wins M=2 (12-51%), panel wins M>=3!
        }
    }

    // =========================================================================
    // Runtime L1d/L2/L3 cache-adaptive AVX2 tiling & NT-store policy
    // =========================================================================

    struct DetectedCacheSizesAVX2
    {
        size_t l1d_bytes;
        size_t l2_bytes;
        size_t l3_bytes;
    };

    [[nodiscard]] inline const DetectedCacheSizesAVX2 &detectedCacheSizesAVX2() noexcept
    {
        static const DetectedCacheSizesAVX2 sizes = []() noexcept -> DetectedCacheSizesAVX2 {
            const auto &obs = cpu_cache_observation();
            const size_t l1 = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                    : static_cast<size_t>(cpu_l1_cache_size());
            const size_t l2 = obs.private_l2_bytes ? static_cast<size_t>(obs.private_l2_bytes)
                                                   : static_cast<size_t>(cpu_l2_cache_size());
            const size_t l3 = obs.shared_l3_bytes ? static_cast<size_t>(obs.shared_l3_bytes)
                                                  : static_cast<size_t>(cpu_l3_cache_size());
            return {
                l1 > 0 ? l1 : size_t{32u * 1024u},
                l2 > 0 ? l2 : size_t{256u * 1024u},
                l3 > 0 ? l3 : size_t{8u * 1024u * 1024u},
            };
        }();
        return sizes;
    }

    inline constexpr int kMaxOuterBandAVX2 = 64;

    /**
     * @brief Derive L1d/L2-resident outer row band from detected private cache sizes.
     *
     * Bounds `out_buf[band][64]` inside ~30% (Q8_Direct) or ~40% (decoded panel) of L1d,
     * and bounds `A_q8 + aux` (`band * k_blocks * 40 B`) inside ~35% of private L2 so
     * every AVX2 CPU (256 KiB Haswell/Skylake, 512 KiB Zen 2/3, 1-2 MiB Zen 4/5 &
     * Raptor Lake, 32 KiB or 48 KiB L1d) keeps both output accumulators and activations
     * private-cache resident across all K slices.
     */
    [[nodiscard]] inline int chooseCodebookOuterBandAVX2(int k_blocks, bool is_q8_direct) noexcept
    {
        (void)is_q8_direct;
        const auto &c = detectedCacheSizesAVX2();
        const size_t l1_out_budget = (c.l1d_bytes * 4u) / 10u;
        const int l1_rows = static_cast<int>(l1_out_budget / (kPanelChunkCols * sizeof(float)));
        const size_t act_bytes_per_row = static_cast<size_t>(std::max(1, k_blocks)) * 40u;
        const size_t l2_act_budget = (c.l2_bytes * 35u) / 100u;
        const int l2_rows = static_cast<int>(l2_act_budget / act_bytes_per_row);
        const int raw = std::min(l1_rows, l2_rows);
        const int aligned = (raw / 4) * 4;
        return std::clamp(aligned, 8, kMaxOuterBandAVX2);
    }

    /**
     * @brief Derive private-L2-resident OpenMP task row band from detected L2 size.
     *
     * The inner strip runner already bounds `out_buf` inside L1d via
     * `chooseCodebookOuterBandAVX2`; OpenMP outer row-banding only needs to keep each
     * task's `A_q8 + aux` slice within ~35% of private L2, avoiding over-sharding
     * small-K projections (such as HC-up `K=256`) into thousands of tiny tasks.
     */
    [[nodiscard]] inline int chooseCodebookL2TaskBandAVX2(int k_blocks) noexcept
    {
        const auto &c = detectedCacheSizesAVX2();
        const size_t act_bytes_per_row = static_cast<size_t>(std::max(1, k_blocks)) * 40u;
        const size_t l2_act_budget = (c.l2_bytes * 35u) / 100u;
        const int l2_rows = static_cast<int>(l2_act_budget / act_bytes_per_row);
        const int aligned = (l2_rows / 4) * 4;
        return std::clamp(aligned, 8, 512);
    }

    /**
     * @brief Gate non-temporal streaming stores on detected shared L3 capacity.
     *
     * Uses `_mm256_stream_ps` only when the full output matrix exceeds half of shared L3
     * (floor 2 MiB) and rows >= 32, avoiding RFO DRAM traffic on large prefill writes
     * while keeping L3-fitting outputs hot for the immediate consumer stage.
     */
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
        const auto &c = detectedCacheSizesAVX2();
        const size_t threshold_bytes = std::max<size_t>(2u * 1024u * 1024u, c.l3_bytes / 2u);
        const size_t out_bytes = static_cast<size_t>(total_rows) * ldc_elems * sizeof(float);
        return out_bytes >= threshold_bytes;
    }

    // =========================================================================
    // Helper: Compiler register-pin barrier to keep 8 YMM accumulators in regs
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

    /** @brief Apply sign bits to unsigned grid bytes [0, 62] -> signed [-62, +62]. */
    template <int Half>
    [[nodiscard, gnu::always_inline]] inline __m256i signGridSignedAVX2(__m256i u, __m256i signs) noexcept
    {
        const __m256i bits = _mm256_set1_epi32(0x08040201 << (Half * 4));
        const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bits), bits);
        return _mm256_sub_epi8(_mm256_xor_si256(u, neg), neg);
    }

    // =========================================================================
    // Family 0: Direct-Stream Signed INT8 (Q8_0, Q8_1, Q8_K) — Zero Weight Copy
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
                // Split w0/aw0 and w1/aw1 halves: peak 14 YMMs (0 spills) + full unroll.
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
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

        // Precompute -128 activation masks ONCE per 4-row tile across all active quarter-panels (4x fewer scans).
        // Match kMaxOuterBandAVX2 so L1d-bounded bands (e.g. 48 rows) execute in one single pass over qp=0..3.
        constexpr int kRowSubBand = kMaxOuterBandAVX2;
        uint8_t tile_m128[kRowSubBand / 4 + 1];
        const bool has_next_panel = (kb_begin + panel_len < packed.blocks_per_row);
        const int next_panel_len = has_next_panel
            ? std::min(kPanelDepth, packed.blocks_per_row - (kb_begin + panel_len))
            : 0;
        for (int r0 = 0; r0 < strip_rows; r0 += kRowSubBand)
        {
            const int rn = std::min(kRowSubBand, strip_rows - r0);
            int nt = 0;
            for (int r = 0; r < rn; r += 4, ++nt)
            {
                const int tr = std::min(4, rn - r);
                uint8_t mask = 0u;
                for (int bi = 0; bi < panel_len; ++bi)
                {
                    bool any = false;
                    for (int i = 0; i < tr; ++i)
                        any = any || q8BlockHasInt8MinAVX2(row_ptrs[r0 + r + i][kb_begin + bi]);
                    if (any)
                        mask |= static_cast<uint8_t>(1u << bi);
                }
                tile_m128[nt] = mask;
            }
            for (int qp = 0; qp < active_qps; ++qp)
            {
                const int col_base = qp * 16;
                const bool pf_next_qp = (r0 == 0) && (qp + 1 < active_qps);
                const bool pf_next_pan = (r0 == 0) && (qp + 1 == active_qps) && has_next_panel;
                int r = 0;
                int t = 0;
                for (; r + 4 <= rn; r += 4, ++t)
                {
                    // Tile-paced prefetch of the next quarter-panel (or next K-panel's qp=0):
                    // 8 strided 256B lines per 4-row tile (~400 cycles) hides cold DRAM misses
                    // without adding any instruction overhead or spills to the inner g=0..7 loop.
                    if (pf_next_qp && t < panel_len)
                    {
                        const char *const p = reinterpret_cast<const char *>(units[t]) + static_cast<size_t>(qp + 1) * 64u;
                        for (int g = 0; g < 8; ++g)
                            _mm_prefetch(p + static_cast<size_t>(g) * 256u, _MM_HINT_T0);
                    }
                    else if (pf_next_pan && t < next_panel_len)
                    {
                        const char *const p = reinterpret_cast<const char *>(
                            base + (chunk_origin + static_cast<size_t>(kb_begin + panel_len + t)) * block_stride);
                        for (int g = 0; g < 8; ++g)
                            _mm_prefetch(p + static_cast<size_t>(g) * 256u, _MM_HINT_T0);
                        _mm_prefetch(p + data_off, _MM_HINT_T0);
                    }
                    consumeQ8DirectTileAVX2<Policy, 4>(
                        units, all_scales[qp], panel_len, row_ptrs + r0 + r,
                        scale_ptrs ? (scale_ptrs + r0 + r) : nullptr, kb_begin, dst_buf + r0 + r, col_base, mode,
                        tile_m128[t]);
                }
                const int rem = rn - r;
                if (rem == 3)
                    consumeQ8DirectTileAVX2<Policy, 3>(
                        units, all_scales[qp], panel_len, row_ptrs + r0 + r,
                        scale_ptrs ? (scale_ptrs + r0 + r) : nullptr, kb_begin, dst_buf + r0 + r, col_base, mode,
                        tile_m128[t]);
                else if (rem == 2)
                    consumeQ8DirectTileAVX2<Policy, 2>(
                        units, all_scales[qp], panel_len, row_ptrs + r0 + r,
                        scale_ptrs ? (scale_ptrs + r0 + r) : nullptr, kb_begin, dst_buf + r0 + r, col_base, mode,
                        tile_m128[t]);
                else if (rem == 1)
                    consumeQ8DirectTileAVX2<Policy, 1>(
                        units, all_scales[qp], panel_len, row_ptrs + r0 + r,
                        scale_ptrs ? (scale_ptrs + r0 + r) : nullptr, kb_begin, dst_buf + r0 + r, col_base, mode,
                        tile_m128[t]);
            }
        }
    }

    __attribute__((noinline)) inline void runQ8DirectStripChunkPanelAVX2(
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
        const int outer_band = chooseCodebookOuterBandAVX2(k_blocks - kb_range_start, /*is_q8_direct=*/true);
        alignas(32) float part_band[kMaxOuterBandAVX2][kPanelChunkCols];

        for (int r0 = 0; r0 < strip_rows; r0 += outer_band)
        {
            const int rn = std::min(outer_band, strip_rows - r0);
            const Q8_1Block *const *r_ptrs = row_ptrs + r0;
            const float *const *s_ptrs = scale_ptrs ? (scale_ptrs + r0) : nullptr;
            float (*dst_band)[kPanelChunkCols] = out_buf + r0;

            auto consume = [&](int kb, int len, float (*dst)[kPanelChunkCols], PanelAccumModeAVX2 mode) {
                if (ordered)
                    consumeQ8DirectPanelRowsAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                        packed, chunk, kb, len, r_ptrs, s_ptrs, rn, dst, mode, active_qps);
                else
                    consumeQ8DirectPanelRowsAVX2<CPUProjectionNumericalPolicy::BackendNative>(
                        packed, chunk, kb, len, r_ptrs, s_ptrs, rn, dst, mode, active_qps);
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
                            for (int c = 0; c < 64; c += 8)
                                _mm256_storeu_ps(dst_band[r] + c, addOrderedAVX2(_mm256_loadu_ps(dst_band[r] + c), z));
                    }
                    continue;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= kPanelDepth);
                if (kt == 0 || can_fold_direct)
                {
                    for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
                    {
                        const int end = std::min(kb + kPanelDepth, kb_end);
                        const PanelAccumModeAVX2 mode = can_fold_direct
                            ? PanelAccumModeAVX2::FoldOrdered
                            : ((kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                        consume(kb, end - kb, dst_band, mode);
                    }
                }
                else
                {
                    for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
                    {
                        const int end = std::min(kb + kPanelDepth, kb_end);
                        consume(kb, end - kb, part_band,
                                (kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                    }
                    for (int r = 0; r < rn; ++r)
                    {
                        for (int c = 0; c < 64; c += 8)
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
    // Family A: Single-Scale 16-Column Quarter-Panel (4.6-5.1 KiB per quarter)
    // =========================================================================

    enum class SingleDotModeAVX2 : uint8_t
    {
        U4_1wd,  ///< Unsigned [0..15]: all 8 groups in INT16 (1 vpmaddwd/blk)
        U5_2wd,  ///< Unsigned [0..31]: 4+4 groups in INT16 (2 vpmaddwd/blk)
        S6_3wd,  ///< Signed [-43..43] (IQ2_XXS): 3+3+2 groups in INT16 when !m128 (3 vpmaddwd/blk)
        S6_4wd,  ///< Signed [-62..62] (IQ3_XXS): 2+2+2+2 groups in INT16 when !m128 (4 vpmaddwd/blk)
        S8_8wd,  ///< Signed [-127..113]: 1 group/wd with hoisted |w| (8 vpmaddwd/blk)
    };

    struct alignas(32) SingleScaleQuarterPanelBlockAVX2
    {
        alignas(32) uint8_t q[8][2][32]; ///< [group 0..7][sub 0..1][32 bytes]
        alignas(32) float scale[2][8];   ///< [sub 0..1][8 FP32 scales]
        alignas(32) float min[2][8];     ///< [sub 0..1][8 FP32 mins (used when HasMin)]
    };

    /** @brief Decode <=8 K-blocks of any Single-Scale codebook into 4 L1d quarter-panels.
     * Uses direct GPR grid loads + 6-op parity restoration (zero vpgatherdd!).
     */
    template <PanelCodebookKindAVX2 Kind>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void packSingleScalePanelAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int kb_begin,
        int kb_end,
        SingleScaleQuarterPanelBlockAVX2 (&panel)[4][kPanelDepth]) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        using Ops = multi_scale::SIMD<8>;
        using I = typename Ops::I;
        using L = coded_metadata::Lanes<Ops>;
        namespace compact = multi_scale::avx2_compact;

        if constexpr (Kind == PanelCodebookKindAVX2::Q4_0 ||
                      Kind == PanelCodebookKindAVX2::Q4_1 ||
                      Kind == PanelCodebookKindAVX2::IQ4_NL ||
                      Kind == PanelCodebookKindAVX2::MXFP4 ||
                      Kind == PanelCodebookKindAVX2::Q2_0 ||
                      Kind == PanelCodebookKindAVX2::Q5_0 ||
                      Kind == PanelCodebookKindAVX2::Q5_1)
        {
            const __m256i mask_0F = _mm256_set1_epi8(0x0F);
            [[maybe_unused]] const __m256i lut_iq4 = (Kind == PanelCodebookKindAVX2::IQ4_NL)
                ? isa::build_decode_lut_avx2(avx2_luts::IQ4_NL_DECODE_LUT) : _mm256_setzero_si256();
            [[maybe_unused]] const __m256i lut_mxfp4 = (Kind == PanelCodebookKindAVX2::MXFP4)
                ? _mm256_add_epi8(isa::build_decode_lut_avx2(avx2_luts::MXFP4_DECODE_LUT), _mm256_set1_epi8(12))
                : _mm256_setzero_si256();

            const uint8_t *const base = packed.interleavedBase();
            const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
            const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
            const size_t data_off = static_cast<size_t>(packed.data_stride);
            const int len = kb_end - kb_begin;

            for (int bi = 0; bi < len; ++bi)
            {
                const int kb = kb_begin + bi;
                const uint8_t *const u = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                for (int s = 0; s < 8; ++s)
                {
                    const int qp = s >> 1;
                    const int sub = s & 1;
                    const int col = s * 8;
                    auto &dst = panel[qp][bi];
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
                            if constexpr (Kind == PanelCodebookKindAVX2::IQ4_NL)
                            {
                                lo = _mm256_shuffle_epi8(lut_iq4, lo);
                                hi = _mm256_shuffle_epi8(lut_iq4, hi);
                            }
                            else if constexpr (Kind == PanelCodebookKindAVX2::MXFP4)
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
                (Kind == PanelCodebookKindAVX2::IQ4_XS)  ? 4  :
                (Kind == PanelCodebookKindAVX2::IQ3_S)   ? 11 :
                (Kind == PanelCodebookKindAVX2::IQ3_XXS) ? 12 :
                (Kind == PanelCodebookKindAVX2::IQ2_XXS) ? 15 : 16;
            constexpr auto enc =
                (Kind == PanelCodebookKindAVX2::Q4_K)   ? CPUNativeQuantisedEncoding::Q4KSuperblockCoded :
                (Kind == PanelCodebookKindAVX2::IQ4_XS) ? CPUNativeQuantisedEncoding::NibbleLUTSourceScale :
                                                          CPUNativeQuantisedEncoding::CompactMultiScale;
            constexpr bool is_affine = (Kind == PanelCodebookKindAVX2::Q4_K || Kind == PanelCodebookKindAVX2::Q5_K);
            constexpr auto geom = preparedBlockGeometry(enc, is_affine, CB, 0);
            constexpr auto data_off = preparedDataStride(enc, CB);
            constexpr uint8_t meta_cb = (Kind == PanelCodebookKindAVX2::IQ4_XS)
                ? kNativeQuantisedIQ4XSSourceScaleCodebook
                : static_cast<uint8_t>(CB);

            const auto w = packed.readView();
            const auto geo = w.geometry();
            const auto *root = w.interleavedBase() + geo.rowBytes() * chunk;
            [[maybe_unused]] const __m256i iq4_lut = (Kind == PanelCodebookKindAVX2::IQ4_XS)
                ? isa::build_decode_lut_avx2(avx2_luts::IQ4_NL_DECODE_LUT) : _mm256_setzero_si256();

            int out_base = 0;
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                const int sb_len = next - k_sb;
                const auto *u_sb = root + geo.blockOffset(0, k_sb);
                const auto *hdr = root + geo.headerOffset(0, k_sb);

                for (int s = 0; s < 8; ++s)
                {
                    const int qp = s >> 1;
                    const int sub = s & 1;
                    const int col = s * 8;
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
                        auto &dst = panel[qp][out_base + bi];
                        if constexpr (Kind == PanelCodebookKindAVX2::Q4_K ||
                                      Kind == PanelCodebookKindAVX2::Q5_K ||
                                      Kind == PanelCodebookKindAVX2::IQ4_XS)
                        {
                            const __m256i mask_0F = _mm256_set1_epi8(0x0F);
                            for (int g = 0; g < 4; ++g)
                            {
                                const __m256i raw = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(u + g * 256 + col * 4));
                                __m256i lo = _mm256_and_si256(raw, mask_0F);
                                __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F);
                                if constexpr (Kind == PanelCodebookKindAVX2::IQ4_XS)
                                {
                                    lo = _mm256_shuffle_epi8(iq4_lut, lo);
                                    hi = _mm256_shuffle_epi8(iq4_lut, hi);
                                }
                                else if constexpr (Kind == PanelCodebookKindAVX2::Q5_K)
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
                        else if constexpr (Kind == PanelCodebookKindAVX2::IQ3_XXS)
                        {
                            const uint8_t *const p0 = u + 0 * 256 + col * 4;
                            const uint8_t *const p1 = u + 1 * 256 + col * 4;
                            const __m256i w2_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 2 * 256 + col * 4));
                            const __m256i w2 = compact::restoreSignParityAVX2(w2_raw);
                            auto dec_pair = [&]<int Q>(const uint8_t *pq, __m256i signs) noexcept {
                                constexpr int g0 = 2 * Q, g1 = 2 * Q + 1;
                                constexpr int o0 = g0 % 4, o1 = g1 % 4;
                                const __m256i v0 = compact::loadGrid4DirectAVX2(
                                    iq3xxs_grid, pq[0 * 4 + o0], pq[1 * 4 + o0], pq[2 * 4 + o0], pq[3 * 4 + o0],
                                    pq[4 * 4 + o0], pq[5 * 4 + o0], pq[6 * 4 + o0], pq[7 * 4 + o0]);
                                const __m256i v1 = compact::loadGrid4DirectAVX2(
                                    iq3xxs_grid, pq[0 * 4 + o1], pq[1 * 4 + o1], pq[2 * 4 + o1], pq[3 * 4 + o1],
                                    pq[4 * 4 + o1], pq[5 * 4 + o1], pq[6 * 4 + o1], pq[7 * 4 + o1]);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g0][sub]), signGridSignedAVX2<0>(v0, signs));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[g1][sub]), signGridSignedAVX2<1>(v1, signs));
                            };
                            dec_pair.template operator()<0>(p0, compact::repLaneByteAVX2<0>(w2));
                            dec_pair.template operator()<1>(p0, compact::repLaneByteAVX2<1>(w2));
                            dec_pair.template operator()<2>(p1, compact::repLaneByteAVX2<2>(w2));
                            dec_pair.template operator()<3>(p1, compact::repLaneByteAVX2<3>(w2));
                            const I rw = std::bit_cast<I>(w2_raw);
                            const I code = ((rw >> 7) & 1) | ((rw >> 14) & 2) | ((rw >> 21) & 4) | ((rw >> 28) & 8);
                            const auto factors = coded_metadata::reconstruct<12, Ops>(code, header);
                            std::memcpy(dst.scale[sub], &factors.primary, 32);
                            continue;
                        }
                        else if constexpr (Kind == PanelCodebookKindAVX2::IQ2_XXS)
                        {
                            const uint8_t *const p0 = u + 0 * 256 + col * 4;
                            const __m256i w1_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 1 * 256 + col * 4));
                            const __m256i w1 = compact::restoreSignParityAVX2(w1_raw);
                            auto dec_q = [&]<int Q>() noexcept {
                                __m256i lo, hi;
                                compact::loadGridPairDirectAVX2(
                                    iq2xxs_grid,
                                    p0[0 * 4 + Q], p0[1 * 4 + Q], p0[2 * 4 + Q], p0[3 * 4 + Q],
                                    p0[4 * 4 + Q], p0[5 * 4 + Q], p0[6 * 4 + Q], p0[7 * 4 + Q],
                                    lo, hi);
                                const __m256i signs = compact::repLaneByteAVX2<Q>(w1);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), signGridSignedAVX2<0>(lo, signs));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), signGridSignedAVX2<1>(hi, signs));
                            };
                            dec_q.template operator()<0>();
                            dec_q.template operator()<1>();
                            dec_q.template operator()<2>();
                            dec_q.template operator()<3>();
                            const I rw = std::bit_cast<I>(w1_raw);
                            const I code = ((rw >> 7) & 1) | ((rw >> 14) & 2) | ((rw >> 21) & 4) | ((rw >> 28) & 8);
                            const auto factors = coded_metadata::reconstruct<15, Ops>(code, header);
                            std::memcpy(dst.scale[sub], &factors.primary, 32);
                            continue;
                        }
                        else // IQ1_S (16): pre-biased +1 grid -> unsigned {0, 1, 2}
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
                                __m256i lo, hi;
                                compact::loadGridPairDirectAVX2(
                                    compact::kIQ1SGridPlus1.data(),
                                    idx_c(0), idx_c(1), idx_c(2), idx_c(3),
                                    idx_c(4), idx_c(5), idx_c(6), idx_c(7),
                                    lo, hi);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), lo);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), hi);
                            };
                            dec_q.template operator()<0>();
                            dec_q.template operator()<1>();
                            dec_q.template operator()<2>();
                            dec_q.template operator()<3>();
                            const __m256i h1v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(h16)));
                            const I code = std::bit_cast<I>(_mm256_and_si256(_mm256_srli_epi32(h1v, 12), _mm256_set1_epi32(15)));
                            const auto factors = coded_metadata::reconstruct<16, Ops>(code, header);
                            std::memcpy(dst.scale[sub], &factors.primary, 32);
                            std::memcpy(dst.min[sub], &factors.secondary, 32);
                            continue;
                        }

                        // Scale & optional min reconstruction for Q4_K / Q5_K / IQ4_XS / IQ3_S
                        if constexpr (Kind == PanelCodebookKindAVX2::Q4_K || Kind == PanelCodebookKindAVX2::Q5_K)
                        {
                            const auto factors = coded_metadata::reconstruct<5, Ops>(
                                L::template code<CB>(u + data_off, col), {d_vec, min_vec});
                            std::memcpy(dst.scale[sub], &factors.primary, 32);
                            std::memcpy(dst.min[sub], &factors.secondary, 32);
                        }
                        else if constexpr (Kind == PanelCodebookKindAVX2::IQ4_XS)
                        {
                            const auto sc = coded_metadata::sourceScaleFactors<meta_cb, Ops>(
                                L::template code<meta_cb>(u + data_off, col), d_vec).primary;
                            std::memcpy(dst.scale[sub], &sc, 32);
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

    /** @brief Cold exact -128-safe dot for signed panel bytes w in [-127, 113] (S6_3wd, S6_4wd, S8_8wd).
     * Because w != -128 for IQ2_XXS/IQ3_XXS/IQ4_XS/IQ4_NL, vpsignb(w, va) is 100% exact even at va == -128!
     */
    template <int R>
    LLAMINAR_AVX2_PANEL_COLD_NOINLINE void dotSignedPanelColdMin128AVX2(
        const uint8_t (&q)[8][2][32],
        const Q8_1Block *const (&a_blk)[R],
        int32_t (*d_out0)[8],
        int32_t (*d_out1)[8]) noexcept
    {
        const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            for (int g = 0; g < 8; ++g)
            {
                const __m256i va = _mm256_set1_epi32(nativeActivationWord(*a_blk[r], g * 4));
                const __m256i ava = _mm256_abs_epi8(va);
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q[g][0]));
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q[g][1]));
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(ava, _mm256_sign_epi8(w0, va)), ones));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(ava, _mm256_sign_epi8(w1, va)), ones));
            }
            _mm256_store_si256(reinterpret_cast<__m256i *>(d_out0[r]), acc0);
            _mm256_store_si256(reinterpret_cast<__m256i *>(d_out1[r]), acc1);
        }
    }

    /** @brief Zero-spill 4-row x 16-col AVX2 consumer for all Single-Scale codebooks. */
    template <CPUProjectionNumericalPolicy Policy, SingleDotModeAVX2 DotMode, int Center,
              bool HasMin, bool ExactMultiScaleFP, bool UseQ5Sum, int R>
    LLAMINAR_AVX2_PANEL_EXACT_INLINE inline void consumeSingleScaleQuarterTileAVX2(
        const SingleScaleQuarterPanelBlockAVX2 *qp_panel,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        int col_base,
        PanelAccumModeAVX2 mode,
        uint8_t tile_m128_mask = 0u) noexcept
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

        for (int bi = 0; bi < panel_len; ++bi)
        {
            const auto &blk = qp_panel[bi];
            __m256i d0[R], d1[R];

            if constexpr (DotMode == SingleDotModeAVX2::U4_1wd)
            {
                __m256i s0[R], s1[R];
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    s0[r] = _mm256_setzero_si256();
                    s1[r] = _mm256_setzero_si256();
                }
                // Fully unrolled with pinAccPairsAVX2 -> 0 spills, 0 loop-exit branch mispredicts (+28% on Zen 2!).
#pragma GCC unroll 8
                for (int g = 0; g < 8; ++g)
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
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        s0[r] = _mm256_setzero_si256();
                        s1[r] = _mm256_setzero_si256();
                    }
#pragma GCC unroll 4
                    for (int g = 0; g < 4; ++g)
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
                epilogueFenceAVX2();
                {
                    __m256i s0[R], s1[R];
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        s0[r] = _mm256_setzero_si256();
                        s1[r] = _mm256_setzero_si256();
                    }
#pragma GCC unroll 4
                    for (int g = 4; g < 8; ++g)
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
            else if constexpr (DotMode == SingleDotModeAVX2::S6_3wd ||
                               DotMode == SingleDotModeAVX2::S6_4wd)
            {
                if (__builtin_expect((tile_m128_mask & static_cast<uint8_t>(1u << bi)) == 0u, 1))
                {
                    alignas(32) int32_t d_acc0[R][8], d_acc1[R][8];
                    auto run_span = [&](auto g_begin_c, auto g_end_c, bool first, bool last) noexcept {
                        constexpr int g_begin = decltype(g_begin_c)::value;
                        constexpr int g_end = decltype(g_end_c)::value;
                        __m256i s0[R], s1[R];
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            s0[r] = _mm256_setzero_si256();
                            s1[r] = _mm256_setzero_si256();
                        }
#pragma GCC unroll 4
                        for (int g = g_begin; g < g_end; ++g)
                        {
                            const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                            const __m256i aw0 = _mm256_abs_epi8(w0);
                            const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
                            const __m256i aw1 = _mm256_abs_epi8(w1);
#pragma GCC unroll 4
                            for (int r = 0; r < R; ++r)
                            {
                                const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                                s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(va, w0)));
                                s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(va, w1)));
                            }
                            pinAccPairsAVX2<R>(s0, s1);
                        }
                        const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i v0 = _mm256_madd_epi16(s0[r], ones);
                            const __m256i v1 = _mm256_madd_epi16(s1[r], ones);
                            if (first)
                            {
                                _mm256_store_si256(reinterpret_cast<__m256i *>(d_acc0[r]), v0);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(d_acc1[r]), v1);
                            }
                            else if (!last)
                            {
                                _mm256_store_si256(reinterpret_cast<__m256i *>(d_acc0[r]),
                                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_acc0[r])), v0));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(d_acc1[r]),
                                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_acc1[r])), v1));
                            }
                            else
                            {
                                d0[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_acc0[r])), v0);
                                d1[r] = _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(d_acc1[r])), v1);
                            }
                        }
                        if (!last)
                            epilogueFenceAVX2();
                    };
                    if constexpr (DotMode == SingleDotModeAVX2::S6_3wd)
                    {
                        run_span(std::integral_constant<int, 0>{}, std::integral_constant<int, 3>{}, true, false);
                        run_span(std::integral_constant<int, 3>{}, std::integral_constant<int, 6>{}, false, false);
                        run_span(std::integral_constant<int, 6>{}, std::integral_constant<int, 8>{}, false, true);
                    }
                    else
                    {
                        run_span(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{}, true, false);
                        run_span(std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{}, false, false);
                        run_span(std::integral_constant<int, 4>{}, std::integral_constant<int, 6>{}, false, false);
                        run_span(std::integral_constant<int, 6>{}, std::integral_constant<int, 8>{}, false, true);
                    }
                }
                else
                {
                    const Q8_1Block *a_blk[R];
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r) a_blk[r] = &a[r][bi];
                    alignas(32) int32_t tmp0[R][8], tmp1[R][8];
                    dotSignedPanelColdMin128AVX2<R>(blk.q, a_blk, tmp0, tmp1);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        d0[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(tmp0[r]));
                        d1[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(tmp1[r]));
                    }
                }
            }
            else // S8_8wd (IQ4_XS, IQ4_NL): split w0/aw0 and w1/aw1 halves (14 YMMs, 0 spills, full unroll).
            {
                if (__builtin_expect((tile_m128_mask & static_cast<uint8_t>(1u << bi)) == 0u, 1))
                {
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        d0[r] = _mm256_setzero_si256();
                        d1[r] = _mm256_setzero_si256();
                    }
                    const __m256i ones = _mm256_set1_epi16(1);
#if defined(__clang__)
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
                    for (int g = 0; g < 8; ++g)
                    {
                        {
                            const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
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
                            const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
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
                    dotSignedPanelColdMin128AVX2<R>(blk.q, a_blk, tmp0, tmp1);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        d0[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(tmp0[r]));
                        d1[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(tmp1[r]));
                    }
                }
            }

            epilogueFenceAVX2();
            [[maybe_unused]] int q5_sums[R];
            if constexpr (UseQ5Sum)
            {
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                    q5_sums[r] = q5::sumQ8(a[r][bi].qs);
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
                const Q8_1Block &act = a[r][bi];
                const float sa = sa_tile[r][bi];
                __m256i dot0 = d0[r];
                __m256i dot1 = d1[r];
                if constexpr (Center != 0)
                {
                    const int sum_val = UseQ5Sum ? q5_sums[r] : static_cast<int>(act.sum_qs);
                    const __m256i bias = _mm256_set1_epi32(Center * sum_val);
                    dot0 = _mm256_sub_epi32(dot0, bias);
                    dot1 = _mm256_sub_epi32(dot1, bias);
                }
                const __m256 prev0 = _mm256_load_ps(fp_buf[r][0]);
                const __m256 prev1 = _mm256_load_ps(fp_buf[r][1]);
                if constexpr (ExactMultiScaleFP)
                {
                    const __m256 va = _mm256_set1_ps(sa);
                    __m256 c0v = persistRoundedAVX2(
                        _mm256_mul_ps(persistRoundedAVX2(_mm256_mul_ps(va, s0)), _mm256_cvtepi32_ps(dot0)));
                    __m256 c1v = persistRoundedAVX2(
                        _mm256_mul_ps(persistRoundedAVX2(_mm256_mul_ps(va, s1)), _mm256_cvtepi32_ps(dot1)));
                    if constexpr (HasMin)
                    {
                        const __m256 sum_f = _mm256_set1_ps(static_cast<float>(static_cast<int>(act.sum_qs)));
                        const __m256 k0 = persistRoundedAVX2(
                            _mm256_mul_ps(persistRoundedAVX2(_mm256_mul_ps(va, _mm256_load_ps(blk.min[0]))), sum_f));
                        const __m256 k1 = persistRoundedAVX2(
                            _mm256_mul_ps(persistRoundedAVX2(_mm256_mul_ps(va, _mm256_load_ps(blk.min[1]))), sum_f));
                        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        {
                            c0v = persistRoundedAVX2(addOrderedAVX2(c0v, k0));
                            c1v = persistRoundedAVX2(addOrderedAVX2(c1v, k1));
                        }
                        else
                        {
                            c0v = persistRoundedAVX2(_mm256_add_ps(c0v, k0));
                            c1v = persistRoundedAVX2(_mm256_add_ps(c1v, k1));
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
                    _mm256_store_ps(fp_buf[r][0],
                        accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(prev0, dot0, s0, act.sum_qs, m0, sa));
                    _mm256_store_ps(fp_buf[r][1],
                        accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(prev1, dot1, s1, act.sum_qs, m1, sa));
                }
                else
                {
                    _mm256_store_ps(fp_buf[r][0],
                        accumulateSingleScaleBlockAVX2Static<Policy>(prev0, dot0, s0, sa));
                    _mm256_store_ps(fp_buf[r][1],
                        accumulateSingleScaleBlockAVX2Static<Policy>(prev1, dot1, s1, sa));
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

    template <CPUProjectionNumericalPolicy Policy, SingleDotModeAVX2 DotMode, int Center,
              bool HasMin, bool ExactMultiScaleFP, bool UseQ5Sum>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeSingleScalePanelRowsAVX2(
        const SingleScaleQuarterPanelBlockAVX2 (&panel)[4][kPanelDepth],
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const float *const *scale_ptrs,
        int strip_rows,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        PanelAccumModeAVX2 mode,
        int active_qps = 4) noexcept
    {
        constexpr bool kNeedsMin128 =
            (DotMode == SingleDotModeAVX2::S6_3wd ||
             DotMode == SingleDotModeAVX2::S6_4wd ||
             DotMode == SingleDotModeAVX2::S8_8wd);
        constexpr int kMaxTiles = (kMaxOuterBandAVX2 + 3) / 4;
        uint8_t tile_m128[kMaxTiles];
        if constexpr (kNeedsMin128)
        {
            // strip_rows <= kMaxOuterBandAVX2 from runSingleScaleStripChunkPanelAVX2; guard defensively.
            int nt = 0;
            for (int r = 0; r < strip_rows && nt < kMaxTiles; r += 4, ++nt)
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
        for (int qp = 0; qp < active_qps; ++qp)
        {
            const int col_base = qp * 16;
            int r = 0;
            int t = 0;
            for (; r + 4 <= strip_rows; r += 4, ++t)
            {
                const uint8_t m128 = kNeedsMin128 ? ((t < kMaxTiles) ? tile_m128[t] : 0xFFu) : 0u;
                consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 4>(
                    panel[qp], panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    kb_begin, dst_buf + r, col_base, mode, m128);
            }
            const int rem = strip_rows - r;
            const uint8_t rem_m128 = kNeedsMin128 ? ((t < kMaxTiles) ? tile_m128[t] : 0xFFu) : 0u;
            if (rem == 3)
                consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 3>(
                    panel[qp], panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    kb_begin, dst_buf + r, col_base, mode, rem_m128);
            else if (rem == 2)
                consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 2>(
                    panel[qp], panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    kb_begin, dst_buf + r, col_base, mode, rem_m128);
            else if (rem == 1)
                consumeSingleScaleQuarterTileAVX2<Policy, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 1>(
                    panel[qp], panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                    kb_begin, dst_buf + r, col_base, mode, rem_m128);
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
        int cols_in_chunk = kPanelChunkCols) noexcept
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
            (Kind == PanelCodebookKindAVX2::IQ2_XXS) ? SingleDotModeAVX2::S6_3wd :
            (Kind == PanelCodebookKindAVX2::IQ3_XXS) ? SingleDotModeAVX2::S6_4wd :
                                                       SingleDotModeAVX2::S8_8wd;
        constexpr int Center =
            (Kind == PanelCodebookKindAVX2::Q4_0)  ? 8  :
            (Kind == PanelCodebookKindAVX2::Q5_0)  ? 16 :
            (Kind == PanelCodebookKindAVX2::MXFP4) ? 12 :
            (Kind == PanelCodebookKindAVX2::Q2_0)  ? 1  :
            (Kind == PanelCodebookKindAVX2::IQ1_S) ? 1  :
            (Kind == PanelCodebookKindAVX2::IQ3_S) ? 16 : 0;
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

        alignas(32) SingleScaleQuarterPanelBlockAVX2 panel[4][kPanelDepth];
        const int active_qps = std::clamp((cols_in_chunk + 15) / 16, 1, 4);
        const int outer_band = chooseCodebookOuterBandAVX2(k_blocks - kb_range_start, /*is_q8_direct=*/false);
        alignas(32) float ss_part_band[kMaxOuterBandAVX2][kPanelChunkCols];
        const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        const int parts = std::max(1, k_tiles);

        // Runtime L1d/L2-adaptive outer row banding keeps out_buf in L1d and A_q8 in private L2.
        for (int r0 = 0; r0 < strip_rows; r0 += outer_band)
        {
            const int rn = std::min(outer_band, strip_rows - r0);
            const Q8_1Block *const *r_ptrs = row_ptrs + r0;
            const float *const *s_ptrs = scale_ptrs ? (scale_ptrs + r0) : nullptr;
            float (*dst_band)[kPanelChunkCols] = out_buf + r0;

            auto consume = [&](int len, int kb_begin, float (*dst)[kPanelChunkCols], PanelAccumModeAVX2 mode) {
                if (ordered)
                {
                    consumeSingleScalePanelRowsAVX2<
                        CPUProjectionNumericalPolicy::GPUAlignedExpert, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                        panel, len, r_ptrs, s_ptrs, rn, kb_begin, dst, mode, active_qps);
                }
                else
                {
                    consumeSingleScalePanelRowsAVX2<
                        CPUProjectionNumericalPolicy::BackendNative, DotMode, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                        panel, len, r_ptrs, s_ptrs, rn, kb_begin, dst, mode, active_qps);
                }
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
                            for (int c = 0; c < 64; c += 8)
                                _mm256_storeu_ps(dst_band[r] + c, addOrderedAVX2(_mm256_loadu_ps(dst_band[r] + c), z));
                    }
                    continue;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= kPanelDepth);
                if (kt == 0 || can_fold_direct)
                {
                    for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
                    {
                        const int end = std::min(kb + kPanelDepth, kb_end);
                        packSingleScalePanelAVX2<Kind>(packed, chunk, kb, end, panel);
                        const PanelAccumModeAVX2 mode = can_fold_direct
                            ? PanelAccumModeAVX2::FoldOrdered
                            : ((kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                        consume(end - kb, kb, dst_band, mode);
                    }
                }
                else
                {
                    for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
                    {
                        const int end = std::min(kb + kPanelDepth, kb_end);
                        packSingleScalePanelAVX2<Kind>(packed, chunk, kb, end, panel);
                        consume(end - kb, kb, ss_part_band,
                                (kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                    }
                    for (int r = 0; r < rn; ++r)
                    {
                        for (int c = 0; c < 64; c += 8)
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
    // Family B: Dual-Scale 16-Column Quarter-Panel (5.1-6.1 KiB per quarter)
    // =========================================================================

    enum class DualDotModeAVX2 : uint8_t
    {
        U4_2wd, ///< Unsigned [0..7]: 4 groups/half in INT16 (2 vpmaddwd/blk)
        U6_4wd, ///< Unsigned [0..63]: 2+2 groups/half in INT16 when !m128 (4 vpmaddwd/blk)
        S6_4wd, ///< Signed [-43..43] (IQ2_S, IQ2_XS): 2+2 groups/half in INT16 when !m128 (4 vpmaddwd/blk)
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

    /** @brief Decode <=8 K-blocks of Q6_K, Q3_K, Q2_K, IQ2_S, IQ2_XS, or IQ1_M into 4 quarter-panels. */
    template <PanelCodebookKindAVX2 Kind, typename PanelBlock>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void packDualScalePanelAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk,
        int kb_begin,
        int kb_end,
        PanelBlock (&panel)[4][kPanelDepth]) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        using Ops = multi_scale::SIMD<8>;
        using I = typename Ops::I;
        using F = typename Ops::F;
        using L = coded_metadata::Lanes<Ops>;
        namespace compact = multi_scale::avx2_compact;

        if constexpr (Kind == PanelCodebookKindAVX2::Q6_K)
        {
            const auto geometry = q6k_detail::q6Geometry(packed.blocks_per_row);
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

            constexpr int blocks_per_superblock = native_quantised_superblock::kBlocksPerSuperblock;
            int out_base = 0;
            for (int first = kb_begin; first < kb_end;)
            {
                const int last = first + std::min(blocks_per_superblock - first % blocks_per_superblock, kb_end - first);
                const int sb_len = last - first;
                const auto *bases = reinterpret_cast<const uint16_t *>(data + geometry.headerOffset(0, first));
                const auto *unit_sb = data + geometry.blockOffset(0, first);

                for (int s = 0; s < 8; ++s)
                {
                    const int qp = s >> 1;
                    const int sub = s & 1;
                    const int col = s * 8;
                    const int z = s >> 1;
                    const int half_in_z = s & 1;
                    const __m256 base_f32 = _mm256_cvtph_ps(_mm_load_si128(
                        reinterpret_cast<const __m128i *>(bases + col)));
                    const auto *unit = unit_sb;
                    for (int bi = 0; bi < sb_len; ++bi, unit += geometry.block_stride)
                    {
                        auto &dst = panel[qp][out_base + bi];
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
                            const uint8_t *ml_ptr = unit + 1024 + g * 64 + z * 16;
                            const uint8_t *mh_ptr = unit + 1024 + (g + 4) * 64 + z * 16;
                            uint32_t l0 = 0, l1 = 0, h0 = 0, h1 = 0;
                            std::memcpy(&l0, ml_ptr + half_in_z * 4, 4);
                            std::memcpy(&l1, ml_ptr + 8 + half_in_z * 4, 4);
                            std::memcpy(&h0, mh_ptr + half_in_z * 4, 4);
                            std::memcpy(&h1, mh_ptr + 8 + half_in_z * 4, 4);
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
            const auto w = packed.readView();
            const auto geo = w.geometry();
            const auto *root = w.interleavedBase() + geo.rowBytes() * chunk;

            int out_base = 0;
            for (int k_sb = kb_begin; k_sb < kb_end;)
            {
                const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                const int sb_len = next - k_sb;
                const auto *u_sb = root + geo.blockOffset(0, k_sb);
                const auto *hdr = root + geo.headerOffset(0, k_sb);

                for (int s = 0; s < 8; ++s)
                {
                    const int qp = s >> 1;
                    const int sub = s & 1;
                    const int col = s * 8;
                    const auto header = L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, col);
                    const auto *u = u_sb;
                    for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                    {
                        auto &dst = panel[qp][out_base + bi];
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
                                __m256i lo, hi;
                                compact::loadGridPairDirectAVX2(
                                    compact::kIQ1SGridPlus1.data(),
                                    idx_c(0), idx_c(1), idx_c(2), idx_c(3),
                                    idx_c(4), idx_c(5), idx_c(6), idx_c(7),
                                    lo, hi);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), lo);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), hi);
                            };
                            dec_q.template operator()<0>();
                            dec_q.template operator()<1>();
                            dec_q.template operator()<2>();
                            dec_q.template operator()<3>();
                            const __m256i h1v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(h16)));
                            const __m256i base_0125 = _mm256_set1_epi32(0x3e000000);
                            const __m256i one = _mm256_set1_epi32(1);
                            auto sign_delta = [&](int bit) noexcept -> __m256 {
                                const __m256i sbit = _mm256_slli_epi32(
                                    _mm256_and_si256(_mm256_srli_epi32(h1v, bit), one), 31);
                                return _mm256_castsi256_ps(_mm256_xor_si256(base_0125, sbit));
                            };
                            _mm256_store_ps(dst.extra0[sub], sign_delta(3));
                            _mm256_store_ps(dst.extra1[sub], sign_delta(7));
                            _mm256_store_ps(dst.extra2[sub], sign_delta(11));
                            _mm256_store_ps(dst.extra3[sub], sign_delta(15));
                        }
                        else // IQ2_S (13) or IQ2_XS (14): signed [-43, +43]
                        {
                            const uint8_t *const p0 = u + 0 * 256 + col * 4;
                            const uint8_t *const p1 = u + 1 * 256 + col * 4;
                            const __m256i w1_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                            const __m256i w1 = (CB == 13) ? w1_raw : compact::restoreSignParityAVX2(w1_raw);
                            const __m256i w2_raw = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                                reinterpret_cast<const __m128i *>(u + 512 + col)));
                            const __m256i w2 = (CB == 14) ? compact::restoreSignParityAVX2(w2_raw) : w2_raw;
                            uint32_t qh[8];
#pragma GCC unroll 8
                            for (int c = 0; c < 8; ++c) qh[c] = p1[c * 4];
                            const uint64_t *const table = (CB == 13) ? iq2s_grid : iq2xs_grid;
                            auto dec_q = [&]<int Q>() noexcept {
                                auto idx_c = [&](int c) noexcept -> uint32_t {
                                    uint32_t v = p0[c * 4 + Q];
                                    if constexpr (CB == 13) v |= (qh[c] << (8 - Q * 2)) & 0x300u;
                                    else v |= (qh[c] << (8 - Q)) & 0x100u;
                                    return v;
                                };
                                __m256i lo, hi;
                                compact::loadGridPairDirectAVX2(
                                    table,
                                    idx_c(0), idx_c(1), idx_c(2), idx_c(3),
                                    idx_c(4), idx_c(5), idx_c(6), idx_c(7),
                                    lo, hi);
                                constexpr int sb = 5 + Q;
                                const __m256i sw = (sb < 8) ? w1 : w2;
                                const __m256i signs = compact::repLaneByteAVX2<sb % 4>(sw);
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q][sub]), signGridSignedAVX2<0>(lo, signs));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dst.q[2 * Q + 1][sub]), signGridSignedAVX2<1>(hi, signs));
                            };
                            dec_q.template operator()<0>();
                            dec_q.template operator()<1>();
                            dec_q.template operator()<2>();
                            dec_q.template operator()<3>();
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

    /** @brief Cold exact -128-safe half-block dot for Q6_K (unsigned [0..63]) or IQ2_S/IQ2_XS (signed [-43..43]). */
    template <DualDotModeAVX2 DotMode, int R>
    LLAMINAR_AVX2_PANEL_COLD_NOINLINE void dotDualHalfColdMin128AVX2(
        const uint8_t (&q)[8][2][32],
        int g_begin,
        const Q8_1Block *const (&a_blk)[R],
        int32_t (*d_out0)[8],
        int32_t (*d_out1)[8]) noexcept
    {
        const __m256i ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            for (int g = g_begin; g < g_begin + 4; ++g)
            {
                const __m256i va = _mm256_set1_epi32(nativeActivationWord(*a_blk[r], g * 4));
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q[g][0]));
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(q[g][1]));
                if constexpr (DotMode == DualDotModeAVX2::U6_4wd)
                {
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0, va), ones));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1, va), ones));
                }
                else
                {
                    const __m256i ava = _mm256_abs_epi8(va);
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(ava, _mm256_sign_epi8(w0, va)), ones));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(ava, _mm256_sign_epi8(w1, va)), ones));
                }
            }
            _mm256_store_si256(reinterpret_cast<__m256i *>(d_out0[r]), acc0);
            _mm256_store_si256(reinterpret_cast<__m256i *>(d_out1[r]), acc1);
        }
    }

    /** @brief Zero-spill 4-row x 16-col AVX2 consumer for all 6 Dual-Scale codebooks. */
    template <bool Ordered, DualDotModeAVX2 DotMode, int Center, DualScaleExtraKindAVX2 ExtraKind,
              int R, typename PanelBlock>
    LLAMINAR_AVX2_PANEL_EXACT_INLINE inline void consumeDualScaleQuarterTileAVX2(
        const PanelBlock *qp_panel,
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const int16_t *const *low_sum_ptrs,
        const float *const *scale_ptrs,
        const int (*qsums_tile)[kPanelDepth][4],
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
        const int16_t *ls[R];
        float sa_tile[R][kPanelDepth];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
        {
            a[r] = row_ptrs[r] + kb_begin;
            ls[r] = low_sum_ptrs ? (low_sum_ptrs[r] + kb_begin) : nullptr;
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
            [[maybe_unused]] bool any_m128 = false;
            if constexpr (DotMode != DualDotModeAVX2::U4_2wd)
            {
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                    any_m128 = any_m128 || q8BlockHasInt8MinAVX2(a[r][bi]);
            }

            auto compute_half = [&](auto g_begin_c, __m256i (&d0)[R], __m256i (&d1)[R]) noexcept {
                constexpr int g_begin = decltype(g_begin_c)::value;
                if constexpr (DotMode == DualDotModeAVX2::U4_2wd)
                {
                    __m256i s0[R], s1[R];
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        s0[r] = _mm256_setzero_si256();
                        s1[r] = _mm256_setzero_si256();
                    }
#pragma GCC unroll 4
                    for (int g = g_begin; g < g_begin + 4; ++g)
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
                else // U6_4wd (Q6_K) or S6_4wd (IQ2_S, IQ2_XS)
                {
                    if (__builtin_expect(!any_m128, 1))
                    {
                        alignas(32) int32_t d_tmp0[R][8], d_tmp1[R][8];
                        auto run_pair = [&](auto p_begin_c, bool second) noexcept {
                            constexpr int p_begin = decltype(p_begin_c)::value;
                            __m256i s0[R], s1[R];
#pragma GCC unroll 4
                            for (int r = 0; r < R; ++r)
                            {
                                s0[r] = _mm256_setzero_si256();
                                s1[r] = _mm256_setzero_si256();
                            }
#pragma GCC unroll 2
                            for (int g = p_begin; g < p_begin + 2; ++g)
                            {
                                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][0]));
                                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(blk.q[g][1]));
                                if constexpr (DotMode == DualDotModeAVX2::U6_4wd)
                                {
#pragma GCC unroll 4
                                    for (int r = 0; r < R; ++r)
                                    {
                                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                                        s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                                        s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                                    }
                                }
                                else // S6_4wd: share va across w0, w1 (14 YMMs live, 0 spills!)
                                {
                                    const __m256i aw0 = _mm256_abs_epi8(w0);
                                    const __m256i aw1 = _mm256_abs_epi8(w1);
#pragma GCC unroll 4
                                    for (int r = 0; r < R; ++r)
                                    {
                                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a[r][bi], g * 4));
                                        s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(va, w0)));
                                        s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(va, w1)));
                                    }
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
                            if (!second)
                                epilogueFenceAVX2();
                        };
                        run_pair(std::integral_constant<int, g_begin>{}, false);
                        run_pair(std::integral_constant<int, g_begin + 2>{}, true);
                    }
                    else
                    {
                        const Q8_1Block *a_blk[R];
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r) a_blk[r] = &a[r][bi];
                        alignas(32) int32_t tmp0[R][8], tmp1[R][8];
                        dotDualHalfColdMin128AVX2<DotMode, R>(blk.q, g_begin, a_blk, tmp0, tmp1);
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            d0[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(tmp0[r]));
                            d1[r] = _mm256_load_si256(reinterpret_cast<const __m256i *>(tmp1[r]));
                        }
                    }
                }
            };

            // Pass 1: Low half (g = 0..3) -> compute lt[r][0..1] in L1d.
            alignas(32) float lt_buf[R][2][8];
            {
                __m256i dl0[R], dl1[R];
                compute_half(std::integral_constant<int, 0>{}, dl0, dl1);
                epilogueFenceAVX2();
                const __m256 sl0 = _mm256_load_ps(blk.scale_low[0]);
                const __m256 sl1 = _mm256_load_ps(blk.scale_low[1]);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    const int sum0 = (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
                        ? (qsums_tile[r][bi][0] + qsums_tile[r][bi][1])
                        : static_cast<int>(ls[r][bi]);
                    const __m256i c0 = (Center == 0) ? dl0[r] : _mm256_sub_epi32(dl0[r], _mm256_set1_epi32(Center * sum0));
                    const __m256i c1 = (Center == 0) ? dl1[r] : _mm256_sub_epi32(dl1[r], _mm256_set1_epi32(Center * sum0));
                    _mm256_store_ps(lt_buf[r][0], persistRoundedAVX2(_mm256_mul_ps(sl0, _mm256_cvtepi32_ps(c0))));
                    _mm256_store_ps(lt_buf[r][1], persistRoundedAVX2(_mm256_mul_ps(sl1, _mm256_cvtepi32_ps(c1))));
                }
                epilogueFenceAVX2();
            }

            // Pass 2: High half (g = 4..7) -> combine lt + ht and accumulate into fp_buf.
            {
                __m256i dh0[R], dh1[R];
                compute_half(std::integral_constant<int, 4>{}, dh0, dh1);
                epilogueFenceAVX2();
                const __m256 sh0 = _mm256_load_ps(blk.scale_high[0]);
                const __m256 sh1 = _mm256_load_ps(blk.scale_high[1]);
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    const Q8_1Block &act = a[r][bi];
                    const int sum0 = (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
                        ? (qsums_tile[r][bi][0] + qsums_tile[r][bi][1])
                        : static_cast<int>(ls[r][bi]);
                    const int sum1 = (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
                        ? (qsums_tile[r][bi][2] + qsums_tile[r][bi][3])
                        : (static_cast<int>(act.sum_qs) - sum0);
                    const __m256 act_scale = _mm256_set1_ps(sa_tile[r][bi]);

                    auto finish_sub = [&](int sub, __m256i d_hi, __m256 sh) noexcept {
                        const __m256i centered = (Center == 0)
                            ? d_hi : _mm256_sub_epi32(d_hi, _mm256_set1_epi32(Center * sum1));
                        const __m256 ht = persistRoundedAVX2(_mm256_mul_ps(sh, _mm256_cvtepi32_ps(centered)));
                        const __m256 lt = _mm256_load_ps(lt_buf[r][sub]);
                        __m256 contrib = persistRoundedAVX2(
                            _mm256_mul_ps(act_scale, persistRoundedAVX2(_mm256_add_ps(lt, ht))));
                        if constexpr (ExtraKind == DualScaleExtraKindAVX2::Q2KEmin)
                        {
                            const __m256 e0 = _mm256_load_ps(blk.extra0[sub]);
                            const __m256 e1 = _mm256_load_ps(blk.extra1[sub]);
                            const __m256 c0 = persistRoundedAVX2(_mm256_mul_ps(e0, _mm256_set1_ps(static_cast<float>(sum0))));
                            const __m256 c1 = persistRoundedAVX2(_mm256_mul_ps(e1, _mm256_set1_ps(static_cast<float>(sum1))));
                            const __m256 corr = persistRoundedAVX2(
                                _mm256_mul_ps(act_scale, persistRoundedAVX2(_mm256_add_ps(c0, c1))));
                            contrib = persistRoundedAVX2(_mm256_add_ps(contrib, corr));
                        }
                        else if constexpr (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
                        {
                            const __m256 d0v = persistRoundedAVX2(_mm256_mul_ps(_mm256_load_ps(blk.extra0[sub]), _mm256_set1_ps(static_cast<float>(qsums_tile[r][bi][0]))));
                            const __m256 d1v = persistRoundedAVX2(_mm256_mul_ps(_mm256_load_ps(blk.extra1[sub]), _mm256_set1_ps(static_cast<float>(qsums_tile[r][bi][1]))));
                            const __m256 d2v = persistRoundedAVX2(_mm256_mul_ps(_mm256_load_ps(blk.extra2[sub]), _mm256_set1_ps(static_cast<float>(qsums_tile[r][bi][2]))));
                            const __m256 d3v = persistRoundedAVX2(_mm256_mul_ps(_mm256_load_ps(blk.extra3[sub]), _mm256_set1_ps(static_cast<float>(qsums_tile[r][bi][3]))));
                            const __m256 sl = _mm256_load_ps(blk.scale_low[sub]);
                            const __m256 c0 = persistRoundedAVX2(_mm256_mul_ps(persistRoundedAVX2(_mm256_add_ps(d0v, d1v)), sl));
                            const __m256 c1 = persistRoundedAVX2(_mm256_mul_ps(persistRoundedAVX2(_mm256_add_ps(d2v, d3v)), sh));
                            const __m256 corr = persistRoundedAVX2(
                                _mm256_mul_ps(act_scale, persistRoundedAVX2(_mm256_add_ps(c0, c1))));
                            contrib = persistRoundedAVX2(_mm256_add_ps(contrib, corr));
                        }
                        const __m256 prev = _mm256_load_ps(fp_buf[r][sub]);
                        _mm256_store_ps(fp_buf[r][sub],
                            Ordered ? addOrderedAVX2(prev, contrib) : _mm256_add_ps(prev, contrib));
                    };
                    finish_sub(0, dh0[r], sh0);
                    finish_sub(1, dh1[r], sh1);
                }
                epilogueFenceAVX2();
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
                _mm256_storeu_ps(dst_buf[r] + col_base + 0, Ordered ? addOrderedAVX2(prev0, cur0) : _mm256_add_ps(prev0, cur0));
                _mm256_storeu_ps(dst_buf[r] + col_base + 8, Ordered ? addOrderedAVX2(prev1, cur1) : _mm256_add_ps(prev1, cur1));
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

    struct alignas(32) IQ1MQuarterSumsRowAVX2
    {
        int qs[kPanelDepth][4];
    };

    template <bool Ordered, DualDotModeAVX2 DotMode, int Center, DualScaleExtraKindAVX2 ExtraKind, typename PanelBlock>
    LLAMINAR_AVX2_PANEL_EXACT_NOINLINE void consumeDualScalePanelRowsAVX2(
        const PanelBlock (&panel)[4][kPanelDepth],
        int panel_len,
        const Q8_1Block *const *row_ptrs,
        const int16_t *const *low_sum_ptrs,
        const float *const *scale_ptrs,
        int strip_rows,
        int kb_begin,
        float (*dst_buf)[kPanelChunkCols],
        PanelAccumModeAVX2 mode,
        int active_qps = 4) noexcept
    {
        const int (*qsums_base)[kPanelDepth][4] = nullptr;
        if constexpr (ExtraKind == DualScaleExtraKindAVX2::IQ1MSigns)
        {
            thread_local std::vector<IQ1MQuarterSumsRowAVX2> qsums_strip;
            if (qsums_strip.size() < static_cast<size_t>(strip_rows))
                qsums_strip.resize(static_cast<size_t>(strip_rows));
            for (int r = 0; r < strip_rows; ++r)
            {
                const Q8_1Block *a_row = row_ptrs[r] + kb_begin;
                for (int bi = 0; bi < panel_len; ++bi)
                {
                    const auto qs = activationQuarterSums(a_row[bi].qs);
                    qsums_strip[static_cast<size_t>(r)].qs[bi][0] = qs[0];
                    qsums_strip[static_cast<size_t>(r)].qs[bi][1] = qs[1];
                    qsums_strip[static_cast<size_t>(r)].qs[bi][2] = qs[2];
                    qsums_strip[static_cast<size_t>(r)].qs[bi][3] = qs[3];
                }
            }
            qsums_base = reinterpret_cast<const int (*)[kPanelDepth][4]>(qsums_strip.data());
        }
        for (int qp = 0; qp < active_qps; ++qp)
        {
            const int col_base = qp * 16;
            int r = 0;
            for (; r + 4 <= strip_rows; r += 4)
            {
                consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, 4>(
                    panel[qp], panel_len, row_ptrs + r,
                    low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs ? (scale_ptrs + r) : nullptr,
                    qsums_base ? (qsums_base + r) : nullptr,
                    kb_begin, dst_buf + r, col_base, mode);
            }
            const int rem = strip_rows - r;
            if (rem == 3)
                consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, 3>(
                    panel[qp], panel_len, row_ptrs + r,
                    low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs ? (scale_ptrs + r) : nullptr,
                    qsums_base ? (qsums_base + r) : nullptr,
                    kb_begin, dst_buf + r, col_base, mode);
            else if (rem == 2)
                consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, 2>(
                    panel[qp], panel_len, row_ptrs + r,
                    low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs ? (scale_ptrs + r) : nullptr,
                    qsums_base ? (qsums_base + r) : nullptr,
                    kb_begin, dst_buf + r, col_base, mode);
            else if (rem == 1)
                consumeDualScaleQuarterTileAVX2<Ordered, DotMode, Center, ExtraKind, 1>(
                    panel[qp], panel_len, row_ptrs + r,
                    low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs ? (scale_ptrs + r) : nullptr,
                    qsums_base ? (qsums_base + r) : nullptr,
                    kb_begin, dst_buf + r, col_base, mode);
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
        int cols_in_chunk = kPanelChunkCols) noexcept
    {
        constexpr DualDotModeAVX2 DotMode =
            (Kind == PanelCodebookKindAVX2::Q6_K) ? DualDotModeAVX2::U6_4wd :
            (Kind == PanelCodebookKindAVX2::IQ2_S ||
             Kind == PanelCodebookKindAVX2::IQ2_XS) ? DualDotModeAVX2::S6_4wd :
                                                      DualDotModeAVX2::U4_2wd;
        constexpr int Center =
            (Kind == PanelCodebookKindAVX2::Q6_K)  ? 32 :
            (Kind == PanelCodebookKindAVX2::Q3_K)  ? 4  :
            (Kind == PanelCodebookKindAVX2::IQ1_M) ? 1  : 0;
        constexpr DualScaleExtraKindAVX2 ExtraKind =
            (Kind == PanelCodebookKindAVX2::Q2_K)  ? DualScaleExtraKindAVX2::Q2KEmin :
            (Kind == PanelCodebookKindAVX2::IQ1_M) ? DualScaleExtraKindAVX2::IQ1MSigns :
                                                     DualScaleExtraKindAVX2::None;
        using PanelBlock = std::conditional_t<
            ExtraKind == DualScaleExtraKindAVX2::None,
            DualScaleQuarterPanelBlockAVX2,
            DualScaleExtraQuarterPanelBlockAVX2>;

        alignas(32) PanelBlock panel[4][kPanelDepth];
        const int active_qps = std::clamp((cols_in_chunk + 15) / 16, 1, 4);
        const int outer_band = chooseCodebookOuterBandAVX2(k_blocks - kb_range_start, /*is_q8_direct=*/false);
        alignas(32) float ds_part_band[kMaxOuterBandAVX2][kPanelChunkCols];
        thread_local std::vector<int16_t> fallback_low_sums;
        thread_local std::vector<const int16_t *> fallback_low_ptrs;

        const int16_t *const *eff_low_ptrs = low_sum_ptrs;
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

        const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        const int parts = std::max(1, k_tiles);

        // Runtime L1d/L2-adaptive outer row banding keeps out_buf in L1d and A_q8 in private L2.
        for (int r0 = 0; r0 < strip_rows; r0 += outer_band)
        {
            const int rn = std::min(outer_band, strip_rows - r0);
            const Q8_1Block *const *r_ptrs = row_ptrs + r0;
            const int16_t *const *l_ptrs = eff_low_ptrs ? (eff_low_ptrs + r0) : nullptr;
            const float *const *s_ptrs = scale_ptrs ? (scale_ptrs + r0) : nullptr;
            float (*dst_band)[kPanelChunkCols] = out_buf + r0;

            auto consume = [&](int len, int kb_begin, float (*dst)[kPanelChunkCols], PanelAccumModeAVX2 mode) {
                if (ordered)
                    consumeDualScalePanelRowsAVX2<true, DotMode, Center, ExtraKind>(
                        panel, len, r_ptrs, l_ptrs, s_ptrs, rn, kb_begin, dst, mode, active_qps);
                else
                    consumeDualScalePanelRowsAVX2<false, DotMode, Center, ExtraKind>(
                        panel, len, r_ptrs, l_ptrs, s_ptrs, rn, kb_begin, dst, mode, active_qps);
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
                            for (int c = 0; c < 64; c += 8)
                                _mm256_storeu_ps(dst_band[r] + c, addOrderedAVX2(_mm256_loadu_ps(dst_band[r] + c), z));
                    }
                    continue;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= kPanelDepth);
                if (kt == 0 || can_fold_direct)
                {
                    for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
                    {
                        const int end = std::min(kb + kPanelDepth, kb_end);
                        packDualScalePanelAVX2<Kind>(packed, chunk, kb, end, panel);
                        const PanelAccumModeAVX2 mode = can_fold_direct
                            ? PanelAccumModeAVX2::FoldOrdered
                            : ((kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                        consume(end - kb, kb, dst_band, mode);
                    }
                }
                else
                {
                    for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
                    {
                        const int end = std::min(kb + kPanelDepth, kb_end);
                        packDualScalePanelAVX2<Kind>(packed, chunk, kb, end, panel);
                        consume(end - kb, kb, ds_part_band,
                                (kb > kb_start) ? PanelAccumModeAVX2::Accumulate : PanelAccumModeAVX2::Write);
                    }
                    for (int r = 0; r < rn; ++r)
                    {
                        for (int c = 0; c < 64; c += 8)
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
        int cols_in_chunk = kPanelChunkCols) noexcept
    {
        switch (classifyCodebookPanelAVX2(packed))
        {
        case PanelCodebookKindAVX2::Q8_Direct:
            runQ8DirectStripChunkPanelAVX2(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q4_K:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q4_K>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q5_K:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q5_K>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ4_XS:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ4_XS>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ4_NL:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ4_NL>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q4_0:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q4_0>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q4_1:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q4_1>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::MXFP4:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::MXFP4>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q2_0:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q2_0>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q5_0:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q5_0>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q5_1:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q5_1>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ3_S:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ3_S>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ3_XXS:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ3_XXS>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ2_XXS:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ2_XXS>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ1_S:
            runSingleScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ1_S>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q6_K:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q6_K>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q3_K:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q3_K>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::Q2_K:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::Q2_K>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ2_S:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ2_S>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ2_XS:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ2_XS>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk);
            return true;
        case PanelCodebookKindAVX2::IQ1_M:
            runDualScaleStripChunkPanelAVX2<PanelCodebookKindAVX2::IQ1_M>(
                packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs, kb_range_start, cols_in_chunk);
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
        int total_m_rows = 0) noexcept
    {
        if (band_rows <= 0 || cols_in_chunk <= 0)
            return;
        thread_local std::vector<const Q8_1Block *> row_ptrs;
        thread_local std::vector<const int16_t *> low_ptrs;
        thread_local std::vector<const float *> scale_ptrs;
        thread_local std::vector<AlignedPanelChunkRowAVX2> out_buf;

        const size_t rows_sz = static_cast<size_t>(band_rows);
        const size_t kb_stride = static_cast<size_t>(k_blocks);
        if (row_ptrs.size() < rows_sz)
            row_ptrs.resize(rows_sz);
        if (low_band && low_ptrs.size() < rows_sz)
            low_ptrs.resize(rows_sz);
        if (scale_band && scale_ptrs.size() < rows_sz)
            scale_ptrs.resize(rows_sz);
        if (out_buf.size() < rows_sz)
            out_buf.resize(rows_sz);

        for (int r = 0; r < band_rows; ++r)
        {
            const size_t off = static_cast<size_t>(r) * kb_stride;
            row_ptrs[static_cast<size_t>(r)] = A_q8_band + off;
            if (low_band)
                low_ptrs[static_cast<size_t>(r)] = low_band + off;
            if (scale_band)
                scale_ptrs[static_cast<size_t>(r)] = scale_band + off;
        }

        auto *out_rows = reinterpret_cast<float (*)[kPanelChunkCols]>(out_buf.data());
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
            cols_in_chunk);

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
        int kb_end) noexcept
    {
        return runCodebookStripChunkPanelAVX2(
            packed, row_ptrs, strip_rows, out_buf, chunk, kb_end, 1, kb_end - kb_start,
            nullptr, nullptr, kb_start);
    }

#undef LLAMINAR_AVX2_PANEL_EXACT_NOINLINE
#undef LLAMINAR_AVX2_PANEL_EXACT_INLINE
#undef LLAMINAR_AVX2_PANEL_COLD_NOINLINE
} // namespace llaminar2::cpu::native_quantised::codebook_panels_avx2

#endif // __AVX2__
