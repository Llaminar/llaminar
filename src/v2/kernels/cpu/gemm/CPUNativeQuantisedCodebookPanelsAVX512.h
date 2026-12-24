/**
 * @file CPUNativeQuantisedCodebookPanelsAVX512.h
 * @brief Decode-once L1d-resident AVX-512 VNNI prefill panels for all non-Q8 NativeQuantised codebooks.
 *
 * Unpacks each <=8-block K slice once into a cache-resident L1d panel and reuses decoded weights
 * and reconstructed FP32 scales across all rows of a prefill strip or dense band with zero ZMM
 * spills and 0-ULP bit-exact serial M=1 equivalence under both GPUAlignedExpert and BackendNative
 * numerical policies:
 *
 * - Family A (Single-Scale Half-Panel, 9.2 KiB per 32-col half-panel, 6-row x 2-ZMM VNNI):
 *   Q4_K (5), Q5_K (7), IQ4_XS (4/SourceScale), IQ4_NL (4/NibbleLUT), Q4_0 (0), Q4_1 (5/NibbleLUT),
 *   Q5_0 (6), Q5_1 (6/asym), IQ3_S (11), IQ3_XXS (12), IQ2_XXS (15), IQ1_S (16).
 * - Family B (Dual-Scale Full-Panel, 20-24 KiB per 64-col full-panel, 6-row x 4-ZMM VNNI):
 *   Q6_K (8), Q3_K (9), Q2_K (10), IQ2_S (13), IQ2_XS (14), IQ1_M (17).
 *
 * Shared between dense prefill (`CPUNativeQuantisedGemmKernel.cpp`) and grouped MoE / shared-expert
 * prefill (`CPUNativeQuantisedGroupedMoE.cpp`). Strictly compiled under AVX-512F + BW + VNNI only.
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
#include <vector>

#include "CPUNativeAVX2Gemv.h"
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
        inline constexpr int kPanelChunkCols = 64;
        inline constexpr int kPanelDepth = 8;

        struct alignas(64) AlignedPanelChunkRow
        {
            float v[kPanelChunkCols];
        };

        /** @brief Enumerate exact compile-time codebook panel specialization kinds. */
        enum class PanelCodebookKind : uint8_t
        {
            None = 0,
            // Family A: Single-scale 32-col half-panel (9.2 KiB, 6-row x 2-ZMM VNNI)
            Q4_K,
            Q5_K,
            IQ4_XS,
            IQ4_NL,
            Q4_0,
            Q4_1,
            Q5_0,
            Q5_1,
            IQ3_S,
            IQ3_XXS,
            IQ2_XXS,
            IQ1_S,
            // Family B: Dual-scale 64-col full-panel (20-24 KiB, 6-row x 4-ZMM VNNI)
            Q6_K,
            Q3_K,
            Q2_K,
            IQ2_S,
            IQ2_XS,
            IQ1_M,
        };

        /** @brief Classify a prepared matrix into its exact AVX-512 panel family. */
        [[nodiscard]] inline PanelCodebookKind classifyCodebookPanelAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            if (p.usesQ6KNativeDualScale())
                return PanelCodebookKind::Q6_K;
            switch (p.encoding)
            {
            case CPUNativeQuantisedEncoding::Q4KSuperblockCoded:
                return PanelCodebookKind::Q4_K;
            case CPUNativeQuantisedEncoding::NibbleLUTSourceScale:
                if (p.codebook_id == 4)
                    return PanelCodebookKind::IQ4_XS;
                return PanelCodebookKind::None;
            case CPUNativeQuantisedEncoding::NibbleLUT:
                if (p.scaleEncoding() != CPUNativeQuantisedScaleEncoding::FP16)
                    return PanelCodebookKind::None;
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

        /** @brief Minimum strip row count where unpacking into a panel outperforms direct register-tiled GEMV. */
        [[nodiscard]] inline int codebookPanelMinPrefillRowsAVX512(
            const CPUNativeQuantisedPackedWeights &p) noexcept
        {
            switch (classifyCodebookPanelAVX512(p))
            {
            case PanelCodebookKind::Q6_K:
            case PanelCodebookKind::Q3_K:
            case PanelCodebookKind::Q2_K:
            case PanelCodebookKind::IQ3_S:
            case PanelCodebookKind::IQ3_XXS:
            case PanelCodebookKind::IQ2_S:
            case PanelCodebookKind::IQ2_XS:
            case PanelCodebookKind::IQ2_XXS:
            case PanelCodebookKind::IQ1_S:
            case PanelCodebookKind::IQ1_M:
                return 3;
            case PanelCodebookKind::Q4_K:
            case PanelCodebookKind::Q5_K:
            case PanelCodebookKind::IQ4_XS:
            case PanelCodebookKind::IQ4_NL:
            case PanelCodebookKind::Q4_0:
            case PanelCodebookKind::Q4_1:
            case PanelCodebookKind::Q5_0:
            case PanelCodebookKind::Q5_1:
                return 4;
            default:
                return 0x7fffffff;
            }
        }

        // =====================================================================
        // Family A: Single-Scale 32-Column Half-Panel (9.2 KiB per half-panel)
        // =====================================================================

        struct alignas(64) SingleScaleHalfPanelBlockAVX512
        {
            alignas(64) uint8_t q[8][2][64]; ///< [group 0..7][z_in_half 0..1][64 unsigned bytes]
            alignas(64) float scale[2][16];  ///< [z_in_half 0..1][16 FP32 scales]
            alignas(64) float min[2][16];    ///< [z_in_half 0..1][16 FP32 mins (used when HasMin)]
        };

        /**
         * @brief Decode one <=8-block slice of any Family A codebook into two 9.2 KiB half-panels.
         *
         * Outer loop over z=0..3 keeps at most one superblock header / LUT live across blocks so
         * the packer executes with zero ZMM spills across all 12 Family A codebooks.
         */
        template <PanelCodebookKind Kind>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void packSingleScalePanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int kb_begin,
            int kb_end,
            SingleScaleHalfPanelBlockAVX512 (&panel)[2][kPanelDepth]) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            using Ops = multi_scale::SIMD<16>;
            using I = typename Ops::I;
            using L = coded_metadata::Lanes<Ops>;

            if constexpr (Kind == PanelCodebookKind::Q4_0 ||
                          Kind == PanelCodebookKind::Q4_1 ||
                          Kind == PanelCodebookKind::IQ4_NL ||
                          Kind == PanelCodebookKind::Q5_0 ||
                          Kind == PanelCodebookKind::Q5_1)
            {
                const __m512i mask_0F = _mm512_set1_epi8(0x0F);
                const __m512i iq4_lut = _mm512_xor_si512(
                    _mm512_broadcast_i32x4(_mm_load_si128(
                        reinterpret_cast<const __m128i *>(avx2_luts::IQ4_NL_DECODE_LUT))),
                    _mm512_set1_epi8(-128));
                const uint8_t *const base = packed.interleavedBase();
                const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
                const size_t chunk_origin = static_cast<size_t>(chunk) * static_cast<size_t>(packed.blocks_per_row);
                const size_t data_off = static_cast<size_t>(packed.data_stride);
                const int len = kb_end - kb_begin;

                for (int z = 0; z < 4; ++z)
                {
                    const int zh = z >> 1;
                    const int zl = z & 1;
                    const int col = z * 16;
                    for (int bi = 0; bi < len; ++bi)
                    {
                        const int kb = kb_begin + bi;
                        const uint8_t *const u = base + (chunk_origin + static_cast<size_t>(kb)) * block_stride;
                        auto &dst = panel[zh][bi];
                        for (int g = 0; g < 4; ++g)
                        {
                            if constexpr (Kind == PanelCodebookKind::Q5_0 || Kind == PanelCodebookKind::Q5_1)
                            {
                                auto [l, h] = q5::decode16(u, col, g);
                                std::memcpy(dst.q[g][zl], &l, 64);
                                std::memcpy(dst.q[g + 4][zl], &h, 64);
                            }
                            else
                            {
                                const __m512i raw = _mm512_loadu_si512(u + static_cast<size_t>(g) * 256u + static_cast<size_t>(col) * 4u);
                                __m512i lo = _mm512_and_si512(raw, mask_0F);
                                __m512i hi = _mm512_and_si512(_mm512_srli_epi16(raw, 4), mask_0F);
                                if constexpr (Kind == PanelCodebookKind::IQ4_NL)
                                {
                                    lo = _mm512_shuffle_epi8(iq4_lut, lo);
                                    hi = _mm512_shuffle_epi8(iq4_lut, hi);
                                }
                                _mm512_store_si512(dst.q[g][zl], lo);
                                _mm512_store_si512(dst.q[g + 4][zl], hi);
                            }
                        }
                        const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(reinterpret_cast<const uint16_t *>(u + data_off) + col)));
                        _mm512_store_ps(dst.scale[zl], sc);
                        if constexpr (Kind == PanelCodebookKind::Q4_1 || Kind == PanelCodebookKind::Q5_1)
                        {
                            const __m512 mn = _mm512_cvtph_ps(_mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(packed.chunkMins(chunk, kb) + col)));
                            _mm512_store_ps(dst.min[zl], mn);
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

                const auto w = packed.readView();
                const auto geo = w.geometry();
                const auto *root = w.interleavedBase() + geo.rowBytes() * chunk;

                const __m512i iq4_lut = _mm512_xor_si512(
                    _mm512_broadcast_i32x4(_mm_load_si128(
                        reinterpret_cast<const __m128i *>(avx2_luts::IQ4_NL_DECODE_LUT))),
                    _mm512_set1_epi8(-128));

                int out_base = 0;
                for (int k_sb = kb_begin; k_sb < kb_end;)
                {
                    const int next = std::min(kb_end, static_cast<int>(geo.superblockEnd(k_sb)));
                    const int sb_len = next - k_sb;
                    const auto *u_sb = root + geo.blockOffset(0, k_sb);
                    const auto *hdr = root + geo.headerOffset(0, k_sb);

                    for (int z = 0; z < 4; ++z)
                    {
                        const int zh = z >> 1;
                        const int zl = z & 1;
                        const int col = z * 16;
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
                            auto &dst = panel[zh][out_base + bi];
                            if constexpr (Kind == PanelCodebookKind::Q4_K ||
                                          Kind == PanelCodebookKind::Q5_K ||
                                          Kind == PanelCodebookKind::IQ4_XS)
                            {
                                for (int g = 0; g < 4; ++g)
                                {
                                    const I raw = multi_scale::load<I>(u + g * 256 + col * 4);
                                    I low = raw & 0x0f0f0f0f;
                                    I high = (raw >> 4) & 0x0f0f0f0f;
                                    if constexpr (Kind == PanelCodebookKind::IQ4_XS)
                                    {
                                        low = std::bit_cast<I>(_mm512_shuffle_epi8(iq4_lut, std::bit_cast<__m512i>(low)));
                                        high = std::bit_cast<I>(_mm512_shuffle_epi8(iq4_lut, std::bit_cast<__m512i>(high)));
                                    }
                                    else if constexpr (Kind == PanelCodebookKind::Q5_K)
                                    {
                                        const auto b_lo = multi_scale::load<std::uint64_t>(u + 1024 + g * 32 + col / 2);
                                        const auto b_hi = multi_scale::load<std::uint64_t>(u + 1024 + (g + 4) * 32 + col / 2);
                                        low |= std::bit_cast<I>(_mm512_maskz_set1_epi8(b_lo, 16));
                                        high |= std::bit_cast<I>(_mm512_maskz_set1_epi8(b_hi, 16));
                                    }
                                    std::memcpy(dst.q[g][zl], &low, 64);
                                    std::memcpy(dst.q[g + 4][zl], &high, 64);
                                }
                            }
                            else if constexpr (Kind == PanelCodebookKind::IQ3_S)
                            {
#pragma GCC unroll 1
                                for (int g = 0; g < 8; ++g)
                                {
                                    const I wv = multi_scale::decodeIQ3SGroup<16, Ops>(u, col, g);
                                    std::memcpy(dst.q[g][zl], &wv, 64);
                                }
                            }
                            else if constexpr (Kind == PanelCodebookKind::IQ3_XXS)
                            {
                                const I w0 = multi_scale::payloadWord<12, Ops>(u, 0, col);
                                const I w1 = multi_scale::payloadWord<12, Ops>(u, 1, col);
                                const I w2 = multi_scale::payloadWord<12, Ops>(u, 2, col);
                                auto decode_q = [&]<int Q>() {
                                    const I wq = (Q < 2) ? w0 : w1;
                                    const I idx_e = (wq >> (8 * ((2 * Q) % 4))) & 255;
                                    const I idx_o = (wq >> (8 * ((2 * Q + 1) % 4))) & 255;
                                    const I signs = Ops::template repeatByte<Q>(w2);
                                    I lo, hi, unused;
                                    Ops::gridPair(llaminar2::iq3xxs_grid64, idx_e, lo, unused);
                                    Ops::gridPair(llaminar2::iq3xxs_grid64, idx_o, hi, unused);
                                    lo = Ops::template signGrid<0>(lo, signs) ^ static_cast<int>(0x80808080u);
                                    hi = Ops::template signGrid<1>(hi, signs) ^ static_cast<int>(0x80808080u);
                                    std::memcpy(dst.q[2 * Q][zl], &lo, 64);
                                    std::memcpy(dst.q[2 * Q + 1][zl], &hi, 64);
                                };
                                decode_q.template operator()<0>();
                                decode_q.template operator()<1>();
                                decode_q.template operator()<2>();
                                decode_q.template operator()<3>();
                            }
                            else // IQ2_XXS (15) or IQ1_S (16)
                            {
                                const I w0 = multi_scale::payloadWord<CB, Ops>(u, 0, col);
                                const I w1 = multi_scale::payloadWord<CB, Ops>(u, 1, col);
                                const uint64_t *const table = (CB == 16)
                                    ? llaminar2::iq1s_grid
                                    : llaminar2::iq2xxs_grid;
                                auto decode_q = [&]<int Q>() {
                                    I index = (w0 >> (Q * 8)) & 255;
                                    if constexpr (CB == 16)
                                        index |= ((w1 & 0xFFFF) >> (3 * Q) & 7) << 8;
                                    I lo, hi;
                                    Ops::gridPair(table, index, lo, hi);
                                    if constexpr (CB == 15)
                                    {
                                        const I signs = Ops::template repeatByte<Q>(w1);
                                        lo = Ops::template signGrid<0>(lo, signs);
                                        hi = Ops::template signGrid<1>(hi, signs);
                                    }
                                    lo ^= static_cast<int>(0x80808080u);
                                    hi ^= static_cast<int>(0x80808080u);
                                    std::memcpy(dst.q[2 * Q][zl], &lo, 64);
                                    std::memcpy(dst.q[2 * Q + 1][zl], &hi, 64);
                                };
                                decode_q.template operator()<0>();
                                decode_q.template operator()<1>();
                                decode_q.template operator()<2>();
                                decode_q.template operator()<3>();
                            }

                            // Scale (and optional additive min) reconstruction — exact 0-ULP contract.
                            if constexpr (Kind == PanelCodebookKind::Q4_K || Kind == PanelCodebookKind::Q5_K)
                            {
                                const auto factors = coded_metadata::reconstruct<5, Ops>(
                                    L::template code<CB>(u + data_off, col), {d_vec, min_vec});
                                std::memcpy(dst.scale[zl], &factors.primary, 64);
                                std::memcpy(dst.min[zl], &factors.secondary, 64);
                            }
                            else if constexpr (Kind == PanelCodebookKind::IQ4_XS)
                            {
                                const auto sc = coded_metadata::sourceScaleFactors<meta_cb, Ops>(
                                    L::template code<meta_cb>(u + data_off, col), d_vec).primary;
                                std::memcpy(dst.scale[zl], &sc, 64);
                            }
                            else if constexpr (Kind == PanelCodebookKind::IQ3_S)
                            {
                                const auto code = multi_scale::compactCode<11, Ops>(u, static_cast<int>(data_off), col);
                                const auto sc = multi_scale::iq3sSourceScale<Ops>(code, header);
                                std::memcpy(dst.scale[zl], &sc, 64);
                            }
                            else // IQ3_XXS (12), IQ2_XXS (15), IQ1_S (16)
                            {
                                const auto code = multi_scale::compactCode<CB, Ops>(u, static_cast<int>(data_off), col);
                                const auto factors = coded_metadata::reconstruct<static_cast<uint8_t>(CB), Ops>(code, header);
                                std::memcpy(dst.scale[zl], &factors.primary, 64);
                                if constexpr (Kind == PanelCodebookKind::IQ1_S)
                                    std::memcpy(dst.min[zl], &factors.secondary, 64);
                            }
                        }
                    }
                    out_base += sb_len;
                    k_sb = next;
                }
            }
        }

        /**
         * @brief Zero-spill 6-row x 2-ZMM VNNI consumer for all 12 Family A codebooks.
         *
         * Keeps 12 FP32 + 12 INT32 accumulators + 2 W + 1 X = 27 ZMMs strictly in registers
         * (zero stack spills) while consuming a 9.2 KiB L1d-resident half-panel.
         */
        template <CPUProjectionNumericalPolicy Policy, int Center, bool HasMin,
                  bool ExactMultiScaleFP, bool UseQ5Sum, int R>
#if defined(__GNUC__) && !defined(__clang__)
        [[gnu::always_inline]] __attribute__((optimize("fp-contract=off", "no-associative-math")))
#endif
        inline void consumeSingleScaleHalfPanelTileAVX512(
            const SingleScaleHalfPanelBlockAVX512 *half_panel,
            int panel_len,
            const Q8_1Block *const *row_ptrs,
            const float *const *scale_ptrs,
            int kb_begin,
            float (*dst_buf)[kPanelChunkCols],
            int col_base,
            PanelAccumMode mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(R >= 1 && R <= 6);
            const Q8_1Block *a[R];
            const float *sp[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                a[r] = row_ptrs[r] + kb_begin;
                sp[r] = scale_ptrs ? (scale_ptrs[r] + kb_begin) : nullptr;
            }
            const bool load_init = (mode == PanelAccumMode::Accumulate);
            const int c0 = col_base;
            const int c1 = col_base + 16;

            __m512 fp0[R], fp1[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                fp0[r] = load_init ? _mm512_loadu_ps(dst_buf[r] + c0) : _mm512_setzero_ps();
                fp1[r] = load_init ? _mm512_loadu_ps(dst_buf[r] + c1) : _mm512_setzero_ps();
            }

            for (int bi = 0; bi < panel_len; ++bi)
            {
                const auto &blk = half_panel[bi];
                __m512i d0[R], d1[R];
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    d0[r] = _mm512_setzero_si512();
                    d1[r] = _mm512_setzero_si512();
                }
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
                [[maybe_unused]] int q5_sums[R];
                if constexpr (UseQ5Sum)
                {
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                        q5_sums[r] = q5::sumQ8(a[r][bi].qs);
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
                    const Q8_1Block &act = a[r][bi];
                    const float sa = sp[r] ? sp[r][bi] : nativeQuantisedFP16ScaleToFP32(act.d);
                    __m512i dot0 = d0[r];
                    __m512i dot1 = d1[r];
                    if constexpr (Center != 0)
                    {
                        const int sum_val = UseQ5Sum ? q5_sums[r] : static_cast<int>(act.sum_qs);
                        const __m512i bias = _mm512_set1_epi32(Center * sum_val);
                        dot0 = _mm512_sub_epi32(dot0, bias);
                        dot1 = _mm512_sub_epi32(dot1, bias);
                    }
                    if constexpr (ExactMultiScaleFP)
                    {
                        // Exact match to multi_scale::rowsProgram (fp-contract=off on BOTH policies).
                        const __m512 va = _mm512_set1_ps(sa);
                        __m512 c0v = persistRoundedAVX512(
                            _mm512_mul_ps(persistRoundedAVX512(_mm512_mul_ps(va, s0)), _mm512_cvtepi32_ps(dot0)));
                        __m512 c1v = persistRoundedAVX512(
                            _mm512_mul_ps(persistRoundedAVX512(_mm512_mul_ps(va, s1)), _mm512_cvtepi32_ps(dot1)));
                        if constexpr (HasMin)
                        {
                            // Load blk.min directly from L1d inside the row loop so 0 ZMMs spill at R=6.
                            const __m512 sum_f = _mm512_set1_ps(static_cast<float>(static_cast<int>(act.sum_qs)));
                            const __m512 k0 = persistRoundedAVX512(
                                _mm512_mul_ps(persistRoundedAVX512(_mm512_mul_ps(va, _mm512_load_ps(blk.min[0]))), sum_f));
                            const __m512 k1 = persistRoundedAVX512(
                                _mm512_mul_ps(persistRoundedAVX512(_mm512_mul_ps(va, _mm512_load_ps(blk.min[1]))), sum_f));
                            if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                            {
                                c0v = persistRoundedAVX512(addOrderedAVX512(c0v, k0));
                                c1v = persistRoundedAVX512(addOrderedAVX512(c1v, k1));
                            }
                            else
                            {
                                c0v = persistRoundedAVX512(_mm512_add_ps(c0v, k0));
                                c1v = persistRoundedAVX512(_mm512_add_ps(c1v, k1));
                            }
                        }
                        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        {
                            fp0[r] = addOrderedAVX512(fp0[r], c0v);
                            fp1[r] = addOrderedAVX512(fp1[r], c1v);
                        }
                        else
                        {
                            fp0[r] = _mm512_add_ps(fp0[r], c0v);
                            fp1[r] = _mm512_add_ps(fp1[r], c1v);
                        }
                    }
                    else if constexpr (HasMin)
                    {
                        fp0[r] = accumulateCorrectedSingleScaleBlockAVX512(fp0[r], dot0, s0, act.sum_qs, m0, sa, Policy);
                        fp1[r] = accumulateCorrectedSingleScaleBlockAVX512(fp1[r], dot1, s1, act.sum_qs, m1, sa, Policy);
                    }
                    else
                    {
                        fp0[r] = accumulateSingleScaleBlockAVX512(fp0[r], dot0, s0, sa, Policy);
                        fp1[r] = accumulateSingleScaleBlockAVX512(fp1[r], dot1, s1, sa, Policy);
                    }
                }
            }

            if (mode == PanelAccumMode::FoldOrdered)
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    const __m512 prev0 = _mm512_loadu_ps(dst_buf[r] + c0);
                    const __m512 prev1 = _mm512_loadu_ps(dst_buf[r] + c1);
                    if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        _mm512_storeu_ps(dst_buf[r] + c0, addOrderedAVX512(prev0, fp0[r]));
                        _mm512_storeu_ps(dst_buf[r] + c1, addOrderedAVX512(prev1, fp1[r]));
                    }
                    else
                    {
                        _mm512_storeu_ps(dst_buf[r] + c0, _mm512_add_ps(prev0, fp0[r]));
                        _mm512_storeu_ps(dst_buf[r] + c1, _mm512_add_ps(prev1, fp1[r]));
                    }
                }
            }
            else
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    _mm512_storeu_ps(dst_buf[r] + c0, fp0[r]);
                    _mm512_storeu_ps(dst_buf[r] + c1, fp1[r]);
                }
            }
        }

        template <CPUProjectionNumericalPolicy Policy, int Center, bool HasMin,
                  bool ExactMultiScaleFP, bool UseQ5Sum>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void consumeSingleScalePanelRowsAVX512(
            const SingleScaleHalfPanelBlockAVX512 (&panel)[2][kPanelDepth],
            int panel_len,
            const Q8_1Block *const *row_ptrs,
            const float *const *scale_ptrs,
            int strip_rows,
            int kb_begin,
            float (*dst_buf)[kPanelChunkCols],
            PanelAccumMode mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            for (int zh = 0; zh < 2; ++zh)
            {
                const int col_base = zh * 32;
                int r = 0;
                for (; r + 6 <= strip_rows; r += 6)
                {
                    consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 6>(
                        panel[zh], panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                        kb_begin, dst_buf + r, col_base, mode);
                }
                const int rem = strip_rows - r;
                if (rem == 5)
                    consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 5>(
                        panel[zh], panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                        kb_begin, dst_buf + r, col_base, mode);
                else if (rem == 4)
                    consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 4>(
                        panel[zh], panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                        kb_begin, dst_buf + r, col_base, mode);
                else if (rem == 3)
                    consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 3>(
                        panel[zh], panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                        kb_begin, dst_buf + r, col_base, mode);
                else if (rem == 2)
                    consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 2>(
                        panel[zh], panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                        kb_begin, dst_buf + r, col_base, mode);
                else if (rem == 1)
                    consumeSingleScaleHalfPanelTileAVX512<Policy, Center, HasMin, ExactMultiScaleFP, UseQ5Sum, 1>(
                        panel[zh], panel_len, row_ptrs + r, scale_ptrs ? (scale_ptrs + r) : nullptr,
                        kb_begin, dst_buf + r, col_base, mode);
            }
        }

        template <PanelCodebookKind Kind>
        __attribute__((noinline)) void runSingleScaleStripChunkPanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkCols],
            int chunk,
            int k_blocks,
            int k_tiles,
            int bpt,
            const float *const *scale_ptrs) noexcept
        {
            constexpr int Center =
                (Kind == PanelCodebookKind::Q4_0)   ? 8   :
                (Kind == PanelCodebookKind::Q5_0)   ? 16  :
                (Kind == PanelCodebookKind::IQ4_XS ||
                 Kind == PanelCodebookKind::IQ4_NL ||
                 Kind == PanelCodebookKind::IQ3_S  ||
                 Kind == PanelCodebookKind::IQ3_XXS ||
                 Kind == PanelCodebookKind::IQ2_XXS ||
                 Kind == PanelCodebookKind::IQ1_S)  ? 128 : 0;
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

            alignas(64) SingleScaleHalfPanelBlockAVX512 panel[2][kPanelDepth];
            thread_local std::vector<AlignedPanelChunkRow> ss_part_buf;
            const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);

            auto consume = [&](int len, int kb_begin, float (*dst)[kPanelChunkCols], PanelAccumMode mode) {
                if (ordered)
                {
                    consumeSingleScalePanelRowsAVX512<
                        CPUProjectionNumericalPolicy::GPUAlignedExpert, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                        panel, len, row_ptrs, scale_ptrs, strip_rows, kb_begin, dst, mode);
                }
                else
                {
                    consumeSingleScalePanelRowsAVX512<
                        CPUProjectionNumericalPolicy::BackendNative, Center, HasMin, ExactMultiScaleFP, UseQ5Sum>(
                        panel, len, row_ptrs, scale_ptrs, strip_rows, kb_begin, dst, mode);
                }
            };

            const int parts = std::max(1, k_tiles);
            for (int kt = 0; kt < parts; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? 0 : std::min(kt * bpt, k_blocks);
                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                if (kb_start >= kb_end)
                {
                    if (kt == 0)
                    {
                        for (int r = 0; r < strip_rows; ++r)
                            std::memset(out_buf[r], 0, kPanelChunkCols * sizeof(float));
                    }
                    else if (ordered)
                    {
                        const __m512 z = _mm512_setzero_ps();
                        for (int r = 0; r < strip_rows; ++r)
                            for (int c = 0; c < 64; c += 16)
                                _mm512_storeu_ps(out_buf[r] + c, addOrderedAVX512(_mm512_loadu_ps(out_buf[r] + c), z));
                    }
                    continue;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= kPanelDepth);
                if (kt == 0 || can_fold_direct)
                {
                    for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
                    {
                        const int end = std::min(kb + kPanelDepth, kb_end);
                        packSingleScalePanelAVX512<Kind>(packed, chunk, kb, end, panel);
                        const PanelAccumMode mode = can_fold_direct
                            ? PanelAccumMode::FoldOrdered
                            : ((kb > kb_start) ? PanelAccumMode::Accumulate : PanelAccumMode::Write);
                        consume(end - kb, kb, out_buf, mode);
                    }
                }
                else
                {
                    if (ss_part_buf.size() < static_cast<size_t>(strip_rows))
                        ss_part_buf.resize(static_cast<size_t>(strip_rows));
                    auto *part_ptr = reinterpret_cast<float (*)[kPanelChunkCols]>(ss_part_buf.data());
                    for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
                    {
                        const int end = std::min(kb + kPanelDepth, kb_end);
                        packSingleScalePanelAVX512<Kind>(packed, chunk, kb, end, panel);
                        consume(end - kb, kb, part_ptr,
                                (kb > kb_start) ? PanelAccumMode::Accumulate : PanelAccumMode::Write);
                    }
                    for (int r = 0; r < strip_rows; ++r)
                    {
                        for (int c = 0; c < 64; c += 16)
                        {
                            const __m512 a = _mm512_loadu_ps(out_buf[r] + c);
                            const __m512 b = _mm512_loadu_ps(part_ptr[r] + c);
                            _mm512_storeu_ps(out_buf[r] + c, ordered ? addOrderedAVX512(a, b) : _mm512_add_ps(a, b));
                        }
                    }
                }
            }
        }

        // =====================================================================
        // Family B: Dual-Scale 64-Column Full-Panel (20-24 KiB, 6-row x 4-ZMM)
        // =====================================================================

        enum class DualScaleExtraKind : uint8_t
        {
            None = 0,
            Q2KEmin,
            IQ1MSigns,
        };

        /** @brief 20 KiB (8 blocks) L1d full-panel for Q6_K, Q3_K, IQ2_S, IQ2_XS. */
        struct alignas(64) DualScaleFullPanelBlockAVX512
        {
            alignas(64) uint8_t q[8][4][64];     ///< [group 0..7][z 0..3][64 unsigned bytes]
            alignas(64) float scale_low[4][16];  ///< [z 0..3][16 FP32 scales for groups 0..3]
            alignas(64) float scale_high[4][16]; ///< [z 0..3][16 FP32 scales for groups 4..7]
        };

        /** @brief 24 KiB (8 blocks) L1d full-panel with per-block correction payloads for Q2_K and IQ1_M. */
        struct alignas(64) DualScaleExtraFullPanelBlockAVX512
        {
            alignas(64) uint8_t q[8][4][64];     ///< [group 0..7][z 0..3][64 unsigned bytes]
            alignas(64) float scale_low[4][16];  ///< [z 0..3][16 FP32 scales for groups 0..3]
            alignas(64) float scale_high[4][16]; ///< [z 0..3][16 FP32 scales for groups 4..7]
            alignas(64) float extra0[4][16];     ///< Q2_K: emin_low; IQ1_M: raw sign words (via memcpy/int32)
            alignas(64) float extra1[4][16];     ///< Q2_K: emin_high (unused for IQ1_M)
        };

        /** @brief Pack <=8 blocks of Q6_K, Q3_K, Q2_K, IQ2_S, IQ2_XS, or IQ1_M into one L1d full-panel. */
        template <PanelCodebookKind Kind, typename PanelBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void packDualScalePanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            int chunk,
            int kb_begin,
            int kb_end,
            PanelBlock (&panel)[kPanelDepth]) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            if constexpr (Kind == PanelCodebookKind::Q6_K)
            {
                const auto geometry = q6k_detail::q6Geometry(packed.blocks_per_row);
                const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
                const __m512i nibble_mask = _mm512_set1_epi8(0x0F);
                const __m512i v10 = _mm512_set1_epi8(0x10);
                const __m512i v20 = _mm512_set1_epi8(0x20);
                constexpr int blocks_per_superblock = native_quantised_superblock::kBlocksPerSuperblock;
                int out_base = 0;
                for (int first = kb_begin; first < kb_end;)
                {
                    const int last = first + std::min(blocks_per_superblock - first % blocks_per_superblock, kb_end - first);
                    const int sb_len = last - first;
                    const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
                    const auto *unit_sb = data + geometry.blockOffset(0, first);
                    for (int z = 0; z < 4; ++z)
                    {
                        const __m512 base_f32 = _mm512_cvtph_ps(_mm256_load_si256(
                            reinterpret_cast<const __m256i *>(bases + z * 16)));
                        const auto *unit = unit_sb;
                        for (int bi = 0; bi < sb_len; ++bi, unit += geometry.block_stride)
                        {
                            auto &dst = panel[out_base + bi];
                            const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536) + z * 16;
                            const __m512i words = _mm512_cvtepu16_epi32(_mm256_load_si256(
                                reinterpret_cast<const __m256i *>(coefficients)));
                            const __m512 sc_low = _mm512_mul_ps(
                                base_f32, _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 24), 24)));
                            const __m512 sc_high = _mm512_mul_ps(
                                base_f32, _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 16), 24)));
                            _mm512_store_ps(dst.scale_low[z], sc_low);
                            _mm512_store_ps(dst.scale_high[z], sc_high);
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
                                _mm512_store_si512(dst.q[group][z], low_nib);
                                _mm512_store_si512(dst.q[group + 4][z], high_nib);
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

                    for (int z = 0; z < 4; ++z)
                    {
                        const int col = z * 16;
                        const auto header = L::template superblockWords<static_cast<uint8_t>(CB)>(hdr, col);
                        const auto *u = u_sb;
                        for (int bi = 0; bi < sb_len; ++bi, u += geom.block_stride)
                        {
                            auto &dst = panel[out_base + bi];
                            if constexpr (Kind == PanelCodebookKind::Q3_K || Kind == PanelCodebookKind::Q2_K)
                            {
                                auto dec = [&]<int G>() {
                                    const I wv = multi_scale::decodeLinear<CB, G, 16, Ops>(u, col);
                                    std::memcpy(dst.q[G][z], &wv, 64);
                                };
                                dec.template operator()<0>();
                                dec.template operator()<1>();
                                dec.template operator()<2>();
                                dec.template operator()<3>();
                                dec.template operator()<4>();
                                dec.template operator()<5>();
                                dec.template operator()<6>();
                                dec.template operator()<7>();
                            }
                            else // IQ2_S (13), IQ2_XS (14), IQ1_M (17)
                            {
                                const I w0 = multi_scale::payloadWord<CB, Ops>(u, 0, col);
                                const I w1 = multi_scale::payloadWord<CB, Ops>(u, 1, col);
                                [[maybe_unused]] const I w2 = [&]() {
                                    if constexpr (CB == 13 || CB == 14)
                                        return multi_scale::payloadWord<CB, Ops>(u, 2, col);
                                    else
                                        return I{};
                                }();
                                const uint64_t *const table =
                                    (CB == 17) ? llaminar2::iq1s_grid :
                                    (CB == 13) ? llaminar2::iq2s_grid :
                                                 llaminar2::iq2xs_grid;
                                auto decode_q = [&]<int Q>() {
                                    I index = (w0 >> (Q * 8)) & 255;
                                    if constexpr (CB == 17)
                                        index |= ((w1 >> ((Q / 2) * 8 + (Q % 2) * 4)) & 7) << 8;
                                    else if constexpr (CB == 13)
                                        index |= ((w1 >> (Q * 2)) & 3) << 8;
                                    else // CB == 14
                                        index |= ((w1 >> Q) & 1) << 8;
                                    I lo, hi;
                                    Ops::gridPair(table, index, lo, hi);
                                    if constexpr (CB == 13 || CB == 14)
                                    {
                                        constexpr int sb = 5 + Q;
                                        const I sw = (sb / 4 == 1) ? w1 : w2;
                                        const I signs = Ops::template repeatByte<sb % 4>(sw);
                                        lo = Ops::template signGrid<0>(lo, signs);
                                        hi = Ops::template signGrid<1>(hi, signs);
                                    }
                                    lo ^= static_cast<int>(0x80808080u);
                                    hi ^= static_cast<int>(0x80808080u);
                                    std::memcpy(dst.q[2 * Q][z], &lo, 64);
                                    std::memcpy(dst.q[2 * Q + 1][z], &hi, 64);
                                };
                                decode_q.template operator()<0>();
                                decode_q.template operator()<1>();
                                decode_q.template operator()<2>();
                                decode_q.template operator()<3>();
                                if constexpr (Kind == PanelCodebookKind::IQ1_M)
                                    std::memcpy(dst.extra0[z], &w1, 64);
                            }

                            const auto code = multi_scale::compactCode<CB, Ops>(u, static_cast<int>(data_off), col);
                            if constexpr (Kind == PanelCodebookKind::IQ2_S)
                            {
                                const F low_c = __builtin_convertvector(code & 15, F);
                                const F high_c = __builtin_convertvector((code >> 4) & 15, F);
                                const F base = L::half(header);
                                const F sc0 = (base * (low_c + 0.5f)) * 0.25f;
                                const F sc1 = (base * (high_c + 0.5f)) * 0.25f;
                                std::memcpy(dst.scale_low[z], &sc0, 64);
                                std::memcpy(dst.scale_high[z], &sc1, 64);
                            }
                            else
                            {
                                const auto factors = coded_metadata::reconstruct<static_cast<uint8_t>(CB), Ops>(code, header);
                                std::memcpy(dst.scale_low[z], &factors.primary, 64);
                                std::memcpy(dst.scale_high[z], &factors.secondary, 64);
                                if constexpr (Kind == PanelCodebookKind::Q2_K)
                                {
                                    std::memcpy(dst.extra0[z], &factors.emin_low, 64);
                                    std::memcpy(dst.extra1[z], &factors.emin_high, 64);
                                }
                            }
                        }
                    }
                    out_base += sb_len;
                    k_sb = next;
                }
            }
        }

        /**
         * @brief Zero-spill 6-row x 4-ZMM VNNI consumer for all 6 Family B dual-scale codebooks.
         *
         * Keeps 24 INT32 accumulators + 4 W + 1 X = 29 ZMMs strictly in registers inside both
         * low-half (g=0..3) and high-half (g=4..7) VNNI loops (zero register spills), achieving
         * 4:1 VNNI:broadcast reuse and single-pass per-row scale/sum/quarter-sum decoding.
         */
        template <bool Ordered, int Center, DualScaleExtraKind ExtraKind, int R, typename PanelBlock>
#if defined(__GNUC__) && !defined(__clang__)
        [[gnu::always_inline]] __attribute__((optimize("fp-contract=off", "no-associative-math")))
#endif
        inline void consumeDualScaleFullPanelTileAVX512(
            const PanelBlock *full_panel,
            int panel_len,
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_sum_ptrs,
            const float *const *scale_ptrs,
            int kb_begin,
            float (*dst_buf)[kPanelChunkCols],
            PanelAccumMode mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(R >= 1 && R <= 6);
            const Q8_1Block *a[R];
            [[maybe_unused]] const int16_t *ls[R];
            const float *sp[R];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                a[r] = row_ptrs[r] + kb_begin;
                if constexpr (ExtraKind != DualScaleExtraKind::IQ1MSigns)
                    ls[r] = low_sum_ptrs[r] + kb_begin;
                sp[r] = scale_ptrs ? (scale_ptrs[r] + kb_begin) : nullptr;
            }
            const bool load_init = (mode == PanelAccumMode::Accumulate);
            alignas(64) float fp_t[R][64];
            alignas(64) float lt_t[R][64];
#pragma GCC unroll 6
            for (int r = 0; r < R; ++r)
            {
                if (load_init)
                {
                    _mm512_store_ps(fp_t[r] + 0, _mm512_loadu_ps(dst_buf[r] + 0));
                    _mm512_store_ps(fp_t[r] + 16, _mm512_loadu_ps(dst_buf[r] + 16));
                    _mm512_store_ps(fp_t[r] + 32, _mm512_loadu_ps(dst_buf[r] + 32));
                    _mm512_store_ps(fp_t[r] + 48, _mm512_loadu_ps(dst_buf[r] + 48));
                }
                else
                {
                    const __m512 z = _mm512_setzero_ps();
                    _mm512_store_ps(fp_t[r] + 0, z);
                    _mm512_store_ps(fp_t[r] + 16, z);
                    _mm512_store_ps(fp_t[r] + 32, z);
                    _mm512_store_ps(fp_t[r] + 48, z);
                }
            }

            for (int bi = 0; bi < panel_len; ++bi)
            {
                const auto &blk = full_panel[bi];
                [[maybe_unused]] std::array<int, 4> qsums[R];
                if constexpr (ExtraKind == DualScaleExtraKind::IQ1MSigns)
                {
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                        qsums[r] = activationQuarterSums(a[r][bi].qs);
                }

                // Low half (groups 0..3)
                __m512i acc[R][4];
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    acc[r][0] = _mm512_setzero_si512();
                    acc[r][1] = _mm512_setzero_si512();
                    acc[r][2] = _mm512_setzero_si512();
                    acc[r][3] = _mm512_setzero_si512();
                }
                for (int g = 0; g < 4; ++g)
                {
                    const __m512i w0 = _mm512_load_si512(blk.q[g][0]);
                    const __m512i w1 = _mm512_load_si512(blk.q[g][1]);
                    const __m512i w2 = _mm512_load_si512(blk.q[g][2]);
                    const __m512i w3 = _mm512_load_si512(blk.q[g][3]);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        int32_t word;
                        std::memcpy(&word, a[r][bi].qs + g * 4, 4);
                        const __m512i x = _mm512_set1_epi32(word);
                        acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], w0, x);
                        acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], w1, x);
                        acc[r][2] = _mm512_dpbusd_epi32(acc[r][2], w2, x);
                        acc[r][3] = _mm512_dpbusd_epi32(acc[r][3], w3, x);
                    }
                }
                {
                    const __m512 s0 = _mm512_load_ps(blk.scale_low[0]);
                    const __m512 s1 = _mm512_load_ps(blk.scale_low[1]);
                    const __m512 s2 = _mm512_load_ps(blk.scale_low[2]);
                    const __m512 s3 = _mm512_load_ps(blk.scale_low[3]);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        auto sub_center = [&](__m512i v) noexcept -> __m512i {
                            if constexpr (Center == 0)
                                return v;
                            else
                            {
                                const int sum0 = (ExtraKind == DualScaleExtraKind::IQ1MSigns)
                                    ? (qsums[r][0] + qsums[r][1])
                                    : static_cast<int>(ls[r][bi]);
                                return _mm512_sub_epi32(v, _mm512_set1_epi32(Center * sum0));
                            }
                        };
                        _mm512_store_ps(lt_t[r] + 0,  persistRoundedAVX512(_mm512_mul_ps(s0, _mm512_cvtepi32_ps(sub_center(acc[r][0])))));
                        _mm512_store_ps(lt_t[r] + 16, persistRoundedAVX512(_mm512_mul_ps(s1, _mm512_cvtepi32_ps(sub_center(acc[r][1])))));
                        _mm512_store_ps(lt_t[r] + 32, persistRoundedAVX512(_mm512_mul_ps(s2, _mm512_cvtepi32_ps(sub_center(acc[r][2])))));
                        _mm512_store_ps(lt_t[r] + 48, persistRoundedAVX512(_mm512_mul_ps(s3, _mm512_cvtepi32_ps(sub_center(acc[r][3])))));
                    }
                }

                // High half (groups 4..7)
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    acc[r][0] = _mm512_setzero_si512();
                    acc[r][1] = _mm512_setzero_si512();
                    acc[r][2] = _mm512_setzero_si512();
                    acc[r][3] = _mm512_setzero_si512();
                }
                for (int g = 0; g < 4; ++g)
                {
                    const __m512i w0 = _mm512_load_si512(blk.q[g + 4][0]);
                    const __m512i w1 = _mm512_load_si512(blk.q[g + 4][1]);
                    const __m512i w2 = _mm512_load_si512(blk.q[g + 4][2]);
                    const __m512i w3 = _mm512_load_si512(blk.q[g + 4][3]);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        int32_t word;
                        std::memcpy(&word, a[r][bi].qs + (g * 4 + 16), 4);
                        const __m512i x = _mm512_set1_epi32(word);
                        acc[r][0] = _mm512_dpbusd_epi32(acc[r][0], w0, x);
                        acc[r][1] = _mm512_dpbusd_epi32(acc[r][1], w1, x);
                        acc[r][2] = _mm512_dpbusd_epi32(acc[r][2], w2, x);
                        acc[r][3] = _mm512_dpbusd_epi32(acc[r][3], w3, x);
                    }
                }
                {
                    const __m512 s0 = _mm512_load_ps(blk.scale_high[0]);
                    const __m512 s1 = _mm512_load_ps(blk.scale_high[1]);
                    const __m512 s2 = _mm512_load_ps(blk.scale_high[2]);
                    const __m512 s3 = _mm512_load_ps(blk.scale_high[3]);
#pragma GCC unroll 6
                    for (int r = 0; r < R; ++r)
                    {
                        const Q8_1Block &act = a[r][bi];
                        const int sum0 = (ExtraKind == DualScaleExtraKind::IQ1MSigns)
                            ? (qsums[r][0] + qsums[r][1])
                            : static_cast<int>(ls[r][bi]);
                        const int sum1 = (ExtraKind == DualScaleExtraKind::IQ1MSigns)
                            ? (qsums[r][2] + qsums[r][3])
                            : (static_cast<int>(act.sum_qs) - sum0);
                        const __m512 act_scale = _mm512_set1_ps(sp[r] ? sp[r][bi] : nativeQuantisedFP16ScaleToFP32(act.d));

                        auto finish_z = [&](int z, __m512i d_hi, __m512 sh) noexcept {
                            const int col = z * 16;
                            const __m512i centered = (Center == 0)
                                ? d_hi
                                : _mm512_sub_epi32(d_hi, _mm512_set1_epi32(Center * sum1));
                            const __m512 ht = persistRoundedAVX512(_mm512_mul_ps(sh, _mm512_cvtepi32_ps(centered)));
                            const __m512 lt = _mm512_load_ps(lt_t[r] + col);
                            __m512 contrib = persistRoundedAVX512(
                                _mm512_mul_ps(act_scale, persistRoundedAVX512(_mm512_add_ps(lt, ht))));
                            if constexpr (ExtraKind == DualScaleExtraKind::Q2KEmin)
                            {
                                const __m512 e0 = _mm512_load_ps(blk.extra0[z]);
                                const __m512 e1 = _mm512_load_ps(blk.extra1[z]);
                                const __m512 c0 = persistRoundedAVX512(_mm512_mul_ps(e0, _mm512_set1_ps(static_cast<float>(sum0))));
                                const __m512 c1 = persistRoundedAVX512(_mm512_mul_ps(e1, _mm512_set1_ps(static_cast<float>(sum1))));
                                const __m512 corr = persistRoundedAVX512(
                                    _mm512_mul_ps(act_scale, persistRoundedAVX512(_mm512_add_ps(c0, c1))));
                                contrib = persistRoundedAVX512(_mm512_add_ps(contrib, corr));
                            }
                            else if constexpr (ExtraKind == DualScaleExtraKind::IQ1MSigns)
                            {
                                const __m512i signs = _mm512_load_si512(blk.extra0[z]);
                                const __m512i base_0125 = _mm512_set1_epi32(0x3e000000);
                                const __m512i one = _mm512_set1_epi32(1);
                                auto delta = [&](int bit, int qsum) noexcept -> __m512 {
                                    const __m512i sbit = _mm512_slli_epi32(
                                        _mm512_and_si512(_mm512_srli_epi32(signs, bit), one), 31);
                                    const __m512 dv = _mm512_castsi512_ps(_mm512_xor_si512(base_0125, sbit));
                                    return persistRoundedAVX512(_mm512_mul_ps(dv, _mm512_set1_ps(static_cast<float>(qsum))));
                                };
                                const __m512 sl = _mm512_load_ps(blk.scale_low[z]);
                                const __m512 c0 = persistRoundedAVX512(
                                    _mm512_mul_ps(persistRoundedAVX512(_mm512_add_ps(delta(3, qsums[r][0]), delta(7, qsums[r][1]))), sl));
                                const __m512 c1 = persistRoundedAVX512(
                                    _mm512_mul_ps(persistRoundedAVX512(_mm512_add_ps(delta(11, qsums[r][2]), delta(15, qsums[r][3]))), sh));
                                const __m512 corr = persistRoundedAVX512(
                                    _mm512_mul_ps(act_scale, persistRoundedAVX512(_mm512_add_ps(c0, c1))));
                                contrib = persistRoundedAVX512(_mm512_add_ps(contrib, corr));
                            }
                            const __m512 prev = _mm512_load_ps(fp_t[r] + col);
                            _mm512_store_ps(fp_t[r] + col,
                                            Ordered ? addOrderedAVX512(prev, contrib) : _mm512_add_ps(prev, contrib));
                        };
                        finish_z(0, acc[r][0], s0);
                        finish_z(1, acc[r][1], s1);
                        finish_z(2, acc[r][2], s2);
                        finish_z(3, acc[r][3], s3);
                    }
                }
            }

            if (mode == PanelAccumMode::FoldOrdered)
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    for (int c = 0; c < 64; c += 16)
                    {
                        const __m512 prev = _mm512_loadu_ps(dst_buf[r] + c);
                        const __m512 cur = _mm512_load_ps(fp_t[r] + c);
                        _mm512_storeu_ps(dst_buf[r] + c,
                                         Ordered ? addOrderedAVX512(prev, cur) : _mm512_add_ps(prev, cur));
                    }
                }
            }
            else
            {
#pragma GCC unroll 6
                for (int r = 0; r < R; ++r)
                {
                    _mm512_storeu_ps(dst_buf[r] + 0, _mm512_load_ps(fp_t[r] + 0));
                    _mm512_storeu_ps(dst_buf[r] + 16, _mm512_load_ps(fp_t[r] + 16));
                    _mm512_storeu_ps(dst_buf[r] + 32, _mm512_load_ps(fp_t[r] + 32));
                    _mm512_storeu_ps(dst_buf[r] + 48, _mm512_load_ps(fp_t[r] + 48));
                }
            }
        }

        template <bool Ordered, int Center, DualScaleExtraKind ExtraKind, typename PanelBlock>
#if defined(__GNUC__) && !defined(__clang__)
        __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
        __attribute__((noinline))
#endif
        void consumeDualScalePanelRowsAVX512(
            const PanelBlock (&panel)[kPanelDepth],
            int panel_len,
            const Q8_1Block *const *row_ptrs,
            const int16_t *const *low_sum_ptrs,
            const float *const *scale_ptrs,
            int strip_rows,
            int kb_begin,
            float (*dst_buf)[kPanelChunkCols],
            PanelAccumMode mode) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            int r = 0;
            for (; r + 6 <= strip_rows; r += 6)
            {
                consumeDualScaleFullPanelTileAVX512<Ordered, Center, ExtraKind, 6>(
                    panel, panel_len, row_ptrs + r, low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, mode);
            }
            const int rem = strip_rows - r;
            if (rem == 5)
                consumeDualScaleFullPanelTileAVX512<Ordered, Center, ExtraKind, 5>(
                    panel, panel_len, row_ptrs + r, low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, mode);
            else if (rem == 4)
                consumeDualScaleFullPanelTileAVX512<Ordered, Center, ExtraKind, 4>(
                    panel, panel_len, row_ptrs + r, low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, mode);
            else if (rem == 3)
                consumeDualScaleFullPanelTileAVX512<Ordered, Center, ExtraKind, 3>(
                    panel, panel_len, row_ptrs + r, low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, mode);
            else if (rem == 2)
                consumeDualScaleFullPanelTileAVX512<Ordered, Center, ExtraKind, 2>(
                    panel, panel_len, row_ptrs + r, low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, mode);
            else if (rem == 1)
                consumeDualScaleFullPanelTileAVX512<Ordered, Center, ExtraKind, 1>(
                    panel, panel_len, row_ptrs + r, low_sum_ptrs ? (low_sum_ptrs + r) : nullptr,
                    scale_ptrs ? (scale_ptrs + r) : nullptr, kb_begin, dst_buf + r, mode);
        }

        template <PanelCodebookKind Kind>
        __attribute__((noinline)) void runDualScaleStripChunkPanelAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[kPanelChunkCols],
            int chunk,
            int k_blocks,
            int k_tiles,
            int bpt,
            const int16_t *const *low_sum_ptrs,
            const float *const *scale_ptrs) noexcept
        {
            constexpr int Center =
                (Kind == PanelCodebookKind::Q6_K) ? 32 :
                (Kind == PanelCodebookKind::Q3_K) ? 4  :
                (Kind == PanelCodebookKind::Q2_K) ? 0  : 128;
            constexpr DualScaleExtraKind ExtraKind =
                (Kind == PanelCodebookKind::Q2_K)  ? DualScaleExtraKind::Q2KEmin :
                (Kind == PanelCodebookKind::IQ1_M) ? DualScaleExtraKind::IQ1MSigns :
                                                     DualScaleExtraKind::None;
            using PanelBlock = std::conditional_t<
                ExtraKind == DualScaleExtraKind::None,
                DualScaleFullPanelBlockAVX512,
                DualScaleExtraFullPanelBlockAVX512>;

            alignas(64) PanelBlock panel[kPanelDepth];
            thread_local std::vector<AlignedPanelChunkRow> ds_part_buf;
            thread_local std::vector<int16_t> fallback_low_sums;
            thread_local std::vector<const int16_t *> fallback_low_ptrs;

            const int16_t *const *eff_low_ptrs = low_sum_ptrs;
            if constexpr (ExtraKind != DualScaleExtraKind::IQ1MSigns)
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
                        for (int kb = 0; kb < k_blocks; ++kb)
                            dst[kb] = static_cast<int16_t>(q6k_detail::activationLowHalfSum(src[kb]));
                        fallback_low_ptrs[static_cast<size_t>(r)] = dst;
                    }
                    eff_low_ptrs = fallback_low_ptrs.data();
                }
            }

            const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
            auto consume = [&](int len, int kb_begin, float (*dst)[kPanelChunkCols], PanelAccumMode mode) {
                if (ordered)
                    consumeDualScalePanelRowsAVX512<true, Center, ExtraKind>(
                        panel, len, row_ptrs, eff_low_ptrs, scale_ptrs, strip_rows, kb_begin, dst, mode);
                else
                    consumeDualScalePanelRowsAVX512<false, Center, ExtraKind>(
                        panel, len, row_ptrs, eff_low_ptrs, scale_ptrs, strip_rows, kb_begin, dst, mode);
            };

            const int parts = std::max(1, k_tiles);
            for (int kt = 0; kt < parts; ++kt)
            {
                const int kb_start = (k_tiles <= 1) ? 0 : std::min(kt * bpt, k_blocks);
                const int kb_end = (k_tiles <= 1) ? k_blocks : std::min(kb_start + bpt, k_blocks);
                if (kb_start >= kb_end)
                {
                    if (kt == 0)
                    {
                        for (int r = 0; r < strip_rows; ++r)
                            std::memset(out_buf[r], 0, kPanelChunkCols * sizeof(float));
                    }
                    else if (ordered)
                    {
                        const __m512 z = _mm512_setzero_ps();
                        for (int r = 0; r < strip_rows; ++r)
                            for (int c = 0; c < 64; c += 16)
                                _mm512_storeu_ps(out_buf[r] + c, addOrderedAVX512(_mm512_loadu_ps(out_buf[r] + c), z));
                    }
                    continue;
                }
                const bool can_fold_direct = (kt > 0) && ((kb_end - kb_start) <= kPanelDepth);
                if (kt == 0 || can_fold_direct)
                {
                    for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
                    {
                        const int end = std::min(kb + kPanelDepth, kb_end);
                        packDualScalePanelAVX512<Kind>(packed, chunk, kb, end, panel);
                        const PanelAccumMode mode = can_fold_direct
                            ? PanelAccumMode::FoldOrdered
                            : ((kb > kb_start) ? PanelAccumMode::Accumulate : PanelAccumMode::Write);
                        consume(end - kb, kb, out_buf, mode);
                    }
                }
                else
                {
                    if (ds_part_buf.size() < static_cast<size_t>(strip_rows))
                        ds_part_buf.resize(static_cast<size_t>(strip_rows));
                    auto *part_ptr = reinterpret_cast<float (*)[kPanelChunkCols]>(ds_part_buf.data());
                    for (int kb = kb_start; kb < kb_end; kb += kPanelDepth)
                    {
                        const int end = std::min(kb + kPanelDepth, kb_end);
                        packDualScalePanelAVX512<Kind>(packed, chunk, kb, end, panel);
                        consume(end - kb, kb, part_ptr,
                                (kb > kb_start) ? PanelAccumMode::Accumulate : PanelAccumMode::Write);
                    }
                    for (int r = 0; r < strip_rows; ++r)
                    {
                        for (int c = 0; c < 64; c += 16)
                        {
                            const __m512 a = _mm512_loadu_ps(out_buf[r] + c);
                            const __m512 b = _mm512_loadu_ps(part_ptr[r] + c);
                            _mm512_storeu_ps(out_buf[r] + c, ordered ? addOrderedAVX512(a, b) : _mm512_add_ps(a, b));
                        }
                    }
                }
            }
        }

        /**
         * @brief Unified 0-ULP AVX-512 panel dispatcher for indexed rows across all 18 non-Q8 codebooks.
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
            const float *const *scale_ptrs = nullptr) noexcept
        {
            switch (classifyCodebookPanelAVX512(packed))
            {
            case PanelCodebookKind::Q4_K:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::Q4_K>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::Q5_K:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::Q5_K>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::IQ4_XS:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::IQ4_XS>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::IQ4_NL:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::IQ4_NL>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::Q4_0:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::Q4_0>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::Q4_1:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::Q4_1>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::Q5_0:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::Q5_0>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::Q5_1:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::Q5_1>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::IQ3_S:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::IQ3_S>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::IQ3_XXS:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::IQ3_XXS>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::IQ2_XXS:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::IQ2_XXS>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::IQ1_S:
                runSingleScaleStripChunkPanelAVX512<PanelCodebookKind::IQ1_S>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, scale_ptrs);
                return true;
            case PanelCodebookKind::Q6_K:
                runDualScaleStripChunkPanelAVX512<PanelCodebookKind::Q6_K>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs);
                return true;
            case PanelCodebookKind::Q3_K:
                runDualScaleStripChunkPanelAVX512<PanelCodebookKind::Q3_K>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs);
                return true;
            case PanelCodebookKind::Q2_K:
                runDualScaleStripChunkPanelAVX512<PanelCodebookKind::Q2_K>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs);
                return true;
            case PanelCodebookKind::IQ2_S:
                runDualScaleStripChunkPanelAVX512<PanelCodebookKind::IQ2_S>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs);
                return true;
            case PanelCodebookKind::IQ2_XS:
                runDualScaleStripChunkPanelAVX512<PanelCodebookKind::IQ2_XS>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs);
                return true;
            case PanelCodebookKind::IQ1_M:
                runDualScaleStripChunkPanelAVX512<PanelCodebookKind::IQ1_M>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, k_blocks, k_tiles, bpt, low_sum_ptrs, scale_ptrs);
                return true;
            case PanelCodebookKind::None:
                return false;
            }
            return false;
        }

        /**
         * @brief Contiguous dense-band 0-ULP AVX-512 panel runner with optional bias epilogue.
         *
         * Unpacks weights exactly 1.0x across the entire contiguous row band, then writes live
         * output columns directly into @p dst_band with optional bias addition.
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
            int cols_in_chunk) noexcept
        {
            if (band_rows <= 0 || cols_in_chunk <= 0)
                return;
            thread_local std::vector<const Q8_1Block *> row_ptrs;
            thread_local std::vector<const int16_t *> low_ptrs;
            thread_local std::vector<const float *> scale_ptrs;
            thread_local std::vector<AlignedPanelChunkRow> out_buf;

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
            runCodebookStripChunkPanelAVX512(
                packed,
                row_ptrs.data(),
                band_rows,
                out_rows,
                chunk,
                k_blocks,
                k_tiles,
                bpt,
                low_band ? low_ptrs.data() : nullptr,
                scale_band ? scale_ptrs.data() : nullptr);

            const size_t col_offset = static_cast<size_t>(chunk) * 64u;
            if (cols_in_chunk == 64)
            {
                if (bias_chunk)
                {
                    const __m512 bv0 = _mm512_loadu_ps(bias_chunk + 0);
                    const __m512 bv1 = _mm512_loadu_ps(bias_chunk + 16);
                    const __m512 bv2 = _mm512_loadu_ps(bias_chunk + 32);
                    const __m512 bv3 = _mm512_loadu_ps(bias_chunk + 48);
                    for (int r = 0; r < band_rows; ++r)
                    {
                        float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + col_offset;
                        _mm512_storeu_ps(dst + 0,  _mm512_add_ps(_mm512_load_ps(out_rows[r] + 0),  bv0));
                        _mm512_storeu_ps(dst + 16, _mm512_add_ps(_mm512_load_ps(out_rows[r] + 16), bv1));
                        _mm512_storeu_ps(dst + 32, _mm512_add_ps(_mm512_load_ps(out_rows[r] + 32), bv2));
                        _mm512_storeu_ps(dst + 48, _mm512_add_ps(_mm512_load_ps(out_rows[r] + 48), bv3));
                    }
                }
                else
                {
                    for (int r = 0; r < band_rows; ++r)
                    {
                        float *dst = dst_band + static_cast<size_t>(r) * dst_ldc + col_offset;
                        _mm512_storeu_ps(dst + 0,  _mm512_load_ps(out_rows[r] + 0));
                        _mm512_storeu_ps(dst + 16, _mm512_load_ps(out_rows[r] + 16));
                        _mm512_storeu_ps(dst + 32, _mm512_load_ps(out_rows[r] + 32));
                        _mm512_storeu_ps(dst + 48, _mm512_load_ps(out_rows[r] + 48));
                    }
                }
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
    } // namespace codebook_panels
} // namespace llaminar2::cpu::native_quantised

#endif // __AVX512F__ && __AVX512VNNI__ && __AVX512BW__
