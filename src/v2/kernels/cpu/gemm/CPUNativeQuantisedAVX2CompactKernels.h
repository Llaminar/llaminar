/**
 * @file CPUNativeQuantisedAVX2CompactKernels.h
 * @brief High-throughput AVX2 single-pass (M=1..4) and decode-once L1d panel (M>=4) kernels
 *        for all 9 non-Q5_K CompactMultiScale codebooks:
 *        Q3_K (9), Q2_K (10), IQ3_S (11), IQ3_XXS (12), IQ2_S (13), IQ2_XS (14),
 *        IQ2_XXS (15), IQ1_S (16), IQ1_M (17).
 *
 * Key optimizations over generic multi_scale::rows():
 * 1. Direct GPR L1d index extraction + scalar grid table loads (zero Zen 2 microcoded
 *    vpgatherdd and zero YMM->stack->GPR store-forwarding stalls).
 * 2. Fast 6-op vpshufb nibble-parity restoration for code-in-payload sign words (IQ3_XXS,
 *    IQ2_XXS, IQ2_XS), sharing raw loads with compactCode reconstruction.
 * 3. Zero-spill streaming M=1 decode (paired-column 64-bit p0/p1 layout + 64-bit activation
 *    broadcast + vphaddd eliminates vshufps, halves sign masking, and avoids w[8] YMM spills).
 * 4. Unsigned-biased exact byte domains (zero vpabsb/vpsignb, unconditional -128 safety):
 *    - IQ1_S (0..2, bias=1) & IQ3_S (1..31, bias=16): all 8 groups accumulate in INT16!
 *    - Q2_K (0..3, bias=0), Q3_K (0..7, bias=4), IQ1_M (0..2, bias=1): 4 groups/half in INT16!
 *    - IQ2_S/IQ2_XS/IQ2_XXS (21..107, bias=64), IQ3_XXS (2..126, bias=64): 2*126*128=32256 <= 32767.
 * 5. Superblock-outer 32-row L1d prefill (hoists ActMeta 8x across strips, precomputes IQ1_M
 *    +-0.125f deltas once per block, streams decoded panel directly from L1d with zero spills,
 *    and emits paired 16-col NT stores on wide dense outputs).
 *
 * Preserves 0-ULP bit-exact equivalence with multi_scale::rows() / singleScalePolicy<11> across
 * both BackendNative and GPUAlignedExpert (including exact NaN operand precedence and -128 safety).
 */
#pragma once

#if defined(__AVX2__)

#include "CPUNativeOrderedKTile.h"
#include "CPUNativeQuantisedAVX2CachePlan.h"
#include "CPUNativeQuantisedMultiScaleKernels.h"
#include <immintrin.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace llaminar2::cpu::native_quantised::multi_scale::avx2_compact
{
#if defined(__GNUC__) && !defined(__clang__)
#define LLAMINAR_AVX2_COMPACT_EXACT __attribute__((optimize("fp-contract=off", "no-associative-math")))
#else
#define LLAMINAR_AVX2_COMPACT_EXACT
#endif

    template <int Codebook>
    inline constexpr int kUnsignedBias =
        (Codebook == 10) ? 0
        : (Codebook == 9) ? 4
        : (Codebook == 16 || Codebook == 17) ? 1
        : (Codebook == 11) ? 16
        : 64; // IQ3_XXS (12), IQ2_S (13), IQ2_XS (14), IQ2_XXS (15)

    template <int Codebook>
    inline constexpr bool kQuadInt16Safe =
        (Codebook == 9 || Codebook == 10 || Codebook == 11 || Codebook == 16 || Codebook == 17);

    /** @brief Fast 6-op even-parity bit-7 restoration via vpshufb nibble-parity LUT.
     * For every byte `b`, bit 7 is set to popcount(b & 0x7F) & 1.
     */
    [[nodiscard, gnu::always_inline]] inline __m256i restoreSignParityAVX2(__m256i raw) noexcept
    {
        const __m256i low7 = _mm256_and_si256(raw, _mm256_set1_epi8(0x7F));
        const __m256i fold = _mm256_and_si256(
            _mm256_xor_si256(low7, _mm256_srli_epi16(low7, 4)), _mm256_set1_epi8(0x0F));
        const __m256i lut = _mm256_setr_epi8(
            0, static_cast<char>(0x80), static_cast<char>(0x80), 0,
            static_cast<char>(0x80), 0, 0, static_cast<char>(0x80),
            static_cast<char>(0x80), 0, 0, static_cast<char>(0x80),
            0, static_cast<char>(0x80), static_cast<char>(0x80), 0,
            0, static_cast<char>(0x80), static_cast<char>(0x80), 0,
            static_cast<char>(0x80), 0, 0, static_cast<char>(0x80),
            static_cast<char>(0x80), 0, 0, static_cast<char>(0x80),
            0, static_cast<char>(0x80), static_cast<char>(0x80), 0);
        return _mm256_or_si256(low7, _mm256_shuffle_epi8(lut, fold));
    }

    /** @brief Apply sign bits to unsigned grid bytes [0, 62] and add +64 -> unsigned [2, 126]. */
    template <int Half>
    [[nodiscard, gnu::always_inline]] inline __m256i signGridPlus64AVX2(__m256i u, __m256i signs) noexcept
    {
        const __m256i bits = _mm256_set1_epi32(0x08040201 << (Half * 4));
        const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bits), bits);
        const __m256i bias = _mm256_sub_epi8(_mm256_set1_epi8(64), neg);
        return _mm256_add_epi8(_mm256_xor_si256(u, neg), bias);
    }

    /** @brief Apply sign bits to 8-byte-per-column paired layout [col0(8B), col1(8B) | col4(8B), col5(8B)] + 64. */
    [[nodiscard, gnu::always_inline]] inline __m256i signGridPlus64PairedAVX2(__m256i p, __m256i s8) noexcept
    {
        const __m256i bits64 = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
        const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(s8, bits64), bits64);
        const __m256i bias = _mm256_sub_epi8(_mm256_set1_epi8(64), neg);
        return _mm256_add_epi8(_mm256_xor_si256(p, neg), bias);
    }

    /** @brief Apply sign bits directly to paired 64-bit activations when activations exclude -128.
     * Leaves grid magnitudes untouched in [0, 62] so two quarters accumulate in INT16 (2*2*62*127 = 31496 <= 32767)
     * with half as many vpmaddwd/vphaddd and zero bias-correction subtraction.
     */
    [[nodiscard, gnu::always_inline]] inline __m256i signActPairedAVX2(__m256i aq, __m256i s8) noexcept
    {
        const __m256i bits64 = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
        const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(s8, bits64), bits64);
        return _mm256_sign_epi8(aq, _mm256_or_si256(neg, _mm256_set1_epi8(1)));
    }

    /** @brief Apply sign bits directly to 32-bit lane activations (natural [c0..c7] column order) when !has_m128. */
    template <int Half>
    [[nodiscard, gnu::always_inline]] inline __m256i signActLaneAVX2(__m256i aw, __m256i signs) noexcept
    {
        const __m256i bits = _mm256_set1_epi32(0x08040201 << (Half * 4));
        const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bits), bits);
        return _mm256_sign_epi8(aw, _mm256_or_si256(neg, _mm256_set1_epi8(1)));
    }

    /** @brief Pre-biased constexpr IQ1_S/IQ1_M grid table with +1 baked into every byte ({-1,0,+1} -> {0,1,2}).
     * Stored in .rodata (zero runtime static-init guard checks inside hot loops!).
     */
    constexpr std::array<uint64_t, 2048> makeIQ1SGridPlus1() noexcept
    {
        std::array<uint64_t, 2048> out{};
        for (std::size_t i = 0; i < 2048; ++i)
        {
            const uint64_t v = iq1s_grid[i];
            uint64_t r = 0;
            for (int b = 0; b < 8; ++b)
            {
                const uint8_t byte = static_cast<uint8_t>(((v >> (b * 8)) & 0xFFu) + 1u);
                r |= static_cast<uint64_t>(byte) << (b * 8);
            }
            out[i] = r;
        }
        return out;
    }
    inline constexpr std::array<uint64_t, 2048> kIQ1SGridPlus1 = makeIQ1SGridPlus1();

    /** @brief Apply sign bits to IQ3_S (+16)-biased grid bytes [17, 31] -> unsigned [1, 31]. */
    template <int Half>
    [[nodiscard, gnu::always_inline]] inline __m256i signGridIQ3SPlus16AVX2(__m256i u_plus16, __m256i signs) noexcept
    {
        const __m256i bits = _mm256_set1_epi32(0x08040201 << (Half * 4));
        const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bits), bits);
        return _mm256_add_epi8(_mm256_xor_si256(u_plus16, neg), _mm256_and_si256(neg, _mm256_set1_epi8(33)));
    }

    /** @brief Apply sign bits to IQ3_S (+16)-biased 8-byte-per-column paired layout -> unsigned [1, 31]. */
    [[nodiscard, gnu::always_inline]] inline __m256i signGridIQ3SPlus16PairedAVX2(__m256i p, __m256i s8) noexcept
    {
        const __m256i bits64 = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
        const __m256i neg = _mm256_cmpeq_epi8(_mm256_and_si256(s8, bits64), bits64);
        return _mm256_add_epi8(_mm256_xor_si256(p, neg), _mm256_and_si256(neg, _mm256_set1_epi8(33)));
    }

    /** @brief Replicate byte `Byte` of each 32-bit lane into all 4 bytes of that lane. */
    template <int Byte>
    [[nodiscard, gnu::always_inline]] inline __m256i repLaneByteAVX2(__m256i v) noexcept
    {
        constexpr int b = Byte * 0x01010101;
        const __m256i idx = _mm256_setr_epi32(
            b, b + 0x04040404, b + 0x08080808, b + 0x0c0c0c0c,
            b, b + 0x04040404, b + 0x08080808, b + 0x0c0c0c0c);
        return _mm256_shuffle_epi8(v, idx);
    }

    /** @brief Replicate byte `Byte` of lanes (0,1 | 4,5) or (2,3 | 6,7) into 8-byte paired layout. */
    template <int Byte, int PairIdx>
    [[nodiscard, gnu::always_inline]] inline __m256i repPairedSignByteAVX2(__m256i v) noexcept
    {
        constexpr int b0 = (PairIdx * 8 + Byte) * 0x01010101;
        constexpr int b1 = (PairIdx * 8 + 4 + Byte) * 0x01010101;
        const __m256i idx = _mm256_setr_epi32(b0, b0, b1, b1, b0, b0, b1, b1);
        return _mm256_shuffle_epi8(v, idx);
    }

    /** @brief Replicate byte `Byte` of cols (0,1 | 2,3) [Half=0] or (4,5 | 6,7) [Half=1] for vpgatherdq layout. */
    template <int Byte, int Half>
    [[nodiscard, gnu::always_inline]] inline __m256i repGather64SignByteAVX2(__m256i v) noexcept
    {
        const __m128i lane = (Half == 0) ? _mm256_castsi256_si128(v) : _mm256_extracti128_si256(v, 1);
        const __m256i dup = _mm256_broadcastsi128_si256(lane);
        constexpr int b0 = Byte * 0x01010101;
        constexpr int b1 = (Byte + 4) * 0x01010101;
        constexpr int b2 = (Byte + 8) * 0x01010101;
        constexpr int b3 = (Byte + 12) * 0x01010101;
        return _mm256_shuffle_epi8(dup, _mm256_setr_epi32(b0, b0, b1, b1, b2, b2, b3, b3));
    }

    /** @brief Gather 8 x 64-bit grid entries directly into paired layout in pure INT domain (vmovq + vpunpcklqdq, zero vpinsrq, zero FP-domain crossings!). */
    [[gnu::always_inline]] inline void loadGridPairPairedDirectAVX2(
        const uint64_t *table,
        uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
        uint32_t i4, uint32_t i5, uint32_t i6, uint32_t i7,
        __m256i &p0, __m256i &p1) noexcept
    {
        auto load2 = [table](uint32_t a, uint32_t b) noexcept -> __m128i {
            return _mm_unpacklo_epi64(
                _mm_loadl_epi64(reinterpret_cast<const __m128i *>(table + a)),
                _mm_loadl_epi64(reinterpret_cast<const __m128i *>(table + b)));
        };
        p0 = _mm256_set_m128i(load2(i4, i5), load2(i0, i1));
        p1 = _mm256_set_m128i(load2(i6, i7), load2(i2, i3));
    }

    /** @brief Gather 8 x 64-bit grid entries directly from GPR indices and split into lo (g0) / hi (g1). */
    [[gnu::always_inline]] inline void loadGridPairDirectAVX2(
        const uint64_t *table,
        uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
        uint32_t i4, uint32_t i5, uint32_t i6, uint32_t i7,
        __m256i &low, __m256i &high) noexcept
    {
        __m256i p0, p1;
        loadGridPairPairedDirectAVX2(table, i0, i1, i2, i3, i4, i5, i6, i7, p0, p1);
        const __m256 f0 = _mm256_castsi256_ps(p0);
        const __m256 f1 = _mm256_castsi256_ps(p1);
        low = _mm256_castps_si256(_mm256_shuffle_ps(f0, f1, 0x88));
        high = _mm256_castps_si256(_mm256_shuffle_ps(f0, f1, 0xDD));
    }

    /** @brief Gather 8 x 32-bit grid entries directly via memory->XMM vmovd+vpunpckldq (zero vpinsrq!). */
    [[nodiscard, gnu::always_inline]] inline __m256i loadGrid4DirectAVX2(
        const uint32_t *table,
        uint32_t i0, uint32_t i1, uint32_t i2, uint32_t i3,
        uint32_t i4, uint32_t i5, uint32_t i6, uint32_t i7) noexcept
    {
        auto load2 = [table](uint32_t x, uint32_t y) noexcept -> __m128i {
            return _mm_unpacklo_epi32(
                _mm_loadu_si32(table + x),
                _mm_loadu_si32(table + y));
        };
        const __m128i lo = _mm_unpacklo_epi64(load2(i0, i1), load2(i2, i3));
        const __m128i hi = _mm_unpacklo_epi64(load2(i4, i5), load2(i6, i7));
        return _mm256_set_m128i(hi, lo);
    }

    /** @brief Gather 8 x (g0, g1) 32-bit grid entry pairs directly via memory->XMM vmovd+vpunpckldq (zero vpinsrq!). */
    [[gnu::always_inline]] inline void loadGrid4PairPairedDirectAVX2(
        const uint32_t *table,
        uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1,
        uint32_t a2, uint32_t b2, uint32_t a3, uint32_t b3,
        uint32_t a4, uint32_t b4, uint32_t a5, uint32_t b5,
        uint32_t a6, uint32_t b6, uint32_t a7, uint32_t b7,
        __m256i &p0, __m256i &p1) noexcept
    {
        auto load2 = [table](uint32_t x, uint32_t y) noexcept -> __m128i {
            return _mm_unpacklo_epi32(
                _mm_loadu_si32(table + x),
                _mm_loadu_si32(table + y));
        };
        const __m128i lo0 = _mm_unpacklo_epi64(load2(a0, b0), load2(a1, b1));
        const __m128i lo1 = _mm_unpacklo_epi64(load2(a2, b2), load2(a3, b3));
        const __m128i hi0 = _mm_unpacklo_epi64(load2(a4, b4), load2(a5, b5));
        const __m128i hi1 = _mm_unpacklo_epi64(load2(a6, b6), load2(a7, b7));
        p0 = _mm256_set_m128i(hi0, lo0);
        p1 = _mm256_set_m128i(hi1, lo1);
    }

    /** @brief Load 8-byte activation quarter as broadcast 64-bit integer. */
    [[nodiscard, gnu::always_inline]] inline __m256i loadActQWordAVX2(const Q8_1Block &a, int q) noexcept
    {
        long long qw;
        std::memcpy(&qw, a.qs + q * 8, 8);
        return _mm256_set1_epi64x(qw);
    }

    /** @brief Load 4-byte activation group as broadcast 32-bit integer. */
    [[nodiscard, gnu::always_inline]] inline __m256i loadActWordAVX2(const Q8_1Block &a, int g) noexcept
    {
        int word;
        std::memcpy(&word, a.qs + g * 4, 4);
        return _mm256_set1_epi32(word);
    }

    /** @brief Precomputed per-block factor bundle for one 8-col strip of a compact block. */
    struct BlockFactorsAVX2
    {
        __m256 scale0;
        __m256 scale1;
        __m256 emin0;
        __m256 emin1;
        __m256 iq1m_d0;
        __m256 iq1m_d1;
        __m256 iq1m_d2;
        __m256 iq1m_d3;
    };

    /** @brief Reconstruct exact per-block FP32 factors from hoisted superblock word (and precomputed IQ1_M deltas). */
    template <int Codebook>
    LLAMINAR_AVX2_COMPACT_EXACT [[gnu::always_inline]] inline BlockFactorsAVX2
    loadBlockFactorsFromCodeAVX2(const uint8_t *unit, int col, typename SIMD<8>::I code, typename SIMD<8>::I sb_word) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        using Ops = SIMD<8>;
        using F = typename Ops::F;
        using L = coded_metadata::Lanes<Ops>;
        BlockFactorsAVX2 out{};
        if constexpr (Codebook == 13)
        {
            const F low_c = __builtin_convertvector(code & 15, F);
            const F high_c = __builtin_convertvector((code >> 4) & 15, F);
            const F base = L::half(sb_word);
            out.scale0 = std::bit_cast<__m256>((base * (low_c + 0.5f)) * 0.25f);
            out.scale1 = std::bit_cast<__m256>((base * (high_c + 0.5f)) * 0.25f);
        }
        else if constexpr (Codebook == 11)
        {
            out.scale0 = std::bit_cast<__m256>(iq3sSourceScale<Ops>(code, sb_word));
        }
        else
        {
            const auto factors = coded_metadata::reconstruct<static_cast<std::uint8_t>(Codebook), Ops>(code, sb_word);
            out.scale0 = std::bit_cast<__m256>(factors.primary);
            out.scale1 = std::bit_cast<__m256>(factors.secondary);
            if constexpr (Codebook == 10)
            {
                out.emin0 = std::bit_cast<__m256>(factors.emin_low);
                out.emin1 = std::bit_cast<__m256>(factors.emin_high);
            }
            if constexpr (Codebook == 17)
            {
                const __m256i signs = _mm256_cvtepu16_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(unit + 256 + col * 2)));
                const __m256i c0125 = _mm256_set1_epi32(0x3e000000);
                const __m256i one = _mm256_set1_epi32(1);
                auto make_d = [&](int bit) noexcept -> __m256 {
                    return _mm256_castsi256_ps(_mm256_xor_si256(
                        c0125, _mm256_slli_epi32(_mm256_and_si256(_mm256_srli_epi32(signs, bit), one), 31)));
                };
                out.iq1m_d0 = make_d(3);
                out.iq1m_d1 = make_d(7);
                out.iq1m_d2 = make_d(11);
                out.iq1m_d3 = make_d(15);
            }
        }
        return out;
    }

    template <int Codebook>
    LLAMINAR_AVX2_COMPACT_EXACT [[gnu::always_inline]] inline BlockFactorsAVX2
    loadBlockFactorsAVX2(const uint8_t *unit, int data_stride, int col, typename SIMD<8>::I sb_word) noexcept
    {
        using Ops = SIMD<8>;
        return loadBlockFactorsFromCodeAVX2<Codebook>(unit, col, compactCode<Codebook, Ops>(unit, data_stride, col), sb_word);
    }

    /** @brief Zero-spill streaming M=1 decode + dot directly into dot_lo/dot_hi (ZERO w[8] array, ZERO vpextrd!).
     * Also returns reconstructed BlockFactorsAVX2 sharing any already-loaded code-in-payload words!
     * When `UnsignedBiased == false` (valid for codebooks 11..15 when activations exclude -128),
     * signs apply directly to activations so grid values stay small (IQ3_S in [1,15] -> 1 vpmaddwd,
     * IQ3_XXS/IQ2_* in [0,62] -> 2 quarters fold in INT16) with zero bias subtraction.
     * When `UseGather == true` (gated by runtime `fastAVX2GatherCaps()`), uses `vpgatherdd`/`vpgatherdq`
     * with pure SIMD index construction, eliminating scalar GPR spills on bit-merged codebooks.
     */
    template <int Codebook, bool UnsignedBiased = true, bool UseGather = false>
    [[gnu::always_inline]] inline void decodeAndDotCompactM1AVX2(
        const uint8_t *unit, int data_stride, int col, typename SIMD<8>::I sb_word,
        const Q8_1Block &a, __m256i &dot_lo, __m256i &dot_hi, BlockFactorsAVX2 &fac) noexcept
    {
        using Ops = SIMD<8>;
        using I = typename Ops::I;
        const __m256i ones16 = _mm256_set1_epi16(1);

        if constexpr (Codebook == 10)
        {
            // Q2_K: stream directly from w0/w1 into s16_lo / s16_hi (zero w[8] spill!).
            const __m256i m3 = _mm256_set1_epi32(0x03030303);
            const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 0 * 256 + col * 4));
            __m256i s0 = _mm256_maddubs_epi16(_mm256_and_si256(w0, m3), loadActWordAVX2(a, 0));
            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w0, 2), m3), loadActWordAVX2(a, 1)));
            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w0, 4), m3), loadActWordAVX2(a, 2)));
            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w0, 6), m3), loadActWordAVX2(a, 3)));
            dot_lo = _mm256_madd_epi16(s0, ones16);
            const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 1 * 256 + col * 4));
            __m256i s1 = _mm256_maddubs_epi16(_mm256_and_si256(w1, m3), loadActWordAVX2(a, 4));
            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w1, 2), m3), loadActWordAVX2(a, 5)));
            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w1, 4), m3), loadActWordAVX2(a, 6)));
            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w1, 6), m3), loadActWordAVX2(a, 7)));
            dot_hi = _mm256_madd_epi16(s1, ones16);
            fac = loadBlockFactorsAVX2<10>(unit, data_stride, col, sb_word);
        }
        else if constexpr (Codebook == 9)
        {
            // Q3_K: stream directly from w0/w1/w2 into s16_lo / s16_hi (zero w[8] spill!).
            const __m256i m3 = _mm256_set1_epi32(0x03030303);
            const __m256i m4 = _mm256_set1_epi8(4);
            const __m256i b_lo = _mm256_set1_epi32(0x08040201);
            const __m256i b_hi = _mm256_set1_epi32(static_cast<int>(0x80402010u));
            auto hi_bit = [&](__m256i rep, __m256i bits) noexcept -> __m256i {
                return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep, bits), bits), m4);
            };
            const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 2 * 256 + col * 4));
            {
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 0 * 256 + col * 4));
                const __m256i r0 = repLaneByteAVX2<0>(w2);
                __m256i s0 = _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(w0, m3), hi_bit(r0, b_lo)), loadActWordAVX2(a, 0));
                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 2), m3), hi_bit(r0, b_hi)), loadActWordAVX2(a, 1)));
                const __m256i r1 = repLaneByteAVX2<1>(w2);
                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 4), m3), hi_bit(r1, b_lo)), loadActWordAVX2(a, 2)));
                s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 6), m3), hi_bit(r1, b_hi)), loadActWordAVX2(a, 3)));
                dot_lo = _mm256_madd_epi16(s0, ones16);
            }
            {
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 1 * 256 + col * 4));
                const __m256i r2 = repLaneByteAVX2<2>(w2);
                __m256i s1 = _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(w1, m3), hi_bit(r2, b_lo)), loadActWordAVX2(a, 4));
                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 2), m3), hi_bit(r2, b_hi)), loadActWordAVX2(a, 5)));
                const __m256i r3 = repLaneByteAVX2<3>(w2);
                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 4), m3), hi_bit(r3, b_lo)), loadActWordAVX2(a, 6)));
                s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 6), m3), hi_bit(r3, b_hi)), loadActWordAVX2(a, 7)));
                dot_hi = _mm256_madd_epi16(s1, ones16);
            }
            fac = loadBlockFactorsAVX2<9>(unit, data_stride, col, sb_word);
        }
        else if constexpr (Codebook == 16 || Codebook == 17)
        {
            const uint64_t *const grid = kIQ1SGridPlus1.data();
            if constexpr (UseGather)
            {
                // Pure SIMD index construction + hardware-pipelined vpgatherdq (0 GPR spills!).
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + col * 4));
                const __m256i hv = _mm256_cvtepu16_epi32(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(unit + 256 + col * 2)));
                const __m256i mFF = _mm256_set1_epi32(0xFF);
                const __m256i m700 = _mm256_set1_epi32(0x700);
                const long long *const g64 = reinterpret_cast<const long long *>(grid);
                auto step_q = [&]<int Q>(__m256i &s0, __m256i &s1, bool first) noexcept {
                    const __m256i lo8 = (Q == 0)
                        ? _mm256_and_si256(w0, mFF)
                        : _mm256_and_si256(_mm256_srli_epi32(w0, Q * 8), mFF);
                    __m256i hi_bits;
                    if constexpr (Codebook == 16)
                    {
                        if constexpr (Q == 0) hi_bits = _mm256_and_si256(_mm256_slli_epi32(hv, 8), m700);
                        else if constexpr (Q == 1) hi_bits = _mm256_and_si256(_mm256_slli_epi32(hv, 5), m700);
                        else if constexpr (Q == 2) hi_bits = _mm256_and_si256(_mm256_slli_epi32(hv, 2), m700);
                        else hi_bits = _mm256_and_si256(_mm256_srli_epi32(hv, 1), m700);
                    }
                    else
                    {
                        if constexpr (Q == 0) hi_bits = _mm256_and_si256(_mm256_slli_epi32(hv, 8), m700);
                        else if constexpr (Q == 1) hi_bits = _mm256_and_si256(_mm256_slli_epi32(hv, 4), m700);
                        else if constexpr (Q == 2) hi_bits = _mm256_and_si256(hv, m700);
                        else hi_bits = _mm256_and_si256(_mm256_srli_epi32(hv, 4), m700);
                    }
                    const __m256i idx = _mm256_or_si256(lo8, hi_bits);
                    const __m256i q0 = _mm256_i32gather_epi64(g64, _mm256_castsi256_si128(idx), 8);
                    const __m256i q1 = _mm256_i32gather_epi64(g64, _mm256_extracti128_si256(idx, 1), 8);
                    const __m256i aq = loadActQWordAVX2(a, Q);
                    const __m256i m0 = _mm256_maddubs_epi16(q0, aq);
                    const __m256i m1 = _mm256_maddubs_epi16(q1, aq);
                    s0 = first ? m0 : _mm256_add_epi16(s0, m0);
                    s1 = first ? m1 : _mm256_add_epi16(s1, m1);
                };
                if constexpr (Codebook == 16)
                {
                    __m256i s0, s1;
                    step_q.template operator()<0>(s0, s1, true);
                    step_q.template operator()<1>(s0, s1, false);
                    step_q.template operator()<2>(s0, s1, false);
                    step_q.template operator()<3>(s0, s1, false);
                    dot_lo = _mm256_permute4x64_epi64(
                        _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16)), 0xD8);
                    dot_hi = _mm256_setzero_si256();
                    const I code = std::bit_cast<I>(_mm256_and_si256(_mm256_srli_epi32(hv, 12), _mm256_set1_epi32(15)));
                    fac = loadBlockFactorsFromCodeAVX2<16>(unit, col, code, sb_word);
                }
                else
                {
                    __m256i s0, s1;
                    step_q.template operator()<0>(s0, s1, true);
                    step_q.template operator()<1>(s0, s1, false);
                    dot_lo = _mm256_permute4x64_epi64(
                        _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16)), 0xD8);
                    step_q.template operator()<2>(s0, s1, true);
                    step_q.template operator()<3>(s0, s1, false);
                    dot_hi = _mm256_permute4x64_epi64(
                        _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16)), 0xD8);
                    fac = loadBlockFactorsAVX2<17>(unit, data_stride, col, sb_word);
                }
            }
            else
            {
                // Scalar fallback for microcoded-gather CPUs (Zen 1/2/3, GDS-mitigated Skylake/ICL).
                const uint8_t *const p0 = unit + col * 4;
                uint16_t h16[8];
                std::memcpy(h16, unit + 256 + col * 2, 16);
                uint32_t h[8];
#pragma GCC unroll 8
                for (int c = 0; c < 8; ++c) h[c] = h16[c];
                auto step_q = [&]<int Q>(__m256i &s16_0, __m256i &s16_1, bool first) noexcept {
                    auto idx_c = [&](int c) noexcept -> uint32_t {
                        uint32_t hi_bits;
                        if constexpr (Codebook == 16)
                        {
                            if constexpr (Q == 0) hi_bits = (h[c] << 8) & 0x700u;
                            else if constexpr (Q == 1) hi_bits = (h[c] << 5) & 0x700u;
                            else if constexpr (Q == 2) hi_bits = (h[c] << 2) & 0x700u;
                            else hi_bits = (h[c] >> 1) & 0x700u;
                        }
                        else
                        {
                            if constexpr (Q == 0) hi_bits = (h[c] << 8) & 0x700u;
                            else if constexpr (Q == 1) hi_bits = (h[c] << 4) & 0x700u;
                            else if constexpr (Q == 2) hi_bits = h[c] & 0x700u;
                            else hi_bits = (h[c] >> 4) & 0x700u;
                        }
                        return static_cast<uint32_t>(p0[c * 4 + Q]) | hi_bits;
                    };
                    __m256i q0, q1;
                    loadGridPairPairedDirectAVX2(
                        grid,
                        idx_c(0), idx_c(1), idx_c(2), idx_c(3),
                        idx_c(4), idx_c(5), idx_c(6), idx_c(7),
                        q0, q1);
                    const __m256i aq = loadActQWordAVX2(a, Q);
                    const __m256i m0 = _mm256_maddubs_epi16(q0, aq);
                    const __m256i m1 = _mm256_maddubs_epi16(q1, aq);
                    s16_0 = first ? m0 : _mm256_add_epi16(s16_0, m0);
                    s16_1 = first ? m1 : _mm256_add_epi16(s16_1, m1);
                };
                if constexpr (Codebook == 16)
                {
                    __m256i s0, s1;
                    step_q.template operator()<0>(s0, s1, true);
                    step_q.template operator()<1>(s0, s1, false);
                    step_q.template operator()<2>(s0, s1, false);
                    step_q.template operator()<3>(s0, s1, false);
                    dot_lo = _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16));
                    dot_hi = _mm256_setzero_si256();
                    const __m256i h1v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(h16)));
                    const I code = std::bit_cast<I>(_mm256_and_si256(_mm256_srli_epi32(h1v, 12), _mm256_set1_epi32(15)));
                    fac = loadBlockFactorsFromCodeAVX2<16>(unit, col, code, sb_word);
                }
                else
                {
                    __m256i s0, s1;
                    step_q.template operator()<0>(s0, s1, true);
                    step_q.template operator()<1>(s0, s1, false);
                    dot_lo = _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16));
                    step_q.template operator()<2>(s0, s1, true);
                    step_q.template operator()<3>(s0, s1, false);
                    dot_hi = _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16));
                    fac = loadBlockFactorsAVX2<17>(unit, data_stride, col, sb_word);
                }
            }
        }
        else if constexpr (Codebook == 11)
        {
            const uint8_t *const p0 = unit + 0 * 256 + col * 4;
            const uint8_t *const p1 = unit + 1 * 256 + col * 4;
            const uint8_t *const p2 = unit + 2 * 256 + col * 4;
            const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p2));
            const __m256i w3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(unit + 768 + col)));
            if constexpr (!UnsignedBiased && UseGather)
            {
                // Unbiased (!has_m128) + hardware-pipelined vpgatherdd in natural [c0..c7] order:
                // iq3s_grid in [1, 15] -> 8 * 2 * 15 * 127 = 30,480 <= 32,767 -> ALL 8 groups in 1 s16 YMM,
                // 1 vpmaddwd, 0 vphaddd, 0 bias subtraction, 0 GPR spills!
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                const __m256i mFF = _mm256_set1_epi32(0xFF);
                const __m256i m100 = _mm256_set1_epi32(0x100);
                const int *const g32 = reinterpret_cast<const int *>(iq3s_grid);
                __m256i s16 = _mm256_setzero_si256();
                auto step_q = [&]<int Q, int SByte>(__m256i pq_w, __m256i sw) noexcept {
                    constexpr int g0 = 2 * Q, g1 = 2 * Q + 1;
                    constexpr int o0 = g0 % 4, o1 = g1 % 4;
                    const __m256i signs = repLaneByteAVX2<SByte>(sw);
                    const __m256i lo0 = (o0 == 0) ? _mm256_and_si256(pq_w, mFF)
                                                  : _mm256_and_si256(_mm256_srli_epi32(pq_w, o0 * 8), mFF);
                    const __m256i idx0 = _mm256_or_si256(lo0, _mm256_and_si256(_mm256_slli_epi32(w2, 8 - g0), m100));
                    const __m256i v0 = _mm256_i32gather_epi32(g32, idx0, 4);
                    s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(v0, signActLaneAVX2<0>(loadActWordAVX2(a, g0), signs)));

                    const __m256i lo1 = _mm256_and_si256(_mm256_srli_epi32(pq_w, o1 * 8), mFF);
                    const __m256i idx1 = _mm256_or_si256(lo1, _mm256_and_si256(_mm256_slli_epi32(w2, 8 - g1), m100));
                    const __m256i v1 = _mm256_i32gather_epi32(g32, idx1, 4);
                    s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(v1, signActLaneAVX2<1>(loadActWordAVX2(a, g1), signs)));
                };
                step_q.template operator()<0, 1>(w0, w2);
                step_q.template operator()<1, 2>(w0, w2);
                step_q.template operator()<2, 3>(w1, w2);
                step_q.template operator()<3, 0>(w1, w3);
                dot_lo = _mm256_madd_epi16(s16, ones16);
                dot_hi = _mm256_setzero_si256();
            }
            else
            {
                const __m256i qh_shuf = _mm256_setr_epi8(
                    0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                    0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
                const __m256i qh_v = _mm256_shuffle_epi8(w2, qh_shuf);
                const uint64_t qh8 = static_cast<uint64_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(qh_v)))) |
                                     (static_cast<uint64_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(qh_v, 1)))) << 32);
                __m256i s16_0 = _mm256_setzero_si256(), s16_1 = _mm256_setzero_si256();
                const uint32_t *const tbl = UnsignedBiased ? x86::kIQ3SGridPlus16.data() : iq3s_grid;
                auto step_q = [&]<int Q, int SByte>(const uint8_t *pq, __m256i sw) noexcept {
                    constexpr int g0 = 2 * Q, g1 = 2 * Q + 1;
                    constexpr int o0 = g0 % 4, o1 = g1 % 4;
                    auto i_g0 = [&](int c) noexcept -> uint32_t {
                        const uint32_t qhc = static_cast<uint32_t>(qh8 >> (c * 8));
                        return static_cast<uint32_t>(pq[c * 4 + o0]) | ((qhc << (8 - g0)) & 0x100u);
                    };
                    auto i_g1 = [&](int c) noexcept -> uint32_t {
                        const uint32_t qhc = static_cast<uint32_t>(qh8 >> (c * 8));
                        return static_cast<uint32_t>(pq[c * 4 + o1]) | ((qhc << (8 - g1)) & 0x100u);
                    };
                    __m256i q0, q1;
                    loadGrid4PairPairedDirectAVX2(
                        tbl,
                        i_g0(0), i_g1(0), i_g0(1), i_g1(1), i_g0(2), i_g1(2), i_g0(3), i_g1(3),
                        i_g0(4), i_g1(4), i_g0(5), i_g1(5), i_g0(6), i_g1(6), i_g0(7), i_g1(7),
                        q0, q1);
                    const __m256i aq = loadActQWordAVX2(a, Q);
                    if constexpr (!UnsignedBiased)
                    {
                        s16_0 = _mm256_add_epi16(s16_0, _mm256_maddubs_epi16(q0, signActPairedAVX2(aq, repPairedSignByteAVX2<SByte, 0>(sw))));
                        s16_1 = _mm256_add_epi16(s16_1, _mm256_maddubs_epi16(q1, signActPairedAVX2(aq, repPairedSignByteAVX2<SByte, 1>(sw))));
                    }
                    else
                    {
                        const __m256i u0 = signGridIQ3SPlus16PairedAVX2(q0, repPairedSignByteAVX2<SByte, 0>(sw));
                        const __m256i u1 = signGridIQ3SPlus16PairedAVX2(q1, repPairedSignByteAVX2<SByte, 1>(sw));
                        s16_0 = _mm256_add_epi16(s16_0, _mm256_maddubs_epi16(u0, aq));
                        s16_1 = _mm256_add_epi16(s16_1, _mm256_maddubs_epi16(u1, aq));
                    }
                };
                step_q.template operator()<0, 1>(p0, w2);
                step_q.template operator()<1, 2>(p0, w2);
                step_q.template operator()<2, 3>(p1, w2);
                step_q.template operator()<3, 0>(p1, w3);
                dot_lo = _mm256_hadd_epi32(_mm256_madd_epi16(s16_0, ones16), _mm256_madd_epi16(s16_1, ones16));
                dot_hi = _mm256_setzero_si256();
            }
            fac = loadBlockFactorsAVX2<11>(unit, data_stride, col, sb_word);
        }
        else if constexpr (Codebook == 12)
        {
            const uint8_t *const p0 = unit + 0 * 256 + col * 4;
            const uint8_t *const p1 = unit + 1 * 256 + col * 4;
            const __m256i w2_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 2 * 256 + col * 4));
            const __m256i w2 = restoreSignParityAVX2(w2_raw);
            if constexpr (!UnsignedBiased && UseGather)
            {
                // Hardware-pipelined vpgatherdd in natural [c0..c7] order:
                // 2 groups per vpmaddwd (2 * 2 * 62 * 127 = 31,496 <= 32,767), 0 vphaddd, 0 GPR spills!
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
                const __m256i mFF = _mm256_set1_epi32(0xFF);
                const int *const g32 = reinterpret_cast<const int *>(iq3xxs_grid);
                auto step_q = [&]<int Q>(__m256i pq_w) noexcept -> __m256i {
                    constexpr int g0 = 2 * Q, g1 = 2 * Q + 1;
                    constexpr int o0 = g0 % 4, o1 = g1 % 4;
                    const __m256i signs = repLaneByteAVX2<Q>(w2);
                    const __m256i idx0 = (o0 == 0) ? _mm256_and_si256(pq_w, mFF)
                                                   : _mm256_and_si256(_mm256_srli_epi32(pq_w, o0 * 8), mFF);
                    const __m256i idx1 = _mm256_and_si256(_mm256_srli_epi32(pq_w, o1 * 8), mFF);
                    const __m256i v0 = _mm256_i32gather_epi32(g32, idx0, 4);
                    const __m256i v1 = _mm256_i32gather_epi32(g32, idx1, 4);
                    __m256i s16 = _mm256_maddubs_epi16(v0, signActLaneAVX2<0>(loadActWordAVX2(a, g0), signs));
                    s16 = _mm256_add_epi16(s16, _mm256_maddubs_epi16(v1, signActLaneAVX2<1>(loadActWordAVX2(a, g1), signs)));
                    return _mm256_madd_epi16(s16, ones16);
                };
                dot_lo = _mm256_add_epi32(
                    _mm256_add_epi32(step_q.template operator()<0>(w0), step_q.template operator()<1>(w0)),
                    _mm256_add_epi32(step_q.template operator()<2>(w1), step_q.template operator()<3>(w1)));
                dot_hi = _mm256_setzero_si256();
            }
            else if constexpr (!UnsignedBiased)
            {
                auto pair_q = [&]<int Q0, int Q1>(const uint8_t *pq) noexcept -> __m256i {
                    __m256i s0, s1;
                    {
                        constexpr int o0 = (2 * Q0) % 4, o1 = (2 * Q0 + 1) % 4;
                        __m256i q0, q1;
                        loadGrid4PairPairedDirectAVX2(
                            iq3xxs_grid,
                            pq[0 * 4 + o0], pq[0 * 4 + o1], pq[1 * 4 + o0], pq[1 * 4 + o1],
                            pq[2 * 4 + o0], pq[2 * 4 + o1], pq[3 * 4 + o0], pq[3 * 4 + o1],
                            pq[4 * 4 + o0], pq[4 * 4 + o1], pq[5 * 4 + o0], pq[5 * 4 + o1],
                            pq[6 * 4 + o0], pq[6 * 4 + o1], pq[7 * 4 + o0], pq[7 * 4 + o1],
                            q0, q1);
                        const __m256i aq = loadActQWordAVX2(a, Q0);
                        s0 = _mm256_maddubs_epi16(q0, signActPairedAVX2(aq, repPairedSignByteAVX2<Q0, 0>(w2)));
                        s1 = _mm256_maddubs_epi16(q1, signActPairedAVX2(aq, repPairedSignByteAVX2<Q0, 1>(w2)));
                    }
                    {
                        constexpr int o0 = (2 * Q1) % 4, o1 = (2 * Q1 + 1) % 4;
                        __m256i q0, q1;
                        loadGrid4PairPairedDirectAVX2(
                            iq3xxs_grid,
                            pq[0 * 4 + o0], pq[0 * 4 + o1], pq[1 * 4 + o0], pq[1 * 4 + o1],
                            pq[2 * 4 + o0], pq[2 * 4 + o1], pq[3 * 4 + o0], pq[3 * 4 + o1],
                            pq[4 * 4 + o0], pq[4 * 4 + o1], pq[5 * 4 + o0], pq[5 * 4 + o1],
                            pq[6 * 4 + o0], pq[6 * 4 + o1], pq[7 * 4 + o0], pq[7 * 4 + o1],
                            q0, q1);
                        const __m256i aq = loadActQWordAVX2(a, Q1);
                        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(q0, signActPairedAVX2(aq, repPairedSignByteAVX2<Q1, 0>(w2))));
                        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(q1, signActPairedAVX2(aq, repPairedSignByteAVX2<Q1, 1>(w2))));
                    }
                    return _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16));
                };
                dot_lo = _mm256_add_epi32(pair_q.template operator()<0, 1>(p0), pair_q.template operator()<2, 3>(p1));
                dot_hi = _mm256_setzero_si256();
            }
            else
            {
                dot_lo = _mm256_setzero_si256();
                dot_hi = _mm256_setzero_si256();
                auto step_q = [&]<int Q>(const uint8_t *pq) noexcept {
                    constexpr int o0 = (2 * Q) % 4, o1 = (2 * Q + 1) % 4;
                    __m256i q0, q1;
                    loadGrid4PairPairedDirectAVX2(
                        iq3xxs_grid,
                        pq[0 * 4 + o0], pq[0 * 4 + o1], pq[1 * 4 + o0], pq[1 * 4 + o1],
                        pq[2 * 4 + o0], pq[2 * 4 + o1], pq[3 * 4 + o0], pq[3 * 4 + o1],
                        pq[4 * 4 + o0], pq[4 * 4 + o1], pq[5 * 4 + o0], pq[5 * 4 + o1],
                        pq[6 * 4 + o0], pq[6 * 4 + o1], pq[7 * 4 + o0], pq[7 * 4 + o1],
                        q0, q1);
                    const __m256i u0 = signGridPlus64PairedAVX2(q0, repPairedSignByteAVX2<Q, 0>(w2));
                    const __m256i u1 = signGridPlus64PairedAVX2(q1, repPairedSignByteAVX2<Q, 1>(w2));
                    const __m256i aq = loadActQWordAVX2(a, Q);
                    const __m256i m0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, aq), ones16);
                    const __m256i m1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, aq), ones16);
                    dot_lo = _mm256_add_epi32(dot_lo, _mm256_hadd_epi32(m0, m1));
                };
                step_q.template operator()<0>(p0);
                step_q.template operator()<1>(p0);
                step_q.template operator()<2>(p1);
                step_q.template operator()<3>(p1);
            }
            const I rw = std::bit_cast<I>(w2_raw);
            const I code = ((rw >> 7) & 1) | ((rw >> 14) & 2) | ((rw >> 21) & 4) | ((rw >> 28) & 8);
            fac = loadBlockFactorsFromCodeAVX2<12>(unit, col, code, sb_word);
        }
        else
        {
            // IQ2_S (13), IQ2_XS (14), IQ2_XXS (15): SIMD vpgatherdq (IQ2_S/IQ2_XS) or scalar64 (IQ2_XXS / fallback).
            static_assert(Codebook == 13 || Codebook == 14 || Codebook == 15);
            const uint8_t *const p0 = unit + 0 * 256 + col * 4;
            const uint8_t *const p1 = unit + 1 * 256 + col * 4;
            const __m256i w1_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
            const __m256i w1 = (Codebook == 13) ? w1_raw : restoreSignParityAVX2(w1_raw);
            [[maybe_unused]] const __m256i w2_raw = (Codebook == 15) ? _mm256_setzero_si256()
                : _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(unit + 512 + col)));
            [[maybe_unused]] const __m256i w2 = (Codebook == 14) ? restoreSignParityAVX2(w2_raw) : w2_raw;
            const uint64_t *const table = (Codebook == 13) ? iq2s_grid
                : (Codebook == 15) ? iq2xxs_grid : iq2xs_grid;

            if constexpr (!UnsignedBiased && UseGather && (Codebook == 13 || Codebook == 14))
            {
                // Pure SIMD index merge + hardware-pipelined vpgatherdq (0 GPR spills!).
                const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p0));
                const __m256i mFF = _mm256_set1_epi32(0xFF);
                const __m256i mHi = _mm256_set1_epi32((Codebook == 13) ? 0x300 : 0x100);
                const long long *const g64 = reinterpret_cast<const long long *>(table);
                auto pair_q = [&]<int Q0, int Q1>() noexcept -> __m256i {
                    __m256i s0, s1;
                    {
                        const __m256i lo = (Q0 == 0) ? _mm256_and_si256(w0, mFF)
                                                     : _mm256_and_si256(_mm256_srli_epi32(w0, Q0 * 8), mFF);
                        constexpr int sh = (Codebook == 13) ? (8 - Q0 * 2) : (8 - Q0);
                        const __m256i idx = _mm256_or_si256(lo, _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh), mHi));
                        const __m256i q0 = _mm256_i32gather_epi64(g64, _mm256_castsi256_si128(idx), 8);
                        const __m256i q1 = _mm256_i32gather_epi64(g64, _mm256_extracti128_si256(idx, 1), 8);
                        constexpr int sb = 5 + Q0;
                        const __m256i sw = (sb < 8) ? w1 : w2;
                        const __m256i aq = loadActQWordAVX2(a, Q0);
                        s0 = _mm256_maddubs_epi16(q0, signActPairedAVX2(aq, repGather64SignByteAVX2<sb % 4, 0>(sw)));
                        s1 = _mm256_maddubs_epi16(q1, signActPairedAVX2(aq, repGather64SignByteAVX2<sb % 4, 1>(sw)));
                    }
                    {
                        const __m256i lo = _mm256_and_si256(_mm256_srli_epi32(w0, Q1 * 8), mFF);
                        constexpr int sh = (Codebook == 13) ? (8 - Q1 * 2) : (8 - Q1);
                        const __m256i idx = _mm256_or_si256(lo, _mm256_and_si256(_mm256_slli_epi32(w1_raw, sh), mHi));
                        const __m256i q0 = _mm256_i32gather_epi64(g64, _mm256_castsi256_si128(idx), 8);
                        const __m256i q1 = _mm256_i32gather_epi64(g64, _mm256_extracti128_si256(idx, 1), 8);
                        constexpr int sb = 5 + Q1;
                        const __m256i sw = (sb < 8) ? w1 : w2;
                        const __m256i aq = loadActQWordAVX2(a, Q1);
                        s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(q0, signActPairedAVX2(aq, repGather64SignByteAVX2<sb % 4, 0>(sw))));
                        s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(q1, signActPairedAVX2(aq, repGather64SignByteAVX2<sb % 4, 1>(sw))));
                    }
                    return _mm256_permute4x64_epi64(
                        _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16)), 0xD8);
                };
                dot_lo = pair_q.template operator()<0, 1>();
                dot_hi = pair_q.template operator()<2, 3>();
            }
            else
            {
                [[maybe_unused]] uint64_t qh8 = 0;
                if constexpr (Codebook == 13 || Codebook == 14)
                {
                    const __m256i qh_shuf = _mm256_setr_epi8(
                        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                        0, 4, 8, 12, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
                    const __m256i qh_v = _mm256_shuffle_epi8(w1_raw, qh_shuf);
                    qh8 = static_cast<uint64_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_castsi256_si128(qh_v)))) |
                          (static_cast<uint64_t>(static_cast<uint32_t>(_mm_cvtsi128_si32(_mm256_extracti128_si256(qh_v, 1)))) << 32);
                }
                auto load_q = [&]<int Q>(__m256i &q0, __m256i &q1) noexcept {
                    auto idx_c = [&](int c) noexcept -> uint32_t {
                        uint32_t v = p0[c * 4 + Q];
                        if constexpr (Codebook == 13)
                            v |= (static_cast<uint32_t>(qh8 >> (c * 8)) << (8 - Q * 2)) & 0x300u;
                        else if constexpr (Codebook == 14)
                            v |= (static_cast<uint32_t>(qh8 >> (c * 8)) << (8 - Q)) & 0x100u;
                        return v;
                    };
                    loadGridPairPairedDirectAVX2(
                        table,
                        idx_c(0), idx_c(1), idx_c(2), idx_c(3),
                        idx_c(4), idx_c(5), idx_c(6), idx_c(7),
                        q0, q1);
                };
                if constexpr (!UnsignedBiased)
                {
                    auto pair_q = [&]<int Q0, int Q1>() noexcept -> __m256i {
                        __m256i s0, s1;
                        {
                            __m256i q0, q1;
                            load_q.template operator()<Q0>(q0, q1);
                            constexpr int sb = (Codebook == 15) ? (4 + Q0) : (5 + Q0);
                            const __m256i sw = (sb < 8) ? w1 : w2;
                            const __m256i aq = loadActQWordAVX2(a, Q0);
                            s0 = _mm256_maddubs_epi16(q0, signActPairedAVX2(aq, repPairedSignByteAVX2<sb % 4, 0>(sw)));
                            s1 = _mm256_maddubs_epi16(q1, signActPairedAVX2(aq, repPairedSignByteAVX2<sb % 4, 1>(sw)));
                        }
                        {
                            __m256i q0, q1;
                            load_q.template operator()<Q1>(q0, q1);
                            constexpr int sb = (Codebook == 15) ? (4 + Q1) : (5 + Q1);
                            const __m256i sw = (sb < 8) ? w1 : w2;
                            const __m256i aq = loadActQWordAVX2(a, Q1);
                            s0 = _mm256_add_epi16(s0, _mm256_maddubs_epi16(q0, signActPairedAVX2(aq, repPairedSignByteAVX2<sb % 4, 0>(sw))));
                            s1 = _mm256_add_epi16(s1, _mm256_maddubs_epi16(q1, signActPairedAVX2(aq, repPairedSignByteAVX2<sb % 4, 1>(sw))));
                        }
                        return _mm256_hadd_epi32(_mm256_madd_epi16(s0, ones16), _mm256_madd_epi16(s1, ones16));
                    };
                    const __m256i d01 = pair_q.template operator()<0, 1>();
                    const __m256i d23 = pair_q.template operator()<2, 3>();
                    if constexpr (Codebook == 15)
                    {
                        dot_lo = _mm256_add_epi32(d01, d23);
                        dot_hi = _mm256_setzero_si256();
                    }
                    else
                    {
                        dot_lo = d01;
                        dot_hi = d23;
                    }
                }
                else
                {
                    dot_lo = _mm256_setzero_si256();
                    dot_hi = _mm256_setzero_si256();
                    auto step_q = [&]<int Q>() noexcept {
                        __m256i q0, q1;
                        load_q.template operator()<Q>(q0, q1);
                        constexpr int sign_byte = (Codebook == 15) ? (4 + Q) : (5 + Q);
                        const __m256i sw = (sign_byte < 8) ? w1 : w2;
                        const __m256i u0 = signGridPlus64PairedAVX2(q0, repPairedSignByteAVX2<sign_byte % 4, 0>(sw));
                        const __m256i u1 = signGridPlus64PairedAVX2(q1, repPairedSignByteAVX2<sign_byte % 4, 1>(sw));
                        const __m256i aq = loadActQWordAVX2(a, Q);
                        const __m256i m0 = _mm256_madd_epi16(_mm256_maddubs_epi16(u0, aq), ones16);
                        const __m256i m1 = _mm256_madd_epi16(_mm256_maddubs_epi16(u1, aq), ones16);
                        const __m256i d = _mm256_hadd_epi32(m0, m1);
                        if constexpr (Codebook == 15 || Q < 2)
                            dot_lo = _mm256_add_epi32(dot_lo, d);
                        else
                            dot_hi = _mm256_add_epi32(dot_hi, d);
                    };
                    step_q.template operator()<0>();
                    step_q.template operator()<1>();
                    step_q.template operator()<2>();
                    step_q.template operator()<3>();
                }
            }
            if constexpr (Codebook == 15)
            {
                const I rw = std::bit_cast<I>(w1_raw);
                const I code = ((rw >> 7) & 1) | ((rw >> 14) & 2) | ((rw >> 21) & 4) | ((rw >> 28) & 8);
                fac = loadBlockFactorsFromCodeAVX2<15>(unit, col, code, sb_word);
            }
            else if constexpr (Codebook == 14)
            {
                const I rw1 = std::bit_cast<I>(w1_raw);
                const I rw2 = std::bit_cast<I>(w2_raw);
                const I code = ((rw1 >> 15) & 1) | ((rw1 >> 22) & 2) | ((rw1 >> 29) & 4) | ((rw2 >> 4) & 8) | (rw1 & 0xF0);
                fac = loadBlockFactorsFromCodeAVX2<14>(unit, col, code, sb_word);
            }
            else
            {
                fac = loadBlockFactorsAVX2<13>(unit, data_stride, col, sb_word);
            }
        }
    }

    /** @brief 16-column (2-strip = 1 cache line) M=1 decode sharing all 8 activation broadcasts for Q2_K & Q3_K. */
    template <int Codebook>
    [[gnu::always_inline]] inline void decodeAndDotCompactM1PairAVX2(
        const uint8_t *unit, int data_stride, int col0,
        typename SIMD<8>::I sb_word0, typename SIMD<8>::I sb_word1,
        const Q8_1Block &a,
        __m256i &dot_lo0, __m256i &dot_hi0, BlockFactorsAVX2 &fac0,
        __m256i &dot_lo1, __m256i &dot_hi1, BlockFactorsAVX2 &fac1) noexcept
    {
        static_assert(Codebook == 9 || Codebook == 10);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256i m3 = _mm256_set1_epi32(0x03030303);
        const int col1 = col0 + 8;

        if constexpr (Codebook == 10)
        {
            const __m256i w0a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 0 * 256 + col0 * 4));
            const __m256i w0b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 0 * 256 + col1 * 4));
            __m256i s0a, s0b;
            {
                const __m256i aw = loadActWordAVX2(a, 0);
                s0a = _mm256_maddubs_epi16(_mm256_and_si256(w0a, m3), aw);
                s0b = _mm256_maddubs_epi16(_mm256_and_si256(w0b, m3), aw);
            }
            {
                const __m256i aw = loadActWordAVX2(a, 1);
                s0a = _mm256_add_epi16(s0a, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w0a, 2), m3), aw));
                s0b = _mm256_add_epi16(s0b, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w0b, 2), m3), aw));
            }
            {
                const __m256i aw = loadActWordAVX2(a, 2);
                s0a = _mm256_add_epi16(s0a, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w0a, 4), m3), aw));
                s0b = _mm256_add_epi16(s0b, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w0b, 4), m3), aw));
            }
            {
                const __m256i aw = loadActWordAVX2(a, 3);
                s0a = _mm256_add_epi16(s0a, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w0a, 6), m3), aw));
                s0b = _mm256_add_epi16(s0b, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w0b, 6), m3), aw));
            }
            dot_lo0 = _mm256_madd_epi16(s0a, ones16);
            dot_lo1 = _mm256_madd_epi16(s0b, ones16);

            const __m256i w1a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 1 * 256 + col0 * 4));
            const __m256i w1b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 1 * 256 + col1 * 4));
            __m256i s1a, s1b;
            {
                const __m256i aw = loadActWordAVX2(a, 4);
                s1a = _mm256_maddubs_epi16(_mm256_and_si256(w1a, m3), aw);
                s1b = _mm256_maddubs_epi16(_mm256_and_si256(w1b, m3), aw);
            }
            {
                const __m256i aw = loadActWordAVX2(a, 5);
                s1a = _mm256_add_epi16(s1a, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w1a, 2), m3), aw));
                s1b = _mm256_add_epi16(s1b, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w1b, 2), m3), aw));
            }
            {
                const __m256i aw = loadActWordAVX2(a, 6);
                s1a = _mm256_add_epi16(s1a, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w1a, 4), m3), aw));
                s1b = _mm256_add_epi16(s1b, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w1b, 4), m3), aw));
            }
            {
                const __m256i aw = loadActWordAVX2(a, 7);
                s1a = _mm256_add_epi16(s1a, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w1a, 6), m3), aw));
                s1b = _mm256_add_epi16(s1b, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(w1b, 6), m3), aw));
            }
            dot_hi0 = _mm256_madd_epi16(s1a, ones16);
            dot_hi1 = _mm256_madd_epi16(s1b, ones16);
            fac0 = loadBlockFactorsAVX2<10>(unit, data_stride, col0, sb_word0);
            fac1 = loadBlockFactorsAVX2<10>(unit, data_stride, col1, sb_word1);
        }
        else // Codebook == 9 (Q3_K)
        {
            const __m256i m4 = _mm256_set1_epi8(4);
            const __m256i b_lo = _mm256_set1_epi32(0x08040201);
            const __m256i b_hi = _mm256_set1_epi32(static_cast<int>(0x80402010u));
            auto hi_bit = [&](__m256i rep, __m256i bits) noexcept -> __m256i {
                return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep, bits), bits), m4);
            };
            auto do_half = [&]<int Half>(int col, __m256i aw0, __m256i aw1, __m256i aw2, __m256i aw3) noexcept -> __m256i {
                const __m256i wq = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + Half * 256 + col * 4));
                const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 2 * 256 + col * 4));
                const __m256i r0 = repLaneByteAVX2<Half * 2 + 0>(w2);
                __m256i s = _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(wq, m3), hi_bit(r0, b_lo)), aw0);
                s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(wq, 2), m3), hi_bit(r0, b_hi)), aw1));
                const __m256i r1 = repLaneByteAVX2<Half * 2 + 1>(w2);
                s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(wq, 4), m3), hi_bit(r1, b_lo)), aw2));
                s = _mm256_add_epi16(s, _mm256_maddubs_epi16(_mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(wq, 6), m3), hi_bit(r1, b_hi)), aw3));
                return _mm256_madd_epi16(s, ones16);
            };
            {
                const __m256i aw0 = loadActWordAVX2(a, 0);
                const __m256i aw1 = loadActWordAVX2(a, 1);
                const __m256i aw2 = loadActWordAVX2(a, 2);
                const __m256i aw3 = loadActWordAVX2(a, 3);
                dot_lo0 = do_half.template operator()<0>(col0, aw0, aw1, aw2, aw3);
                dot_lo1 = do_half.template operator()<0>(col1, aw0, aw1, aw2, aw3);
            }
            {
                const __m256i aw4 = loadActWordAVX2(a, 4);
                const __m256i aw5 = loadActWordAVX2(a, 5);
                const __m256i aw6 = loadActWordAVX2(a, 6);
                const __m256i aw7 = loadActWordAVX2(a, 7);
                dot_hi0 = do_half.template operator()<1>(col0, aw4, aw5, aw6, aw7);
                dot_hi1 = do_half.template operator()<1>(col1, aw4, aw5, aw6, aw7);
            }
            fac0 = loadBlockFactorsAVX2<9>(unit, data_stride, col0, sb_word0);
            fac1 = loadBlockFactorsAVX2<9>(unit, data_stride, col1, sb_word1);
        }
    }

    /** @brief Decode all 8 four-value groups of one 8-col compact block directly into L1d panel `w_panel[8][32]`.
     * Uses direct GPR index extraction + 6-op parity restoration (zero YMM->stack->GPR stalls and zero YMM spills!).
     */
    template <int Codebook>
    [[gnu::always_inline]] inline void decodeCompactBlockToPanelAVX2(
        const uint8_t *unit, int data_stride, int col, typename SIMD<8>::I sb_word,
        uint8_t (*w_panel)[32], BlockFactorsAVX2 &fac) noexcept
    {
        using Ops = SIMD<8>;
        using I = typename Ops::I;
        auto st = [&](int g, __m256i v) noexcept {
            _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[g]), v);
        };
        if constexpr (Codebook == 10)
        {
            const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 0 * 256 + col * 4));
            const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 1 * 256 + col * 4));
            const __m256i m3 = _mm256_set1_epi32(0x03030303);
            st(0, _mm256_and_si256(w0, m3));
            st(1, _mm256_and_si256(_mm256_srli_epi32(w0, 2), m3));
            st(2, _mm256_and_si256(_mm256_srli_epi32(w0, 4), m3));
            st(3, _mm256_and_si256(_mm256_srli_epi32(w0, 6), m3));
            st(4, _mm256_and_si256(w1, m3));
            st(5, _mm256_and_si256(_mm256_srli_epi32(w1, 2), m3));
            st(6, _mm256_and_si256(_mm256_srli_epi32(w1, 4), m3));
            st(7, _mm256_and_si256(_mm256_srli_epi32(w1, 6), m3));
            fac = loadBlockFactorsAVX2<10>(unit, data_stride, col, sb_word);
        }
        else if constexpr (Codebook == 9)
        {
            const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 0 * 256 + col * 4));
            const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 1 * 256 + col * 4));
            const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 2 * 256 + col * 4));
            const __m256i m3 = _mm256_set1_epi32(0x03030303);
            const __m256i m4 = _mm256_set1_epi8(4);
            const __m256i b_lo = _mm256_set1_epi32(0x08040201);
            const __m256i b_hi = _mm256_set1_epi32(static_cast<int>(0x80402010u));
            auto hi_bit = [&](__m256i rep, __m256i bits) noexcept -> __m256i {
                return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(rep, bits), bits), m4);
            };
            const __m256i r0 = repLaneByteAVX2<0>(w2);
            st(0, _mm256_or_si256(_mm256_and_si256(w0, m3), hi_bit(r0, b_lo)));
            st(1, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 2), m3), hi_bit(r0, b_hi)));
            const __m256i r1 = repLaneByteAVX2<1>(w2);
            st(2, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 4), m3), hi_bit(r1, b_lo)));
            st(3, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w0, 6), m3), hi_bit(r1, b_hi)));
            const __m256i r2 = repLaneByteAVX2<2>(w2);
            st(4, _mm256_or_si256(_mm256_and_si256(w1, m3), hi_bit(r2, b_lo)));
            st(5, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 2), m3), hi_bit(r2, b_hi)));
            const __m256i r3 = repLaneByteAVX2<3>(w2);
            st(6, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 4), m3), hi_bit(r3, b_lo)));
            st(7, _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi32(w1, 6), m3), hi_bit(r3, b_hi)));
            fac = loadBlockFactorsAVX2<9>(unit, data_stride, col, sb_word);
        }
        else if constexpr (Codebook == 11)
        {
            const uint8_t *const p0 = unit + 0 * 256 + col * 4;
            const uint8_t *const p1 = unit + 1 * 256 + col * 4;
            const uint8_t *const p2 = unit + 2 * 256 + col * 4;
            const __m256i w2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p2));
            const __m256i w3 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(unit + 768 + col)));
            uint8_t qh[8];
            for (int c = 0; c < 8; ++c) qh[c] = p2[c * 4];
            auto dec_pair = [&]<int Q>(const uint8_t *pq, __m256i signs) noexcept {
                constexpr int g0 = 2 * Q, g1 = 2 * Q + 1;
                constexpr int o0 = g0 % 4, o1 = g1 % 4;
                const __m256i v0 = loadGrid4DirectAVX2(
                    x86::kIQ3SGridPlus16.data(),
                    static_cast<uint32_t>(pq[0 * 4 + o0]) | (static_cast<uint32_t>((qh[0] >> g0) & 1u) << 8),
                    static_cast<uint32_t>(pq[1 * 4 + o0]) | (static_cast<uint32_t>((qh[1] >> g0) & 1u) << 8),
                    static_cast<uint32_t>(pq[2 * 4 + o0]) | (static_cast<uint32_t>((qh[2] >> g0) & 1u) << 8),
                    static_cast<uint32_t>(pq[3 * 4 + o0]) | (static_cast<uint32_t>((qh[3] >> g0) & 1u) << 8),
                    static_cast<uint32_t>(pq[4 * 4 + o0]) | (static_cast<uint32_t>((qh[4] >> g0) & 1u) << 8),
                    static_cast<uint32_t>(pq[5 * 4 + o0]) | (static_cast<uint32_t>((qh[5] >> g0) & 1u) << 8),
                    static_cast<uint32_t>(pq[6 * 4 + o0]) | (static_cast<uint32_t>((qh[6] >> g0) & 1u) << 8),
                    static_cast<uint32_t>(pq[7 * 4 + o0]) | (static_cast<uint32_t>((qh[7] >> g0) & 1u) << 8));
                const __m256i v1 = loadGrid4DirectAVX2(
                    x86::kIQ3SGridPlus16.data(),
                    static_cast<uint32_t>(pq[0 * 4 + o1]) | (static_cast<uint32_t>((qh[0] >> g1) & 1u) << 8),
                    static_cast<uint32_t>(pq[1 * 4 + o1]) | (static_cast<uint32_t>((qh[1] >> g1) & 1u) << 8),
                    static_cast<uint32_t>(pq[2 * 4 + o1]) | (static_cast<uint32_t>((qh[2] >> g1) & 1u) << 8),
                    static_cast<uint32_t>(pq[3 * 4 + o1]) | (static_cast<uint32_t>((qh[3] >> g1) & 1u) << 8),
                    static_cast<uint32_t>(pq[4 * 4 + o1]) | (static_cast<uint32_t>((qh[4] >> g1) & 1u) << 8),
                    static_cast<uint32_t>(pq[5 * 4 + o1]) | (static_cast<uint32_t>((qh[5] >> g1) & 1u) << 8),
                    static_cast<uint32_t>(pq[6 * 4 + o1]) | (static_cast<uint32_t>((qh[6] >> g1) & 1u) << 8),
                    static_cast<uint32_t>(pq[7 * 4 + o1]) | (static_cast<uint32_t>((qh[7] >> g1) & 1u) << 8));
                st(g0, signGridIQ3SPlus16AVX2<0>(v0, signs));
                st(g1, signGridIQ3SPlus16AVX2<1>(v1, signs));
            };
            dec_pair.template operator()<0>(p0, repLaneByteAVX2<1>(w2));
            dec_pair.template operator()<1>(p0, repLaneByteAVX2<2>(w2));
            dec_pair.template operator()<2>(p1, repLaneByteAVX2<3>(w2));
            dec_pair.template operator()<3>(p1, repLaneByteAVX2<0>(w3));
            fac = loadBlockFactorsAVX2<11>(unit, data_stride, col, sb_word);
        }
        else if constexpr (Codebook == 12)
        {
            const uint8_t *const p0 = unit + 0 * 256 + col * 4;
            const uint8_t *const p1 = unit + 1 * 256 + col * 4;
            const __m256i w2_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 2 * 256 + col * 4));
            const __m256i w2 = restoreSignParityAVX2(w2_raw);
            auto dec_pair = [&]<int Q>(const uint8_t *pq, __m256i signs) noexcept {
                constexpr int g0 = 2 * Q, g1 = 2 * Q + 1;
                constexpr int o0 = g0 % 4, o1 = g1 % 4;
                const __m256i v0 = loadGrid4DirectAVX2(
                    iq3xxs_grid, pq[0 * 4 + o0], pq[1 * 4 + o0], pq[2 * 4 + o0], pq[3 * 4 + o0],
                    pq[4 * 4 + o0], pq[5 * 4 + o0], pq[6 * 4 + o0], pq[7 * 4 + o0]);
                const __m256i v1 = loadGrid4DirectAVX2(
                    iq3xxs_grid, pq[0 * 4 + o1], pq[1 * 4 + o1], pq[2 * 4 + o1], pq[3 * 4 + o1],
                    pq[4 * 4 + o1], pq[5 * 4 + o1], pq[6 * 4 + o1], pq[7 * 4 + o1]);
                st(g0, signGridPlus64AVX2<0>(v0, signs));
                st(g1, signGridPlus64AVX2<1>(v1, signs));
            };
            dec_pair.template operator()<0>(p0, repLaneByteAVX2<0>(w2));
            dec_pair.template operator()<1>(p0, repLaneByteAVX2<1>(w2));
            dec_pair.template operator()<2>(p1, repLaneByteAVX2<2>(w2));
            dec_pair.template operator()<3>(p1, repLaneByteAVX2<3>(w2));
            const I rw = std::bit_cast<I>(w2_raw);
            const I code = ((rw >> 7) & 1) | ((rw >> 14) & 2) | ((rw >> 21) & 4) | ((rw >> 28) & 8);
            fac = loadBlockFactorsFromCodeAVX2<12>(unit, col, code, sb_word);
        }
        else if constexpr (Codebook == 16 || Codebook == 17)
        {
            const uint8_t *const p0 = unit + 0 * 256 + col * 4;
            uint16_t h16[8];
            std::memcpy(h16, unit + 256 + col * 2, 16);
            uint32_t h[8];
#pragma GCC unroll 8
            for (int c = 0; c < 8; ++c) h[c] = h16[c];
            const uint64_t *const grid = kIQ1SGridPlus1.data();
            auto dec_q = [&]<int Q>() noexcept {
                auto idx_c = [&](int c) noexcept -> uint32_t {
                    uint32_t hi_bits;
                    if constexpr (Codebook == 16)
                    {
                        if constexpr (Q == 0) hi_bits = (h[c] << 8) & 0x700u;
                        else if constexpr (Q == 1) hi_bits = (h[c] << 5) & 0x700u;
                        else if constexpr (Q == 2) hi_bits = (h[c] << 2) & 0x700u;
                        else hi_bits = (h[c] >> 1) & 0x700u;
                    }
                    else
                    {
                        if constexpr (Q == 0) hi_bits = (h[c] << 8) & 0x700u;
                        else if constexpr (Q == 1) hi_bits = (h[c] << 4) & 0x700u;
                        else if constexpr (Q == 2) hi_bits = h[c] & 0x700u;
                        else hi_bits = (h[c] >> 4) & 0x700u;
                    }
                    return static_cast<uint32_t>(p0[c * 4 + Q]) | hi_bits;
                };
                __m256i lo, hi;
                loadGridPairDirectAVX2(
                    grid,
                    idx_c(0), idx_c(1), idx_c(2), idx_c(3),
                    idx_c(4), idx_c(5), idx_c(6), idx_c(7),
                    lo, hi);
                st(2 * Q + 0, lo);
                st(2 * Q + 1, hi);
            };
            dec_q.template operator()<0>();
            dec_q.template operator()<1>();
            dec_q.template operator()<2>();
            dec_q.template operator()<3>();
            if constexpr (Codebook == 16)
            {
                const __m256i h1v = _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(h16)));
                const I code = std::bit_cast<I>(_mm256_and_si256(_mm256_srli_epi32(h1v, 12), _mm256_set1_epi32(15)));
                fac = loadBlockFactorsFromCodeAVX2<16>(unit, col, code, sb_word);
            }
            else
            {
                fac = loadBlockFactorsAVX2<17>(unit, data_stride, col, sb_word);
            }
        }
        else
        {
            static_assert(Codebook == 13 || Codebook == 14 || Codebook == 15);
            const uint8_t *const p0 = unit + 0 * 256 + col * 4;
            const uint8_t *const p1 = unit + 1 * 256 + col * 4;
            const __m256i w1_raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p1));
            const __m256i w1 = (Codebook == 13) ? w1_raw : restoreSignParityAVX2(w1_raw);
            [[maybe_unused]] const __m256i w2_raw = (Codebook == 15) ? _mm256_setzero_si256()
                : _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(unit + 512 + col)));
            [[maybe_unused]] const __m256i w2 = (Codebook == 14) ? restoreSignParityAVX2(w2_raw) : w2_raw;
            [[maybe_unused]] uint8_t qh[8];
            if constexpr (Codebook == 13 || Codebook == 14)
                for (int c = 0; c < 8; ++c) qh[c] = p1[c * 4];
            const uint64_t *const table = (Codebook == 13) ? iq2s_grid
                : (Codebook == 15) ? iq2xxs_grid : iq2xs_grid;
            auto dec_q = [&]<int Q>() noexcept {
                auto idx_c = [&](int c) noexcept -> uint32_t {
                    uint32_t v = p0[c * 4 + Q];
                    if constexpr (Codebook == 13) v |= static_cast<uint32_t>((qh[c] >> (Q * 2)) & 3u) << 8;
                    else if constexpr (Codebook == 14) v |= static_cast<uint32_t>((qh[c] >> Q) & 1u) << 8;
                    return v;
                };
                __m256i lo, hi;
                loadGridPairDirectAVX2(
                    table,
                    idx_c(0), idx_c(1), idx_c(2), idx_c(3),
                    idx_c(4), idx_c(5), idx_c(6), idx_c(7),
                    lo, hi);
                constexpr int sign_byte = (Codebook == 15) ? (4 + Q) : (5 + Q);
                const __m256i sw = (sign_byte < 8) ? w1 : w2;
                const __m256i signs = repLaneByteAVX2<sign_byte % 4>(sw);
                st(2 * Q + 0, signGridPlus64AVX2<0>(lo, signs));
                st(2 * Q + 1, signGridPlus64AVX2<1>(hi, signs));
            };
            dec_q.template operator()<0>();
            dec_q.template operator()<1>();
            dec_q.template operator()<2>();
            dec_q.template operator()<3>();
            if constexpr (Codebook == 15)
            {
                const I rw = std::bit_cast<I>(w1_raw);
                const I code = ((rw >> 7) & 1) | ((rw >> 14) & 2) | ((rw >> 21) & 4) | ((rw >> 28) & 8);
                fac = loadBlockFactorsFromCodeAVX2<15>(unit, col, code, sb_word);
            }
            else if constexpr (Codebook == 14)
            {
                const I rw1 = std::bit_cast<I>(w1_raw);
                const I rw2 = std::bit_cast<I>(w2_raw);
                const I code = ((rw1 >> 15) & 1) | ((rw1 >> 22) & 2) | ((rw1 >> 29) & 4) | ((rw2 >> 4) & 8) | (rw1 & 0xF0);
                fac = loadBlockFactorsFromCodeAVX2<14>(unit, col, code, sb_word);
            }
            else
            {
                fac = loadBlockFactorsAVX2<13>(unit, data_stride, col, sb_word);
            }
        }
    }

    /** @brief Per-block activation metadata computed ONCE per block across all 8 column strips. */
    struct ActMetaAVX2
    {
        float scale;
        int sum_all;
        int sum0;
        int sum1;
        int qsum[4];
    };

    template <int Codebook>
    [[gnu::always_inline]] inline ActMetaAVX2 computeActMetaAVX2(const Q8_1Block &a) noexcept
    {
        ActMetaAVX2 m{};
        m.scale = nativeQuantisedFP16ScaleToFP32(a.d);
        m.sum_all = static_cast<int>(a.sum_qs);
        if constexpr (Codebook == 17)
        {
            const auto qs = activationQuarterSums(a.qs);
            m.qsum[0] = qs[0]; m.qsum[1] = qs[1]; m.qsum[2] = qs[2]; m.qsum[3] = qs[3];
            m.sum0 = qs[0] + qs[1];
            m.sum1 = qs[2] + qs[3];
        }
        else if constexpr (!isSingleScaleCompactCodebook(Codebook))
        {
            m.sum0 = activationHalfSum(a.qs);
            m.sum1 = m.sum_all - m.sum0;
        }
        return m;
    }

    /** @brief Apply exact per-block FP32 contribution matching multi_scale::rows() / singleScalePolicy<11> to 0 ULP. */
    template <int Codebook, bool OrderedNaN, bool ApplyBias = true>
    LLAMINAR_AVX2_COMPACT_EXACT [[nodiscard, gnu::always_inline]] inline __m256
    applyCompactContributionAVX2(
        __m256 acc, __m256i dot_lo, __m256i dot_hi,
        const BlockFactorsAVX2 &fac, const ActMetaAVX2 &am) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        constexpr int bias = ApplyBias ? kUnsignedBias<Codebook> : 0;
        if constexpr (Codebook == 11)
        {
            const __m256i dot = (bias == 0)
                ? dot_lo
                : _mm256_sub_epi32(_mm256_add_epi32(dot_lo, dot_hi), _mm256_set1_epi32(bias * am.sum_all));
            if constexpr (OrderedNaN)
                return accumulateSingleScaleBlockAVX2Static<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                    acc, dot, fac.scale0, am.scale);
            else
                return accumulateSingleScaleBlockAVX2Static<CPUProjectionNumericalPolicy::BackendNative>(
                    acc, dot, fac.scale0, am.scale);
        }
        const __m256 act_sc = _mm256_set1_ps(am.scale);
        if constexpr (isSingleScaleCompactCodebook(Codebook))
        {
            __m256i dot_i = (Codebook == 16) ? dot_lo : _mm256_add_epi32(dot_lo, dot_hi);
            if constexpr (bias != 0)
                dot_i = _mm256_sub_epi32(dot_i, _mm256_set1_epi32(bias * am.sum_all));
            __m256 contrib = _mm256_mul_ps(_mm256_mul_ps(act_sc, fac.scale0), _mm256_cvtepi32_ps(dot_i));
            if constexpr (Codebook == 16)
            {
                const __m256 corr = _mm256_mul_ps(_mm256_mul_ps(act_sc, fac.scale1),
                                                  _mm256_set1_ps(static_cast<float>(am.sum_all)));
                contrib = _mm256_add_ps(contrib, corr);
            }
            if constexpr (OrderedNaN)
                return addOrderedAVX2(acc, contrib);
            else
                return _mm256_add_ps(acc, contrib);
        }
        else
        {
            __m256i d0 = dot_lo, d1 = dot_hi;
            if constexpr (bias != 0)
            {
                d0 = _mm256_sub_epi32(d0, _mm256_set1_epi32(bias * am.sum0));
                d1 = _mm256_sub_epi32(d1, _mm256_set1_epi32(bias * am.sum1));
            }
            const __m256 term0 = _mm256_mul_ps(fac.scale0, _mm256_cvtepi32_ps(d0));
            const __m256 term1 = _mm256_mul_ps(fac.scale1, _mm256_cvtepi32_ps(d1));
            __m256 contrib = _mm256_mul_ps(act_sc, _mm256_add_ps(term0, term1));
            if constexpr (Codebook == 10)
            {
                const __m256 c0 = _mm256_mul_ps(fac.emin0, _mm256_set1_ps(static_cast<float>(am.sum0)));
                const __m256 c1 = _mm256_mul_ps(fac.emin1, _mm256_set1_ps(static_cast<float>(am.sum1)));
                contrib = _mm256_add_ps(contrib, _mm256_mul_ps(act_sc, _mm256_add_ps(c0, c1)));
            }
            if constexpr (Codebook == 17)
            {
                const __m256 c0 = _mm256_mul_ps(_mm256_add_ps(
                    _mm256_mul_ps(fac.iq1m_d0, _mm256_set1_ps(static_cast<float>(am.qsum[0]))),
                    _mm256_mul_ps(fac.iq1m_d1, _mm256_set1_ps(static_cast<float>(am.qsum[1])))), fac.scale0);
                const __m256 c1 = _mm256_mul_ps(_mm256_add_ps(
                    _mm256_mul_ps(fac.iq1m_d2, _mm256_set1_ps(static_cast<float>(am.qsum[2]))),
                    _mm256_mul_ps(fac.iq1m_d3, _mm256_set1_ps(static_cast<float>(am.qsum[3])))), fac.scale1);
                contrib = _mm256_add_ps(contrib, _mm256_mul_ps(act_sc, _mm256_add_ps(c0, c1)));
            }
            if constexpr (OrderedNaN)
                return addOrderedAVX2(acc, contrib);
            else
                return _mm256_add_ps(acc, contrib);
        }
    }

    /** @brief Compute unsigned-biased block dots directly from L1d panel `w_blk[8][32]` (zero w[8] YMM spills!). */
    template <int Codebook, std::size_t R>
    [[gnu::always_inline]] inline void dotPanelCompactAVX2(
        const uint8_t (*w_blk)[32], const Q8_1Block *const (&a_blk)[R],
        __m256i (&dot_lo)[R], __m256i (&dot_hi)[R]) noexcept
    {
        const __m256i ones16 = _mm256_set1_epi16(1);
        if constexpr (Codebook == 16)
        {
            __m256i s16[R];
#pragma GCC unroll 4
            for (std::size_t r = 0; r < R; ++r) s16[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int g = 0; g < 8; ++g)
            {
                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_blk[g]));
#pragma GCC unroll 4
                for (std::size_t r = 0; r < R; ++r)
                    s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(w, loadActWordAVX2(*a_blk[r], g)));
            }
#pragma GCC unroll 4
            for (std::size_t r = 0; r < R; ++r)
            {
                dot_lo[r] = _mm256_madd_epi16(s16[r], ones16);
                dot_hi[r] = _mm256_setzero_si256();
            }
        }
        else if constexpr (kQuadInt16Safe<Codebook>)
        {
            __m256i s16[R];
#pragma GCC unroll 4
            for (std::size_t r = 0; r < R; ++r) s16[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int g = 0; g < 4; ++g)
            {
                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_blk[g]));
#pragma GCC unroll 4
                for (std::size_t r = 0; r < R; ++r)
                    s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(w, loadActWordAVX2(*a_blk[r], g)));
            }
#pragma GCC unroll 4
            for (std::size_t r = 0; r < R; ++r)
            {
                dot_lo[r] = _mm256_madd_epi16(s16[r], ones16);
                s16[r] = _mm256_setzero_si256();
            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int g = 4; g < 8; ++g)
            {
                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_blk[g]));
#pragma GCC unroll 4
                for (std::size_t r = 0; r < R; ++r)
                    s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(w, loadActWordAVX2(*a_blk[r], g)));
            }
#pragma GCC unroll 4
            for (std::size_t r = 0; r < R; ++r)
                dot_hi[r] = _mm256_madd_epi16(s16[r], ones16);
        }
        else
        {
#pragma GCC unroll 4
            for (std::size_t r = 0; r < R; ++r)
            {
                dot_lo[r] = _mm256_setzero_si256();
                dot_hi[r] = _mm256_setzero_si256();
            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int g = 0; g < 4; ++g)
            {
                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_blk[g]));
#pragma GCC unroll 4
                for (std::size_t r = 0; r < R; ++r)
                    dot_lo[r] = _mm256_add_epi32(dot_lo[r],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w, loadActWordAVX2(*a_blk[r], g)), ones16));
            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
            for (int g = 4; g < 8; ++g)
            {
                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_blk[g]));
#pragma GCC unroll 4
                for (std::size_t r = 0; r < R; ++r)
                    dot_hi[r] = _mm256_add_epi32(dot_hi[r],
                        _mm256_madd_epi16(_mm256_maddubs_epi16(w, loadActWordAVX2(*a_blk[r], g)), ones16));
            }
        }
    }

    // =========================================================================
    // A. Superblock-Outer Single-Pass AVX2 Leaves for M = 1..4
    // =========================================================================

    /** @brief Cold out-of-line -128-safe unsigned-biased block step for codebooks 12..15. */
    template <bool OrderedNaN, int Codebook>
    [[gnu::noinline, gnu::cold]] LLAMINAR_AVX2_COMPACT_EXACT inline void compactBlockM1BiasedColdAVX2(
        const uint8_t *unit, int data_stride, const int32_t (*sb_words)[8],
        const Q8_1Block &a0, const ActMetaAVX2 &am0, float (*acc_buf)[8]) noexcept
    {
        using I = typename SIMD<8>::I;
        for (int s = 0; s < 8; ++s)
        {
            const int col = s * 8;
            const I sw = load<I>(sb_words[s]);
            __m256i d_lo, d_hi;
            BlockFactorsAVX2 fac;
            decodeAndDotCompactM1AVX2<Codebook, true>(unit, data_stride, col, sw, a0, d_lo, d_hi, fac);
            _mm256_store_ps(acc_buf[s],
                applyCompactContributionAVX2<Codebook, OrderedNaN, true>(
                    _mm256_load_ps(acc_buf[s]), d_lo, d_hi, fac, am0));
        }
    }

    template <bool OrderedNaN, int Codebook, std::size_t Rows, Reduction Tree, typename Packed>
    LLAMINAR_AVX2_COMPACT_EXACT inline void compactRowsProgramAVX2(
        const Packed &packed,
        const std::array<const Q8_1Block *, Rows> &activation,
        const std::array<float *, Rows> &output,
        int chunk,
        int begin,
        int end,
        bool accumulate,
        int partitions,
        int blocks_per_partition)
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(Rows >= 1 && Rows <= 4);
        if (chunk < 0 || chunk >= packed.N_padded / 64 ||
            begin < 0 || begin > end || end > packed.blocks_per_row)
            throw std::invalid_argument("AVX2 compact tile is outside its admitted geometry");
        if constexpr (Tree == Reduction::OrderedPartitions)
            if (partitions <= 0 || blocks_per_partition <= 0 ||
                static_cast<int64_t>(partitions) * blocks_per_partition < end - begin ||
                static_cast<int64_t>(begin) + static_cast<int64_t>(partitions) * blocks_per_partition > INT32_MAX)
                throw std::invalid_argument("AVX2 compact tile requires an exact bounded ordered K tree");

        using Ops = SIMD<8>;
        using I = typename Ops::I;
        using L = coded_metadata::Lanes<Ops>;
        constexpr auto encoding = CPUNativeQuantisedEncoding::CompactMultiScale;
        constexpr int data_stride = static_cast<int>(preparedDataStride(encoding, Codebook));
        constexpr std::size_t block_stride = preparedInterleavedBlockStride(encoding, false, Codebook);
        const auto geometry = preparedBlockGeometry(encoding, false, Codebook,
                                                    static_cast<std::size_t>(packed.blocks_per_row),
                                                    static_cast<std::size_t>(packed.superblock_phase));
        const uint8_t *const chunk_base = packed.interleavedBase() + static_cast<std::size_t>(chunk) * geometry.rowBytes();
        const int partition_count = (Tree == Reduction::OrderedPartitions) ? partitions : 1;

        const int pf_dist = avx2_cache_plan::decodePrefetchBlocksAVX2(block_stride);
        constexpr bool kSupportsGatherM1 =
            (Rows == 1) && (Codebook == 11 || Codebook == 12 || Codebook == 13 ||
                            Codebook == 14 || Codebook == 16 || Codebook == 17);
        bool use_gather_m1 = false;
        if constexpr (kSupportsGatherM1)
        {
            const auto &gcaps = avx2_cache_plan::fastAVX2GatherCaps();
            use_gather_m1 = (Codebook == 11 || Codebook == 12) ? gcaps.fast_gather32 : gcaps.fast_gather64;
        }

        alignas(32) float reduced_buf[Rows][8][8]{};
        alignas(32) float acc_buf[Rows][8][8];
        alignas(32) int32_t sb_words[8][8];
        int cur_sb_end = -1;

        for (int partition = 0; partition < partition_count; ++partition)
        {
#pragma GCC unroll 4
            for (std::size_t r = 0; r < Rows; ++r)
                for (int s = 0; s < 8; ++s)
                    _mm256_store_ps(acc_buf[r][s],
                        (Tree == Reduction::Contiguous && accumulate)
                            ? _mm256_loadu_ps(output[r] + s * 8) : _mm256_setzero_ps());

            const int first = (Tree == Reduction::OrderedPartitions) ? begin + partition * blocks_per_partition : begin;
            const int last = (Tree == Reduction::OrderedPartitions) ? std::min(first + blocks_per_partition, end) : end;

            auto run_partition = [&]<bool UseGather>() noexcept {
                for (int kb = first; kb < last;)
                {
                    if (kb >= cur_sb_end)
                    {
                        cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                        const uint8_t *const header = chunk_base + geometry.headerOffset(0, kb);
                        for (int s = 0; s < 8; ++s)
                        {
                            const I sw = L::template superblockWords<static_cast<std::uint8_t>(Codebook)>(header, s * 8);
                            std::memcpy(sb_words[s], &sw, sizeof(I));
                        }
                    }
                    const int sub_end = std::min(last, cur_sb_end);
                    const uint8_t *unit = chunk_base + geometry.blockOffset(0, kb);
                    for (; kb < sub_end; ++kb, unit += block_stride)
                    {
                        // Always-non-null superblock-aware cache-adaptive prefetch eliminates
                        // GCC 2x loop-cloning on `if (pf_base)` and crosses SB boundaries cleanly.
                        const int pf_kb = std::min(kb + pf_dist, last - 1);
                        const char *const pf_base = reinterpret_cast<const char *>(
                            chunk_base + geometry.blockOffset(0, pf_kb));
                        if (pf_kb >= cur_sb_end)
                            _mm_prefetch(reinterpret_cast<const char *>(
                                chunk_base + geometry.headerOffset(0, pf_kb)), _MM_HINT_T0);

                        if constexpr (Rows == 1)
                        {
                            const Q8_1Block &a0 = activation[0][kb];
                            const ActMetaAVX2 am0 = computeActMetaAVX2<Codebook>(a0);
                            if constexpr (Codebook == 9 || Codebook == 10)
                            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int s = 0; s < 8; s += 2)
                                {
                                    const std::size_t off = static_cast<std::size_t>(s) * 128u;
                                    if (off + 0u < block_stride) _mm_prefetch(pf_base + off + 0u, _MM_HINT_T0);
                                    if (off + 64u < block_stride) _mm_prefetch(pf_base + off + 64u, _MM_HINT_T0);
                                    if (off + 128u < block_stride) _mm_prefetch(pf_base + off + 128u, _MM_HINT_T0);
                                    if (off + 192u < block_stride) _mm_prefetch(pf_base + off + 192u, _MM_HINT_T0);
                                    if constexpr (block_stride > 1024u)
                                    {
                                        if (s == 6)
                                            _mm_prefetch(pf_base + 1024u, _MM_HINT_T0);
                                    }
                                    const I sw0 = load<I>(sb_words[s]);
                                    const I sw1 = load<I>(sb_words[s + 1]);
                                    __m256i d_lo0, d_hi0, d_lo1, d_hi1;
                                    BlockFactorsAVX2 fac0, fac1;
                                    decodeAndDotCompactM1PairAVX2<Codebook>(
                                        unit, data_stride, s * 8, sw0, sw1, a0,
                                        d_lo0, d_hi0, fac0, d_lo1, d_hi1, fac1);
                                    _mm256_store_ps(acc_buf[0][s],
                                        applyCompactContributionAVX2<Codebook, OrderedNaN, true>(
                                            _mm256_load_ps(acc_buf[0][s]), d_lo0, d_hi0, fac0, am0));
                                    _mm256_store_ps(acc_buf[0][s + 1],
                                        applyCompactContributionAVX2<Codebook, OrderedNaN, true>(
                                            _mm256_load_ps(acc_buf[0][s + 1]), d_lo1, d_hi1, fac1, am0));
                                }
                            }
                            else if constexpr (Codebook >= 11 && Codebook <= 15)
                            {
                                const bool has_m128 = (_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                                    _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a0.qs)),
                                    _mm256_set1_epi8(-128))) != 0);
                                if (__builtin_expect(!has_m128, 1))
                                {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                    for (int s = 0; s < 8; ++s)
                                    {
                                        const std::size_t off = static_cast<std::size_t>(s) * 128u;
                                        if (off < block_stride)
                                            _mm_prefetch(pf_base + off, _MM_HINT_T0);
                                        if (off + 64u < block_stride)
                                            _mm_prefetch(pf_base + off + 64u, _MM_HINT_T0);
                                        if constexpr (block_stride > 1024u)
                                        {
                                            if (s == 7)
                                                _mm_prefetch(pf_base + 1024u, _MM_HINT_T0);
                                        }
                                        const int col = s * 8;
                                        const I sw = load<I>(sb_words[s]);
                                        __m256i d_lo, d_hi;
                                        BlockFactorsAVX2 fac;
                                        decodeAndDotCompactM1AVX2<Codebook, false, UseGather>(
                                            unit, data_stride, col, sw, a0, d_lo, d_hi, fac);
                                        _mm256_store_ps(acc_buf[0][s],
                                            applyCompactContributionAVX2<Codebook, OrderedNaN, false>(
                                                _mm256_load_ps(acc_buf[0][s]), d_lo, d_hi, fac, am0));
                                    }
                                }
                                else
                                {
                                    compactBlockM1BiasedColdAVX2<OrderedNaN, Codebook>(
                                        unit, data_stride, sb_words, a0, am0, acc_buf[0]);
                                }
                            }
                            else
                            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int s = 0; s < 8; ++s)
                                {
                                    const std::size_t off = static_cast<std::size_t>(s) * 128u;
                                    if (off < block_stride)
                                        _mm_prefetch(pf_base + off, _MM_HINT_T0);
                                    if (off + 64u < block_stride)
                                        _mm_prefetch(pf_base + off + 64u, _MM_HINT_T0);
                                    const int col = s * 8;
                                    const I sw = load<I>(sb_words[s]);
                                    __m256i d_lo, d_hi;
                                    BlockFactorsAVX2 fac;
                                    decodeAndDotCompactM1AVX2<Codebook, true, UseGather>(
                                        unit, data_stride, col, sw, a0, d_lo, d_hi, fac);
                                    _mm256_store_ps(acc_buf[0][s],
                                        applyCompactContributionAVX2<Codebook, OrderedNaN, true>(
                                            _mm256_load_ps(acc_buf[0][s]), d_lo, d_hi, fac, am0));
                                }
                            }
                        }
                        else
                        {
                            ActMetaAVX2 am[Rows];
                            const Q8_1Block *a_blk[Rows];
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                            {
                                a_blk[r] = activation[r] + kb;
                                am[r] = computeActMetaAVX2<Codebook>(*a_blk[r]);
                            }
                            for (int s = 0; s < 8; ++s)
                            {
                                const int col = s * 8;
                                alignas(32) uint8_t w_blk[8][32];
                                const I sw = load<I>(sb_words[s]);
                                BlockFactorsAVX2 fac;
                                decodeCompactBlockToPanelAVX2<Codebook>(unit, data_stride, col, sw, w_blk, fac);
                                __m256i dot_lo[Rows], dot_hi[Rows];
                                dotPanelCompactAVX2<Codebook, Rows>(w_blk, a_blk, dot_lo, dot_hi);
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < Rows; ++r)
                                    _mm256_store_ps(acc_buf[r][s],
                                        applyCompactContributionAVX2<Codebook, OrderedNaN>(
                                            _mm256_load_ps(acc_buf[r][s]), dot_lo[r], dot_hi[r], fac, am[r]));
                            }
                        }
                    }
                }
            };

            if constexpr (kSupportsGatherM1)
            {
                if (use_gather_m1)
                    run_partition.template operator()<true>();
                else
                    run_partition.template operator()<false>();
            }
            else
            {
                run_partition.template operator()<false>();
            }
            if constexpr (Tree == Reduction::OrderedPartitions)
            {
#pragma GCC unroll 4
                for (std::size_t r = 0; r < Rows; ++r)
                    for (int s = 0; s < 8; ++s)
                    {
                        const __m256 v = _mm256_load_ps(acc_buf[r][s]);
                        if (partition == 0)
                            _mm256_store_ps(reduced_buf[r][s], v);
                        else
                        {
                            const __m256 prev = _mm256_load_ps(reduced_buf[r][s]);
                            _mm256_store_ps(reduced_buf[r][s], addOrderedAVX2(prev, v));
                        }
                    }
            }
            else
            {
#pragma GCC unroll 4
                for (std::size_t r = 0; r < Rows; ++r)
                    for (int s = 0; s < 8; ++s)
                        _mm256_storeu_ps(output[r] + s * 8, _mm256_load_ps(acc_buf[r][s]));
            }
        }
        if constexpr (Tree == Reduction::OrderedPartitions)
        {
#pragma GCC unroll 4
            for (std::size_t r = 0; r < Rows; ++r)
                for (int s = 0; s < 8; ++s)
                    _mm256_storeu_ps(output[r] + s * 8, _mm256_load_ps(reduced_buf[r][s]));
        }
    }

    template <int Codebook, std::size_t Rows, Reduction Tree, typename Packed>
    inline void compactRowsAVX2(
        const Packed &packed,
        const std::array<const Q8_1Block *, Rows> &activation,
        const std::array<float *, Rows> &output,
        int chunk,
        int begin,
        int end,
        bool accumulate,
        int partitions,
        int blocks_per_partition)
    {
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            compactRowsProgramAVX2<true, Codebook, Rows, Tree>(
                packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition);
        else
            compactRowsProgramAVX2<false, Codebook, Rows, Tree>(
                packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition);
    }

    // =========================================================================
    // B. Superblock-Outer 32-Row L1d Panel for Dense Prefill & MoE (M >= 3/4)
    // =========================================================================

    template <bool OrderedNaN, int Codebook, typename Packed, typename RowGrid>
    LLAMINAR_AVX2_COMPACT_EXACT inline void projectCompactPrefillChunkTilePolicyAVX2(
        const Packed &packed,
        const Q8_1Block *A_q8_all,
        float *C_chunk_base,
        int chunk,
        int kb_start,
        int kb_end,
        std::size_t row_stride,
        int n_cols_actual,
        bool accumulate_initial,
        const RowGrid &row_grid) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        using Ops = SIMD<8>;
        using I = typename Ops::I;
        using L = coded_metadata::Lanes<Ops>;
        constexpr auto encoding = CPUNativeQuantisedEncoding::CompactMultiScale;
        constexpr int data_stride = static_cast<int>(preparedDataStride(encoding, Codebook));
        constexpr std::size_t block_stride = preparedInterleavedBlockStride(encoding, false, Codebook);
        const int K_blocks = packed.blocks_per_row;
        const auto geometry = preparedBlockGeometry(encoding, false, Codebook,
                                                    static_cast<std::size_t>(K_blocks),
                                                    static_cast<std::size_t>(packed.superblock_phase));
        const uint8_t *const chunk_base = packed.interleavedBase() + static_cast<std::size_t>(chunk) * geometry.rowBytes();
        const int num_tiles = row_grid.tiles(4);

        auto load_vec = [&](const float *src, int col, bool acc) noexcept -> __m256 {
            if (!acc) return _mm256_setzero_ps();
            const int live = n_cols_actual - col;
            if (live >= 8) return _mm256_loadu_ps(src);
            const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(live), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            return _mm256_maskload_ps(src, mask);
        };
        auto store_vec = [&](float *dst, int col, __m256 val) noexcept {
            const int live = n_cols_actual - col;
            if (live >= 8) _mm256_storeu_ps(dst, val);
            else if (live > 0)
            {
                const __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(live), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                _mm256_maskstore_ps(dst, mask, val);
            }
        };

        if (kb_start >= kb_end)
        {
            if (!accumulate_initial)
            {
                const __m256 z = _mm256_setzero_ps();
                for (int rt = 0; rt < num_tiles; ++rt)
                {
                    const auto span = row_grid.tileSpan(rt, 4);
                    for (int r = 0; r < span.size(); ++r)
                    {
                        float *dst = C_chunk_base + static_cast<std::size_t>(span.first + r) * row_stride;
                        for (int col = 0; col < n_cols_actual; col += 8)
                            store_vec(dst + col, col, z);
                    }
                }
            }
            return;
        }

        // 32-row batch x superblock-outer -> 8 strips inner:
        // - acc[32][64] = 8 KiB, am[32][8] <= 7 KiB, w_panel[8][8][32] = 2 KiB -> fits in 32 KiB L1d!
        // - Hoists ActMeta (quarter sums / half sums / FP16->FP32 scales) 8x across strips!
        // - Streams each superblock sequentially once per batch and emits paired 16-col NT stores on wide C.
        constexpr int kTileBatch = 8; // 8 * 4 = 32 rows
        const int n_strips = (n_cols_actual + 7) / 8;
        const bool use_nt_pair = (!accumulate_initial) && (n_cols_actual == 64) &&
            (row_stride >= 4096) && ((row_stride % 16) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(C_chunk_base) & 31u) == 0u);

        alignas(32) float acc[kTileBatch * 4][64];
        alignas(32) ActMetaAVX2 am[kTileBatch * 4][8];

        for (int rt_base = 0; rt_base < num_tiles; rt_base += kTileBatch)
        {
            const int rt_end = std::min(num_tiles, rt_base + kTileBatch);
            int batch_rows = 0;
            int row_indices[kTileBatch * 4];
            for (int rt = rt_base; rt < rt_end; ++rt)
            {
                const auto span = row_grid.tileSpan(rt, 4);
                for (int r = 0; r < span.size(); ++r)
                    row_indices[batch_rows++] = span.first + r;
            }
            // Initialize accumulators once for the 32-row batch.
            for (int ri = 0; ri < batch_rows; ++ri)
            {
                const float *src = C_chunk_base + static_cast<std::size_t>(row_indices[ri]) * row_stride;
                for (int s = 0; s < n_strips; ++s)
                    _mm256_store_ps(acc[ri] + s * 8, load_vec(src + s * 8, s * 8, accumulate_initial));
            }
            for (int first = kb_start; first < kb_end;)
            {
                const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                const int nb = last - first;
                // Compute ActMeta ONCE for all 8 strips of this superblock!
                for (int ri = 0; ri < batch_rows; ++ri)
                {
                    const Q8_1Block *ap = A_q8_all + static_cast<std::size_t>(row_indices[ri]) * K_blocks + first;
                    for (int t = 0; t < nb; ++t)
                        am[ri][t] = computeActMetaAVX2<Codebook>(ap[t]);
                }
                const uint8_t *const header = chunk_base + geometry.headerOffset(0, first);
                const uint8_t *const sb_unit0 = chunk_base + geometry.blockOffset(0, first);
                for (int s = 0; s < n_strips; ++s)
                {
                    const int col = s * 8;
                    alignas(32) uint8_t w_panel[8][8][32];
                    alignas(32) BlockFactorsAVX2 fac_panel[8];
                    const I sb_word = L::template superblockWords<static_cast<std::uint8_t>(Codebook)>(header, col);
                    const uint8_t *unit = sb_unit0;
                    for (int t = 0; t < nb; ++t, unit += block_stride)
                        decodeCompactBlockToPanelAVX2<Codebook>(unit, data_stride, col, sb_word, w_panel[t], fac_panel[t]);

                    auto consume = [&]<std::size_t R>(int ri0) noexcept {
                        alignas(32) float fp_buf[R][8];
                        const Q8_1Block *a_rows[R];
#pragma GCC unroll 4
                        for (std::size_t r = 0; r < R; ++r)
                        {
                            _mm256_store_ps(fp_buf[r], _mm256_load_ps(acc[ri0 + static_cast<int>(r)] + col));
                            a_rows[r] = A_q8_all + static_cast<std::size_t>(row_indices[ri0 + static_cast<int>(r)]) * K_blocks + first;
                        }
                        for (int t = 0; t < nb; ++t)
                        {
                            const Q8_1Block *a_blk[R];
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r) a_blk[r] = a_rows[r] + t;
                            __m256i d_lo[R], d_hi[R];
                            dotPanelCompactAVX2<Codebook, R>(w_panel[t], a_blk, d_lo, d_hi);
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                                _mm256_store_ps(fp_buf[r], applyCompactContributionAVX2<Codebook, OrderedNaN>(
                                    _mm256_load_ps(fp_buf[r]), d_lo[r], d_hi[r], fac_panel[t], am[ri0 + static_cast<int>(r)][t]));
                        }
#pragma GCC unroll 4
                        for (std::size_t r = 0; r < R; ++r)
                            _mm256_store_ps(acc[ri0 + static_cast<int>(r)] + col, _mm256_load_ps(fp_buf[r]));
                    };
                    int ri = 0;
                    for (; ri + 4 <= batch_rows; ri += 4) consume.template operator()<4>(ri);
                    if (ri + 3 <= batch_rows) { consume.template operator()<3>(ri); ri += 3; }
                    if (ri + 2 <= batch_rows) { consume.template operator()<2>(ri); ri += 2; }
                    if (ri < batch_rows) consume.template operator()<1>(ri);
                }
                first = last;
            }
            if (use_nt_pair)
            {
                for (int ri = 0; ri < batch_rows; ++ri)
                {
                    float *dst = C_chunk_base + static_cast<std::size_t>(row_indices[ri]) * row_stride;
                    for (int s = 0; s < 8; s += 2)
                    {
                        _mm256_stream_ps(dst + s * 8 + 0, _mm256_load_ps(acc[ri] + s * 8 + 0));
                        _mm256_stream_ps(dst + s * 8 + 8, _mm256_load_ps(acc[ri] + s * 8 + 8));
                    }
                }
            }
            else
            {
                for (int ri = 0; ri < batch_rows; ++ri)
                {
                    float *dst = C_chunk_base + static_cast<std::size_t>(row_indices[ri]) * row_stride;
                    for (int s = 0; s < n_strips; ++s)
                        store_vec(dst + s * 8, s * 8, _mm256_load_ps(acc[ri] + s * 8));
                }
            }
        }
        if (use_nt_pair)
            _mm_sfence();
    }

    template <bool OrderedNaN, int Codebook, typename Packed>
    LLAMINAR_AVX2_COMPACT_EXACT inline void projectCompactStripChunkOrderedPolicyAVX2(
        const Packed &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[64],
        int chunk,
        int kb_start,
        int kb_end,
        int k_tiles,
        int bpt) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        using Ops = SIMD<8>;
        using I = typename Ops::I;
        using L = coded_metadata::Lanes<Ops>;
        constexpr auto encoding = CPUNativeQuantisedEncoding::CompactMultiScale;
        constexpr int data_stride = static_cast<int>(preparedDataStride(encoding, Codebook));
        constexpr std::size_t block_stride = preparedInterleavedBlockStride(encoding, false, Codebook);
        const auto geometry = preparedBlockGeometry(encoding, false, Codebook,
                                                    static_cast<std::size_t>(packed.blocks_per_row),
                                                    static_cast<std::size_t>(packed.superblock_phase));
        const uint8_t *const chunk_base = packed.interleavedBase() + static_cast<std::size_t>(chunk) * geometry.rowBytes();
        constexpr int kMaxRows = 64;

        for (int row_base = 0; row_base < strip_rows; row_base += kMaxRows)
        {
            const int nr = std::min(kMaxRows, strip_rows - row_base);
            const int parts = std::max(1, k_tiles);
            for (int kt = 0; kt < parts; ++kt)
            {
                const int p_first = (parts == 1) ? kb_start : orderedKTileBegin(kt, bpt, kb_end);
                const int p_last = (parts == 1) ? kb_end : std::min(p_first + bpt, kb_end);
                alignas(32) float part_buf[kMaxRows][64];
                if (p_first >= p_last)
                {
                    for (int r = 0; r < nr; ++r)
                    {
                        float *dst = out_buf[row_base + r];
                        if (kt == 0)
                            std::memset(dst, 0, 64 * sizeof(float));
                        else if constexpr (OrderedNaN)
                            for (int s = 0; s < 8; ++s)
                                _mm256_storeu_ps(dst + s * 8, addOrderedAVX2(_mm256_loadu_ps(dst + s * 8), _mm256_setzero_ps()));
                    }
                    continue;
                }
                for (int first = p_first; first < p_last;)
                {
                    const int last = std::min(p_last, static_cast<int>(geometry.superblockEnd(first)));
                    const int nb = last - first;
                    const bool is_first = (first == p_first);
                    ActMetaAVX2 am[kMaxRows][8];
                    for (int r = 0; r < nr; ++r)
                    {
                        const Q8_1Block *ap = row_ptrs[row_base + r] + first;
                        for (int t = 0; t < nb; ++t)
                            am[r][t] = computeActMetaAVX2<Codebook>(ap[t]);
                    }
                    const uint8_t *const header = chunk_base + geometry.headerOffset(0, first);
                    const uint8_t *const sb_unit0 = chunk_base + geometry.blockOffset(0, first);
                    for (int s = 0; s < 8; ++s)
                    {
                        const int col = s * 8;
                        alignas(32) uint8_t w_panel[8][8][32];
                        alignas(32) BlockFactorsAVX2 fac_panel[8];
                        const I sb_word = L::template superblockWords<static_cast<std::uint8_t>(Codebook)>(header, col);
                        const uint8_t *unit = sb_unit0;
                        for (int t = 0; t < nb; ++t, unit += block_stride)
                            decodeCompactBlockToPanelAVX2<Codebook>(unit, data_stride, col, sb_word, w_panel[t], fac_panel[t]);
                        auto consume = [&]<std::size_t R>(int r0) noexcept {
                            alignas(32) float fp_buf[R][8];
                            const Q8_1Block *a_rows[R];
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                            {
                                float *p_dst = (kt == 0) ? (out_buf[row_base + r0 + r] + col) : (part_buf[r0 + r] + col);
                                _mm256_store_ps(fp_buf[r], is_first ? _mm256_setzero_ps() : _mm256_loadu_ps(p_dst));
                                a_rows[r] = row_ptrs[row_base + r0 + r] + first;
                            }
                            for (int t = 0; t < nb; ++t)
                            {
                                const Q8_1Block *a_blk[R];
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < R; ++r) a_blk[r] = a_rows[r] + t;
                                __m256i d_lo[R], d_hi[R];
                                dotPanelCompactAVX2<Codebook, R>(w_panel[t], a_blk, d_lo, d_hi);
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < R; ++r)
                                    _mm256_store_ps(fp_buf[r], applyCompactContributionAVX2<Codebook, OrderedNaN>(
                                        _mm256_load_ps(fp_buf[r]), d_lo[r], d_hi[r], fac_panel[t], am[r0 + static_cast<int>(r)][t]));
                            }
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                            {
                                float *p_dst = (kt == 0) ? (out_buf[row_base + r0 + r] + col) : (part_buf[r0 + r] + col);
                                _mm256_storeu_ps(p_dst, _mm256_load_ps(fp_buf[r]));
                            }
                        };
                        int r = 0;
                        for (; r + 4 <= nr; r += 4) consume.template operator()<4>(r);
                        if (r + 3 <= nr) { consume.template operator()<3>(r); r += 3; }
                        if (r + 2 <= nr) { consume.template operator()<2>(r); r += 2; }
                        if (r < nr) consume.template operator()<1>(r);
                    }
                    first = last;
                }
                if (kt > 0)
                {
                    for (int r = 0; r < nr; ++r)
                    {
                        float *dst = out_buf[row_base + r];
                        const float *src = part_buf[r];
                        for (int s = 0; s < 8; ++s)
                        {
                            const __m256 prev = _mm256_loadu_ps(dst + s * 8);
                            const __m256 cur = _mm256_load_ps(src + s * 8);
                            _mm256_storeu_ps(dst + s * 8, addOrderedAVX2(prev, cur));
                        }
                    }
                }
            }
        }
    }

    template <typename Body>
    inline bool visitCompactCodebook9To17(int codebook, Body &&body)
    {
        switch (codebook)
        {
        case 9:  body.template operator()<9>();  return true;
        case 10: body.template operator()<10>(); return true;
        case 11: body.template operator()<11>(); return true;
        case 12: body.template operator()<12>(); return true;
        case 13: body.template operator()<13>(); return true;
        case 14: body.template operator()<14>(); return true;
        case 15: body.template operator()<15>(); return true;
        case 16: body.template operator()<16>(); return true;
        case 17: body.template operator()<17>(); return true;
        default: return false;
        }
    }

    template <typename Packed, typename RowGrid>
    inline void projectCompactMultiScalePrefillChunkTileToBaseAVX2(
        const Packed &packed,
        const Q8_1Block *A_q8_all,
        float *C_chunk_base,
        int chunk,
        int kb_start,
        int kb_end,
        std::size_t row_stride,
        int n_cols_actual,
        bool accumulate_initial,
        const RowGrid &row_grid)
    {
        const bool aligned = packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert;
        const bool ok = visitCompactCodebook9To17(packed.codebook_id, [&]<int CB>() {
            if (aligned)
                projectCompactPrefillChunkTilePolicyAVX2<true, CB>(
                    packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual,
                    accumulate_initial, row_grid);
            else
                projectCompactPrefillChunkTilePolicyAVX2<false, CB>(
                    packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual,
                    accumulate_initial, row_grid);
        });
        if (!ok)
            throw std::invalid_argument("AVX2 compact prefill panel received unsupported codebook");
    }

    template <typename Packed>
    inline void projectCompactMultiScaleStripChunkOrderedAVX2(
        const Packed &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[64],
        int chunk,
        int kb_start,
        int kb_end,
        int k_tiles,
        int bpt)
    {
        const bool aligned = packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert;
        const bool ok = visitCompactCodebook9To17(packed.codebook_id, [&]<int CB>() {
            if (aligned)
                projectCompactStripChunkOrderedPolicyAVX2<true, CB>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, k_tiles, bpt);
            else
                projectCompactStripChunkOrderedPolicyAVX2<false, CB>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, k_tiles, bpt);
        });
        if (!ok)
            throw std::invalid_argument("AVX2 compact MoE strip panel received unsupported codebook");
    }

    /**
     * @brief AVX2 compact multi-scale dispatcher preserving 0-ULP equivalence with
     *        `multi_scale::dispatch<8>` while routing full 64-col chunks for codebooks 9..17
     *        through the zero-spill AVX2 compact kernels (and codebook 7 through x86 single-scale).
     */
    template <size_t Rows, typename Packed>
    inline void dispatchAVX2(
        const Packed &packed,
        const std::array<const Q8_1Block *, Rows> &activation,
        const std::array<float *, Rows> &output,
        int chunk,
        int begin,
        int end,
        bool accumulate,
        int columns = 64)
    {
        if (packed.codebook_id == 7 && columns == 64)
        {
            x86::singleScaleRows<7, 8, Rows, Reduction::Contiguous>(
                packed, activation, output, chunk, begin, end, accumulate, 1, 0);
            return;
        }
        if (columns == 64 && packed.codebook_id >= 9 && packed.codebook_id <= 17)
        {
            switch (packed.codebook_id)
            {
#define LLAMINAR_AVX2_COMPACT_DISP_WRAP(C) \
    case C: return compactRowsAVX2<C, Rows, Reduction::Contiguous>(packed, activation, output, chunk, begin, end, accumulate, 1, 0)
            LLAMINAR_AVX2_COMPACT_DISP_WRAP(9);  LLAMINAR_AVX2_COMPACT_DISP_WRAP(10); LLAMINAR_AVX2_COMPACT_DISP_WRAP(11);
            LLAMINAR_AVX2_COMPACT_DISP_WRAP(12); LLAMINAR_AVX2_COMPACT_DISP_WRAP(13); LLAMINAR_AVX2_COMPACT_DISP_WRAP(14);
            LLAMINAR_AVX2_COMPACT_DISP_WRAP(15); LLAMINAR_AVX2_COMPACT_DISP_WRAP(16); LLAMINAR_AVX2_COMPACT_DISP_WRAP(17);
#undef LLAMINAR_AVX2_COMPACT_DISP_WRAP
            }
        }
        multi_scale::dispatch<8>(packed, activation, output, chunk, begin, end, accumulate, columns);
    }

    /**
     * @brief Ordered-partition AVX2 compact multi-scale dispatcher matching `multi_scale::dispatchOrdered<8>`.
     */
    template <size_t Rows, typename Packed>
    inline void dispatchOrderedAVX2(
        const Packed &packed,
        const std::array<const Q8_1Block *, Rows> &activation,
        const std::array<float *, Rows> &output,
        int chunk,
        int blocks,
        int partitions,
        int blocks_per_partition,
        int columns = 64)
    {
        if (partitions <= 0 || blocks_per_partition <= 0 || blocks < 0 ||
            static_cast<int64_t>(partitions) * blocks_per_partition > INT32_MAX)
        {
            throw std::invalid_argument("Compact ordered dot requires its exact admitted K tree");
        }
        if (packed.codebook_id == 7 && columns == 64)
        {
            x86::singleScaleRows<7, 8, Rows, Reduction::OrderedPartitions>(
                packed, activation, output, chunk, 0, blocks, false, partitions, blocks_per_partition);
            return;
        }
        if (columns == 64 && packed.codebook_id >= 9 && packed.codebook_id <= 17)
        {
            switch (packed.codebook_id)
            {
#define LLAMINAR_AVX2_COMPACT_ORD_WRAP(C) \
    case C: return compactRowsAVX2<C, Rows, Reduction::OrderedPartitions>(packed, activation, output, chunk, 0, blocks, false, partitions, blocks_per_partition)
            LLAMINAR_AVX2_COMPACT_ORD_WRAP(9);  LLAMINAR_AVX2_COMPACT_ORD_WRAP(10); LLAMINAR_AVX2_COMPACT_ORD_WRAP(11);
            LLAMINAR_AVX2_COMPACT_ORD_WRAP(12); LLAMINAR_AVX2_COMPACT_ORD_WRAP(13); LLAMINAR_AVX2_COMPACT_ORD_WRAP(14);
            LLAMINAR_AVX2_COMPACT_ORD_WRAP(15); LLAMINAR_AVX2_COMPACT_ORD_WRAP(16); LLAMINAR_AVX2_COMPACT_ORD_WRAP(17);
#undef LLAMINAR_AVX2_COMPACT_ORD_WRAP
            }
        }
        multi_scale::dispatchOrdered<8, Rows>(packed, activation, output, chunk, blocks, partitions, blocks_per_partition, columns);
    }

#undef LLAMINAR_AVX2_COMPACT_EXACT
} // namespace llaminar2::cpu::native_quantised::multi_scale::avx2_compact

#endif // __AVX2__
