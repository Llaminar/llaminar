/**
 * @file CPUNativeQuantisedAVX512CompactKernels.h
 * @brief Single-linear-pass, superblock-hoisted, cache-adaptive prefetched AVX-512 VNNI
 *        M=1 decode kernels for all compact multi-scale codebooks (Q3_K, Q2_K, IQ3_S,
 *        IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M).
 *
 * Replaces the 4-pass column-outer generic `multi_scale::rowsProgram<Lanes=16, Rows=1>`
 * traversal on complete 64-column AVX-512 chunks with:
 * - Single linear K traversal (`kb` outer, `z = 0..3` inner) — 1x DRAM stream instead of 4x.
 * - Superblock-outer FP32 `sb_d[4]` (and `-sb_dmin[4]` for Q2_K) hoisting once per 8 blocks.
 * - Compile-time `<bool UseT1>` evenly interleaved per-`z` T1+T0 cache-adaptive prefetches.
 * - Port-5-relieved `stagedAVX512` (AVX2 `vpcmpeqw + vpandn` `-0` check) and Port-0/1
 *   `vpminub + vpsllw` 3rd-bit decode for Q3_K (zero `vptestmb`, zero `vpmulld`).
 * - Compressed 32-bit nibble-packed IQ2 (`kIQ2*Pack32`) and IQ1 (`kIQ1SPack32`) grids:
 *   1x `vpgatherdd` instead of 2x `vpgatherqq`, zero `vpermt2d`, 2x smaller L1d tables,
 *   0-mask `vpshufb` `{8,25,43}` decode for IQ2, and zero-`vpshufb` `bias=1` for IQ1.
 * - Parallel sign-on-activation (`!has_m128` fast path) for IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS,
 *   and IQ2_XXS so sign masking overlaps `vpgatherdd` latency with zero `vpxor(sign80)`
 *   and zero `128*sum` bias subtraction (preserving an exact `-128`-safe fallback).
 *
 * Strictly AVX-512F/BW/DQ/VL/VNNI (zero AMX instructions) and 0-ULP bit-identical to
 * `multi_scale::rowsProgram` under both `BackendNative` and `GPUAlignedExpert` policies
 * across both `Contiguous` and `OrderedPartitions` trees.
 */
#pragma once

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)

#include <immintrin.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include "CPUNativeQuantisedAVX512CachePlan.h"
#include "CPUNativeQuantisedActivationSums.h"
#include "CPUNativeQuantisedCodedMetadata.h"
#include "CPUNativeQuantisedContributionContract.h"
#include "CPUNativeQuantisedDecode.h"
#include "CPUNativeQuantisedFP16.h"
#include "CPUNativeQuantisedMultiScaleKernels.h"
#include "CPUNativeQuantisedPreparedFootprint.h"
#include "CPUNativeQuantisedX86GridTables.h"

namespace llaminar2::cpu::native_quantised::multi_scale::avx512_compact
{
#if defined(__GNUC__) && !defined(__clang__)
#define LLAMINAR_AVX512_COMPACT_EXACT __attribute__((optimize("fp-contract=off", "no-associative-math")))
#else
#define LLAMINAR_AVX512_COMPACT_EXACT
#endif

    /**
     * @brief Exact FP32 -> binary16 RNE -> `-0` canonicalization -> FP32 widening.
     *
     * Uses AVX2 `vpcmpeqw + vpandn` on Ports 0/1 instead of Port-5 `vpcmpw k`,
     * reducing Port-5 pressure by 33% while remaining bit-identical to `SIMD<16>::stagedHalf`.
     */
    [[nodiscard, gnu::always_inline]] inline __m512 stagedAVX512(__m512 v) noexcept
    {
        const __m256i h = _mm512_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        const __m256i clean = _mm256_andnot_si256(
            _mm256_cmpeq_epi16(h, _mm256_set1_epi16(static_cast<short>(0x8000u))), h);
        return _mm512_cvtph_ps(clean);
    }

    /**
     * @brief Fast even-parity bit-7 restoration (3-op AVX-512 BITALG `vpopcntb` or 5-op AVX-512BW LUT).
     *
     * Bit-identical to `coded_metadata::Lanes<SIMD<16>>::restoreSignParity`.
     */
    [[nodiscard, gnu::always_inline]] inline __m512i restoreSignParityAVX512(__m512i raw) noexcept
    {
        const __m512i low7 = _mm512_and_si512(raw, _mm512_set1_epi8(0x7F));
#if defined(__AVX512BITALG__)
        const __m512i par = _mm512_and_si512(
            _mm512_slli_epi16(_mm512_popcnt_epi8(low7), 7),
            _mm512_set1_epi8(static_cast<char>(0x80u)));
        return _mm512_or_si512(low7, par);
#else
        const __m512i fold = _mm512_and_si512(
            _mm512_xor_si512(low7, _mm512_srli_epi16(low7, 4)), _mm512_set1_epi8(0x0F));
        const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
            0, static_cast<char>(0x80), static_cast<char>(0x80), 0,
            static_cast<char>(0x80), 0, 0, static_cast<char>(0x80),
            static_cast<char>(0x80), 0, 0, static_cast<char>(0x80),
            0, static_cast<char>(0x80), static_cast<char>(0x80), 0));
        return _mm512_or_si512(low7, _mm512_shuffle_epi8(lut, fold));
#endif
    }

    /**
     * @brief Decode one 4-value Q3_K group pair `(2*B, 2*B+1)` without `vpmulld` or Port-5 `vptestmb`.
     *
     * Replicates byte `B` of each 32-bit lane of @p w2_high via 1-cycle `vpshufb`, then extracts
     * both 3rd-bit planes strictly on Ports 0/1 via `vpandd + vpminub(1) + vpsllw(2) + vpord`.
     * Produces the exact unsigned `[0..7]` bytes of `decodeLinear<9, G, 16>` (`Center = 4`).
     */
    template <int ByteIdx>
    [[gnu::always_inline]] inline void decodeQ3KGroupPairAVX512(
        __m512i w_low2,
        __m512i w2_high,
        __m512i mask03,
        __m512i ones8,
        __m512i sbit_lo,
        __m512i sbit_hi,
        __m512i rep_idx,
        __m512i &out_even,
        __m512i &out_odd) noexcept
    {
        constexpr int g_even = ByteIdx * 2;
        constexpr int sh_even = (g_even % 4) * 2;
        constexpr int sh_odd = ((g_even + 1) % 4) * 2;
        const __m512i v_even = (sh_even == 0)
            ? _mm512_and_si512(w_low2, mask03)
            : _mm512_and_si512(_mm512_srli_epi32(w_low2, sh_even), mask03);
        const __m512i v_odd = _mm512_and_si512(_mm512_srli_epi32(w_low2, sh_odd), mask03);

        const __m512i rep = _mm512_shuffle_epi8(w2_high, rep_idx);
        const __m512i hi_even = _mm512_slli_epi16(
            _mm512_min_epu8(_mm512_and_si512(rep, sbit_lo), ones8), 2);
        const __m512i hi_odd = _mm512_slli_epi16(
            _mm512_min_epu8(_mm512_and_si512(rep, sbit_hi), ones8), 2);
        out_even = _mm512_or_si512(v_even, hi_even);
        out_odd = _mm512_or_si512(v_odd, hi_odd);
    }

    /**
     * @brief Convenience 6-argument overload of `decodeQ3KGroupPairAVX512` for callers
     *        passing the legacy `v4` (`4`) constant (e.g. `CPUNativeQuantisedCodebookPanelsAVX512.h`).
     */
    template <int ByteIdx>
    [[gnu::always_inline]] inline void decodeQ3KGroupPairAVX512(
        __m512i w_low2,
        __m512i w2_high,
        __m512i mask03,
        [[maybe_unused]] __m512i v4,
        __m512i &out_even,
        __m512i &out_odd) noexcept
    {
        constexpr int d = ByteIdx * 0x01010101;
        const __m512i rep_idx = _mm512_set4_epi32(
            0x0c0c0c0c + d, 0x08080808 + d, 0x04040404 + d, 0x00000000 + d);
        decodeQ3KGroupPairAVX512<ByteIdx>(
            w_low2, w2_high, mask03, _mm512_set1_epi8(1),
            _mm512_set1_epi32(0x08040201),
            _mm512_set1_epi32(static_cast<int>(0x80402010u)),
            rep_idx, out_even, out_odd);
    }

    /**
     * @brief Out-of-line cold `-128`-safe fallback for one signed-grid IQ block (codebooks 11..15).
     *
     * Keeps the hot `!has_m128` path compact inside the DSB uop cache and removes `sign80`
     * and cold-branch register pressure from the hot loop.
     */
    template <bool OrderedNaN, int Codebook>
    [[gnu::noinline, gnu::cold]] LLAMINAR_AVX512_COMPACT_EXACT void compactBlockM1BiasedColdAVX512(
        const uint8_t *unit,
        int data_stride,
        const float (*sb_d_buf)[16],
        const Q8_1Block &a,
        float a_scale_s,
        int whole_sum,
        int sum0,
        int sum1,
        float (*acc_buf)[16]) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(Codebook >= 11 && Codebook <= 15);
        using Ops = SIMD<16>;
        using I = typename Ops::I;
        using L = coded_metadata::Lanes<Ops>;

        const __m512 act_scale = _mm512_set1_ps(a_scale_s);
        const __m512i sign80 = _mm512_set1_epi8(static_cast<char>(-128));
        const __m512i mask_ff = _mm512_set1_epi32(0xFF);
        const __m512i rep_byte0 = _mm512_set4_epi32(
            0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000);
        const __m512i sbit_lo = _mm512_set1_epi32(0x08040201);
        const __m512i sbit_hi = _mm512_set1_epi32(static_cast<int>(0x80402010u));
        const __m512i iq2_mag_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
            8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
        const __m512i zero = _mm512_setzero_si512();
        std::int32_t a_raw[8];
        std::memcpy(a_raw, a.qs, 32);

        for (int z = 0; z < 4; ++z)
        {
            const int col = z * 16;
            const __m512 d_sb = _mm512_load_ps(sb_d_buf[z]);
            __m512 acc_z = _mm512_load_ps(acc_buf[z]);

            if constexpr (Codebook == 11)
            {
                const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                const __m512i w1 = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                const __m512i w2 = _mm512_loadu_si512(unit + 2 * 256 + col * 4);
                const __m512i w3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                    reinterpret_cast<const __m128i *>(unit + 3 * 256 + col)));
                const __m512i m256 = _mm512_set1_epi32(256);
                __m512i d = zero;
                auto step = [&]<int Pair>() noexcept {
                    constexpr int ge = Pair * 2;
                    constexpr int go = ge + 1;
                    const __m512i qs = (ge < 4) ? w0 : w1;
                    const __m512i idx_e = _mm512_or_si512(
                        _mm512_and_si512((ge % 4) == 0 ? qs : _mm512_srli_epi32(qs, 8 * (ge % 4)), mask_ff),
                        _mm512_and_si512(_mm512_slli_epi32(w2, 8 - ge), m256));
                    const __m512i idx_o = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi32(qs, 8 * (go % 4)), mask_ff),
                        _mm512_and_si512(_mm512_slli_epi32(w2, 8 - go), m256));
                    const __m512i raw_e = _mm512_i32gather_epi32(idx_e, iq3s_grid, 4);
                    const __m512i raw_o = _mm512_i32gather_epi32(idx_o, iq3s_grid, 4);
                    const __m512i ssrc = (Pair == 3) ? w3 : _mm512_srli_epi32(w2, 8 * (1 + Pair));
                    const __m512i srep = _mm512_shuffle_epi8(ssrc, rep_byte0);
                    const __mmask64 me = _mm512_test_epi8_mask(srep, sbit_lo);
                    const __mmask64 mo = _mm512_test_epi8_mask(srep, sbit_hi);
                    const __m512i we = _mm512_xor_si512(_mm512_mask_sub_epi8(raw_e, me, zero, raw_e), sign80);
                    const __m512i wo = _mm512_xor_si512(_mm512_mask_sub_epi8(raw_o, mo, zero, raw_o), sign80);
                    d = _mm512_dpbusd_epi32(d, we, _mm512_set1_epi32(a_raw[ge]));
                    d = _mm512_dpbusd_epi32(d, wo, _mm512_set1_epi32(a_raw[go]));
                };
                step.template operator()<0>();
                step.template operator()<1>();
                step.template operator()<2>();
                step.template operator()<3>();
                const __m512i dot = _mm512_sub_epi32(d, _mm512_set1_epi32(128 * whole_sum));
                const __m512i code = std::bit_cast<__m512i>(L::nibbles(unit + data_stride, col));
                const __m512 sc0 = _mm512_mul_ps(
                    d_sb, _mm512_cvtepi32_ps(_mm512_add_epi32(_mm512_slli_epi32(code, 1), _mm512_set1_epi32(1))));
                acc_z = accumulateSingleScaleBlockAVX512(
                    acc_z, dot, sc0, a_scale_s,
                    OrderedNaN ? CPUProjectionNumericalPolicy::GPUAlignedExpert
                               : CPUProjectionNumericalPolicy::BackendNative);
            }
            else if constexpr (Codebook == 12)
            {
                const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                const __m512i w1 = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                const __m512i w2_raw = _mm512_loadu_si512(unit + 2 * 256 + col * 4);
                const __m512i w2 = restoreSignParityAVX512(w2_raw);
                __m512i d = zero;
                auto step = [&]<int Q>() noexcept {
                    const __m512i wq = (Q < 2) ? w0 : w1;
                    constexpr int sh_e = 8 * ((2 * Q) % 4);
                    constexpr int sh_o = 8 * ((2 * Q + 1) % 4);
                    const __m512i idx_e = _mm512_and_si512(sh_e == 0 ? wq : _mm512_srli_epi32(wq, sh_e), mask_ff);
                    const __m512i idx_o = _mm512_and_si512(_mm512_srli_epi32(wq, sh_o), mask_ff);
                    const __m512i raw_e = _mm512_i32gather_epi32(idx_e, iq3xxs_grid, 4);
                    const __m512i raw_o = _mm512_i32gather_epi32(idx_o, iq3xxs_grid, 4);
                    const __m512i srep = _mm512_shuffle_epi8(
                        Q == 0 ? w2 : _mm512_srli_epi32(w2, Q * 8), rep_byte0);
                    const __mmask64 me = _mm512_test_epi8_mask(srep, sbit_lo);
                    const __mmask64 mo = _mm512_test_epi8_mask(srep, sbit_hi);
                    const __m512i we = _mm512_xor_si512(_mm512_mask_sub_epi8(raw_e, me, zero, raw_e), sign80);
                    const __m512i wo = _mm512_xor_si512(_mm512_mask_sub_epi8(raw_o, mo, zero, raw_o), sign80);
                    d = _mm512_dpbusd_epi32(d, we, _mm512_set1_epi32(a_raw[2 * Q]));
                    d = _mm512_dpbusd_epi32(d, wo, _mm512_set1_epi32(a_raw[2 * Q + 1]));
                };
                step.template operator()<0>();
                step.template operator()<1>();
                step.template operator()<2>();
                step.template operator()<3>();
                const __m512i dot_i = _mm512_sub_epi32(d, _mm512_set1_epi32(128 * whole_sum));
                const I w2_ri = std::bit_cast<I>(w2_raw);
                const __m512i code = std::bit_cast<__m512i>(
                    ((w2_ri >> 7) & 1) | ((w2_ri >> 14) & 2) |
                    ((w2_ri >> 21) & 4) | ((w2_ri >> 28) & 8));
                const __m512 sc0 = stagedAVX512(_mm512_mul_ps(
                    _mm512_mul_ps(d_sb, _mm512_add_ps(_mm512_set1_ps(0.5f), _mm512_cvtepi32_ps(code))),
                    _mm512_set1_ps(0.5f)));
                const __m512 contrib = _mm512_mul_ps(_mm512_mul_ps(act_scale, sc0), _mm512_cvtepi32_ps(dot_i));
                acc_z = OrderedNaN ? addOrderedAVX512(acc_z, contrib) : _mm512_add_ps(acc_z, contrib);
            }
            else
            {
                const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                const __m512i w1_raw = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                [[maybe_unused]] __m512i w2_raw{};
                if constexpr (Codebook == 13 || Codebook == 14)
                    w2_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(unit + 2 * 256 + col)));
                const __m512i w1 = (Codebook == 14 || Codebook == 15) ? restoreSignParityAVX512(w1_raw) : w1_raw;
                [[maybe_unused]] const __m512i w2 = (Codebook == 14) ? restoreSignParityAVX512(w2_raw) : w2_raw;
                const uint32_t *const pack_tbl = (Codebook == 13) ? kIQ2SPack32.data()
                    : (Codebook == 15) ? kIQ2XXSPack32.data() : kIQ2XSPack32.data();
                __m512i d_lo = zero, d_hi = zero;
                auto step = [&]<int Q>() noexcept {
                    __m512i idx = _mm512_and_si512(Q == 0 ? w0 : _mm512_srli_epi32(w0, Q * 8), mask_ff);
                    if constexpr (Codebook == 13)
                        idx = _mm512_or_si512(idx, _mm512_and_si512(
                            Q == 0 ? _mm512_slli_epi32(w1_raw, 8) : _mm512_slli_epi32(w1_raw, 8 - Q * 2),
                            _mm512_set1_epi32(0x300)));
                    else if constexpr (Codebook == 14)
                        idx = _mm512_or_si512(idx, _mm512_and_si512(
                            _mm512_slli_epi32(w1_raw, 8 - Q), _mm512_set1_epi32(0x100)));
                    const __m512i p = _mm512_i32gather_epi32(idx, pack_tbl, 4);
                    constexpr int sb = (Codebook == 15) ? (4 + Q) : (5 + Q);
                    const __m512i sw = (sb / 4 == 1) ? w1 : w2;
                    constexpr int b = sb % 4;
                    const __m512i srep = _mm512_shuffle_epi8(
                        b == 0 ? sw : _mm512_srli_epi32(sw, b * 8), rep_byte0);
                    const __mmask64 me = _mm512_test_epi8_mask(srep, sbit_lo);
                    const __mmask64 mo = _mm512_test_epi8_mask(srep, sbit_hi);
                    __m512i lo = _mm512_shuffle_epi8(iq2_mag_lut, p);
                    __m512i hi = _mm512_shuffle_epi8(iq2_mag_lut, _mm512_srli_epi16(p, 4));
                    lo = _mm512_xor_si512(_mm512_mask_sub_epi8(lo, me, zero, lo), sign80);
                    hi = _mm512_xor_si512(_mm512_mask_sub_epi8(hi, mo, zero, hi), sign80);
                    __m512i &dst_d = (Q < 2) ? d_lo : d_hi;
                    dst_d = _mm512_dpbusd_epi32(dst_d, lo, _mm512_set1_epi32(a_raw[2 * Q]));
                    dst_d = _mm512_dpbusd_epi32(dst_d, hi, _mm512_set1_epi32(a_raw[2 * Q + 1]));
                };
                step.template operator()<0>();
                step.template operator()<1>();
                step.template operator()<2>();
                step.template operator()<3>();

                if constexpr (Codebook == 15)
                {
                    const I w1_ri = std::bit_cast<I>(w1_raw);
                    const __m512i code = std::bit_cast<__m512i>(
                        ((w1_ri >> 7) & 1) | ((w1_ri >> 14) & 2) |
                        ((w1_ri >> 21) & 4) | ((w1_ri >> 28) & 8));
                    const __m512 sc0 = stagedAVX512(_mm512_mul_ps(
                        _mm512_mul_ps(d_sb, _mm512_add_ps(_mm512_set1_ps(0.5f), _mm512_cvtepi32_ps(code))),
                        _mm512_set1_ps(0.25f)));
                    const __m512i total_d = _mm512_sub_epi32(_mm512_add_epi32(d_lo, d_hi), _mm512_set1_epi32(128 * whole_sum));
                    const __m512 contrib = _mm512_mul_ps(_mm512_mul_ps(act_scale, sc0), _mm512_cvtepi32_ps(total_d));
                    acc_z = OrderedNaN ? addOrderedAVX512(acc_z, contrib) : _mm512_add_ps(acc_z, contrib);
                }
                else
                {
                    const __m512 half_ps = _mm512_set1_ps(0.5f);
                    const __m512 qtr_ps = _mm512_set1_ps(0.25f);
                    const __m512i m15 = _mm512_set1_epi32(15);
                    __m512 sc0, sc1;
                    if constexpr (Codebook == 13)
                    {
                        const __m512i code = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                            reinterpret_cast<const __m128i *>(unit + data_stride + col)));
                        sc0 = _mm512_mul_ps(_mm512_mul_ps(d_sb, _mm512_add_ps(_mm512_cvtepi32_ps(_mm512_and_si512(code, m15)), half_ps)), qtr_ps);
                        sc1 = _mm512_mul_ps(_mm512_mul_ps(d_sb, _mm512_add_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(code, 4)), half_ps)), qtr_ps);
                    }
                    else
                    {
                        const I w1_ri = std::bit_cast<I>(w1_raw);
                        const I w2_ri = std::bit_cast<I>(w2_raw);
                        const __m512i code = std::bit_cast<__m512i>(
                            ((w1_ri >> 15) & 1) | ((w1_ri >> 22) & 2) |
                            ((w1_ri >> 29) & 4) | ((w2_ri >> 4) & 8) | (w1_ri & 0xF0));
                        sc0 = stagedAVX512(_mm512_mul_ps(_mm512_mul_ps(d_sb, _mm512_add_ps(half_ps, _mm512_cvtepi32_ps(_mm512_and_si512(code, m15)))), qtr_ps));
                        sc1 = stagedAVX512(_mm512_mul_ps(_mm512_mul_ps(d_sb, _mm512_add_ps(half_ps, _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(code, 4), m15)))), qtr_ps));
                    }
                    d_lo = _mm512_sub_epi32(d_lo, _mm512_set1_epi32(128 * sum0));
                    d_hi = _mm512_sub_epi32(d_hi, _mm512_set1_epi32(128 * sum1));
                    const __m512 contrib = _mm512_mul_ps(
                        act_scale, _mm512_add_ps(_mm512_mul_ps(sc0, _mm512_cvtepi32_ps(d_lo)), _mm512_mul_ps(sc1, _mm512_cvtepi32_ps(d_hi))));
                    acc_z = OrderedNaN ? addOrderedAVX512(acc_z, contrib) : _mm512_add_ps(acc_z, contrib);
                }
            }
            _mm512_store_ps(acc_buf[z], acc_z);
        }
    }

    /**
     * @brief Closure-free specialized body for `runCompactM1ChunkAVX512` (zero by-reference lambda reloads).
     */
    template <bool OrderedNaN, int Codebook, Reduction Tree, bool UseT1>
    LLAMINAR_AVX512_COMPACT_EXACT
    __attribute__((noinline)) void runCompactM1ChunkBodyAVX512(
        const uint8_t *row_base,
        CPUNativeQuantisedBlockGeometry geometry,
        int bpr,
        const Q8_1Block *activation,
        float *output,
        int begin,
        int end,
        bool accumulate,
        int partition_count,
        int blocks_per_partition,
        const std::uint8_t *next_chunk_data,
        int pf_dist,
        int pf_l1) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        using Ops = SIMD<16>;
        using I = typename Ops::I;
        using L = coded_metadata::Lanes<Ops>;

        constexpr auto encoding = CPUNativeQuantisedEncoding::CompactMultiScale;
        constexpr int data_stride = static_cast<int>(preparedDataStride(encoding, Codebook));
        const std::size_t block_stride = geometry.block_stride;

        [[maybe_unused]] const __m512i mask03 = _mm512_set1_epi8(0x03);
        [[maybe_unused]] const __m512i ones8 = _mm512_set1_epi8(1);
        [[maybe_unused]] const __m512i mask_ff = _mm512_set1_epi32(0xFF);
        [[maybe_unused]] const __m512i rep_byte0 = _mm512_set4_epi32(
            0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000);
        [[maybe_unused]] const __m512i rep_byte1 = _mm512_set4_epi32(
            0x0d0d0d0d, 0x09090909, 0x05050505, 0x01010101);
        [[maybe_unused]] const __m512i rep_byte2 = _mm512_set4_epi32(
            0x0e0e0e0e, 0x0a0a0a0a, 0x06060606, 0x02020202);
        [[maybe_unused]] const __m512i rep_byte3 = _mm512_set4_epi32(
            0x0f0f0f0f, 0x0b0b0b0b, 0x07070707, 0x03030303);
        [[maybe_unused]] const __m512i sbit_lo = _mm512_set1_epi32(0x08040201);
        [[maybe_unused]] const __m512i sbit_hi = _mm512_set1_epi32(static_cast<int>(0x80402010u));
        [[maybe_unused]] const __m512i iq2_mag_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
            8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
        [[maybe_unused]] const __m512i neg_zero_i32 = _mm512_set1_epi32(static_cast<int>(0x80000000u));
        // Exact IEEE-754 power-of-2 scaled LUTs: (d_sb * (0.5 + c)) * {0.25, 0.5} == d_sb * ((0.5 + c) * {0.25, 0.5})
        // bit-for-bit for every FP16-widened d_sb (exponent shift only, zero mantissa rounding or subnormal risk).
        [[maybe_unused]] const __m512 iq2_scale_lut = _mm512_setr_ps(
            0.125f, 0.375f, 0.625f, 0.875f, 1.125f, 1.375f, 1.625f, 1.875f,
            2.125f, 2.375f, 2.625f, 2.875f, 3.125f, 3.375f, 3.625f, 3.875f);
        [[maybe_unused]] const __m512 iq3xxs_scale_lut = _mm512_setr_ps(
            0.25f, 0.75f, 1.25f, 1.75f, 2.25f, 2.75f, 3.25f, 3.75f,
            4.25f, 4.75f, 5.25f, 5.75f, 6.25f, 6.75f, 7.25f, 7.75f);
        [[maybe_unused]] const __m512 odd16_lut = _mm512_setr_ps(
            1.0f, 3.0f, 5.0f, 7.0f, 9.0f, 11.0f, 13.0f, 15.0f,
            17.0f, 19.0f, 21.0f, 23.0f, 25.0f, 27.0f, 29.0f, 31.0f);

        int cur_sb_end = -1;
        alignas(64) float sb_d_buf[4][16]{};
        [[maybe_unused]] alignas(64) float sb_neg_dmin_buf[4][16]{};
        alignas(64) float reduced_buf[4][16]{};
        [[maybe_unused]] alignas(64) float acc_buf[4][16]{};

        for (int partition = 0; partition < partition_count; ++partition)
        {
            const int first = (Tree == Reduction::OrderedPartitions)
                ? (begin + partition * blocks_per_partition) : begin;
            const int last = (Tree == Reduction::OrderedPartitions)
                ? std::min(first + blocks_per_partition, end) : end;
            const std::uint8_t *const tail_next = next_chunk_data;

            auto init_z = [&](int z) noexcept -> __m512 {
                if constexpr (Tree == Reduction::Contiguous)
                    return accumulate ? _mm512_loadu_ps(output + z * 16) : _mm512_setzero_ps();
                else
                    return _mm512_setzero_ps();
            };
            // Pin all 4 ZMM output accumulators in registers across `kb` for every compact codebook (9..17).
            __m512 acc0 = init_z(0);
            __m512 acc1 = init_z(1);
            __m512 acc2 = init_z(2);
            __m512 acc3 = init_z(3);

            for (int kb = first; kb < last;)
            {
                if (kb >= cur_sb_end)
                {
                    cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                    const uint8_t *const header = row_base + geometry.headerOffset(0, kb);
#pragma GCC unroll 4
                    for (int z = 0; z < 4; ++z)
                    {
                        if constexpr (Codebook == 10)
                        {
                            const __m512i w = _mm512_loadu_si512(header + z * 64);
                            const __m256i dh = _mm512_cvtepi32_epi16(w);
                            const __m256i mh = _mm512_cvtepi32_epi16(_mm512_srli_epi32(w, 16));
                            _mm512_store_ps(sb_d_buf[z], _mm512_cvtph_ps(dh));
                            _mm512_store_ps(
                                sb_neg_dmin_buf[z],
                                _mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512(_mm512_cvtph_ps(mh)), neg_zero_i32)));
                        }
                        else
                        {
                            const __m256i dh = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(header + z * 32));
                            _mm512_store_ps(sb_d_buf[z], _mm512_cvtph_ps(dh));
                        }
                    }
                }
                const int sub_end = std::min(last, cur_sb_end);
                const uint8_t *unit = row_base + geometry.blockOffset(0, kb);

                for (; kb < sub_end; ++kb, unit += block_stride)
                {
                    const char *const unit_c = reinterpret_cast<const char *>(unit);
                    const char *const raw_t1 = avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                        row_base, tail_next, geometry, kb, end, bpr, pf_dist);
                    const char *const pf_t1 = raw_t1 ? raw_t1 : unit_c;
                    [[maybe_unused]] const char *pf_t0 = unit_c;
                    if constexpr (UseT1)
                    {
                        const char *const raw_t0 = avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                            row_base, tail_next, geometry, kb, end, bpr, pf_l1);
                        if (raw_t0)
                            pf_t0 = raw_t0;
                    }
                    auto prefetch_sb_hdr = [&]<bool IsT1>(int dist) noexcept {
                        const char *nh = nullptr;
                        if (kb + dist < end)
                        {
                            if (kb + dist == cur_sb_end)
                                nh = reinterpret_cast<const char *>(row_base + geometry.headerOffset(0, cur_sb_end));
                        }
                        else if (tail_next != nullptr && kb + dist == end)
                        {
                            nh = reinterpret_cast<const char *>(tail_next + geometry.headerOffset(0, 0));
                        }
                        if (nh != nullptr)
                        {
                            if constexpr (IsT1)
                            {
                                _mm_prefetch(nh, _MM_HINT_T1);
                                _mm_prefetch(nh + 64, _MM_HINT_T1);
                                if constexpr (Codebook == 10)
                                {
                                    _mm_prefetch(nh + 128, _MM_HINT_T1);
                                    _mm_prefetch(nh + 192, _MM_HINT_T1);
                                }
                            }
                            else
                            {
                                _mm_prefetch(nh, _MM_HINT_T0);
                                _mm_prefetch(nh + 64, _MM_HINT_T0);
                                if constexpr (Codebook == 10)
                                {
                                    _mm_prefetch(nh + 128, _MM_HINT_T0);
                                    _mm_prefetch(nh + 192, _MM_HINT_T0);
                                }
                            }
                        }
                    };
                    if constexpr (UseT1)
                    {
                        prefetch_sb_hdr.template operator()<true>(pf_dist);
                        prefetch_sb_hdr.template operator()<false>(pf_l1);
                    }
                    else
                    {
                        prefetch_sb_hdr.template operator()<false>(pf_dist);
                    }
                    auto pf_line = [&](std::size_t off) noexcept {
                        if constexpr (UseT1)
                        {
                            _mm_prefetch(pf_t1 + off, _MM_HINT_T1);
                            _mm_prefetch(pf_t0 + off, _MM_HINT_T0);
                        }
                        else
                        {
                            _mm_prefetch(pf_t1 + off, _MM_HINT_T0);
                        }
                    };

                    const Q8_1Block &a = activation[kb];
                    const float a_scale_s = nativeQuantisedFP16ScaleToFP32(a.d);
                    const __m512 act_scale = _mm512_set1_ps(a_scale_s);
                    std::int32_t a_raw[8];
                    std::memcpy(a_raw, a.qs, 32);

                    [[maybe_unused]] std::array<int, 4> qsums{};
                    [[maybe_unused]] int sum0 = 0;
                    [[maybe_unused]] int sum1 = 0;
                    if constexpr (Codebook == 17)
                    {
                        qsums = activationQuarterSums(a.qs);
                        sum0 = qsums[0] + qsums[1];
                        sum1 = qsums[2] + qsums[3];
                    }
                    else if constexpr (Codebook == 9 || Codebook == 10)
                    {
                        sum0 = activationHalfSum(a.qs);
                        sum1 = static_cast<int>(a.sum_qs) - sum0;
                    }
                    const int whole_sum = static_cast<int>(a.sum_qs);

                    if constexpr (Codebook == 10) // Q2_K (DualScale, Center=0, emin) — 4 ZMM acc pinned in regs
                    {
                        __m512i d_lo[4], d_hi[4];
                        {
                            const __m512i aw0 = _mm512_set1_epi32(a_raw[0]);
                            const __m512i aw1 = _mm512_set1_epi32(a_raw[1]);
                            const __m512i aw2 = _mm512_set1_epi32(a_raw[2]);
                            const __m512i aw3 = _mm512_set1_epi32(a_raw[3]);
#pragma GCC unroll 4
                            for (int z = 0; z < 4; ++z)
                            {
                                pf_line(static_cast<std::size_t>(z) * 64u);
                                const __m512i w0 = _mm512_loadu_si512(unit + z * 64);
                                __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(w0, mask03), aw0);
                                d = _mm512_dpbusd_epi32(d, _mm512_and_si512(_mm512_srli_epi32(w0, 2), mask03), aw1);
                                d = _mm512_dpbusd_epi32(d, _mm512_and_si512(_mm512_srli_epi32(w0, 4), mask03), aw2);
                                d = _mm512_dpbusd_epi32(d, _mm512_and_si512(_mm512_srli_epi32(w0, 6), mask03), aw3);
                                d_lo[z] = d;
                            }
                        }
                        {
                            const __m512i aw4 = _mm512_set1_epi32(a_raw[4]);
                            const __m512i aw5 = _mm512_set1_epi32(a_raw[5]);
                            const __m512i aw6 = _mm512_set1_epi32(a_raw[6]);
                            const __m512i aw7 = _mm512_set1_epi32(a_raw[7]);
#pragma GCC unroll 4
                            for (int z = 0; z < 4; ++z)
                            {
                                pf_line(256u + static_cast<std::size_t>(z) * 64u);
                                const __m512i w1 = _mm512_loadu_si512(unit + 256 + z * 64);
                                __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_and_si512(w1, mask03), aw4);
                                d = _mm512_dpbusd_epi32(d, _mm512_and_si512(_mm512_srli_epi32(w1, 2), mask03), aw5);
                                d = _mm512_dpbusd_epi32(d, _mm512_and_si512(_mm512_srli_epi32(w1, 4), mask03), aw6);
                                d = _mm512_dpbusd_epi32(d, _mm512_and_si512(_mm512_srli_epi32(w1, 6), mask03), aw7);
                                d_hi[z] = d;
                            }
                        }
                        const __m512i mask15 = _mm512_set1_epi32(15);
                        const __m512 v_sum0_f = _mm512_set1_ps(static_cast<float>(sum0));
                        const __m512 v_sum1_f = _mm512_set1_ps(static_cast<float>(sum1));
                        auto finish_z = [&](int z, __m512 &acc_z) noexcept {
                            if (z < 2)
                                pf_line(512u + static_cast<std::size_t>(z) * 64u);
                            const __m512 d_sb = _mm512_load_ps(sb_d_buf[z]);
                            const __m512 neg_dm = _mm512_load_ps(sb_neg_dmin_buf[z]);
                            const __m512i code = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(unit + data_stride + z * 32)));
                            const __m512 sc0 = stagedAVX512(_mm512_mul_ps(d_sb, _mm512_cvtepi32_ps(_mm512_and_si512(code, mask15))));
                            const __m512 sc1 = stagedAVX512(_mm512_mul_ps(d_sb, _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(code, 8), mask15))));
                            const __m512 em0 = stagedAVX512(_mm512_mul_ps(neg_dm, _mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(code, 4), mask15))));
                            const __m512 em1 = stagedAVX512(_mm512_mul_ps(neg_dm, _mm512_cvtepi32_ps(_mm512_srli_epi32(code, 12))));
                            const __m512 t0 = _mm512_mul_ps(sc0, _mm512_cvtepi32_ps(d_lo[z]));
                            const __m512 t1 = _mm512_mul_ps(sc1, _mm512_cvtepi32_ps(d_hi[z]));
                            const __m512 c0 = _mm512_mul_ps(em0, v_sum0_f);
                            const __m512 c1 = _mm512_mul_ps(em1, v_sum1_f);
                            const __m512 contrib = _mm512_add_ps(
                                _mm512_mul_ps(act_scale, _mm512_add_ps(t0, t1)),
                                _mm512_mul_ps(act_scale, _mm512_add_ps(c0, c1)));
                            acc_z = OrderedNaN ? addOrderedAVX512(acc_z, contrib) : _mm512_add_ps(acc_z, contrib);
                        };
                        finish_z(0, acc0);
                        finish_z(1, acc1);
                        finish_z(2, acc2);
                        finish_z(3, acc3);
                        continue;
                    }
                    else if constexpr (Codebook == 9) // Q3_K (DualScale, Center=4) — 3-stage zero-spill across 4 ZMMs!
                    {
                        __m512i d_lo[4], d_hi[4];
                        const __m512i w2_0 = _mm512_loadu_si512(unit + 2 * 256 + 0 * 64);
                        const __m512i w2_1 = _mm512_loadu_si512(unit + 2 * 256 + 1 * 64);
                        const __m512i w2_2 = _mm512_loadu_si512(unit + 2 * 256 + 2 * 64);
                        const __m512i w2_3 = _mm512_loadu_si512(unit + 2 * 256 + 3 * 64);
                        {
                            const __m512i aw0 = _mm512_set1_epi32(a_raw[0]);
                            const __m512i aw1 = _mm512_set1_epi32(a_raw[1]);
                            const __m512i aw2 = _mm512_set1_epi32(a_raw[2]);
                            const __m512i aw3 = _mm512_set1_epi32(a_raw[3]);
                            auto stage0 = [&](int z, __m512i w2_z) noexcept {
                                pf_line(static_cast<std::size_t>(z) * 64u);
                                pf_line(512u + static_cast<std::size_t>(z) * 64u);
                                const __m512i w0 = _mm512_loadu_si512(unit + z * 64);
                                __m512i g0, g1, g2, g3;
                                decodeQ3KGroupPairAVX512<0>(w0, w2_z, mask03, ones8, sbit_lo, sbit_hi, rep_byte0, g0, g1);
                                __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), g0, aw0);
                                d = _mm512_dpbusd_epi32(d, g1, aw1);
                                decodeQ3KGroupPairAVX512<1>(w0, w2_z, mask03, ones8, sbit_lo, sbit_hi, rep_byte1, g2, g3);
                                d = _mm512_dpbusd_epi32(d, g2, aw2);
                                d = _mm512_dpbusd_epi32(d, g3, aw3);
                                d_lo[z] = d;
                            };
                            stage0(0, w2_0);
                            stage0(1, w2_1);
                            stage0(2, w2_2);
                            stage0(3, w2_3);
                        }
                        {
                            const __m512i aw4 = _mm512_set1_epi32(a_raw[4]);
                            const __m512i aw5 = _mm512_set1_epi32(a_raw[5]);
                            const __m512i aw6 = _mm512_set1_epi32(a_raw[6]);
                            const __m512i aw7 = _mm512_set1_epi32(a_raw[7]);
                            auto stage1 = [&](int z, __m512i w2_z) noexcept {
                                pf_line(256u + static_cast<std::size_t>(z) * 64u);
                                if (z < 2)
                                    pf_line(768u + static_cast<std::size_t>(z) * 64u);
                                const __m512i w1 = _mm512_loadu_si512(unit + 256 + z * 64);
                                __m512i g4, g5, g6, g7;
                                decodeQ3KGroupPairAVX512<2>(w1, w2_z, mask03, ones8, sbit_lo, sbit_hi, rep_byte2, g4, g5);
                                __m512i d = _mm512_dpbusd_epi32(_mm512_setzero_si512(), g4, aw4);
                                d = _mm512_dpbusd_epi32(d, g5, aw5);
                                decodeQ3KGroupPairAVX512<3>(w1, w2_z, mask03, ones8, sbit_lo, sbit_hi, rep_byte3, g6, g7);
                                d = _mm512_dpbusd_epi32(d, g6, aw6);
                                d = _mm512_dpbusd_epi32(d, g7, aw7);
                                d_hi[z] = d;
                            };
                            stage1(0, w2_0);
                            stage1(1, w2_1);
                            stage1(2, w2_2);
                            stage1(3, w2_3);
                        }
                        const __m512i mask63 = _mm512_set1_epi32(63);
                        const __m512i v32 = _mm512_set1_epi32(32);
                        const __m512i v_4sum0 = _mm512_set1_epi32(4 * sum0);
                        const __m512i v_4sum1 = _mm512_set1_epi32(4 * sum1);
                        auto finish_z = [&](int z, __m512 &acc_z) noexcept {
                            const int col = z * 16;
                            const __m512 d_sb = _mm512_load_ps(sb_d_buf[z]);
                            const __m512i lo8 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                reinterpret_cast<const __m128i *>(unit + data_stride + col)));
                            const __m512i hi4 = std::bit_cast<__m512i>(L::nibbles(unit + data_stride + 64, col));
                            const __m512i code = _mm512_or_si512(lo8, _mm512_slli_epi32(hi4, 8));
                            const __m512 sc0 = stagedAVX512(_mm512_mul_ps(
                                d_sb, _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(code, mask63), v32))));
                            const __m512 sc1 = stagedAVX512(_mm512_mul_ps(
                                d_sb, _mm512_cvtepi32_ps(_mm512_sub_epi32(
                                    _mm512_and_si512(_mm512_srli_epi32(code, 6), mask63), v32))));
                            const __m512 dot0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(d_lo[z], v_4sum0));
                            const __m512 dot1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(d_hi[z], v_4sum1));
                            const __m512 contrib = _mm512_mul_ps(
                                act_scale, _mm512_add_ps(_mm512_mul_ps(sc0, dot0), _mm512_mul_ps(sc1, dot1)));
                            acc_z = OrderedNaN ? addOrderedAVX512(acc_z, contrib) : _mm512_add_ps(acc_z, contrib);
                        };
                        finish_z(0, acc0);
                        finish_z(1, acc1);
                        finish_z(2, acc2);
                        finish_z(3, acc3);
                        continue;
                    }

                    // IQ codebooks (11..17): hoist -128 guard to block level so hot loop stays inside DSB!
                    if constexpr (Codebook >= 11 && Codebook <= 15)
                    {
                        const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.qs));
                        if (__builtin_expect(_mm256_movemask_epi8(_mm256_cmpeq_epi8(av, _mm256_set1_epi8(-128))) != 0, 0))
                        {
                            if constexpr (Codebook == 13 || Codebook == 14)
                            {
                                sum0 = activationHalfSum(a.qs);
                                sum1 = whole_sum - sum0;
                            }
                            _mm512_store_ps(acc_buf[0], acc0);
                            _mm512_store_ps(acc_buf[1], acc1);
                            _mm512_store_ps(acc_buf[2], acc2);
                            _mm512_store_ps(acc_buf[3], acc3);
                            compactBlockM1BiasedColdAVX512<OrderedNaN, Codebook>(
                                unit, data_stride, sb_d_buf, a, a_scale_s, whole_sum, sum0, sum1, acc_buf);
                            acc0 = _mm512_load_ps(acc_buf[0]);
                            acc1 = _mm512_load_ps(acc_buf[1]);
                            acc2 = _mm512_load_ps(acc_buf[2]);
                            acc3 = _mm512_load_ps(acc_buf[3]);
                            continue;
                        }
                    }

                    [[maybe_unused]] const __m512i v_wsum = _mm512_set1_epi32(whole_sum);
                    [[maybe_unused]] const __m512i v_sum0 = _mm512_set1_epi32(sum0);
                    [[maybe_unused]] const __m512i v_sum1 = _mm512_set1_epi32(sum1);

                    // Keep IQ loop compact (no 4x code bloat -> 100% DSB uop-cache hit, 0 ZMM stack spills).
                    // `acc_buf` stays L1d-hot; 1 load + 1 store per z is completely hidden behind gather latency.
                    _mm512_store_ps(acc_buf[0], acc0);
                    _mm512_store_ps(acc_buf[1], acc1);
                    _mm512_store_ps(acc_buf[2], acc2);
                    _mm512_store_ps(acc_buf[3], acc3);
                    const __m512i mask_0f = _mm512_set1_epi8(0x0F);
                    const __m512i fifteen8 = _mm512_set1_epi8(15);
                    (void)iq2_mag_lut;
                    (void)mask_0f;
                    (void)fifteen8;

                    for (int z = 0; z < 4; ++z)
                    {
                        const std::size_t zoff = static_cast<std::size_t>(z) * 64u;
                        pf_line(zoff);
                        if constexpr (Codebook == 16 || Codebook == 17)
                        {
                            if (z < 2) pf_line(256u + zoff);
                            if constexpr (Codebook == 17)
                            {
                                if (z == 2) pf_line(384u);
                            }
                        }
                        else
                        {
                            pf_line(256u + zoff);
                            if constexpr (Codebook == 11 || Codebook == 12)
                            {
                                pf_line(512u + zoff);
                                if constexpr (Codebook == 11)
                                {
                                    if (z < 2) pf_line(768u + zoff);
                                }
                            }
                            else if constexpr (Codebook == 13)
                            {
                                if (z < 2) pf_line(512u + zoff);
                            }
                            else if constexpr (Codebook == 14)
                            {
                                if (z == 0) pf_line(512u);
                            }
                        }

                        const int col = z * 16;
                        const __m512 d_sb = _mm512_load_ps(sb_d_buf[z]);
                        __m512 acc_z = _mm512_load_ps(acc_buf[z]);

                        if constexpr (Codebook == 11) // IQ3_S (SingleScale, 4x gather overlap + direct rep_byte)
                        {
                            const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                            const __m512i w1 = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                            const __m512i w2 = _mm512_loadu_si512(unit + 2 * 256 + col * 4);
                            const __m512i w3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                reinterpret_cast<const __m128i *>(unit + 3 * 256 + col)));
                            const __m512i m256 = _mm512_set1_epi32(256);
                            const __m512i zero = _mm512_setzero_si512();
                            __m512i d = zero;

                            // Half 0 (Pair 0, 1): 4 gathers in parallel, hide latency with sign masks.
                            const __m512i r0 = _mm512_i32gather_epi32(
                                _mm512_or_si512(_mm512_and_si512(w0, mask_ff), _mm512_and_si512(_mm512_slli_epi32(w2, 8), m256)),
                                iq3s_grid, 4);
                            const __m512i r1 = _mm512_i32gather_epi32(
                                _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(w0, 8), mask_ff), _mm512_and_si512(_mm512_slli_epi32(w2, 7), m256)),
                                iq3s_grid, 4);
                            const __m512i r2 = _mm512_i32gather_epi32(
                                _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(w0, 16), mask_ff), _mm512_and_si512(_mm512_slli_epi32(w2, 6), m256)),
                                iq3s_grid, 4);
                            const __m512i r3 = _mm512_i32gather_epi32(
                                _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(w0, 24), mask_ff), _mm512_and_si512(_mm512_slli_epi32(w2, 5), m256)),
                                iq3s_grid, 4);
                            const __m512i sr0 = _mm512_shuffle_epi8(w2, rep_byte1);
                            const __m512i sr1 = _mm512_shuffle_epi8(w2, rep_byte2);
                            const __mmask64 m0 = _mm512_test_epi8_mask(sr0, sbit_lo);
                            const __mmask64 m1 = _mm512_test_epi8_mask(sr0, sbit_hi);
                            const __mmask64 m2 = _mm512_test_epi8_mask(sr1, sbit_lo);
                            const __mmask64 m3 = _mm512_test_epi8_mask(sr1, sbit_hi);
                            auto acc_signed = [&](__m512i raw, __mmask64 m, int idx) __attribute__((always_inline)) {
                                const __m512i aw = _mm512_set1_epi32(a_raw[idx]);
                                d = _mm512_dpbusd_epi32(d, raw, _mm512_mask_sub_epi8(aw, m, zero, aw));
                            };
                            acc_signed(r0, m0, 0);
                            acc_signed(r1, m1, 1);
                            acc_signed(r2, m2, 2);
                            acc_signed(r3, m3, 3);

                            // Half 1 (Pair 2, 3): 4 gathers in parallel, hide latency with sign masks + scale.
                            const __m512i r4 = _mm512_i32gather_epi32(
                                _mm512_or_si512(_mm512_and_si512(w1, mask_ff), _mm512_and_si512(_mm512_slli_epi32(w2, 4), m256)),
                                iq3s_grid, 4);
                            const __m512i r5 = _mm512_i32gather_epi32(
                                _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(w1, 8), mask_ff), _mm512_and_si512(_mm512_slli_epi32(w2, 3), m256)),
                                iq3s_grid, 4);
                            const __m512i r6 = _mm512_i32gather_epi32(
                                _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(w1, 16), mask_ff), _mm512_and_si512(_mm512_slli_epi32(w2, 2), m256)),
                                iq3s_grid, 4);
                            const __m512i r7 = _mm512_i32gather_epi32(
                                _mm512_or_si512(_mm512_and_si512(_mm512_srli_epi32(w1, 24), mask_ff), _mm512_and_si512(_mm512_slli_epi32(w2, 1), m256)),
                                iq3s_grid, 4);
                            const __m512i sr2 = _mm512_shuffle_epi8(w2, rep_byte3);
                            const __m512i sr3 = _mm512_shuffle_epi8(w3, rep_byte0);
                            const __mmask64 m4 = _mm512_test_epi8_mask(sr2, sbit_lo);
                            const __mmask64 m5 = _mm512_test_epi8_mask(sr2, sbit_hi);
                            const __mmask64 m6 = _mm512_test_epi8_mask(sr3, sbit_lo);
                            const __mmask64 m7 = _mm512_test_epi8_mask(sr3, sbit_hi);
                            const __m512i code = std::bit_cast<__m512i>(L::nibbles(unit + data_stride, col));
                            const __m512 sc0 = _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code, odd16_lut));
                            acc_signed(r4, m4, 4);
                            acc_signed(r5, m5, 5);
                            acc_signed(r6, m6, 6);
                            acc_signed(r7, m7, 7);

                            acc_z = accumulateSingleScaleBlockAVX512(
                                acc_z, d, sc0, a_scale_s,
                                OrderedNaN ? CPUProjectionNumericalPolicy::GPUAlignedExpert
                                           : CPUProjectionNumericalPolicy::BackendNative);
                        }
                        else if constexpr (Codebook == 12) // IQ3_XXS (SingleScale, 4x gather overlap + zero spills)
                        {
                            const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                            const __m512i w1 = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                            const __m512i w2_raw = _mm512_loadu_si512(unit + 2 * 256 + col * 4);
                            const __m512i zero = _mm512_setzero_si512();
                            __m512i d = zero;

                            // Half 0 (Q = 0, 1): 4 gathers first, hide parity + sign masks behind gather latency.
                            const __m512i r0 = _mm512_i32gather_epi32(_mm512_and_si512(w0, mask_ff), iq3xxs_grid, 4);
                            const __m512i r1 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(w0, 8), mask_ff), iq3xxs_grid, 4);
                            const __m512i r2 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(w0, 16), mask_ff), iq3xxs_grid, 4);
                            const __m512i r3 = _mm512_i32gather_epi32(_mm512_srli_epi32(w0, 24), iq3xxs_grid, 4);
                            const __m512i w2 = restoreSignParityAVX512(w2_raw);
                            const __m512i sr0 = _mm512_shuffle_epi8(w2, rep_byte0);
                            const __m512i sr1 = _mm512_shuffle_epi8(w2, rep_byte1);
                            const __mmask64 m0 = _mm512_test_epi8_mask(sr0, sbit_lo);
                            const __mmask64 m1 = _mm512_test_epi8_mask(sr0, sbit_hi);
                            const __mmask64 m2 = _mm512_test_epi8_mask(sr1, sbit_lo);
                            const __mmask64 m3 = _mm512_test_epi8_mask(sr1, sbit_hi);
                            auto acc_signed = [&](__m512i raw, __mmask64 m, int idx) __attribute__((always_inline)) {
                                const __m512i aw = _mm512_set1_epi32(a_raw[idx]);
                                d = _mm512_dpbusd_epi32(d, raw, _mm512_mask_sub_epi8(aw, m, zero, aw));
                            };
                            acc_signed(r0, m0, 0);
                            acc_signed(r1, m1, 1);
                            acc_signed(r2, m2, 2);
                            acc_signed(r3, m3, 3);

                            // Half 1 (Q = 2, 3): 4 gathers first, hide sign masks + LUT scale decode behind gathers.
                            const __m512i r4 = _mm512_i32gather_epi32(_mm512_and_si512(w1, mask_ff), iq3xxs_grid, 4);
                            const __m512i r5 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(w1, 8), mask_ff), iq3xxs_grid, 4);
                            const __m512i r6 = _mm512_i32gather_epi32(_mm512_and_si512(_mm512_srli_epi32(w1, 16), mask_ff), iq3xxs_grid, 4);
                            const __m512i r7 = _mm512_i32gather_epi32(_mm512_srli_epi32(w1, 24), iq3xxs_grid, 4);
                            const __m512i sr2 = _mm512_shuffle_epi8(w2, rep_byte2);
                            const __m512i sr3 = _mm512_shuffle_epi8(w2, rep_byte3);
                            const __mmask64 m4 = _mm512_test_epi8_mask(sr2, sbit_lo);
                            const __mmask64 m5 = _mm512_test_epi8_mask(sr2, sbit_hi);
                            const __mmask64 m6 = _mm512_test_epi8_mask(sr3, sbit_lo);
                            const __mmask64 m7 = _mm512_test_epi8_mask(sr3, sbit_hi);
                            const I w2_ri = std::bit_cast<I>(w2_raw);
                            const __m512i code = std::bit_cast<__m512i>(
                                ((w2_ri >> 7) & 1) | ((w2_ri >> 14) & 2) |
                                ((w2_ri >> 21) & 4) | ((w2_ri >> 28) & 8));
                            const __m512 sc0 = stagedAVX512(_mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code, iq3xxs_scale_lut)));
                            acc_signed(r4, m4, 4);
                            acc_signed(r5, m5, 5);
                            acc_signed(r6, m6, 6);
                            acc_signed(r7, m7, 7);

                            const __m512 contrib = _mm512_mul_ps(_mm512_mul_ps(act_scale, sc0), _mm512_cvtepi32_ps(d));
                            acc_z = OrderedNaN ? addOrderedAVX512(acc_z, contrib) : _mm512_add_ps(acc_z, contrib);
                        }
                        else if constexpr (Codebook == 16 || Codebook == 17) // IQ1_S (16), IQ1_M (17) — 4x overlapped gathers!
                        {
                            const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                            const __m512i w1 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(unit + 1 * 256 + col * 2)));
                            const __m512i m700 = _mm512_set1_epi32(0x700);
                            const uint32_t *const pack_tbl = kIQ1SPack32.data();

                            auto iq1_idx = [&]<int Q>() __attribute__((always_inline)) -> __m512i {
                                const __m512i lo8 = (Q == 3)
                                    ? _mm512_srli_epi32(w0, 24)
                                    : _mm512_and_si512(Q == 0 ? w0 : _mm512_srli_epi32(w0, Q * 8), mask_ff);
                                __m512i hi3;
                                if constexpr (Codebook == 16)
                                {
                                    if constexpr (Q == 0) hi3 = _mm512_and_si512(_mm512_slli_epi32(w1, 8), m700);
                                    else if constexpr (Q == 1) hi3 = _mm512_and_si512(_mm512_slli_epi32(w1, 5), m700);
                                    else if constexpr (Q == 2) hi3 = _mm512_and_si512(_mm512_slli_epi32(w1, 2), m700);
                                    else hi3 = _mm512_and_si512(_mm512_srli_epi32(w1, 1), m700);
                                }
                                else
                                {
                                    if constexpr (Q == 0) hi3 = _mm512_and_si512(_mm512_slli_epi32(w1, 8), m700);
                                    else if constexpr (Q == 1) hi3 = _mm512_and_si512(_mm512_slli_epi32(w1, 4), m700);
                                    else if constexpr (Q == 2) hi3 = _mm512_and_si512(w1, m700);
                                    else hi3 = _mm512_and_si512(_mm512_srli_epi32(w1, 4), m700);
                                }
                                return _mm512_or_si512(lo8, hi3);
                            };
                            const __m512i p0 = _mm512_i32gather_epi32(iq1_idx.template operator()<0>(), pack_tbl, 4);
                            const __m512i p1 = _mm512_i32gather_epi32(iq1_idx.template operator()<1>(), pack_tbl, 4);
                            const __m512i p2 = _mm512_i32gather_epi32(iq1_idx.template operator()<2>(), pack_tbl, 4);
                            const __m512i p3 = _mm512_i32gather_epi32(iq1_idx.template operator()<3>(), pack_tbl, 4);

                            __m512i d_lo = _mm512_setzero_si512();
                            __m512i d_hi = _mm512_setzero_si512();
                            auto consume_iq1 = [&](__m512i &dst_d, __m512i p, int q) __attribute__((always_inline)) {
                                const __m512i lo = _mm512_and_si512(p, mask03);
                                const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(p, 4), mask03);
                                dst_d = _mm512_dpbusd_epi32(dst_d, lo, _mm512_set1_epi32(a_raw[2 * q]));
                                dst_d = _mm512_dpbusd_epi32(dst_d, hi, _mm512_set1_epi32(a_raw[2 * q + 1]));
                            };
                            consume_iq1(d_lo, p0, 0);
                            consume_iq1(d_lo, p1, 1);
                            consume_iq1(d_hi, p2, 2);
                            consume_iq1(d_hi, p3, 3);

                            if constexpr (Codebook == 16) // IQ1_S
                            {
                                const __m512i code = _mm512_and_si512(_mm512_srli_epi32(w1, 12), _mm512_set1_epi32(15));
                                const __m512 dl = _mm512_mul_ps(
                                    d_sb, _mm512_permutexvar_ps(_mm512_and_si512(code, _mm512_set1_epi32(7)), odd16_lut));
                                const __m512 delta = _mm512_castsi512_ps(_mm512_xor_si512(
                                    _mm512_set1_epi32(0x3e000000),
                                    _mm512_slli_epi32(_mm512_and_si512(_mm512_srli_epi32(code, 3), _mm512_set1_epi32(1)), 31)));
                                const __m512 sc0 = stagedAVX512(dl);
                                const __m512 sc1 = stagedAVX512(_mm512_mul_ps(dl, delta));
                                const __m512i total_d = _mm512_sub_epi32(_mm512_add_epi32(d_lo, d_hi), v_wsum);
                                const __m512 main_c = _mm512_mul_ps(_mm512_mul_ps(act_scale, sc0), _mm512_cvtepi32_ps(total_d));
                                const __m512 corr = _mm512_mul_ps(
                                    _mm512_mul_ps(act_scale, sc1), _mm512_set1_ps(static_cast<float>(whole_sum)));
                                const __m512 contrib = _mm512_add_ps(main_c, corr);
                                acc_z = OrderedNaN ? addOrderedAVX512(acc_z, contrib) : _mm512_add_ps(acc_z, contrib);
                            }
                            else // IQ1_M
                            {
                                const __m512i code = std::bit_cast<__m512i>(L::template code<17>(unit + data_stride, col));
                                const __m512i m7 = _mm512_set1_epi32(7);
                                const __m512 sc0 = stagedAVX512(_mm512_mul_ps(
                                    d_sb, _mm512_permutexvar_ps(_mm512_and_si512(code, m7), odd16_lut)));
                                const __m512 sc1 = stagedAVX512(_mm512_mul_ps(
                                    d_sb, _mm512_permutexvar_ps(_mm512_and_si512(_mm512_srli_epi32(code, 3), m7), odd16_lut)));
                                const __m512 dot0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(d_lo, v_sum0));
                                const __m512 dot1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(d_hi, v_sum1));
                                __m512 contrib = _mm512_mul_ps(
                                    act_scale, _mm512_add_ps(_mm512_mul_ps(sc0, dot0), _mm512_mul_ps(sc1, dot1)));
                                const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
                                auto signed_q = [&](int qv, int bit) noexcept -> __m512 {
                                    const __m512i v = _mm512_castps_si512(_mm512_set1_ps(0.125f * static_cast<float>(qv)));
                                    return _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                                        v, _mm512_test_epi32_mask(w1, _mm512_set1_epi32(1 << bit)), v, sign_bit));
                                };
                                const __m512 c0 = _mm512_mul_ps(_mm512_add_ps(signed_q(qsums[0], 3), signed_q(qsums[1], 7)), sc0);
                                const __m512 c1 = _mm512_mul_ps(_mm512_add_ps(signed_q(qsums[2], 11), signed_q(qsums[3], 15)), sc1);
                                contrib = _mm512_add_ps(contrib, _mm512_mul_ps(act_scale, _mm512_add_ps(c0, c1)));
                                acc_z = OrderedNaN ? addOrderedAVX512(acc_z, contrib) : _mm512_add_ps(acc_z, contrib);
                            }
                        }
                        else // IQ2_S (13), IQ2_XS (14), IQ2_XXS (15) — 2-half gather overlap, 0 spills, Port-0/1 vpavgb!
                        {
                            const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                            const __m512i w1_raw = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                            [[maybe_unused]] __m512i w2_raw{};
                            if constexpr (Codebook == 13 || Codebook == 14)
                                w2_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                    reinterpret_cast<const __m128i *>(unit + 2 * 256 + col)));

                            const uint32_t *const pack_tbl =
                                (Codebook == 13) ? kIQ2SPack32.data() :
                                (Codebook == 15) ? kIQ2XXSPack32.data() :
                                                   kIQ2XSPack32.data();
                            auto iq2_idx = [&]<int Q>() __attribute__((always_inline)) -> __m512i {
                                __m512i idx = (Q == 3)
                                    ? _mm512_srli_epi32(w0, 24)
                                    : _mm512_and_si512(Q == 0 ? w0 : _mm512_srli_epi32(w0, Q * 8), mask_ff);
                                if constexpr (Codebook == 13)
                                {
                                    const __m512i hi2 = _mm512_and_si512(
                                        _mm512_slli_epi32(w1_raw, 8 - Q * 2), _mm512_set1_epi32(0x300));
                                    idx = _mm512_or_si512(idx, hi2);
                                }
                                else if constexpr (Codebook == 14)
                                {
                                    const __m512i hi1 = _mm512_and_si512(
                                        _mm512_slli_epi32(w1_raw, 8 - Q), _mm512_set1_epi32(0x100));
                                    idx = _mm512_or_si512(idx, hi1);
                                }
                                return idx;
                            };

                            const __m512i zero = _mm512_setzero_si512();
                            auto consume_iq2 = [&](__m512i &dst_d, __m512i p, __mmask64 me, __mmask64 mo, int q) __attribute__((always_inline)) {
                                const __m512i awe = _mm512_set1_epi32(a_raw[2 * q]);
                                const __m512i awo = _mm512_set1_epi32(a_raw[2 * q + 1]);
                                const __m512i ae = _mm512_mask_sub_epi8(awe, me, zero, awe);
                                const __m512i ao = _mm512_mask_sub_epi8(awo, mo, zero, awo);
                                const __m512i lo = _mm512_shuffle_epi8(iq2_mag_lut, _mm512_and_si512(p, mask_0f));
                                const __m512i hi = _mm512_shuffle_epi8(iq2_mag_lut, _mm512_and_si512(_mm512_srli_epi16(p, 4), mask_0f));
                                dst_d = _mm512_dpbusd_epi32(dst_d, lo, ae);
                                dst_d = _mm512_dpbusd_epi32(dst_d, hi, ao);
                            };

                            // Half 0 (Q = 0, 1): launch 2 gathers, hide w1 parity + sr0/sr1 sign masks behind them.
                            const __m512i p0 = _mm512_i32gather_epi32(iq2_idx.template operator()<0>(), pack_tbl, 4);
                            const __m512i p1 = _mm512_i32gather_epi32(iq2_idx.template operator()<1>(), pack_tbl, 4);
                            const __m512i w1 = (Codebook == 14 || Codebook == 15)
                                ? restoreSignParityAVX512(w1_raw) : w1_raw;
                            const __m512i sr0 = _mm512_shuffle_epi8(w1, Codebook == 15 ? rep_byte0 : rep_byte1);
                            const __m512i sr1 = _mm512_shuffle_epi8(w1, Codebook == 15 ? rep_byte1 : rep_byte2);
                            const __mmask64 me0 = _mm512_test_epi8_mask(sr0, sbit_lo);
                            const __mmask64 mo0 = _mm512_test_epi8_mask(sr0, sbit_hi);
                            const __mmask64 me1 = _mm512_test_epi8_mask(sr1, sbit_lo);
                            const __mmask64 mo1 = _mm512_test_epi8_mask(sr1, sbit_hi);
                            __m512i d_lo = zero;
                            consume_iq2(d_lo, p0, me0, mo0, 0);
                            consume_iq2(d_lo, p1, me1, mo1, 1);

                            // Half 1 (Q = 2, 3): launch 2 gathers, hide w2 parity + sr2/sr3 + scale decode behind them.
                            const __m512i p2 = _mm512_i32gather_epi32(iq2_idx.template operator()<2>(), pack_tbl, 4);
                            const __m512i p3 = _mm512_i32gather_epi32(iq2_idx.template operator()<3>(), pack_tbl, 4);
                            [[maybe_unused]] const __m512i w2 = (Codebook == 14)
                                ? restoreSignParityAVX512(w2_raw) : w2_raw;
                            const __m512i sr2 = _mm512_shuffle_epi8(w1, Codebook == 15 ? rep_byte2 : rep_byte3);
                            const __m512i sr3 = _mm512_shuffle_epi8(
                                Codebook == 15 ? w1 : w2, Codebook == 15 ? rep_byte3 : rep_byte0);
                            const __mmask64 me2 = _mm512_test_epi8_mask(sr2, sbit_lo);
                            const __mmask64 mo2 = _mm512_test_epi8_mask(sr2, sbit_hi);
                            const __mmask64 me3 = _mm512_test_epi8_mask(sr3, sbit_lo);
                            const __mmask64 mo3 = _mm512_test_epi8_mask(sr3, sbit_hi);

                            __m512 sc0, sc1{};
                            if constexpr (Codebook == 15)
                            {
                                const I w1_ri = std::bit_cast<I>(w1_raw);
                                const __m512i code = std::bit_cast<__m512i>(
                                    ((w1_ri >> 7) & 1) | ((w1_ri >> 14) & 2) |
                                    ((w1_ri >> 21) & 4) | ((w1_ri >> 28) & 8));
                                sc0 = stagedAVX512(_mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code, iq2_scale_lut)));
                            }
                            else if constexpr (Codebook == 13)
                            {
                                const __m512i code = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                    reinterpret_cast<const __m128i *>(unit + data_stride + col)));
                                sc0 = _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code, iq2_scale_lut));
                                sc1 = _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(_mm512_srli_epi32(code, 4), iq2_scale_lut));
                            }
                            else // IQ2_XS (14)
                            {
                                const I w1_ri = std::bit_cast<I>(w1_raw);
                                const I w2_ri = std::bit_cast<I>(w2_raw);
                                const __m512i code0 = std::bit_cast<__m512i>(
                                    ((w1_ri >> 15) & 1) | ((w1_ri >> 22) & 2) |
                                    ((w1_ri >> 29) & 4) | ((w2_ri >> 4) & 8));
                                sc0 = stagedAVX512(_mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code0, iq2_scale_lut)));
                                sc1 = stagedAVX512(_mm512_mul_ps(d_sb, _mm512_permutexvar_ps(_mm512_srli_epi32(w1_raw, 4), iq2_scale_lut)));
                            }

                            __m512i d_hi = zero;
                            consume_iq2(d_hi, p2, me2, mo2, 2);
                            consume_iq2(d_hi, p3, me3, mo3, 3);

                            if constexpr (Codebook == 15)
                            {
                                const __m512i total_d = _mm512_add_epi32(d_lo, d_hi);
                                const __m512 contrib = _mm512_mul_ps(_mm512_mul_ps(act_scale, sc0), _mm512_cvtepi32_ps(total_d));
                                acc_z = OrderedNaN ? addOrderedAVX512(acc_z, contrib) : _mm512_add_ps(acc_z, contrib);
                            }
                            else
                            {
                                const __m512 contrib = _mm512_mul_ps(
                                    act_scale, _mm512_add_ps(_mm512_mul_ps(sc0, _mm512_cvtepi32_ps(d_lo)), _mm512_mul_ps(sc1, _mm512_cvtepi32_ps(d_hi))));
                                acc_z = OrderedNaN ? addOrderedAVX512(acc_z, contrib) : _mm512_add_ps(acc_z, contrib);
                            }
                        }

                        _mm512_store_ps(acc_buf[z], acc_z);
                    }
                    acc0 = _mm512_load_ps(acc_buf[0]);
                    acc1 = _mm512_load_ps(acc_buf[1]);
                    acc2 = _mm512_load_ps(acc_buf[2]);
                    acc3 = _mm512_load_ps(acc_buf[3]);
                }
            }

            if constexpr (Tree == Reduction::OrderedPartitions)
            {
                if (partition == 0)
                {
                    _mm512_store_ps(reduced_buf[0], acc0);
                    _mm512_store_ps(reduced_buf[1], acc1);
                    _mm512_store_ps(reduced_buf[2], acc2);
                    _mm512_store_ps(reduced_buf[3], acc3);
                }
                else
                {
                    _mm512_store_ps(reduced_buf[0], addOrderedAVX512(_mm512_load_ps(reduced_buf[0]), acc0));
                    _mm512_store_ps(reduced_buf[1], addOrderedAVX512(_mm512_load_ps(reduced_buf[1]), acc1));
                    _mm512_store_ps(reduced_buf[2], addOrderedAVX512(_mm512_load_ps(reduced_buf[2]), acc2));
                    _mm512_store_ps(reduced_buf[3], addOrderedAVX512(_mm512_load_ps(reduced_buf[3]), acc3));
                }
            }
            else
            {
                _mm512_storeu_ps(output + 0 * 16, acc0);
                _mm512_storeu_ps(output + 1 * 16, acc1);
                _mm512_storeu_ps(output + 2 * 16, acc2);
                _mm512_storeu_ps(output + 3 * 16, acc3);
            }
        }

        if constexpr (Tree == Reduction::OrderedPartitions)
        {
#pragma GCC unroll 4
            for (int z = 0; z < 4; ++z)
                _mm512_storeu_ps(output + z * 16, _mm512_load_ps(reduced_buf[z]));
        }
    }

    /**
     * @brief Fast O(blocks) AVX2 pre-scan checking whether any Q8_1 activation block in `[begin, end)` contains `-128`.
     *
     * Hoisting this check outside the VBMI+BITALG kernels removes all cold function calls from the inner
     * loop so System V caller-saved ZMM registers never spill or rematerialize constants per block.
     */
    struct CompactActivationScanAVX512
    {
        bool has_neg128 = false;
        bool all_scales_safe = false;
    };

    /**
     * @brief Single-pass scan over activation `[begin, end)` for `-128` bytes and safe finite FP16 scales.
     *
     * Hoisting both checks outside the VBMI+BITALG kernels removes all cold function calls from the inner
     * loop (zero System V caller-saved ZMM clobbers) and proves when every per-block scale is finite with
     * `|a_sc| < 4096.0f` (`(a.d & 0x7FFF) < 0x6C00`) so finite superblocks cannot overflow or produce NaN.
     */
    [[nodiscard]] inline CompactActivationScanAVX512 scanCompactActivationRangeAVX512(
        const Q8_1Block *activation, int begin, int end) noexcept
    {
        const __m256i m128 = _mm256_set1_epi8(-128);
        __m256i hit = _mm256_setzero_si256();
        std::uint16_t max_abs_d = 0u;
        for (int kb = begin; kb < end; ++kb)
        {
            const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(activation[kb].qs));
            hit = _mm256_or_si256(hit, _mm256_cmpeq_epi8(av, m128));
            const std::uint16_t abs_d = static_cast<std::uint16_t>(activation[kb].d & 0x7FFFu);
            if (abs_d > max_abs_d)
                max_abs_d = abs_d;
        }
        return {
            .has_neg128 = (_mm256_movemask_epi8(hit) != 0),
            .all_scales_safe = (max_abs_d < 0x6C00u),
        };
    }

    /**
     * @brief Verify all 64 FP16 superblock scales `d_sb` are finite with `|d_sb| < 4096.0f` (`< 0x6C00`).
     *
     * Combined with `|a_sc| < 4096.0f`, `|a_q| <= 127`, `|w| <= 62`, and `max_lut <= 7.75f`:
     * `|d_sb * lut| < 31744 < FP16_MAX`, `|contrib| < 3.4e13`, and even across 65536 blocks
     * `|acc| < 2.3e18 << FLT_MAX`, mathematically guaranteeing finite operands (zero NaN/Inf) where
     * `_mm512_add_ps` is bit-for-bit identical (0-ULP, including `-0.0f`) to `addOrderedAVX512`.
     */
    [[nodiscard, gnu::always_inline]] inline bool areSuperblockScalesSafeAVX512(
        __m256i dh0, __m256i dh1, __m256i dh2, __m256i dh3) noexcept
    {
        const __m256i abs_mask = _mm256_set1_epi16(0x7FFF);
        const __m256i limit = _mm256_set1_epi16(0x6BFF);
        const __m256i m01 = _mm256_max_epi16(_mm256_and_si256(dh0, abs_mask), _mm256_and_si256(dh1, abs_mask));
        const __m256i m23 = _mm256_max_epi16(_mm256_and_si256(dh2, abs_mask), _mm256_and_si256(dh3, abs_mask));
        const __m256i mall = _mm256_max_epi16(m01, m23);
        return _mm256_movemask_epi8(_mm256_cmpgt_epi16(mall, limit)) == 0;
    }

    /**
     * @brief Zero-call, zero-spill `bi`-outer AVX-512 VBMI+BITALG M=1 kernel for `IQ3_XXS` (Codebook 12).
     *
     * Holds all 512 bytes of `kIQ3XXSNibbleTables[0..1]` in 8 ZMMs across the entire chunk, uses a
     * non-unrolled `z = 0..3` loop to eliminate register spills, streams `_MM_HINT_T0` lookahead into L1d,
     * and takes the mathematically proven finite `_mm512_add_ps` path whenever `OrderedNaN` inputs are
     * guaranteed NaN/Inf-free (with 0-ULP `addOrderedAVX512` fallback otherwise).
     *
     * Precondition: caller verified `!scanCompactActivationRangeAVX512(activation, begin, end).has_neg128`.
     */
#if defined(__AVX512VBMI__) && defined(__AVX512BITALG__)
    template <bool OrderedNaN, Reduction Tree, bool UseT1>
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    void runCompactM1IQ3XXSVBMIBitalgAVX512(
        const uint8_t *row_base,
        CPUNativeQuantisedBlockGeometry geometry,
        int bpr,
        const Q8_1Block *activation,
        float *output,
        int begin,
        int end,
        bool accumulate,
        int partition_count,
        int blocks_per_partition,
        const std::uint8_t *next_chunk_data,
        int pf_dist,
        int pf_l1,
        bool act_scales_safe) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const int pf_blocks = UseT1 ? std::clamp(pf_dist / 3, 4, 8) : std::clamp(pf_dist, 4, 8);
        (void)pf_l1;
        const std::size_t block_stride = geometry.block_stride;

        const __m512i zero = _mm512_setzero_si512();
        const __m512i mask_7f = _mm512_set1_epi8(0x7F);
        const __m512i mask_80 = _mm512_set1_epi8(static_cast<char>(0x80u));
        const __m512i mask_00ff = _mm512_set1_epi16(0x00FF);
        const __m512i scale_weights = _mm512_set1_epi32(0x08040201);
        const __m512i shuf_0011 = _mm512_set4_epi32(0x0d0d0c0c, 0x09090808, 0x05050404, 0x01010000);
        const __m512i shuf_2233 = _mm512_set4_epi32(0x0f0f0e0e, 0x0b0b0a0a, 0x07070606, 0x03030202);
        const __m512i iq3xxs_mag_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
            4, 12, 20, 28, 36, 44, 52, 62, 0, 0, 0, 0, 0, 0, 0, 0));
        const __m512 iq3xxs_scale_lut = _mm512_setr_ps(
            0.25f, 0.75f, 1.25f, 1.75f, 2.25f, 2.75f, 3.25f, 3.75f,
            4.25f, 4.75f, 5.25f, 5.75f, 6.25f, 6.75f, 7.25f, 7.75f);
        const __m512i t00 = _mm512_load_si512(kIQ3XXSNibbleTables[0].data() + 0);
        const __m512i t01 = _mm512_load_si512(kIQ3XXSNibbleTables[0].data() + 64);
        const __m512i t02 = _mm512_load_si512(kIQ3XXSNibbleTables[0].data() + 128);
        const __m512i t03 = _mm512_load_si512(kIQ3XXSNibbleTables[0].data() + 192);
        const __m512i t10 = _mm512_load_si512(kIQ3XXSNibbleTables[1].data() + 0);
        const __m512i t11 = _mm512_load_si512(kIQ3XXSNibbleTables[1].data() + 64);
        const __m512i t12 = _mm512_load_si512(kIQ3XXSNibbleTables[1].data() + 128);
        const __m512i t13 = _mm512_load_si512(kIQ3XXSNibbleTables[1].data() + 192);

        auto resolve_pf = [&](int target_kb) __attribute__((always_inline)) -> const uint8_t * {
            if (target_kb < end)
                return row_base + geometry.blockOffset(0, target_kb);
            if (next_chunk_data != nullptr && bpr > 0)
            {
                const int nkb = target_kb - end;
                if (nkb >= 0 && nkb < bpr)
                    return next_chunk_data + geometry.blockOffset(0, nkb);
            }
            return nullptr;
        };

        const __m256i tr_shuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(
            0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15));

        int cur_sb_end = -1;
        bool cur_sb_safe = false;
        bool reduced_may_have_nan = false;
        alignas(64) float sb_d_buf[4][16]{};
        alignas(64) float acc_buf[4][16]{};
        alignas(64) float reduced_buf[4][16]{};

        auto run_sb_blocks = [&]<bool SafeAdd>(const uint8_t *unit, int kb, int sb_len) __attribute__((always_inline)) {
            for (int bi = 0; bi < sb_len; ++bi, unit += block_stride)
            {
                const uint8_t *const pf_u = resolve_pf(kb + bi + pf_blocks);
                if (pf_u != nullptr)
                {
                    const char *const pf = reinterpret_cast<const char *>(pf_u);
#pragma GCC unroll 12
                    for (std::size_t off = 0; off < 768u; off += 64u)
                        _mm_prefetch(pf + off, _MM_HINT_T0);
                }

                const Q8_1Block &a = activation[kb + bi];
                const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.qs));
                alignas(16) std::int32_t a_tr_lo[4];
                alignas(16) std::int32_t a_tr_hi[4];
                const __m256i tr = _mm256_shuffle_epi8(av, tr_shuf);
                _mm_store_si128(reinterpret_cast<__m128i *>(a_tr_lo), _mm256_castsi256_si128(tr));
                _mm_store_si128(reinterpret_cast<__m128i *>(a_tr_hi), _mm256_extracti128_si256(tr, 1));
                const __m512 a_sc_v = _mm512_set1_ps(nativeQuantisedFP16ScaleToFP32(a.d));

#pragma GCC unroll 1
                for (int z = 0; z < 4; ++z)
                {
                    const uint8_t *const uz = unit + static_cast<std::size_t>(z) * 64u;
                    const __m512i w0 = _mm512_loadu_si512(uz + 0 * 256);
                    const __m512i w1 = _mm512_loadu_si512(uz + 1 * 256);
                    const __m512i w2_raw = _mm512_loadu_si512(uz + 2 * 256);

                    const __m512i low7 = _mm512_and_si512(w2_raw, mask_7f);
                    const __m512i par = _mm512_slli_epi16(_mm512_popcnt_epi8(low7), 7);
                    const __m512i w2 = _mm512_ternarylogic_epi32(low7, par, mask_80, 0xF8);

                    const __m512i s_lo_raw = _mm512_shuffle_epi8(w2, shuf_0011);
                    const __m512i s_hi_raw = _mm512_shuffle_epi8(w2, shuf_2233);
                    __m512i s_lo_a = _mm512_ternarylogic_epi32(_mm512_slli_epi16(s_lo_raw, 4), s_lo_raw, mask_00ff, 0xE4);
                    __m512i s_hi_a = _mm512_ternarylogic_epi32(_mm512_slli_epi16(s_hi_raw, 4), s_hi_raw, mask_00ff, 0xE4);
                    const __mmask64 m_hi0 = _mm512_movepi8_mask(w0);
                    const __mmask64 m_hi1 = _mm512_movepi8_mask(w1);

                    __m512i d0 = zero;
                    __m512i d1 = zero;
                    auto step_pair = [&]<int B1, int B0, bool LastPair>(
                        __m512i tb0, __m512i tb1, __m512i tb2, __m512i tb3) __attribute__((always_inline)) {
                        const __m512i p0 = _mm512_mask_mov_epi8(
                            _mm512_permutex2var_epi8(tb0, w0, tb1), m_hi0, _mm512_permutex2var_epi8(tb2, w0, tb3));
                        const __m512i p1 = _mm512_mask_mov_epi8(
                            _mm512_permutex2var_epi8(tb0, w1, tb1), m_hi1, _mm512_permutex2var_epi8(tb2, w1, tb3));
                        const __m512i al1 = _mm512_set1_epi32(a_tr_lo[B1]);
                        const __m512i ah1 = _mm512_set1_epi32(a_tr_hi[B1]);
                        d0 = _mm512_dpbusd_epi32(
                            d0, _mm512_shuffle_epi8(iq3xxs_mag_lut, _mm512_srli_epi16(p0, 4)),
                            _mm512_mask_sub_epi8(al1, _mm512_movepi8_mask(s_lo_a), zero, al1));
                        d1 = _mm512_dpbusd_epi32(
                            d1, _mm512_shuffle_epi8(iq3xxs_mag_lut, _mm512_srli_epi16(p1, 4)),
                            _mm512_mask_sub_epi8(ah1, _mm512_movepi8_mask(s_hi_a), zero, ah1));
                        s_lo_a = _mm512_add_epi8(s_lo_a, s_lo_a);
                        s_hi_a = _mm512_add_epi8(s_hi_a, s_hi_a);
                        const __m512i al0 = _mm512_set1_epi32(a_tr_lo[B0]);
                        const __m512i ah0 = _mm512_set1_epi32(a_tr_hi[B0]);
                        d0 = _mm512_dpbusd_epi32(
                            d0, _mm512_shuffle_epi8(iq3xxs_mag_lut, p0),
                            _mm512_mask_sub_epi8(al0, _mm512_movepi8_mask(s_lo_a), zero, al0));
                        d1 = _mm512_dpbusd_epi32(
                            d1, _mm512_shuffle_epi8(iq3xxs_mag_lut, p1),
                            _mm512_mask_sub_epi8(ah0, _mm512_movepi8_mask(s_hi_a), zero, ah0));
                        if constexpr (!LastPair)
                        {
                            s_lo_a = _mm512_add_epi8(s_lo_a, s_lo_a);
                            s_hi_a = _mm512_add_epi8(s_hi_a, s_hi_a);
                        }
                    };
                    step_pair.template operator()<3, 2, false>(t10, t11, t12, t13);
                    step_pair.template operator()<1, 0, true>(t00, t01, t02, t03);
                    const __m512i d = _mm512_add_epi32(d0, d1);

                    const __m512 d_sb = _mm512_load_ps(sb_d_buf[z]);
                    const __m512i sbits = _mm512_srli_epi16(_mm512_and_si512(w2_raw, mask_80), 7);
                    const __m512i code = _mm512_dpbusd_epi32(zero, sbits, scale_weights);
                    const __m512 sc0 = stagedAVX512(_mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code, iq3xxs_scale_lut)));
                    const __m512 contrib = _mm512_mul_ps(_mm512_mul_ps(a_sc_v, sc0), _mm512_cvtepi32_ps(d));
                    const __m512 cur = _mm512_load_ps(acc_buf[z]);
                    _mm512_store_ps(acc_buf[z], SafeAdd ? _mm512_add_ps(cur, contrib) : addOrderedAVX512(cur, contrib));
                }
            }
        };

        for (int partition = 0; partition < partition_count; ++partition)
        {
            const int first = (Tree == Reduction::OrderedPartitions)
                ? (begin + partition * blocks_per_partition) : begin;
            const int last = (Tree == Reduction::OrderedPartitions)
                ? std::min(first + blocks_per_partition, end) : end;

            bool acc_may_have_nan = false;
            if constexpr (Tree == Reduction::Contiguous)
            {
                if (accumulate)
                {
                    _mm512_store_ps(acc_buf[0], _mm512_loadu_ps(output + 0));
                    _mm512_store_ps(acc_buf[1], _mm512_loadu_ps(output + 16));
                    _mm512_store_ps(acc_buf[2], _mm512_loadu_ps(output + 32));
                    _mm512_store_ps(acc_buf[3], _mm512_loadu_ps(output + 48));
                    acc_may_have_nan = OrderedNaN;
                }
                else
                {
                    const __m512 zps = _mm512_setzero_ps();
                    _mm512_store_ps(acc_buf[0], zps);
                    _mm512_store_ps(acc_buf[1], zps);
                    _mm512_store_ps(acc_buf[2], zps);
                    _mm512_store_ps(acc_buf[3], zps);
                }
            }
            else
            {
                const __m512 zps = _mm512_setzero_ps();
                _mm512_store_ps(acc_buf[0], zps);
                _mm512_store_ps(acc_buf[1], zps);
                _mm512_store_ps(acc_buf[2], zps);
                _mm512_store_ps(acc_buf[3], zps);
            }

            for (int kb = first; kb < last;)
            {
                if (kb >= cur_sb_end)
                {
                    cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                    const uint8_t *const header = row_base + geometry.headerOffset(0, kb);
                    const __m256i dh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(header + 0));
                    const __m256i dh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(header + 32));
                    const __m256i dh2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(header + 64));
                    const __m256i dh3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(header + 96));
                    _mm512_store_ps(sb_d_buf[0], _mm512_cvtph_ps(dh0));
                    _mm512_store_ps(sb_d_buf[1], _mm512_cvtph_ps(dh1));
                    _mm512_store_ps(sb_d_buf[2], _mm512_cvtph_ps(dh2));
                    _mm512_store_ps(sb_d_buf[3], _mm512_cvtph_ps(dh3));
                    if constexpr (OrderedNaN)
                        cur_sb_safe = act_scales_safe && areSuperblockScalesSafeAVX512(dh0, dh1, dh2, dh3);
                }
                const int sub_end = std::min(last, cur_sb_end);
                const int sb_len = sub_end - kb;
                const uint8_t *const unit = row_base + geometry.blockOffset(0, kb);

                if (cur_sb_end < end)
                {
                    const char *const nh = reinterpret_cast<const char *>(row_base + geometry.headerOffset(0, cur_sb_end));
                    _mm_prefetch(nh, _MM_HINT_T0);
                    _mm_prefetch(nh + 64, _MM_HINT_T0);
                }
                else if (next_chunk_data != nullptr && bpr > 0)
                {
                    const char *const nh = reinterpret_cast<const char *>(next_chunk_data + geometry.headerOffset(0, 0));
                    _mm_prefetch(nh, _MM_HINT_T0);
                    _mm_prefetch(nh + 64, _MM_HINT_T0);
                }

                if constexpr (!OrderedNaN)
                {
                    run_sb_blocks.template operator()<true>(unit, kb, sb_len);
                }
                else if (__builtin_expect(cur_sb_safe && !acc_may_have_nan, 1))
                {
                    run_sb_blocks.template operator()<true>(unit, kb, sb_len);
                }
                else
                {
                    acc_may_have_nan = true;
                    run_sb_blocks.template operator()<false>(unit, kb, sb_len);
                }
                kb = sub_end;
            }

            if constexpr (Tree == Reduction::OrderedPartitions)
            {
                if (partition == 0)
                {
                    for (int z = 0; z < 4; ++z)
                        _mm512_store_ps(reduced_buf[z], _mm512_load_ps(acc_buf[z]));
                    reduced_may_have_nan = acc_may_have_nan;
                }
                else if (!OrderedNaN || __builtin_expect(!reduced_may_have_nan && !acc_may_have_nan, 1))
                {
                    for (int z = 0; z < 4; ++z)
                        _mm512_store_ps(reduced_buf[z], _mm512_add_ps(_mm512_load_ps(reduced_buf[z]), _mm512_load_ps(acc_buf[z])));
                }
                else
                {
                    reduced_may_have_nan = true;
                    for (int z = 0; z < 4; ++z)
                        _mm512_store_ps(reduced_buf[z], addOrderedAVX512(_mm512_load_ps(reduced_buf[z]), _mm512_load_ps(acc_buf[z])));
                }
            }
            else
            {
                for (int z = 0; z < 4; ++z)
                    _mm512_storeu_ps(output + z * 16, _mm512_load_ps(acc_buf[z]));
            }
        }

        if constexpr (Tree == Reduction::OrderedPartitions)
        {
            for (int z = 0; z < 4; ++z)
                _mm512_storeu_ps(output + z * 16, _mm512_load_ps(reduced_buf[z]));
        }
    }

    /**
     * @brief Zero-call, zero-spill `bi`-outer AVX-512 VBMI+BITALG M=1 kernel for `IQ2_S` (13), `IQ2_XS` (14), `IQ2_XXS` (15).
     *
     * Uses a non-unrolled `z = 0..3` loop to eliminate register spills, streams `_MM_HINT_T0` lookahead into L1d,
     * and takes the mathematically proven finite `_mm512_add_ps` path whenever `OrderedNaN` inputs are guaranteed
     * NaN/Inf-free (with 0-ULP `addOrderedAVX512` fallback otherwise).
     *
     * Precondition: caller verified `!scanCompactActivationRangeAVX512(activation, begin, end).has_neg128`.
     */
    template <bool OrderedNaN, int Codebook, Reduction Tree, bool UseT1>
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    void runCompactM1IQ2BitalgAVX512(
        const uint8_t *row_base,
        CPUNativeQuantisedBlockGeometry geometry,
        int bpr,
        const Q8_1Block *activation,
        float *output,
        int begin,
        int end,
        bool accumulate,
        int partition_count,
        int blocks_per_partition,
        const std::uint8_t *next_chunk_data,
        int pf_dist,
        int pf_l1,
        bool act_scales_safe) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(Codebook == 13 || Codebook == 14 || Codebook == 15);
        const int pf_blocks = UseT1 ? std::clamp(pf_dist / 3, 4, 8) : std::clamp(pf_dist, 4, 8);
        (void)pf_l1;
        [[maybe_unused]] constexpr int data_stride = static_cast<int>(preparedDataStride(CPUNativeQuantisedEncoding::CompactMultiScale, Codebook));
        constexpr std::size_t kPfBytes = (Codebook == 15) ? 512u : (Codebook == 14) ? 576u : 640u;
        const std::size_t block_stride = geometry.block_stride;

        const __m512i zero = _mm512_setzero_si512();
        [[maybe_unused]] const __m512i mask_0f = _mm512_set1_epi8(0x0F);
        [[maybe_unused]] const __m512i mask_ff = _mm512_set1_epi32(0xFF);
        [[maybe_unused]] const __m512i mask_7f = _mm512_set1_epi8(0x7F);
        [[maybe_unused]] const __m512i mask_80 = _mm512_set1_epi8(static_cast<char>(0x80u));
        [[maybe_unused]] const __m512i rep_byte0 = _mm512_set4_epi32(0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000);
        [[maybe_unused]] const __m512i rep_byte1 = _mm512_set4_epi32(0x0d0d0d0d, 0x09090909, 0x05050505, 0x01010101);
        [[maybe_unused]] const __m512i rep_byte2 = _mm512_set4_epi32(0x0e0e0e0e, 0x0a0a0a0a, 0x06060606, 0x02020202);
        [[maybe_unused]] const __m512i rep_byte3 = _mm512_set4_epi32(0x0f0f0f0f, 0x0b0b0b0b, 0x07070707, 0x03030303);
        [[maybe_unused]] const __m512i sbit_lo = _mm512_set1_epi32(0x08040201);
        [[maybe_unused]] const __m512i sbit_hi = _mm512_set1_epi32(static_cast<int>(0x80402010u));
        [[maybe_unused]] const __m512i iq2_mag_lut = _mm512_broadcast_i32x4(_mm_setr_epi8(
            8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0));
        [[maybe_unused]] const __m512i lut_lo2 = _mm512_broadcast_i32x4(_mm_setr_epi8(
            8, 25, 43, 0, 8, 25, 43, 0, 8, 25, 43, 0, 8, 25, 43, 0));
        [[maybe_unused]] const __m512i lut_hi2 = _mm512_broadcast_i32x4(_mm_setr_epi8(
            8, 8, 8, 8, 25, 25, 25, 25, 43, 43, 43, 43, 0, 0, 0, 0));
        const __m512 iq2_scale_lut = _mm512_setr_ps(
            0.125f, 0.375f, 0.625f, 0.875f, 1.125f, 1.375f, 1.625f, 1.875f,
            2.125f, 2.375f, 2.625f, 2.875f, 3.125f, 3.375f, 3.625f, 3.875f);
        [[maybe_unused]] const uint32_t *const pack_tbl =
            (Codebook == 13) ? kIQ2SPack32.data() : kIQ2XSPack32.data();
        [[maybe_unused]] const __m512i xxs00 = (Codebook == 15) ? _mm512_load_si512(kIQ2XXSPacked2Bit[0].data() + 0) : zero;
        [[maybe_unused]] const __m512i xxs01 = (Codebook == 15) ? _mm512_load_si512(kIQ2XXSPacked2Bit[0].data() + 64) : zero;
        [[maybe_unused]] const __m512i xxs02 = (Codebook == 15) ? _mm512_load_si512(kIQ2XXSPacked2Bit[0].data() + 128) : zero;
        [[maybe_unused]] const __m512i xxs03 = (Codebook == 15) ? _mm512_load_si512(kIQ2XXSPacked2Bit[0].data() + 192) : zero;
        [[maybe_unused]] const __m512i xxs10 = (Codebook == 15) ? _mm512_load_si512(kIQ2XXSPacked2Bit[1].data() + 0) : zero;
        [[maybe_unused]] const __m512i xxs11 = (Codebook == 15) ? _mm512_load_si512(kIQ2XXSPacked2Bit[1].data() + 64) : zero;
        [[maybe_unused]] const __m512i xxs12 = (Codebook == 15) ? _mm512_load_si512(kIQ2XXSPacked2Bit[1].data() + 128) : zero;
        [[maybe_unused]] const __m512i xxs13 = (Codebook == 15) ? _mm512_load_si512(kIQ2XXSPacked2Bit[1].data() + 192) : zero;

        auto restore_parity_bitalg = [&](__m512i raw) __attribute__((always_inline)) -> __m512i {
            const __m512i low7 = _mm512_and_si512(raw, mask_7f);
            const __m512i par = _mm512_slli_epi16(_mm512_popcnt_epi8(low7), 7);
            return _mm512_ternarylogic_epi32(low7, par, mask_80, 0xF8);
        };

        auto resolve_pf = [&](int target_kb) __attribute__((always_inline)) -> const uint8_t * {
            if (target_kb < end)
                return row_base + geometry.blockOffset(0, target_kb);
            if (next_chunk_data != nullptr && bpr > 0)
            {
                const int nkb = target_kb - end;
                if (nkb >= 0 && nkb < bpr)
                    return next_chunk_data + geometry.blockOffset(0, nkb);
            }
            return nullptr;
        };

        int cur_sb_end = -1;
        bool cur_sb_safe = false;
        bool reduced_may_have_nan = false;
        alignas(64) float sb_d_buf[4][16]{};
        alignas(64) float acc_buf[4][16]{};
        alignas(64) float reduced_buf[4][16]{};

        auto run_sb_blocks = [&]<bool SafeAdd>(const uint8_t *unit, int kb, int sb_len) __attribute__((always_inline)) {
            for (int bi = 0; bi < sb_len; ++bi, unit += block_stride)
            {
                const uint8_t *const pf_u = resolve_pf(kb + bi + pf_blocks);
                if (pf_u != nullptr)
                {
                    const char *const pf = reinterpret_cast<const char *>(pf_u);
#pragma GCC unroll 10
                    for (std::size_t off = 0; off < kPfBytes; off += 64u)
                        _mm_prefetch(pf + off, _MM_HINT_T0);
                }

                const Q8_1Block &a = activation[kb + bi];
                const __m256i av = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(a.qs));
                const __m512 act_scale = _mm512_set1_ps(nativeQuantisedFP16ScaleToFP32(a.d));
                alignas(32) std::int32_t a_words[8];
                if constexpr (Codebook == 15)
                {
                    const __m128i av_lo = _mm256_castsi256_si128(av);
                    const __m128i av_hi = _mm256_extracti128_si256(av, 1);
                    const __m128i p01 = _mm_unpacklo_epi8(av_lo, _mm_srli_si128(av_lo, 8));
                    const __m128i p23 = _mm_unpacklo_epi8(av_hi, _mm_srli_si128(av_hi, 8));
                    _mm_store_si128(reinterpret_cast<__m128i *>(a_words + 0), _mm_unpacklo_epi16(p01, p23));
                    _mm_store_si128(reinterpret_cast<__m128i *>(a_words + 4), _mm_unpackhi_epi16(p01, p23));
                }
                else
                {
                    _mm256_store_si256(reinterpret_cast<__m256i *>(a_words), av);
                }

#pragma GCC unroll 1
                for (int z = 0; z < 4; ++z)
                {
                    const int col = z * 16;
                    const __m512 d_sb = _mm512_load_ps(sb_d_buf[z]);
                    const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                    const __m512i w1_raw = _mm512_loadu_si512(unit + 1 * 256 + col * 4);

                    if constexpr (Codebook == 15)
                    {
                        const __mmask64 m_hi7 = _mm512_movepi8_mask(w0);
                        __m512i signs = restore_parity_bitalg(w1_raw);
                        const __m512i sbits = _mm512_srli_epi16(_mm512_and_si512(w1_raw, mask_80), 7);
                        const __m512i code = _mm512_dpbusd_epi32(zero, sbits, sbit_lo);
                        const __m512 sc0 = stagedAVX512(_mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code, iq2_scale_lut)));

                        __m512i d0 = zero;
                        __m512i d1 = zero;
                        auto step_plane = [&]<int Base, bool LastPlane>(
                            __m512i tb0, __m512i tb1, __m512i tb2, __m512i tb3) __attribute__((always_inline)) {
                            const __m512i p = _mm512_mask_mov_epi8(
                                _mm512_permutex2var_epi8(tb0, w0, tb1), m_hi7, _mm512_permutex2var_epi8(tb2, w0, tb3));
                            const __m512i p_hi4 = _mm512_and_si512(_mm512_srli_epi16(p, 4), mask_0f);
                            const __m512i p_lo4 = _mm512_and_si512(p, mask_0f);
                            auto cons = [&]<int KIdx, bool ShiftSign, bool Odd>(__m512i mag) __attribute__((always_inline)) {
                                const __mmask64 sm = _mm512_movepi8_mask(signs);
                                if constexpr (ShiftSign)
                                    signs = _mm512_add_epi8(signs, signs);
                                const __m512i aw = _mm512_set1_epi32(a_words[KIdx]);
                                const __m512i as = _mm512_mask_sub_epi8(aw, sm, zero, aw);
                                if constexpr (Odd)
                                    d1 = _mm512_dpbusd_epi32(d1, mag, as);
                                else
                                    d0 = _mm512_dpbusd_epi32(d0, mag, as);
                            };
                            cons.template operator()<Base + 3, true, true>(_mm512_shuffle_epi8(lut_hi2, p_hi4));
                            cons.template operator()<Base + 2, true, false>(_mm512_shuffle_epi8(lut_lo2, p_hi4));
                            cons.template operator()<Base + 1, true, true>(_mm512_shuffle_epi8(lut_hi2, p_lo4));
                            cons.template operator()<Base + 0, !LastPlane, false>(_mm512_shuffle_epi8(lut_lo2, p_lo4));
                        };
                        step_plane.template operator()<4, false>(xxs10, xxs11, xxs12, xxs13);
                        step_plane.template operator()<0, true>(xxs00, xxs01, xxs02, xxs03);
                        const __m512i total_d = _mm512_add_epi32(d0, d1);
                        const __m512 contrib = _mm512_mul_ps(_mm512_mul_ps(act_scale, sc0), _mm512_cvtepi32_ps(total_d));
                        const __m512 cur = _mm512_load_ps(acc_buf[z]);
                        _mm512_store_ps(acc_buf[z], SafeAdd ? _mm512_add_ps(cur, contrib) : addOrderedAVX512(cur, contrib));
                    }
                    else // Codebook == 13 (IQ2_S) or 14 (IQ2_XS): single-vpopcntb bi-outer gather (8 vpdpbusd).
                    {
                        const __m512i w2_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                            reinterpret_cast<const __m128i *>(unit + 2 * 256 + col)));
                        auto iq2_idx = [&]<int Q>() __attribute__((always_inline)) -> __m512i {
                            __m512i idx = (Q == 3)
                                ? _mm512_srli_epi32(w0, 24)
                                : _mm512_and_si512(Q == 0 ? w0 : _mm512_srli_epi32(w0, Q * 8), mask_ff);
                            if constexpr (Codebook == 13)
                                return _mm512_or_si512(idx, _mm512_and_si512(_mm512_slli_epi32(w1_raw, 8 - Q * 2), _mm512_set1_epi32(0x300)));
                            else
                                return _mm512_or_si512(idx, _mm512_and_si512(_mm512_slli_epi32(w1_raw, 8 - Q), _mm512_set1_epi32(0x100)));
                        };

                        const __m512i p0 = _mm512_i32gather_epi32(iq2_idx.template operator()<0>(), pack_tbl, 4);
                        const __m512i p1 = _mm512_i32gather_epi32(iq2_idx.template operator()<1>(), pack_tbl, 4);
                        const __m512i p2 = _mm512_i32gather_epi32(iq2_idx.template operator()<2>(), pack_tbl, 4);
                        const __m512i p3 = _mm512_i32gather_epi32(iq2_idx.template operator()<3>(), pack_tbl, 4);

                        const __m512i signs_raw = _mm512_or_si512(_mm512_srli_epi32(w1_raw, 8), _mm512_slli_epi32(w2_raw, 24));
                        const __m512i signs = (Codebook == 14) ? restore_parity_bitalg(signs_raw) : signs_raw;

                        auto consume_iq2 = [&](__m512i &dst_d, __m512i pv, __m512i sr, int q) __attribute__((always_inline)) {
                            const __m512i awe = _mm512_set1_epi32(a_words[2 * q]);
                            const __m512i awo = _mm512_set1_epi32(a_words[2 * q + 1]);
                            const __m512i ae = _mm512_mask_sub_epi8(awe, _mm512_test_epi8_mask(sr, sbit_lo), zero, awe);
                            const __m512i ao = _mm512_mask_sub_epi8(awo, _mm512_test_epi8_mask(sr, sbit_hi), zero, awo);
                            dst_d = _mm512_dpbusd_epi32(dst_d, _mm512_shuffle_epi8(iq2_mag_lut, pv), ae);
                            dst_d = _mm512_dpbusd_epi32(dst_d, _mm512_shuffle_epi8(iq2_mag_lut, _mm512_srli_epi16(pv, 4)), ao);
                        };

                        __m512i d_lo = zero;
                        __m512i d_hi = zero;
                        consume_iq2(d_lo, p0, _mm512_shuffle_epi8(signs, rep_byte0), 0);
                        consume_iq2(d_lo, p1, _mm512_shuffle_epi8(signs, rep_byte1), 1);
                        consume_iq2(d_hi, p2, _mm512_shuffle_epi8(signs, rep_byte2), 2);
                        consume_iq2(d_hi, p3, _mm512_shuffle_epi8(signs, rep_byte3), 3);

                        __m512 sc0, sc1;
                        if constexpr (Codebook == 13)
                        {
                            const __m512i code = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                reinterpret_cast<const __m128i *>(unit + data_stride + col)));
                            sc0 = _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code, iq2_scale_lut));
                            sc1 = _mm512_mul_ps(d_sb, _mm512_permutexvar_ps(_mm512_srli_epi32(code, 4), iq2_scale_lut));
                        }
                        else // IQ2_XS (14)
                        {
                            const __m512i sbits = _mm512_srli_epi16(_mm512_and_si512(signs_raw, mask_80), 7);
                            const __m512i code0 = _mm512_dpbusd_epi32(zero, sbits, sbit_lo);
                            sc0 = stagedAVX512(_mm512_mul_ps(d_sb, _mm512_permutexvar_ps(code0, iq2_scale_lut)));
                            sc1 = stagedAVX512(_mm512_mul_ps(d_sb, _mm512_permutexvar_ps(_mm512_srli_epi32(w1_raw, 4), iq2_scale_lut)));
                        }

                        const __m512 contrib = _mm512_mul_ps(
                            act_scale, _mm512_add_ps(_mm512_mul_ps(sc0, _mm512_cvtepi32_ps(d_lo)), _mm512_mul_ps(sc1, _mm512_cvtepi32_ps(d_hi))));
                        const __m512 cur = _mm512_load_ps(acc_buf[z]);
                        _mm512_store_ps(acc_buf[z], SafeAdd ? _mm512_add_ps(cur, contrib) : addOrderedAVX512(cur, contrib));
                    }
                }
            }
        };

        for (int partition = 0; partition < partition_count; ++partition)
        {
            const int first = (Tree == Reduction::OrderedPartitions)
                ? (begin + partition * blocks_per_partition) : begin;
            const int last = (Tree == Reduction::OrderedPartitions)
                ? std::min(first + blocks_per_partition, end) : end;

            bool acc_may_have_nan = false;
            if constexpr (Tree == Reduction::Contiguous)
            {
                if (accumulate)
                {
                    _mm512_store_ps(acc_buf[0], _mm512_loadu_ps(output + 0));
                    _mm512_store_ps(acc_buf[1], _mm512_loadu_ps(output + 16));
                    _mm512_store_ps(acc_buf[2], _mm512_loadu_ps(output + 32));
                    _mm512_store_ps(acc_buf[3], _mm512_loadu_ps(output + 48));
                    acc_may_have_nan = OrderedNaN;
                }
                else
                {
                    const __m512 zps = _mm512_setzero_ps();
                    _mm512_store_ps(acc_buf[0], zps);
                    _mm512_store_ps(acc_buf[1], zps);
                    _mm512_store_ps(acc_buf[2], zps);
                    _mm512_store_ps(acc_buf[3], zps);
                }
            }
            else
            {
                const __m512 zps = _mm512_setzero_ps();
                _mm512_store_ps(acc_buf[0], zps);
                _mm512_store_ps(acc_buf[1], zps);
                _mm512_store_ps(acc_buf[2], zps);
                _mm512_store_ps(acc_buf[3], zps);
            }

            for (int kb = first; kb < last;)
            {
                if (kb >= cur_sb_end)
                {
                    cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                    const uint8_t *const header = row_base + geometry.headerOffset(0, kb);
                    const __m256i dh0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(header + 0));
                    const __m256i dh1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(header + 32));
                    const __m256i dh2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(header + 64));
                    const __m256i dh3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(header + 96));
                    _mm512_store_ps(sb_d_buf[0], _mm512_cvtph_ps(dh0));
                    _mm512_store_ps(sb_d_buf[1], _mm512_cvtph_ps(dh1));
                    _mm512_store_ps(sb_d_buf[2], _mm512_cvtph_ps(dh2));
                    _mm512_store_ps(sb_d_buf[3], _mm512_cvtph_ps(dh3));
                    if constexpr (OrderedNaN)
                        cur_sb_safe = act_scales_safe && areSuperblockScalesSafeAVX512(dh0, dh1, dh2, dh3);
                }
                const int sub_end = std::min(last, cur_sb_end);
                const int sb_len = sub_end - kb;
                const uint8_t *const unit = row_base + geometry.blockOffset(0, kb);

                if (cur_sb_end < end)
                {
                    const char *const nh = reinterpret_cast<const char *>(row_base + geometry.headerOffset(0, cur_sb_end));
                    _mm_prefetch(nh, _MM_HINT_T0);
                    _mm_prefetch(nh + 64, _MM_HINT_T0);
                }
                else if (next_chunk_data != nullptr && bpr > 0)
                {
                    const char *const nh = reinterpret_cast<const char *>(next_chunk_data + geometry.headerOffset(0, 0));
                    _mm_prefetch(nh, _MM_HINT_T0);
                    _mm_prefetch(nh + 64, _MM_HINT_T0);
                }

                if constexpr (!OrderedNaN)
                {
                    run_sb_blocks.template operator()<true>(unit, kb, sb_len);
                }
                else if (__builtin_expect(cur_sb_safe && !acc_may_have_nan, 1))
                {
                    run_sb_blocks.template operator()<true>(unit, kb, sb_len);
                }
                else
                {
                    acc_may_have_nan = true;
                    run_sb_blocks.template operator()<false>(unit, kb, sb_len);
                }
                kb = sub_end;
            }

            if constexpr (Tree == Reduction::OrderedPartitions)
            {
                if (partition == 0)
                {
                    for (int z = 0; z < 4; ++z)
                        _mm512_store_ps(reduced_buf[z], _mm512_load_ps(acc_buf[z]));
                    reduced_may_have_nan = acc_may_have_nan;
                }
                else if (!OrderedNaN || __builtin_expect(!reduced_may_have_nan && !acc_may_have_nan, 1))
                {
                    for (int z = 0; z < 4; ++z)
                        _mm512_store_ps(reduced_buf[z], _mm512_add_ps(_mm512_load_ps(reduced_buf[z]), _mm512_load_ps(acc_buf[z])));
                }
                else
                {
                    reduced_may_have_nan = true;
                    for (int z = 0; z < 4; ++z)
                        _mm512_store_ps(reduced_buf[z], addOrderedAVX512(_mm512_load_ps(reduced_buf[z]), _mm512_load_ps(acc_buf[z])));
                }
            }
            else
            {
                for (int z = 0; z < 4; ++z)
                    _mm512_storeu_ps(output + z * 16, _mm512_load_ps(acc_buf[z]));
            }
        }

        if constexpr (Tree == Reduction::OrderedPartitions)
        {
            for (int z = 0; z < 4; ++z)
                _mm512_storeu_ps(output + z * 16, _mm512_load_ps(reduced_buf[z]));
        }
    }
#endif // __AVX512VBMI__ && __AVX512BITALG__

    /**
     * @brief Single-linear-pass AVX-512 M=1 kernel for one compact multi-scale codebook.
     *
     * Supports both `Reduction::Contiguous` and `Reduction::OrderedPartitions`, and both
     * `OrderedNaN = false` (`BackendNative`) and `OrderedNaN = true` (`GPUAlignedExpert`).
     */
    template <bool OrderedNaN, int Codebook, Reduction Tree, typename Packed>
    LLAMINAR_AVX512_COMPACT_EXACT
    inline void runCompactM1ChunkAVX512(
        const Packed &packed,
        const Q8_1Block *activation,
        float *output,
        int chunk,
        int begin,
        int end,
        bool accumulate,
        int partitions,
        int blocks_per_partition,
        const std::uint8_t *next_chunk_data = nullptr)
    {
        static_assert(Codebook == 9 || Codebook == 10 || Codebook == 11 || Codebook == 12 ||
                      Codebook == 13 || Codebook == 14 || Codebook == 15 || Codebook == 16 ||
                      Codebook == 17);
        if (chunk < 0 || chunk >= packed.N_padded / 64 ||
            begin < 0 || begin > end || end > packed.blocks_per_row)
            throw std::invalid_argument("Multi-scale AVX-512 M=1 tile is outside its admitted geometry");
        if constexpr (Tree == Reduction::OrderedPartitions)
            if (partitions <= 0 || blocks_per_partition <= 0 ||
                static_cast<int64_t>(partitions) * blocks_per_partition < end - begin ||
                static_cast<int64_t>(begin) + static_cast<int64_t>(partitions) * blocks_per_partition > INT32_MAX)
                throw std::invalid_argument("Multi-scale AVX-512 M=1 tile requires an exact bounded ordered K tree");

        constexpr auto encoding = CPUNativeQuantisedEncoding::CompactMultiScale;
        const auto geometry = preparedBlockGeometry(
            encoding, /*affine=*/false, Codebook, packed.blocks_per_row,
            static_cast<std::size_t>(packed.superblock_phase));
        const uint8_t *const row_base = packed.interleavedBase() + static_cast<std::size_t>(chunk) * geometry.rowBytes();
        const int bpr = packed.blocks_per_row;
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(geometry.block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(geometry.block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
        const int partition_count = (Tree == Reduction::OrderedPartitions) ? partitions : 1;

#if defined(__AVX512VBMI__) && defined(__AVX512BITALG__)
        if constexpr (Codebook == 12)
        {
            if (cpuSupportsAVX512VBMIBitalg())
            {
                const auto scan = scanCompactActivationRangeAVX512(activation, begin, end);
                if (!scan.has_neg128)
                {
                    if (use_t1)
                        runCompactM1IQ3XXSVBMIBitalgAVX512<OrderedNaN, Tree, true>(
                            row_base, geometry, bpr, activation, output, begin, end, accumulate,
                            partition_count, blocks_per_partition, next_chunk_data, pf_dist, pf_l1, scan.all_scales_safe);
                    else
                        runCompactM1IQ3XXSVBMIBitalgAVX512<OrderedNaN, Tree, false>(
                            row_base, geometry, bpr, activation, output, begin, end, accumulate,
                            partition_count, blocks_per_partition, next_chunk_data, pf_dist, pf_l1, scan.all_scales_safe);
                    return;
                }
            }
        }
        else if constexpr (Codebook == 13 || Codebook == 14 || Codebook == 15)
        {
            if (cpuSupportsAVX512VBMIBitalg())
            {
                const auto scan = scanCompactActivationRangeAVX512(activation, begin, end);
                if (!scan.has_neg128)
                {
                    if (use_t1)
                        runCompactM1IQ2BitalgAVX512<OrderedNaN, Codebook, Tree, true>(
                            row_base, geometry, bpr, activation, output, begin, end, accumulate,
                            partition_count, blocks_per_partition, next_chunk_data, pf_dist, pf_l1, scan.all_scales_safe);
                    else
                        runCompactM1IQ2BitalgAVX512<OrderedNaN, Codebook, Tree, false>(
                            row_base, geometry, bpr, activation, output, begin, end, accumulate,
                            partition_count, blocks_per_partition, next_chunk_data, pf_dist, pf_l1, scan.all_scales_safe);
                    return;
                }
            }
        }
#endif

        if (use_t1)
            runCompactM1ChunkBodyAVX512<OrderedNaN, Codebook, Tree, true>(
                row_base, geometry, bpr, activation, output, begin, end, accumulate,
                partition_count, blocks_per_partition, next_chunk_data, pf_dist, pf_l1);
        else
            runCompactM1ChunkBodyAVX512<OrderedNaN, Codebook, Tree, false>(
                row_base, geometry, bpr, activation, output, begin, end, accumulate,
                partition_count, blocks_per_partition, next_chunk_data, pf_dist, pf_l1);
    }

    /** @brief Runtime dispatcher from compact codebook id to its specialized AVX-512 M=1 kernel with next-chunk prefetch. */
    template <Reduction Tree, typename Packed>
    inline bool dispatchCompactM1AVX512WithPrefetch(
        const Packed &packed,
        const Q8_1Block *activation,
        float *output,
        int chunk,
        int begin,
        int end,
        bool accumulate,
        int partitions,
        int blocks_per_partition,
        const std::uint8_t *next_chunk_data)
    {
        if constexpr (Tree == Reduction::OrderedPartitions)
        {
            if (partitions == 1 || (blocks_per_partition == 1 && end > begin && partitions >= end - begin))
            {
                return dispatchCompactM1AVX512WithPrefetch<Reduction::Contiguous>(
                    packed, activation, output, chunk, begin, end, false, 1, 0, next_chunk_data);
            }
        }
        const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        auto run = [&]<int CB>() {
            if (ordered)
                runCompactM1ChunkAVX512<true, CB, Tree>(
                    packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition, next_chunk_data);
            else
                runCompactM1ChunkAVX512<false, CB, Tree>(
                    packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition, next_chunk_data);
        };
        switch (packed.codebook_id)
        {
        case 9:  run.template operator()<9>();  return true;
        case 10: run.template operator()<10>(); return true;
        case 11: run.template operator()<11>(); return true;
        case 12: run.template operator()<12>(); return true;
        case 13: run.template operator()<13>(); return true;
        case 14: run.template operator()<14>(); return true;
        case 15: run.template operator()<15>(); return true;
        case 16: run.template operator()<16>(); return true;
        case 17: run.template operator()<17>(); return true;
        default: return false;
        }
    }

    /** @brief Runtime dispatcher from compact codebook id to its specialized AVX-512 M=1 kernel. */
    template <Reduction Tree, typename Packed>
    inline bool dispatchCompactM1AVX512(
        const Packed &packed,
        const Q8_1Block *activation,
        float *output,
        int chunk,
        int begin,
        int end,
        bool accumulate,
        int partitions,
        int blocks_per_partition)
    {
        return dispatchCompactM1AVX512WithPrefetch<Tree>(
            packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition, nullptr);
    }

#undef LLAMINAR_AVX512_COMPACT_EXACT
} // namespace llaminar2::cpu::native_quantised::multi_scale::avx512_compact

#endif // __AVX512F__ && __AVX512BW__ && __AVX512VNNI__
