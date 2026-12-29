/**
 * @file CPUNativeQuantisedAVX512CompactKernels.h
 * @brief Single-linear-pass, superblock-hoisted, cache-adaptive prefetched AVX-512 VNNI
 *        M=1 decode kernels for all compact multi-scale codebooks (Q3_K, Q2_K, IQ3_S,
 *        IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_S, IQ1_M).
 *
 * Replaces the 4-pass column-outer generic `multi_scale::rowsProgram<Lanes=16, Rows=1>`
 * traversal on complete 64-column AVX-512 chunks with:
 * - Single linear K traversal (`kb` outer, `z = 0..3` inner) — 1x DRAM stream instead of 4x.
 * - Superblock-outer header hoisting (`sb_hdr[0..3]` loaded once per 8 blocks instead of 32x).
 * - Runtime cache-adaptive `decodePrefetchBlocksAVX512(block_stride)` superblock-crossing prefetches.
 * - Single per-block activation sum / quarter-sum / scale decode shared across all 64 columns.
 * - Fast AVX-512 bit-unpacking: `vpshufb + vptestmb + vpaddb{k}` for Q3_K (zero `vpmulld`),
 *   32-bit `vpgatherdd` on `iq3xxs_grid` for IQ3_XXS (2x fewer gathers, zero permutes),
 *   single-load payload words for IQ3_S/IQ2/IQ1, and 1-op `_mm512_mask_blend_ps` for IQ1_M deltas.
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

namespace llaminar2::cpu::native_quantised::multi_scale::avx512_compact
{
#if defined(__GNUC__) && !defined(__clang__)
#define LLAMINAR_AVX512_COMPACT_EXACT __attribute__((optimize("fp-contract=off", "no-associative-math")))
#else
#define LLAMINAR_AVX512_COMPACT_EXACT
#endif

    /**
     * @brief Decode one 4-value Q3_K group pair `(2*B, 2*B+1)` without `vpmulld`.
     *
     * Replicates byte `B` of each 32-bit lane of @p w2 via 1-cycle `vpshufb`, tests low
     * and high bit-nibbles via `vptestmb`, and adds `4` via masked `vpaddb`. Produces the
     * exact unsigned `[0..7]` bytes of `decodeLinear<9, G, 16>` (`Center = 4`).
     */
    template <int ByteIdx>
    [[gnu::always_inline]] inline void decodeQ3KGroupPairAVX512(
        __m512i w_low2,
        __m512i w2_high,
        __m512i mask03,
        __m512i v4,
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

        const __m512i rep_idx = _mm512_add_epi8(
            _mm512_set1_epi8(static_cast<char>(ByteIdx)),
            _mm512_set4_epi32(0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000));
        const __m512i rep = _mm512_shuffle_epi8(w2_high, rep_idx);
        const __mmask64 m_even = _mm512_test_epi8_mask(rep, _mm512_set1_epi32(0x08040201));
        const __mmask64 m_odd = _mm512_test_epi8_mask(rep, _mm512_set1_epi32(static_cast<int>(0x80402010u)));
        out_even = _mm512_mask_add_epi8(v_even, m_even, v_even, v4);
        out_odd = _mm512_mask_add_epi8(v_odd, m_odd, v_odd, v4);
    }

    /**
     * @brief Single-linear-pass AVX-512 M=1 kernel for one compact multi-scale codebook.
     *
     * Supports both `Reduction::Contiguous` and `Reduction::OrderedPartitions`, and both
     * `OrderedNaN = false` (`BackendNative`) and `OrderedNaN = true` (`GPUAlignedExpert`).
     */
    template <bool OrderedNaN, int Codebook, Reduction Tree, typename Packed>
    LLAMINAR_AVX512_COMPACT_EXACT
    __attribute__((noinline)) void runCompactM1ChunkAVX512(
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
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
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

        using Ops = SIMD<16>;
        using I = typename Ops::I;
        using F = typename Ops::F;
        using L = coded_metadata::Lanes<Ops>;

        constexpr auto encoding = CPUNativeQuantisedEncoding::CompactMultiScale;
        constexpr auto data_stride = static_cast<int>(preparedDataStride(encoding, Codebook));
        constexpr int center = (Codebook == 10) ? 0 : (Codebook == 9) ? 4 : 128;
        const auto geometry = preparedBlockGeometry(
            encoding, /*affine=*/false, Codebook, packed.blocks_per_row,
            static_cast<std::size_t>(packed.superblock_phase));
        const std::size_t block_stride = geometry.block_stride;
        const uint8_t *const row_base = packed.interleavedBase() + static_cast<std::size_t>(chunk) * geometry.rowBytes();
        const int pf_dist = avx512_cache_plan::decodePrefetchBlocksAVX512(block_stride);

        const int partition_count = (Tree == Reduction::OrderedPartitions) ? partitions : 1;

        // Hoist reusable decode constants outside the K loop.
        [[maybe_unused]] const __m512i mask03 = _mm512_set1_epi8(0x03);
        [[maybe_unused]] const __m512i v4 = _mm512_set1_epi8(4);
        [[maybe_unused]] const __m512i sign80 = _mm512_set1_epi8(static_cast<char>(-128));
        [[maybe_unused]] const __m512i mask_ff = _mm512_set1_epi32(0xFF);
        [[maybe_unused]] const __m512i rep_byte0 = _mm512_set4_epi32(
            0x0c0c0c0c, 0x08080808, 0x04040404, 0x00000000);
        [[maybe_unused]] const __m512i even_idx = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
        [[maybe_unused]] const __m512i odd_idx = _mm512_setr_epi32(
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);

        // Keep superblock headers in 64B-aligned L1d scratch while keeping acc[4] and
        // reduced[4] in ZMM registers across K-blocks and overlapping z=0..3 latency.
        int cur_sb_end = -1;
        alignas(64) int32_t sb_hdr_buf[4][16]{};
        __m512 reduced[4];
#pragma GCC unroll 4
        for (int z = 0; z < 4; ++z)
            reduced[z] = _mm512_setzero_ps();

        for (int partition = 0; partition < partition_count; ++partition)
        {
            const int first = (Tree == Reduction::OrderedPartitions)
                ? (begin + partition * blocks_per_partition) : begin;
            const int last = (Tree == Reduction::OrderedPartitions)
                ? std::min(first + blocks_per_partition, end) : end;

            __m512 acc[4];
#pragma GCC unroll 4
            for (int z = 0; z < 4; ++z)
            {
                if constexpr (Tree == Reduction::Contiguous)
                    acc[z] = accumulate ? _mm512_loadu_ps(output + z * 16) : _mm512_setzero_ps();
                else
                    acc[z] = _mm512_setzero_ps();
            }

            for (int kb = first; kb < last;)
            {
                if (kb >= cur_sb_end)
                {
                    cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                    const uint8_t *const header = row_base + geometry.headerOffset(0, kb);
#pragma GCC unroll 4
                    for (int z = 0; z < 4; ++z)
                    {
                        const I w = L::template superblockWords<static_cast<std::uint8_t>(Codebook)>(header, z * 16);
                        std::memcpy(sb_hdr_buf[z], &w, 64);
                    }
                }
                const int sub_end = std::min(last, cur_sb_end);
                const uint8_t *unit = row_base + geometry.blockOffset(0, kb);

                for (; kb < sub_end; ++kb, unit += block_stride)
                {
                    // Cache-adaptive superblock-crossing software prefetch for block (kb + pf_dist).
                    const int pf_kb = std::min(kb + pf_dist, end - 1);
                    const char *const pf = reinterpret_cast<const char *>(row_base + geometry.blockOffset(0, pf_kb));
                    for (std::size_t off = 0; off < block_stride; off += 64u)
                        _mm_prefetch(pf + off, _MM_HINT_T0);
                    if (kb + pf_dist == cur_sb_end && cur_sb_end < end)
                    {
                        const char *const nh = reinterpret_cast<const char *>(row_base + geometry.headerOffset(0, cur_sb_end));
                        _mm_prefetch(nh, _MM_HINT_T0);
                        _mm_prefetch(nh + 64, _MM_HINT_T0);
                    }

                    // Decode activation block ONCE and share across all 4 ZMMs (64 columns).
                    const Q8_1Block &a = activation[kb];
                    const float a_scale_s = nativeQuantisedFP16ScaleToFP32(a.d);
                    const __m512 act_scale = _mm512_set1_ps(a_scale_s);
                    __m512i a_word[8];
#pragma GCC unroll 8
                    for (int g = 0; g < 8; ++g)
                    {
                        int32_t w;
                        std::memcpy(&w, a.qs + g * 4, 4);
                        a_word[g] = _mm512_set1_epi32(w);
                    }

                    [[maybe_unused]] std::array<int, 4> qsums{};
                    [[maybe_unused]] int sum0 = 0;
                    [[maybe_unused]] int sum1 = 0;
                    if constexpr (Codebook == 17)
                    {
                        qsums = activationQuarterSums(a.qs);
                        sum0 = qsums[0] + qsums[1];
                        sum1 = qsums[2] + qsums[3];
                    }
                    else if constexpr (Codebook == 9 || Codebook == 10 || Codebook == 13 || Codebook == 14)
                    {
                        sum0 = activationHalfSum(a.qs);
                        sum1 = static_cast<int>(a.sum_qs) - sum0;
                    }
                    const int whole_sum = static_cast<int>(a.sum_qs);

                    // Helper for exact GPUAligned vs BackendNative FP32 block accumulation.
                    auto accum_block = [&](int z, __m512 contrib) noexcept {
                        acc[z] = OrderedNaN ? addOrderedAVX512(acc[z], contrib) : _mm512_add_ps(acc[z], contrib);
                    };

#pragma GCC unroll 4
                    for (int z = 0; z < 4; ++z)
                    {
                        const int col = z * 16;
                        const I sb_z = std::bit_cast<I>(_mm512_load_si512(sb_hdr_buf[z]));

                        if constexpr (Codebook == 9) // Q3_K (DualScale, Center=4)
                        {
                            const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                            const __m512i w1 = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                            const __m512i w2 = _mm512_loadu_si512(unit + 2 * 256 + col * 4);
                            __m512i d_lo = _mm512_setzero_si512();
                            __m512i d_hi = _mm512_setzero_si512();
                            __m512i g0, g1, g2, g3, g4, g5, g6, g7;
                            decodeQ3KGroupPairAVX512<0>(w0, w2, mask03, v4, g0, g1);
                            d_lo = _mm512_dpbusd_epi32(d_lo, g0, a_word[0]);
                            d_lo = _mm512_dpbusd_epi32(d_lo, g1, a_word[1]);
                            decodeQ3KGroupPairAVX512<1>(w0, w2, mask03, v4, g2, g3);
                            d_lo = _mm512_dpbusd_epi32(d_lo, g2, a_word[2]);
                            d_lo = _mm512_dpbusd_epi32(d_lo, g3, a_word[3]);
                            decodeQ3KGroupPairAVX512<2>(w1, w2, mask03, v4, g4, g5);
                            d_hi = _mm512_dpbusd_epi32(d_hi, g4, a_word[4]);
                            d_hi = _mm512_dpbusd_epi32(d_hi, g5, a_word[5]);
                            decodeQ3KGroupPairAVX512<3>(w1, w2, mask03, v4, g6, g7);
                            d_hi = _mm512_dpbusd_epi32(d_hi, g6, a_word[6]);
                            d_hi = _mm512_dpbusd_epi32(d_hi, g7, a_word[7]);

                            const I code = L::template code<9>(unit + data_stride, col);
                            const auto factors = coded_metadata::reconstruct<9, Ops>(code, sb_z);
                            const __m512 sc0 = std::bit_cast<__m512>(factors.primary);
                            const __m512 sc1 = std::bit_cast<__m512>(factors.secondary);
                            const __m512 dot0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(d_lo, _mm512_set1_epi32(4 * sum0)));
                            const __m512 dot1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(d_hi, _mm512_set1_epi32(4 * sum1)));
                            const __m512 contrib = _mm512_mul_ps(
                                act_scale, _mm512_add_ps(_mm512_mul_ps(sc0, dot0), _mm512_mul_ps(sc1, dot1)));
                            accum_block(z, contrib);
                        }
                        else if constexpr (Codebook == 10) // Q2_K (DualScale, Center=0, emin)
                        {
                            const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                            const __m512i w1 = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                            __m512i d_lo = _mm512_setzero_si512();
                            __m512i d_hi = _mm512_setzero_si512();
                            d_lo = _mm512_dpbusd_epi32(d_lo, _mm512_and_si512(w0, mask03), a_word[0]);
                            d_lo = _mm512_dpbusd_epi32(d_lo, _mm512_and_si512(_mm512_srli_epi32(w0, 2), mask03), a_word[1]);
                            d_lo = _mm512_dpbusd_epi32(d_lo, _mm512_and_si512(_mm512_srli_epi32(w0, 4), mask03), a_word[2]);
                            d_lo = _mm512_dpbusd_epi32(d_lo, _mm512_and_si512(_mm512_srli_epi32(w0, 6), mask03), a_word[3]);
                            d_hi = _mm512_dpbusd_epi32(d_hi, _mm512_and_si512(w1, mask03), a_word[4]);
                            d_hi = _mm512_dpbusd_epi32(d_hi, _mm512_and_si512(_mm512_srli_epi32(w1, 2), mask03), a_word[5]);
                            d_hi = _mm512_dpbusd_epi32(d_hi, _mm512_and_si512(_mm512_srli_epi32(w1, 4), mask03), a_word[6]);
                            d_hi = _mm512_dpbusd_epi32(d_hi, _mm512_and_si512(_mm512_srli_epi32(w1, 6), mask03), a_word[7]);

                            const I code = L::template code<10>(unit + data_stride, col);
                            const auto factors = coded_metadata::reconstruct<10, Ops>(code, sb_z);
                            const __m512 sc0 = std::bit_cast<__m512>(factors.primary);
                            const __m512 sc1 = std::bit_cast<__m512>(factors.secondary);
                            const __m512 em0 = std::bit_cast<__m512>(factors.emin_low);
                            const __m512 em1 = std::bit_cast<__m512>(factors.emin_high);
                            const __m512 t0 = _mm512_mul_ps(sc0, _mm512_cvtepi32_ps(d_lo));
                            const __m512 t1 = _mm512_mul_ps(sc1, _mm512_cvtepi32_ps(d_hi));
                            const __m512 c0 = _mm512_mul_ps(em0, _mm512_set1_ps(static_cast<float>(sum0)));
                            const __m512 c1 = _mm512_mul_ps(em1, _mm512_set1_ps(static_cast<float>(sum1)));
                            const __m512 contrib = _mm512_add_ps(
                                _mm512_mul_ps(act_scale, _mm512_add_ps(t0, t1)),
                                _mm512_mul_ps(act_scale, _mm512_add_ps(c0, c1)));
                            accum_block(z, contrib);
                        }
                        else if constexpr (Codebook == 11) // IQ3_S (SingleScale, Center=128, 1x payload load)
                        {
                            const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                            const __m512i w1 = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                            const __m512i w2 = _mm512_loadu_si512(unit + 2 * 256 + col * 4);
                            const __m512i w3 = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                reinterpret_cast<const __m128i *>(unit + 3 * 256 + col)));
                            const __m512i m256 = _mm512_set1_epi32(256);
                            const __m512i sbit_lo = _mm512_set1_epi32(0x08040201);
                            const __m512i sbit_hi = _mm512_set1_epi32(static_cast<int>(0x80402010u));
                            const __m512i zero = _mm512_setzero_si512();
                            __m512i d = zero;

                            auto iq3s_pair = [&]<int Pair>() noexcept {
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
                                const __m512i ssrc = (Pair == 3)
                                    ? w3
                                    : _mm512_srli_epi32(w2, 8 * (1 + Pair));
                                const __m512i srep = _mm512_shuffle_epi8(ssrc, rep_byte0);
                                const __m512i we = _mm512_xor_si512(
                                    _mm512_mask_sub_epi8(raw_e, _mm512_test_epi8_mask(srep, sbit_lo), zero, raw_e),
                                    sign80);
                                const __m512i wo = _mm512_xor_si512(
                                    _mm512_mask_sub_epi8(raw_o, _mm512_test_epi8_mask(srep, sbit_hi), zero, raw_o),
                                    sign80);
                                d = _mm512_dpbusd_epi32(d, we, a_word[ge]);
                                d = _mm512_dpbusd_epi32(d, wo, a_word[go]);
                            };
                            iq3s_pair.template operator()<0>();
                            iq3s_pair.template operator()<1>();
                            iq3s_pair.template operator()<2>();
                            iq3s_pair.template operator()<3>();

                            const I code = L::nibbles(unit + data_stride, col);
                            const __m512 sc0 = std::bit_cast<__m512>(iq3sSourceScale<Ops>(code, sb_z));
                            const __m512i dot = _mm512_sub_epi32(d, _mm512_set1_epi32(128 * whole_sum));
                            acc[z] = accumulateSingleScaleBlockAVX512(
                                acc[z], dot, sc0, a_scale_s,
                                OrderedNaN ? CPUProjectionNumericalPolicy::GPUAlignedExpert
                                           : CPUProjectionNumericalPolicy::BackendNative);
                        }
                        else if constexpr (Codebook == 12) // IQ3_XXS (SingleScale, Center=128, fast 32-bit vpgatherdd)
                        {
                            const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                            const __m512i w1 = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                            const __m512i w2_raw = _mm512_loadu_si512(unit + 2 * 256 + col * 4);
                            const I w2_i = L::restoreSignParity(std::bit_cast<I>(w2_raw));
                            const __m512i w2 = std::bit_cast<__m512i>(w2_i);
                            const __m512i sbit_lo = _mm512_set1_epi32(0x08040201);
                            const __m512i sbit_hi = _mm512_set1_epi32(static_cast<int>(0x80402010u));
                            const __m512i zero = _mm512_setzero_si512();
                            __m512i d = zero;

                            auto iq3xxs_q = [&]<int Q>() noexcept {
                                const __m512i wq = (Q < 2) ? w0 : w1;
                                constexpr int sh_e = 8 * ((2 * Q) % 4);
                                constexpr int sh_o = 8 * ((2 * Q + 1) % 4);
                                const __m512i idx_e = _mm512_and_si512(
                                    sh_e == 0 ? wq : _mm512_srli_epi32(wq, sh_e), mask_ff);
                                const __m512i idx_o = _mm512_and_si512(_mm512_srli_epi32(wq, sh_o), mask_ff);
                                // 32-bit vpgatherdd directly from uint32_t iq3xxs_grid[256] (2x fewer gathers, 0 permutes).
                                const __m512i raw_e = _mm512_i32gather_epi32(idx_e, iq3xxs_grid, 4);
                                const __m512i raw_o = _mm512_i32gather_epi32(idx_o, iq3xxs_grid, 4);
                                const __m512i srep = _mm512_shuffle_epi8(
                                    Q == 0 ? w2 : _mm512_srli_epi32(w2, Q * 8), rep_byte0);
                                const __m512i we = _mm512_xor_si512(
                                    _mm512_mask_sub_epi8(raw_e, _mm512_test_epi8_mask(srep, sbit_lo), zero, raw_e),
                                    sign80);
                                const __m512i wo = _mm512_xor_si512(
                                    _mm512_mask_sub_epi8(raw_o, _mm512_test_epi8_mask(srep, sbit_hi), zero, raw_o),
                                    sign80);
                                d = _mm512_dpbusd_epi32(d, we, a_word[2 * Q]);
                                d = _mm512_dpbusd_epi32(d, wo, a_word[2 * Q + 1]);
                            };
                            iq3xxs_q.template operator()<0>();
                            iq3xxs_q.template operator()<1>();
                            iq3xxs_q.template operator()<2>();
                            iq3xxs_q.template operator()<3>();

                            const I w2_ri = std::bit_cast<I>(w2_raw);
                            const I code = ((w2_ri >> 7) & 1) | ((w2_ri >> 14) & 2) |
                                           ((w2_ri >> 21) & 4) | ((w2_ri >> 28) & 8);
                            const auto factors = coded_metadata::reconstruct<12, Ops>(code, sb_z);
                            const __m512 sc0 = std::bit_cast<__m512>(factors.primary);
                            const __m512 dot = _mm512_cvtepi32_ps(_mm512_sub_epi32(d, _mm512_set1_epi32(128 * whole_sum)));
                            const __m512 contrib = _mm512_mul_ps(_mm512_mul_ps(act_scale, sc0), dot);
                            accum_block(z, contrib);
                        }
                        else // IQ2_S (13), IQ2_XS (14), IQ2_XXS (15), IQ1_S (16), IQ1_M (17)
                        {
                            const __m512i w0 = _mm512_loadu_si512(unit + 0 * 256 + col * 4);
                            __m512i w1_raw{};
                            if constexpr (Codebook == 16 || Codebook == 17)
                            {
                                w1_raw = _mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(unit + 1 * 256 + col * 2)));
                            }
                            else
                            {
                                w1_raw = _mm512_loadu_si512(unit + 1 * 256 + col * 4);
                            }
                            [[maybe_unused]] __m512i w2_raw{};
                            if constexpr (Codebook == 13 || Codebook == 14)
                            {
                                w2_raw = _mm512_cvtepu8_epi32(_mm_loadu_si128(
                                    reinterpret_cast<const __m128i *>(unit + 2 * 256 + col)));
                            }

                            const __m512i w1 = (Codebook == 14 || Codebook == 15)
                                ? std::bit_cast<__m512i>(L::restoreSignParity(std::bit_cast<I>(w1_raw)))
                                : w1_raw;
                            [[maybe_unused]] const __m512i w2 = (Codebook == 14)
                                ? std::bit_cast<__m512i>(L::restoreSignParity(std::bit_cast<I>(w2_raw)))
                                : w2_raw;

                            const uint64_t *const table =
                                (Codebook == 16 || Codebook == 17) ? iq1s_grid :
                                (Codebook == 13)                   ? iq2s_grid :
                                (Codebook == 15)                   ? iq2xxs_grid :
                                                                     iq2xs_grid;
                            const __m512i sbit_lo = _mm512_set1_epi32(0x08040201);
                            const __m512i sbit_hi = _mm512_set1_epi32(static_cast<int>(0x80402010u));
                            const __m512i zero = _mm512_setzero_si512();
                            __m512i d_lo = zero;
                            __m512i d_hi = zero;

                            auto grid_q = [&]<int Q>() noexcept {
                                __m512i idx = _mm512_and_si512(
                                    Q == 0 ? w0 : _mm512_srli_epi32(w0, Q * 8), mask_ff);
                                if constexpr (Codebook == 16)
                                {
                                    const __m512i hi3 = _mm512_and_si512(
                                        _mm512_srli_epi32(w1, 3 * Q), _mm512_set1_epi32(7));
                                    idx = _mm512_or_si512(idx, _mm512_slli_epi32(hi3, 8));
                                }
                                else if constexpr (Codebook == 17)
                                {
                                    const __m512i hi3 = _mm512_and_si512(
                                        _mm512_srli_epi32(w1, (Q / 2) * 8 + (Q % 2) * 4), _mm512_set1_epi32(7));
                                    idx = _mm512_or_si512(idx, _mm512_slli_epi32(hi3, 8));
                                }
                                else if constexpr (Codebook == 13)
                                {
                                    const __m512i hi2 = _mm512_and_si512(
                                        Q == 0 ? w1 : _mm512_srli_epi32(w1, Q * 2), _mm512_set1_epi32(3));
                                    idx = _mm512_or_si512(idx, _mm512_slli_epi32(hi2, 8));
                                }
                                else if constexpr (Codebook == 14)
                                {
                                    const __m512i hi1 = _mm512_and_si512(
                                        Q == 0 ? w1 : _mm512_srli_epi32(w1, Q), _mm512_set1_epi32(1));
                                    idx = _mm512_or_si512(idx, _mm512_slli_epi32(hi1, 8));
                                }

                                const __m512i g_first = _mm512_i32gather_epi64(
                                    _mm512_castsi512_si256(idx), table, 8);
                                const __m512i g_second = _mm512_i32gather_epi64(
                                    _mm512_extracti64x4_epi64(idx, 1), table, 8);
                                __m512i lo = _mm512_permutex2var_epi32(g_first, even_idx, g_second);
                                __m512i hi = _mm512_permutex2var_epi32(g_first, odd_idx, g_second);

                                if constexpr (Codebook == 13 || Codebook == 14 || Codebook == 15)
                                {
                                    constexpr int sb = (Codebook == 15) ? (4 + Q) : (5 + Q);
                                    const __m512i sw = (sb / 4 == 1) ? w1 : w2;
                                    constexpr int b = sb % 4;
                                    const __m512i srep = _mm512_shuffle_epi8(
                                        b == 0 ? sw : _mm512_srli_epi32(sw, b * 8), rep_byte0);
                                    lo = _mm512_mask_sub_epi8(lo, _mm512_test_epi8_mask(srep, sbit_lo), zero, lo);
                                    hi = _mm512_mask_sub_epi8(hi, _mm512_test_epi8_mask(srep, sbit_hi), zero, hi);
                                }
                                lo = _mm512_xor_si512(lo, sign80);
                                hi = _mm512_xor_si512(hi, sign80);

                                __m512i &dst_d = (Q < 2) ? d_lo : d_hi;
                                dst_d = _mm512_dpbusd_epi32(dst_d, lo, a_word[2 * Q]);
                                dst_d = _mm512_dpbusd_epi32(dst_d, hi, a_word[2 * Q + 1]);
                            };
                            grid_q.template operator()<0>();
                            grid_q.template operator()<1>();
                            grid_q.template operator()<2>();
                            grid_q.template operator()<3>();

                            if constexpr (Codebook == 15 || Codebook == 16) // SingleScale (IQ2_XXS, IQ1_S)
                            {
                                const I w1_ri = std::bit_cast<I>(w1_raw);
                                const I code = (Codebook == 16)
                                    ? ((w1_ri >> 12) & 15)
                                    : (((w1_ri >> 7) & 1) | ((w1_ri >> 14) & 2) |
                                       ((w1_ri >> 21) & 4) | ((w1_ri >> 28) & 8));
                                const auto factors = coded_metadata::reconstruct<static_cast<std::uint8_t>(Codebook), Ops>(
                                    code, sb_z);
                                const __m512 sc0 = std::bit_cast<__m512>(factors.primary);
                                const __m512i total_d = _mm512_sub_epi32(
                                    _mm512_add_epi32(d_lo, d_hi), _mm512_set1_epi32(128 * whole_sum));
                                __m512 contrib = _mm512_mul_ps(_mm512_mul_ps(act_scale, sc0), _mm512_cvtepi32_ps(total_d));
                                if constexpr (Codebook == 16)
                                {
                                    const __m512 sc1 = std::bit_cast<__m512>(factors.secondary);
                                    const __m512 corr = _mm512_mul_ps(
                                        _mm512_mul_ps(act_scale, sc1),
                                        _mm512_set1_ps(static_cast<float>(whole_sum)));
                                    contrib = _mm512_add_ps(contrib, corr);
                                }
                                accum_block(z, contrib);
                            }
                            else // DualScale (IQ2_S=13, IQ2_XS=14, IQ1_M=17)
                            {
                                __m512 sc0, sc1;
                                if constexpr (Codebook == 13)
                                {
                                    const I code = L::template code<13>(unit + data_stride, col);
                                    const F low_c = __builtin_convertvector(code & 15, F);
                                    const F high_c = __builtin_convertvector((code >> 4) & 15, F);
                                    const F base = L::half(sb_z);
                                    sc0 = std::bit_cast<__m512>((base * (low_c + 0.5f)) * 0.25f);
                                    sc1 = std::bit_cast<__m512>((base * (high_c + 0.5f)) * 0.25f);
                                }
                                else if constexpr (Codebook == 14)
                                {
                                    const I w1_ri = std::bit_cast<I>(w1_raw);
                                    const I w2_ri = std::bit_cast<I>(w2_raw);
                                    const I code = ((w1_ri >> 15) & 1) | ((w1_ri >> 22) & 2) |
                                                   ((w1_ri >> 29) & 4) | ((w2_ri >> 4) & 8) |
                                                   (w1_ri & 0xF0);
                                    const auto factors = coded_metadata::reconstruct<14, Ops>(code, sb_z);
                                    sc0 = std::bit_cast<__m512>(factors.primary);
                                    sc1 = std::bit_cast<__m512>(factors.secondary);
                                }
                                else // IQ1_M (17)
                                {
                                    const I code = L::template code<17>(unit + data_stride, col);
                                    const auto factors = coded_metadata::reconstruct<17, Ops>(code, sb_z);
                                    sc0 = std::bit_cast<__m512>(factors.primary);
                                    sc1 = std::bit_cast<__m512>(factors.secondary);
                                }

                                const __m512 dot0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(d_lo, _mm512_set1_epi32(128 * sum0)));
                                const __m512 dot1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(d_hi, _mm512_set1_epi32(128 * sum1)));
                                __m512 contrib = _mm512_mul_ps(
                                    act_scale, _mm512_add_ps(_mm512_mul_ps(sc0, dot0), _mm512_mul_ps(sc1, dot1)));
                                if constexpr (Codebook == 17)
                                {
                                    const __m512i sign_bit = _mm512_set1_epi32(static_cast<int>(0x80000000u));
                                    auto signed_q = [&](int qv, int bit) noexcept -> __m512 {
                                        const __m512i v = _mm512_castps_si512(_mm512_set1_ps(0.125f * static_cast<float>(qv)));
                                        return _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                                            v, _mm512_test_epi32_mask(w1, _mm512_set1_epi32(1 << bit)), v, sign_bit));
                                    };
                                    const __m512 c0 = _mm512_mul_ps(_mm512_add_ps(signed_q(qsums[0], 3), signed_q(qsums[1], 7)), sc0);
                                    const __m512 c1 = _mm512_mul_ps(_mm512_add_ps(signed_q(qsums[2], 11), signed_q(qsums[3], 15)), sc1);
                                    contrib = _mm512_add_ps(contrib, _mm512_mul_ps(act_scale, _mm512_add_ps(c0, c1)));
                                }
                                accum_block(z, contrib);
                            }
                        }
                    }
                }
            }

            if constexpr (Tree == Reduction::OrderedPartitions)
            {
                if (partition == 0)
                {
#pragma GCC unroll 4
                    for (int z = 0; z < 4; ++z)
                        reduced[z] = acc[z];
                }
                else
                {
#pragma GCC unroll 4
                    for (int z = 0; z < 4; ++z)
                        reduced[z] = addOrderedAVX512(reduced[z], acc[z]);
                }
            }
            else
            {
#pragma GCC unroll 4
                for (int z = 0; z < 4; ++z)
                    reduced[z] = acc[z];
            }
        }

#pragma GCC unroll 4
        for (int z = 0; z < 4; ++z)
            _mm512_storeu_ps(output + z * 16, reduced[z]);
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
        const bool ordered = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        auto run = [&]<int CB>() {
            if (ordered)
                runCompactM1ChunkAVX512<true, CB, Tree>(
                    packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition);
            else
                runCompactM1ChunkAVX512<false, CB, Tree>(
                    packed, activation, output, chunk, begin, end, accumulate, partitions, blocks_per_partition);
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

#undef LLAMINAR_AVX512_COMPACT_EXACT
} // namespace llaminar2::cpu::native_quantised::multi_scale::avx512_compact

#endif // __AVX512F__ && __AVX512BW__ && __AVX512VNNI__
