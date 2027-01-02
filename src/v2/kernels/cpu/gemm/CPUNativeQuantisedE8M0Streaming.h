/**
 * @file CPUNativeQuantisedE8M0Streaming.h
 * @brief Roofline-tuned single-thread E8M0 (MXFP4) streaming GEMM kernels for AVX-512 and AVX2.
 *
 * Implements single-pass DRAM streaming with spread-window T1 prefetch and 0-ULP K-tile
 * boundary folding for per-expert-threaded MoE prefill:
 * - AVX-512 (non-AMX, m >= 7): 8-block L1d-hot all-z decoded panel with pre-biased VNNI
 *   accumulators, balanced 3..6 row register tiling, hoisted activation row pointers/scales,
 *   zero inner-loop idiv, zero persistRounded fences, and spread next-window DRAM prefetch.
 * - AVX2 (true 16-YMM): U5_2wd (Center=12, 2 vpmaddwd/block) single-pass m=1 GEMV, zero-pack
 *   m=2..4 direct streaming, and pinned zero-spill 4x16 L1d panel for m >= 5.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "CPUNativeAVX2Gemv.h"
#include "CPUNativeQuantisedGemv.h"
#include "CPUNativeQuantisedPackedWeights.h"

namespace llaminar2::cpu::native_quantised::detail
{
    struct alignas(64) AlignedE8M0ChunkRow
    {
        float v[64];
    };

    inline bool isDirectE8M0MXFP4Supported(const CPUNativeQuantisedPackedWeights &packed) noexcept
    {
        return packed.hasInterleavedData() &&
               packed.usesNibbleLUT() &&
               !packed.is_asymmetric &&
               packed.scaleEncoding() == CPUNativeQuantisedScaleEncoding::E8M0 &&
               packed.codebook_id == kNativeQuantisedMXFP4Codebook &&
               packed.encoding != CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
               packed.encoding != CPUNativeQuantisedEncoding::NibbleLUTSourceScale;
    }

    inline const uint8_t *resolveE8M0StreamBlockPtr(
        const uint8_t *cbase,
        const uint8_t *nbase,
        int kb,
        int active_kb_end,
        int dist,
        size_t block_stride) noexcept
    {
        const int pk = kb + dist;
        if (pk < active_kb_end)
            return cbase + static_cast<size_t>(pk) * block_stride;
        if (nbase)
        {
            const int rem = pk - active_kb_end;
            if (rem < active_kb_end)
                return nbase + static_cast<size_t>(rem) * block_stride;
        }
        return nullptr;
    }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    inline void prefetchE8M0BlockQuarterT1AVX512(const uint8_t *p, int q) noexcept
    {
        if (!p)
            return;
        const char *const c = reinterpret_cast<const char *>(p) + static_cast<size_t>(q) * 256u;
        _mm_prefetch(c + 0, _MM_HINT_T1);
        _mm_prefetch(c + 64, _MM_HINT_T1);
        _mm_prefetch(c + 128, _MM_HINT_T1);
        _mm_prefetch(c + 192, _MM_HINT_T1);
        if (q == 3)
            _mm_prefetch(reinterpret_cast<const char *>(p) + 1024, _MM_HINT_T1);
    }

    // Exact 0-ULP accumulation inside optimize("fp-contract=off", "no-associative-math")
    // without persistRounded empty-asm scheduling fences (matches accumSingleScaleDotAMX).
    template <CPUProjectionNumericalPolicy Policy>
    [[gnu::always_inline]] inline __m512 accumE8M0ExactAVX512(
        __m512 acc, __m512i dot, __m512 sc, float a_scale) noexcept
    {
        const __m512 dot_f = _mm512_cvtepi32_ps(dot);
        const __m512 va = _mm512_set1_ps(a_scale);
        const __m512 comb = _mm512_mul_ps(va, sc);
        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            return addOrderedAVX512(acc, _mm512_mul_ps(comb, dot_f));
        else
            return _mm512_fmadd_ps(dot_f, comb, acc);
    }

    template <CPUProjectionNumericalPolicy Policy, bool UseKTiles, int MR>
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    inline void consumeSpreadPrefetchHalfAVX512(
        const uint8_t (*w_pan)[2][8][2][64],
        const float (*sc_pan)[2][2][16],
        int len,
        int zh,
        int kb0,
        int k_blocks,
        int active_kb_end,
        int bpt,
        int in_tile_init,
        const Q8_1Block *q8_input,
        const float *dr_buf,
        int r0,
        float (*fp_buf)[64],
        float (*tot_buf)[64],
        const uint8_t *pf_cbase,
        const uint8_t *pf_nbase,
        size_t block_stride,
        int pf_q) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const int col0 = zh * 32;
        const int col1 = col0 + 16;
        const __m512 vzero = _mm512_setzero_ps();

        const Q8_1Block *a_rows[MR];
        const float *dr_rows[MR];
#pragma GCC unroll 6
        for (int r = 0; r < MR; ++r)
        {
            const size_t row_off = static_cast<size_t>(r0 + r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb0);
            a_rows[r] = q8_input + row_off;
            dr_rows[r] = dr_buf + row_off;
        }

        const bool skip_init_load = UseKTiles ? (in_tile_init == 0) : (kb0 == 0);
        __m512 f0[MR];
        __m512 f1[MR];
#pragma GCC unroll 6
        for (int r = 0; r < MR; ++r)
        {
            f0[r] = skip_init_load ? vzero : _mm512_load_ps(fp_buf[r0 + r] + col0);
            f1[r] = skip_init_load ? vzero : _mm512_load_ps(fp_buf[r0 + r] + col1);
        }

        int in_tile = in_tile_init;
        for (int bi = 0; bi < len; ++bi)
        {
            if (pf_q >= 0)
            {
                prefetchE8M0BlockQuarterT1AVX512(
                    resolveE8M0StreamBlockPtr(pf_cbase, pf_nbase, kb0 + len + bi, active_kb_end, 0, block_stride),
                    pf_q);
            }

            __m512i d0[MR];
            __m512i d1[MR];
#pragma GCC unroll 6
            for (int r = 0; r < MR; ++r)
            {
                const __m512i nb = _mm512_set1_epi32(-128 * static_cast<int>(a_rows[r][bi].sum_qs));
                d0[r] = nb;
                d1[r] = nb;
            }

#pragma GCC unroll 8
            for (int g = 0; g < 8; ++g)
            {
                const __m512i w0 = _mm512_load_si512(w_pan[bi][zh][g][0]);
                const __m512i w1 = _mm512_load_si512(w_pan[bi][zh][g][1]);
                const int byte_off = g * 4;
#pragma GCC unroll 6
                for (int r = 0; r < MR; ++r)
                {
                    const __m512i av = _mm512_set1_epi32(nativeActivationWord(a_rows[r][bi], byte_off));
                    d0[r] = _mm512_dpbusd_epi32(d0[r], w0, av);
                    d1[r] = _mm512_dpbusd_epi32(d1[r], w1, av);
                }
            }

            const __m512 sc0 = _mm512_load_ps(sc_pan[bi][zh][0]);
            const __m512 sc1 = _mm512_load_ps(sc_pan[bi][zh][1]);
#pragma GCC unroll 6
            for (int r = 0; r < MR; ++r)
            {
                const float a_scale = dr_rows[r][bi];
                f0[r] = accumE8M0ExactAVX512<Policy>(f0[r], d0[r], sc0, a_scale);
                f1[r] = accumE8M0ExactAVX512<Policy>(f1[r], d1[r], sc1, a_scale);
            }

            if constexpr (UseKTiles)
            {
                ++in_tile;
                const int next_kb = kb0 + bi + 1;
                if (in_tile == bpt || next_kb == active_kb_end)
                {
                    const bool is_first_tile = (next_kb <= bpt);
#pragma GCC unroll 6
                    for (int r = 0; r < MR; ++r)
                    {
                        if (is_first_tile)
                        {
                            _mm512_store_ps(tot_buf[r0 + r] + col0, f0[r]);
                            _mm512_store_ps(tot_buf[r0 + r] + col1, f1[r]);
                        }
                        else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        {
                            _mm512_store_ps(tot_buf[r0 + r] + col0, addOrderedAVX512(_mm512_load_ps(tot_buf[r0 + r] + col0), f0[r]));
                            _mm512_store_ps(tot_buf[r0 + r] + col1, addOrderedAVX512(_mm512_load_ps(tot_buf[r0 + r] + col1), f1[r]));
                        }
                        else
                        {
                            _mm512_store_ps(tot_buf[r0 + r] + col0, _mm512_add_ps(_mm512_load_ps(tot_buf[r0 + r] + col0), f0[r]));
                            _mm512_store_ps(tot_buf[r0 + r] + col1, _mm512_add_ps(_mm512_load_ps(tot_buf[r0 + r] + col1), f1[r]));
                        }
                        f0[r] = vzero;
                        f1[r] = vzero;
                    }
                    in_tile = 0;
                }
            }
        }

        if (!UseKTiles || in_tile != 0)
        {
#pragma GCC unroll 6
            for (int r = 0; r < MR; ++r)
            {
                _mm512_store_ps(fp_buf[r0 + r] + col0, f0[r]);
                _mm512_store_ps(fp_buf[r0 + r] + col1, f1[r]);
            }
        }
    }

    template <CPUProjectionNumericalPolicy Policy, bool UseKTiles>
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    inline void runSpreadPrefetchE8M0AVX512Impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *q8_input,
        float *output,
        int m,
        int active_kb_end,
        int bpt,
        bool has_empty_tail) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        constexpr int kSDepth = 8;
        const int N = packed.N;
        const int k_blocks = packed.blocks_per_row;
        const int n_chunks = (N + 63) / 64;
        const uint8_t *const base_ptr = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t data_off = static_cast<size_t>(packed.data_stride);
        const __m512i decode_lut = build_decode_lut(packed.codebook_id);
        const __m512i mask_0F = _mm512_set1_epi8(0x0F);
        const __m512 vzero = _mm512_setzero_ps();

        // Precompute FP32 activation scales ONCE per expert (eliminates 2*n_chunks redundant FP16->FP32 conversions).
        thread_local std::vector<float> dr_vec;
        const size_t total_blocks = static_cast<size_t>(m) * static_cast<size_t>(k_blocks);
        if (dr_vec.size() < total_blocks)
            dr_vec.resize(total_blocks);
        for (size_t idx = 0; idx < total_blocks; ++idx)
            dr_vec[idx] = nativeQuantisedFP16ScaleToFP32(q8_input[idx].d);
        const float *const dr_buf = dr_vec.data();

        alignas(64) uint8_t w_pan[kSDepth][2][8][2][64];
        alignas(64) float sc_pan[kSDepth][2][2][16];
        thread_local std::vector<AlignedE8M0ChunkRow> fp_vec;
        thread_local std::vector<AlignedE8M0ChunkRow> tot_vec;
        if (fp_vec.size() < static_cast<size_t>(m))
            fp_vec.resize(static_cast<size_t>(m));
        if constexpr (UseKTiles)
        {
            if (tot_vec.size() < static_cast<size_t>(m))
                tot_vec.resize(static_cast<size_t>(m));
        }
        float (*const fp_buf)[64] = reinterpret_cast<float (*)[64]>(fp_vec.data());
        float (*const tot_buf)[64] = UseKTiles ? reinterpret_cast<float (*)[64]>(tot_vec.data()) : nullptr;

        if (n_chunks > 0)
        {
            const uint8_t *const c0 = base_ptr + packed.blockOffset(0, 0);
            const int prime_len = std::min(kSDepth, active_kb_end);
            for (int bi = 0; bi < prime_len; ++bi)
            {
                const uint8_t *const p = c0 + static_cast<size_t>(bi) * block_stride;
                for (int q = 0; q < 4; ++q)
                    prefetchE8M0BlockQuarterT1AVX512(p, q);
            }
        }

        for (int ch = 0; ch < n_chunks; ++ch)
        {
            const int n_start = ch * 64;
            const int cols = std::min(64, N - n_start);
            const uint8_t *const cbase = base_ptr + packed.blockOffset(ch, 0);
            const uint8_t *const nbase = (ch + 1 < n_chunks) ? (base_ptr + packed.blockOffset(ch + 1, 0)) : nullptr;

            int in_tile_win = 0;
            for (int kb0 = 0; kb0 < active_kb_end; kb0 += kSDepth)
            {
                const int len = std::min(kSDepth, active_kb_end - kb0);
                for (int bi = 0; bi < len; ++bi)
                {
                    const uint8_t *const u = cbase + static_cast<size_t>(kb0 + bi) * block_stride;
#pragma GCC unroll 4
                    for (int g = 0; g < 4; ++g)
                    {
                        const uint8_t *const gp = u + static_cast<size_t>(g) * 256u;
#pragma GCC unroll 2
                        for (int zh = 0; zh < 2; ++zh)
                        {
#pragma GCC unroll 2
                            for (int zl = 0; zl < 2; ++zl)
                            {
                                const __m512i raw = _mm512_loadu_si512(gp + static_cast<size_t>(zh * 2 + zl) * 64u);
                                _mm512_store_si512(
                                    w_pan[bi][zh][g][zl],
                                    decode_low_nibbles_avx512_static<NibbleDecodeKind::LUT>(raw, decode_lut, mask_0F));
                                _mm512_store_si512(
                                    w_pan[bi][zh][g + 4][zl],
                                    decode_high_nibbles_avx512_static<NibbleDecodeKind::LUT>(raw, decode_lut, mask_0F));
                            }
                        }
                    }
                    const uint8_t *const meta = u + data_off;
#pragma GCC unroll 2
                    for (int zh = 0; zh < 2; ++zh)
                    {
#pragma GCC unroll 2
                        for (int zl = 0; zl < 2; ++zl)
                            _mm512_store_ps(sc_pan[bi][zh][zl], loadUniformNibbleScale512<true>(meta, zh * 2 + zl));
                    }
                }

                int pf_q = 0;
                for (int zh = 0; zh < 2; ++zh)
                {
                    for (int r0 = 0; r0 < m;)
                    {
                        const int rem = m - r0;
                        int mr = 6;
                        if (rem >= 11 || rem == 6)      mr = 6;
                        else if (rem == 10 || rem == 9) mr = 5;
                        else if (rem == 8 || rem == 7)  mr = 4;
                        else                            mr = rem;

                        const int cur_pf_q = (pf_q < 4) ? pf_q++ : -1;
                        switch (mr)
                        {
                        case 6:
                            consumeSpreadPrefetchHalfAVX512<Policy, UseKTiles, 6>(
                                w_pan, sc_pan, len, zh, kb0, k_blocks, active_kb_end, bpt, in_tile_win,
                                q8_input, dr_buf, r0, fp_buf, tot_buf, cbase, nbase, block_stride, cur_pf_q);
                            break;
                        case 5:
                            consumeSpreadPrefetchHalfAVX512<Policy, UseKTiles, 5>(
                                w_pan, sc_pan, len, zh, kb0, k_blocks, active_kb_end, bpt, in_tile_win,
                                q8_input, dr_buf, r0, fp_buf, tot_buf, cbase, nbase, block_stride, cur_pf_q);
                            break;
                        case 4:
                            consumeSpreadPrefetchHalfAVX512<Policy, UseKTiles, 4>(
                                w_pan, sc_pan, len, zh, kb0, k_blocks, active_kb_end, bpt, in_tile_win,
                                q8_input, dr_buf, r0, fp_buf, tot_buf, cbase, nbase, block_stride, cur_pf_q);
                            break;
                        case 3:
                            consumeSpreadPrefetchHalfAVX512<Policy, UseKTiles, 3>(
                                w_pan, sc_pan, len, zh, kb0, k_blocks, active_kb_end, bpt, in_tile_win,
                                q8_input, dr_buf, r0, fp_buf, tot_buf, cbase, nbase, block_stride, cur_pf_q);
                            break;
                        case 2:
                            consumeSpreadPrefetchHalfAVX512<Policy, UseKTiles, 2>(
                                w_pan, sc_pan, len, zh, kb0, k_blocks, active_kb_end, bpt, in_tile_win,
                                q8_input, dr_buf, r0, fp_buf, tot_buf, cbase, nbase, block_stride, cur_pf_q);
                            break;
                        default:
                            consumeSpreadPrefetchHalfAVX512<Policy, UseKTiles, 1>(
                                w_pan, sc_pan, len, zh, kb0, k_blocks, active_kb_end, bpt, in_tile_win,
                                q8_input, dr_buf, r0, fp_buf, tot_buf, cbase, nbase, block_stride, cur_pf_q);
                            break;
                        }
                        r0 += mr;
                    }
                }
                if constexpr (UseKTiles)
                    in_tile_win = (in_tile_win + len) % bpt;
            }

            float (*const src)[64] = UseKTiles ? tot_buf : fp_buf;
            for (int r = 0; r < m; ++r)
            {
                __m512 r0 = _mm512_load_ps(src[r] + 0);
                __m512 r1 = _mm512_load_ps(src[r] + 16);
                __m512 r2 = _mm512_load_ps(src[r] + 32);
                __m512 r3 = _mm512_load_ps(src[r] + 48);
                if constexpr (UseKTiles && Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    if (has_empty_tail)
                    {
                        r0 = addOrderedAVX512(r0, vzero);
                        r1 = addOrderedAVX512(r1, vzero);
                        r2 = addOrderedAVX512(r2, vzero);
                        r3 = addOrderedAVX512(r3, vzero);
                    }
                }
                float *const dst_row = output + static_cast<size_t>(r) * static_cast<size_t>(N) + n_start;
                if (cols == 64)
                {
                    _mm512_storeu_ps(dst_row + 0, r0);
                    _mm512_storeu_ps(dst_row + 16, r1);
                    _mm512_storeu_ps(dst_row + 32, r2);
                    _mm512_storeu_ps(dst_row + 48, r3);
                }
                else
                {
                    alignas(64) float tmp[64];
                    _mm512_store_ps(tmp + 0, r0);
                    _mm512_store_ps(tmp + 16, r1);
                    _mm512_store_ps(tmp + 32, r2);
                    _mm512_store_ps(tmp + 48, r3);
                    std::memcpy(dst_row, tmp, static_cast<size_t>(cols) * sizeof(float));
                }
            }
        }
    }

    inline void runSpreadPrefetchE8M0AVX512(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *q8_input,
        float *output,
        int m,
        int k_tiles,
        int bpt) noexcept
    {
        const int k_blocks = packed.blocks_per_row;
        const bool use_kt = (k_tiles > 1);
        const int eff_bpt = use_kt ? std::max(1, bpt) : k_blocks;
        const int active_kb_end = use_kt ? std::min(k_blocks, k_tiles * eff_bpt) : k_blocks;
        if (active_kb_end <= 0)
        {
            std::memset(output, 0, static_cast<size_t>(m) * static_cast<size_t>(packed.N) * sizeof(float));
            return;
        }
        const int active_tiles = use_kt ? ((active_kb_end + eff_bpt - 1) / eff_bpt) : 1;
        const bool has_empty_tail = use_kt && (active_tiles < k_tiles);
        const bool gpu_aligned = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);

        if (gpu_aligned)
        {
            if (use_kt) runSpreadPrefetchE8M0AVX512Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert, true>(packed, q8_input, output, m, active_kb_end, eff_bpt, has_empty_tail);
            else        runSpreadPrefetchE8M0AVX512Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert, false>(packed, q8_input, output, m, active_kb_end, eff_bpt, has_empty_tail);
        }
        else
        {
            if (use_kt) runSpreadPrefetchE8M0AVX512Impl<CPUProjectionNumericalPolicy::BackendNative, true>(packed, q8_input, output, m, active_kb_end, eff_bpt, has_empty_tail);
            else        runSpreadPrefetchE8M0AVX512Impl<CPUProjectionNumericalPolicy::BackendNative, false>(packed, q8_input, output, m, active_kb_end, eff_bpt, has_empty_tail);
        }
    }
#endif // __AVX512F__ && __AVX512VNNI__ && __AVX512BW__

#if defined(__AVX2__)
    inline __m256 loadE8M0ScaleAVX2(const uint8_t *meta, int col) noexcept
    {
        const __m128i e = _mm_loadu_si64(meta + col);
        const __m128i biased = _mm_subs_epu8(e, _mm_set1_epi8(1));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(biased), 23));
    }

    // Exact 0-ULP accumulation inside optimize("fp-contract=off", "no-associative-math")
    // without persistRounded empty-asm scheduling fences.
    template <CPUProjectionNumericalPolicy Policy>
    [[gnu::always_inline]] inline __m256 accumE8M0ExactAVX2(
        __m256 acc, __m256i dot, __m256 sc, float a_scale) noexcept
    {
        const __m256 dot_f = _mm256_cvtepi32_ps(dot);
        const __m256 va = _mm256_set1_ps(a_scale);
        const __m256 comb = _mm256_mul_ps(va, sc);
        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            return addOrderedAVX2(acc, _mm256_mul_ps(comb, dot_f));
        else
            return _mm256_fmadd_ps(dot_f, comb, acc);
    }

    inline void prefetchE8M0BlockT1AVX2(const uint8_t *p) noexcept
    {
        if (!p)
            return;
        const char *const c = reinterpret_cast<const char *>(p);
#pragma GCC unroll 17
        for (int off = 0; off < 1088; off += 64)
            _mm_prefetch(c + off, _MM_HINT_T1);
    }

    inline void prefetchE8M0BlockQuarterT1AVX2(const uint8_t *p, int q) noexcept
    {
        if (!p)
            return;
        const char *const c = reinterpret_cast<const char *>(p) + static_cast<size_t>(q) * 256u;
        _mm_prefetch(c + 0, _MM_HINT_T1);
        _mm_prefetch(c + 64, _MM_HINT_T1);
        _mm_prefetch(c + 128, _MM_HINT_T1);
        _mm_prefetch(c + 192, _MM_HINT_T1);
        if (q == 3)
            _mm_prefetch(reinterpret_cast<const char *>(p) + 1024, _MM_HINT_T1);
    }

    template <int R>
    inline void pinAVX2Pairs(__m256i (&s0)[R], __m256i (&s1)[R]) noexcept
    {
#if defined(__GNUC__) || defined(__clang__)
        if constexpr (R == 4)
            asm volatile("" : "+x"(s0[0]), "+x"(s1[0]), "+x"(s0[1]), "+x"(s1[1]),
                              "+x"(s0[2]), "+x"(s1[2]), "+x"(s0[3]), "+x"(s1[3]));
        else if constexpr (R == 3)
            asm volatile("" : "+x"(s0[0]), "+x"(s1[0]), "+x"(s0[1]), "+x"(s1[1]),
                              "+x"(s0[2]), "+x"(s1[2]));
        else if constexpr (R == 2)
            asm volatile("" : "+x"(s0[0]), "+x"(s1[0]), "+x"(s0[1]), "+x"(s1[1]));
        else
            asm volatile("" : "+x"(s0[0]), "+x"(s1[0]));
#endif
    }

    template <CPUProjectionNumericalPolicy Policy, bool UseKTiles>
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    inline void runSingleRowE8M0U5AVX2Impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *a_q8,
        float *output,
        int active_kb_end,
        int bpt,
        bool has_empty_tail) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const int N = packed.N;
        const int n_chunks = (N + 63) / 64;
        const uint8_t *const base_ptr = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t data_off = static_cast<size_t>(packed.data_stride);
        const __m256i lut = build_decode_lut_avx2_for_codebook(kNativeQuantisedMXFP4Codebook);
        const __m256i mask_0F = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256 vzero = _mm256_setzero_ps();

        for (int ch = 0; ch < n_chunks; ++ch)
        {
            const int n_start = ch * 64;
            const int cols = std::min(64, N - n_start);
            const uint8_t *const cbase = base_ptr + packed.blockOffset(ch, 0);
            const uint8_t *const nbase = (ch + 1 < n_chunks) ? (base_ptr + packed.blockOffset(ch + 1, 0)) : nullptr;

            alignas(32) float fp_buf[8][8];
            alignas(32) float tot_buf[8][8];
            bool tot_init = false;
            int in_tile = 0;

            for (int kb = 0; kb < active_kb_end; ++kb)
            {
                const uint8_t *const u = cbase + static_cast<size_t>(kb) * block_stride;
                prefetchE8M0BlockT1AVX2(resolveE8M0StreamBlockPtr(cbase, nbase, kb, active_kb_end, 6, block_stride));

                const bool first_in_tile = UseKTiles ? (in_tile == 0) : (kb == 0);
                const bool fold_now = UseKTiles && (in_tile + 1 == bpt || kb + 1 == active_kb_end);
                const Q8_1Block &ab = a_q8[kb];
                const __m256i bias = _mm256_set1_epi32(-12 * static_cast<int>(ab.sum_qs));
                const float a_scale = nativeQuantisedFP16ScaleToFP32(ab.d);
                const uint8_t *const meta = u + data_off;

                for (int half = 0; half < 2; ++half)
                {
                    __m256i lo0, lo1, lo2, lo3;
                    __m256i hi0, hi1, hi2, hi3;
                    {
                        const uint8_t *const gp = u + static_cast<size_t>(half) * 128u;
                        const __m256i alo = _mm256_set1_epi32(nativeActivationWord(ab, 0));
                        const __m256i ahi = _mm256_set1_epi32(nativeActivationWord(ab, 16));
                        auto init_lane = [&](const uint8_t *p, __m256i &al, __m256i &ah) __attribute__((always_inline)) {
                            const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
                            al = _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(r, mask_0F)), alo);
                            ah = _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r, 4), mask_0F)), ahi);
                        };
                        init_lane(gp + 0, lo0, hi0);
                        init_lane(gp + 32, lo1, hi1);
                        init_lane(gp + 64, lo2, hi2);
                        init_lane(gp + 96, lo3, hi3);
                    }
#pragma GCC unroll 3
                    for (int g = 1; g < 4; ++g)
                    {
                        const uint8_t *const gp = u + static_cast<size_t>(g) * 256u + static_cast<size_t>(half) * 128u;
                        const __m256i alo = _mm256_set1_epi32(nativeActivationWord(ab, g * 4));
                        const __m256i ahi = _mm256_set1_epi32(nativeActivationWord(ab, g * 4 + 16));
                        auto step_lane = [&](const uint8_t *p, __m256i &al, __m256i &ah) __attribute__((always_inline)) {
                            const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
                            al = _mm256_add_epi16(al, _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(r, mask_0F)), alo));
                            ah = _mm256_add_epi16(ah, _mm256_maddubs_epi16(_mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r, 4), mask_0F)), ahi));
                        };
                        step_lane(gp + 0, lo0, hi0);
                        step_lane(gp + 32, lo1, hi1);
                        step_lane(gp + 64, lo2, hi2);
                        step_lane(gp + 96, lo3, hi3);
                    }

                    const int b = half * 4;
                    auto finish_lane = [&](int idx, __m256i l, __m256i h) __attribute__((always_inline)) {
                        const __m256i dot = _mm256_add_epi32(
                            _mm256_add_epi32(_mm256_madd_epi16(l, ones16), _mm256_madd_epi16(h, ones16)),
                            bias);
                        const __m256 prev = first_in_tile ? vzero : _mm256_load_ps(fp_buf[idx]);
                        const __m256 v = accumE8M0ExactAVX2<Policy>(prev, dot, loadE8M0ScaleAVX2(meta, idx * 8), a_scale);
                        if constexpr (UseKTiles)
                        {
                            if (fold_now)
                            {
                                if (!tot_init)
                                    _mm256_store_ps(tot_buf[idx], v);
                                else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                    _mm256_store_ps(tot_buf[idx], addOrderedAVX2(_mm256_load_ps(tot_buf[idx]), v));
                                else
                                    _mm256_store_ps(tot_buf[idx], _mm256_add_ps(_mm256_load_ps(tot_buf[idx]), v));
                                return;
                            }
                        }
                        _mm256_store_ps(fp_buf[idx], v);
                    };
                    finish_lane(b + 0, lo0, hi0);
                    finish_lane(b + 1, lo1, hi1);
                    finish_lane(b + 2, lo2, hi2);
                    finish_lane(b + 3, lo3, hi3);
                }

                if constexpr (UseKTiles)
                {
                    if (fold_now)
                    {
                        tot_init = true;
                        in_tile = 0;
                    }
                    else
                    {
                        ++in_tile;
                    }
                }
            }

            float (*const src)[8] = UseKTiles ? tot_buf : fp_buf;
            alignas(32) float tmp[64];
            float *const dst_ptr = (cols == 64) ? (output + n_start) : tmp;
#pragma GCC unroll 8
            for (int s = 0; s < 8; ++s)
            {
                __m256 v = _mm256_load_ps(src[s]);
                if constexpr (UseKTiles && Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                {
                    if (has_empty_tail)
                        v = addOrderedAVX2(v, vzero);
                }
                _mm256_storeu_ps(dst_ptr + s * 8, v);
            }
            if (cols < 64)
                std::memcpy(output + n_start, tmp, static_cast<size_t>(cols) * sizeof(float));
        }
    }

    inline void runSingleRowE8M0U5AVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *a_q8,
        float *output,
        int k_tiles,
        int bpt) noexcept
    {
        const int k_blocks = packed.blocks_per_row;
        const bool use_kt = (k_tiles > 1);
        const int eff_bpt = use_kt ? std::max(1, bpt) : k_blocks;
        const int active_kb_end = use_kt ? std::min(k_blocks, k_tiles * eff_bpt) : k_blocks;
        if (active_kb_end <= 0)
        {
            std::memset(output, 0, static_cast<size_t>(packed.N) * sizeof(float));
            return;
        }
        const int active_tiles = use_kt ? ((active_kb_end + eff_bpt - 1) / eff_bpt) : 1;
        const bool has_empty_tail = use_kt && (active_tiles < k_tiles);
        const bool gpu_aligned = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        if (gpu_aligned)
        {
            if (use_kt) runSingleRowE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert, true>(packed, a_q8, output, active_kb_end, eff_bpt, has_empty_tail);
            else        runSingleRowE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert, false>(packed, a_q8, output, active_kb_end, eff_bpt, has_empty_tail);
        }
        else
        {
            if (use_kt) runSingleRowE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::BackendNative, true>(packed, a_q8, output, active_kb_end, eff_bpt, has_empty_tail);
            else        runSingleRowE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::BackendNative, false>(packed, a_q8, output, active_kb_end, eff_bpt, has_empty_tail);
        }
    }

    template <CPUProjectionNumericalPolicy Policy, bool UseKTiles, int R>
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    inline void runSmallBatchE8M0U5AVX2Impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *q8_input,
        float *output,
        int active_kb_end,
        int bpt,
        bool has_empty_tail) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        static_assert(R >= 2 && R <= 4);
        const int N = packed.N;
        const int k_blocks = packed.blocks_per_row;
        const int n_chunks = (N + 63) / 64;
        const uint8_t *const base_ptr = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t data_off = static_cast<size_t>(packed.data_stride);
        const __m256i lut = build_decode_lut_avx2_for_codebook(kNativeQuantisedMXFP4Codebook);
        const __m256i mask_0F = _mm256_set1_epi8(0x0F);
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256 vzero = _mm256_setzero_ps();

        const Q8_1Block *a_rows[R];
#pragma GCC unroll 4
        for (int r = 0; r < R; ++r)
            a_rows[r] = q8_input + static_cast<size_t>(r) * static_cast<size_t>(k_blocks);

        for (int ch = 0; ch < n_chunks; ++ch)
        {
            const int n_start = ch * 64;
            const int cols = std::min(64, N - n_start);
            const uint8_t *const cbase = base_ptr + packed.blockOffset(ch, 0);
            const uint8_t *const nbase = (ch + 1 < n_chunks) ? (base_ptr + packed.blockOffset(ch + 1, 0)) : nullptr;

            alignas(32) float fp_buf[R][8][8];
            alignas(32) float tot_buf[UseKTiles ? R : 1][8][8];
            bool tot_init = false;
            int in_tile = 0;

            for (int kb = 0; kb < active_kb_end; ++kb)
            {
                const uint8_t *const u = cbase + static_cast<size_t>(kb) * block_stride;
                prefetchE8M0BlockT1AVX2(resolveE8M0StreamBlockPtr(cbase, nbase, kb, active_kb_end, 6, block_stride));
                const uint8_t *const meta = u + data_off;
                const bool first_in_tile = UseKTiles ? (in_tile == 0) : (kb == 0);
                const bool fold_now = UseKTiles && (in_tile + 1 == bpt || kb + 1 == active_kb_end);

                float a_sc[R];
                int32_t a_bias[R];
#pragma GCC unroll 4
                for (int r = 0; r < R; ++r)
                {
                    a_sc[r] = nativeQuantisedFP16ScaleToFP32(a_rows[r][kb].d);
                    a_bias[r] = -12 * static_cast<int>(a_rows[r][kb].sum_qs);
                }

                for (int z = 0; z < 4; ++z)
                {
                    __m256i s0[R];
                    __m256i s1[R];
                    alignas(32) int32_t dlo0[R][8];
                    alignas(32) int32_t dlo1[R][8];

                    {
                        const uint8_t *const gp = u + static_cast<size_t>(z) * 64u;
                        const __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + 0)), mask_0F));
                        const __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + 32)), mask_0F));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a_rows[r][kb], 0));
                            s0[r] = _mm256_maddubs_epi16(w0, va);
                            s1[r] = _mm256_maddubs_epi16(w1, va);
                        }
                        pinAVX2Pairs<R>(s0, s1);
                    }
#pragma GCC unroll 3
                    for (int g = 1; g < 4; ++g)
                    {
                        const uint8_t *const gp = u + static_cast<size_t>(g) * 256u + static_cast<size_t>(z) * 64u;
                        const __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + 0)), mask_0F));
                        const __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + 32)), mask_0F));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a_rows[r][kb], g * 4));
                            s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                            s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                        }
                        pinAVX2Pairs<R>(s0, s1);
                    }
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dlo0[r]), _mm256_madd_epi16(s0[r], ones16));
                        _mm256_store_si256(reinterpret_cast<__m256i *>(dlo1[r]), _mm256_madd_epi16(s1[r], ones16));
                    }

                    {
                        const uint8_t *const gp = u + static_cast<size_t>(z) * 64u;
                        const __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + 0)), 4), mask_0F));
                        const __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + 32)), 4), mask_0F));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a_rows[r][kb], 16));
                            s0[r] = _mm256_maddubs_epi16(w0, va);
                            s1[r] = _mm256_maddubs_epi16(w1, va);
                        }
                        pinAVX2Pairs<R>(s0, s1);
                    }
#pragma GCC unroll 3
                    for (int g = 1; g < 4; ++g)
                    {
                        const uint8_t *const gp = u + static_cast<size_t>(g) * 256u + static_cast<size_t>(z) * 64u;
                        const __m256i w0 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + 0)), 4), mask_0F));
                        const __m256i w1 = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + 32)), 4), mask_0F));
#pragma GCC unroll 4
                        for (int r = 0; r < R; ++r)
                        {
                            const __m256i va = _mm256_set1_epi32(nativeActivationWord(a_rows[r][kb], g * 4 + 16));
                            s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                            s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                        }
                        pinAVX2Pairs<R>(s0, s1);
                    }

                    const __m256 sc0 = loadE8M0ScaleAVX2(meta, z * 16 + 0);
                    const __m256 sc1 = loadE8M0ScaleAVX2(meta, z * 16 + 8);
#pragma GCC unroll 4
                    for (int r = 0; r < R; ++r)
                    {
                        const __m256i bias = _mm256_set1_epi32(a_bias[r]);
                        const __m256i dot0 = _mm256_add_epi32(
                            _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dlo0[r])), _mm256_madd_epi16(s0[r], ones16)),
                            bias);
                        const __m256i dot1 = _mm256_add_epi32(
                            _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dlo1[r])), _mm256_madd_epi16(s1[r], ones16)),
                            bias);
                        const __m256 p0 = first_in_tile ? vzero : _mm256_load_ps(fp_buf[r][z * 2 + 0]);
                        const __m256 p1 = first_in_tile ? vzero : _mm256_load_ps(fp_buf[r][z * 2 + 1]);
                        const __m256 f0 = accumE8M0ExactAVX2<Policy>(p0, dot0, sc0, a_sc[r]);
                        const __m256 f1 = accumE8M0ExactAVX2<Policy>(p1, dot1, sc1, a_sc[r]);
                        if constexpr (UseKTiles)
                        {
                            if (fold_now)
                            {
                                if (!tot_init)
                                {
                                    _mm256_store_ps(tot_buf[r][z * 2 + 0], f0);
                                    _mm256_store_ps(tot_buf[r][z * 2 + 1], f1);
                                }
                                else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                {
                                    _mm256_store_ps(tot_buf[r][z * 2 + 0], addOrderedAVX2(_mm256_load_ps(tot_buf[r][z * 2 + 0]), f0));
                                    _mm256_store_ps(tot_buf[r][z * 2 + 1], addOrderedAVX2(_mm256_load_ps(tot_buf[r][z * 2 + 1]), f1));
                                }
                                else
                                {
                                    _mm256_store_ps(tot_buf[r][z * 2 + 0], _mm256_add_ps(_mm256_load_ps(tot_buf[r][z * 2 + 0]), f0));
                                    _mm256_store_ps(tot_buf[r][z * 2 + 1], _mm256_add_ps(_mm256_load_ps(tot_buf[r][z * 2 + 1]), f1));
                                }
                                continue;
                            }
                        }
                        _mm256_store_ps(fp_buf[r][z * 2 + 0], f0);
                        _mm256_store_ps(fp_buf[r][z * 2 + 1], f1);
                    }
                }

                if constexpr (UseKTiles)
                {
                    if (fold_now)
                    {
                        tot_init = true;
                        in_tile = 0;
                    }
                    else
                    {
                        ++in_tile;
                    }
                }
            }

            float (*const src)[8][8] = UseKTiles ? tot_buf : fp_buf;
#pragma GCC unroll 4
            for (int r = 0; r < R; ++r)
            {
                alignas(32) float tmp[64];
                float *const dst_row = (cols == 64)
                    ? (output + static_cast<size_t>(r) * static_cast<size_t>(N) + n_start)
                    : tmp;
#pragma GCC unroll 8
                for (int s = 0; s < 8; ++s)
                {
                    __m256 v = _mm256_load_ps(src[r][s]);
                    if constexpr (UseKTiles && Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        if (has_empty_tail)
                            v = addOrderedAVX2(v, vzero);
                    }
                    _mm256_storeu_ps(dst_row + s * 8, v);
                }
                if (cols < 64)
                    std::memcpy(output + static_cast<size_t>(r) * static_cast<size_t>(N) + n_start, tmp, static_cast<size_t>(cols) * sizeof(float));
            }
        }
    }

    template <int R>
    inline void runSmallBatchE8M0U5AVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *q8_input,
        float *output,
        int k_tiles,
        int bpt) noexcept
    {
        const int k_blocks = packed.blocks_per_row;
        const bool use_kt = (k_tiles > 1);
        const int eff_bpt = use_kt ? std::max(1, bpt) : k_blocks;
        const int active_kb_end = use_kt ? std::min(k_blocks, k_tiles * eff_bpt) : k_blocks;
        if (active_kb_end <= 0)
        {
            std::memset(output, 0, static_cast<size_t>(R) * static_cast<size_t>(packed.N) * sizeof(float));
            return;
        }
        const int active_tiles = use_kt ? ((active_kb_end + eff_bpt - 1) / eff_bpt) : 1;
        const bool has_empty_tail = use_kt && (active_tiles < k_tiles);
        const bool gpu_aligned = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        if (gpu_aligned)
        {
            if (use_kt) runSmallBatchE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert, true, R>(packed, q8_input, output, active_kb_end, eff_bpt, has_empty_tail);
            else        runSmallBatchE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert, false, R>(packed, q8_input, output, active_kb_end, eff_bpt, has_empty_tail);
        }
        else
        {
            if (use_kt) runSmallBatchE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::BackendNative, true, R>(packed, q8_input, output, active_kb_end, eff_bpt, has_empty_tail);
            else        runSmallBatchE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::BackendNative, false, R>(packed, q8_input, output, active_kb_end, eff_bpt, has_empty_tail);
        }
    }

    template <CPUProjectionNumericalPolicy Policy, bool UseKTiles, int MR>
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    inline void consumeL1PanelE8M0U5AVX2(
        const uint8_t (*w_pan)[4][8][2][32],
        const float (*sc_pan)[4][2][8],
        int len,
        int z,
        int kb0,
        int k_blocks,
        int active_kb_end,
        int bpt,
        int in_tile_init,
        const Q8_1Block *q8_input,
        const float *dr_buf,
        int r0,
        float (*fp_buf)[64],
        float (*tot_buf)[64],
        const uint8_t *pf_cbase,
        const uint8_t *pf_nbase,
        size_t block_stride,
        int pf_q) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const __m256i ones16 = _mm256_set1_epi16(1);
        const __m256 vzero = _mm256_setzero_ps();
        const int col0 = z * 16;
        const int col1 = col0 + 8;

        const Q8_1Block *a_rows[MR];
        const float *dr_rows[MR];
#pragma GCC unroll 4
        for (int r = 0; r < MR; ++r)
        {
            const size_t row_off = static_cast<size_t>(r0 + r) * static_cast<size_t>(k_blocks) + static_cast<size_t>(kb0);
            a_rows[r] = q8_input + row_off;
            dr_rows[r] = dr_buf + row_off;
        }

        int in_tile = in_tile_init;
        for (int bi = 0; bi < len; ++bi)
        {
            const int kb = kb0 + bi;
            if (pf_q >= 0)
            {
                prefetchE8M0BlockQuarterT1AVX2(
                    resolveE8M0StreamBlockPtr(pf_cbase, pf_nbase, kb0 + len + bi, active_kb_end, 0, block_stride),
                    pf_q);
            }

            alignas(32) int32_t dlo0[MR][8];
            alignas(32) int32_t dlo1[MR][8];
            __m256i s0[MR];
            __m256i s1[MR];

            {
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_pan[bi][z][0][0]));
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_pan[bi][z][0][1]));
#pragma GCC unroll 4
                for (int r = 0; r < MR; ++r)
                {
                    const __m256i va = _mm256_set1_epi32(nativeActivationWord(a_rows[r][bi], 0));
                    s0[r] = _mm256_maddubs_epi16(w0, va);
                    s1[r] = _mm256_maddubs_epi16(w1, va);
                }
                pinAVX2Pairs<MR>(s0, s1);
            }
#pragma GCC unroll 3
            for (int g = 1; g < 4; ++g)
            {
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_pan[bi][z][g][0]));
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_pan[bi][z][g][1]));
                const int byte_off = g * 4;
#pragma GCC unroll 4
                for (int r = 0; r < MR; ++r)
                {
                    const __m256i va = _mm256_set1_epi32(nativeActivationWord(a_rows[r][bi], byte_off));
                    s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                    s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                }
                pinAVX2Pairs<MR>(s0, s1);
            }
#pragma GCC unroll 4
            for (int r = 0; r < MR; ++r)
            {
                _mm256_store_si256(reinterpret_cast<__m256i *>(dlo0[r]), _mm256_madd_epi16(s0[r], ones16));
                _mm256_store_si256(reinterpret_cast<__m256i *>(dlo1[r]), _mm256_madd_epi16(s1[r], ones16));
            }
#if defined(__GNUC__) || defined(__clang__)
            asm volatile("" ::: "memory");
#endif
            {
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_pan[bi][z][4][0]));
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_pan[bi][z][4][1]));
#pragma GCC unroll 4
                for (int r = 0; r < MR; ++r)
                {
                    const __m256i va = _mm256_set1_epi32(nativeActivationWord(a_rows[r][bi], 16));
                    s0[r] = _mm256_maddubs_epi16(w0, va);
                    s1[r] = _mm256_maddubs_epi16(w1, va);
                }
                pinAVX2Pairs<MR>(s0, s1);
            }
#pragma GCC unroll 3
            for (int g = 5; g < 8; ++g)
            {
                const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_pan[bi][z][g][0]));
                const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_pan[bi][z][g][1]));
                const int byte_off = g * 4;
#pragma GCC unroll 4
                for (int r = 0; r < MR; ++r)
                {
                    const __m256i va = _mm256_set1_epi32(nativeActivationWord(a_rows[r][bi], byte_off));
                    s0[r] = _mm256_add_epi16(s0[r], _mm256_maddubs_epi16(w0, va));
                    s1[r] = _mm256_add_epi16(s1[r], _mm256_maddubs_epi16(w1, va));
                }
                pinAVX2Pairs<MR>(s0, s1);
            }

            const __m256 sc0 = _mm256_load_ps(sc_pan[bi][z][0]);
            const __m256 sc1 = _mm256_load_ps(sc_pan[bi][z][1]);
            const bool first_in_tile = UseKTiles ? (in_tile == 0) : (kb == 0);
            const bool fold_now = UseKTiles && (in_tile + 1 == bpt || kb + 1 == active_kb_end);
            const bool is_first_tile = UseKTiles && ((kb + 1) <= bpt);

#pragma GCC unroll 4
            for (int r = 0; r < MR; ++r)
            {
                const __m256i bias = _mm256_set1_epi32(-12 * static_cast<int>(a_rows[r][bi].sum_qs));
                const float a_scale = dr_rows[r][bi];
                const __m256i dot0 = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dlo0[r])), _mm256_madd_epi16(s0[r], ones16)),
                    bias);
                const __m256i dot1 = _mm256_add_epi32(
                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dlo1[r])), _mm256_madd_epi16(s1[r], ones16)),
                    bias);
                const __m256 p0 = first_in_tile ? vzero : _mm256_load_ps(fp_buf[r0 + r] + col0);
                const __m256 p1 = first_in_tile ? vzero : _mm256_load_ps(fp_buf[r0 + r] + col1);
                const __m256 f0 = accumE8M0ExactAVX2<Policy>(p0, dot0, sc0, a_scale);
                const __m256 f1 = accumE8M0ExactAVX2<Policy>(p1, dot1, sc1, a_scale);
                if constexpr (UseKTiles)
                {
                    if (fold_now)
                    {
                        if (is_first_tile)
                        {
                            _mm256_store_ps(tot_buf[r0 + r] + col0, f0);
                            _mm256_store_ps(tot_buf[r0 + r] + col1, f1);
                        }
                        else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                        {
                            _mm256_store_ps(tot_buf[r0 + r] + col0, addOrderedAVX2(_mm256_load_ps(tot_buf[r0 + r] + col0), f0));
                            _mm256_store_ps(tot_buf[r0 + r] + col1, addOrderedAVX2(_mm256_load_ps(tot_buf[r0 + r] + col1), f1));
                        }
                        else
                        {
                            _mm256_store_ps(tot_buf[r0 + r] + col0, _mm256_add_ps(_mm256_load_ps(tot_buf[r0 + r] + col0), f0));
                            _mm256_store_ps(tot_buf[r0 + r] + col1, _mm256_add_ps(_mm256_load_ps(tot_buf[r0 + r] + col1), f1));
                        }
                        continue;
                    }
                }
                _mm256_store_ps(fp_buf[r0 + r] + col0, f0);
                _mm256_store_ps(fp_buf[r0 + r] + col1, f1);
            }
            if constexpr (UseKTiles)
                in_tile = fold_now ? 0 : (in_tile + 1);
        }
    }

    template <CPUProjectionNumericalPolicy Policy, bool UseKTiles>
#if defined(__GNUC__) && !defined(__clang__)
    __attribute__((noinline, optimize("fp-contract=off", "no-associative-math")))
#else
    __attribute__((noinline))
#endif
    inline void runL1PanelE8M0U5AVX2Impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *q8_input,
        float *output,
        int m,
        int active_kb_end,
        int bpt,
        bool has_empty_tail) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        constexpr int kSDepth = 8;
        const int N = packed.N;
        const int k_blocks = packed.blocks_per_row;
        const int n_chunks = (N + 63) / 64;
        const uint8_t *const base_ptr = packed.interleavedBase();
        const size_t block_stride = static_cast<size_t>(packed.interleaved_block_stride);
        const size_t data_off = static_cast<size_t>(packed.data_stride);
        const __m256i lut = build_decode_lut_avx2_for_codebook(kNativeQuantisedMXFP4Codebook);
        const __m256i mask_0F = _mm256_set1_epi8(0x0F);
        const __m256 vzero = _mm256_setzero_ps();

        thread_local std::vector<float> dr_vec;
        const size_t total_blocks = static_cast<size_t>(m) * static_cast<size_t>(k_blocks);
        if (dr_vec.size() < total_blocks)
            dr_vec.resize(total_blocks);
        for (size_t idx = 0; idx < total_blocks; ++idx)
            dr_vec[idx] = nativeQuantisedFP16ScaleToFP32(q8_input[idx].d);
        const float *const dr_buf = dr_vec.data();

        alignas(32) uint8_t w_pan[kSDepth][4][8][2][32];
        alignas(32) float sc_pan[kSDepth][4][2][8];
        thread_local std::vector<AlignedE8M0ChunkRow> fp_vec;
        thread_local std::vector<AlignedE8M0ChunkRow> tot_vec;
        if (fp_vec.size() < static_cast<size_t>(m))
            fp_vec.resize(static_cast<size_t>(m));
        if constexpr (UseKTiles)
        {
            if (tot_vec.size() < static_cast<size_t>(m))
                tot_vec.resize(static_cast<size_t>(m));
        }
        float (*const fp_buf)[64] = reinterpret_cast<float (*)[64]>(fp_vec.data());
        float (*const tot_buf)[64] = UseKTiles ? reinterpret_cast<float (*)[64]>(tot_vec.data()) : nullptr;

        if (n_chunks > 0)
        {
            const uint8_t *const c0 = base_ptr + packed.blockOffset(0, 0);
            const int prime_len = std::min(kSDepth, active_kb_end);
            for (int bi = 0; bi < prime_len; ++bi)
                prefetchE8M0BlockT1AVX2(c0 + static_cast<size_t>(bi) * block_stride);
        }

        for (int ch = 0; ch < n_chunks; ++ch)
        {
            const int n_start = ch * 64;
            const int cols = std::min(64, N - n_start);
            const uint8_t *const cbase = base_ptr + packed.blockOffset(ch, 0);
            const uint8_t *const nbase = (ch + 1 < n_chunks) ? (base_ptr + packed.blockOffset(ch + 1, 0)) : nullptr;

            int in_tile_win = 0;
            for (int kb0 = 0; kb0 < active_kb_end; kb0 += kSDepth)
            {
                const int len = std::min(kSDepth, active_kb_end - kb0);
                for (int bi = 0; bi < len; ++bi)
                {
                    const uint8_t *const u = cbase + static_cast<size_t>(kb0 + bi) * block_stride;
#pragma GCC unroll 4
                    for (int g = 0; g < 4; ++g)
                    {
                        const uint8_t *const gp = u + static_cast<size_t>(g) * 256u;
#pragma GCC unroll 4
                        for (int z = 0; z < 4; ++z)
                        {
                            const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + static_cast<size_t>(z) * 64u + 0));
                            const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + static_cast<size_t>(z) * 64u + 32));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(w_pan[bi][z][g][0]), _mm256_shuffle_epi8(lut, _mm256_and_si256(r0, mask_0F)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(w_pan[bi][z][g][1]), _mm256_shuffle_epi8(lut, _mm256_and_si256(r1, mask_0F)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(w_pan[bi][z][g + 4][0]), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask_0F)));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(w_pan[bi][z][g + 4][1]), _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask_0F)));
                        }
                    }
                    const uint8_t *const meta = u + data_off;
#pragma GCC unroll 4
                    for (int z = 0; z < 4; ++z)
                    {
                        _mm256_store_ps(sc_pan[bi][z][0], loadE8M0ScaleAVX2(meta, z * 16 + 0));
                        _mm256_store_ps(sc_pan[bi][z][1], loadE8M0ScaleAVX2(meta, z * 16 + 8));
                    }
                }

                for (int z = 0; z < 4; ++z)
                {
                    bool prefetched_z = false;
                    for (int r0 = 0; r0 < m;)
                    {
                        const int rem = m - r0;
                        int mr = 4;
                        if (rem >= 7 || rem == 4)       mr = 4;
                        else if (rem == 6 || rem == 5)  mr = 3;
                        else                            mr = rem;

                        const int cur_pf_q = (!prefetched_z) ? z : -1;
                        prefetched_z = true;
                        switch (mr)
                        {
                        case 4:
                            consumeL1PanelE8M0U5AVX2<Policy, UseKTiles, 4>(
                                w_pan, sc_pan, len, z, kb0, k_blocks, active_kb_end, bpt, in_tile_win,
                                q8_input, dr_buf, r0, fp_buf, tot_buf, cbase, nbase, block_stride, cur_pf_q);
                            break;
                        case 3:
                            consumeL1PanelE8M0U5AVX2<Policy, UseKTiles, 3>(
                                w_pan, sc_pan, len, z, kb0, k_blocks, active_kb_end, bpt, in_tile_win,
                                q8_input, dr_buf, r0, fp_buf, tot_buf, cbase, nbase, block_stride, cur_pf_q);
                            break;
                        case 2:
                            consumeL1PanelE8M0U5AVX2<Policy, UseKTiles, 2>(
                                w_pan, sc_pan, len, z, kb0, k_blocks, active_kb_end, bpt, in_tile_win,
                                q8_input, dr_buf, r0, fp_buf, tot_buf, cbase, nbase, block_stride, cur_pf_q);
                            break;
                        default:
                            consumeL1PanelE8M0U5AVX2<Policy, UseKTiles, 1>(
                                w_pan, sc_pan, len, z, kb0, k_blocks, active_kb_end, bpt, in_tile_win,
                                q8_input, dr_buf, r0, fp_buf, tot_buf, cbase, nbase, block_stride, cur_pf_q);
                            break;
                        }
                        r0 += mr;
                    }
                }
                if constexpr (UseKTiles)
                    in_tile_win = (in_tile_win + len) % bpt;
            }

            float (*const src)[64] = UseKTiles ? tot_buf : fp_buf;
            for (int r = 0; r < m; ++r)
            {
                alignas(32) float tmp[64];
                float *const dst_row = (cols == 64)
                    ? (output + static_cast<size_t>(r) * static_cast<size_t>(N) + n_start)
                    : tmp;
#pragma GCC unroll 8
                for (int s = 0; s < 8; ++s)
                {
                    __m256 v = _mm256_load_ps(src[r] + s * 8);
                    if constexpr (UseKTiles && Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                    {
                        if (has_empty_tail)
                            v = addOrderedAVX2(v, vzero);
                    }
                    _mm256_storeu_ps(dst_row + s * 8, v);
                }
                if (cols < 64)
                    std::memcpy(output + static_cast<size_t>(r) * static_cast<size_t>(N) + n_start, tmp, static_cast<size_t>(cols) * sizeof(float));
            }
        }
    }

    inline void runL1PanelE8M0U5AVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *q8_input,
        float *output,
        int m,
        int k_tiles,
        int bpt) noexcept
    {
        const int k_blocks = packed.blocks_per_row;
        const bool use_kt = (k_tiles > 1);
        const int eff_bpt = use_kt ? std::max(1, bpt) : k_blocks;
        const int active_kb_end = use_kt ? std::min(k_blocks, k_tiles * eff_bpt) : k_blocks;
        if (active_kb_end <= 0)
        {
            std::memset(output, 0, static_cast<size_t>(m) * static_cast<size_t>(packed.N) * sizeof(float));
            return;
        }
        const int active_tiles = use_kt ? ((active_kb_end + eff_bpt - 1) / eff_bpt) : 1;
        const bool has_empty_tail = use_kt && (active_tiles < k_tiles);
        const bool gpu_aligned = (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert);
        if (gpu_aligned)
        {
            if (use_kt) runL1PanelE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert, true>(packed, q8_input, output, m, active_kb_end, eff_bpt, has_empty_tail);
            else        runL1PanelE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::GPUAlignedExpert, false>(packed, q8_input, output, m, active_kb_end, eff_bpt, has_empty_tail);
        }
        else
        {
            if (use_kt) runL1PanelE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::BackendNative, true>(packed, q8_input, output, m, active_kb_end, eff_bpt, has_empty_tail);
            else        runL1PanelE8M0U5AVX2Impl<CPUProjectionNumericalPolicy::BackendNative, false>(packed, q8_input, output, m, active_kb_end, eff_bpt, has_empty_tail);
        }
    }
#endif // __AVX2__

} // namespace llaminar2::cpu::native_quantised::detail
