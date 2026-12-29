/**
 * @file CPUNativeQuantisedAVX2Codebooks.h
 * @brief High-throughput AVX2 single-pass, multi-row, and L1d decode-once prefill kernels
 *        for Plain Nibble (Q4_0, Q4_1, IQ4_NL, MXFP4, Q2_0), single-term Q6_K, and Q5_0/Q5_1.
 *
 * Preserves 0-ULP bit-exact arithmetic equivalence with the serial M=1 contracts across both
 * BackendNative and GPUAlignedExpert (ordered partition trees and NaN operand precedence),
 * including INT8_MIN (-128) activation safety, N-tail masking, and zero hot-loop vector spills.
 */
#pragma once

#if defined(__AVX2__)

#include <immintrin.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace llaminar2::cpu::native_quantised
{
#if defined(__GNUC__) && !defined(__clang__)
#define LLAMINAR_AVX2_CB_EXACT_FP __attribute__((optimize("fp-contract=off", "no-associative-math")))
#else
#define LLAMINAR_AVX2_CB_EXACT_FP
#endif

    namespace avx2_cb_detail
    {
        template <CPUProjectionNumericalPolicy Policy>
        [[nodiscard, gnu::always_inline]] inline __m256 foldPartitionAVX2(__m256 earlier, __m256 later) noexcept
        {
            (void)Policy;
            return addOrderedAVX2(earlier, later);
        }

        template <NibbleDotAVX2 Domain>
        [[nodiscard, gnu::always_inline]] inline __m256 loadPlainNibblePrimaryScaleAVX2(
            const uint8_t *unit, std::size_t data_stride, int col) noexcept
        {
            if constexpr (Domain == NibbleDotAVX2::SmallLUT)
            {
                const __m128i e = _mm_loadu_si64(unit + data_stride + col);
                const __m128i biased = _mm_subs_epu8(e, _mm_set1_epi8(1));
                return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(biased), 23));
            }
            else
            {
                const auto *sp = reinterpret_cast<const uint16_t *>(unit + data_stride) + col;
                return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(sp)));
            }
        }

        [[nodiscard, gnu::always_inline]] inline __m256 loadLiveVecAVX2(
            const float *src, int col, int n_cols_actual, bool accumulate) noexcept
        {
            if (!accumulate)
                return _mm256_setzero_ps();
            const int live = n_cols_actual - col;
            if (live >= 8)
                return _mm256_loadu_ps(src);
            const __m256i mask = _mm256_cmpgt_epi32(
                _mm256_set1_epi32(live), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            return _mm256_maskload_ps(src, mask);
        }

        [[gnu::always_inline]] inline void storeLiveVecAVX2(
            float *dst, int col, int n_cols_actual, __m256 val) noexcept
        {
            const int live = n_cols_actual - col;
            if (live >= 8)
                _mm256_storeu_ps(dst, val);
            else if (live > 0)
            {
                const __m256i mask = _mm256_cmpgt_epi32(
                    _mm256_set1_epi32(live), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
                _mm256_maskstore_ps(dst, mask, val);
            }
        }

        // =====================================================================
        // 1. Plain Nibble (enc=0: Q4_0, Q4_1, IQ4_NL, MXFP4, Q2_0)
        // =====================================================================

        template <NibbleDotAVX2 Domain, std::size_t Rows, multi_scale::Reduction Tree,
                  CPUProjectionNumericalPolicy Policy>
        inline void projectPlainNibblePolicyAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
            const std::array<const Q8_1Block *, Rows> &a,
            const std::array<float *, Rows> &c,
            int chunk,
            int kb_start,
            int kb_end,
            bool accumulate,
            __m256i decode_lut,
            int partitions,
            int blocks_per_partition,
            const uint8_t *next_chunk_data = nullptr) noexcept
        {
            static_assert(Rows >= 1 && Rows <= 4);
            const std::size_t block_stride = static_cast<std::size_t>(packed.interleaved_block_stride);
            const std::size_t data_stride = static_cast<std::size_t>(packed.data_stride);
            const int bpr = packed.blocks_per_row;
            const uint8_t *const chunk_base = packed.interleavedBase() +
                static_cast<std::size_t>(chunk) * static_cast<std::size_t>(bpr) * block_stride;
            const int weight_bias = nibbleWeightBiasAVX2<Domain>(packed.codebook_id);
            const bool is_asym = (Domain == NibbleDotAVX2::Linear) && packed.is_asymmetric;
            const __m256i mask_0F = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);
            const int partition_count = (Tree == multi_scale::Reduction::OrderedPartitions) ? partitions : 1;

            if constexpr (Rows == 1)
            {
                // Single-linear-pass 32-col half-chunk streaming (2 halves x 4 YMMs):
                // reads each 128B pair of cache lines once sequentially with runtime cache-adaptive
                // dual-level T1 (L2) + T0 (L1d) prefetching across chunk boundaries.
                alignas(32) float reduced_buf[8][8]{};
                alignas(32) float acc_buf[8][8];
                const int pf_dist = avx2_cache_plan::decodeStreamPrefetchBlocksAVX2(block_stride);
                const int pf_l1 = avx2_cache_plan::decodeStreamL1PrefetchBlocksAVX2(block_stride);
                const bool use_t1 = avx2_cache_plan::decodeStreamPrefetchT1AVX2();
                auto emit_pf = [&](const char *p1, const char *p0, std::size_t off) noexcept {
                    if (use_t1)
                    {
                        if (p1 != nullptr) _mm_prefetch(p1 + off, _MM_HINT_T1);
                        if (p0 != nullptr) _mm_prefetch(p0 + off, _MM_HINT_T0);
                    }
                    else if (p1 != nullptr)
                    {
                        _mm_prefetch(p1 + off, _MM_HINT_T0);
                    }
                };
                for (int p = 0; p < partition_count; ++p)
                {
                    for (int s = 0; s < 8; ++s)
                        _mm256_store_ps(acc_buf[s],
                            (Tree == multi_scale::Reduction::Contiguous && accumulate)
                                ? _mm256_loadu_ps(c[0] + s * 8) : _mm256_setzero_ps());
                    const int first = (Tree == multi_scale::Reduction::OrderedPartitions)
                        ? orderedKTileBegin(p, blocks_per_partition, kb_end) : kb_start;
                    const int last = (Tree == multi_scale::Reduction::OrderedPartitions)
                        ? std::min(first + blocks_per_partition, kb_end) : kb_end;
                    const uint8_t *const tail_next = (p + 1 == partition_count) ? next_chunk_data : nullptr;
                    const uint8_t *unit = chunk_base + static_cast<std::size_t>(first) * block_stride;
                    for (int kb = first; kb < last; ++kb, unit += block_stride)
                    {
                        const Q8_1Block &act = a[0][kb];
                        const char *const pf_t1 = avx2_cache_plan::resolveFixedStreamPrefetchPtrAVX2(
                            unit, tail_next, kb, kb_end, bpr, pf_dist, block_stride);
                        const char *const pf_t0 = use_t1
                            ? avx2_cache_plan::resolveFixedStreamPrefetchPtrAVX2(
                                  unit, tail_next, kb, kb_end, bpr, pf_l1, block_stride)
                            : nullptr;
                        const float act_scale = nativeQuantisedFP16ScaleToFP32(act.d);
                        const __m256i bias_vec = _mm256_set1_epi32(weight_bias * act.sum_qs);

                        for (int half = 0; half < 2; ++half)
                        {
                            const int s0 = half * 4;
                            const int col0 = half * 32;
                            __m256i d0, d1, d2, d3;
                            if constexpr (Domain == NibbleDotAVX2::Linear)
                            {
                                __m256i s0_16 = _mm256_setzero_si256(), s1_16 = _mm256_setzero_si256();
                                __m256i s2_16 = _mm256_setzero_si256(), s3_16 = _mm256_setzero_si256();
                                const uint8_t *gp = unit + col0 * 4;
                                const std::size_t c_off = static_cast<std::size_t>(col0) * 4u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g, gp += 256)
                                {
                                    const std::size_t goff = static_cast<std::size_t>(g) * 256u + c_off;
                                    emit_pf(pf_t1, pf_t0, goff + 0u);
                                    emit_pf(pf_t1, pf_t0, goff + 64u);
                                    const __m256i a_lo = _mm256_set1_epi32(nativeActivationWord(act, g * 4));
                                    const __m256i a_hi = _mm256_set1_epi32(nativeActivationWord(act, g * 4 + 16));
                                    auto step = [&](const uint8_t *ptr, __m256i &acc16) noexcept {
                                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ptr));
                                        acc16 = _mm256_add_epi16(acc16, _mm256_add_epi16(
                                            _mm256_maddubs_epi16(_mm256_and_si256(raw, mask_0F), a_lo),
                                            _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F), a_hi)));
                                    };
                                    step(gp + 0, s0_16);
                                    step(gp + 32, s1_16);
                                    step(gp + 64, s2_16);
                                    step(gp + 96, s3_16);
                                }
                                d0 = _mm256_madd_epi16(s0_16, ones16);
                                d1 = _mm256_madd_epi16(s1_16, ones16);
                                d2 = _mm256_madd_epi16(s2_16, ones16);
                                d3 = _mm256_madd_epi16(s3_16, ones16);
                                if (!is_asym)
                                {
                                    d0 = _mm256_sub_epi32(d0, bias_vec);
                                    d1 = _mm256_sub_epi32(d1, bias_vec);
                                    d2 = _mm256_sub_epi32(d2, bias_vec);
                                    d3 = _mm256_sub_epi32(d3, bias_vec);
                                }
                            }
                            else if constexpr (Domain == NibbleDotAVX2::Q2_0)
                            {
                                // 4x4 activation-transpose trick: each 32-bit lane holds 4 bytes
                                // [sub0..sub3] whose 2-bit bit-slices (>> 0,2,4,6 & 0x03030303)
                                // align directly with transposed activations [a0,a4,a8,a12] etc.
                                // Cuts unpack ops 6.8x (7 vs 48 ops/vec) and loads raw0/raw1 ONCE.
                                const std::size_t c_off = static_cast<std::size_t>(col0) * 4u;
                                emit_pf(pf_t1, pf_t0, c_off + 0u);
                                emit_pf(pf_t1, pf_t0, c_off + 64u);
                                emit_pf(pf_t1, pf_t0, 256u + c_off + 0u);
                                emit_pf(pf_t1, pf_t0, 256u + c_off + 64u);
                                const __m128i shuf4x4 = _mm_setr_epi8(
                                    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
                                const __m128i t_lo = _mm_shuffle_epi8(
                                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(act.qs + 0)), shuf4x4);
                                const __m128i t_hi = _mm_shuffle_epi8(
                                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(act.qs + 16)), shuf4x4);
                                const __m256i m3 = _mm256_set1_epi32(0x03030303);
                                const uint8_t *const p0 = unit + col0 * 4;
                                const uint8_t *const p1 = unit + 256 + col0 * 4;
                                const __m256i al0 = _mm256_set1_epi32(_mm_cvtsi128_si32(t_lo));
                                const __m256i al1 = _mm256_set1_epi32(_mm_extract_epi32(t_lo, 1));
                                const __m256i al2 = _mm256_set1_epi32(_mm_extract_epi32(t_lo, 2));
                                const __m256i al3 = _mm256_set1_epi32(_mm_extract_epi32(t_lo, 3));
                                auto dot_half = [&](const uint8_t *ptr, __m256i a0, __m256i a1, __m256i a2, __m256i a3) noexcept -> __m256i {
                                    const __m256i r = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ptr));
                                    __m256i acc = _mm256_maddubs_epi16(_mm256_and_si256(r, m3), a0);
                                    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(r, 2), m3), a1));
                                    acc = _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(r, 4), m3), a2));
                                    return _mm256_add_epi16(acc, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi32(r, 6), m3), a3));
                                };
                                __m256i s0_16 = dot_half(p0 + 0, al0, al1, al2, al3);
                                __m256i s1_16 = dot_half(p0 + 32, al0, al1, al2, al3);
                                __m256i s2_16 = dot_half(p0 + 64, al0, al1, al2, al3);
                                __m256i s3_16 = dot_half(p0 + 96, al0, al1, al2, al3);
                                const __m256i ah0 = _mm256_set1_epi32(_mm_cvtsi128_si32(t_hi));
                                const __m256i ah1 = _mm256_set1_epi32(_mm_extract_epi32(t_hi, 1));
                                const __m256i ah2 = _mm256_set1_epi32(_mm_extract_epi32(t_hi, 2));
                                const __m256i ah3 = _mm256_set1_epi32(_mm_extract_epi32(t_hi, 3));
                                s0_16 = _mm256_add_epi16(s0_16, dot_half(p1 + 0, ah0, ah1, ah2, ah3));
                                s1_16 = _mm256_add_epi16(s1_16, dot_half(p1 + 32, ah0, ah1, ah2, ah3));
                                s2_16 = _mm256_add_epi16(s2_16, dot_half(p1 + 64, ah0, ah1, ah2, ah3));
                                s3_16 = _mm256_add_epi16(s3_16, dot_half(p1 + 96, ah0, ah1, ah2, ah3));
                                d0 = _mm256_sub_epi32(_mm256_madd_epi16(s0_16, ones16), bias_vec);
                                d1 = _mm256_sub_epi32(_mm256_madd_epi16(s1_16, ones16), bias_vec);
                                d2 = _mm256_sub_epi32(_mm256_madd_epi16(s2_16, ones16), bias_vec);
                                d3 = _mm256_sub_epi32(_mm256_madd_epi16(s3_16, ones16), bias_vec);
                            }
                            else if constexpr (Domain == NibbleDotAVX2::SmallLUT)
                            {
                                // MXFP4: single-pass 16-col (2-strip) streaming per quarter loads
                                // each nibble vector ONCE, accumulates low/high in 4 YMMs (<= 24576),
                                // and eliminates the 2-pass reload & dlo stack spills.
                                auto run_quarter = [&](int q_off, __m256i &out0, __m256i &out1) noexcept {
                                    __m256i sl0 = _mm256_setzero_si256(), sh0 = _mm256_setzero_si256();
                                    __m256i sl1 = _mm256_setzero_si256(), sh1 = _mm256_setzero_si256();
                                    const uint8_t *gp = unit + col0 * 4 + q_off;
                                    const std::size_t q_base = static_cast<std::size_t>(col0 * 4 + q_off);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                    for (int g = 0; g < 4; ++g, gp += 256)
                                    {
                                        emit_pf(pf_t1, pf_t0, static_cast<std::size_t>(g) * 256u + q_base);
                                        const __m256i a_lo = _mm256_set1_epi32(nativeActivationWord(act, g * 4));
                                        const __m256i a_hi = _mm256_set1_epi32(nativeActivationWord(act, g * 4 + 16));
                                        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + 0));
                                        sl0 = _mm256_add_epi16(sl0, _mm256_maddubs_epi16(_mm256_shuffle_epi8(decode_lut, _mm256_and_si256(r0, mask_0F)), a_lo));
                                        sh0 = _mm256_add_epi16(sh0, _mm256_maddubs_epi16(_mm256_shuffle_epi8(decode_lut, _mm256_and_si256(_mm256_srli_epi16(r0, 4), mask_0F)), a_hi));
                                        const __m256i r1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(gp + 32));
                                        sl1 = _mm256_add_epi16(sl1, _mm256_maddubs_epi16(_mm256_shuffle_epi8(decode_lut, _mm256_and_si256(r1, mask_0F)), a_lo));
                                        sh1 = _mm256_add_epi16(sh1, _mm256_maddubs_epi16(_mm256_shuffle_epi8(decode_lut, _mm256_and_si256(_mm256_srli_epi16(r1, 4), mask_0F)), a_hi));
                                    }
                                    out0 = _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(sl0, ones16), _mm256_madd_epi16(sh0, ones16)), bias_vec);
                                    out1 = _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(sl1, ones16), _mm256_madd_epi16(sh1, ones16)), bias_vec);
                                };
                                run_quarter(0, d0, d1);
                                run_quarter(64, d2, d3);
                            }
                            else
                            {
                                // SignedLUT (IQ4_NL): hoist abs(a) once across 4 vectors (exact even for -128).
                                d0 = _mm256_setzero_si256(); d1 = _mm256_setzero_si256();
                                d2 = _mm256_setzero_si256(); d3 = _mm256_setzero_si256();
                                const uint8_t *gp = unit + col0 * 4;
                                const std::size_t c_off = static_cast<std::size_t>(col0) * 4u;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g, gp += 256)
                                {
                                    const std::size_t goff = static_cast<std::size_t>(g) * 256u + c_off;
                                    emit_pf(pf_t1, pf_t0, goff + 0u);
                                    emit_pf(pf_t1, pf_t0, goff + 64u);
                                    const __m256i av_lo = _mm256_set1_epi32(nativeActivationWord(act, g * 4));
                                    const __m256i aa_lo = _mm256_abs_epi8(av_lo);
                                    const __m256i av_hi = _mm256_set1_epi32(nativeActivationWord(act, g * 4 + 16));
                                    const __m256i aa_hi = _mm256_abs_epi8(av_hi);
                                    auto step = [&](const uint8_t *ptr, __m256i &acc) noexcept {
                                        const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ptr));
                                        const __m256i wl = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(raw, mask_0F));
                                        const __m256i wh = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F));
                                        acc = _mm256_add_epi32(acc, _mm256_add_epi32(
                                            _mm256_madd_epi16(_mm256_maddubs_epi16(aa_lo, _mm256_sign_epi8(wl, av_lo)), ones16),
                                            _mm256_madd_epi16(_mm256_maddubs_epi16(aa_hi, _mm256_sign_epi8(wh, av_hi)), ones16)));
                                    };
                                    step(gp + 0, d0);
                                    step(gp + 32, d1);
                                    step(gp + 64, d2);
                                    step(gp + 96, d3);
                                }
                            }
                            if (half == 0)
                            {
                                emit_pf(pf_t1, pf_t0, data_stride);
                                if constexpr (Domain != NibbleDotAVX2::SmallLUT)
                                    emit_pf(pf_t1, pf_t0, data_stride + 64u);
                                if (is_asym)
                                {
                                    emit_pf(pf_t1, pf_t0, data_stride + 128u);
                                    emit_pf(pf_t1, pf_t0, data_stride + 192u);
                                }
                            }
                            const __m256i dots[4] = {d0, d1, d2, d3};
#pragma GCC unroll 4
                            for (int i = 0; i < 4; ++i)
                            {
                                const int s = s0 + i;
                                const int col = s * 8;
                                const __m256 sc = loadPlainNibblePrimaryScaleAVX2<Domain>(unit, data_stride, col);
                                if (is_asym)
                                {
                                    const auto *mp = reinterpret_cast<const uint16_t *>(unit + data_stride) + 64 + col;
                                    const __m256 mn = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(mp)));
                                    _mm256_store_ps(acc_buf[s], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                        _mm256_load_ps(acc_buf[s]), dots[i], sc, act.sum_qs, mn, act_scale));
                                }
                                else
                                {
                                    _mm256_store_ps(acc_buf[s], accumulateSingleScaleBlockAVX2Static<Policy>(
                                        _mm256_load_ps(acc_buf[s]), dots[i], sc, act_scale));
                                }
                            }
                        }
                    }
                    if constexpr (Tree == multi_scale::Reduction::OrderedPartitions)
                    {
                        for (int s = 0; s < 8; ++s)
                        {
                            const __m256 v = _mm256_load_ps(acc_buf[s]);
                            _mm256_store_ps(reduced_buf[s],
                                p == 0 ? v : foldPartitionAVX2<Policy>(_mm256_load_ps(reduced_buf[s]), v));
                        }
                    }
                    else
                    {
                        for (int s = 0; s < 8; ++s)
                            _mm256_storeu_ps(c[0] + s * 8, _mm256_load_ps(acc_buf[s]));
                    }
                }
                if constexpr (Tree == multi_scale::Reduction::OrderedPartitions)
                {
                    for (int s = 0; s < 8; ++s)
                        _mm256_storeu_ps(c[0] + s * 8, _mm256_load_ps(reduced_buf[s]));
                }
                return;
            }

            // Rows = 2..4: single-pass block-outer streaming with L1d accumulators,
            // hoisted activation scales & int8_min guards, and exact ordered partition folding.
            alignas(32) float reduced_buf[Rows][8][8]{};
            alignas(32) float acc_buf[Rows][8][8];
            for (int p = 0; p < partition_count; ++p)
            {
#pragma GCC unroll 4
                for (std::size_t r = 0; r < Rows; ++r)
                    for (int s = 0; s < 8; ++s)
                        _mm256_store_ps(acc_buf[r][s],
                            (Tree == multi_scale::Reduction::Contiguous && accumulate)
                                ? _mm256_loadu_ps(c[r] + s * 8) : _mm256_setzero_ps());
                const int first = (Tree == multi_scale::Reduction::OrderedPartitions)
                    ? orderedKTileBegin(p, blocks_per_partition, kb_end) : kb_start;
                const int last = (Tree == multi_scale::Reduction::OrderedPartitions)
                    ? std::min(first + blocks_per_partition, kb_end) : kb_end;
                const uint8_t *unit = chunk_base + static_cast<std::size_t>(first) * block_stride;
                const int pf_dist = avx2_cache_plan::decodePrefetchBlocksAVX2(block_stride);
                for (int kb = first; kb < last; ++kb, unit += block_stride)
                {
                    const char *const pf = reinterpret_cast<const char *>(
                        chunk_base + static_cast<std::size_t>(std::min(kb + pf_dist, last - 1)) * block_stride);
                    float act_scales[Rows];
                    [[maybe_unused]] bool any_min = false;
                    [[maybe_unused]] alignas(16) int32_t q2_tlo[Rows][4];
                    [[maybe_unused]] alignas(16) int32_t q2_thi[Rows][4];
                    const __m128i q2_shuf4x4 = _mm_setr_epi8(
                        0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15);
#pragma GCC unroll 4
                    for (std::size_t r = 0; r < Rows; ++r)
                    {
                        act_scales[r] = nativeQuantisedFP16ScaleToFP32(a[r][kb].d);
                        if constexpr (Domain == NibbleDotAVX2::SignedLUT)
                            any_min = any_min || q8BlockHasInt8MinAVX2(a[r][kb]);
                        if constexpr (Domain == NibbleDotAVX2::Q2_0)
                        {
                            _mm_store_si128(reinterpret_cast<__m128i *>(q2_tlo[r]),
                                _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a[r][kb].qs + 0)), q2_shuf4x4));
                            _mm_store_si128(reinterpret_cast<__m128i *>(q2_thi[r]),
                                _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a[r][kb].qs + 16)), q2_shuf4x4));
                        }
                    }
                    for (int s = 0; s < 8; ++s)
                    {
                        const int col = s * 8;
                        if (s < 4 && Domain != NibbleDotAVX2::Q2_0)
                        {
                            _mm_prefetch(pf + s * 256 + 0, _MM_HINT_T0);
                            _mm_prefetch(pf + s * 256 + 128, _MM_HINT_T0);
                        }
                        else if (s == 0 && Domain == NibbleDotAVX2::Q2_0)
                        {
                            _mm_prefetch(pf + 0, _MM_HINT_T0);
                            _mm_prefetch(pf + 256, _MM_HINT_T0);
                            _mm_prefetch(pf + 512, _MM_HINT_T0);
                        }
                        else if (s == 4)
                        {
                            _mm_prefetch(pf + data_stride, _MM_HINT_T0);
                        }
                        __m256i dots[Rows];
                        if constexpr (Domain == NibbleDotAVX2::Linear)
                        {
                            __m256i s16[Rows];
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r) s16[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 0; g < 4; ++g)
                            {
                                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col * 4));
                                const __m256i lo = _mm256_and_si256(raw, mask_0F);
                                const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F);
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < Rows; ++r)
                                {
                                    const __m256i a_lo = _mm256_set1_epi32(nativeActivationWord(a[r][kb], g * 4));
                                    const __m256i a_hi = _mm256_set1_epi32(nativeActivationWord(a[r][kb], g * 4 + 16));
                                    s16[r] = _mm256_add_epi16(s16[r], _mm256_add_epi16(
                                        _mm256_maddubs_epi16(lo, a_lo), _mm256_maddubs_epi16(hi, a_hi)));
                                }
                            }
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                            {
                                dots[r] = _mm256_madd_epi16(s16[r], ones16);
                                if (!is_asym)
                                    dots[r] = _mm256_sub_epi32(dots[r], _mm256_set1_epi32(weight_bias * a[r][kb].sum_qs));
                            }
                        }
                        else if constexpr (Domain == NibbleDotAVX2::Q2_0)
                        {
                            const __m256i m3 = _mm256_set1_epi32(0x03030303);
                            __m256i s16[Rows];
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r) s16[r] = _mm256_setzero_si256();
                            const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 0 * 256 + col * 4));
                            const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + 1 * 256 + col * 4));
                            auto step_k = [&]<int K>() noexcept {
                                const __m256i w0 = _mm256_and_si256(K == 0 ? raw0 : _mm256_srli_epi32(raw0, K * 2), m3);
                                const __m256i w1 = _mm256_and_si256(K == 0 ? raw1 : _mm256_srli_epi32(raw1, K * 2), m3);
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < Rows; ++r)
                                {
                                    s16[r] = _mm256_add_epi16(s16[r], _mm256_add_epi16(
                                        _mm256_maddubs_epi16(w0, _mm256_set1_epi32(q2_tlo[r][K])),
                                        _mm256_maddubs_epi16(w1, _mm256_set1_epi32(q2_thi[r][K]))));
                                }
                            };
                            step_k.template operator()<0>();
                            step_k.template operator()<1>();
                            step_k.template operator()<2>();
                            step_k.template operator()<3>();
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                                dots[r] = _mm256_sub_epi32(_mm256_madd_epi16(s16[r], ones16),
                                                           _mm256_set1_epi32(weight_bias * a[r][kb].sum_qs));
                        }
                        else if constexpr (Domain == NibbleDotAVX2::SmallLUT)
                        {
                            alignas(32) int32_t dlo[Rows][8];
                            {
                                __m256i s16[Rows];
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < Rows; ++r) s16[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g)
                                {
                                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col * 4));
                                    const __m256i wl = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(raw, mask_0F));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < Rows; ++r)
                                        s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                            wl, _mm256_set1_epi32(nativeActivationWord(a[r][kb], g * 4))));
                                }
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < Rows; ++r)
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dlo[r]), _mm256_madd_epi16(s16[r], ones16));
                            }
                            __m256i s16[Rows];
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r) s16[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 0; g < 4; ++g)
                            {
                                const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col * 4));
                                const __m256i wh = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F));
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < Rows; ++r)
                                    s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                        wh, _mm256_set1_epi32(nativeActivationWord(a[r][kb], g * 4 + 16))));
                            }
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                                dots[r] = _mm256_sub_epi32(
                                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dlo[r])),
                                                     _mm256_madd_epi16(s16[r], ones16)),
                                    _mm256_set1_epi32(weight_bias * a[r][kb].sum_qs));
                        }
                        else
                        {
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r) dots[r] = _mm256_setzero_si256();
                            if (__builtin_expect(!any_min, 1))
                            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g)
                                {
                                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col * 4));
                                    const __m256i wl = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(raw, mask_0F));
                                    const __m256i wl_abs = _mm256_abs_epi8(wl);
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        const __m256i a_lo = _mm256_set1_epi32(nativeActivationWord(a[r][kb], g * 4));
                                        dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(
                                            _mm256_maddubs_epi16(wl_abs, _mm256_sign_epi8(a_lo, wl)), ones16));
                                    }
                                    const __m256i wh = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F));
                                    const __m256i wh_abs = _mm256_abs_epi8(wh);
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        const __m256i a_hi = _mm256_set1_epi32(nativeActivationWord(a[r][kb], g * 4 + 16));
                                        dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(
                                            _mm256_maddubs_epi16(wh_abs, _mm256_sign_epi8(a_hi, wh)), ones16));
                                    }
                                }
                            }
                            else
                            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g)
                                {
                                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + col * 4));
                                    const __m256i wl = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(raw, mask_0F));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        const __m256i a_lo = _mm256_set1_epi32(nativeActivationWord(a[r][kb], g * 4));
                                        dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(
                                            _mm256_maddubs_epi16(_mm256_abs_epi8(a_lo), _mm256_sign_epi8(wl, a_lo)), ones16));
                                    }
                                    const __m256i wh = _mm256_shuffle_epi8(decode_lut, _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < Rows; ++r)
                                    {
                                        const __m256i a_hi = _mm256_set1_epi32(nativeActivationWord(a[r][kb], g * 4 + 16));
                                        dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(
                                            _mm256_maddubs_epi16(_mm256_abs_epi8(a_hi), _mm256_sign_epi8(wh, a_hi)), ones16));
                                    }
                                }
                            }
                        }
                        const __m256 sc = loadPlainNibblePrimaryScaleAVX2<Domain>(unit, data_stride, col);
                        if (is_asym)
                        {
                            const auto *mp = reinterpret_cast<const uint16_t *>(unit + data_stride) + 64 + col;
                            const __m256 mn = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(mp)));
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                                _mm256_store_ps(acc_buf[r][s], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(acc_buf[r][s]), dots[r], sc, a[r][kb].sum_qs, mn, act_scales[r]));
                        }
                        else
                        {
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < Rows; ++r)
                                _mm256_store_ps(acc_buf[r][s], accumulateSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(acc_buf[r][s]), dots[r], sc, act_scales[r]));
                        }
                    }
                }
                if constexpr (Tree == multi_scale::Reduction::OrderedPartitions)
                {
#pragma GCC unroll 4
                    for (std::size_t r = 0; r < Rows; ++r)
                        for (int s = 0; s < 8; ++s)
                        {
                            const __m256 v = _mm256_load_ps(acc_buf[r][s]);
                            _mm256_store_ps(reduced_buf[r][s],
                                p == 0 ? v : foldPartitionAVX2<Policy>(_mm256_load_ps(reduced_buf[r][s]), v));
                        }
                }
                else
                {
#pragma GCC unroll 4
                    for (std::size_t r = 0; r < Rows; ++r)
                        for (int s = 0; s < 8; ++s)
                            _mm256_storeu_ps(c[r] + s * 8, _mm256_load_ps(acc_buf[r][s]));
                }
            }
            if constexpr (Tree == multi_scale::Reduction::OrderedPartitions)
            {
#pragma GCC unroll 4
                for (std::size_t r = 0; r < Rows; ++r)
                    for (int s = 0; s < 8; ++s)
                        _mm256_storeu_ps(c[r] + s * 8, _mm256_load_ps(reduced_buf[r][s]));
            }
        }

        template <NibbleDotAVX2 Domain, CPUProjectionNumericalPolicy Policy, typename RowGrid>
        inline void projectPlainNibblePrefillChunkTilePolicyAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *A_q8_all,
            float *C_chunk_base,
            int chunk,
            int kb_start,
            int kb_end,
            std::size_t row_stride,
            int n_cols_actual,
            bool accumulate_initial,
            const RowGrid &row_grid,
            __m256i decode_lut) noexcept
        {
            const int K_blocks = packed.blocks_per_row;
            const std::size_t block_stride = static_cast<std::size_t>(packed.interleaved_block_stride);
            const std::size_t data_stride = static_cast<std::size_t>(packed.data_stride);
            const uint8_t *const chunk_base = packed.interleavedBase() +
                static_cast<std::size_t>(chunk) * static_cast<std::size_t>(K_blocks) * block_stride;
            const int weight_bias = nibbleWeightBiasAVX2<Domain>(packed.codebook_id);
            const bool is_asym = (Domain == NibbleDotAVX2::Linear) && packed.is_asymmetric;
            const int num_tiles = row_grid.tiles(4);
            const __m256i mask_0F = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);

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
                                storeLiveVecAVX2(dst + col, col, n_cols_actual, z);
                        }
                    }
                }
                return;
            }

            constexpr int kTileBatch = 64;
            const bool use_nt_pair = (!accumulate_initial) && (n_cols_actual == 64) &&
                (row_stride >= 4096) && ((row_stride % 16) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(C_chunk_base) & 31u) == 0u);

            auto run_strip_tile = [&](int col, int kb0, int nb, bool first_k, int rt_base, int rt_end,
                                      float (*acc_buf)[8], bool load_from_c) noexcept {
                // Decode 8-block strip ONCE into L1d (2 KiB decoded weights + 256-512 B scales).
                alignas(32) uint8_t w_panel[8][8][32];
                alignas(32) float sc_panel[8][8];
                alignas(32) float mn_panel[8][8];
                for (int t = 0; t < nb; ++t)
                {
                    const uint8_t *const u = chunk_base + static_cast<std::size_t>(kb0 + t) * block_stride;
                    if constexpr (Domain == NibbleDotAVX2::Q2_0)
                    {
                        const __m256i raw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 0 * 256 + col * 4));
                        const __m256i raw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + 1 * 256 + col * 4));
                        for (int sub = 0; sub < 4; ++sub)
                        {
                            _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[t][sub]), unpackQ2_0SubgroupAVX2(raw0, sub));
                            _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[t][sub + 4]), unpackQ2_0SubgroupAVX2(raw1, sub));
                        }
                    }
                    else
                    {
                        for (int g = 0; g < 4; ++g)
                        {
                            const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(u + g * 256 + col * 4));
                            const __m256i lo = decodeNibbleAVX2<Domain>(_mm256_and_si256(raw, mask_0F), decode_lut);
                            const __m256i hi = decodeNibbleAVX2<Domain>(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F), decode_lut);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[t][g]), lo);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[t][g + 4]), hi);
                        }
                    }
                    _mm256_store_ps(sc_panel[t], loadPlainNibblePrimaryScaleAVX2<Domain>(u, data_stride, col));
                    if (is_asym)
                    {
                        const auto *mp = reinterpret_cast<const uint16_t *>(u + data_stride) + 64 + col;
                        _mm256_store_ps(mn_panel[t], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(mp))));
                    }
                }

                int acc_idx = 0;
                auto consume_rows = [&]<std::size_t R>(int r0) noexcept {
                    alignas(32) float fp_buf[R][8];
                    const Q8_1Block *a_rows[R];
#pragma GCC unroll 4
                    for (std::size_t r = 0; r < R; ++r)
                    {
                        const __m256 init = first_k
                            ? (load_from_c ? loadLiveVecAVX2(
                                C_chunk_base + static_cast<std::size_t>(r0 + r) * row_stride + col,
                                col, n_cols_actual, accumulate_initial) : _mm256_setzero_ps())
                            : _mm256_load_ps(acc_buf[acc_idx + static_cast<int>(r)]);
                        _mm256_store_ps(fp_buf[r], init);
                        a_rows[r] = A_q8_all + static_cast<std::size_t>(r0 + r) * K_blocks + kb0;
                    }
                    for (int t = 0; t < nb; ++t)
                    {
                        __m256i dots[R];
                        if constexpr (Domain == NibbleDotAVX2::Linear || Domain == NibbleDotAVX2::Q2_0)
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
                                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < R; ++r)
                                    s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                        w, _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4))));
                            }
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                            {
                                dots[r] = _mm256_madd_epi16(s16[r], ones16);
                                if (!is_asym && weight_bias != 0)
                                    dots[r] = _mm256_sub_epi32(dots[r], _mm256_set1_epi32(weight_bias * a_rows[r][t].sum_qs));
                            }
                        }
                        else if constexpr (Domain == NibbleDotAVX2::SmallLUT)
                        {
                            alignas(32) int32_t dlo[R][8];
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
                                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r)
                                        s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                            w, _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4))));
                                }
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < R; ++r)
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(dlo[r]), _mm256_madd_epi16(s16[r], ones16));
                            }
                            __m256i s16[R];
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r) s16[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 4; g < 8; ++g)
                            {
                                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < R; ++r)
                                    s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                        w, _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4))));
                            }
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                                dots[r] = _mm256_sub_epi32(
                                    _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i *>(dlo[r])),
                                                     _mm256_madd_epi16(s16[r], ones16)),
                                    _mm256_set1_epi32(weight_bias * a_rows[r][t].sum_qs));
                        }
                        else
                        {
                            bool any_min = false;
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                            {
                                dots[r] = _mm256_setzero_si256();
                                any_min = any_min || q8BlockHasInt8MinAVX2(a_rows[r][t]);
                            }
                            if (__builtin_expect(!any_min, 1))
                            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 8; ++g)
                                {
                                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
                                    const __m256i aw = _mm256_abs_epi8(w);
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r)
                                    {
                                        const __m256i av = _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4));
                                        dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(
                                            _mm256_maddubs_epi16(aw, _mm256_sign_epi8(av, w)), ones16));
                                    }
                                }
                            }
                            else
                            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 8; ++g)
                                {
                                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r)
                                    {
                                        const __m256i av = _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4));
                                        dots[r] = _mm256_add_epi32(dots[r], _mm256_madd_epi16(
                                            _mm256_maddubs_epi16(_mm256_abs_epi8(av), _mm256_sign_epi8(w, av)), ones16));
                                    }
                                }
                            }
                        }
                        const __m256 sc = _mm256_load_ps(sc_panel[t]);
                        if (is_asym)
                        {
                            const __m256 mn = _mm256_load_ps(mn_panel[t]);
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                                _mm256_store_ps(fp_buf[r], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(fp_buf[r]), dots[r], sc, a_rows[r][t].sum_qs, mn,
                                    nativeQuantisedFP16ScaleToFP32(a_rows[r][t].d)));
                        }
                        else
                        {
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                                _mm256_store_ps(fp_buf[r], accumulateSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(fp_buf[r]), dots[r], sc,
                                    nativeQuantisedFP16ScaleToFP32(a_rows[r][t].d)));
                        }
                    }
#pragma GCC unroll 4
                    for (std::size_t r = 0; r < R; ++r)
                        _mm256_store_ps(acc_buf[acc_idx + static_cast<int>(r)], _mm256_load_ps(fp_buf[r]));
                    acc_idx += static_cast<int>(R);
                };

                for (int rt = rt_base; rt < rt_end; ++rt)
                {
                    const auto span = row_grid.tileSpan(rt, 4);
                    switch (span.size())
                    {
                    case 4: consume_rows.template operator()<4>(span.first); break;
                    case 3: consume_rows.template operator()<3>(span.first); break;
                    case 2: consume_rows.template operator()<2>(span.first); break;
                    case 1: consume_rows.template operator()<1>(span.first); break;
                    default: break;
                    }
                }
            };

            if (use_nt_pair)
            {
                alignas(32) float acc0[kTileBatch * 4][8];
                alignas(32) float acc1[kTileBatch * 4][8];
                for (int col0 = 0; col0 < 64; col0 += 16)
                {
                    for (int rt_base = 0; rt_base < num_tiles; rt_base += kTileBatch)
                    {
                        const int rt_end = std::min(num_tiles, rt_base + kTileBatch);
                        for (int kb0 = kb_start; kb0 < kb_end; kb0 += 8)
                        {
                            const int nb = std::min(8, kb_end - kb0);
                            const bool first_k = (kb0 == kb_start);
                            run_strip_tile(col0, kb0, nb, first_k, rt_base, rt_end, acc0, false);
                            run_strip_tile(col0 + 8, kb0, nb, first_k, rt_base, rt_end, acc1, false);
                        }
                        int acc_idx = 0;
                        for (int rt = rt_base; rt < rt_end; ++rt)
                        {
                            const auto span = row_grid.tileSpan(rt, 4);
                            for (int r = 0; r < span.size(); ++r)
                            {
                                float *dst = C_chunk_base + static_cast<std::size_t>(span.first + r) * row_stride + col0;
                                _mm256_stream_ps(dst + 0, _mm256_load_ps(acc0[acc_idx]));
                                _mm256_stream_ps(dst + 8, _mm256_load_ps(acc1[acc_idx]));
                                ++acc_idx;
                            }
                        }
                    }
                }
                _mm_sfence();
                return;
            }

            alignas(32) float acc[kTileBatch * 4][8];
            for (int col = 0; col < n_cols_actual; col += 8)
            {
                for (int rt_base = 0; rt_base < num_tiles; rt_base += kTileBatch)
                {
                    const int rt_end = std::min(num_tiles, rt_base + kTileBatch);
                    for (int kb0 = kb_start; kb0 < kb_end; kb0 += 8)
                    {
                        const int nb = std::min(8, kb_end - kb0);
                        run_strip_tile(col, kb0, nb, kb0 == kb_start, rt_base, rt_end, acc, true);
                    }
                    int acc_idx = 0;
                    for (int rt = rt_base; rt < rt_end; ++rt)
                    {
                        const auto span = row_grid.tileSpan(rt, 4);
                        for (int r = 0; r < span.size(); ++r)
                            storeLiveVecAVX2(C_chunk_base + static_cast<std::size_t>(span.first + r) * row_stride + col,
                                             col, n_cols_actual, _mm256_load_ps(acc[acc_idx++]));
                    }
                }
            }
        }

        // =====================================================================
        // 2. Single-Term Q6_K (enc=2) Decode-Once Superblock L1d Prefill & MoE
        // =====================================================================

        template <bool Ordered, typename RowGrid>
        LLAMINAR_AVX2_CB_EXACT_FP
        inline void projectQ6KPrefillChunkTilePolicyAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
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
            const int K_blocks = packed.blocks_per_row;
            const auto geometry = q6k_detail::q6Geometry(packed);
            const auto *const data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
            const __m256i nibble_mask = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);
            const int num_tiles = row_grid.tiles(4);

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
                                storeLiveVecAVX2(dst + col, col, n_cols_actual, z);
                        }
                    }
                }
                return;
            }

            // Superblock-outer 32-row L1d batch -> 8 strips inner:
            // - acc[32][64] = 8 KiB, shift/scale meta = 3 KiB, w_lo/w_hi = 2 KiB -> fits in 32 KiB L1d!
            // - Hoists activationLowHalfSum & FP16->FP32 activation scale 8x across all 8 strips!
            // - Emits paired 16-col NT stores on wide C outputs (row_stride >= 4096).
            constexpr int kTileBatch = 8; // 8 * 4 = 32 rows
            const int n_strips = (n_cols_actual + 7) / 8;
            const bool use_nt_pair = (!accumulate_initial) && (n_cols_actual == 64) &&
                (row_stride >= 4096) && ((row_stride % 16) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(C_chunk_base) & 31u) == 0u);

            alignas(32) float acc[kTileBatch * 4][64];
            alignas(32) int low_shift[kTileBatch * 4][8];
            alignas(32) int high_shift[kTileBatch * 4][8];
            alignas(32) float act_scale[kTileBatch * 4][8];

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
                for (int ri = 0; ri < batch_rows; ++ri)
                {
                    const float *src = C_chunk_base + static_cast<std::size_t>(row_indices[ri]) * row_stride;
                    for (int s = 0; s < n_strips; ++s)
                        _mm256_store_ps(acc[ri] + s * 8, loadLiveVecAVX2(src + s * 8, s * 8, n_cols_actual, accumulate_initial));
                }
                for (int first = kb_start; first < kb_end;)
                {
                    const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                    const int nb = last - first;
                    // Hoist activation half-sums and scales ONCE across all 8 strips!
                    for (int ri = 0; ri < batch_rows; ++ri)
                    {
                        const Q8_1Block *ap = A_q8_all + static_cast<std::size_t>(row_indices[ri]) * K_blocks + first;
                        for (int t = 0; t < nb; ++t)
                        {
                            const int ls = q6k_detail::activationLowHalfSum(ap[t]);
                            low_shift[ri][t] = ls << 5;
                            high_shift[ri][t] = (static_cast<int>(ap[t].sum_qs) - ls) << 5;
                            act_scale[ri][t] = nativeQuantisedFP16ScaleToFP32(ap[t].d);
                        }
                    }
                    const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
                    const auto *sb_unit0 = data + geometry.blockOffset(0, first);
                    for (int s = 0; s < n_strips; ++s)
                    {
                        const int col = s * 8;
                        const int z = s / 2;
                        const int z_half = s % 2;
                        alignas(32) uint8_t w_lo[8][4][32];
                        alignas(32) uint8_t w_hi[8][4][32];
                        alignas(32) float sc_lo[8][8];
                        alignas(32) float sc_hi[8][8];
                        const __m256 base = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(bases + col)));
                        const auto *unit = sb_unit0;
                        for (int t = 0; t < nb; ++t, unit += geometry.block_stride)
                        {
                            const uint8_t *const nb_p = unit + z * 64 + z_half * 32;
                            const uint8_t *const hb_p = unit + 1024 + z * 16;
                            for (int g = 0; g < 4; ++g)
                            {
                                const __m256i raw = _mm256_load_si256(reinterpret_cast<const __m256i *>(nb_p + g * 256));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(w_lo[t][g]),
                                    _mm256_or_si256(_mm256_and_si256(raw, nibble_mask),
                                                    q6k_detail::expandHighBitplanesAVX2(hb_p + g * 64, z_half)));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(w_hi[t][g]),
                                    _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), nibble_mask),
                                                    q6k_detail::expandHighBitplanesAVX2(hb_p + (g + 4) * 64, z_half)));
                            }
                            const auto *coeffs = reinterpret_cast<const std::uint16_t *>(unit + 1536) + col;
                            const __m256i words = _mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<const __m128i *>(coeffs)));
                            _mm256_store_ps(sc_lo[t], _mm256_mul_ps(base, _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(words, 24), 24))));
                            _mm256_store_ps(sc_hi[t], _mm256_mul_ps(base, _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(words, 16), 24))));
                        }

                        auto consume_rows = [&]<std::size_t R>(int ri0) noexcept {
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
                                alignas(32) int32_t dl_buf[R][8];
                                {
                                    __m256i d0[R];
                                    const __m256i wl0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][0]));
                                    const __m256i wl1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][1]));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r)
                                        d0[r] = _mm256_madd_epi16(_mm256_add_epi16(
                                            _mm256_maddubs_epi16(wl0, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 0))),
                                            _mm256_maddubs_epi16(wl1, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 4)))), ones16);
                                    const __m256i wl2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][2]));
                                    const __m256i wl3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][3]));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r)
                                        _mm256_store_si256(reinterpret_cast<__m256i *>(dl_buf[r]), _mm256_add_epi32(d0[r], _mm256_madd_epi16(_mm256_add_epi16(
                                            _mm256_maddubs_epi16(wl2, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 8))),
                                            _mm256_maddubs_epi16(wl3, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 12)))), ones16)));
                                }
                                __m256i dh[R];
                                {
                                    __m256i d0[R];
                                    const __m256i wh0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][0]));
                                    const __m256i wh1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][1]));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r)
                                        d0[r] = _mm256_madd_epi16(_mm256_add_epi16(
                                            _mm256_maddubs_epi16(wh0, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 16))),
                                            _mm256_maddubs_epi16(wh1, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 20)))), ones16);
                                    const __m256i wh2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][2]));
                                    const __m256i wh3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][3]));
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r)
                                        dh[r] = _mm256_add_epi32(d0[r], _mm256_madd_epi16(_mm256_add_epi16(
                                            _mm256_maddubs_epi16(wh2, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 24))),
                                            _mm256_maddubs_epi16(wh3, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 28)))), ones16));
                                }
                                const __m256 sl = _mm256_load_ps(sc_lo[t]);
                                const __m256 sh = _mm256_load_ps(sc_hi[t]);
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < R; ++r)
                                {
                                    const int rr = ri0 + static_cast<int>(r);
                                    const __m256 cl = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                                        _mm256_load_si256(reinterpret_cast<const __m256i *>(dl_buf[r])),
                                        _mm256_set1_epi32(low_shift[rr][t])));
                                    const __m256 ch = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                                        dh[r], _mm256_set1_epi32(high_shift[rr][t])));
                                    const __m256 contrib = _mm256_mul_ps(_mm256_set1_ps(act_scale[rr][t]),
                                        _mm256_add_ps(_mm256_mul_ps(sl, cl), _mm256_mul_ps(sh, ch)));
                                    _mm256_store_ps(fp_buf[r], q6k_detail::accumulateQ6AVX2<Ordered>(_mm256_load_ps(fp_buf[r]), contrib));
                                }
                            }
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                                _mm256_store_ps(acc[ri0 + static_cast<int>(r)] + col, _mm256_load_ps(fp_buf[r]));
                        };
                        int ri = 0;
                        for (; ri + 4 <= batch_rows; ri += 4) consume_rows.template operator()<4>(ri);
                        if (ri + 3 <= batch_rows) { consume_rows.template operator()<3>(ri); ri += 3; }
                        if (ri + 2 <= batch_rows) { consume_rows.template operator()<2>(ri); ri += 2; }
                        if (ri < batch_rows) consume_rows.template operator()<1>(ri);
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
                            storeLiveVecAVX2(dst + s * 8, s * 8, n_cols_actual, _mm256_load_ps(acc[ri] + s * 8));
                    }
                }
            }
            if (use_nt_pair)
                _mm_sfence();
        }

        template <bool Ordered>
        LLAMINAR_AVX2_CB_EXACT_FP
        inline void projectQ6KStripChunkOrderedPolicyAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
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
            const auto geometry = q6k_detail::q6Geometry(packed);
            const auto *const data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
            const __m256i nibble_mask = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);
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
                            else if constexpr (Ordered)
                                for (int s = 0; s < 8; ++s)
                                    _mm256_storeu_ps(dst + s * 8, addOrderedAVX2(_mm256_loadu_ps(dst + s * 8), _mm256_setzero_ps()));
                        }
                        continue;
                    }
                    // Superblock-outer -> strip-inner: each 8-block superblock (13.4 KiB)
                    // streams ONCE from DRAM into L1d, precomputes activation shifts/scales
                    // ONCE across all 8 strips, and decodes each strip ONCE across all rows.
                    for (int first = p_first; first < p_last;)
                    {
                        const int last = std::min(p_last, static_cast<int>(geometry.superblockEnd(first)));
                        const int nb = last - first;
                        const bool is_first_sb = (first == p_first);
                        int low_shift[kMaxRows][8];
                        int high_shift[kMaxRows][8];
                        float act_scale[kMaxRows][8];
                        for (int r = 0; r < nr; ++r)
                        {
                            const Q8_1Block *ap = row_ptrs[row_base + r] + first;
                            for (int t = 0; t < nb; ++t)
                            {
                                const int ls = q6k_detail::activationLowHalfSum(ap[t]);
                                low_shift[r][t] = ls << 5;
                                high_shift[r][t] = (static_cast<int>(ap[t].sum_qs) - ls) << 5;
                                act_scale[r][t] = nativeQuantisedFP16ScaleToFP32(ap[t].d);
                            }
                        }
                        const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
                        const auto *sb_unit0 = data + geometry.blockOffset(0, first);
                        for (int s = 0; s < 8; ++s)
                        {
                            const int col = s * 8;
                            const int z = s / 2;
                            const int z_half = s % 2;
                            alignas(32) uint8_t w_lo[8][4][32];
                            alignas(32) uint8_t w_hi[8][4][32];
                            alignas(32) float sc_lo[8][8];
                            alignas(32) float sc_hi[8][8];
                            const __m256 base = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(bases + col)));
                            const auto *unit = sb_unit0;
                            for (int t = 0; t < nb; ++t, unit += geometry.block_stride)
                            {
                                const uint8_t *const nb_p = unit + z * 64 + z_half * 32;
                                const uint8_t *const hb_p = unit + 1024 + z * 16;
                                for (int g = 0; g < 4; ++g)
                                {
                                    const __m256i raw = _mm256_load_si256(reinterpret_cast<const __m256i *>(nb_p + g * 256));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(w_lo[t][g]),
                                        _mm256_or_si256(_mm256_and_si256(raw, nibble_mask),
                                                        q6k_detail::expandHighBitplanesAVX2(hb_p + g * 64, z_half)));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(w_hi[t][g]),
                                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), nibble_mask),
                                                        q6k_detail::expandHighBitplanesAVX2(hb_p + (g + 4) * 64, z_half)));
                                }
                                const auto *coeffs = reinterpret_cast<const std::uint16_t *>(unit + 1536) + col;
                                const __m256i words = _mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<const __m128i *>(coeffs)));
                                _mm256_store_ps(sc_lo[t], _mm256_mul_ps(base, _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(words, 24), 24))));
                                _mm256_store_ps(sc_hi[t], _mm256_mul_ps(base, _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(words, 16), 24))));
                            }
                            auto consume = [&]<std::size_t R>(int r0) noexcept {
                                alignas(32) float fp_buf[R][8];
                                const Q8_1Block *a_rows[R];
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < R; ++r)
                                {
                                    float *p_dst = (kt == 0) ? (out_buf[row_base + r0 + r] + col) : (part_buf[r0 + r] + col);
                                    _mm256_store_ps(fp_buf[r], is_first_sb ? _mm256_setzero_ps() : _mm256_loadu_ps(p_dst));
                                    a_rows[r] = row_ptrs[row_base + r0 + r] + first;
                                }
                                for (int t = 0; t < nb; ++t)
                                {
                                    alignas(32) int32_t dl_buf[R][8];
                                    {
                                        __m256i d0[R];
                                        const __m256i wl0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][0]));
                                        const __m256i wl1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][1]));
#pragma GCC unroll 4
                                        for (std::size_t r = 0; r < R; ++r)
                                            d0[r] = _mm256_madd_epi16(_mm256_add_epi16(
                                                _mm256_maddubs_epi16(wl0, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 0))),
                                                _mm256_maddubs_epi16(wl1, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 4)))), ones16);
                                        const __m256i wl2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][2]));
                                        const __m256i wl3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_lo[t][3]));
#pragma GCC unroll 4
                                        for (std::size_t r = 0; r < R; ++r)
                                            _mm256_store_si256(reinterpret_cast<__m256i *>(dl_buf[r]), _mm256_add_epi32(d0[r], _mm256_madd_epi16(_mm256_add_epi16(
                                                _mm256_maddubs_epi16(wl2, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 8))),
                                                _mm256_maddubs_epi16(wl3, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 12)))), ones16)));
                                    }
                                    __m256i dh[R];
                                    {
                                        __m256i d0[R];
                                        const __m256i wh0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][0]));
                                        const __m256i wh1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][1]));
#pragma GCC unroll 4
                                        for (std::size_t r = 0; r < R; ++r)
                                            d0[r] = _mm256_madd_epi16(_mm256_add_epi16(
                                                _mm256_maddubs_epi16(wh0, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 16))),
                                                _mm256_maddubs_epi16(wh1, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 20)))), ones16);
                                        const __m256i wh2 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][2]));
                                        const __m256i wh3 = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_hi[t][3]));
#pragma GCC unroll 4
                                        for (std::size_t r = 0; r < R; ++r)
                                            dh[r] = _mm256_add_epi32(d0[r], _mm256_madd_epi16(_mm256_add_epi16(
                                                _mm256_maddubs_epi16(wh2, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 24))),
                                                _mm256_maddubs_epi16(wh3, _mm256_set1_epi32(q6k_detail::packSignedActivationWord(a_rows[r][t], 28)))), ones16));
                                    }
                                    const __m256 sl = _mm256_load_ps(sc_lo[t]);
                                    const __m256 sh = _mm256_load_ps(sc_hi[t]);
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r)
                                    {
                                        const int rr = r0 + static_cast<int>(r);
                                        const __m256 cl = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                                            _mm256_load_si256(reinterpret_cast<const __m256i *>(dl_buf[r])),
                                            _mm256_set1_epi32(low_shift[rr][t])));
                                        const __m256 ch = _mm256_cvtepi32_ps(_mm256_sub_epi32(
                                            dh[r], _mm256_set1_epi32(high_shift[rr][t])));
                                        const __m256 contrib = _mm256_mul_ps(_mm256_set1_ps(act_scale[rr][t]),
                                            _mm256_add_ps(_mm256_mul_ps(sl, cl), _mm256_mul_ps(sh, ch)));
                                        _mm256_store_ps(fp_buf[r], q6k_detail::accumulateQ6AVX2<Ordered>(_mm256_load_ps(fp_buf[r]), contrib));
                                    }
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
                                _mm256_storeu_ps(dst + s * 8,
                                    Ordered ? addOrderedAVX2(prev, cur) : _mm256_add_ps(prev, cur));
                            }
                        }
                    }
                }
            }
        }

        // =====================================================================
        // 3. Q5_0 & Q5_1 (enc=7) Decode-Once 8-Block L1d Prefill & MoE
        // =====================================================================

        template <bool Asymmetric, CPUProjectionNumericalPolicy Policy, typename RowGrid>
        inline void projectQ5PrefillChunkTilePolicyAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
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
            const int K_blocks = packed.blocks_per_row;
            const std::size_t stride = static_cast<std::size_t>(packed.interleaved_block_stride);
            const uint8_t *const chunk_base = packed.interleavedBase() +
                static_cast<std::size_t>(chunk) * static_cast<std::size_t>(K_blocks) * stride;
            const int num_tiles = row_grid.tiles(4);
            const __m256i ones16 = _mm256_set1_epi16(1);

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
                                storeLiveVecAVX2(dst + col, col, n_cols_actual, z);
                        }
                    }
                }
                return;
            }

            constexpr int kTileBatch = 64;
            const bool use_nt_pair = (!accumulate_initial) && (n_cols_actual == 64) &&
                (row_stride >= 4096) && ((row_stride % 16) == 0) &&
                ((reinterpret_cast<std::uintptr_t>(C_chunk_base) & 31u) == 0u);

            auto run_strip_tile = [&](int col, int kb0, int nb, bool first_k, int rt_base, int rt_end,
                                      float (*acc_buf)[8], bool load_from_c) noexcept {
                alignas(32) uint8_t w_panel[8][8][32];
                alignas(32) float sc_panel[8][8];
                alignas(32) float mn_panel[8][8];
                for (int t = 0; t < nb; ++t)
                {
                    const uint8_t *const u = chunk_base + static_cast<std::size_t>(kb0 + t) * stride;
                    const __m256i fifth = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(u + Q5NativePayload::fifthOffset(0, col)));
                    auto dec = [&]<int G>() noexcept {
                        const auto [lo, hi] = q5::decodeGroup8<G, true>(u, col, fifth);
                        _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[t][G]), lo);
                        _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[t][G + 4]), hi);
                    };
                    dec.template operator()<0>();
                    dec.template operator()<1>();
                    dec.template operator()<2>();
                    dec.template operator()<3>();
                    const auto *d = reinterpret_cast<const std::uint16_t *>(u + Q5NativePayload::bytes) + col;
                    _mm256_store_ps(sc_panel[t], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(d))));
                    if constexpr (Asymmetric)
                        _mm256_store_ps(mn_panel[t], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(d + 64))));
                }
                int acc_idx = 0;
                auto consume_rows = [&]<std::size_t R>(int r0) noexcept {
                    alignas(32) float fp_buf[R][8];
                    const Q8_1Block *a_rows[R];
#pragma GCC unroll 4
                    for (std::size_t r = 0; r < R; ++r)
                    {
                        const __m256 init = first_k
                            ? (load_from_c ? loadLiveVecAVX2(
                                C_chunk_base + static_cast<std::size_t>(r0 + r) * row_stride + col,
                                col, n_cols_actual, accumulate_initial) : _mm256_setzero_ps())
                            : _mm256_load_ps(acc_buf[acc_idx + static_cast<int>(r)]);
                        _mm256_store_ps(fp_buf[r], init);
                        a_rows[r] = A_q8_all + static_cast<std::size_t>(r0 + r) * K_blocks + kb0;
                    }
                    for (int t = 0; t < nb; ++t)
                    {
                        alignas(32) int32_t dlo[R][8];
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
                                const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < R; ++r)
                                    s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                        w, _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4))));
                            }
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dlo[r]), _mm256_madd_epi16(s16[r], ones16));
                        }
                        __m256i s16[R];
#pragma GCC unroll 4
                        for (std::size_t r = 0; r < R; ++r) s16[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (int g = 4; g < 8; ++g)
                        {
                            const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                                s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                    w, _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4))));
                        }
                        const __m256 sc = _mm256_load_ps(sc_panel[t]);
                        [[maybe_unused]] const __m256 mn = Asymmetric ? _mm256_load_ps(mn_panel[t]) : _mm256_setzero_ps();
#pragma GCC unroll 4
                        for (std::size_t r = 0; r < R; ++r)
                        {
                            const Q8_1Block &act = a_rows[r][t];
                            __m256i dot = _mm256_add_epi32(
                                _mm256_load_si256(reinterpret_cast<const __m256i *>(dlo[r])),
                                _mm256_madd_epi16(s16[r], ones16));
                            const float as = nativeQuantisedFP16ScaleToFP32(act.d);
                            if constexpr (Asymmetric)
                                _mm256_store_ps(fp_buf[r], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(fp_buf[r]), dot, sc, act.sum_qs, mn, as));
                            else
                            {
                                dot = _mm256_sub_epi32(dot, _mm256_set1_epi32(16 * q5::sumQ8(act.qs)));
                                _mm256_store_ps(fp_buf[r], accumulateSingleScaleBlockAVX2Static<Policy>(
                                    _mm256_load_ps(fp_buf[r]), dot, sc, as));
                            }
                        }
                    }
#pragma GCC unroll 4
                    for (std::size_t r = 0; r < R; ++r)
                        _mm256_store_ps(acc_buf[acc_idx + static_cast<int>(r)], _mm256_load_ps(fp_buf[r]));
                    acc_idx += static_cast<int>(R);
                };
                for (int rt = rt_base; rt < rt_end; ++rt)
                {
                    const auto span = row_grid.tileSpan(rt, 4);
                    switch (span.size())
                    {
                    case 4: consume_rows.template operator()<4>(span.first); break;
                    case 3: consume_rows.template operator()<3>(span.first); break;
                    case 2: consume_rows.template operator()<2>(span.first); break;
                    case 1: consume_rows.template operator()<1>(span.first); break;
                    default: break;
                    }
                }
            };

            if (use_nt_pair)
            {
                alignas(32) float acc0[kTileBatch * 4][8];
                alignas(32) float acc1[kTileBatch * 4][8];
                for (int col0 = 0; col0 < 64; col0 += 16)
                {
                    for (int rt_base = 0; rt_base < num_tiles; rt_base += kTileBatch)
                    {
                        const int rt_end = std::min(num_tiles, rt_base + kTileBatch);
                        for (int kb0 = kb_start; kb0 < kb_end; kb0 += 8)
                        {
                            const int nb = std::min(8, kb_end - kb0);
                            const bool first_k = (kb0 == kb_start);
                            run_strip_tile(col0, kb0, nb, first_k, rt_base, rt_end, acc0, false);
                            run_strip_tile(col0 + 8, kb0, nb, first_k, rt_base, rt_end, acc1, false);
                        }
                        int acc_idx = 0;
                        for (int rt = rt_base; rt < rt_end; ++rt)
                        {
                            const auto span = row_grid.tileSpan(rt, 4);
                            for (int r = 0; r < span.size(); ++r)
                            {
                                float *dst = C_chunk_base + static_cast<std::size_t>(span.first + r) * row_stride + col0;
                                _mm256_stream_ps(dst + 0, _mm256_load_ps(acc0[acc_idx]));
                                _mm256_stream_ps(dst + 8, _mm256_load_ps(acc1[acc_idx]));
                                ++acc_idx;
                            }
                        }
                    }
                }
                _mm_sfence();
                return;
            }

            alignas(32) float acc[kTileBatch * 4][8];
            for (int col = 0; col < n_cols_actual; col += 8)
            {
                for (int rt_base = 0; rt_base < num_tiles; rt_base += kTileBatch)
                {
                    const int rt_end = std::min(num_tiles, rt_base + kTileBatch);
                    for (int kb0 = kb_start; kb0 < kb_end; kb0 += 8)
                    {
                        const int nb = std::min(8, kb_end - kb0);
                        run_strip_tile(col, kb0, nb, kb0 == kb_start, rt_base, rt_end, acc, true);
                    }
                    int acc_idx = 0;
                    for (int rt = rt_base; rt < rt_end; ++rt)
                    {
                        const auto span = row_grid.tileSpan(rt, 4);
                        for (int r = 0; r < span.size(); ++r)
                            storeLiveVecAVX2(C_chunk_base + static_cast<std::size_t>(span.first + r) * row_stride + col,
                                             col, n_cols_actual, _mm256_load_ps(acc[acc_idx++]));
                    }
                }
            }
        }

        template <bool Asymmetric, CPUProjectionNumericalPolicy Policy>
        inline void projectQ5StripChunkOrderedPolicyAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[64],
            int chunk,
            int kb_start,
            int kb_end,
            int k_tiles,
            int bpt) noexcept
        {
            const std::size_t stride = static_cast<std::size_t>(packed.interleaved_block_stride);
            const uint8_t *const chunk_base = packed.interleavedBase() +
                static_cast<std::size_t>(chunk) * static_cast<std::size_t>(packed.blocks_per_row) * stride;
            const __m256i ones16 = _mm256_set1_epi16(1);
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
                            else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                                for (int s = 0; s < 8; ++s)
                                    _mm256_storeu_ps(dst + s * 8, addOrderedAVX2(_mm256_loadu_ps(dst + s * 8), _mm256_setzero_ps()));
                        }
                        continue;
                    }
                    for (int kb0 = p_first; kb0 < p_last; kb0 += 8)
                    {
                        const int nb = std::min(8, p_last - kb0);
                        const bool is_first = (kb0 == p_first);
                        [[maybe_unused]] int centers[kMaxRows][8];
                        float act_scale[kMaxRows][8];
                        for (int r = 0; r < nr; ++r)
                        {
                            const Q8_1Block *ap = row_ptrs[row_base + r] + kb0;
                            for (int t = 0; t < nb; ++t)
                            {
                                act_scale[r][t] = nativeQuantisedFP16ScaleToFP32(ap[t].d);
                                if constexpr (!Asymmetric)
                                    centers[r][t] = 16 * q5::sumQ8(ap[t].qs);
                            }
                        }
                        for (int s = 0; s < 8; ++s)
                        {
                            const int col = s * 8;
                            alignas(32) uint8_t w_panel[8][8][32];
                            alignas(32) float sc_panel[8][8];
                            alignas(32) float mn_panel[8][8];
                            for (int t = 0; t < nb; ++t)
                            {
                                const uint8_t *const u = chunk_base + static_cast<std::size_t>(kb0 + t) * stride;
                                const __m256i fifth = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i *>(u + Q5NativePayload::fifthOffset(0, col)));
                                auto dec = [&]<int G>() noexcept {
                                    const auto [lo, hi] = q5::decodeGroup8<G, true>(u, col, fifth);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[t][G]), lo);
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[t][G + 4]), hi);
                                };
                                dec.template operator()<0>();
                                dec.template operator()<1>();
                                dec.template operator()<2>();
                                dec.template operator()<3>();
                                const auto *d = reinterpret_cast<const std::uint16_t *>(u + Q5NativePayload::bytes) + col;
                                _mm256_store_ps(sc_panel[t], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(d))));
                                if constexpr (Asymmetric)
                                    _mm256_store_ps(mn_panel[t], _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(d + 64))));
                            }
                            auto consume = [&]<std::size_t R>(int r0) noexcept {
                                alignas(32) float fp_buf[R][8];
                                const Q8_1Block *a_rows[R];
#pragma GCC unroll 4
                                for (std::size_t r = 0; r < R; ++r)
                                {
                                    float *p_dst = (kt == 0) ? (out_buf[row_base + r0 + r] + col) : (part_buf[r0 + r] + col);
                                    _mm256_store_ps(fp_buf[r], is_first ? _mm256_setzero_ps() : _mm256_loadu_ps(p_dst));
                                    a_rows[r] = row_ptrs[row_base + r0 + r] + kb0;
                                }
                                for (int t = 0; t < nb; ++t)
                                {
                                    alignas(32) int32_t dlo[R][8];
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
                                            const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
#pragma GCC unroll 4
                                            for (std::size_t r = 0; r < R; ++r)
                                                s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                                    w, _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4))));
                                        }
#pragma GCC unroll 4
                                        for (std::size_t r = 0; r < R; ++r)
                                            _mm256_store_si256(reinterpret_cast<__m256i *>(dlo[r]), _mm256_madd_epi16(s16[r], ones16));
                                    }
                                    __m256i s16[R];
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r) s16[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                    for (int g = 4; g < 8; ++g)
                                    {
                                        const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
#pragma GCC unroll 4
                                        for (std::size_t r = 0; r < R; ++r)
                                            s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                                w, _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4))));
                                    }
                                    const __m256 sc = _mm256_load_ps(sc_panel[t]);
                                    [[maybe_unused]] const __m256 mn = Asymmetric ? _mm256_load_ps(mn_panel[t]) : _mm256_setzero_ps();
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r)
                                    {
                                        const int rr = r0 + static_cast<int>(r);
                                        __m256i dot = _mm256_add_epi32(
                                            _mm256_load_si256(reinterpret_cast<const __m256i *>(dlo[r])),
                                            _mm256_madd_epi16(s16[r], ones16));
                                        if constexpr (Asymmetric)
                                            _mm256_store_ps(fp_buf[r], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                                _mm256_load_ps(fp_buf[r]), dot, sc, a_rows[r][t].sum_qs, mn, act_scale[rr][t]));
                                        else
                                        {
                                            dot = _mm256_sub_epi32(dot, _mm256_set1_epi32(centers[rr][t]));
                                            _mm256_store_ps(fp_buf[r], accumulateSingleScaleBlockAVX2Static<Policy>(
                                                _mm256_load_ps(fp_buf[r]), dot, sc, act_scale[rr][t]));
                                        }
                                    }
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
                    }
                    if (kt > 0)
                    {
                        for (int r = 0; r < nr; ++r)
                        {
                            float *dst = out_buf[row_base + r];
                            const float *src = part_buf[r];
                            for (int s = 0; s < 8; ++s)
                                _mm256_storeu_ps(dst + s * 8,
                                    foldPartitionAVX2<Policy>(_mm256_loadu_ps(dst + s * 8), _mm256_load_ps(src + s * 8)));
                        }
                    }
                }
            }
        }
        // =====================================================================
        // 4. Q5_K (enc=3, cb=7) Decode-Once Superblock L1d Strip Panel (M >= 3)
        // =====================================================================

        template <CPUProjectionNumericalPolicy Policy>
        inline void projectQ5KStripChunkOrderedPolicyAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *const *row_ptrs,
            int strip_rows,
            float (*out_buf)[64],
            int chunk,
            int kb_start,
            int kb_end,
            int k_tiles,
            int bpt) noexcept
        {
            using Ops = multi_scale::SIMD<8>;
            using I = typename Ops::I;
            using F = typename Ops::F;
            using L = coded_metadata::Lanes<Ops>;
            constexpr auto encoding = CPUNativeQuantisedEncoding::CompactMultiScale;
            constexpr int data_stride = static_cast<int>(preparedDataStride(encoding, 7));
            constexpr std::size_t block_stride = preparedInterleavedBlockStride(encoding, true, 7);
            const auto geometry = preparedBlockGeometry(encoding, true, 7,
                                                        static_cast<std::size_t>(packed.blocks_per_row),
                                                        static_cast<std::size_t>(packed.superblock_phase));
            const uint8_t *const chunk_base = packed.interleavedBase() + static_cast<std::size_t>(chunk) * geometry.rowBytes();
            const __m256i mask0f = _mm256_set1_epi8(0x0F);
            const __m256i q5_shuf = _mm256_setr_epi32(
                0, 0, 0x01010101, 0x01010101, 0x02020202, 0x02020202, 0x03030303, 0x03030303);
            const __m256i q5_masks = _mm256_setr_epi32(
                0x08040201, static_cast<int>(0x80402010u), 0x08040201, static_cast<int>(0x80402010u),
                0x08040201, static_cast<int>(0x80402010u), 0x08040201, static_cast<int>(0x80402010u));
            const __m256i q5_v16 = _mm256_set1_epi8(16);
            const __m256i ones16 = _mm256_set1_epi16(1);
            auto q5_hi_vec = [&](const uint8_t *fifth) noexcept -> __m256i {
                uint32_t pk;
                std::memcpy(&pk, fifth, sizeof(pk));
                const __m256i qh = _mm256_set1_epi32(static_cast<int>(pk));
                const __m256i eq = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(qh, q5_shuf), q5_masks), q5_masks);
                return _mm256_and_si256(eq, q5_v16);
            };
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
                            else if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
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
                        float act_scale[kMaxRows][8];
                        for (int r = 0; r < nr; ++r)
                        {
                            const Q8_1Block *ap = row_ptrs[row_base + r] + first;
                            for (int t = 0; t < nb; ++t)
                                act_scale[r][t] = nativeQuantisedFP16ScaleToFP32(ap[t].d);
                        }
                        const uint8_t *const header = chunk_base + geometry.headerOffset(0, first);
                        const uint8_t *const sb_unit0 = chunk_base + geometry.blockOffset(0, first);
                        for (int s = 0; s < 8; ++s)
                        {
                            const int col = s * 8;
                            alignas(32) uint8_t w_panel[8][8][32];
                            alignas(32) float sc_panel[8][8];
                            alignas(32) float mn_panel[8][8];
                            const I sb_word = L::template superblockWords<7>(header, col);
                            const F sb_d = L::half(sb_word);
                            const F sb_dmin = L::half(sb_word >> 16);
                            const uint8_t *unit = sb_unit0;
                            for (int t = 0; t < nb; ++t, unit += block_stride)
                            {
                                const uint8_t *const nb_p = unit + col * 4;
                                const uint8_t *const fb_p = unit + 1024 + col / 2;
                                for (int g = 0; g < 4; ++g)
                                {
                                    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(nb_p + g * 256));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[t][g]),
                                        _mm256_or_si256(_mm256_and_si256(raw, mask0f), q5_hi_vec(fb_p + 32 * g)));
                                    _mm256_store_si256(reinterpret_cast<__m256i *>(w_panel[t][g + 4]),
                                        _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f), q5_hi_vec(fb_p + 32 * (g + 4))));
                                }
                                const I code = std::bit_cast<I>(_mm256_cvtepu8_epi32(
                                    _mm_loadl_epi64(reinterpret_cast<const __m128i *>(unit + data_stride + col)))) |
                                    (L::nibbles(unit + data_stride + 64, col) << 8);
                                const F scale0 = L::staged(sb_d * L::toFloat(code & 63));
                                const F scale1 = L::staged(-sb_dmin * L::toFloat((code >> 6) & 63));
                                _mm256_store_ps(sc_panel[t], std::bit_cast<__m256>(scale0));
                                _mm256_store_ps(mn_panel[t], std::bit_cast<__m256>(scale1));
                            }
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
                                    alignas(32) int32_t dlo[R][8];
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
                                            const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
#pragma GCC unroll 4
                                            for (std::size_t r = 0; r < R; ++r)
                                                s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                                    w, _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4))));
                                        }
#pragma GCC unroll 4
                                        for (std::size_t r = 0; r < R; ++r)
                                            _mm256_store_si256(reinterpret_cast<__m256i *>(dlo[r]), _mm256_madd_epi16(s16[r], ones16));
                                    }
                                    __m256i s16[R];
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r) s16[r] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                    for (int g = 4; g < 8; ++g)
                                    {
                                        const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(w_panel[t][g]));
#pragma GCC unroll 4
                                        for (std::size_t r = 0; r < R; ++r)
                                            s16[r] = _mm256_add_epi16(s16[r], _mm256_maddubs_epi16(
                                                w, _mm256_set1_epi32(nativeActivationWord(a_rows[r][t], g * 4))));
                                    }
                                    const __m256 sc = _mm256_load_ps(sc_panel[t]);
                                    const __m256 mn = _mm256_load_ps(mn_panel[t]);
#pragma GCC unroll 4
                                    for (std::size_t r = 0; r < R; ++r)
                                    {
                                        const int rr = r0 + static_cast<int>(r);
                                        const __m256i dot = _mm256_add_epi32(
                                            _mm256_load_si256(reinterpret_cast<const __m256i *>(dlo[r])),
                                            _mm256_madd_epi16(s16[r], ones16));
                                        _mm256_store_ps(fp_buf[r], accumulateCorrectedSingleScaleBlockAVX2Static<Policy>(
                                            _mm256_load_ps(fp_buf[r]), dot, sc, a_rows[r][t].sum_qs, mn, act_scale[rr][t]));
                                    }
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
                                _mm256_storeu_ps(dst + s * 8,
                                    foldPartitionAVX2<Policy>(_mm256_loadu_ps(dst + s * 8), _mm256_load_ps(src + s * 8)));
                        }
                    }
                }
            }
        }
    } // namespace avx2_cb_detail

    // =========================================================================
    // Public dispatch wrappers
    // =========================================================================

    template <std::size_t Rows, multi_scale::Reduction Tree = multi_scale::Reduction::Contiguous>
    inline void projectPlainNibbleAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const std::array<const Q8_1Block *, Rows> &a,
        const std::array<float *, Rows> &c,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate,
        __m256i decode_lut,
        int partitions = 1,
        int blocks_per_partition = 0,
        const uint8_t *next_chunk_data = nullptr)
    {
        auto run = [&]<NibbleDotAVX2 D>() {
            if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                avx2_cb_detail::projectPlainNibblePolicyAVX2<D, Rows, Tree, CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                    packed, a, c, chunk, kb_start, kb_end, accumulate, decode_lut, partitions, blocks_per_partition, next_chunk_data);
            else
                avx2_cb_detail::projectPlainNibblePolicyAVX2<D, Rows, Tree, CPUProjectionNumericalPolicy::BackendNative>(
                    packed, a, c, chunk, kb_start, kb_end, accumulate, decode_lut, partitions, blocks_per_partition, next_chunk_data);
        };
        switch (nibbleDotAVX2(packed.codebook_id))
        {
        case NibbleDotAVX2::Linear:    run.template operator()<NibbleDotAVX2::Linear>(); return;
        case NibbleDotAVX2::SmallLUT:  run.template operator()<NibbleDotAVX2::SmallLUT>(); return;
        case NibbleDotAVX2::SignedLUT: run.template operator()<NibbleDotAVX2::SignedLUT>(); return;
        case NibbleDotAVX2::Q2_0:      run.template operator()<NibbleDotAVX2::Q2_0>(); return;
        }
        throw std::logic_error("Invalid NativeQuantised AVX2 plain nibble domain");
    }

    template <typename RowGrid>
    inline void projectPlainNibblePrefillChunkTileToBaseAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_all,
        float *C_chunk_base,
        int chunk,
        int kb_start,
        int kb_end,
        std::size_t row_stride,
        int n_cols_actual,
        bool accumulate_initial,
        const RowGrid &row_grid,
        __m256i decode_lut)
    {
        auto run = [&]<NibbleDotAVX2 D>() {
            if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                avx2_cb_detail::projectPlainNibblePrefillChunkTilePolicyAVX2<D, CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                    packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual,
                    accumulate_initial, row_grid, decode_lut);
            else
                avx2_cb_detail::projectPlainNibblePrefillChunkTilePolicyAVX2<D, CPUProjectionNumericalPolicy::BackendNative>(
                    packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual,
                    accumulate_initial, row_grid, decode_lut);
        };
        switch (nibbleDotAVX2(packed.codebook_id))
        {
        case NibbleDotAVX2::Linear:    run.template operator()<NibbleDotAVX2::Linear>(); return;
        case NibbleDotAVX2::SmallLUT:  run.template operator()<NibbleDotAVX2::SmallLUT>(); return;
        case NibbleDotAVX2::SignedLUT: run.template operator()<NibbleDotAVX2::SignedLUT>(); return;
        case NibbleDotAVX2::Q2_0:      run.template operator()<NibbleDotAVX2::Q2_0>(); return;
        }
        throw std::logic_error("Invalid NativeQuantised AVX2 plain nibble prefill domain");
    }

    template <typename RowGrid>
    inline void projectQ6KPrefillChunkTileToBaseAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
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
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            avx2_cb_detail::projectQ6KPrefillChunkTilePolicyAVX2<true>(
                packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual,
                accumulate_initial, row_grid);
        else
            avx2_cb_detail::projectQ6KPrefillChunkTilePolicyAVX2<false>(
                packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual,
                accumulate_initial, row_grid);
    }

    inline void projectQ6KStripChunkOrderedAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[64],
        int chunk,
        int kb_start,
        int kb_end,
        int k_tiles,
        int bpt) noexcept
    {
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            avx2_cb_detail::projectQ6KStripChunkOrderedPolicyAVX2<true>(
                packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, k_tiles, bpt);
        else
            avx2_cb_detail::projectQ6KStripChunkOrderedPolicyAVX2<false>(
                packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, k_tiles, bpt);
    }

    template <typename RowGrid>
    inline void projectQ5PrefillChunkTileToBaseAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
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
        using Pol = CPUProjectionNumericalPolicy;
        const bool aligned = packed.numerical_policy == Pol::GPUAlignedExpert;
        if (packed.is_asymmetric)
        {
            if (aligned)
                avx2_cb_detail::projectQ5PrefillChunkTilePolicyAVX2<true, Pol::GPUAlignedExpert>(
                    packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual, accumulate_initial, row_grid);
            else
                avx2_cb_detail::projectQ5PrefillChunkTilePolicyAVX2<true, Pol::BackendNative>(
                    packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual, accumulate_initial, row_grid);
        }
        else
        {
            if (aligned)
                avx2_cb_detail::projectQ5PrefillChunkTilePolicyAVX2<false, Pol::GPUAlignedExpert>(
                    packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual, accumulate_initial, row_grid);
            else
                avx2_cb_detail::projectQ5PrefillChunkTilePolicyAVX2<false, Pol::BackendNative>(
                    packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual, accumulate_initial, row_grid);
        }
    }

    inline void projectQ5StripChunkOrderedAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[64],
        int chunk,
        int kb_start,
        int kb_end,
        int k_tiles,
        int bpt) noexcept
    {
        using Pol = CPUProjectionNumericalPolicy;
        const bool aligned = packed.numerical_policy == Pol::GPUAlignedExpert;
        if (packed.is_asymmetric)
        {
            if (aligned)
                avx2_cb_detail::projectQ5StripChunkOrderedPolicyAVX2<true, Pol::GPUAlignedExpert>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, k_tiles, bpt);
            else
                avx2_cb_detail::projectQ5StripChunkOrderedPolicyAVX2<true, Pol::BackendNative>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, k_tiles, bpt);
        }
        else
        {
            if (aligned)
                avx2_cb_detail::projectQ5StripChunkOrderedPolicyAVX2<false, Pol::GPUAlignedExpert>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, k_tiles, bpt);
            else
                avx2_cb_detail::projectQ5StripChunkOrderedPolicyAVX2<false, Pol::BackendNative>(
                    packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, k_tiles, bpt);
        }
    }

    inline void projectQ5KStripChunkOrderedAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *const *row_ptrs,
        int strip_rows,
        float (*out_buf)[64],
        int chunk,
        int kb_start,
        int kb_end,
        int k_tiles,
        int bpt) noexcept
    {
        using Pol = CPUProjectionNumericalPolicy;
        if (packed.numerical_policy == Pol::GPUAlignedExpert)
            avx2_cb_detail::projectQ5KStripChunkOrderedPolicyAVX2<Pol::GPUAlignedExpert>(
                packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, k_tiles, bpt);
        else
            avx2_cb_detail::projectQ5KStripChunkOrderedPolicyAVX2<Pol::BackendNative>(
                packed, row_ptrs, strip_rows, out_buf, chunk, kb_start, kb_end, k_tiles, bpt);
    }

#undef LLAMINAR_AVX2_CB_EXACT_FP
} // namespace llaminar2::cpu::native_quantised

#endif // __AVX2__
