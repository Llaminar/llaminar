/**
 * @file CPUNativeQuantisedQ6Kernels.h
 * @brief Byte-stable native Q6_K decode kernels for CPU NativeQuantised.
 *
 * Q6_K stores each logical 32-value block as two independently scaled groups
 * of sixteen six-bit values.  Expanding those values to a requantized INT8
 * stream makes decode bandwidth-bound at one byte per weight and also discards
 * the original dual-scale arithmetic. Metadata retains the original half base
 * and signed coefficients without narrowing their products. These kernels consume the packed
 * six-bit representation directly for AVX-512 VNNI and AVX2-emulated VNNI.
 *
 * Serial M=1 and grouped MTP verification call the same templated primitive.
 * Grouping changes only how many independent row accumulators reuse each
 * decoded weight vector; every row retains the following fixed contribution
 * order for each logical K block:
 *
 * @code
 * dot_term    = scale_low * dot_low + scale_high * dot_high;
 * contribution = activation_scale * dot_term;
 * output      = output + contribution;
 * @endcode
 *
 * The VNNI operands are intentionally reversed from the older expanded-INT8
 * kernel.  Unsigned raw Q6 values multiply signed Q8_1 activations, followed
 * by a common `32 * activation_half_sum` centering correction.  This removes
 * all per-column compensation bytes. Each block holds 1536 payload bytes
 * and 128 coefficient bytes; 128 base bytes serve the entire superblock.
 *
 * `output + contribution` is the running K accumulation. For a GPU-aligned
 * expert it is also the device tree's ordered partition fold whenever every
 * partition is one block (K <= 16 blocks, where the tree calls these kernels
 * for the whole K range), so its NaN precedence is part of the contract: the
 * earlier block's NaN must win. A plain vector `+` lets the compiler choose
 * the VADDPS source order, and GCC 14 put the later contribution first in the
 * second row of the AVX2 two-row tile (and in AVX-512 row tiles), publishing
 * the later NaN. The GPU-aligned instantiations (`Ordered = true`) therefore
 * accumulate through addOrderedAVX2()/addOrderedAVX512(); backend-native
 * instantiations keep the unchanged plain `+` program. Finite results are
 * identical either way.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>

#include <immintrin.h>

#include "CPUNativeQuantisedAVX2CachePlan.h"
#include "CPUNativeQuantisedAVX512CachePlan.h"
#include "CPUNativeQuantisedContributionContract.h"
#include "CPUNativeQuantisedFP16.h"
#include "CPUNativeQuantisedWeightPacker.h"
#include "VNNIEmulation.h"

namespace llaminar2::cpu::native_quantised
{
#if defined(__GNUC__) && !defined(__clang__)
    /** Keep serial decode arithmetic intact under the global fast-math flags. */
#define LLAMINAR_Q6K_EXACT_FP                                                  \
    __attribute__((optimize("fp-contract=off", "no-associative-math")))
#else
#define LLAMINAR_Q6K_EXACT_FP
#endif

    namespace q6k_detail
    {
        /** @brief Bind coded Q6_K geometry once before traversing K.
         * @param blocks Admitted number of logical K blocks in a prepared chunk row.
         * @return Canonical geometry with fixed Q6_K strides and a clamped final header.
         */
        inline CPUNativeQuantisedBlockGeometry q6Geometry(int blocks, std::uint8_t phase = 0u) noexcept
        {
            constexpr auto encoding = CPUNativeQuantisedEncoding::Q6KNativeDualScale;
            return {preparedInterleavedBlockStride(encoding, true, 8),
                preparedSuperblockHeaderBytes(encoding, 8), static_cast<std::size_t>(blocks),
                static_cast<std::size_t>(phase & 7u)};
        }

        inline CPUNativeQuantisedBlockGeometry q6Geometry(
            const CPUNativeQuantisedPackedWeights &packed) noexcept
        {
            return q6Geometry(packed.blocks_per_row, packed.superblock_phase);
        }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        /** @brief Exact original Q6_K factors for sixteen output columns. */
        struct SourceScalesAVX512
        {
            __m512 low;  ///< First sixteen source weights' factor.
            __m512 high; ///< Last sixteen source weights' factor.
        };

        /**
         * @brief Read 16 Q6_K source-scale pairs from the coded planes.
         * @param bases Aligned FP16 bases from the superblock header.
         * @param coefficients Aligned packed coefficient pairs from the block.
         * @return Exact FP32 factors for the low and high 16-weight dots.
         */
        LLAMINAR_Q6K_EXACT_FP inline SourceScalesAVX512 sourceScalesAVX512(
            const uint16_t *bases, const uint16_t *coefficients) noexcept
        {
            const __m512 base = _mm512_cvtph_ps(_mm256_load_si256(
                reinterpret_cast<const __m256i *>(bases)));
            const __m512i words = _mm512_cvtepu16_epi32(_mm256_load_si256(
                reinterpret_cast<const __m256i *>(coefficients)));
            const __m512 low = _mm512_cvtepi32_ps(_mm512_srai_epi32(
                _mm512_slli_epi32(words, 24), 24));
            const __m512 high = _mm512_cvtepi32_ps(_mm512_srai_epi32(
                _mm512_slli_epi32(words, 16), 24));
            return {_mm512_mul_ps(base, low), _mm512_mul_ps(base, high)};
        }
#endif
#if defined(__AVX2__)
        /** @brief Exact original Q6_K factors for eight output columns. */
        struct SourceScalesAVX256
        {
            __m256 low;  ///< First sixteen source weights' factor.
            __m256 high; ///< Last sixteen source weights' factor.
        };
#endif

        /** @brief Pack four signed activation bytes without changing their bits. */
        inline int32_t packSignedActivationWord(
            const Q8_1Block &block, int base_index) noexcept
        {
            int32_t packed_word = 0;
            std::memcpy(&packed_word, block.qs + base_index, sizeof(packed_word));
            return packed_word;
        }

        /**
         * @brief Sum the first sixteen signed activation bytes exactly.
         *
         * Q6_K owns one scale for each sixteen-value half.  Q8_1 stores only
         * the total 32-value sum, so the low-half sum is recovered with one
         * fixed SIMD reduction and the high-half sum is `sum_qs - low`.  The
         * reduction is integer-only and therefore identical across AVX2 and
         * AVX-512 execution.
         */
        inline int activationLowHalfSum(const Q8_1Block &block) noexcept
        {
            const __m128i values = _mm_loadu_si128(
                reinterpret_cast<const __m128i *>(block.qs));
            const __m128i byte_ones = _mm_set1_epi8(1);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
            /*
             * Unsigned one times signed activation byte produces four exact
             * signed INT32 partial sums.  Besides replacing PMADDUBSW plus
             * PMADDWD, this needs one fewer persistent SIMD constant in the
             * register-constrained grouped Q6 kernels.
             */
            const __m128i quad_sums = _mm_dpbusd_epi32(
                _mm_setzero_si128(), byte_ones, values);
#else
            const __m128i pair_sums = _mm_maddubs_epi16(byte_ones, values);
            const __m128i word_ones = _mm_set1_epi16(1);
            const __m128i quad_sums = _mm_madd_epi16(pair_sums, word_ones);
#endif
            const __m128i pair_totals = _mm_hadd_epi32(quad_sums, quad_sums);
            const __m128i total = _mm_hadd_epi32(pair_totals, pair_totals);
            return _mm_cvtsi128_si32(total);
        }

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        /**
         * @brief Merge two Q6 high-bit planes into decoded low nibbles.
         *
         * Each mask bit addresses the corresponding byte in the VNNI vector.
         * The low nibble is known to be in `[0, 15]`, so masked additions of
         * sixteen and thirty-two are bit-identical to OR-ing materialized bit
         * vectors.  Updating the decode vector in place avoids keeping two
         * extra ZMM temporaries live beside grouped dot accumulators.
         *
         * @param low_nibbles Sixty-four decoded values containing bits 0..3.
         * @param source Two consecutive sixty-four-bit masks for bits 4 and 5.
         * @return Fully decoded unsigned Q6 values in the range `[0, 63]`.
         */
        inline __m512i mergeHighBitplanesAVX512(
            __m512i low_nibbles,
            const uint8_t *source) noexcept
        {
            uint64_t low_mask = 0;
            uint64_t high_mask = 0;
            std::memcpy(&low_mask, source, sizeof(low_mask));
            std::memcpy(
                &high_mask, source + sizeof(low_mask), sizeof(high_mask));
            low_nibbles = _mm512_mask_add_epi8(
                low_nibbles,
                static_cast<__mmask64>(low_mask),
                low_nibbles,
                _mm512_set1_epi8(0x10));
            return _mm512_mask_add_epi8(
                low_nibbles,
                static_cast<__mmask64>(high_mask),
                low_nibbles,
                _mm512_set1_epi8(0x20));
        }

        /**
         * @brief Append one block contribution to an AVX-512 Q6 accumulator.
         * @tparam Ordered GPU-aligned operand order (earlier accumulator as VADDPS source one).
         * @param accumulator Running FP32 output for sixteen columns.
         * @param contribution This block's rounded contribution.
         * @return The rounded sum; with @p Ordered the earlier NaN payload wins.
         */
        template <bool Ordered>
        [[gnu::always_inline]] inline __m512 accumulateQ6AVX512(__m512 accumulator, __m512 contribution) noexcept
        {
            if constexpr (Ordered)
                return addOrderedAVX512(accumulator, contribution);
            else
                return _mm512_add_ps(accumulator, contribution);
        }
#endif

        /**
         * @brief Append one block contribution to an AVX2 Q6 accumulator.
         * @tparam Ordered GPU-aligned operand order (earlier accumulator as VADDPS source one).
         * @param accumulator Running FP32 output for eight columns.
         * @param contribution This block's rounded contribution.
         * @return The rounded sum; with @p Ordered the earlier NaN payload wins.
         * @details In an AVX-512VL build (the AVX2 kernels then serve a forced
         * AVX2 runtime) the ordered add is the same VADDPS with the same source
         * order (accumulator as source one), written in place into the
         * accumulator and free to name ymm16..ymm31 (EVEX encoding), as
         * addOrderedAVX512() may. With addOrderedAVX2() GCC 14 reloaded a
         * spilled constant once more per block and row in the two-row tile;
         * this form keeps that tile's frame accesses equal to the plain-`+`
         * program's.
         */
        template <bool Ordered>
        [[gnu::always_inline]] inline __m256 accumulateQ6AVX2(__m256 accumulator, __m256 contribution) noexcept
        {
            if constexpr (Ordered)
            {
#if defined(__AVX512VL__) && (defined(__GNUC__) || defined(__clang__))
                asm("vaddps {%1, %0, %0|%0, %0, %1}" : "+v"(accumulator) : "v"(contribution));
                return accumulator;
#else
                return addOrderedAVX2(accumulator, contribution);
#endif
            }
            else
                return _mm256_add_ps(accumulator, contribution);
        }
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)

        /**
         * @brief Apply one native-Q6 K-block contribution to one output vector.
         *
         * The helper is shared by the explicit three- and four-row kernels so
         * their floating-point expression remains textually identical to the
         * serial kernel.  Keeping this operation as a force-inlined leaf also
         * shortens the lifetime of corrected dot and scale temporaries; the
         * persistent output accumulator can remain in a ZMM register across
         * the complete increasing-K loop.
         *
         * @param accumulator Running FP32 output for sixteen columns.
         * @param dot_low Raw unsigned-Q6/signed-Q8 dot for values 0..15.
         * @param dot_high Raw unsigned-Q6/signed-Q8 dot for values 16..31.
         * @param activation Source Q8_1 activation block for this row and K.
         * @param scale_low Native Q6 scale for values 0..15.
         * @param scale_high Native Q6 scale for values 16..31.
         * @tparam Ordered GPU-aligned accumulation order (accumulateQ6AVX512()).
         * @return Updated accumulator with exactly one K-block contribution.
         */
        template <bool Ordered>
        LLAMINAR_Q6K_EXACT_FP
        inline __m512 addScaledDotsAVX512(
            __m512 accumulator,
            __m512i dot_low,
            __m512i dot_high,
            const Q8_1Block &activation,
            __m512 scale_low,
            __m512 scale_high) noexcept
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const float activation_factor = nativeQuantisedFP16ScaleToFP32(activation.d);
            const int low_sum = activationLowHalfSum(activation);
            const int high_sum =
                static_cast<int>(activation.sum_qs) - low_sum;
            const __m512i corrected_low = _mm512_sub_epi32(
                dot_low,
                _mm512_slli_epi32(_mm512_set1_epi32(low_sum), 5));
            const __m512i corrected_high = _mm512_sub_epi32(
                dot_high,
                _mm512_slli_epi32(_mm512_set1_epi32(high_sum), 5));
            const __m512 low_term = _mm512_mul_ps(
                scale_low, _mm512_cvtepi32_ps(corrected_low));
            const __m512 high_term = _mm512_mul_ps(
                scale_high, _mm512_cvtepi32_ps(corrected_high));
            const __m512 dot_term = _mm512_add_ps(low_term, high_term);
            const __m512 activation_scale = _mm512_set1_ps(activation_factor);
            const __m512 contribution =
                _mm512_mul_ps(activation_scale, dot_term);
            return accumulateQ6AVX512<Ordered>(accumulator, contribution);
        }

        /**
         * @brief Execute one native Q6_K chunk for one to four verifier rows.
         *
         * @tparam Rows Number of independent activation rows sharing weights.
         * @tparam ZSpan Number of sixteen-column vectors kept live together.
         * @param packed Native dual-scale Q6_K prepared weights.
         * @param activations One Q8_1 block stream per row.
         * @param outputs One 64-column output chunk per row.
         * @param chunk Output-column chunk index.
         * @param kb_start First logical K block.
         * @param kb_end One-past-last logical K block.
         * @param accumulate Load existing outputs before adding this K range.
         */
        template <int Rows, int ZSpan, bool Ordered>
        LLAMINAR_Q6K_EXACT_FP
        inline void rowsChunkAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const std::array<const Q8_1Block *, Rows> &activations,
            const std::array<float *, Rows> &outputs,
            int chunk,
            int kb_start,
            int kb_end,
            bool accumulate,
            const std::uint8_t *next_chunk_data = nullptr,
            int stream_end = -1)
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(Rows >= 1 && Rows <= 4);
            static_assert(ZSpan >= 1 && ZSpan <= 4);
            static_assert(4 % ZSpan == 0);
            if (!packed.usesQ6KNativeDualScale())
                throw std::invalid_argument(
                    "Native Q6_K AVX-512 kernel received another packed encoding");

            const int pf_end = (stream_end > kb_end) ? stream_end : kb_end;
            const auto geometry = q6Geometry(packed);
            const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
            const __m512i nibble_mask = _mm512_set1_epi8(0x0F);
            const __m512i center = _mm512_set1_epi32(32);

            if constexpr (Rows == 1 && ZSpan == 4)
            {
                // Fast zero-spill M=1 Q6_K linear-streaming superblock specialization:
                // keeps v16/v32 in ZMM registers across the compact group loop (zero %rsp
                // reloads) while streaming 1664B blocks with cache-adaptive dual-level T1+T0 prefetch.
                __m512 fp0 = accumulate ? _mm512_loadu_ps(outputs[0]) : _mm512_setzero_ps();
                __m512 fp1 = accumulate ? _mm512_loadu_ps(outputs[0] + 16) : _mm512_setzero_ps();
                __m512 fp2 = accumulate ? _mm512_loadu_ps(outputs[0] + 32) : _mm512_setzero_ps();
                __m512 fp3 = accumulate ? _mm512_loadu_ps(outputs[0] + 48) : _mm512_setzero_ps();
                const __m512i v16 = _mm512_set1_epi8(0x10);
                const __m512i v32 = _mm512_set1_epi8(0x20);
                const Q8_1Block *const act0 = activations[0];

                const int bpr = packed.blocks_per_row;
                const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(geometry.block_stride);
                const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(geometry.block_stride);
                const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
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
                for (int kb = kb_start; kb < kb_end;)
                {
                    const int sb_end = std::min(kb_end, static_cast<int>(geometry.superblockEnd(kb)));
                    const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, kb));
                    // Hoist the 4 constant FP16 superblock base conversions once per 8-block superblock
                    // (eliminates 28 redundant memory loads + vcvtph2ps conversions per superblock).
                    const __m512 base0 = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(bases + 0)));
                    const __m512 base1 = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(bases + 16)));
                    const __m512 base2 = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(bases + 32)));
                    const __m512 base3 = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(bases + 48)));

                    for (; kb < sb_end; ++kb)
                    {
                        const auto *unit = data + geometry.blockOffset(0, kb);
                        const char *const pf_t1 = avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                            data, next_chunk_data, geometry, kb, pf_end, bpr, pf_dist);
                        const char *const pf_t0 = use_t1
                            ? avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                                  data, next_chunk_data, geometry, kb, pf_end, bpr, pf_l1)
                            : nullptr;
                        auto prefetch_sb_hdr = [&]<bool IsT1>(int dist) noexcept {
                            const char *nh = nullptr;
                            const int target = kb + dist;
                            if (target < pf_end)
                            {
                                if (((static_cast<std::size_t>(target) + geometry.phase) & 7u) == 0u)
                                    nh = reinterpret_cast<const char *>(data + geometry.headerOffset(0, target));
                            }
                            else if (next_chunk_data != nullptr && target == pf_end)
                            {
                                nh = reinterpret_cast<const char *>(next_chunk_data + geometry.headerOffset(0, 0));
                            }
                            if (nh != nullptr)
                            {
                                if constexpr (IsT1)
                                {
                                    _mm_prefetch(nh, _MM_HINT_T1);
                                    _mm_prefetch(nh + 64, _MM_HINT_T1);
                                }
                                else
                                {
                                    _mm_prefetch(nh, _MM_HINT_T0);
                                    _mm_prefetch(nh + 64, _MM_HINT_T0);
                                }
                            }
                        };
                        if (use_t1)
                        {
                            prefetch_sb_hdr.template operator()<true>(pf_dist);
                            prefetch_sb_hdr.template operator()<false>(pf_l1);
                        }
                        else
                        {
                            prefetch_sb_hdr.template operator()<false>(pf_dist);
                        }
                        const Q8_1Block &activation = act0[kb];
                        __m512i dl0 = _mm512_setzero_si512(), dl1 = _mm512_setzero_si512();
                        __m512i dl2 = _mm512_setzero_si512(), dl3 = _mm512_setzero_si512();
                        __m512i dh0 = _mm512_setzero_si512(), dh1 = _mm512_setzero_si512();
                        __m512i dh2 = _mm512_setzero_si512(), dh3 = _mm512_setzero_si512();

#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (int group = 0; group < 4; ++group)
                        {
                            // Distribute 64B-strided cache-adaptive dual-level T1+T0 prefetches
                            // across all 4 groups (4 nibble lines + 2 high-bit lines per group).
                            const std::size_t goff = static_cast<std::size_t>(group) * 256u;
                            emit_pf(pf_t1, pf_t0, goff + 0u);
                            emit_pf(pf_t1, pf_t0, goff + 64u);
                            emit_pf(pf_t1, pf_t0, goff + 128u);
                            emit_pf(pf_t1, pf_t0, goff + 192u);
                            emit_pf(pf_t1, pf_t0, 1024u + static_cast<std::size_t>(group) * 128u + 0u);
                            emit_pf(pf_t1, pf_t0, 1024u + static_cast<std::size_t>(group) * 128u + 64u);
                            const __m512i a_lo = _mm512_set1_epi32(packSignedActivationWord(activation, group * 4));
                            const __m512i a_hi = _mm512_set1_epi32(packSignedActivationWord(activation, group * 4 + 16));
                            const uint8_t *n_ptr = unit + group * 256;
                            const uint8_t *hl_ptr = unit + 1024 + group * 64;
                            const uint8_t *hh_ptr = unit + 1024 + (group + 4) * 64;

                            auto step = [&](int z, __m512i &dl, __m512i &dh) noexcept {
                                const __m512i raw = _mm512_load_si512(n_ptr + z * 64);
                                uint64_t m0, m1, m2, m3;
                                std::memcpy(&m0, hl_ptr + z * 16, sizeof(m0));
                                std::memcpy(&m1, hl_ptr + z * 16 + 8, sizeof(m1));
                                __m512i wl = _mm512_and_si512(raw, nibble_mask);
                                wl = _mm512_mask_add_epi8(wl, static_cast<__mmask64>(m0), wl, v16);
                                wl = _mm512_mask_add_epi8(wl, static_cast<__mmask64>(m1), wl, v32);
                                dl = _mm512_dpbusd_epi32(dl, wl, a_lo);

                                std::memcpy(&m2, hh_ptr + z * 16, sizeof(m2));
                                std::memcpy(&m3, hh_ptr + z * 16 + 8, sizeof(m3));
                                __m512i wh = _mm512_and_si512(_mm512_srli_epi16(raw, 4), nibble_mask);
                                wh = _mm512_mask_add_epi8(wh, static_cast<__mmask64>(m2), wh, v16);
                                wh = _mm512_mask_add_epi8(wh, static_cast<__mmask64>(m3), wh, v32);
                                dh = _mm512_dpbusd_epi32(dh, wh, a_hi);
                            };
                            step(0, dl0, dh0);
                            step(1, dl1, dh1);
                            step(2, dl2, dh2);
                            step(3, dl3, dh3);
                        }

                        const int low_sum = activationLowHalfSum(activation);
                        const int high_sum = static_cast<int>(activation.sum_qs) - low_sum;
                        const __m512i low_center = _mm512_set1_epi32(low_sum << 5);
                        const __m512i high_center = _mm512_set1_epi32(high_sum << 5);
                        const __m512 act_scale = _mm512_set1_ps(nativeQuantisedFP16ScaleToFP32(activation.d));
                        const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);
                        emit_pf(pf_t1, pf_t0, 1536u);
                        emit_pf(pf_t1, pf_t0, 1600u);

                        auto finish = [&](int z, __m512 base, __m512 &fp, __m512i dl, __m512i dh) noexcept {
                            const __m512i words = _mm512_cvtepu16_epi32(_mm256_load_si256(
                                reinterpret_cast<const __m256i *>(coefficients + z * 16)));
                            const __m512 sl = _mm512_mul_ps(base, _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 24), 24)));
                            const __m512 sh = _mm512_mul_ps(base, _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 16), 24)));
                            const __m512 low_term = _mm512_mul_ps(sl, _mm512_cvtepi32_ps(_mm512_sub_epi32(dl, low_center)));
                            const __m512 high_term = _mm512_mul_ps(sh, _mm512_cvtepi32_ps(_mm512_sub_epi32(dh, high_center)));
                            const __m512 contribution = _mm512_mul_ps(act_scale, _mm512_add_ps(low_term, high_term));
                            fp = accumulateQ6AVX512<Ordered>(fp, contribution);
                        };
                        finish(0, base0, fp0, dl0, dh0);
                        finish(1, base1, fp1, dl1, dh1);
                        finish(2, base2, fp2, dl2, dh2);
                        finish(3, base3, fp3, dl3, dh3);
                    }
                }
                _mm512_storeu_ps(outputs[0], fp0);
                _mm512_storeu_ps(outputs[0] + 16, fp1);
                _mm512_storeu_ps(outputs[0] + 32, fp2);
                _mm512_storeu_ps(outputs[0] + 48, fp3);
                return;
            }

            for (int z_base = 0; z_base < 4; z_base += ZSpan)
            {
                __m512 fp_accumulators[Rows][ZSpan];
                for (int row = 0; row < Rows; ++row)
                {
                    for (int zi = 0; zi < ZSpan; ++zi)
                    {
                        fp_accumulators[row][zi] = accumulate
                            ? _mm512_loadu_ps(
                                  outputs[row] + (z_base + zi) * 16)
                            : _mm512_setzero_ps();
                    }
                }

                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const auto *unit = data + geometry.blockOffset(0, kb);
                    const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);
                    const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, kb));
                    __m512i dot_low[Rows][ZSpan];
                    __m512i dot_high[Rows][ZSpan];
                    for (int row = 0; row < Rows; ++row)
                    {
                        for (int zi = 0; zi < ZSpan; ++zi)
                        {
                            dot_low[row][zi] = _mm512_setzero_si512();
                            dot_high[row][zi] = _mm512_setzero_si512();
                        }
                    }

                    // Unlike the named two-/wide-row kernels, this four-vector
                    // serial tile spills decoded weights when GCC unrolls its
                    // array-shaped dot chains. Retain the compact group loop;
                    // only the measured spill-free specializations unroll it.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (int group = 0; group < 4; ++group)
                    {
                        /*
                         * Keep reusable activation words scalar. Retaining all
                         * row broadcasts beside the dot accumulators exhausts
                         * the ZMM register file at grouped widths and spills
                         * the persistent FP accumulators. The compiler can
                         * retain broadcasts when registers are plentiful or
                         * cheaply rematerialize them immediately before DPBUSD.
                         */
                        int32_t activation_low_words[Rows];
                        int32_t activation_high_words[Rows];
                        for (int row = 0; row < Rows; ++row)
                        {
                            activation_low_words[row] =
                                packSignedActivationWord(
                                    activations[row][kb], group * 4);
                            activation_high_words[row] =
                                packSignedActivationWord(
                                    activations[row][kb], group * 4 + 16);
                        }

                        for (int zi = 0; zi < ZSpan; ++zi)
                        {
                            const int z = z_base + zi;
                            const __m512i raw = _mm512_load_si512(
                                unit + group * 256 + z * 64);
                            const __m512i low_nibbles =
                                _mm512_and_si512(raw, nibble_mask);
                            const __m512i high_nibbles = _mm512_and_si512(
                                _mm512_srli_epi16(raw, 4), nibble_mask);
                            const __m512i raw_low =
                                mergeHighBitplanesAVX512(
                                    low_nibbles,
                                    unit + 1024 + group * 64 + z * 16);
                            const __m512i raw_high =
                                mergeHighBitplanesAVX512(
                                    high_nibbles,
                                    unit + 1024 + (group + 4) * 64 + z * 16);

                            for (int row = 0; row < Rows; ++row)
                            {
                                const __m512i activation_low =
                                    _mm512_set1_epi32(
                                        activation_low_words[row]);
                                const __m512i activation_high =
                                    _mm512_set1_epi32(
                                        activation_high_words[row]);
                                dot_low[row][zi] = _mm512_dpbusd_epi32(
                                    dot_low[row][zi], raw_low,
                                    activation_low);
                                dot_high[row][zi] = _mm512_dpbusd_epi32(
                                    dot_high[row][zi], raw_high,
                                    activation_high);
                            }
                        }
                    }

                    for (int row = 0; row < Rows; ++row)
                    {
                        const Q8_1Block &activation = activations[row][kb];
                        const int low_sum = activationLowHalfSum(activation);
                        const int high_sum =
                            static_cast<int>(activation.sum_qs) - low_sum;
                        const __m512i low_center = _mm512_mullo_epi32(
                            center, _mm512_set1_epi32(low_sum));
                        const __m512i high_center = _mm512_mullo_epi32(
                            center, _mm512_set1_epi32(high_sum));
                        const __m512 activation_scale = _mm512_set1_ps(
                            nativeQuantisedFP16ScaleToFP32(activation.d));

                        for (int zi = 0; zi < ZSpan; ++zi)
                        {
                            const int z = z_base + zi;
                            const __m512 corrected_low = _mm512_cvtepi32_ps(
                                _mm512_sub_epi32(
                                    dot_low[row][zi], low_center));
                            const __m512 corrected_high = _mm512_cvtepi32_ps(
                                _mm512_sub_epi32(
                                    dot_high[row][zi], high_center));
                            const auto source_scales = sourceScalesAVX512(
                                bases + z * 16, coefficients + z * 16);
                            const __m512 scale_low = source_scales.low;
                            const __m512 scale_high = source_scales.high;

                            // Keep these operations separate and ordered.  The
                            // disassembly gate verifies vmulps/vaddps rather
                            // than a reassociated or contracted expression.
                            const __m512 low_term =
                                _mm512_mul_ps(scale_low, corrected_low);
                            const __m512 high_term =
                                _mm512_mul_ps(scale_high, corrected_high);
                            const __m512 dot_term =
                                _mm512_add_ps(low_term, high_term);
                            const __m512 contribution =
                                _mm512_mul_ps(activation_scale, dot_term);
                            fp_accumulators[row][zi] = accumulateQ6AVX512<Ordered>(
                                fp_accumulators[row][zi], contribution);
                        }
                    }
                }

                for (int row = 0; row < Rows; ++row)
                {
                    for (int zi = 0; zi < ZSpan; ++zi)
                    {
                        _mm512_storeu_ps(
                            outputs[row] + (z_base + zi) * 16,
                            fp_accumulators[row][zi]);
                    }
                }
            }
        }

        /**
         * @brief Execute a spill-free two-row, two-vector native-Q6 tile.
         *
         * The generic array-shaped primitive is compact source, but GCC gives
         * several short-lived decoded-weight vectors stack homes when it is
         * instantiated as `Rows=2, ZSpan=2`.  Those stores sit inside the
         * four-group loop and therefore repeat for every K block.  Naming the
         * eight integer dot chains and four floating-point accumulators makes
         * their disjoint lifetimes visible to register allocation while still
         * providing enough independent work to cover DPBUSD latency.
         *
         * Column scheduling is deliberately the only difference from serial
         * decode.  Every `(row, column lane)` accumulator visits K blocks in
         * ascending order and applies `addScaledDotsAVX512()` exactly once per
         * block.  Consequently the grouped result remains byte-identical to
         * two independent M=1 launches.
         *
         * @param packed Native dual-scale Q6_K prepared weights.
         * @param activation0 First Q8_1 activation row.
         * @param activation1 Second Q8_1 activation row.
         * @param output0 First FP32 output row.
         * @param output1 Second FP32 output row.
         * @param chunk Output-column chunk index.
         * @param kb_start First logical K block.
         * @param kb_end One-past-last logical K block.
         * @param accumulate Load existing outputs before adding this K range.
         */
        template <bool Ordered>
        LLAMINAR_Q6K_EXACT_FP
        inline void twoRowsTwoVectorsChunkAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *activation0,
            const Q8_1Block *activation1,
            float *output0,
            float *output1,
            int chunk,
            int kb_start,
            int kb_end,
            bool accumulate)
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            if (!packed.usesQ6KNativeDualScale())
                throw std::invalid_argument(
                    "Native Q6_K AVX-512 two-row kernel received another "
                    "packed encoding");

            const auto geometry = q6Geometry(packed);
            const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
            const int total_chunks = (packed.N + 63) / 64;
            const std::uint8_t *const tail_next = (chunk + 1 < total_chunks)
                ? (packed.interleavedBase() + geometry.blockOffset(chunk + 1, 0)) : nullptr;
            const int bpr = packed.blocks_per_row;
            const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(geometry.block_stride);
            const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(geometry.block_stride);
            const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
            const __m512i nibble_mask = _mm512_set1_epi8(0x0F);
            for (int z_base = 0; z_base < 4; z_base += 2)
            {
                const std::size_t z_byte = static_cast<std::size_t>(z_base) * 64u;
                const std::size_t z_m_off = 1024u + static_cast<std::size_t>(z_base) * 16u;
                const std::size_t z_c_off = 1536u + static_cast<std::size_t>(z_base) * 32u;
                __m512 fp00 = accumulate
                    ? _mm512_loadu_ps(output0 + z_base * 16)
                    : _mm512_setzero_ps();
                __m512 fp01 = accumulate
                    ? _mm512_loadu_ps(output0 + (z_base + 1) * 16)
                    : _mm512_setzero_ps();
                __m512 fp10 = accumulate
                    ? _mm512_loadu_ps(output1 + z_base * 16)
                    : _mm512_setzero_ps();
                __m512 fp11 = accumulate
                    ? _mm512_loadu_ps(output1 + (z_base + 1) * 16)
                    : _mm512_setzero_ps();

                for (int kb = kb_start; kb < kb_end; ++kb)
                {
                    const auto *unit = data + geometry.blockOffset(0, kb);
                    if (use_t1)
                    {
                        if (const char *const pf1 = avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                                data, tail_next, geometry, kb, kb_end, bpr, pf_dist))
                        {
                            _mm_prefetch(pf1 + 0 * 256u + z_byte, _MM_HINT_T1);
                            _mm_prefetch(pf1 + 0 * 256u + z_byte + 64u, _MM_HINT_T1);
                            _mm_prefetch(pf1 + 1 * 256u + z_byte, _MM_HINT_T1);
                            _mm_prefetch(pf1 + 1 * 256u + z_byte + 64u, _MM_HINT_T1);
                            _mm_prefetch(pf1 + 2 * 256u + z_byte, _MM_HINT_T1);
                            _mm_prefetch(pf1 + 2 * 256u + z_byte + 64u, _MM_HINT_T1);
                            _mm_prefetch(pf1 + 3 * 256u + z_byte, _MM_HINT_T1);
                            _mm_prefetch(pf1 + 3 * 256u + z_byte + 64u, _MM_HINT_T1);
                            _mm_prefetch(pf1 + z_m_off, _MM_HINT_T1);
                            _mm_prefetch(pf1 + z_c_off, _MM_HINT_T1);
                        }
                        if (const char *const pf0 = avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                                data, tail_next, geometry, kb, kb_end, bpr, pf_l1))
                        {
                            _mm_prefetch(pf0 + 0 * 256u + z_byte, _MM_HINT_T0);
                            _mm_prefetch(pf0 + 1 * 256u + z_byte, _MM_HINT_T0);
                            _mm_prefetch(pf0 + 2 * 256u + z_byte, _MM_HINT_T0);
                            _mm_prefetch(pf0 + 3 * 256u + z_byte, _MM_HINT_T0);
                            _mm_prefetch(pf0 + z_m_off, _MM_HINT_T0);
                            _mm_prefetch(pf0 + z_c_off, _MM_HINT_T0);
                        }
                    }
                    else if (const char *const pf0 = avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                                 data, tail_next, geometry, kb, kb_end, bpr, pf_dist))
                    {
                        _mm_prefetch(pf0 + 0 * 256u + z_byte, _MM_HINT_T0);
                        _mm_prefetch(pf0 + 1 * 256u + z_byte, _MM_HINT_T0);
                        _mm_prefetch(pf0 + 2 * 256u + z_byte, _MM_HINT_T0);
                        _mm_prefetch(pf0 + 3 * 256u + z_byte, _MM_HINT_T0);
                        _mm_prefetch(pf0 + z_m_off, _MM_HINT_T0);
                        _mm_prefetch(pf0 + z_c_off, _MM_HINT_T0);
                    }
                    const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);
                    const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, kb));
                    __m512i dot_low00 = _mm512_setzero_si512();
                    __m512i dot_high00 = _mm512_setzero_si512();
                    __m512i dot_low01 = _mm512_setzero_si512();
                    __m512i dot_high01 = _mm512_setzero_si512();
                    __m512i dot_low10 = _mm512_setzero_si512();
                    __m512i dot_high10 = _mm512_setzero_si512();
                    __m512i dot_low11 = _mm512_setzero_si512();
                    __m512i dot_high11 = _mm512_setzero_si512();

                    // Keep decoded groups' live ranges disjoint so the
                    // superblock-addressed K traversal can retain its dots.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (int group = 0; group < 4; ++group)
                    {
                        /*
                         * Activation words are scalar so each broadcast dies
                         * immediately after its DPBUSD.  Keeping eight
                         * broadcasts live across both column vectors would
                         * merely trade decoded-weight spills for activation
                         * spills without reducing arithmetic.
                         */
                        const int32_t activation0_low =
                            packSignedActivationWord(
                                activation0[kb], group * 4);
                        const int32_t activation0_high =
                            packSignedActivationWord(
                                activation0[kb], group * 4 + 16);
                        const int32_t activation1_low =
                            packSignedActivationWord(
                                activation1[kb], group * 4);
                        const int32_t activation1_high =
                            packSignedActivationWord(
                                activation1[kb], group * 4 + 16);

                        const int z0 = z_base;
                        const __m512i raw0 = _mm512_load_si512(
                            unit + group * 256 + z0 * 64);
                        const __m512i raw_low0 = mergeHighBitplanesAVX512(
                            _mm512_and_si512(raw0, nibble_mask),
                            unit + 1024 + group * 64 + z0 * 16);
                        dot_low00 = _mm512_dpbusd_epi32(
                            dot_low00,
                            raw_low0,
                            _mm512_set1_epi32(activation0_low));
                        dot_low10 = _mm512_dpbusd_epi32(
                            dot_low10,
                            raw_low0,
                            _mm512_set1_epi32(activation1_low));

                        /*
                         * Consume the low-half decode before constructing the
                         * high half.  Keeping both decoded vectors live beside
                         * eight dot accumulators forces GCC to stack-home one
                         * of them in every group iteration.
                         */
                        const __m512i raw_high0 = mergeHighBitplanesAVX512(
                            _mm512_and_si512(
                                _mm512_srli_epi16(raw0, 4), nibble_mask),
                            unit + 1024 + (group + 4) * 64 + z0 * 16);
                        dot_high00 = _mm512_dpbusd_epi32(
                            dot_high00,
                            raw_high0,
                            _mm512_set1_epi32(activation0_high));
                        dot_high10 = _mm512_dpbusd_epi32(
                            dot_high10,
                            raw_high0,
                            _mm512_set1_epi32(activation1_high));

                        const int z1 = z_base + 1;
                        const __m512i raw1 = _mm512_load_si512(
                            unit + group * 256 + z1 * 64);
                        const __m512i raw_low1 = mergeHighBitplanesAVX512(
                            _mm512_and_si512(raw1, nibble_mask),
                            unit + 1024 + group * 64 + z1 * 16);
                        dot_low01 = _mm512_dpbusd_epi32(
                            dot_low01,
                            raw_low1,
                            _mm512_set1_epi32(activation0_low));
                        dot_low11 = _mm512_dpbusd_epi32(
                            dot_low11,
                            raw_low1,
                            _mm512_set1_epi32(activation1_low));

                        const __m512i raw_high1 = mergeHighBitplanesAVX512(
                            _mm512_and_si512(
                                _mm512_srli_epi16(raw1, 4), nibble_mask),
                            unit + 1024 + (group + 4) * 64 + z1 * 16);
                        dot_high01 = _mm512_dpbusd_epi32(
                            dot_high01,
                            raw_high1,
                            _mm512_set1_epi32(activation0_high));
                        dot_high11 = _mm512_dpbusd_epi32(
                            dot_high11,
                            raw_high1,
                            _mm512_set1_epi32(activation1_high));
                    }

                    const auto source_scales0 = sourceScalesAVX512(
                        bases + z_base * 16, coefficients + z_base * 16);
                    const __m512 scale_low0 = source_scales0.low;
                    const __m512 scale_high0 = source_scales0.high;
                    const auto source_scales1 = sourceScalesAVX512(
                        bases + (z_base + 1) * 16, coefficients + (z_base + 1) * 16);
                    const __m512 scale_low1 = source_scales1.low;
                    const __m512 scale_high1 = source_scales1.high;

                    fp00 = addScaledDotsAVX512<Ordered>(
                        fp00, dot_low00, dot_high00, activation0[kb],
                        scale_low0, scale_high0);
                    fp01 = addScaledDotsAVX512<Ordered>(
                        fp01, dot_low01, dot_high01, activation0[kb],
                        scale_low1, scale_high1);
                    fp10 = addScaledDotsAVX512<Ordered>(
                        fp10, dot_low10, dot_high10, activation1[kb],
                        scale_low0, scale_high0);
                    fp11 = addScaledDotsAVX512<Ordered>(
                        fp11, dot_low11, dot_high11, activation1[kb],
                        scale_low1, scale_high1);
                }

                _mm512_storeu_ps(output0 + z_base * 16, fp00);
                _mm512_storeu_ps(output0 + (z_base + 1) * 16, fp01);
                _mm512_storeu_ps(output1 + z_base * 16, fp10);
                _mm512_storeu_ps(output1 + (z_base + 1) * 16, fp11);
            }
        }

        /**
         * @brief Execute the register-resident AVX-512 Q6 verifier tile.
         *
         * The generic array-based kernel is ideal for M=1 and M=2, but GCC
         * gives its three- and four-row accumulator arrays stack homes inside
         * the K loop.  Those loads and stores erase much of the grouped weight
         * reuse.  This specialization names every live dot and FP accumulator,
         * limiting the physical tile to one sixteen-column ZMM while exposing
         * three or four independent DPBUSD dependency chains to the scheduler.
         *
         * The prepared Q6 bytes are decoded once per group and then consumed by
         * every row.  Each row still visits K blocks in ascending order and
         * calls addScaledDotsAVX512() once per block, exactly as serial decode.
         * A null fourth row is structurally valid only for the Rows=3 template.
         *
         * @tparam Rows Three or four verifier rows sharing one weight decode.
         * @param packed Native dual-scale Q6_K prepared weights.
         * @param activation0 First Q8_1 activation row.
         * @param activation1 Second Q8_1 activation row.
         * @param activation2 Third Q8_1 activation row.
         * @param activation3 Fourth row, required only when Rows is four.
         * @param output0 First FP32 output row.
         * @param output1 Second FP32 output row.
         * @param output2 Third FP32 output row.
         * @param output3 Fourth row, required only when Rows is four.
         * @param chunk Output-column chunk index.
         * @param kb_start First logical K block.
         * @param kb_end One-past-last logical K block.
         * @param accumulate Load existing outputs before adding this K range.
         */
        template <int Rows, bool Ordered>
        LLAMINAR_Q6K_EXACT_FP
        inline void wideRowsChunkAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const Q8_1Block *activation0,
            const Q8_1Block *activation1,
            const Q8_1Block *activation2,
            const Q8_1Block *activation3,
            float *output0,
            float *output1,
            float *output2,
            float *output3,
            int chunk,
            int kb_start,
            int kb_end,
            bool accumulate)
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(Rows == 3 || Rows == 4);
            if (!packed.usesQ6KNativeDualScale())
                throw std::invalid_argument(
                    "Native Q6_K AVX-512 wide-row kernel received another "
                    "packed encoding");

            const auto geometry = q6Geometry(packed);
            const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
            const __m512i nibble_mask = _mm512_set1_epi8(0x0F);
            for (int z = 0; z < 4; ++z)
            {
                __m512 fp0 = accumulate
                    ? _mm512_loadu_ps(output0 + z * 16)
                    : _mm512_setzero_ps();
                __m512 fp1 = accumulate
                    ? _mm512_loadu_ps(output1 + z * 16)
                    : _mm512_setzero_ps();
                __m512 fp2 = accumulate
                    ? _mm512_loadu_ps(output2 + z * 16)
                    : _mm512_setzero_ps();
                __m512 fp3 = _mm512_setzero_ps();
                if constexpr (Rows == 4)
                {
                    fp3 = accumulate
                        ? _mm512_loadu_ps(output3 + z * 16)
                        : _mm512_setzero_ps();
                }

                // A header serves all live blocks up to the source boundary.
                // The caller's range may start inside a superblock or end early.
                for (int first = kb_start; first < kb_end;)
                {
                    const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                    const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
                    const auto *unit = data + geometry.blockOffset(0, first);
                    for (int kb = first; kb < last; ++kb, unit += geometry.block_stride)
                    {
                        const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);
                        __m512i dot_low0 = _mm512_setzero_si512();
                        __m512i dot_high0 = _mm512_setzero_si512();
                        __m512i dot_low1 = _mm512_setzero_si512();
                        __m512i dot_high1 = _mm512_setzero_si512();
                        __m512i dot_low2 = _mm512_setzero_si512();
                        __m512i dot_high2 = _mm512_setzero_si512();
                        __m512i dot_low3 = _mm512_setzero_si512();
                        __m512i dot_high3 = _mm512_setzero_si512();

                        // Retire one integer group before decoding the next.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (int group = 0; group < 4; ++group)
                        {
                            const __m512i raw = _mm512_load_si512(
                                unit + group * 256 + z * 64);
                            const __m512i low_nibbles =
                                _mm512_and_si512(raw, nibble_mask);
                            const __m512i high_nibbles = _mm512_and_si512(
                                _mm512_srli_epi16(raw, 4), nibble_mask);
                            const __m512i raw_low = mergeHighBitplanesAVX512(
                                low_nibbles,
                                unit + 1024 + group * 64 + z * 16);
                            dot_low0 = _mm512_dpbusd_epi32(
                                dot_low0,
                                raw_low,
                                _mm512_set1_epi32(packSignedActivationWord(
                                    activation0[kb], group * 4)));
                            dot_low1 = _mm512_dpbusd_epi32(
                                dot_low1,
                                raw_low,
                                _mm512_set1_epi32(packSignedActivationWord(
                                    activation1[kb], group * 4)));
                            dot_low2 = _mm512_dpbusd_epi32(
                                dot_low2,
                                raw_low,
                                _mm512_set1_epi32(packSignedActivationWord(
                                    activation2[kb], group * 4)));
                            if constexpr (Rows == 4)
                            {
                                dot_low3 = _mm512_dpbusd_epi32(
                                    dot_low3,
                                    raw_low,
                                    _mm512_set1_epi32(packSignedActivationWord(
                                        activation3[kb], group * 4)));
                            }
                            const __m512i raw_high = mergeHighBitplanesAVX512(
                                high_nibbles,
                                unit + 1024 + (group + 4) * 64 + z * 16);

                            dot_high0 = _mm512_dpbusd_epi32(
                                dot_high0,
                                raw_high,
                                _mm512_set1_epi32(packSignedActivationWord(
                                    activation0[kb], group * 4 + 16)));
                            dot_high1 = _mm512_dpbusd_epi32(
                                dot_high1,
                                raw_high,
                                _mm512_set1_epi32(packSignedActivationWord(
                                    activation1[kb], group * 4 + 16)));
                            dot_high2 = _mm512_dpbusd_epi32(
                                dot_high2,
                                raw_high,
                                _mm512_set1_epi32(packSignedActivationWord(
                                    activation2[kb], group * 4 + 16)));
                            if constexpr (Rows == 4)
                            {
                                dot_high3 = _mm512_dpbusd_epi32(
                                    dot_high3,
                                    raw_high,
                                    _mm512_set1_epi32(packSignedActivationWord(
                                        activation3[kb], group * 4 + 16)));
                            }
                        }

                        const auto source_scales = sourceScalesAVX512(
                            bases + z * 16, coefficients + z * 16);
                        const __m512 scale_low = source_scales.low;
                        const __m512 scale_high = source_scales.high;
                        fp0 = addScaledDotsAVX512<Ordered>(
                            fp0, dot_low0, dot_high0, activation0[kb],
                            scale_low, scale_high);
                        fp1 = addScaledDotsAVX512<Ordered>(
                            fp1, dot_low1, dot_high1, activation1[kb],
                            scale_low, scale_high);
                        fp2 = addScaledDotsAVX512<Ordered>(
                            fp2, dot_low2, dot_high2, activation2[kb],
                            scale_low, scale_high);
                        if constexpr (Rows == 4)
                        {
                            fp3 = addScaledDotsAVX512<Ordered>(
                                fp3, dot_low3, dot_high3, activation3[kb],
                                scale_low, scale_high);
                        }
                    }
                    first = last;
                }

                _mm512_storeu_ps(output0 + z * 16, fp0);
                _mm512_storeu_ps(output1 + z * 16, fp1);
                _mm512_storeu_ps(output2 + z * 16, fp2);
                if constexpr (Rows == 4)
                    _mm512_storeu_ps(output3 + z * 16, fp3);
            }
        }

        /**
         * @brief Generic 1-ZMM (16-col) Q6_K AVX-512 kernel supporting wide prefill (Rows=8)
         *        and single 16-col subchunk low-M decode (SingleSubchunk=true, Rows=1..4).
         * Preserves 0-ULP bit-exact ascending K accumulation and dual-scale order.
         */
        template <std::size_t Rows, bool Ordered, bool SingleSubchunk, int ZSpan = SingleSubchunk ? 1 : (Rows <= 3 ? 4 : (Rows <= 4 ? 2 : 1))>
        LLAMINAR_Q6K_EXACT_FP
        inline void genericRowsChunkAVX512(
            const CPUNativeQuantisedPackedWeights &packed,
            const std::array<const Q8_1Block *, Rows> &activations,
            const std::array<float *, Rows> &outputs,
            int chunk,
            int kb_start,
            int kb_end,
            bool accumulate,
            int z_sub = 0)
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(Rows >= 1 && Rows <= 8);
            static_assert(ZSpan >= 1 && ZSpan <= 4 && (4 % ZSpan == 0));
            if (!packed.usesQ6KNativeDualScale())
                throw std::invalid_argument(
                    "Native Q6_K AVX-512 generic-row kernel received another packed encoding");

            const auto geometry = q6Geometry(packed);
            const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
            const __m512i nibble_mask = _mm512_set1_epi8(0x0F);
            const int z_begin = SingleSubchunk ? z_sub : 0;
            const int z_end = SingleSubchunk ? (z_sub + 1) : 4;
            for (int z_base = z_begin; z_base < z_end; z_base += ZSpan)
            {
                __m512 fp[Rows][ZSpan];
#pragma GCC unroll 8
                for (std::size_t r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                    for (int zs = 0; zs < ZSpan; ++zs)
                        fp[r][zs] = accumulate ? _mm512_loadu_ps(outputs[r] + (SingleSubchunk ? 0 : (z_base + zs) * 16))
                                               : _mm512_setzero_ps();

                for (int first = kb_start; first < kb_end;)
                {
                    const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                    const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
                    __m512 base_f32[ZSpan];
#pragma GCC unroll 4
                    for (int zs = 0; zs < ZSpan; ++zs)
                        base_f32[zs] = _mm512_cvtph_ps(_mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(bases + (z_base + zs) * 16)));
                    const auto *unit = data + geometry.blockOffset(0, first);
                    for (int kb = first; kb < last; ++kb, unit += geometry.block_stride)
                    {
                        const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);
                        float act_scales[Rows];
                        int low_shift[Rows];
                        int high_shift[Rows];
#pragma GCC unroll 8
                        for (std::size_t r = 0; r < Rows; ++r)
                        {
                            const Q8_1Block &a = activations[r][kb];
                            act_scales[r] = nativeQuantisedFP16ScaleToFP32(a.d);
                            const int ls = activationLowHalfSum(a);
                            low_shift[r] = ls << 5;
                            high_shift[r] = (static_cast<int>(a.sum_qs) - ls) << 5;
                        }

#pragma GCC unroll 4
                        for (int zs = 0; zs < ZSpan; ++zs)
                        {
                            const int z = z_base + zs;
                            __m512i dot_low[Rows];
                            __m512i dot_high[Rows];
#pragma GCC unroll 8
                            for (std::size_t r = 0; r < Rows; ++r)
                            {
                                dot_low[r] = _mm512_setzero_si512();
                                dot_high[r] = _mm512_setzero_si512();
                            }

                            auto runGroup = [&]<int Group>() {
                                const __m512i raw = _mm512_load_si512(unit + Group * 256 + z * 64);
                                const __m512i raw_low = mergeHighBitplanesAVX512(
                                    _mm512_and_si512(raw, nibble_mask),
                                    unit + 1024 + Group * 64 + z * 16);
#pragma GCC unroll 8
                                for (std::size_t r = 0; r < Rows; ++r)
                                    dot_low[r] = _mm512_dpbusd_epi32(
                                        dot_low[r], raw_low,
                                        _mm512_set1_epi32(packSignedActivationWord(activations[r][kb], Group * 4)));

                                const __m512i raw_high = mergeHighBitplanesAVX512(
                                    _mm512_and_si512(_mm512_srli_epi16(raw, 4), nibble_mask),
                                    unit + 1024 + (Group + 4) * 64 + z * 16);
#pragma GCC unroll 8
                                for (std::size_t r = 0; r < Rows; ++r)
                                    dot_high[r] = _mm512_dpbusd_epi32(
                                        dot_high[r], raw_high,
                                        _mm512_set1_epi32(packSignedActivationWord(activations[r][kb], Group * 4 + 16)));
                            };
                            runGroup.template operator()<0>();
                            runGroup.template operator()<1>();
                            runGroup.template operator()<2>();
                            runGroup.template operator()<3>();

                            const __m256i packed_scales = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i *>(coefficients + z * 16));
                            const __m512i unpacked_words = _mm512_cvtepu16_epi32(packed_scales);
                            const __m512i low_bytes = _mm512_srai_epi32(_mm512_slli_epi32(unpacked_words, 24), 24);
                            const __m512i high_bytes = _mm512_srai_epi32(_mm512_slli_epi32(unpacked_words, 16), 24);
                            const __m512 scale_low = _mm512_mul_ps(base_f32[zs], _mm512_cvtepi32_ps(low_bytes));
                            const __m512 scale_high = _mm512_mul_ps(base_f32[zs], _mm512_cvtepi32_ps(high_bytes));

#pragma GCC unroll 8
                            for (std::size_t r = 0; r < Rows; ++r)
                            {
                                const __m512i corrected_low = _mm512_sub_epi32(dot_low[r], _mm512_set1_epi32(low_shift[r]));
                                const __m512i corrected_high = _mm512_sub_epi32(dot_high[r], _mm512_set1_epi32(high_shift[r]));
                                const __m512 low_term = _mm512_mul_ps(scale_low, _mm512_cvtepi32_ps(corrected_low));
                                const __m512 high_term = _mm512_mul_ps(scale_high, _mm512_cvtepi32_ps(corrected_high));
                                const __m512 dot_term = _mm512_add_ps(low_term, high_term);
                                const __m512 contribution = _mm512_mul_ps(_mm512_set1_ps(act_scales[r]), dot_term);
                                fp[r][zs] = accumulateQ6AVX512<Ordered>(fp[r][zs], contribution);
                            }
                        }
                    }
                    first = last;
                }

#pragma GCC unroll 8
                for (std::size_t r = 0; r < Rows; ++r)
#pragma GCC unroll 4
                    for (int zs = 0; zs < ZSpan; ++zs)
                        _mm512_storeu_ps(outputs[r] + (SingleSubchunk ? 0 : (z_base + zs) * 16), fp[r][zs]);
            }
        }
#endif

        /**
         * @brief Expand one 32-byte half of two Q6 high-bit planes for AVX2.
         *
         * Four mask bytes each own eight consecutive output bytes. A byte
         * shuffle replicates each mask byte over its eight destinations, then
         * parallel bit tests materialize bit four and bit five. This preserves
         * the compact bitplane representation without scalar per-weight work.
         */
        inline __m256i expandHighBitplanesAVX2(
            const uint8_t *source, int half) noexcept
        {
            int32_t low_mask = 0;
            int32_t high_mask = 0;
            std::memcpy(
                &low_mask,
                source + static_cast<size_t>(half) * sizeof(low_mask),
                sizeof(low_mask));
            std::memcpy(
                &high_mask,
                source + sizeof(uint64_t) +
                    static_cast<size_t>(half) * sizeof(high_mask),
                sizeof(high_mask));

            const __m256i replicate_mask = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0,
                1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 2, 2, 2, 2,
                3, 3, 3, 3, 3, 3, 3, 3);
            const __m256i bit_selectors = _mm256_setr_epi8(
                1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
            const __m256i replicated_low = _mm256_shuffle_epi8(
                _mm256_set1_epi32(low_mask), replicate_mask);
            const __m256i replicated_high = _mm256_shuffle_epi8(
                _mm256_set1_epi32(high_mask), replicate_mask);
            const __m256i low_present = _mm256_cmpeq_epi8(
                _mm256_and_si256(replicated_low, bit_selectors),
                bit_selectors);
            const __m256i high_present = _mm256_cmpeq_epi8(
                _mm256_and_si256(replicated_high, bit_selectors),
                bit_selectors);
            return _mm256_or_si256(
                _mm256_and_si256(
                    low_present, _mm256_set1_epi8(0x10)),
                _mm256_and_si256(
                    high_present, _mm256_set1_epi8(0x20)));
        }

        /**
         * @brief Execute one native Q6_K chunk with AVX2-emulated VNNI (Rows = 1..4).
         *
         * Hoists superblock FP16->FP32 bases once per 8-block superblock, hoists
         * per-block Q6 scale reconstruction outside the row loop, pairs groups (0+1)
         * and (2+3) in INT16 (2*2*63*128 = 32256 <= 32767, halving vpmaddwd+vpaddd),
         * streams 16 columns (1 full 64B cache line) for M=1 with software prefetch,
         * and retains exact 0-ULP dual-scale FP32 ordering across all row widths.
         */
        template <int Rows, bool Ordered>
        LLAMINAR_Q6K_EXACT_FP
        inline void rowsChunkAVX2(
            const CPUNativeQuantisedPackedWeights &packed,
            const std::array<const Q8_1Block *, Rows> &activations,
            const std::array<float *, Rows> &outputs,
            int chunk,
            int kb_start,
            int kb_end,
            bool accumulate,
            const std::uint8_t *next_chunk_data = nullptr,
            const avx2_cache_plan::Activation4BitLutAVX2 *act_lut = nullptr,
            int stream_end = -1)
        {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            static_assert(Rows >= 1 && Rows <= 4);
            if (!packed.usesQ6KNativeDualScale())
                throw std::invalid_argument(
                    "Native Q6_K AVX2 kernel received another packed encoding");

            const int pf_end = (stream_end > kb_end) ? stream_end : kb_end;
            const auto geometry = q6Geometry(packed);
            const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
            const __m256i nibble_mask = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);
            const __m128i coeff_deint = _mm_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);

            auto scalesFromBase = [&](__m256 base, const std::uint16_t *coefficients) noexcept -> SourceScalesAVX256 {
                const __m128i p = _mm_shuffle_epi8(
                    _mm_loadu_si128(reinterpret_cast<const __m128i *>(coefficients)), coeff_deint);
                const __m256 low = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(p));
                const __m256 high = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(p, 8)));
                return {_mm256_mul_ps(base, low), _mm256_mul_ps(base, high)};
            };

            if constexpr (Rows == 1)
            {
                // Zero-spill strictly-monotonic block-outer Q6_K M=1 AVX2 kernel:
                // 1) Consumes worker-precomputed per-block 4-bit activation-sum LUTs & Q6 metadata
                //    (zero per-block LUT rebuild / activationLowHalfSum / FP16 scale overhead across chunks),
                //    falling back to our 10-op SIMD LUT builder for single-chunk callers.
                // 2) Walks every 1,664B block in strictly monotonic ascending cache-line order:
                //    Pass 1: nibbles [0..1023] in two 32-col halves (8 YMM INT16 accumulators, 1 vpmaddwd/half/strip),
                //    Pass 2: b4+b5 high-bit plane [1024..1535] via vpshufb over precomputed 4-bit LUTs,
                //    Pass 3: scales [1536..1663] + exact `dot_nibble + 16*(dot_b4 + 2*dot_b5)` fold (0-ULP).
                // 3) Interleaves cache-adaptive dual-level T1+T0 64B prefetches evenly with compute (no burst stalls).
                alignas(32) float acc_buf[8][8];
                for (int s = 0; s < 8; ++s)
                    _mm256_store_ps(acc_buf[s], accumulate ? _mm256_loadu_ps(outputs[0] + s * 8) : _mm256_setzero_ps());
                const int bpr = packed.blocks_per_row;
                const int pf_dist = avx2_cache_plan::decodeStreamSuperblockPrefetchBlocksAVX2(geometry.block_stride);
                const int pf_l1 = avx2_cache_plan::decodeStreamSuperblockL1PrefetchBlocksAVX2(geometry.block_stride);
                const bool use_t1 = avx2_cache_plan::decodeStreamPrefetchT1AVX2();
                const bool have_lut = (act_lut != nullptr && act_lut->source == activations[0] &&
                                       act_lut->has_q6_meta && kb_end <= act_lut->num_blocks);

                auto run_q6 = [&]<bool UseT1>() LLAMINAR_Q6K_EXACT_FP {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
                    alignas(32) float base_buf[8][8];
                    alignas(32) std::uint8_t fb_lo[8][16];
                    alignas(32) std::uint8_t fb_hi[8][16];
                    for (int first = kb_start; first < kb_end;)
                    {
                        const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                        const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
                        for (int s = 0; s < 8; ++s)
                            _mm256_store_ps(base_buf[s], _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(bases + s * 8))));
                        const auto *unit = data + geometry.blockOffset(0, first);
                        for (int kb = first; kb < last; ++kb, unit += geometry.block_stride)
                        {
                            const char *const unit_c = reinterpret_cast<const char *>(unit);
                            const char *const raw_t1 = avx2_cache_plan::resolveSuperblockStreamPrefetchPtrAVX2(
                                data, next_chunk_data, geometry, kb, pf_end, bpr, pf_dist);
                            const char *const pf_t1 = raw_t1 ? raw_t1 : unit_c;
                            [[maybe_unused]] const char *pf_t0 = unit_c;
                            if constexpr (UseT1)
                            {
                                const char *const raw_t0 = avx2_cache_plan::resolveSuperblockStreamPrefetchPtrAVX2(
                                    data, next_chunk_data, geometry, kb, pf_end, bpr, pf_l1);
                                if (raw_t0)
                                    pf_t0 = raw_t0;
                            }
                            auto prefetch_sb_hdr = [&]<bool IsT1>(int dist) noexcept {
                                const char *nh = nullptr;
                                const int target = kb + dist;
                                if (target < pf_end)
                                {
                                    if (((static_cast<std::size_t>(target) + geometry.phase) & 7u) == 0u)
                                        nh = reinterpret_cast<const char *>(data + geometry.headerOffset(0, target));
                                }
                                else if (next_chunk_data != nullptr && target == pf_end)
                                {
                                    nh = reinterpret_cast<const char *>(next_chunk_data + geometry.headerOffset(0, 0));
                                }
                                if (nh != nullptr)
                                {
                                    if constexpr (IsT1)
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T1);
                                        _mm_prefetch(nh + 64, _MM_HINT_T1);
                                    }
                                    else
                                    {
                                        _mm_prefetch(nh, _MM_HINT_T0);
                                        _mm_prefetch(nh + 64, _MM_HINT_T0);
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

                            const Q8_1Block &a = activations[0][kb];
                            int low_shift_s, high_shift_s;
                            float act_scale_s;
                            const std::uint8_t (*lut_lo)[16];
                            const std::uint8_t (*lut_hi)[16];
                            if (__builtin_expect(have_lut, 1))
                            {
                                low_shift_s = act_lut->low_shift[kb];
                                high_shift_s = act_lut->high_shift[kb];
                                act_scale_s = act_lut->act_scale[kb];
                                lut_lo = act_lut->lo[kb];
                                lut_hi = act_lut->hi[kb];
                            }
                            else
                            {
                                const int ls = activationLowHalfSum(a);
                                low_shift_s = ls << 5;
                                high_shift_s = (static_cast<int>(a.sum_qs) - ls) << 5;
                                act_scale_s = nativeQuantisedFP16ScaleToFP32(a.d);
                                avx2_cache_plan::buildActivation4BitLutBlockAVX2(a.qs, fb_lo, fb_hi);
                                lut_lo = fb_lo;
                                lut_hi = fb_hi;
                            }
                            int32_t act_words[8];
                            std::memcpy(act_words, a.qs, 32);

                            // Pass 1: nibble plane [0..1023] in two 32-col halves (128B per g, interleaved prefetches).
                            alignas(32) std::int32_t nl_buf[8][8], nh_buf[8][8];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int half = 0; half < 2; ++half)
                            {
                                const int s0 = half * 4;
                                const int col_b = half * 128;
                                __m256i l0 = _mm256_setzero_si256(), h0 = _mm256_setzero_si256();
                                __m256i l1 = _mm256_setzero_si256(), h1 = _mm256_setzero_si256();
                                __m256i l2 = _mm256_setzero_si256(), h2 = _mm256_setzero_si256();
                                __m256i l3 = _mm256_setzero_si256(), h3 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int g = 0; g < 4; ++g)
                                {
                                    const std::size_t goff = static_cast<std::size_t>(g) * 256u + static_cast<std::size_t>(col_b);
                                    const __m256i a_lo = _mm256_set1_epi32(act_words[g]);
                                    const __m256i a_hi = _mm256_set1_epi32(act_words[g + 4]);
                                    const uint8_t *const nb_p = unit + goff;
                                    auto step = [&](const uint8_t *p, __m256i &sl, __m256i &sh) noexcept {
                                        const __m256i r = _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
                                        sl = _mm256_add_epi16(sl, _mm256_maddubs_epi16(_mm256_and_si256(r, nibble_mask), a_lo));
                                        sh = _mm256_add_epi16(sh, _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(r, 4), nibble_mask), a_hi));
                                    };
                                    pf_line(goff + 0u);
                                    step(nb_p + 0, l0, h0);
                                    step(nb_p + 32, l1, h1);
                                    pf_line(goff + 64u);
                                    step(nb_p + 64, l2, h2);
                                    step(nb_p + 96, l3, h3);
                                }
                                _mm256_store_si256(reinterpret_cast<__m256i *>(nl_buf[s0 + 0]), _mm256_madd_epi16(l0, ones16));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(nh_buf[s0 + 0]), _mm256_madd_epi16(h0, ones16));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(nl_buf[s0 + 1]), _mm256_madd_epi16(l1, ones16));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(nh_buf[s0 + 1]), _mm256_madd_epi16(h1, ones16));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(nl_buf[s0 + 2]), _mm256_madd_epi16(l2, ones16));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(nh_buf[s0 + 2]), _mm256_madd_epi16(h2, ones16));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(nl_buf[s0 + 3]), _mm256_madd_epi16(l3, ones16));
                                _mm256_store_si256(reinterpret_cast<__m256i *>(nh_buf[s0 + 3]), _mm256_madd_epi16(h3, ones16));
                            }

                            // Pass 2: high-bit plane [1024..1535] using precomputed 4-bit LUTs.
                            alignas(32) std::int16_t hi_plane[2][8][8];
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int lh = 0; lh < 2; ++lh)
                            {
                                const int g_base = lh * 4;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                for (int half = 0; half < 2; ++half)
                                {
                                    __m256i b4_ev = _mm256_setzero_si256(), b5_ev = _mm256_setzero_si256();
                                    __m256i b4_od = _mm256_setzero_si256(), b5_od = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                                    for (int g = 0; g < 4; ++g)
                                    {
                                        if (half == 0)
                                            pf_line(1024u + static_cast<std::size_t>(g_base + g) * 64u);
                                        const __m256i T_lo = _mm256_broadcastsi128_si256(
                                            *reinterpret_cast<const __m128i *>(lut_lo[g_base + g]));
                                        const __m256i T_hi = _mm256_broadcastsi128_si256(
                                            *reinterpret_cast<const __m128i *>(lut_hi[g_base + g]));
                                        const __m256i raw = _mm256_load_si256(
                                            reinterpret_cast<const __m256i *>(unit + 1024 + (g_base + g) * 64 + half * 32));
                                        const __m256i lo_n = _mm256_and_si256(raw, nibble_mask);
                                        const __m256i hi_n = _mm256_and_si256(_mm256_srli_epi16(raw, 4), nibble_mask);
                                        const __m256i ev_lo = _mm256_shuffle_epi8(T_lo, lo_n);
                                        const __m256i ev_hi = _mm256_shuffle_epi8(T_hi, lo_n);
                                        b4_ev = _mm256_add_epi16(b4_ev, _mm256_unpacklo_epi8(ev_lo, ev_hi));
                                        b5_ev = _mm256_add_epi16(b5_ev, _mm256_unpackhi_epi8(ev_lo, ev_hi));
                                        const __m256i od_lo = _mm256_shuffle_epi8(T_lo, hi_n);
                                        const __m256i od_hi = _mm256_shuffle_epi8(T_hi, hi_n);
                                        b4_od = _mm256_add_epi16(b4_od, _mm256_unpacklo_epi8(od_lo, od_hi));
                                        b5_od = _mm256_add_epi16(b5_od, _mm256_unpackhi_epi8(od_lo, od_hi));
                                    }
                                    const __m256i comb_ev = _mm256_add_epi16(b4_ev, _mm256_slli_epi16(b5_ev, 1));
                                    const __m256i comb_od = _mm256_add_epi16(b4_od, _mm256_slli_epi16(b5_od, 1));
                                    const __m256i c_lo = _mm256_unpacklo_epi16(comb_ev, comb_od);
                                    const __m256i c_hi = _mm256_unpackhi_epi16(comb_ev, comb_od);
                                    const int s_base = half * 4;
                                    _mm_store_si128(reinterpret_cast<__m128i *>(hi_plane[lh][s_base + 0]), _mm256_castsi256_si128(c_lo));
                                    _mm_store_si128(reinterpret_cast<__m128i *>(hi_plane[lh][s_base + 1]), _mm256_castsi256_si128(c_hi));
                                    _mm_store_si128(reinterpret_cast<__m128i *>(hi_plane[lh][s_base + 2]), _mm256_extracti128_si256(c_lo, 1));
                                    _mm_store_si128(reinterpret_cast<__m128i *>(hi_plane[lh][s_base + 3]), _mm256_extracti128_si256(c_hi, 1));
                                }
                            }
                            pf_line(1536u);
                            pf_line(1600u);

                            // Pass 3: scales [1536..1663] + exact FP32 accumulate.
                            const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);
                            const __m256i low_shift_v = _mm256_set1_epi32(low_shift_s);
                            const __m256i high_shift_v = _mm256_set1_epi32(high_shift_s);
                            const __m256 act_scale_v = _mm256_set1_ps(act_scale_s);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int s = 0; s < 8; ++s)
                            {
                                const __m256i dl = _mm256_add_epi32(
                                    _mm256_load_si256(reinterpret_cast<const __m256i *>(nl_buf[s])),
                                    _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i *>(hi_plane[0][s]))), 4));
                                const __m256i dh = _mm256_add_epi32(
                                    _mm256_load_si256(reinterpret_cast<const __m256i *>(nh_buf[s])),
                                    _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm_load_si128(reinterpret_cast<const __m128i *>(hi_plane[1][s]))), 4));
                                const auto sc = scalesFromBase(_mm256_load_ps(base_buf[s]), coefficients + s * 8);
                                const __m256 cl = _mm256_cvtepi32_ps(_mm256_sub_epi32(dl, low_shift_v));
                                const __m256 ch = _mm256_cvtepi32_ps(_mm256_sub_epi32(dh, high_shift_v));
                                const __m256 dot_term = _mm256_add_ps(_mm256_mul_ps(sc.low, cl), _mm256_mul_ps(sc.high, ch));
                                _mm256_store_ps(acc_buf[s], accumulateQ6AVX2<Ordered>(
                                    _mm256_load_ps(acc_buf[s]), _mm256_mul_ps(act_scale_v, dot_term)));
                            }
                        }
                        first = last;
                    }
                };
                if (use_t1)
                    run_q6.template operator()<true>();
                else
                    run_q6.template operator()<false>();
                for (int s = 0; s < 8; ++s)
                    _mm256_storeu_ps(outputs[0] + s * 8, _mm256_load_ps(acc_buf[s]));
                return;
            }
            if constexpr (Rows == 2)
            {
                // Superblock-outer Q6_K M=1/M=2 AVX2 kernel: each 8-block superblock (13.4 KiB)
                // streams ONCE sequentially into 32 KiB L1d, precomputes per-block activation
                // sums/scales once per superblock (8x fewer calls), keeps fp[Rows] and base
                // live in YMM registers across all blocks of the superblock (zero hot-loop
                // spills), and pairs (g=0+1) and (g=2+3) in INT16 (2x fewer vpmaddwd).
                if (kb_start >= kb_end)
                {
                    if (!accumulate)
                    {
                        for (int r = 0; r < Rows; ++r)
                            for (int s = 0; s < 8; ++s)
                                _mm256_storeu_ps(outputs[r] + s * 8, _mm256_setzero_ps());
                    }
                    return;
                }
                alignas(32) float fp_spill[Rows][8][8];
                for (int first = kb_start; first < kb_end;)
                {
                    const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                    const int nb = last - first;
                    const bool is_first_sb = (first == kb_start);
                    const bool is_last_sb = (last == kb_end);
                    const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
                    const auto *sb_unit0 = data + geometry.blockOffset(0, first);
                    const char *const next_sb = (last < kb_end)
                        ? reinterpret_cast<const char *>(data + geometry.blockOffset(0, last))
                        : nullptr;
                    if (next_sb)
                    {
                        const char *const nh = reinterpret_cast<const char *>(data + geometry.headerOffset(0, last));
                        _mm_prefetch(nh, _MM_HINT_T0);
                        _mm_prefetch(nh + 64, _MM_HINT_T0);
                    }
                    int low_shift[Rows][8];
                    int high_shift[Rows][8];
                    float act_scale[Rows][8];
                    for (int t = 0; t < nb; ++t)
                    {
#pragma GCC unroll 2
                        for (int r = 0; r < Rows; ++r)
                        {
                            const Q8_1Block &a = activations[r][first + t];
                            const int ls = activationLowHalfSum(a);
                            low_shift[r][t] = ls << 5;
                            high_shift[r][t] = (static_cast<int>(a.sum_qs) - ls) << 5;
                            act_scale[r][t] = nativeQuantisedFP16ScaleToFP32(a.d);
                        }
                    }

                    for (int s = 0; s < 8; ++s)
                    {
                        const int z = s / 2;
                        const int z_half = s % 2;
                        const __m256 base = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(bases + s * 8)));
                        __m256 fp[Rows];
#pragma GCC unroll 2
                        for (int r = 0; r < Rows; ++r)
                        {
                            if (is_first_sb)
                                fp[r] = accumulate ? _mm256_loadu_ps(outputs[r] + s * 8) : _mm256_setzero_ps();
                            else
                                fp[r] = _mm256_load_ps(fp_spill[r][s]);
                        }
                        const auto *unit = sb_unit0;
                        const char *pf_unit = next_sb;
                        const size_t pf_n_off = static_cast<size_t>(s & 3) * 64u;
                        for (int t = 0; t < nb; ++t, unit += geometry.block_stride)
                        {
                            // Spread all 26 cache lines (1,664 B) of the NEXT superblock's block `t`
                            // evenly across s=0..7 (~1 full superblock ahead, 100% cache-line coverage).
                            if (pf_unit)
                            {
                                if (s < 4)
                                {
                                    _mm_prefetch(pf_unit + pf_n_off + 0u, _MM_HINT_T0);
                                    _mm_prefetch(pf_unit + pf_n_off + 256u, _MM_HINT_T0);
                                    _mm_prefetch(pf_unit + pf_n_off + 512u, _MM_HINT_T0);
                                    _mm_prefetch(pf_unit + pf_n_off + 768u, _MM_HINT_T0);
                                }
                                else
                                {
                                    _mm_prefetch(pf_unit + 1024u + pf_n_off, _MM_HINT_T0);
                                    _mm_prefetch(pf_unit + 1280u + pf_n_off, _MM_HINT_T0);
                                    if (s < 6)
                                        _mm_prefetch(pf_unit + 1536u + pf_n_off, _MM_HINT_T0);
                                }
                                pf_unit += geometry.block_stride;
                            }
                            const uint8_t *const nb_p = unit + z * 64 + z_half * 32;
                            const uint8_t *const hb_p = unit + 1024 + z * 16;
                            __m256i dl[Rows], dh[Rows];
#pragma GCC unroll 2
                            for (int r = 0; r < Rows; ++r)
                            {
                                dl[r] = _mm256_setzero_si256();
                                dh[r] = _mm256_setzero_si256();
                            }
                            for (int pair = 0; pair < 2; ++pair)
                            {
                                const int g0 = pair * 2;
                                __m256i pl[Rows], ph[Rows];
                                {
                                    const __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nb_p + g0 * 256));
                                    const __m256i wl0 = _mm256_or_si256(_mm256_and_si256(r0, nibble_mask), expandHighBitplanesAVX2(hb_p + g0 * 64, z_half));
#pragma GCC unroll 2
                                    for (int r = 0; r < Rows; ++r)
                                        pl[r] = _mm256_maddubs_epi16(wl0, _mm256_set1_epi32(packSignedActivationWord(activations[r][first + t], g0 * 4)));
                                    const __m256i wh0 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 4), nibble_mask), expandHighBitplanesAVX2(hb_p + (g0 + 4) * 64, z_half));
#pragma GCC unroll 2
                                    for (int r = 0; r < Rows; ++r)
                                        ph[r] = _mm256_maddubs_epi16(wh0, _mm256_set1_epi32(packSignedActivationWord(activations[r][first + t], g0 * 4 + 16)));
                                }
                                {
                                    const __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nb_p + (g0 + 1) * 256));
                                    const __m256i wl1 = _mm256_or_si256(_mm256_and_si256(r1, nibble_mask), expandHighBitplanesAVX2(hb_p + (g0 + 1) * 64, z_half));
#pragma GCC unroll 2
                                    for (int r = 0; r < Rows; ++r)
                                        dl[r] = _mm256_add_epi32(dl[r], _mm256_madd_epi16(
                                            _mm256_add_epi16(pl[r], _mm256_maddubs_epi16(wl1, _mm256_set1_epi32(packSignedActivationWord(activations[r][first + t], (g0 + 1) * 4)))),
                                            ones16));
                                    const __m256i wh1 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 4), nibble_mask), expandHighBitplanesAVX2(hb_p + (g0 + 5) * 64, z_half));
#pragma GCC unroll 2
                                    for (int r = 0; r < Rows; ++r)
                                        dh[r] = _mm256_add_epi32(dh[r], _mm256_madd_epi16(
                                            _mm256_add_epi16(ph[r], _mm256_maddubs_epi16(wh1, _mm256_set1_epi32(packSignedActivationWord(activations[r][first + t], (g0 + 1) * 4 + 16)))),
                                            ones16));
                                }
                            }
                            const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);
                            const auto sc = scalesFromBase(base, coefficients + s * 8);
#pragma GCC unroll 2
                            for (int r = 0; r < Rows; ++r)
                            {
                                const __m256 cl = _mm256_cvtepi32_ps(_mm256_sub_epi32(dl[r], _mm256_set1_epi32(low_shift[r][t])));
                                const __m256 ch = _mm256_cvtepi32_ps(_mm256_sub_epi32(dh[r], _mm256_set1_epi32(high_shift[r][t])));
                                const __m256 dot_term = _mm256_add_ps(_mm256_mul_ps(sc.low, cl), _mm256_mul_ps(sc.high, ch));
                                fp[r] = accumulateQ6AVX2<Ordered>(fp[r], _mm256_mul_ps(_mm256_set1_ps(act_scale[r][t]), dot_term));
                            }
                        }
#pragma GCC unroll 2
                        for (int r = 0; r < Rows; ++r)
                        {
                            if (is_last_sb)
                                _mm256_storeu_ps(outputs[r] + s * 8, fp[r]);
                            else
                                _mm256_store_ps(fp_spill[r][s], fp[r]);
                        }
                    }
                    first = last;
                }
                return;
            }

            // Rows = 2..4: zero-spill 8-col superblock-outer with hoisted superblock base & per-block scales.
            // Splitting low-half and high-half passes over the 1.6 KiB L1d-hot unit keeps <= 12 live YMMs
            // even at Rows == 4 (eliminating all hot-loop spills while sharing every weight decode across rows).
            for (int segment = 0; segment < 8; ++segment)
            {
                const int z = segment / 2;
                const int z_half = segment % 2;
                alignas(32) float fp_buf[Rows][8];
#pragma GCC unroll 4
                for (int row = 0; row < Rows; ++row)
                    _mm256_store_ps(fp_buf[row],
                        accumulate ? _mm256_loadu_ps(outputs[row] + segment * 8) : _mm256_setzero_ps());

                for (int first = kb_start; first < kb_end;)
                {
                    const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                    const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
                    alignas(32) float base_buf[8];
                    _mm256_store_ps(base_buf, _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(bases + segment * 8))));
                    const auto *unit = data + geometry.blockOffset(0, first);
                    for (int kb = first; kb < last; ++kb, unit += geometry.block_stride)
                    {
                        const int pf_kb = (kb + 1 < kb_end) ? (kb + 1) : kb;
                        const char *const pf = reinterpret_cast<const char *>(data + geometry.blockOffset(0, pf_kb));
                        const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);
                        alignas(32) std::int32_t dl_buf[Rows][8];
                        __m256i dot_high[Rows];

                        if constexpr (Rows == 2)
                        {
                            // Rows == 2: dot_low[2] + dot_high[2] = only 4 YMMs -> single rolled pass, zero spills!
                            __m256i dl0 = _mm256_setzero_si256(), dl1 = _mm256_setzero_si256();
                            __m256i dh0 = _mm256_setzero_si256(), dh1 = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 0; g < 4; ++g)
                            {
                                _mm_prefetch(pf + g * 256 + z * 64 + z_half * 32, _MM_HINT_T0);
                                const __m256i raw = _mm256_load_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + z * 64 + z_half * 32));
                                const __m256i wl = _mm256_or_si256(_mm256_and_si256(raw, nibble_mask),
                                    expandHighBitplanesAVX2(unit + 1024 + g * 64 + z * 16, z_half));
                                dl0 = _mm256_add_epi32(dl0, _mm256_madd_epi16(
                                    _mm256_maddubs_epi16(wl, _mm256_set1_epi32(packSignedActivationWord(activations[0][kb], g * 4))), ones16));
                                dl1 = _mm256_add_epi32(dl1, _mm256_madd_epi16(
                                    _mm256_maddubs_epi16(wl, _mm256_set1_epi32(packSignedActivationWord(activations[1][kb], g * 4))), ones16));
                                const __m256i wh = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), nibble_mask),
                                    expandHighBitplanesAVX2(unit + 1024 + (g + 4) * 64 + z * 16, z_half));
                                dh0 = _mm256_add_epi32(dh0, _mm256_madd_epi16(
                                    _mm256_maddubs_epi16(wh, _mm256_set1_epi32(packSignedActivationWord(activations[0][kb], g * 4 + 16))), ones16));
                                dh1 = _mm256_add_epi32(dh1, _mm256_madd_epi16(
                                    _mm256_maddubs_epi16(wh, _mm256_set1_epi32(packSignedActivationWord(activations[1][kb], g * 4 + 16))), ones16));
                            }
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dl_buf[0]), dl0);
                            _mm256_store_si256(reinterpret_cast<__m256i *>(dl_buf[1]), dl1);
                            dot_high[0] = dh0;
                            dot_high[1] = dh1;
                        }
                        else
                        {
                            // Rows == 3 or 4: low-half pass then high-half pass (only Rows accumulators live per pass -> zero spills!).
                            __m256i dot_low[Rows];
#pragma GCC unroll 4
                            for (int row = 0; row < Rows; ++row)
                                dot_low[row] = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 0; g < 4; ++g)
                            {
                                _mm_prefetch(pf + g * 256 + z * 64 + z_half * 32, _MM_HINT_T0);
                                const __m256i raw = _mm256_load_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + z * 64 + z_half * 32));
                                const __m256i wl = _mm256_or_si256(_mm256_and_si256(raw, nibble_mask),
                                    expandHighBitplanesAVX2(unit + 1024 + g * 64 + z * 16, z_half));
#pragma GCC unroll 4
                                for (int row = 0; row < Rows; ++row)
                                    dot_low[row] = _mm256_add_epi32(dot_low[row], _mm256_madd_epi16(
                                        _mm256_maddubs_epi16(wl, _mm256_set1_epi32(packSignedActivationWord(activations[row][kb], g * 4))), ones16));
                            }
#pragma GCC unroll 4
                            for (int row = 0; row < Rows; ++row)
                            {
                                _mm256_store_si256(reinterpret_cast<__m256i *>(dl_buf[row]), dot_low[row]);
                                dot_high[row] = _mm256_setzero_si256();
                            }
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                            for (int g = 0; g < 4; ++g)
                            {
                                const __m256i raw = _mm256_load_si256(reinterpret_cast<const __m256i *>(unit + g * 256 + z * 64 + z_half * 32));
                                const __m256i wh = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), nibble_mask),
                                    expandHighBitplanesAVX2(unit + 1024 + (g + 4) * 64 + z * 16, z_half));
#pragma GCC unroll 4
                                for (int row = 0; row < Rows; ++row)
                                    dot_high[row] = _mm256_add_epi32(dot_high[row], _mm256_madd_epi16(
                                        _mm256_maddubs_epi16(wh, _mm256_set1_epi32(packSignedActivationWord(activations[row][kb], g * 4 + 16))), ones16));
                            }
                        }

                        const auto source_scales = scalesFromBase(_mm256_load_ps(base_buf), coefficients + segment * 8);
                        const __m256 scale_low = source_scales.low;
                        const __m256 scale_high = source_scales.high;
#pragma GCC unroll 4
                        for (int row = 0; row < Rows; ++row)
                        {
                            const Q8_1Block &activation = activations[row][kb];
                            const int low_sum = activationLowHalfSum(activation);
                            const int high_sum = static_cast<int>(activation.sum_qs) - low_sum;
                            const __m256i dl_v = _mm256_load_si256(reinterpret_cast<const __m256i *>(dl_buf[row]));
                            const __m256 corrected_low = _mm256_cvtepi32_ps(
                                _mm256_sub_epi32(dl_v, _mm256_slli_epi32(_mm256_set1_epi32(low_sum), 5)));
                            const __m256 corrected_high = _mm256_cvtepi32_ps(
                                _mm256_sub_epi32(dot_high[row], _mm256_slli_epi32(_mm256_set1_epi32(high_sum), 5)));
                            const __m256 low_term = _mm256_mul_ps(scale_low, corrected_low);
                            const __m256 high_term = _mm256_mul_ps(scale_high, corrected_high);
                            const __m256 dot_term = _mm256_add_ps(low_term, high_term);
                            const __m256 contribution = _mm256_mul_ps(
                                _mm256_set1_ps(nativeQuantisedFP16ScaleToFP32(activation.d)), dot_term);
                            _mm256_store_ps(fp_buf[row], accumulateQ6AVX2<Ordered>(_mm256_load_ps(fp_buf[row]), contribution));
                        }
                    }
                    first = last;
                }

#pragma GCC unroll 4
                for (int row = 0; row < Rows; ++row)
                    _mm256_storeu_ps(outputs[row] + segment * 8, _mm256_load_ps(fp_buf[row]));
            }
        }
        /**
         * @brief Invoke @p body with the arithmetic order of the matrix's numerical policy.
         * @param packed Prepared Q6_K matrix carrying its typed policy.
         * @param body Generic callable invoked as body.template operator()<Ordered>().
         * @details GPU-aligned experts take the ordered instantiation (earlier
         * NaN wins, see the file comment); backend-native matrices take the
         * unchanged plain-`+` instantiation. Resolved once per chunk call.
         */
        template <class Body>
        [[gnu::always_inline]] inline void withQ6Order(const CPUNativeQuantisedPackedWeights &packed, Body &&body)
        {
            if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
                body.template operator()<true>();
            else
                body.template operator()<false>();
        }
    } // namespace q6k_detail

#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
    /**
     * @brief Native Q6_K serial-shaped AVX-512 chunk.
     *
     * @param accumulate Load the existing output before consuming this K
     *        range. This preserves the serial per-K-block arithmetic when an
     *        ordinary prefill tile boundary materializes the accumulator.
     */
    inline void gemvQ6KNativeAVX512Chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *activation,
        float *output,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate = false,
        const std::uint8_t *next_chunk_data = nullptr,
        int stream_end = -1)
    {
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() {
            q6k_detail::rowsChunkAVX512<1, 4, Ordered>(
                packed, {activation}, {output}, chunk, kb_start, kb_end, accumulate, next_chunk_data, stream_end);
        });
    }

    /**
     * @brief Native Q6_K two-row AVX-512 verifier chunk.
     *
     * Two adjacent sixteen-column vectors are kept live together.  A
     * one-vector tile leaves too few independent DPBUSD chains to cover the
     * instruction latency and made grouped M=2 slower than two serial M=1
     * launches.  Two vectors provide eight integer dot chains plus four FP32
     * output accumulators while remaining within the AVX-512 register file.
     * This changes only column scheduling: each output lane still consumes K
     * blocks in the exact ascending order used by serial decode.
     */
    inline void gemmQ6KNativeTwoRowsAVX512Chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *activation0,
        const Q8_1Block *activation1,
        float *output0,
        float *output1,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate)
    {
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() {
            q6k_detail::twoRowsTwoVectorsChunkAVX512<Ordered>(
                packed, activation0, activation1, output0, output1, chunk, kb_start, kb_end, accumulate);
        });
    }

    /** @brief Native Q6_K three-row AVX-512 verifier chunk. */
    inline void gemmQ6KNativeThreeRowsAVX512Chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *activation0,
        const Q8_1Block *activation1,
        const Q8_1Block *activation2,
        float *output0,
        float *output1,
        float *output2,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate)
    {
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() {
            q6k_detail::wideRowsChunkAVX512<3, Ordered>(
                packed, activation0, activation1, activation2, nullptr, output0, output1, output2, nullptr,
                chunk, kb_start, kb_end, accumulate);
        });
    }

    /** @brief Native Q6_K four-row AVX-512 verifier chunk. */
    inline void gemmQ6KNativeFourRowsAVX512Chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *activation0,
        const Q8_1Block *activation1,
        const Q8_1Block *activation2,
        const Q8_1Block *activation3,
        float *output0,
        float *output1,
        float *output2,
        float *output3,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate)
    {
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() {
            q6k_detail::wideRowsChunkAVX512<4, Ordered>(
                packed, activation0, activation1, activation2, activation3, output0, output1, output2, output3,
                chunk, kb_start, kb_end, accumulate);
        });
    }

    /** @brief Native Q6_K multi-strip AVX-512 prefill chunk (3-row x 4z single-pass / 4-row x 2z). */
    template <std::size_t Rows>
    inline void gemmQ6KNativeMultiStripAVX512Chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const std::array<const Q8_1Block *, Rows> &activations,
        const std::array<float *, Rows> &outputs,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate)
    {
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() {
            q6k_detail::genericRowsChunkAVX512<Rows, Ordered, false>(
                packed, activations, outputs, chunk, kb_start, kb_end, accumulate);
        });
    }

    /** @brief Single 16-column AVX-512 Q6_K subchunk (`z_sub` in [0,3]) for fine-grained low-M decode. */
    template <std::size_t Rows>
    inline void gemmQ6KNativeSubchunk16AVX512(
        const CPUNativeQuantisedPackedWeights &packed,
        const std::array<const Q8_1Block *, Rows> &activations,
        const std::array<float *, Rows> &outputs,
        int chunk,
        int z_sub,
        int kb_start,
        int kb_end,
        bool accumulate)
    {
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() {
            q6k_detail::genericRowsChunkAVX512<Rows, Ordered, true>(
                packed, activations, outputs, chunk, kb_start, kb_end, accumulate, z_sub);
        });
    }

    /**
     * @brief Materialize or fold a partition range `[p_start, p_end)` for M=1 AVX-512 Q6_K
     *        in one superblock-hoisted pass with continuous cross-partition/chunk prefetch (0-ULP).
     *
     * @note Uses explicit named ZMM registers (`base0..3`, `fp0..3`, `dl0..3`, `dh0..3`) and
     *       128B-pair staggered prefetches matching `genericRowsChunkAVX512<1, Ordered, false>`
     *       for zero ZMM spills and full Cascade Lake DRAM streaming bandwidth.
     */
    template <bool FoldIntoDst = false>
    inline void gemvQ6KNativeAVX512PartitionRangeUnfolded(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *activation,
        float *dst,
        int chunk,
        int blocks,
        int p_start,
        int p_end,
        int bpt,
        const std::uint8_t *next_chunk_data = nullptr,
        const std::uint8_t *next_chunk_header = nullptr)
    {
        if (!packed.usesQ6KNativeDualScale())
            throw std::invalid_argument("Native Q6_K AVX-512 unfolded kernel received another packed encoding");
        if (p_start >= p_end)
        {
            if constexpr (FoldIntoDst)
                std::fill_n(dst, 64, 0.0f);
            return;
        }
        const auto geometry = q6k_detail::q6Geometry(packed);
        const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
        const int bpr = packed.blocks_per_row;
        const int kb_total_end = std::min(p_end * bpt, blocks);
        const int pf_dist = avx512_cache_plan::decodeStreamPrefetchBlocksAVX512(geometry.block_stride);
        const int pf_l1 = avx512_cache_plan::decodeStreamL1PrefetchBlocksAVX512(geometry.block_stride);
        const bool use_t1 = avx512_cache_plan::decodeStreamPrefetchT1AVX512();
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
        const __m512i nibble_mask = _mm512_set1_epi8(0x0F);
        const __m512i v16 = _mm512_set1_epi8(0x10);
        const __m512i v32 = _mm512_set1_epi8(0x20);

        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() LLAMINAR_Q6K_EXACT_FP {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            __m512 base0 = _mm512_setzero_ps(), base1 = _mm512_setzero_ps();
            __m512 base2 = _mm512_setzero_ps(), base3 = _mm512_setzero_ps();
            int cur_sb_end = -1;
            for (int p = p_start; p < p_end; ++p)
            {
                const int kb_start = p * bpt;
                const int kb_end = std::min(kb_start + bpt, blocks);
                if (kb_start >= kb_end)
                {
                    if constexpr (FoldIntoDst)
                    {
                        if (p == p_start)
                            std::fill_n(dst, 64, 0.0f);
                    }
                    else
                    {
                        std::fill_n(dst + static_cast<std::size_t>(p - p_start) * 64u, 64, 0.0f);
                    }
                    continue;
                }
                __m512 fp0 = _mm512_setzero_ps(), fp1 = _mm512_setzero_ps();
                __m512 fp2 = _mm512_setzero_ps(), fp3 = _mm512_setzero_ps();
                for (int kb = kb_start; kb < kb_end;)
                {
                    if (kb >= cur_sb_end)
                    {
                        cur_sb_end = static_cast<int>(geometry.superblockEnd(kb));
                        const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, kb));
                        base0 = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(bases + 0)));
                        base1 = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(bases + 16)));
                        base2 = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(bases + 32)));
                        base3 = _mm512_cvtph_ps(_mm256_load_si256(reinterpret_cast<const __m256i *>(bases + 48)));
                    }
                    const int sub_end = std::min(kb_end, cur_sb_end);
                    for (; kb < sub_end; ++kb)
                    {
                        const auto *unit = data + geometry.blockOffset(0, kb);
                        const char *const pf_t1 = avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                            data, next_chunk_data, geometry, kb, kb_total_end, bpr, pf_dist);
                        const char *const pf_t0 = use_t1
                            ? avx512_cache_plan::resolveSuperblockStreamPrefetchPtrAVX512(
                                  data, next_chunk_data, geometry, kb, kb_total_end, bpr, pf_l1)
                            : nullptr;
                        auto prefetch_sb_hdr = [&]<bool IsT1>(int dist) noexcept {
                            const char *nh = nullptr;
                            if (kb + dist < kb_total_end)
                            {
                                if (kb + dist == cur_sb_end)
                                    nh = reinterpret_cast<const char *>(data + geometry.headerOffset(0, cur_sb_end));
                            }
                            else if (kb + dist == kb_total_end)
                            {
                                if (next_chunk_header != nullptr)
                                    nh = reinterpret_cast<const char *>(next_chunk_header);
                                else if (next_chunk_data != nullptr)
                                    nh = reinterpret_cast<const char *>(next_chunk_data + geometry.headerOffset(0, 0));
                            }
                            if (nh != nullptr)
                            {
                                if constexpr (IsT1)
                                {
                                    _mm_prefetch(nh, _MM_HINT_T1);
                                    _mm_prefetch(nh + 64, _MM_HINT_T1);
                                }
                                else
                                {
                                    _mm_prefetch(nh, _MM_HINT_T0);
                                    _mm_prefetch(nh + 64, _MM_HINT_T0);
                                }
                            }
                        };
                        if (use_t1)
                        {
                            prefetch_sb_hdr.template operator()<true>(pf_dist);
                            prefetch_sb_hdr.template operator()<false>(pf_l1);
                        }
                        else
                        {
                            prefetch_sb_hdr.template operator()<false>(pf_dist);
                        }
                        const Q8_1Block &act = activation[kb];
                        __m512i dl0 = _mm512_setzero_si512(), dl1 = _mm512_setzero_si512();
                        __m512i dl2 = _mm512_setzero_si512(), dl3 = _mm512_setzero_si512();
                        __m512i dh0 = _mm512_setzero_si512(), dh1 = _mm512_setzero_si512();
                        __m512i dh2 = _mm512_setzero_si512(), dh3 = _mm512_setzero_si512();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (int group = 0; group < 4; ++group)
                        {
                            const std::size_t goff = static_cast<std::size_t>(group) * 256u;
                            emit_pf(pf_t1, pf_t0, goff + 0u);
                            emit_pf(pf_t1, pf_t0, goff + 64u);
                            emit_pf(pf_t1, pf_t0, goff + 128u);
                            emit_pf(pf_t1, pf_t0, goff + 192u);
                            emit_pf(pf_t1, pf_t0, 1024u + static_cast<std::size_t>(group) * 128u + 0u);
                            emit_pf(pf_t1, pf_t0, 1024u + static_cast<std::size_t>(group) * 128u + 64u);
                            const __m512i a_lo = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(act, group * 4));
                            const __m512i a_hi = _mm512_set1_epi32(q6k_detail::packSignedActivationWord(act, group * 4 + 16));
                            const uint8_t *n_ptr = unit + group * 256;
                            const uint8_t *hl_ptr = unit + 1024 + group * 64;
                            const uint8_t *hh_ptr = unit + 1024 + (group + 4) * 64;

                            auto step = [&](int z, __m512i &dl, __m512i &dh) noexcept {
                                const __m512i raw = _mm512_load_si512(n_ptr + z * 64);
                                uint64_t m0, m1, m2, m3;
                                std::memcpy(&m0, hl_ptr + z * 16, sizeof(m0));
                                std::memcpy(&m1, hl_ptr + z * 16 + 8, sizeof(m1));
                                __m512i wl = _mm512_and_si512(raw, nibble_mask);
                                wl = _mm512_mask_add_epi8(wl, static_cast<__mmask64>(m0), wl, v16);
                                wl = _mm512_mask_add_epi8(wl, static_cast<__mmask64>(m1), wl, v32);
                                dl = _mm512_dpbusd_epi32(dl, wl, a_lo);
                                std::memcpy(&m2, hh_ptr + z * 16, sizeof(m2));
                                std::memcpy(&m3, hh_ptr + z * 16 + 8, sizeof(m3));
                                __m512i wh = _mm512_and_si512(_mm512_srli_epi16(raw, 4), nibble_mask);
                                wh = _mm512_mask_add_epi8(wh, static_cast<__mmask64>(m2), wh, v16);
                                wh = _mm512_mask_add_epi8(wh, static_cast<__mmask64>(m3), wh, v32);
                                dh = _mm512_dpbusd_epi32(dh, wh, a_hi);
                            };
                            step(0, dl0, dh0);
                            step(1, dl1, dh1);
                            step(2, dl2, dh2);
                            step(3, dl3, dh3);
                        }
                        emit_pf(pf_t1, pf_t0, 1536u);
                        emit_pf(pf_t1, pf_t0, 1600u);
                        const int low_sum = q6k_detail::activationLowHalfSum(act);
                        const int high_sum = static_cast<int>(act.sum_qs) - low_sum;
                        const __m512i low_center = _mm512_slli_epi32(_mm512_set1_epi32(low_sum), 5);
                        const __m512i high_center = _mm512_slli_epi32(_mm512_set1_epi32(high_sum), 5);
                        const __m512 act_scale = _mm512_set1_ps(nativeQuantisedFP16ScaleToFP32(act.d));
                        const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);

                        auto finish = [&](int z, __m512 base, __m512 &fp, __m512i dl, __m512i dh) noexcept {
                            const __m512i words = _mm512_cvtepu16_epi32(_mm256_load_si256(
                                reinterpret_cast<const __m256i *>(coefficients + z * 16)));
                            const __m512 sl = _mm512_mul_ps(base, _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 24), 24)));
                            const __m512 sh = _mm512_mul_ps(base, _mm512_cvtepi32_ps(_mm512_srai_epi32(_mm512_slli_epi32(words, 16), 24)));
                            const __m512 low_term = _mm512_mul_ps(sl, _mm512_cvtepi32_ps(_mm512_sub_epi32(dl, low_center)));
                            const __m512 high_term = _mm512_mul_ps(sh, _mm512_cvtepi32_ps(_mm512_sub_epi32(dh, high_center)));
                            const __m512 contribution = _mm512_mul_ps(act_scale, _mm512_add_ps(low_term, high_term));
                            fp = q6k_detail::accumulateQ6AVX512<Ordered>(fp, contribution);
                        };
                        finish(0, base0, fp0, dl0, dh0);
                        finish(1, base1, fp1, dl1, dh1);
                        finish(2, base2, fp2, dl2, dh2);
                        finish(3, base3, fp3, dl3, dh3);
                    }
                }
                if constexpr (FoldIntoDst)
                {
                    if (p == p_start)
                    {
                        _mm512_storeu_ps(dst + 0, fp0);
                        _mm512_storeu_ps(dst + 16, fp1);
                        _mm512_storeu_ps(dst + 32, fp2);
                        _mm512_storeu_ps(dst + 48, fp3);
                    }
                    else
                    {
                        _mm512_storeu_ps(dst + 0, addOrderedAVX512(_mm512_loadu_ps(dst + 0), fp0));
                        _mm512_storeu_ps(dst + 16, addOrderedAVX512(_mm512_loadu_ps(dst + 16), fp1));
                        _mm512_storeu_ps(dst + 32, addOrderedAVX512(_mm512_loadu_ps(dst + 32), fp2));
                        _mm512_storeu_ps(dst + 48, addOrderedAVX512(_mm512_loadu_ps(dst + 48), fp3));
                    }
                }
                else
                {
                    float *const out_p = dst + static_cast<std::size_t>(p - p_start) * 64u;
                    _mm512_storeu_ps(out_p + 0, fp0);
                    _mm512_storeu_ps(out_p + 16, fp1);
                    _mm512_storeu_ps(out_p + 32, fp2);
                    _mm512_storeu_ps(out_p + 48, fp3);
                }
            }
        });
    }
#endif

    /**
     * @brief Native Q6_K serial-shaped AVX2 chunk.
     *
     * @param accumulate Load the existing output before consuming this K
     *        range. This preserves the serial per-K-block arithmetic when an
     *        ordinary prefill tile boundary materializes the accumulator.
     */
    inline void gemvQ6KNativeAVX2Chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *activation,
        float *output,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate = false,
        const std::uint8_t *next_chunk_data = nullptr,
        const avx2_cache_plan::Activation4BitLutAVX2 *act_lut = nullptr,
        int stream_end = -1)
    {
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() {
            q6k_detail::rowsChunkAVX2<1, Ordered>(
                packed, {activation}, {output}, chunk, kb_start, kb_end, accumulate, next_chunk_data, act_lut, stream_end);
        });
    }

    /**
     * @brief Single 16-column AVX2 Q6_K subchunk (`z_sub` in `[0, 3]`) for LM head exact refinement.
     *
     * Reads only the 16-column slice (`4x64B` nibbles + high-bit bytes + 16 scales) per K-block
     * (4x less DRAM than 64-col chunk) with dual-level `T1+T0` cache-adaptive prefetching and
     * 0-ULP bit-exact arithmetic identical to `rowsChunkAVX2<1, Ordered>`. Writes 16 FP32 outputs
     * directly to `output[0..15]`.
     */
    inline void gemvQ6KNativeAVX2Subchunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *activation,
        float *output,
        int chunk,
        int z_sub,
        int kb_start,
        int kb_end,
        bool accumulate = false,
        const std::uint8_t *next_chunk_data = nullptr,
        int next_z_sub = 0)
    {
        if (!packed.usesQ6KNativeDualScale())
            throw std::invalid_argument("Native Q6_K AVX2 subchunk received another packed encoding");
        if (z_sub < 0 || z_sub >= 4)
            throw std::invalid_argument("Native Q6_K AVX2 subchunk requires z_sub in [0, 3]");
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() LLAMINAR_Q6K_EXACT_FP {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
            const auto geometry = q6k_detail::q6Geometry(packed);
            const auto *data = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
            const __m256i nibble_mask = _mm256_set1_epi8(0x0F);
            const __m256i ones16 = _mm256_set1_epi16(1);
            const __m256i rep_mask = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
                2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
            const __m256i bit_sel = _mm256_setr_epi8(
                1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80),
                1, 2, 4, 8, 16, 32, 64, static_cast<char>(0x80));
            const __m256i v10 = _mm256_set1_epi8(0x10);
            const __m256i v20 = _mm256_set1_epi8(0x20);
            auto expand_hi = [&](const uint8_t *src, int half) noexcept -> __m256i {
                int32_t lm = 0, hm = 0;
                std::memcpy(&lm, src + static_cast<size_t>(half) * 4u, 4);
                std::memcpy(&hm, src + 8u + static_cast<size_t>(half) * 4u, 4);
                const __m256i lp = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(lm), rep_mask), bit_sel), bit_sel);
                const __m256i hp = _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(_mm256_set1_epi32(hm), rep_mask), bit_sel), bit_sel);
                return _mm256_or_si256(_mm256_and_si256(lp, v10), _mm256_and_si256(hp, v20));
            };
            auto scalesFromBase = [](__m256 base, const std::uint16_t *coefficients) noexcept -> q6k_detail::SourceScalesAVX256 {
                const __m256i words = _mm256_cvtepu16_epi32(
                    _mm_load_si128(reinterpret_cast<const __m128i *>(coefficients)));
                const __m256 low = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(words, 24), 24));
                const __m256 high = _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(words, 16), 24));
                return {_mm256_mul_ps(base, low), _mm256_mul_ps(base, high)};
            };
            const int bpr = packed.blocks_per_row;
            const int pf_dist = avx2_cache_plan::decodeStreamPrefetchBlocksAVX2(geometry.block_stride);
            const int pf_l1 = avx2_cache_plan::decodeStreamL1PrefetchBlocksAVX2(geometry.block_stride);
            const bool use_t1 = avx2_cache_plan::decodeStreamPrefetchT1AVX2();
            const std::size_t zoff_cur = static_cast<std::size_t>(z_sub) * 64u;
            const std::size_t zoff_nxt = static_cast<std::size_t>(next_z_sub) * 64u;
            const std::size_t coeff_cur = 1536u + static_cast<std::size_t>(z_sub) * 32u;
            const std::size_t coeff_nxt = 1536u + static_cast<std::size_t>(next_z_sub) * 32u;
            auto prefetch_sub_unit = [&]<bool IsT1>(const char *p, std::size_t zoff, std::size_t coff) noexcept {
                if (p == nullptr)
                    return;
                if constexpr (IsT1)
                {
                    _mm_prefetch(p + zoff + 0u, _MM_HINT_T1);
                    _mm_prefetch(p + zoff + 256u, _MM_HINT_T1);
                    _mm_prefetch(p + zoff + 512u, _MM_HINT_T1);
                    _mm_prefetch(p + zoff + 768u, _MM_HINT_T1);
                    _mm_prefetch(p + 1024u + 0u, _MM_HINT_T1);
                    _mm_prefetch(p + 1024u + 64u, _MM_HINT_T1);
                    _mm_prefetch(p + 1024u + 128u, _MM_HINT_T1);
                    _mm_prefetch(p + 1024u + 192u, _MM_HINT_T1);
                    _mm_prefetch(p + 1280u + 0u, _MM_HINT_T1);
                    _mm_prefetch(p + 1280u + 64u, _MM_HINT_T1);
                    _mm_prefetch(p + 1280u + 128u, _MM_HINT_T1);
                    _mm_prefetch(p + 1280u + 192u, _MM_HINT_T1);
                    _mm_prefetch(p + coff, _MM_HINT_T1);
                }
                else
                {
                    _mm_prefetch(p + zoff + 0u, _MM_HINT_T0);
                    _mm_prefetch(p + zoff + 256u, _MM_HINT_T0);
                    _mm_prefetch(p + zoff + 512u, _MM_HINT_T0);
                    _mm_prefetch(p + zoff + 768u, _MM_HINT_T0);
                    _mm_prefetch(p + 1024u + 0u, _MM_HINT_T0);
                    _mm_prefetch(p + 1024u + 64u, _MM_HINT_T0);
                    _mm_prefetch(p + 1024u + 128u, _MM_HINT_T0);
                    _mm_prefetch(p + 1024u + 192u, _MM_HINT_T0);
                    _mm_prefetch(p + 1280u + 0u, _MM_HINT_T0);
                    _mm_prefetch(p + 1280u + 64u, _MM_HINT_T0);
                    _mm_prefetch(p + 1280u + 128u, _MM_HINT_T0);
                    _mm_prefetch(p + 1280u + 192u, _MM_HINT_T0);
                    _mm_prefetch(p + coff, _MM_HINT_T0);
                }
            };
            __m256 acc0 = accumulate ? _mm256_loadu_ps(output + 0) : _mm256_setzero_ps();
            __m256 acc1 = accumulate ? _mm256_loadu_ps(output + 8) : _mm256_setzero_ps();
            const int s0 = z_sub * 2;
            for (int first = kb_start; first < kb_end;)
            {
                const int last = std::min(kb_end, static_cast<int>(geometry.superblockEnd(first)));
                const auto *bases = reinterpret_cast<const std::uint16_t *>(data + geometry.headerOffset(0, first));
                const __m256 base0 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(bases + (s0 + 0) * 8)));
                const __m256 base1 = _mm256_cvtph_ps(_mm_load_si128(reinterpret_cast<const __m128i *>(bases + (s0 + 1) * 8)));
                const auto *unit = data + geometry.blockOffset(0, first);
                for (int kb = first; kb < last; ++kb, unit += geometry.block_stride)
                {
                    const char *const pf_t1 = avx2_cache_plan::resolveSuperblockStreamPrefetchPtrAVX2(
                        data, next_chunk_data, geometry, kb, kb_end, bpr, pf_dist);
                    const bool t1_next = (kb + pf_dist >= kb_end);
                    if (use_t1)
                    {
                        const char *const pf_t0 = avx2_cache_plan::resolveSuperblockStreamPrefetchPtrAVX2(
                            data, next_chunk_data, geometry, kb, kb_end, bpr, pf_l1);
                        const bool t0_next = (kb + pf_l1 >= kb_end);
                        prefetch_sub_unit.template operator()<true>(pf_t1, t1_next ? zoff_nxt : zoff_cur, t1_next ? coeff_nxt : coeff_cur);
                        prefetch_sub_unit.template operator()<false>(pf_t0, t0_next ? zoff_nxt : zoff_cur, t0_next ? coeff_nxt : coeff_cur);
                    }
                    else
                    {
                        prefetch_sub_unit.template operator()<false>(pf_t1, t1_next ? zoff_nxt : zoff_cur, t1_next ? coeff_nxt : coeff_cur);
                    }
                    const Q8_1Block &a = activation[kb];
                    const int ls = q6k_detail::activationLowHalfSum(a);
                    const int low_shift_s = ls << 5;
                    const int high_shift_s = (static_cast<int>(a.sum_qs) - ls) << 5;
                    const float act_scale_s = nativeQuantisedFP16ScaleToFP32(a.d);
                    int32_t act_words[8];
                    std::memcpy(act_words, a.qs, 32);
                    const auto *coefficients = reinterpret_cast<const std::uint16_t *>(unit + 1536);
                    for (int z_half = 0; z_half < 2; ++z_half)
                    {
                        const int s = s0 + z_half;
                        const uint8_t *const nb_p = unit + z_sub * 64 + z_half * 32;
                        const uint8_t *const hb_p = unit + 1024 + z_sub * 16;
                        __m256i dl = _mm256_setzero_si256();
                        __m256i dh = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (int pair = 0; pair < 2; ++pair)
                        {
                            const int g0 = pair * 2;
                            const __m256i r0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nb_p + g0 * 256));
                            const __m256i pl = _mm256_maddubs_epi16(
                                _mm256_or_si256(_mm256_and_si256(r0, nibble_mask), expand_hi(hb_p + g0 * 64, z_half)),
                                _mm256_set1_epi32(act_words[g0]));
                            const __m256i ph = _mm256_maddubs_epi16(
                                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r0, 4), nibble_mask), expand_hi(hb_p + (g0 + 4) * 64, z_half)),
                                _mm256_set1_epi32(act_words[g0 + 4]));
                            const __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(nb_p + (g0 + 1) * 256));
                            dl = _mm256_add_epi32(dl, _mm256_madd_epi16(_mm256_add_epi16(pl, _mm256_maddubs_epi16(
                                _mm256_or_si256(_mm256_and_si256(r1, nibble_mask), expand_hi(hb_p + (g0 + 1) * 64, z_half)),
                                _mm256_set1_epi32(act_words[g0 + 1]))), ones16));
                            dh = _mm256_add_epi32(dh, _mm256_madd_epi16(_mm256_add_epi16(ph, _mm256_maddubs_epi16(
                                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(r1, 4), nibble_mask), expand_hi(hb_p + (g0 + 5) * 64, z_half)),
                                _mm256_set1_epi32(act_words[g0 + 5]))), ones16));
#if defined(__GNUC__) || defined(__clang__)
                            asm volatile("" : "+x"(dl), "+x"(dh));
#endif
                        }
                        const auto sc = scalesFromBase(z_half == 0 ? base0 : base1, coefficients + s * 8);
                        const __m256 cl = _mm256_cvtepi32_ps(_mm256_sub_epi32(dl, _mm256_set1_epi32(low_shift_s)));
                        const __m256 ch = _mm256_cvtepi32_ps(_mm256_sub_epi32(dh, _mm256_set1_epi32(high_shift_s)));
                        const __m256 dot_term = _mm256_add_ps(_mm256_mul_ps(sc.low, cl), _mm256_mul_ps(sc.high, ch));
                        const __m256 contrib = _mm256_mul_ps(_mm256_set1_ps(act_scale_s), dot_term);
                        if (z_half == 0)
                            acc0 = q6k_detail::accumulateQ6AVX2<Ordered>(acc0, contrib);
                        else
                            acc1 = q6k_detail::accumulateQ6AVX2<Ordered>(acc1, contrib);
                    }
                }
                first = last;
            }
            _mm256_storeu_ps(output + 0, acc0);
            _mm256_storeu_ps(output + 8, acc1);
        });
    }

    /** @brief Native Q6_K two-row AVX2 verifier chunk. */
    inline void gemmQ6KNativeTwoRowsAVX2Chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *activation0,
        const Q8_1Block *activation1,
        float *output0,
        float *output1,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate)
    {
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() {
            q6k_detail::rowsChunkAVX2<2, Ordered>(
                packed, {activation0, activation1}, {output0, output1}, chunk, kb_start, kb_end, accumulate);
        });
    }

    /** @brief Native Q6_K three-row AVX2 verifier chunk. */
    inline void gemmQ6KNativeThreeRowsAVX2Chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *activation0,
        const Q8_1Block *activation1,
        const Q8_1Block *activation2,
        float *output0,
        float *output1,
        float *output2,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate)
    {
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() {
            q6k_detail::rowsChunkAVX2<3, Ordered>(
                packed, {activation0, activation1, activation2}, {output0, output1, output2},
                chunk, kb_start, kb_end, accumulate);
        });
    }

    /** @brief Native Q6_K four-row AVX2 verifier/prefill chunk. */
    inline void gemmQ6KNativeFourRowsAVX2Chunk(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *activation0,
        const Q8_1Block *activation1,
        const Q8_1Block *activation2,
        const Q8_1Block *activation3,
        float *output0,
        float *output1,
        float *output2,
        float *output3,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate)
    {
        q6k_detail::withQ6Order(packed, [&]<bool Ordered>() {
            q6k_detail::rowsChunkAVX2<4, Ordered>(
                packed, {activation0, activation1, activation2, activation3},
                {output0, output1, output2, output3}, chunk, kb_start, kb_end, accumulate);
        });
    }

#undef LLAMINAR_Q6K_EXACT_FP

} // namespace llaminar2::cpu::native_quantised
