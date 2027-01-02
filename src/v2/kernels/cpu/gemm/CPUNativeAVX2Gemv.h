/**
 * @file CPUNativeAVX2Gemv.h
 * @brief AVX2 GEMV/GEMM kernels using saturation-safe emulated VNNI.
 *
 * These kernels read the SAME packed weight format as the AVX512 VNNI kernels
 * (CPUNativeQuantisedGemv.h). Each 64-byte ZMM slot is processed as two 32-byte
 * YMM halves, and 8 YMM accumulators cover the same 64 columns that 4 ZMM
 * accumulators cover in AVX512.
 * GPU-aligned K folds retain the original serial NaN operand precedence as
 * well as the fixed finite arithmetic tree; native FMA paths remain unchanged.
 *
 * Both AVX512 and AVX2 paths are always compiled (no #ifdef gates) so they
 * can be tested against each other on AVX512 hardware via runtime dispatch.
 *
 * Performance note: AVX2 processes half the data per instruction vs AVX512,
 * so expect ~1.5-2× slower throughput. The packed weight layout is unchanged.
 */

#pragma once

#include <immintrin.h>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <algorithm>

#include "CPUNativeQuantisedAVX2CachePlan.h"
#include "CPUNativeQuantisedWeightPacker.h"
#include "CPUNativeQuantisedContributionContract.h"
#include "CPUNativeQuantisedFP16.h"
#include "CPUNativeOrderedKTile.h"
#include "CPUNativeQuantisedQ6Kernels.h"
#include "CPUNativeQuantisedQ5X86Kernels.h"
#include "CPUNativeQuantisedMultiScaleKernels.h"
#include "CPUNativeQuantisedAVX2CompactKernels.h"
#include "CPUNativeQuantisedPackedWeightsSIMD.h"
#include "CPUNativeQuantisedOutputVector.h"
#include "VNNIEmulation.h"
#include "tensors/BlockStructures.h"
#include "tensors/SIMDHelpers.h"

namespace llaminar2::cpu::native_quantised
{

    // =========================================================================
    // Decode LUT tables for nibble → signed int8 mapping
    // =========================================================================
    // Only nonlinear codebooks consume a lookup. Q4_0 and Q4_1/Q4_K
    // decode directly to their unsigned nibble indices.
    // =========================================================================

    namespace avx2_luts
    {
        // IQ4_NL: nibble → non-linear codebook
        alignas(16) static constexpr int8_t IQ4_NL_DECODE_LUT[16] = {
            -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        // MXFP4: nibble → doubled E2M1 value (mxfp4::kValues)
        alignas(16) static constexpr int8_t MXFP4_DECODE_LUT[16] = {
            0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    } // namespace avx2_luts

    /** @brief Choose the established unsigned zero point of the AVX-512 nibble decoder.
     * @param codebook Original nibble codec (5 includes both Q4_1 and Q4_K).
     * @return z such that the unsigned decoder publishes w + z.
     * @details The previous sum((a+128)*w) - 128*sum(w) and the new
     * sum(a*(w+z)) - z*sum(a) are both exactly sum(a*w) in INT32. At
     * 32 terms, the biased dot has magnitude at most 32*128*255.
     */
    inline constexpr int nibbleWeightBias(uint8_t codebook) noexcept
    {
        return codebook == 5 ? 0 : codebook == 0 ? 8 : codebook == kNativeQuantisedQ2_0Codebook ? 1 : 128;
    }

    /** @return Four signed activation bytes, in native dot order. */
    inline int32_t nativeActivationWord(const Q8_1Block &block, int first) noexcept
    {
        int32_t word;
        std::memcpy(&word, block.qs + first, sizeof(word));
        return word;
    }

    /** @brief Exact dot of unsigned weights and signed activations without pair saturation.
     * @details Splitting off bit 7 bounds both maddubs pair sums to int16, even
     * for a=-128 and w=255. Widen each sum before recombining the two parts.
     */
    inline __m256i dotUnsignedWeightsAVX2(__m256i dot, __m256i weight, __m256i activation) noexcept
    {
        const auto high_bit = _mm256_set1_epi8(-128);
        const auto ones = _mm256_set1_epi16(1);
        const auto low = _mm256_maddubs_epi16(_mm256_andnot_si256(high_bit, weight), activation);
        const auto high = _mm256_maddubs_epi16(_mm256_and_si256(high_bit, weight), activation);
        return _mm256_add_epi32(dot, _mm256_add_epi32(_mm256_madd_epi16(low, ones), _mm256_madd_epi16(high, ones)));
    }

    /** @brief Integer domain of an admitted AVX2 nibble codebook. */
    enum class NibbleDotAVX2 { Linear, SmallLUT, SignedLUT, Q2_0 };

    /** @brief Select the AVX2 dot from the immutable source codebook.
     * @param codebook Original codebook retained in admitted nibble weights.
     * @return Domain of the decoded bytes feeding the exact integer dot.
     * @throws std::invalid_argument If a non-nibble codebook reached this leaf.
     */
    inline NibbleDotAVX2 nibbleDotAVX2(uint8_t codebook)
    {
        switch (codebook)
        {
        case native_quantised_formats::Q4_0.codebook_id:
        case native_quantised_formats::Q4_1.codebook_id:
            return NibbleDotAVX2::Linear;
        case kNativeQuantisedMXFP4Codebook:
            return NibbleDotAVX2::SmallLUT;
        case native_quantised_formats::IQ4_NL.codebook_id:
            return NibbleDotAVX2::SignedLUT;
        case kNativeQuantisedQ2_0Codebook:
            return NibbleDotAVX2::Q2_0;
        }
        throw std::invalid_argument("NativeQuantised AVX2 nibble dot requires a nibble codebook");
    }

    /** @brief Unpack byte @p sub (0..3) of each 32-bit lane into 4 unsigned 2-bit Q2_0 codes [0..3]. */
    inline __m256i unpackQ2_0SubgroupAVX2(__m256i raw, int sub) noexcept
    {
        const __m256i b = _mm256_and_si256(
            sub == 0 ? raw : _mm256_srli_epi32(raw, sub * 8), _mm256_set1_epi32(0xFF));
        const __m256i q0 = _mm256_and_si256(b, _mm256_set1_epi32(0x03));
        const __m256i q1 = _mm256_and_si256(_mm256_slli_epi32(b, 6), _mm256_set1_epi32(0x0300));
        const __m256i q2 = _mm256_and_si256(_mm256_slli_epi32(b, 12), _mm256_set1_epi32(0x030000));
        const __m256i q3 = _mm256_and_si256(_mm256_slli_epi32(b, 18), _mm256_set1_epi32(0x03000000));
        return _mm256_or_si256(_mm256_or_si256(q0, q1), _mm256_or_si256(q2, q3));
    }

    /**
     * @brief Append a nibble dot without splitting even the nonlinear IQ4 weights.
     * @tparam Domain Whether decoded bytes are small unsigned or native signed IQ4.
     * @param dot Register chain for at most four groups of one nibble plane.
     * @param weight Decoded nibble values in VNNI lane order.
     * @param activation Four signed activation bytes broadcast to each column.
     * @return Two INT16 pair sums per column, or a single INT32 sum for signed IQ4.
     *
     * Linear and offset MXFP4 weights are bounded by 15 and 24. Four groups
     * contribute eight products per INT16 lane, bounded by 8*24*128=24576.
     * IQ4's signed range [-127,113] excludes -128, so SIMD<8>::dot transfers
     * the activation sign exactly but widens each group before accumulating.
     */
    template <NibbleDotAVX2 Domain>
    inline __m256i dotNibbleAVX2(__m256i dot, __m256i weight, __m256i activation) noexcept
    {
        if constexpr (Domain == NibbleDotAVX2::SignedLUT)
        {
            using Ops = multi_scale::SIMD<8>;
            using I = Ops::I;
            return std::bit_cast<__m256i>(Ops::dot(std::bit_cast<I>(dot), std::bit_cast<I>(weight),
                std::bit_cast<I>(activation)));
        }
        else
            return _mm256_add_epi16(dot, _mm256_maddubs_epi16(weight, activation));
    }

    /** @brief Finish the exact 32-term dot without narrowing a nonlinear codebook's sum.
     * Linear nibbles can merge their two chains before widening (16*15*128 < 32768).
     * Offset MXFP4 instead widens each chain independently before the merge.
     */
    template <NibbleDotAVX2 Domain>
    inline __m256i finishNibbleDotAVX2(__m256i low, __m256i high) noexcept
    {
        if constexpr (Domain == NibbleDotAVX2::Linear || Domain == NibbleDotAVX2::Q2_0)
            return _mm256_madd_epi16(_mm256_add_epi16(low, high), _mm256_set1_epi16(1));
        if constexpr (Domain == NibbleDotAVX2::SmallLUT)
        {
            const auto ones = _mm256_set1_epi16(1);
            return _mm256_add_epi32(_mm256_madd_epi16(low, ones), _mm256_madd_epi16(high, ones));
        }
        return _mm256_add_epi32(low, high);
    }

    /** @brief Decode one nibble per byte after low/high extraction.
     * @tparam Domain Linear codebook or a nonlinear lookup program.
     * @param indices Values in [0,15] in prepared column order.
     * @param lut Immutable byte lookup table for nonlinear codebooks.
     * @return The original indices for linear codebooks or decoded LUT bytes.
     */
    template <NibbleDotAVX2 Domain>
    inline __m256i decodeNibbleAVX2(__m256i indices, __m256i lut) noexcept
    {
        if constexpr (Domain == NibbleDotAVX2::Linear)
            return indices;
        else
            return _mm256_shuffle_epi8(lut, indices);
    }

    /** @return Activation-sum multiplier needed by the AVX2 integer operand domain. */
    template <NibbleDotAVX2 Domain>
    inline int nibbleWeightBiasAVX2(uint8_t codebook) noexcept
    {
        if constexpr (Domain == NibbleDotAVX2::Linear)
            return codebook == native_quantised_formats::Q4_0.codebook_id ? 8 : 0;
        if constexpr (Domain == NibbleDotAVX2::Q2_0)
            return 1;
        if constexpr (Domain == NibbleDotAVX2::SmallLUT)
            return 12;
        return 0;
    }

    /** @brief Dot one native signed Q8 group using a recentered unsigned weight operand. */
    inline __m256i dotSignedQ8WeightsAVX2(__m256i dot, __m256i weights, const Q8_1Block &activation,
                                          int first) noexcept
    {
        auto a = nativeActivationWord(activation, first);
        return dotUnsignedWeightsAVX2(dot, _mm256_xor_si256(weights, _mm256_set1_epi8(-128)), _mm256_set1_epi32(a));
    }

    /** @brief Return true if any signed byte in @p block equals INT8_MIN (-128).
     * Production Q8 activation quantizers clamp to [-127, 127], so this is false
     * on all production activations while protecting synthetic edge-case tests
     * where `vpsignb(a, w)` on `(-128, <0)` would wrap.
     */
    [[gnu::always_inline]] inline bool q8BlockHasInt8MinAVX2(const Q8_1Block &block) noexcept
    {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(block.qs));
        const __m256i eq = _mm256_cmpeq_epi8(v, _mm256_set1_epi8(-128));
        return !_mm256_testz_si256(eq, eq);
    }

    template <std::size_t Rows>
    struct SignedQ8DotsAVX2
    {
        __m256i values[Rows];
    };

    /** @brief Exact signed Q8 dot fallback for blocks containing INT8_MIN activations.
     * Split the unsigned form of each signed weight into two nibbles. Each
     * plane accumulates 16 products per pair lane in [-30720,30480] before
     * widening once. Multiplying the upper dot by 16 and subtracting the
     * usual activation-side bias recovers the signed result in INT32.
     */
    template <std::size_t Rows>
    inline SignedQ8DotsAVX2<Rows> dotSignedQ8BlockAVX2(const uint8_t *weights,
        const std::array<const Q8_1Block *, Rows> &activation) noexcept
    {
        static_assert(Rows >= 1 && Rows <= 4);
        SignedQ8DotsAVX2<Rows> low{}, high{};
        const auto mask = _mm256_set1_epi8(15);
        const auto bias = _mm256_set1_epi8(8);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (int g = 0; g < 8; ++g)
        {
            const auto raw = _mm256_load_si256(reinterpret_cast<const __m256i *>(weights + g * 256));
            const auto lo = _mm256_and_si256(raw, mask);
            const auto hi = _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(raw, 4), mask), bias);
#pragma GCC unroll 4
            for (std::size_t row = 0; row < Rows; ++row)
            {
                const auto a = _mm256_set1_epi32(nativeActivationWord(*activation[row], g * 4));
                low.values[row] = _mm256_add_epi16(low.values[row], _mm256_maddubs_epi16(lo, a));
                high.values[row] = _mm256_add_epi16(high.values[row], _mm256_maddubs_epi16(hi, a));
            }
        }
        SignedQ8DotsAVX2<Rows> result;
        const auto ones = _mm256_set1_epi16(1);
#pragma GCC unroll 4
        for (std::size_t row = 0; row < Rows; ++row)
        {
            const auto lo = _mm256_madd_epi16(low.values[row], ones);
            const auto hi = _mm256_slli_epi32(_mm256_madd_epi16(high.values[row], ones), 4);
            result.values[row] = _mm256_sub_epi32(_mm256_add_epi32(lo, hi),
                _mm256_set1_epi32(128 * activation[row]->sum_qs));
        }
        return result;
    }

    /** @brief Exact signed Q8 dot using vpabsb(w)+vpsignb(a,w)+vpmaddubsw+vpmaddwd.
     * Exact for all signed weights w in [-128, 127] and all activations a in [-127, 127]
     * (2 * 128 * 127 = 32512 <= 32767 -> zero INT16 pair saturation and zero bias).
     * Callers guard synthetic INT8_MIN activation bytes via q8BlockHasInt8MinAVX2().
     */
    template <std::size_t Rows>
    [[gnu::always_inline]] inline SignedQ8DotsAVX2<Rows> dotSignedQ8BlockFastAVX2(const uint8_t *weights,
        const std::array<const Q8_1Block *, Rows> &activation) noexcept
    {
        static_assert(Rows >= 1 && Rows <= 4);
        SignedQ8DotsAVX2<Rows> dots{};
        const __m256i ones = _mm256_set1_epi16(1);
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
        for (int g = 0; g < 8; ++g)
        {
            const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(weights + g * 256));
            const __m256i aw = _mm256_abs_epi8(w);
#pragma GCC unroll 4
            for (std::size_t row = 0; row < Rows; ++row)
            {
                const __m256i a = _mm256_set1_epi32(nativeActivationWord(*activation[row], g * 4));
                const __m256i p16 = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(a, w));
                dots.values[row] = _mm256_add_epi32(dots.values[row], _mm256_madd_epi16(p16, ones));
            }
        }
        return dots;
    }

    /** @brief Non-capturing M=1 64-col streaming Q8_0/Q8_1/Q8_K AVX2 microkernel (zero spills, dual-level T1+T0). */
    template <bool UseT1, bool NoMinWeight, CPUProjectionNumericalPolicy Policy>
    [[gnu::always_inline]] inline void projectSignedQ8M1KernelAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const uint8_t *__restrict chunk_base,
        const uint8_t *__restrict next_chunk_data,
        const Q8_1Block *__restrict a0,
        float *__restrict c0,
        int kb_start,
        int kb_end,
        int bpr,
        std::size_t block_stride,
        std::size_t data_stride,
        int pf_dist,
        int pf_l1,
        bool accumulate,
        int stream_end = -1) noexcept
    {
        const int pf_end = (stream_end > kb_end) ? stream_end : kb_end;
        const __m256i ones = _mm256_set1_epi16(1);
        alignas(32) float acc_buf[8][8];
#pragma GCC unroll 8
        for (int s = 0; s < 8; ++s)
            _mm256_store_ps(acc_buf[s], accumulate ? _mm256_loadu_ps(c0 + s * 8) : _mm256_setzero_ps());

        const uint8_t *unit = chunk_base + static_cast<std::size_t>(kb_start) * block_stride;
        for (int kb = kb_start; kb < kb_end; ++kb, unit += block_stride)
        {
            const Q8_1Block &ab = a0[kb];
            const char *const pf_t1 = avx2_cache_plan::resolveFixedStreamPrefetchPtrAVX2(
                unit, next_chunk_data, kb, pf_end, bpr, pf_dist, block_stride);
            const char *const pf_t0 = UseT1
                ? avx2_cache_plan::resolveFixedStreamPrefetchPtrAVX2(
                      unit, next_chunk_data, kb, pf_end, bpr, pf_l1, block_stride)
                : nullptr;
            const float as = nativeQuantisedFP16ScaleToFP32(ab.d);
            const uint16_t *const sp = reinterpret_cast<const uint16_t *>(unit + data_stride);
            __m256i d0, d1, d2, d3, d4, d5, d6, d7;
            if constexpr (NoMinWeight)
            {
                // Exact for all w in [-127, 127] and ALL activations a in [-128, 127] (including INT8_MIN):
                // abs_epi8(a) in [0, 128] unsigned, sign_epi8(w, a) in [-127, 127] signed =>
                // pair sum <= 2*128*127 = 32512 <= 32767 (zero INT16 saturation), hoisting vpabsb 8x out of weight loop.
                // Pinning each accumulator (`asm volatile("" : "+x"(acc))`) prevents GCC from spilling 3 YMMs
                // inside g=0..7, matching our 73.7 GB/s (108% STREAM) cold-DRAM microbenchmark on AVX2.
                d0 = _mm256_setzero_si256(); d1 = _mm256_setzero_si256();
                d2 = _mm256_setzero_si256(); d3 = _mm256_setzero_si256();
                d4 = _mm256_setzero_si256(); d5 = _mm256_setzero_si256();
                d6 = _mm256_setzero_si256(); d7 = _mm256_setzero_si256();
                auto run_g = [&]<bool HasT1, bool HasT0>() noexcept {
                    const uint8_t *gp = unit;
                    const char *pfg1 = pf_t1;
                    const char *pfg0 = pf_t0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (int g = 0; g < 8; ++g, gp += 256)
                    {
                        if constexpr (UseT1)
                        {
                            if constexpr (HasT1)
                            {
                                _mm_prefetch(pfg1 + 0, _MM_HINT_T1);
                                _mm_prefetch(pfg1 + 64, _MM_HINT_T1);
                                _mm_prefetch(pfg1 + 128, _MM_HINT_T1);
                                _mm_prefetch(pfg1 + 192, _MM_HINT_T1);
                                pfg1 += 256;
                            }
                            if constexpr (HasT0)
                            {
                                _mm_prefetch(pfg0 + 0, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 64, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 128, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 192, _MM_HINT_T0);
                                pfg0 += 256;
                            }
                        }
                        else if constexpr (HasT1)
                        {
                            _mm_prefetch(pfg1 + 0, _MM_HINT_T0);
                            _mm_prefetch(pfg1 + 64, _MM_HINT_T0);
                            _mm_prefetch(pfg1 + 128, _MM_HINT_T0);
                            _mm_prefetch(pfg1 + 192, _MM_HINT_T0);
                            pfg1 += 256;
                        }
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(ab, g * 4));
                        const __m256i ava = _mm256_abs_epi8(va);
                        auto step = [&](const uint8_t *p, __m256i &acc) noexcept {
                            const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
                            const __m256i p16 = _mm256_maddubs_epi16(ava, _mm256_sign_epi8(w, va));
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
#if defined(__GNUC__) || defined(__clang__)
                            asm volatile("" : "+x"(acc));
#endif
                        };
                        step(gp + 0, d0);
                        step(gp + 32, d1);
                        step(gp + 64, d2);
                        step(gp + 96, d3);
                        step(gp + 128, d4);
                        step(gp + 160, d5);
                        step(gp + 192, d6);
                        step(gp + 224, d7);
                    }
                };
                if constexpr (UseT1)
                {
                    if (__builtin_expect(pf_t1 != nullptr && pf_t0 != nullptr, 1))
                        run_g.template operator()<true, true>();
                    else if (pf_t0 != nullptr)
                        run_g.template operator()<false, true>();
                    else if (pf_t1 != nullptr)
                        run_g.template operator()<true, false>();
                    else
                        run_g.template operator()<false, false>();
                }
                else
                {
                    if (__builtin_expect(pf_t1 != nullptr, 1))
                        run_g.template operator()<true, false>();
                    else
                        run_g.template operator()<false, false>();
                }
            }
            else if (__builtin_expect(q8BlockHasInt8MinAVX2(ab), 0))
            {
                const std::array<const Q8_1Block *, 1> blk{&ab};
                d0 = dotSignedQ8BlockAVX2(unit + 0 * 4, blk).values[0];
                d1 = dotSignedQ8BlockAVX2(unit + 8 * 4, blk).values[0];
                d2 = dotSignedQ8BlockAVX2(unit + 16 * 4, blk).values[0];
                d3 = dotSignedQ8BlockAVX2(unit + 24 * 4, blk).values[0];
                d4 = dotSignedQ8BlockAVX2(unit + 32 * 4, blk).values[0];
                d5 = dotSignedQ8BlockAVX2(unit + 40 * 4, blk).values[0];
                d6 = dotSignedQ8BlockAVX2(unit + 48 * 4, blk).values[0];
                d7 = dotSignedQ8BlockAVX2(unit + 56 * 4, blk).values[0];
            }
            else
            {
                d0 = _mm256_setzero_si256(); d1 = _mm256_setzero_si256();
                d2 = _mm256_setzero_si256(); d3 = _mm256_setzero_si256();
                d4 = _mm256_setzero_si256(); d5 = _mm256_setzero_si256();
                d6 = _mm256_setzero_si256(); d7 = _mm256_setzero_si256();
                auto run_g = [&]<bool HasT1, bool HasT0>() noexcept {
                    const uint8_t *gp = unit;
                    const char *pfg1 = pf_t1;
                    const char *pfg0 = pf_t0;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (int g = 0; g < 8; ++g, gp += 256)
                    {
                        if constexpr (UseT1)
                        {
                            if constexpr (HasT1)
                            {
                                _mm_prefetch(pfg1 + 0, _MM_HINT_T1);
                                _mm_prefetch(pfg1 + 64, _MM_HINT_T1);
                                _mm_prefetch(pfg1 + 128, _MM_HINT_T1);
                                _mm_prefetch(pfg1 + 192, _MM_HINT_T1);
                                pfg1 += 256;
                            }
                            if constexpr (HasT0)
                            {
                                _mm_prefetch(pfg0 + 0, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 64, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 128, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 192, _MM_HINT_T0);
                                pfg0 += 256;
                            }
                        }
                        else if constexpr (HasT1)
                        {
                            _mm_prefetch(pfg1 + 0, _MM_HINT_T0);
                            _mm_prefetch(pfg1 + 64, _MM_HINT_T0);
                            _mm_prefetch(pfg1 + 128, _MM_HINT_T0);
                            _mm_prefetch(pfg1 + 192, _MM_HINT_T0);
                            pfg1 += 256;
                        }
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(ab, g * 4));
                        auto step = [&](const uint8_t *p, __m256i &acc) noexcept {
                            const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
                            const __m256i p16 = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(va, w));
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ones));
#if defined(__GNUC__) || defined(__clang__)
                            asm volatile("" : "+x"(acc));
#endif
                        };
                        step(gp + 0, d0);
                        step(gp + 32, d1);
                        step(gp + 64, d2);
                        step(gp + 96, d3);
                        step(gp + 128, d4);
                        step(gp + 160, d5);
                        step(gp + 192, d6);
                        step(gp + 224, d7);
                    }
                };
                if constexpr (UseT1)
                {
                    if (__builtin_expect(pf_t1 != nullptr && pf_t0 != nullptr, 1))
                        run_g.template operator()<true, true>();
                    else if (pf_t0 != nullptr)
                        run_g.template operator()<false, true>();
                    else if (pf_t1 != nullptr)
                        run_g.template operator()<true, false>();
                    else
                        run_g.template operator()<false, false>();
                }
                else
                {
                    if (__builtin_expect(pf_t1 != nullptr, 1))
                        run_g.template operator()<true, false>();
                    else
                        run_g.template operator()<false, false>();
                }
            }
            if constexpr (UseT1)
            {
                if (pf_t1 != nullptr)
                {
                    const char *const pfs = pf_t1 + data_stride;
                    _mm_prefetch(pfs + 0, _MM_HINT_T1);
                    _mm_prefetch(pfs + 64, _MM_HINT_T1);
                }
                if (pf_t0 != nullptr)
                {
                    const char *const pfs = pf_t0 + data_stride;
                    _mm_prefetch(pfs + 0, _MM_HINT_T0);
                    _mm_prefetch(pfs + 64, _MM_HINT_T0);
                }
            }
            else if (pf_t1 != nullptr)
            {
                const char *const pfs = pf_t1 + data_stride;
                _mm_prefetch(pfs + 0, _MM_HINT_T0);
                _mm_prefetch(pfs + 64, _MM_HINT_T0);
            }
            _mm256_store_ps(acc_buf[0], accumulateSingleScaleBlockAVX2Static<Policy>(
                _mm256_load_ps(acc_buf[0]), d0, loadScales256(packed, sp + 0), as));
            _mm256_store_ps(acc_buf[1], accumulateSingleScaleBlockAVX2Static<Policy>(
                _mm256_load_ps(acc_buf[1]), d1, loadScales256(packed, sp + 8), as));
            _mm256_store_ps(acc_buf[2], accumulateSingleScaleBlockAVX2Static<Policy>(
                _mm256_load_ps(acc_buf[2]), d2, loadScales256(packed, sp + 16), as));
            _mm256_store_ps(acc_buf[3], accumulateSingleScaleBlockAVX2Static<Policy>(
                _mm256_load_ps(acc_buf[3]), d3, loadScales256(packed, sp + 24), as));
            _mm256_store_ps(acc_buf[4], accumulateSingleScaleBlockAVX2Static<Policy>(
                _mm256_load_ps(acc_buf[4]), d4, loadScales256(packed, sp + 32), as));
            _mm256_store_ps(acc_buf[5], accumulateSingleScaleBlockAVX2Static<Policy>(
                _mm256_load_ps(acc_buf[5]), d5, loadScales256(packed, sp + 40), as));
            _mm256_store_ps(acc_buf[6], accumulateSingleScaleBlockAVX2Static<Policy>(
                _mm256_load_ps(acc_buf[6]), d6, loadScales256(packed, sp + 48), as));
            _mm256_store_ps(acc_buf[7], accumulateSingleScaleBlockAVX2Static<Policy>(
                _mm256_load_ps(acc_buf[7]), d7, loadScales256(packed, sp + 56), as));
        }
#pragma GCC unroll 8
        for (int s = 0; s < 8; ++s)
            _mm256_storeu_ps(c0 + s * 8, _mm256_load_ps(acc_buf[s]));
    }

    /** @brief Non-capturing M=2 64-col streaming Q8_0/Q8_1/Q8_K AVX2 microkernel (zero spills, dual-level T1+T0).
     * Walks two 32-col halves (128B contiguous per group = 2 cache lines), keeping all 8 INT32 strip
     * accumulators pinned in YMM registers, hoisting `abs(va0)/abs(va1)` 4x across strips when `NoMinWeight`,
     * and pacing paired `T1 + T0` prefetches across chunk boundaries (eliminates 57.7% DRAM miss stalls!).
     */
    template <bool UseT1, bool NoMinWeight, bool SumPairs, CPUProjectionNumericalPolicy Policy>
    [[gnu::noinline]] inline void projectSignedQ8M2KernelAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const uint8_t *__restrict chunk_base,
        const uint8_t *__restrict next_chunk_data,
        const Q8_1Block *__restrict a0,
        const Q8_1Block *__restrict a1,
        float *__restrict c0,
        float *__restrict c1,
        int kb_start,
        int kb_end,
        int bpr,
        std::size_t block_stride,
        std::size_t data_stride,
        int pf_dist,
        int pf_l1,
        bool accumulate,
        int stream_end = -1) noexcept
    {
        const int pf_end = (stream_end > kb_end) ? stream_end : kb_end;
        const __m256i ones = _mm256_set1_epi16(1);
        alignas(32) float fp_buf[2][8][8];
#pragma GCC unroll 8
        for (int s = 0; s < 8; ++s)
        {
            _mm256_store_ps(fp_buf[0][s], accumulate ? _mm256_loadu_ps(c0 + s * 8) : _mm256_setzero_ps());
            _mm256_store_ps(fp_buf[1][s], (accumulate && !SumPairs) ? _mm256_loadu_ps(c1 + s * 8) : _mm256_setzero_ps());
        }

        const uint8_t *unit = chunk_base + static_cast<std::size_t>(kb_start) * block_stride;
        for (int kb = kb_start; kb < kb_end; ++kb, unit += block_stride)
        {
            const Q8_1Block &ab0 = a0[kb];
            const Q8_1Block &ab1 = a1[kb];
            const char *const pf_t1 = avx2_cache_plan::resolveFixedStreamPrefetchPtrAVX2(
                unit, next_chunk_data, kb, pf_end, bpr, pf_dist, block_stride);
            const char *const pf_t0 = UseT1
                ? avx2_cache_plan::resolveFixedStreamPrefetchPtrAVX2(
                      unit, next_chunk_data, kb, pf_end, bpr, pf_l1, block_stride)
                : nullptr;
            const float as0 = nativeQuantisedFP16ScaleToFP32(ab0.d);
            const float as1 = nativeQuantisedFP16ScaleToFP32(ab1.d);
            const uint16_t *const sp_base = reinterpret_cast<const uint16_t *>(unit + data_stride);
            [[maybe_unused]] const bool has_min =
                NoMinWeight ? false : (q8BlockHasInt8MinAVX2(ab0) || q8BlockHasInt8MinAVX2(ab1));

            for (int half = 0; half < 2; ++half)
            {
                const int col = half * 32;
                const int s0 = half * 4;
                const std::size_t byte_off = static_cast<std::size_t>(col) * 4u;
                __m256i d00, d01, d02, d03;
                __m256i d10, d11, d12, d13;

                if constexpr (!NoMinWeight)
                {
                    if (__builtin_expect(has_min, 0))
                    {
                        const std::array<const Q8_1Block *, 2> blk{&ab0, &ab1};
                        const auto r0 = dotSignedQ8BlockAVX2(unit + (col + 0) * 4, blk);
                        const auto r1 = dotSignedQ8BlockAVX2(unit + (col + 8) * 4, blk);
                        const auto r2 = dotSignedQ8BlockAVX2(unit + (col + 16) * 4, blk);
                        const auto r3 = dotSignedQ8BlockAVX2(unit + (col + 24) * 4, blk);
                        d00 = r0.values[0]; d10 = r0.values[1];
                        d01 = r1.values[0]; d11 = r1.values[1];
                        d02 = r2.values[0]; d12 = r2.values[1];
                        d03 = r3.values[0]; d13 = r3.values[1];
                        goto finish_half;
                    }
                }

                d00 = _mm256_setzero_si256(); d01 = _mm256_setzero_si256();
                d02 = _mm256_setzero_si256(); d03 = _mm256_setzero_si256();
                d10 = _mm256_setzero_si256(); d11 = _mm256_setzero_si256();
                d12 = _mm256_setzero_si256(); d13 = _mm256_setzero_si256();
                {
                    auto run_g = [&]<bool HasT1, bool HasT0>() noexcept {
                        const uint8_t *gp = unit + byte_off;
                        const char *pfg1 = pf_t1 ? (pf_t1 + byte_off) : nullptr;
                        const char *pfg0 = pf_t0 ? (pf_t0 + byte_off) : nullptr;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                        for (int g = 0; g < 8; ++g, gp += 256)
                        {
                            if constexpr (UseT1)
                            {
                                if constexpr (HasT1)
                                {
                                    _mm_prefetch(pfg1 + 0, _MM_HINT_T1);
                                    _mm_prefetch(pfg1 + 64, _MM_HINT_T1);
                                    pfg1 += 256;
                                }
                                if constexpr (HasT0)
                                {
                                    _mm_prefetch(pfg0 + 0, _MM_HINT_T0);
                                    _mm_prefetch(pfg0 + 64, _MM_HINT_T0);
                                    pfg0 += 256;
                                }
                            }
                            else if constexpr (HasT1)
                            {
                                _mm_prefetch(pfg1 + 0, _MM_HINT_T0);
                                _mm_prefetch(pfg1 + 64, _MM_HINT_T0);
                                pfg1 += 256;
                            }
                            const __m256i va0 = _mm256_set1_epi32(nativeActivationWord(ab0, g * 4));
                            const __m256i va1 = _mm256_set1_epi32(nativeActivationWord(ab1, g * 4));
                            if constexpr (NoMinWeight)
                            {
                                const __m256i ava0 = _mm256_abs_epi8(va0);
                                const __m256i ava1 = _mm256_abs_epi8(va1);
                                auto step = [&](const uint8_t *p, __m256i &a0_acc, __m256i &a1_acc) noexcept {
                                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
                                    a0_acc = _mm256_add_epi32(a0_acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ava0, _mm256_sign_epi8(w, va0)), ones));
                                    a1_acc = _mm256_add_epi32(a1_acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ava1, _mm256_sign_epi8(w, va1)), ones));
                                };
                                step(gp + 0, d00, d10);
                                step(gp + 32, d01, d11);
                                step(gp + 64, d02, d12);
                                step(gp + 96, d03, d13);
                            }
                            else
                            {
                                auto step = [&](const uint8_t *p, __m256i &a0_acc, __m256i &a1_acc) noexcept {
                                    const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
                                    const __m256i aw = _mm256_abs_epi8(w);
                                    a0_acc = _mm256_add_epi32(a0_acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(va0, w)), ones));
                                    a1_acc = _mm256_add_epi32(a1_acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(va1, w)), ones));
                                };
                                step(gp + 0, d00, d10);
                                step(gp + 32, d01, d11);
                                step(gp + 64, d02, d12);
                                step(gp + 96, d03, d13);
                            }
#if defined(__GNUC__) || defined(__clang__)
                            asm volatile("" : "+x"(d00), "+x"(d01), "+x"(d02), "+x"(d03),
                                              "+x"(d10), "+x"(d11), "+x"(d12), "+x"(d13));
#endif
                        }
                    };
                    if constexpr (UseT1)
                    {
                        if (__builtin_expect(pf_t1 != nullptr && pf_t0 != nullptr, 1))
                            run_g.template operator()<true, true>();
                        else if (pf_t0 != nullptr)
                            run_g.template operator()<false, true>();
                        else if (pf_t1 != nullptr)
                            run_g.template operator()<true, false>();
                        else
                            run_g.template operator()<false, false>();
                    }
                    else
                    {
                        if (__builtin_expect(pf_t1 != nullptr, 1))
                            run_g.template operator()<true, false>();
                        else
                            run_g.template operator()<false, false>();
                    }
                }

            finish_half:
                if constexpr (UseT1)
                {
                    if (pf_t1 != nullptr)
                        _mm_prefetch(pf_t1 + data_stride + static_cast<std::size_t>(half) * 64u, _MM_HINT_T1);
                    if (pf_t0 != nullptr)
                        _mm_prefetch(pf_t0 + data_stride + static_cast<std::size_t>(half) * 64u, _MM_HINT_T0);
                }
                else if (pf_t1 != nullptr)
                {
                    _mm_prefetch(pf_t1 + data_stride + static_cast<std::size_t>(half) * 64u, _MM_HINT_T0);
                }
                const uint16_t *const sp = sp_base + col;
                const __m256 sc0 = loadScales256(packed, sp + 0);
                const __m256 sc1 = loadScales256(packed, sp + 8);
                const __m256 sc2 = loadScales256(packed, sp + 16);
                const __m256 sc3 = loadScales256(packed, sp + 24);
                _mm256_store_ps(fp_buf[0][s0 + 0], accumulateSingleScaleBlockAVX2Static<Policy>(_mm256_load_ps(fp_buf[0][s0 + 0]), d00, sc0, as0));
                _mm256_store_ps(fp_buf[0][s0 + 1], accumulateSingleScaleBlockAVX2Static<Policy>(_mm256_load_ps(fp_buf[0][s0 + 1]), d01, sc1, as0));
                _mm256_store_ps(fp_buf[0][s0 + 2], accumulateSingleScaleBlockAVX2Static<Policy>(_mm256_load_ps(fp_buf[0][s0 + 2]), d02, sc2, as0));
                _mm256_store_ps(fp_buf[0][s0 + 3], accumulateSingleScaleBlockAVX2Static<Policy>(_mm256_load_ps(fp_buf[0][s0 + 3]), d03, sc3, as0));
                _mm256_store_ps(fp_buf[1][s0 + 0], accumulateSingleScaleBlockAVX2Static<Policy>(_mm256_load_ps(fp_buf[1][s0 + 0]), d10, sc0, as1));
                _mm256_store_ps(fp_buf[1][s0 + 1], accumulateSingleScaleBlockAVX2Static<Policy>(_mm256_load_ps(fp_buf[1][s0 + 1]), d11, sc1, as1));
                _mm256_store_ps(fp_buf[1][s0 + 2], accumulateSingleScaleBlockAVX2Static<Policy>(_mm256_load_ps(fp_buf[1][s0 + 2]), d12, sc2, as1));
                _mm256_store_ps(fp_buf[1][s0 + 3], accumulateSingleScaleBlockAVX2Static<Policy>(_mm256_load_ps(fp_buf[1][s0 + 3]), d13, sc3, as1));
            }
        }
        if constexpr (SumPairs)
        {
#pragma GCC unroll 8
            for (int s = 0; s < 8; ++s)
                _mm256_storeu_ps(c0 + s * 8, _mm256_add_ps(_mm256_load_ps(fp_buf[0][s]), _mm256_load_ps(fp_buf[1][s])));
        }
        else
        {
#pragma GCC unroll 8
            for (int s = 0; s < 8; ++s)
            {
                _mm256_storeu_ps(c0 + s * 8, _mm256_load_ps(fp_buf[0][s]));
                _mm256_storeu_ps(c1 + s * 8, _mm256_load_ps(fp_buf[1][s]));
            }
        }
    }

    /** @brief Project one symmetric Q8 chunk with cache-line streaming and exact serial K order.
     * @tparam Rows Number of independently accumulated output rows (1..4).
     * @tparam SumPairs Publish pairwise row sums (row0+row1 into c[0], and for Rows==4 row2+row3 into c[2]).
     */
    template <std::size_t Rows, bool SumPairs, CPUProjectionNumericalPolicy Policy>
    inline void projectSignedQ8PolicyAVX2(const CPUNativeQuantisedPackedWeights &packed,
        const std::array<const Q8_1Block *, Rows> &a, const std::array<float *, Rows> &c,
        int chunk, int kb_start, int kb_end, bool accumulate,
        const uint8_t *next_chunk_data = nullptr, int stream_end = -1)
    {
        static_assert(Rows >= 1 && Rows <= 4);
        static_assert(!SumPairs || Rows == 2 || Rows == 4);
        const std::size_t block_stride = static_cast<std::size_t>(packed.interleaved_block_stride);
        const std::size_t data_stride = static_cast<std::size_t>(packed.data_stride);
        const int bpr = packed.blocks_per_row;
        const uint8_t *const chunk_base = packed.interleavedBase() +
            static_cast<std::size_t>(chunk) * static_cast<std::size_t>(bpr) * block_stride;

        if constexpr (Rows == 1)
        {
            const int pf_dist = avx2_cache_plan::decodeStreamPrefetchBlocksAVX2(block_stride);
            const int pf_l1 = avx2_cache_plan::decodeStreamL1PrefetchBlocksAVX2(block_stride);
            const bool use_t1 = avx2_cache_plan::decodeStreamPrefetchT1AVX2();
            const bool no_min_w = (packed.workspace_data_ == nullptr) && !packed.has_int8_min_weight;
            if (use_t1)
            {
                if (no_min_w)
                    projectSignedQ8M1KernelAVX2<true, true, Policy>(
                        packed, chunk_base, next_chunk_data, a[0], c[0],
                        kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1, accumulate, stream_end);
                else
                    projectSignedQ8M1KernelAVX2<true, false, Policy>(
                        packed, chunk_base, next_chunk_data, a[0], c[0],
                        kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1, accumulate, stream_end);
            }
            else
            {
                if (no_min_w)
                    projectSignedQ8M1KernelAVX2<false, true, Policy>(
                        packed, chunk_base, next_chunk_data, a[0], c[0],
                        kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1, accumulate, stream_end);
                else
                    projectSignedQ8M1KernelAVX2<false, false, Policy>(
                        packed, chunk_base, next_chunk_data, a[0], c[0],
                        kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1, accumulate, stream_end);
            }
            return;
        }
        if constexpr (Rows == 2)
        {
            const int pf_dist = avx2_cache_plan::decodeStreamPrefetchBlocksAVX2(block_stride);
            const int pf_l1 = avx2_cache_plan::decodeStreamL1PrefetchBlocksAVX2(block_stride);
            const bool use_t1 = avx2_cache_plan::decodeStreamPrefetchT1AVX2();
            const bool no_min_w = (packed.workspace_data_ == nullptr) && !packed.has_int8_min_weight;
            if (use_t1)
            {
                if (no_min_w)
                    projectSignedQ8M2KernelAVX2<true, true, SumPairs, Policy>(
                        packed, chunk_base, next_chunk_data, a[0], a[1], c[0], c[1],
                        kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1, accumulate, stream_end);
                else
                    projectSignedQ8M2KernelAVX2<true, false, SumPairs, Policy>(
                        packed, chunk_base, next_chunk_data, a[0], a[1], c[0], c[1],
                        kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1, accumulate, stream_end);
            }
            else
            {
                if (no_min_w)
                    projectSignedQ8M2KernelAVX2<false, true, SumPairs, Policy>(
                        packed, chunk_base, next_chunk_data, a[0], a[1], c[0], c[1],
                        kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1, accumulate, stream_end);
                else
                    projectSignedQ8M2KernelAVX2<false, false, SumPairs, Policy>(
                        packed, chunk_base, next_chunk_data, a[0], a[1], c[0], c[1],
                        kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1, accumulate, stream_end);
            }
            return;
        }
        // Rows == 3 or Rows == 4: 8-block L1d K-tiled single-pass streaming (zero hot-loop spills).
        // Streams each 17.4 KiB 8-block tile sequentially into 32 KiB L1d once instead of
        // re-streaming the whole K range 8x across strided 32B strips.
        if (kb_start >= kb_end)
        {
            if (!accumulate)
            {
                const __m256 z = _mm256_setzero_ps();
                if constexpr (SumPairs)
                {
                    for (int s = 0; s < 8; ++s)
                    {
                        _mm256_storeu_ps(c[0] + s * 8, z);
                        if constexpr (Rows == 4)
                            _mm256_storeu_ps(c[2] + s * 8, z);
                    }
                }
                else
                {
#pragma GCC unroll 4
                    for (std::size_t row = 0; row < Rows; ++row)
                        for (int s = 0; s < 8; ++s)
                            _mm256_storeu_ps(c[row] + s * 8, z);
                }
            }
            return;
        }
        alignas(32) float fp_buf[Rows][8][8];
        for (int kb0 = kb_start; kb0 < kb_end; kb0 += 8)
        {
            const int nb = std::min(8, kb_end - kb0);
            const bool is_first = (kb0 == kb_start);
            const bool is_last = (kb0 + nb == kb_end);
            bool any_min[8];
            float act_scales[Rows][8];
            for (int t = 0; t < nb; ++t)
            {
                bool m = false;
#pragma GCC unroll 4
                for (std::size_t r = 0; r < Rows; ++r)
                {
                    const Q8_1Block &ab = a[r][kb0 + t];
                    m = m || q8BlockHasInt8MinAVX2(ab);
                    act_scales[r][t] = nativeQuantisedFP16ScaleToFP32(ab.d);
                }
                any_min[t] = m;
            }
            const uint8_t *const tile_base = chunk_base + static_cast<std::size_t>(kb0) * block_stride;
            for (int s = 0; s < 8; ++s)
            {
                const int column = s * 8;
                __m256 fp[Rows];
#pragma GCC unroll 4
                for (std::size_t row = 0; row < Rows; ++row)
                {
                    if (is_first)
                    {
                        const bool load_existing = accumulate && (!SumPairs || (row % 2 == 0));
                        fp[row] = load_existing ? _mm256_loadu_ps(c[row] + column) : _mm256_setzero_ps();
                    }
                    else
                    {
                        fp[row] = _mm256_load_ps(fp_buf[row][s]);
                    }
                }
                const uint8_t *unit = tile_base;
                for (int t = 0; t < nb; ++t, unit += block_stride)
                {
                    std::array<const Q8_1Block *, Rows> block;
#pragma GCC unroll 4
                    for (std::size_t row = 0; row < Rows; ++row)
                        block[row] = a[row] + kb0 + t;
                    const auto dots = __builtin_expect(any_min[t], 0)
                        ? dotSignedQ8BlockAVX2<Rows>(unit + 4 * column, block)
                        : dotSignedQ8BlockFastAVX2<Rows>(unit + 4 * column, block);
                    const __m256 scale = loadScales256(
                        packed, reinterpret_cast<const uint16_t *>(unit + data_stride) + column);
#pragma GCC unroll 4
                    for (std::size_t row = 0; row < Rows; ++row)
                        fp[row] = accumulateSingleScaleBlockAVX2Static<Policy>(
                            fp[row], dots.values[row], scale, act_scales[row][t]);
                }
                if (is_last)
                {
                    if constexpr (SumPairs)
                    {
                        _mm256_storeu_ps(c[0] + column, _mm256_add_ps(fp[0], fp[1]));
                        if constexpr (Rows == 4)
                            _mm256_storeu_ps(c[2] + column, _mm256_add_ps(fp[2], fp[3]));
                    }
                    else
                    {
#pragma GCC unroll 4
                        for (std::size_t row = 0; row < Rows; ++row)
                            _mm256_storeu_ps(c[row] + column, fp[row]);
                    }
                }
                else
                {
#pragma GCC unroll 4
                    for (std::size_t row = 0; row < Rows; ++row)
                        _mm256_store_ps(fp_buf[row][s], fp[row]);
                }
            }
        }
    }

    /** @brief Project one symmetric Q8 chunk with a shared block dot (Rows = 1..4). */
    template <std::size_t Rows, bool SumPairs = false>
    inline void projectSignedQ8AVX2(const CPUNativeQuantisedPackedWeights &packed,
        const std::array<const Q8_1Block *, Rows> &a, const std::array<float *, Rows> &c,
        int chunk, int kb_start, int kb_end, bool accumulate,
        const uint8_t *next_chunk_data = nullptr, int stream_end = -1)
    {
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            projectSignedQ8PolicyAVX2<Rows, SumPairs, CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, a, c, chunk, kb_start, kb_end, accumulate, next_chunk_data, stream_end);
        else
            projectSignedQ8PolicyAVX2<Rows, SumPairs, CPUProjectionNumericalPolicy::BackendNative>(
                packed, a, c, chunk, kb_start, kb_end, accumulate, next_chunk_data, stream_end);
    }

    /** @brief L1d K-tiled 4-row x 8-col AVX2 Q8_0 prefill chunk projection over an arbitrary RowGrid.
     *
     * Keeps 8 K-blocks of each 8-column strip (2 KiB weights + 256 B hoisted FP32 scales)
     * 100% L1d-resident across all live row tiles while preserving 0-ULP bit-identical
     * ascending K-block accumulation and exact bounded N-tail stores.
     */
    template <CPUProjectionNumericalPolicy Policy, typename RowGrid>
    inline void projectSignedQ8PrefillChunkTilePolicyAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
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
        const int K_blocks = packed.blocks_per_row;
        const std::size_t block_stride = static_cast<std::size_t>(packed.interleaved_block_stride);
        const std::size_t data_stride = static_cast<std::size_t>(packed.data_stride);
        const uint8_t *const chunk_base = packed.interleavedBase() +
            static_cast<std::size_t>(chunk) * static_cast<std::size_t>(K_blocks) * block_stride;
        const int num_tiles = row_grid.tiles(4);

        auto load_vec = [&](const float *src, int col, bool acc) noexcept -> __m256 {
            if (!acc)
                return _mm256_setzero_ps();
            const int live = n_cols_actual - col;
            if (live >= 8)
                return _mm256_loadu_ps(src);
            const __m256i mask = _mm256_cmpgt_epi32(
                _mm256_set1_epi32(live), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            return _mm256_maskload_ps(src, mask);
        };
        auto store_vec = [&](float *dst, int col, __m256 val) noexcept {
            const int live = n_cols_actual - col;
            if (live >= 8)
                _mm256_storeu_ps(dst, val);
            else if (live > 0)
            {
                const __m256i mask = _mm256_cmpgt_epi32(
                    _mm256_set1_epi32(live), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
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

        // 32-row batch x 8-block K-tile outer -> 8 strips inner:
        // - Packs 32 rows x 8 blocks of Q8_1 activations into a contiguous 9.2 KiB L1d tile
        //   (eliminates 4 KiB L1d set-aliasing at K=4096/8192 and hoists FP16->FP32 & -128 checks 8x).
        // - Keeps acc[32][64] (8 KiB) + a_tile (9.2 KiB) + strip weights (2 KiB) < 20 KiB in L1d.
        // - Reads every 64B weight cache line sequentially once across strips and emits paired
        //   16-col NT stores on wide C outputs (row_stride >= 4096).
        constexpr int kTileBatch = 8; // 8 * 4 = 32 rows
        const int n_strips = (n_cols_actual + 7) / 8;
        const bool use_nt_pair = (!accumulate_initial) && (n_cols_actual == 64) &&
            (row_stride >= 4096) && ((row_stride % 16) == 0) &&
            ((reinterpret_cast<std::uintptr_t>(C_chunk_base) & 31u) == 0u);

        alignas(32) float acc[kTileBatch * 4][64];
        alignas(32) Q8_1Block a_tile[kTileBatch * 4][8];
        alignas(32) float a_scales[kTileBatch * 4][8];
        bool tile_any_min[kTileBatch][8];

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
                    _mm256_store_ps(acc[ri] + s * 8, load_vec(src + s * 8, s * 8, accumulate_initial));
            }
            for (int kb0 = kb_start; kb0 < kb_end; kb0 += 8)
            {
                const int nb = std::min(8, kb_end - kb0);
                // Pack 32 rows x nb Q8_1 blocks contiguously into L1d and hoist scales + -128 flags 8x!
                for (int ri = 0; ri < batch_rows; ++ri)
                {
                    const Q8_1Block *src_a = A_q8_all + static_cast<std::size_t>(row_indices[ri]) * K_blocks + kb0;
                    std::memcpy(a_tile[ri], src_a, static_cast<std::size_t>(nb) * sizeof(Q8_1Block));
                    for (int t = 0; t < nb; ++t)
                        a_scales[ri][t] = nativeQuantisedFP16ScaleToFP32(a_tile[ri][t].d);
                }
                for (int tg = 0; tg * 4 < batch_rows; ++tg)
                {
                    const int r_end = std::min(batch_rows, tg * 4 + 4);
                    for (int t = 0; t < nb; ++t)
                    {
                        bool any_m = false;
                        for (int ri = tg * 4; ri < r_end; ++ri)
                            any_m = any_m || q8BlockHasInt8MinAVX2(a_tile[ri][t]);
                        tile_any_min[tg][t] = any_m;
                    }
                }
                const uint8_t *const kb_base = chunk_base + static_cast<std::size_t>(kb0) * block_stride;
                for (int s = 0; s < n_strips; ++s)
                {
                    const int col = s * 8;
                    alignas(32) float sc_tile[8][8];
                    for (int t = 0; t < nb; ++t)
                    {
                        const uint8_t *const u = kb_base + static_cast<std::size_t>(t) * block_stride;
                        _mm256_store_ps(sc_tile[t], loadScales256(
                            packed, reinterpret_cast<const uint16_t *>(u + data_stride) + col));
                    }
                    auto run_rows = [&]<std::size_t R>(int ri0, int tg) noexcept {
                        __m256 fp[R];
#pragma GCC unroll 4
                        for (std::size_t r = 0; r < R; ++r)
                            fp[r] = _mm256_load_ps(acc[ri0 + static_cast<int>(r)] + col);
                        const uint8_t *unit = kb_base;
                        for (int t = 0; t < nb; ++t, unit += block_stride)
                        {
                            std::array<const Q8_1Block *, R> blk;
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                                blk[r] = &a_tile[ri0 + static_cast<int>(r)][t];
                            const auto dots = __builtin_expect(tile_any_min[tg][t], 0)
                                ? dotSignedQ8BlockAVX2<R>(unit + col * 4, blk)
                                : dotSignedQ8BlockFastAVX2<R>(unit + col * 4, blk);
                            const __m256 sc = _mm256_load_ps(sc_tile[t]);
#pragma GCC unroll 4
                            for (std::size_t r = 0; r < R; ++r)
                                fp[r] = accumulateSingleScaleBlockAVX2Static<Policy>(
                                    fp[r], dots.values[r], sc, a_scales[ri0 + static_cast<int>(r)][t]);
                        }
#pragma GCC unroll 4
                        for (std::size_t r = 0; r < R; ++r)
                            _mm256_store_ps(acc[ri0 + static_cast<int>(r)] + col, fp[r]);
                    };
                    int ri = 0, tg = 0;
                    for (; ri + 4 <= batch_rows; ri += 4, ++tg) run_rows.template operator()<4>(ri, tg);
                    if (ri + 3 <= batch_rows) { run_rows.template operator()<3>(ri, tg); ri += 3; ++tg; }
                    if (ri + 2 <= batch_rows) { run_rows.template operator()<2>(ri, tg); ri += 2; ++tg; }
                    if (ri < batch_rows) run_rows.template operator()<1>(ri, tg);
                }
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

    template <typename RowGrid>
    inline void projectSignedQ8PrefillChunkTileToBaseAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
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
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            projectSignedQ8PrefillChunkTilePolicyAVX2<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual, accumulate_initial, row_grid);
        else
            projectSignedQ8PrefillChunkTilePolicyAVX2<CPUProjectionNumericalPolicy::BackendNative>(
                packed, A_q8_all, C_chunk_base, chunk, kb_start, kb_end, row_stride, n_cols_actual, accumulate_initial, row_grid);
    }

    template <typename RowGrid>
    inline void projectSignedQ8PrefillChunkTileAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_all,
        float *C,
        int chunk,
        int kb_start,
        int kb_end,
        int ldc,
        int n_cols_actual,
        bool accumulate_initial,
        const RowGrid &row_grid)
    {
        projectSignedQ8PrefillChunkTileToBaseAVX2(
            packed, A_q8_all, C + static_cast<std::size_t>(chunk) * 64u, chunk, kb_start, kb_end,
            static_cast<std::size_t>(ldc), n_cols_actual, accumulate_initial, row_grid);
    }

    /** @return Recenter the unsigned Q8 weight operand using only the activation sum. */
    inline __m256i q8WeightBiasAVX2(const Q8_1Block &activation) noexcept
    { return _mm256_set1_epi32(128 * activation.sum_qs); }

    // =========================================================================
    // AVX2 decode LUT builder (selects correct LUT by codebook_id)
    // =========================================================================

    /** @brief Publish the AVX2 operand table associated with a nibble domain.
     * @param codebook_id Original nibble codebook, including its source aliases.
     * @return Native signed IQ4 table, offset MXFP4 table, or unused zero for linear decode.
     */
    inline __m256i build_decode_lut_avx2_for_codebook(uint8_t codebook_id)
    {
        switch (nibbleDotAVX2(codebook_id))
        {
        case NibbleDotAVX2::Linear:
        case NibbleDotAVX2::Q2_0:
            return _mm256_setzero_si256();
        case NibbleDotAVX2::SmallLUT:
            return _mm256_add_epi8(isa::build_decode_lut_avx2(avx2_luts::MXFP4_DECODE_LUT),
                _mm256_set1_epi8(nibbleWeightBiasAVX2<NibbleDotAVX2::SmallLUT>(codebook_id)));
        case NibbleDotAVX2::SignedLUT:
            return isa::build_decode_lut_avx2(avx2_luts::IQ4_NL_DECODE_LUT);
        }
        throw std::logic_error("Invalid NativeQuantised AVX2 nibble dot domain");
    }

    /** @brief Primary and secondary 8-lane AVX2 nibble scale factors. */
    struct NibbleFactors256
    {
        __m256 primary{};
        __m256 secondary{};
    };

    /** @brief Decode nibble factors in the caller's registers, without a hidden result buffer.
     * @tparam Domain Admitted nibble family which determines the possible factor layouts.
     * @param packed Prepared nibble matrix owning the source factor representation.
     * @param chunk Physical 64-column chunk.
     * @param block Logical 32-value reduction block.
     * @param column First of eight SIMD columns.
     * @return Exact primary and secondary factor lanes from the admitted representation.
     */
    template <NibbleDotAVX2 Domain>
    [[gnu::always_inline]] inline NibbleFactors256 loadNibbleFactors256(
        const CPUNativeQuantisedPackedWeights &packed, int chunk, int block, int column)
    {
        if constexpr (Domain == NibbleDotAVX2::Linear)
        {
            if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded)
            {
                const auto f = loadQ4KCodedFactors<8>(packed, chunk, block, column);
                return {.primary = std::bit_cast<__m256>(f.primary),
                        .secondary = std::bit_cast<__m256>(f.secondary)};
            }
        }
        if constexpr (Domain == NibbleDotAVX2::SmallLUT)
        {
            const auto e = _mm_loadu_si64(packed.admittedBlockUnit(chunk, block) + packed.data_stride + column);
            const auto biased = _mm_subs_epu8(e, _mm_set1_epi8(1));
            return {.primary = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu8_epi32(biased), 23))};
        }
        else
        {
            if constexpr (Domain == NibbleDotAVX2::SignedLUT)
            {
                if (packed.usesNibbleLUTSourceScale())
                    return {.primary = loadIQ4XSCodedScales<8>(packed, chunk, block, column)};
            }

            // The remaining ordinary nibble encodings have adjacent half
            // planes. The dispatch has already excluded every coded layout.
            const auto *scale = reinterpret_cast<const uint16_t *>(
                packed.admittedBlockUnit(chunk, block) + packed.data_stride) + column;
            return {.primary = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(scale))),
                    .secondary = packed.is_asymmetric ? _mm256_cvtph_ps(_mm_loadu_si128(
                        reinterpret_cast<const __m128i *>(scale + 64))) : _mm256_setzero_ps()};
        }
    }

    static_assert(native_quantised_formats::Q4_K.codebook_id == native_quantised_formats::Q4_1.codebook_id);
    static_assert(native_quantised_formats::IQ4_XS.codebook_id == native_quantised_formats::IQ4_NL.codebook_id);
    static_assert([] {
        for (int value : avx2_luts::IQ4_NL_DECODE_LUT)
            if (value == -128) return false;
        for (int value : avx2_luts::MXFP4_DECODE_LUT)
            if (value < -12 || value > 12) return false;
        return true;
    }(), "Native nibble tables must fit their exact AVX2 dot domains");

} // namespace llaminar2::cpu::native_quantised

#include "CPUNativeQuantisedAVX2Codebooks.h"

namespace llaminar2::cpu::native_quantised
{

    // =========================================================================
    // AVX2 GEMV: nibble path (Q4_0, IQ4_NL, Q4_1/Q4_K, IQ4_XS)
    // =========================================================================
    //
    // Processes one 64-column N-chunk using 8 YMM accumulators (8 cols each).
    // Each AVX512 ZMM load (64 bytes) is split into two YMM loads (32 bytes).
    // The nibble decode and VNNI accumulation use AVX2 equivalents.
    // =========================================================================

    /**
     * @brief Accumulate one eight-column AVX2 nibble segment over a K range.
     *
     * This is the single nibble dot/scale implementation shared by ordinary
     * GEMV and the device-ordered ExpertOverlay tree. Keeping the segment in a
     * register lets the latter reset and fold exact K partitions without a
     * scratch plane or an alternate arithmetic body.
     *
     * @param packed Prepared nibble matrix.
     * @param A_q8 Q8_1 activation row.
     * @param chunk Sixty-four-column output chunk.
     * @param kb_start First K block, inclusive.
     * @param kb_end Final K block, exclusive.
     * @param decode_lut Broadcast nibble codebook.
     * @param segment Eight-column segment within the chunk.
     * @param accumulator Initial FP32 value for the segment.
     * @return Updated FP32 segment.
     * @tparam Domain Exact integer operand domain of the prepared nibble weights.
     */
    template <NibbleDotAVX2 Domain>
    inline __m256 accumulateNibbleSegmentAVX2Impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        int chunk,
        int kb_start,
        int kb_end,
        const __m256i decode_lut,
        int segment,
        __m256 accumulator)
    {
        const int weight_bias = nibbleWeightBiasAVX2<Domain>(packed.codebook_id);
        const __m256i mask_0F = _mm256_set1_epi8(0x0F);
        const int z = segment / 2;
        const int byte_offset = (segment % 2) * 32;

        for (int kb = kb_start; kb < kb_end; ++kb)
        {
            const auto *unit = packed.admittedBlockUnit(chunk, kb);
            const Q8_1Block &activation = A_q8[kb];
            __m256i dot_low = _mm256_setzero_si256();
            __m256i dot_high = _mm256_setzero_si256();
            if constexpr (Domain == NibbleDotAVX2::Q2_0)
            {
                const __m256i raw0 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(unit + 0 * 256 + z * 64 + byte_offset));
                const __m256i raw1 = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i *>(unit + 1 * 256 + z * 64 + byte_offset));
                for (int sub = 0; sub < 4; ++sub)
                {
                    dot_low = dotNibbleAVX2<Domain>(dot_low, unpackQ2_0SubgroupAVX2(raw0, sub),
                        _mm256_set1_epi32(nativeActivationWord(activation, sub * 4)));
                    dot_high = dotNibbleAVX2<Domain>(dot_high, unpackQ2_0SubgroupAVX2(raw1, sub),
                        _mm256_set1_epi32(nativeActivationWord(activation, sub * 4 + 16)));
                }
            }
            else
            {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int group = 0; group < 4; ++group)
                {
                    const uint8_t *base =
                        unit + group * 256 + z * 64 + byte_offset;
                    const __m256i raw = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(base));
                    const __m256i low = decodeNibbleAVX2<Domain>(
                        _mm256_and_si256(raw, mask_0F), decode_lut);
                    const __m256i high = decodeNibbleAVX2<Domain>(
                        _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F), decode_lut);
                    dot_low = dotNibbleAVX2<Domain>(dot_low, low, _mm256_set1_epi32(nativeActivationWord(activation, group * 4)));
                    dot_high = dotNibbleAVX2<Domain>(dot_high, high, _mm256_set1_epi32(nativeActivationWord(activation, group * 4 + 16)));
                }
            }

            const __m256i corrected = _mm256_sub_epi32(
                finishNibbleDotAVX2<Domain>(dot_low, dot_high),
                _mm256_set1_epi32(weight_bias * activation.sum_qs));
            const auto factors = loadNibbleFactors256<Domain>(packed, chunk, kb, segment * 8);
            const float activation_scale =
                nativeQuantisedFP16ScaleToFP32(activation.d);
            if (packed.is_asymmetric)
            {
                accumulator = accumulateCorrectedSingleScaleBlockAVX2(
                    accumulator,
                    corrected,
                    factors.primary,
                    activation.sum_qs,
                    factors.secondary,
                    activation_scale,
                    packed.numerical_policy);
            }
            else
            {
                accumulator = accumulateSingleScaleBlockAVX2(
                    accumulator,
                    corrected,
                    factors.primary,
                    activation_scale,
                    packed.numerical_policy);
            }
        }
        return accumulator;
    }

    /** @brief Select the immutable nibble domain once before the K traversal. */
    inline __m256 accumulateNibbleSegmentAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        int chunk,
        int kb_start,
        int kb_end,
        const __m256i decode_lut,
        int segment,
        __m256 accumulator)
    {
        switch (nibbleDotAVX2(packed.codebook_id))
        {
        case NibbleDotAVX2::Linear:
            return accumulateNibbleSegmentAVX2Impl<NibbleDotAVX2::Linear>(packed, A_q8, chunk, kb_start, kb_end, decode_lut, segment, accumulator);
        case NibbleDotAVX2::SmallLUT:
            return accumulateNibbleSegmentAVX2Impl<NibbleDotAVX2::SmallLUT>(packed, A_q8, chunk, kb_start, kb_end, decode_lut, segment, accumulator);
        case NibbleDotAVX2::SignedLUT:
            return accumulateNibbleSegmentAVX2Impl<NibbleDotAVX2::SignedLUT>(packed, A_q8, chunk, kb_start, kb_end, decode_lut, segment, accumulator);
        case NibbleDotAVX2::Q2_0:
            return accumulateNibbleSegmentAVX2Impl<NibbleDotAVX2::Q2_0>(packed, A_q8, chunk, kb_start, kb_end, decode_lut, segment, accumulator);
        }
        throw std::logic_error("Invalid NativeQuantised AVX2 nibble dot domain");
    }

    /**
     * @brief Execute one serial-shaped AVX2 nibble chunk over a K range.
     *
     * @param accumulate Load `C` as the initial FP32 accumulator. Tile callers
     *        use this mode to materialize cache boundaries without changing
     *        the serial per-K-block reduction tree.
     */
    template<bool Bounded = false>
    inline void gemv_avx2_chunk_native(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int kb_start,
        int kb_end,
        const __m256i decode_lut,
        bool accumulate = false,
        int columns = 64,
        const uint8_t *next_chunk_data = nullptr)
    {
        if constexpr (!Bounded)
        {
            if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                packed.codebook_id == native_quantised_formats::Q4_K.codebook_id && packed.is_asymmetric)
                return multi_scale::x86::nibbleSingleScaleRowsAVX2<5, 1>(
                    packed, std::array{A_q8}, std::array{C}, chunk, kb_start, kb_end, accumulate, decode_lut, 1, 0, next_chunk_data);
            if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale &&
                packed.codebook_id == native_quantised_formats::IQ4_XS.codebook_id && !packed.is_asymmetric)
                return multi_scale::x86::nibbleSingleScaleRowsAVX2<4, 1>(
                    packed, std::array{A_q8}, std::array{C}, chunk, kb_start, kb_end, accumulate, decode_lut, 1, 0, next_chunk_data);
            if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT)
                return projectPlainNibbleAVX2<1>(
                    packed, std::array{A_q8}, std::array{C}, chunk, kb_start, kb_end, accumulate, decode_lut, 1, 0, next_chunk_data);
        }
        for (int segment = 0; segment < (Bounded ? (columns + 7) / 8 : 8); ++segment)
        {
            const __m256 initial = readProjectionOutputVector<Bounded, 8, __m256>(
                C, columns, segment * 8, accumulate);
            publishProjectionOutputVector<Bounded, 8>(
                C, columns, segment * 8,
                accumulateNibbleSegmentAVX2(
                    packed,
                    A_q8,
                    chunk,
                    kb_start,
                    kb_end,
                    decode_lut,
                    segment,
                    initial));
        }
    }

    // =========================================================================
    // AVX2 GEMV: non-nibble prepared encodings
    // =========================================================================

    /**
     * @brief Dispatch one non-nibble AVX2 chunk by its typed prepared encoding.
     *
     * Q6_K consumes its native dual-scale payload. Remaining codebooks use the
     * signed Q8 encoding below. Keeping the decision here makes
     * every serial and K-partition caller exhaustive over the packed ABI.
     *
     * @param accumulate Load `C` as the initial FP32 accumulator. The flag is
     *        forwarded to native Q6 as well as the signed Q8 path so every
     *        prepared encoding has identical tile-boundary semantics.
     */
    template<bool Bounded = false>
    inline void gemv_avx2_chunk_non_nibble(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate = false,
        int columns = 64,
        const uint8_t *next_chunk_data = nullptr,
        const avx2_cache_plan::Activation4BitLutAVX2 *act_lut = nullptr,
        int stream_end = -1)
    {
        if constexpr (Bounded)
        {
            if (columns < 64)
            {
                alignas(32) float tmp[64]{};
                if (accumulate)
                    std::memcpy(tmp, C, static_cast<size_t>(columns) * sizeof(float));
                gemv_avx2_chunk_non_nibble<false>(
                    packed, A_q8, tmp, chunk, kb_start, kb_end, accumulate, 64, next_chunk_data, act_lut, stream_end);
                std::memcpy(C, tmp, static_cast<size_t>(columns) * sizeof(float));
                return;
            }
        }
        (void)columns;
        if (packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale)
            return q5::dispatch<8>(packed, std::array{A_q8}, std::array{C},
                chunk, kb_start, kb_end, accumulate, 0, next_chunk_data, stream_end);
        if (packed.usesCompactMultiScale())
        {
            multi_scale::avx2_compact::dispatchAVX2(packed, std::array{A_q8}, std::array{C},
                                                    chunk, kb_start, kb_end, accumulate, 64, next_chunk_data, act_lut);
            return;
        }
        if (packed.usesQ6KNativeDualScale())
        {
            gemvQ6KNativeAVX2Chunk(
                packed, A_q8, C, chunk, kb_start, kb_end, accumulate, next_chunk_data, act_lut, stream_end);
            return;
        }
        if (!packed.usesSignedInt8SingleScale())
            throw std::invalid_argument(
                "AVX2 non-nibble GEMV received an unsupported packed encoding");
        if (!packed.is_asymmetric)
            return projectSignedQ8AVX2(packed, std::array{A_q8}, std::array{C}, chunk, kb_start, kb_end, accumulate, next_chunk_data, stream_end);
        for (int segment = 0; segment < 8; ++segment)
        {
            const int z = segment / 2;
            const int byte_offset = (segment % 2) * 32;
            __m256 fp_accumulator = accumulate
                ? _mm256_loadu_ps(C + segment * 8)
                : _mm256_setzero_ps();
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const Q8_1Block &activation = A_q8[kb];
                __m256i dot_even = _mm256_setzero_si256();
                __m256i dot_odd = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int group = 0; group < 8; group += 2)
                {
                    const __m256i weight_even = _mm256_load_si256(
                        reinterpret_cast<const __m256i *>(
                            packed.interleavedB(
                                chunk, kb, group, z) + byte_offset));
                    const __m256i weight_odd = _mm256_load_si256(
                        reinterpret_cast<const __m256i *>(
                            packed.interleavedB(
                                chunk, kb, group + 1, z) + byte_offset));
                    dot_even = dotSignedQ8WeightsAVX2(dot_even, weight_even, activation, group * 4);
                    dot_odd = dotSignedQ8WeightsAVX2(dot_odd, weight_odd, activation, (group + 1) * 4);
                }

                const __m256i corrected = _mm256_sub_epi32(
                    _mm256_add_epi32(dot_even, dot_odd),
                    q8WeightBiasAVX2(activation));
                const __m256 weight_scale = loadScales256(packed, packed.admittedChunkScales(chunk, kb) + segment * 8);
                const float activation_scale =
                    nativeQuantisedFP16ScaleToFP32(activation.d);
                fp_accumulator = accumulateSingleScaleBlockAVX2(
                    fp_accumulator,
                    corrected,
                    weight_scale,
                    activation_scale,
                    packed.numerical_policy);
            }
            _mm256_storeu_ps(C + segment * 8, fp_accumulator);
        }
    }

    // =========================================================================
    // AVX2 multi-chunk GEMV block (processes consecutive 64-column chunks)
    // =========================================================================

    inline void gemv_avx2_block(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk_start,
        int chunk_count,
        int K_blocks,
        int N,
        const __m256i decode_lut)
    {
        const bool use_nibble_lut = packed.usesNibbleLUT();
        const bool wants_q6_lut = !use_nibble_lut && packed.usesQ6KNativeDualScale();
        const bool wants_q5k_or_q3k_lut = !use_nibble_lut && packed.usesCompactMultiScale() &&
                                          (packed.codebook_id == 7 || packed.codebook_id == 9);
        avx2_cache_plan::Activation4BitLutAVX2 local_lut;
        const avx2_cache_plan::Activation4BitLutAVX2 *act_lut_ptr = nullptr;
        if ((wants_q6_lut || wants_q5k_or_q3k_lut) && chunk_count >= 2 &&
            K_blocks > 0 && K_blocks <= avx2_cache_plan::Activation4BitLutAVX2::kMaxBlocks)
        {
            avx2_cache_plan::buildActivation4BitLutAVX2(
                A_q8, K_blocks, wants_q6_lut, local_lut,
                [](uint16_t d) noexcept { return nativeQuantisedFP16ScaleToFP32(d); });
            act_lut_ptr = &local_lut;
        }

        for (int ci = 0; ci < chunk_count; ++ci)
        {
            int chunk = chunk_start + ci;
            int n_start = chunk * 64;
            int n_cols = std::min(64, N - n_start);
            const uint8_t *const next_chunk_data = (ci + 1 < chunk_count)
                ? (packed.interleavedBase() + packed.blockOffset(chunk + 1, 0))
                : nullptr;

            if (n_cols < 64)
            {
                alignas(64) float tmp[64];
                if (use_nibble_lut)
                    gemv_avx2_chunk_native(packed, A_q8, tmp, chunk, 0, K_blocks, decode_lut, false, 64, next_chunk_data);
                else
                    gemv_avx2_chunk_non_nibble(packed, A_q8, tmp, chunk, 0, K_blocks, false, 64, next_chunk_data, act_lut_ptr);
                std::memcpy(C + n_start, tmp, n_cols * sizeof(float));
            }
            else
            {
                if (use_nibble_lut)
                    gemv_avx2_chunk_native(packed, A_q8, C + n_start, chunk, 0, K_blocks, decode_lut, false, 64, next_chunk_data);
                else
                    gemv_avx2_chunk_non_nibble(packed, A_q8, C + n_start, chunk, 0, K_blocks, false, 64, next_chunk_data, act_lut_ptr);
            }
        }
    }

    // =========================================================================
    // AVX2 2-Row GEMM Microkernels (share B loads across 2 M rows)
    // =========================================================================

    /**
     * @brief Accumulate one shared-decode AVX2 segment for two rows.
     *
     * This register-returning primitive owns the two-row nibble dot and scale
     * program for both ordinary grouped execution and the exact device K tree.
     * The caller supplies each row's initial value, allowing a partition to
     * begin at positive zero without materializing a scratch plane.
     *
     * @param packed Prepared nibble matrix.
     * @param A_q8_row0 First Q8_1 activation row.
     * @param A_q8_row1 Second Q8_1 activation row.
     * @param chunk Sixty-four-column output chunk.
     * @param kb_start First K block, inclusive.
     * @param kb_end Final K block, exclusive.
     * @param decode_lut Broadcast nibble codebook.
     * @param segment Eight-column segment within the chunk.
     * @param fp0 Running first-row FP32 value, updated in place.
     * @param fp1 Running second-row FP32 value, updated in place.
     * @tparam Domain Exact integer operand domain of the prepared nibble weights.
     */
    template <NibbleDotAVX2 Domain>
    inline void accumulateTwoRowsNibbleSegmentAVX2Impl(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        int chunk,
        int kb_start,
        int kb_end,
        const __m256i decode_lut,
        int segment,
        __m256 &fp0,
        __m256 &fp1)
    {
        const int weight_bias = nibbleWeightBiasAVX2<Domain>(packed.codebook_id);
        const __m256i mask_0F = _mm256_set1_epi8(0x0F);
        const int z = segment / 2;
        const int byte_offset = (segment % 2) * 32;

        for (int kb = kb_start; kb < kb_end; ++kb)
        {
                const auto *unit = packed.admittedBlockUnit(chunk, kb);
                const Q8_1Block &a0 = A_q8_row0[kb];
                const Q8_1Block &a1 = A_q8_row1[kb];
                __m256i dot0_low = _mm256_setzero_si256();
                __m256i dot0_high = _mm256_setzero_si256();
                __m256i dot1_low = _mm256_setzero_si256();
                __m256i dot1_high = _mm256_setzero_si256();

                if constexpr (Domain == NibbleDotAVX2::Q2_0)
                {
                    const __m256i raw0 = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(unit + 0 * 256 + z * 64 + byte_offset));
                    const __m256i raw1 = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i *>(unit + 1 * 256 + z * 64 + byte_offset));
                    for (int sub = 0; sub < 4; ++sub)
                    {
                        const __m256i w0 = unpackQ2_0SubgroupAVX2(raw0, sub);
                        const __m256i w1 = unpackQ2_0SubgroupAVX2(raw1, sub);
                        dot0_low = dotNibbleAVX2<Domain>(dot0_low, w0, _mm256_set1_epi32(nativeActivationWord(a0, sub * 4)));
                        dot1_low = dotNibbleAVX2<Domain>(dot1_low, w0, _mm256_set1_epi32(nativeActivationWord(a1, sub * 4)));
                        dot0_high = dotNibbleAVX2<Domain>(dot0_high, w1, _mm256_set1_epi32(nativeActivationWord(a0, sub * 4 + 16)));
                        dot1_high = dotNibbleAVX2<Domain>(dot1_high, w1, _mm256_set1_epi32(nativeActivationWord(a1, sub * 4 + 16)));
                    }
                }
                else
                {
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (int group = 0; group < 4; ++group)
                    {
                        const uint8_t *base =
                            unit + group * 256 + z * 64 + byte_offset;
                        const __m256i raw = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i *>(base));
                        const __m256i low = decodeNibbleAVX2<Domain>(
                            _mm256_and_si256(raw, mask_0F), decode_lut);
                        const __m256i high = decodeNibbleAVX2<Domain>(
                            _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask_0F), decode_lut);
                        dot0_low = dotNibbleAVX2<Domain>(dot0_low, low, _mm256_set1_epi32(nativeActivationWord(a0, group * 4)));
                        dot1_low = dotNibbleAVX2<Domain>(dot1_low, low, _mm256_set1_epi32(nativeActivationWord(a1, group * 4)));
                        dot0_high = dotNibbleAVX2<Domain>(dot0_high, high, _mm256_set1_epi32(nativeActivationWord(a0, group * 4 + 16)));
                        dot1_high = dotNibbleAVX2<Domain>(dot1_high, high, _mm256_set1_epi32(nativeActivationWord(a1, group * 4 + 16)));
                    }
                }

                const __m256i corrected0 = _mm256_sub_epi32(
                    finishNibbleDotAVX2<Domain>(dot0_low, dot0_high), _mm256_set1_epi32(weight_bias * a0.sum_qs));
                const __m256i corrected1 = _mm256_sub_epi32(
                    finishNibbleDotAVX2<Domain>(dot1_low, dot1_high), _mm256_set1_epi32(weight_bias * a1.sum_qs));
                const auto factors = loadNibbleFactors256<Domain>(packed, chunk, kb, segment * 8);
                const float a0_scale = nativeQuantisedFP16ScaleToFP32(a0.d);
                const float a1_scale = nativeQuantisedFP16ScaleToFP32(a1.d);
                if (packed.is_asymmetric)
                {
                    fp0 = accumulateCorrectedSingleScaleBlockAVX2(
                        fp0, corrected0, factors.primary, a0.sum_qs,
                        factors.secondary, a0_scale, packed.numerical_policy);
                    fp1 = accumulateCorrectedSingleScaleBlockAVX2(
                        fp1, corrected1, factors.primary, a1.sum_qs,
                        factors.secondary, a1_scale, packed.numerical_policy);
                }
                else
                {
                    fp0 = accumulateSingleScaleBlockAVX2(
                        fp0, corrected0, factors.primary, a0_scale,
                        packed.numerical_policy);
                    fp1 = accumulateSingleScaleBlockAVX2(
                        fp1, corrected1, factors.primary, a1_scale,
                        packed.numerical_policy);
                }
        }
    }

    /** @brief Select the immutable nibble domain once before the K traversal. */
    inline void accumulateTwoRowsNibbleSegmentAVX2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        int chunk,
        int kb_start,
        int kb_end,
        const __m256i decode_lut,
        int segment,
        __m256 &fp0,
        __m256 &fp1)
    {
        switch (nibbleDotAVX2(packed.codebook_id))
        {
        case NibbleDotAVX2::Linear:
            return accumulateTwoRowsNibbleSegmentAVX2Impl<NibbleDotAVX2::Linear>(packed, A_q8_row0, A_q8_row1, chunk, kb_start, kb_end, decode_lut, segment, fp0, fp1);
        case NibbleDotAVX2::SmallLUT:
            return accumulateTwoRowsNibbleSegmentAVX2Impl<NibbleDotAVX2::SmallLUT>(packed, A_q8_row0, A_q8_row1, chunk, kb_start, kb_end, decode_lut, segment, fp0, fp1);
        case NibbleDotAVX2::SignedLUT:
            return accumulateTwoRowsNibbleSegmentAVX2Impl<NibbleDotAVX2::SignedLUT>(packed, A_q8_row0, A_q8_row1, chunk, kb_start, kb_end, decode_lut, segment, fp0, fp1);
        case NibbleDotAVX2::Q2_0:
            return accumulateTwoRowsNibbleSegmentAVX2Impl<NibbleDotAVX2::Q2_0>(packed, A_q8_row0, A_q8_row1, chunk, kb_start, kb_end, decode_lut, segment, fp0, fp1);
        }
        throw std::logic_error("Invalid NativeQuantised AVX2 nibble dot domain");
    }

    /**
     * @brief Register-resident AVX2 two-row nibble-LUT verifier kernel.
     *
     * One eight-column segment is carried through the complete increasing-K
     * loop. Independent row chains provide two-way ILP while each decoded
     * weight vector is shared across both rows. Low and high nibbles are folded
     * into those row chains so the saturation-safe emulation fits the sixteen-
     * register AVX2 ABI without hot-loop spills.
     */
    template<bool Bounded = false>
    inline void gemm_2row_native_chunk_avx2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int kb_start,
        int kb_end,
        const __m256i decode_lut,
        bool accumulate,
        int columns = 64)
    {
        if constexpr (!Bounded)
        {
            if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                packed.codebook_id == native_quantised_formats::Q4_K.codebook_id && packed.is_asymmetric)
                return multi_scale::x86::nibbleSingleScaleRowsAVX2<5, 2>(
                    packed, std::array{A_q8_row0, A_q8_row1}, std::array{C_row0, C_row1},
                    chunk, kb_start, kb_end, accumulate, decode_lut);
            if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale &&
                packed.codebook_id == native_quantised_formats::IQ4_XS.codebook_id && !packed.is_asymmetric)
                return multi_scale::x86::nibbleSingleScaleRowsAVX2<4, 2>(
                    packed, std::array{A_q8_row0, A_q8_row1}, std::array{C_row0, C_row1},
                    chunk, kb_start, kb_end, accumulate, decode_lut);
            if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT)
                return projectPlainNibbleAVX2<2>(
                    packed, std::array{A_q8_row0, A_q8_row1}, std::array{C_row0, C_row1},
                    chunk, kb_start, kb_end, accumulate, decode_lut);
        }
        for (int segment = 0; segment < (Bounded ? (columns + 7) / 8 : 8); ++segment)
        {
            __m256 fp0 = readProjectionOutputVector<Bounded, 8, __m256>(
                C_row0, columns, segment * 8, accumulate);
            __m256 fp1 = readProjectionOutputVector<Bounded, 8, __m256>(
                C_row1, columns, segment * 8, accumulate);
            accumulateTwoRowsNibbleSegmentAVX2(
                packed,
                A_q8_row0,
                A_q8_row1,
                chunk,
                kb_start,
                kb_end,
                decode_lut,
                segment,
                fp0,
                fp1);
            publishProjectionOutputVector<Bounded, 8>(C_row0, columns, segment * 8, fp0);
            publishProjectionOutputVector<Bounded, 8>(C_row1, columns, segment * 8, fp1);
        }
    }

    /** @brief Store a terminal FP32 vector into its live output columns. */
    inline void storeNativeQuantisedLiveAVX2(float *destination, int columns, int offset, __m256 value)
    {
        const int live = columns - offset;
        if (live >= 8)
            _mm256_storeu_ps(destination + offset, value);
        else if (live > 0)
        {
            const auto mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(live),
                _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
            _mm256_maskstore_ps(destination + offset, mask, value);
        }
    }

    /**
     * @brief AVX2 2-row INT8 pre-decoded GEMM microkernel for one 64-col chunk.
     */
    /**
     * @brief Dispatch a two-row non-nibble AVX2 verifier chunk.
     * @tparam SumPairs Publish row0 + row1 into C_row0 and leave C_row1 untouched
     *         (Q5 single-scale and signed-Q8 programs only; compact multi-scale
     *         and native Q6 encodings throw before any write).
     */
    template<bool SumPairs=false, bool Bounded=false>
    inline void gemm_2row_non_nibble_chunk_avx2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int kb_start,
        int kb_end,
        bool accumulate,
        int columns = 64,
        const uint8_t *next_chunk_data = nullptr)
    {
        (void)columns;
        // A paired publication (row0 + row1 into C_row0, C_row1 untouched)
        // exists only in the Q5 single-scale and signed-Q8 programs. Compact
        // multi-scale and native Q6 tiles publish each row; they fail closed
        // before any write rather than silently writing the wrong rows.
        if constexpr (SumPairs)
            if (packed.usesCompactMultiScale() || packed.usesQ6KNativeDualScale())
                throw std::invalid_argument(
                    "Paired NativeQuantised publication requires a Q5 single-scale or signed-Q8 prepared encoding");
        if (packed.encoding == CPUNativeQuantisedEncoding::Q5NativeSingleScale)
            return q5::dispatch<8, SumPairs>(packed, std::array{A_q8_row0, A_q8_row1}, std::array{C_row0, C_row1},
                chunk, kb_start, kb_end, accumulate);
        if (packed.usesCompactMultiScale())
        {
            multi_scale::avx2_compact::dispatchAVX2(packed, std::array{A_q8_row0, A_q8_row1},
                                                    std::array{C_row0, C_row1}, chunk, kb_start, kb_end, accumulate);
            return;
        }
        if (packed.usesQ6KNativeDualScale())
        {
            gemmQ6KNativeTwoRowsAVX2Chunk(
                packed,
                A_q8_row0,
                A_q8_row1,
                C_row0,
                C_row1,
                chunk,
                kb_start,
                kb_end,
                accumulate);
            return;
        }
        if (!packed.usesSignedInt8SingleScale())
            throw std::invalid_argument(
                "AVX2 non-nibble two-row kernel received an unsupported packed encoding");
        if (!packed.is_asymmetric)
            return projectSignedQ8AVX2<2, SumPairs>(packed, std::array{A_q8_row0, A_q8_row1},
                std::array{C_row0, C_row1}, chunk, kb_start, kb_end, accumulate, next_chunk_data);
        for (int segment = 0; segment < 8; ++segment)
        {
            const int z = segment / 2;
            const int byte_offset = (segment % 2) * 32;
            __m256 fp0 = accumulate
                ? _mm256_loadu_ps(C_row0 + segment * 8)
                : _mm256_setzero_ps();
            __m256 fp1 = accumulate
                ? _mm256_loadu_ps(C_row1 + segment * 8)
                : _mm256_setzero_ps();
            for (int kb = kb_start; kb < kb_end; ++kb)
            {
                const Q8_1Block &a0 = A_q8_row0[kb];
                const Q8_1Block &a1 = A_q8_row1[kb];
                __m256i dot0_even = _mm256_setzero_si256();
                __m256i dot0_odd = _mm256_setzero_si256();
                __m256i dot1_even = _mm256_setzero_si256();
                __m256i dot1_odd = _mm256_setzero_si256();
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int group = 0; group < 8; group += 2)
                {
                    const __m256i weight_even = _mm256_load_si256(
                        reinterpret_cast<const __m256i *>(
                            packed.interleavedB(
                                chunk, kb, group, z) + byte_offset));
                    const __m256i weight_odd = _mm256_load_si256(
                        reinterpret_cast<const __m256i *>(
                            packed.interleavedB(
                                chunk, kb, group + 1, z) + byte_offset));
                    dot0_even = dotSignedQ8WeightsAVX2(dot0_even, weight_even, a0, group * 4);
                    dot1_even = dotSignedQ8WeightsAVX2(dot1_even, weight_even, a1, group * 4);
                    dot0_odd = dotSignedQ8WeightsAVX2(dot0_odd, weight_odd, a0, (group + 1) * 4);
                    dot1_odd = dotSignedQ8WeightsAVX2(dot1_odd, weight_odd, a1, (group + 1) * 4);
                }

                const __m256i corrected0 = _mm256_sub_epi32(
                    _mm256_add_epi32(dot0_even, dot0_odd), q8WeightBiasAVX2(a0));
                const __m256i corrected1 = _mm256_sub_epi32(
                    _mm256_add_epi32(dot1_even, dot1_odd), q8WeightBiasAVX2(a1));
                const __m256 weight_scale = loadScales256(packed, packed.admittedChunkScales(chunk, kb) + segment * 8);
                const float a0_scale = nativeQuantisedFP16ScaleToFP32(a0.d);
                const float a1_scale = nativeQuantisedFP16ScaleToFP32(a1.d);
                fp0 = accumulateSingleScaleBlockAVX2(
                    fp0, corrected0, weight_scale, a0_scale,
                    packed.numerical_policy);
                fp1 = accumulateSingleScaleBlockAVX2(
                    fp1, corrected1, weight_scale, a1_scale,
                    packed.numerical_policy);
            }
            if constexpr(SumPairs) _mm256_storeu_ps(C_row0 + segment * 8,_mm256_add_ps(fp0,fp1));
            else { _mm256_storeu_ps(C_row0 + segment * 8, fp0);
            _mm256_storeu_ps(C_row1 + segment * 8, fp1); }
        }
    }

    /** @brief Non-capturing 16-column Q8_0 sub-chunk (`z` in `[0, 3]`) AVX2 microkernel with 4-uop NoMinWeight and dual-level T1+T0 prefetch. */
    template <bool UseT1, bool NoMinWeight, CPUProjectionNumericalPolicy Policy>
    [[gnu::always_inline]] inline void gemvAVX2SubchunkQ8Kernel(
        const CPUNativeQuantisedPackedWeights &packed,
        const uint8_t *__restrict chunk_base,
        const uint8_t *__restrict next_chunk_data,
        const Q8_1Block *__restrict A_q8,
        float *__restrict C,
        int chunk_cols,
        int col,
        int next_col,
        int kb_start,
        int kb_end,
        int bpr,
        std::size_t block_stride,
        std::size_t data_stride,
        int pf_dist,
        int pf_l1) noexcept
    {
        const __m256i ones = _mm256_set1_epi16(1);
        __m256 fp0 = _mm256_setzero_ps(), fp1 = _mm256_setzero_ps();
        const std::size_t col_off = static_cast<std::size_t>(col) * 4u;
        const std::size_t next_col_off = static_cast<std::size_t>(next_col) * 4u;
        const std::size_t sc_off = data_stride + static_cast<std::size_t>(col) * 2u;
        const std::size_t next_sc_off = data_stride + static_cast<std::size_t>(next_col) * 2u;
        const uint8_t *unit = chunk_base + static_cast<std::size_t>(kb_start) * block_stride;
        for (int kb = kb_start; kb < kb_end; ++kb, unit += block_stride)
        {
            const Q8_1Block &a = A_q8[kb];
            const char *const pf_t1 = avx2_cache_plan::resolveFixedStreamPrefetchPtrAVX2(
                unit, next_chunk_data, kb, kb_end, bpr, pf_dist, block_stride);
            const char *const pf_t0 = UseT1
                ? avx2_cache_plan::resolveFixedStreamPrefetchPtrAVX2(
                      unit, next_chunk_data, kb, kb_end, bpr, pf_l1, block_stride)
                : nullptr;
            const std::size_t off_t1 = (kb + pf_dist < kb_end) ? col_off : next_col_off;
            const std::size_t off_t0 = (kb + pf_l1 < kb_end) ? col_off : next_col_off;
            __m256i d0, d1;
            if constexpr (NoMinWeight)
            {
                d0 = _mm256_setzero_si256();
                d1 = _mm256_setzero_si256();
                const uint8_t *gp = unit + col_off;
                const char *pfg1 = pf_t1 ? (pf_t1 + off_t1) : nullptr;
                const char *pfg0 = pf_t0 ? (pf_t0 + off_t0) : nullptr;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int g = 0; g < 8; ++g, gp += 256)
                {
                    if constexpr (UseT1)
                    {
                        if (pfg1 != nullptr)
                        {
                            _mm_prefetch(pfg1, _MM_HINT_T1);
                            pfg1 += 256;
                        }
                        if (pfg0 != nullptr)
                        {
                            _mm_prefetch(pfg0, _MM_HINT_T0);
                            pfg0 += 256;
                        }
                    }
                    else if (pfg1 != nullptr)
                    {
                        _mm_prefetch(pfg1, _MM_HINT_T0);
                        pfg1 += 256;
                    }
                    const __m256i va = _mm256_set1_epi32(nativeActivationWord(a, g * 4));
                    const __m256i ava = _mm256_abs_epi8(va);
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(gp + 0));
                    d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(_mm256_maddubs_epi16(ava, _mm256_sign_epi8(w0, va)), ones));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(gp + 32));
                    d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(_mm256_maddubs_epi16(ava, _mm256_sign_epi8(w1, va)), ones));
                }
            }
            else if (__builtin_expect(q8BlockHasInt8MinAVX2(a), 0))
            {
                const std::array<const Q8_1Block *, 1> blk{&a};
                d0 = dotSignedQ8BlockAVX2(unit + (col + 0) * 4, blk).values[0];
                d1 = dotSignedQ8BlockAVX2(unit + (col + 8) * 4, blk).values[0];
            }
            else
            {
                d0 = _mm256_setzero_si256();
                d1 = _mm256_setzero_si256();
                const uint8_t *gp = unit + col_off;
                const char *pfg1 = pf_t1 ? (pf_t1 + off_t1) : nullptr;
                const char *pfg0 = pf_t0 ? (pf_t0 + off_t0) : nullptr;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int g = 0; g < 8; ++g, gp += 256)
                {
                    if constexpr (UseT1)
                    {
                        if (pfg1 != nullptr)
                        {
                            _mm_prefetch(pfg1, _MM_HINT_T1);
                            pfg1 += 256;
                        }
                        if (pfg0 != nullptr)
                        {
                            _mm_prefetch(pfg0, _MM_HINT_T0);
                            pfg0 += 256;
                        }
                    }
                    else if (pfg1 != nullptr)
                    {
                        _mm_prefetch(pfg1, _MM_HINT_T0);
                        pfg1 += 256;
                    }
                    const __m256i va = _mm256_set1_epi32(nativeActivationWord(a, g * 4));
                    const __m256i w0 = _mm256_load_si256(reinterpret_cast<const __m256i *>(gp + 0));
                    d0 = _mm256_add_epi32(d0, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w0), _mm256_sign_epi8(va, w0)), ones));
                    const __m256i w1 = _mm256_load_si256(reinterpret_cast<const __m256i *>(gp + 32));
                    d1 = _mm256_add_epi32(d1, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w1), _mm256_sign_epi8(va, w1)), ones));
                }
            }
            if constexpr (UseT1)
            {
                if (pf_t1 != nullptr)
                    _mm_prefetch(pf_t1 + ((kb + pf_dist < kb_end) ? sc_off : next_sc_off), _MM_HINT_T1);
                if (pf_t0 != nullptr)
                    _mm_prefetch(pf_t0 + ((kb + pf_l1 < kb_end) ? sc_off : next_sc_off), _MM_HINT_T0);
            }
            else if (pf_t1 != nullptr)
            {
                _mm_prefetch(pf_t1 + ((kb + pf_dist < kb_end) ? sc_off : next_sc_off), _MM_HINT_T0);
            }
            const uint16_t *const sp = reinterpret_cast<const uint16_t *>(unit + data_stride) + col;
            const float as = nativeQuantisedFP16ScaleToFP32(a.d);
            fp0 = accumulateSingleScaleBlockAVX2Static<Policy>(fp0, d0, loadScales256(packed, sp + 0), as);
            fp1 = accumulateSingleScaleBlockAVX2Static<Policy>(fp1, d1, loadScales256(packed, sp + 8), as);
        }
        storeNativeQuantisedLiveAVX2(C, chunk_cols, col + 0, fp0);
        storeNativeQuantisedLiveAVX2(C, chunk_cols, col + 8, fp1);
    }

    /** @brief Execute one 16-column sub-chunk (`z` in `[0, 3]`) of a single-row Q8_0 tile on AVX2. */
    template <CPUProjectionNumericalPolicy Policy>
    inline void gemv_avx2_subchunk_q8_policy(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int z,
        int kb_start,
        int kb_end,
        const uint8_t *next_chunk_data = nullptr,
        int next_z = 0) noexcept
    {
        const int chunk_cols = std::min(64, packed.N - chunk * 64);
        const int col = z * 16;
        const int next_col = next_z * 16;
        const int bpr = packed.blocks_per_row;
        const std::size_t block_stride = static_cast<std::size_t>(packed.interleaved_block_stride);
        const std::size_t data_stride = static_cast<std::size_t>(packed.data_stride);
        const uint8_t *const chunk_base = packed.interleavedBase() +
            static_cast<std::size_t>(chunk) * static_cast<std::size_t>(bpr) * block_stride;
        const int pf_dist = avx2_cache_plan::decodeStreamPrefetchBlocksAVX2(block_stride);
        const int pf_l1 = avx2_cache_plan::decodeStreamL1PrefetchBlocksAVX2(block_stride);
        const bool use_t1 = avx2_cache_plan::decodeStreamPrefetchT1AVX2();
        const bool no_min_w = (packed.workspace_data_ == nullptr) && !packed.has_int8_min_weight;
        if (use_t1)
        {
            if (no_min_w)
                gemvAVX2SubchunkQ8Kernel<true, true, Policy>(
                    packed, chunk_base, next_chunk_data, A_q8, C, chunk_cols, col, next_col,
                    kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1);
            else
                gemvAVX2SubchunkQ8Kernel<true, false, Policy>(
                    packed, chunk_base, next_chunk_data, A_q8, C, chunk_cols, col, next_col,
                    kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1);
        }
        else
        {
            if (no_min_w)
                gemvAVX2SubchunkQ8Kernel<false, true, Policy>(
                    packed, chunk_base, next_chunk_data, A_q8, C, chunk_cols, col, next_col,
                    kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1);
            else
                gemvAVX2SubchunkQ8Kernel<false, false, Policy>(
                    packed, chunk_base, next_chunk_data, A_q8, C, chunk_cols, col, next_col,
                    kb_start, kb_end, bpr, block_stride, data_stride, pf_dist, pf_l1);
        }
    }

    inline void gemv_avx2_subchunk_q8(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int z,
        int kb_start,
        int kb_end,
        const uint8_t *next_chunk_data = nullptr,
        int next_z = 0) noexcept
    {
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            gemv_avx2_subchunk_q8_policy<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, A_q8, C, chunk, z, kb_start, kb_end, next_chunk_data, next_z);
        else
            gemv_avx2_subchunk_q8_policy<CPUProjectionNumericalPolicy::BackendNative>(
                packed, A_q8, C, chunk, z, kb_start, kb_end, next_chunk_data, next_z);
    }

    /** @brief Execute one 32-column half-chunk (`half` in `{0, 1}`) of a single-row Q8_0 tile on AVX2. */
    template <CPUProjectionNumericalPolicy Policy>
    inline void gemv_avx2_halfchunk_q8_policy(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int half,
        int kb_start,
        int kb_end,
        const uint8_t *next_chunk_data = nullptr,
        int next_half = 0) noexcept
    {
        const int chunk_cols = std::min(64, packed.N - chunk * 64);
        const int col = half * 32;
        const int next_col = next_half * 32;
        const int bpr = packed.blocks_per_row;
        const std::size_t block_stride = static_cast<std::size_t>(packed.interleaved_block_stride);
        const std::size_t data_stride = static_cast<std::size_t>(packed.data_stride);
        const uint8_t *const chunk_base = packed.interleavedBase() +
            static_cast<std::size_t>(chunk) * static_cast<std::size_t>(bpr) * block_stride;
        const int pf_dist = avx2_cache_plan::decodeStreamPrefetchBlocksAVX2(block_stride);
        const int pf_l1 = avx2_cache_plan::decodeStreamL1PrefetchBlocksAVX2(block_stride);
        const bool use_t1 = avx2_cache_plan::decodeStreamPrefetchT1AVX2();
        const bool no_min_w = (packed.workspace_data_ == nullptr) && !packed.has_int8_min_weight;
        const __m256i ones = _mm256_set1_epi16(1);
        __m256 fp0 = _mm256_setzero_ps(), fp1 = _mm256_setzero_ps();
        __m256 fp2 = _mm256_setzero_ps(), fp3 = _mm256_setzero_ps();
        const std::size_t col_off = static_cast<std::size_t>(col) * 4u;
        const std::size_t next_col_off = static_cast<std::size_t>(next_col) * 4u;
        const std::size_t sc_off = data_stride + static_cast<std::size_t>(col) * 2u;
        const std::size_t next_sc_off = data_stride + static_cast<std::size_t>(next_col) * 2u;
        auto run_half = [&]<bool UseT1, bool NoMinWeight>() noexcept {
            const uint8_t *unit = chunk_base + static_cast<std::size_t>(kb_start) * block_stride;
            for (int kb = kb_start; kb < kb_end; ++kb, unit += block_stride)
            {
                const Q8_1Block &a = A_q8[kb];
                const char *const pf_t1 = avx2_cache_plan::resolveFixedStreamPrefetchPtrAVX2(
                    unit, next_chunk_data, kb, kb_end, bpr, pf_dist, block_stride);
                const char *const pf_t0 = UseT1
                    ? avx2_cache_plan::resolveFixedStreamPrefetchPtrAVX2(
                          unit, next_chunk_data, kb, kb_end, bpr, pf_l1, block_stride)
                    : nullptr;
                const std::size_t off_t1 = (kb + pf_dist < kb_end) ? col_off : next_col_off;
                const std::size_t off_t0 = (kb + pf_l1 < kb_end) ? col_off : next_col_off;
                __m256i d0, d1, d2, d3;
                if constexpr (NoMinWeight)
                {
                    d0 = _mm256_setzero_si256(); d1 = _mm256_setzero_si256();
                    d2 = _mm256_setzero_si256(); d3 = _mm256_setzero_si256();
                    const uint8_t *gp = unit + col_off;
                    const char *pfg1 = pf_t1 ? (pf_t1 + off_t1) : nullptr;
                    const char *pfg0 = pf_t0 ? (pf_t0 + off_t0) : nullptr;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (int g = 0; g < 8; ++g, gp += 256)
                    {
                        if constexpr (UseT1)
                        {
                            if (pfg1 != nullptr)
                            {
                                _mm_prefetch(pfg1 + 0, _MM_HINT_T1);
                                _mm_prefetch(pfg1 + 64, _MM_HINT_T1);
                                pfg1 += 256;
                            }
                            if (pfg0 != nullptr)
                            {
                                _mm_prefetch(pfg0 + 0, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 64, _MM_HINT_T0);
                                pfg0 += 256;
                            }
                        }
                        else if (pfg1 != nullptr)
                        {
                            _mm_prefetch(pfg1 + 0, _MM_HINT_T0);
                            _mm_prefetch(pfg1 + 64, _MM_HINT_T0);
                            pfg1 += 256;
                        }
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a, g * 4));
                        const __m256i ava = _mm256_abs_epi8(va);
                        auto step = [&](const uint8_t *p, __m256i &acc) noexcept {
                            const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ava, _mm256_sign_epi8(w, va)), ones));
#if defined(__GNUC__) || defined(__clang__)
                            asm volatile("" : "+x"(acc));
#endif
                        };
                        step(gp + 0, d0);
                        step(gp + 32, d1);
                        step(gp + 64, d2);
                        step(gp + 96, d3);
                    }
                }
                else if (__builtin_expect(q8BlockHasInt8MinAVX2(a), 0))
                {
                    const std::array<const Q8_1Block *, 1> blk{&a};
                    d0 = dotSignedQ8BlockAVX2(unit + (col + 0) * 4, blk).values[0];
                    d1 = dotSignedQ8BlockAVX2(unit + (col + 8) * 4, blk).values[0];
                    d2 = dotSignedQ8BlockAVX2(unit + (col + 16) * 4, blk).values[0];
                    d3 = dotSignedQ8BlockAVX2(unit + (col + 24) * 4, blk).values[0];
                }
                else
                {
                    d0 = _mm256_setzero_si256(); d1 = _mm256_setzero_si256();
                    d2 = _mm256_setzero_si256(); d3 = _mm256_setzero_si256();
                    const uint8_t *gp = unit + col_off;
                    const char *pfg1 = pf_t1 ? (pf_t1 + off_t1) : nullptr;
                    const char *pfg0 = pf_t0 ? (pf_t0 + off_t0) : nullptr;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                    for (int g = 0; g < 8; ++g, gp += 256)
                    {
                        if constexpr (UseT1)
                        {
                            if (pfg1 != nullptr)
                            {
                                _mm_prefetch(pfg1 + 0, _MM_HINT_T1);
                                _mm_prefetch(pfg1 + 64, _MM_HINT_T1);
                                pfg1 += 256;
                            }
                            if (pfg0 != nullptr)
                            {
                                _mm_prefetch(pfg0 + 0, _MM_HINT_T0);
                                _mm_prefetch(pfg0 + 64, _MM_HINT_T0);
                                pfg0 += 256;
                            }
                        }
                        else if (pfg1 != nullptr)
                        {
                            _mm_prefetch(pfg1 + 0, _MM_HINT_T0);
                            _mm_prefetch(pfg1 + 64, _MM_HINT_T0);
                            pfg1 += 256;
                        }
                        const __m256i va = _mm256_set1_epi32(nativeActivationWord(a, g * 4));
                        auto step = [&](const uint8_t *p, __m256i &acc) noexcept {
                            const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(p));
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(va, w)), ones));
#if defined(__GNUC__) || defined(__clang__)
                            asm volatile("" : "+x"(acc));
#endif
                        };
                        step(gp + 0, d0);
                        step(gp + 32, d1);
                        step(gp + 64, d2);
                        step(gp + 96, d3);
                    }
                }
                if constexpr (UseT1)
                {
                    if (pf_t1 != nullptr)
                        _mm_prefetch(pf_t1 + ((kb + pf_dist < kb_end) ? sc_off : next_sc_off), _MM_HINT_T1);
                    if (pf_t0 != nullptr)
                        _mm_prefetch(pf_t0 + ((kb + pf_l1 < kb_end) ? sc_off : next_sc_off), _MM_HINT_T0);
                }
                else if (pf_t1 != nullptr)
                {
                    _mm_prefetch(pf_t1 + ((kb + pf_dist < kb_end) ? sc_off : next_sc_off), _MM_HINT_T0);
                }
                const uint16_t *const sp = reinterpret_cast<const uint16_t *>(unit + data_stride) + col;
                const float as = nativeQuantisedFP16ScaleToFP32(a.d);
                fp0 = accumulateSingleScaleBlockAVX2Static<Policy>(fp0, d0, loadScales256(packed, sp + 0), as);
                fp1 = accumulateSingleScaleBlockAVX2Static<Policy>(fp1, d1, loadScales256(packed, sp + 8), as);
                fp2 = accumulateSingleScaleBlockAVX2Static<Policy>(fp2, d2, loadScales256(packed, sp + 16), as);
                fp3 = accumulateSingleScaleBlockAVX2Static<Policy>(fp3, d3, loadScales256(packed, sp + 24), as);
            }
        };
        if (use_t1)
        {
            if (no_min_w) run_half.template operator()<true, true>();
            else run_half.template operator()<true, false>();
        }
        else
        {
            if (no_min_w) run_half.template operator()<false, true>();
            else run_half.template operator()<false, false>();
        }
        storeNativeQuantisedLiveAVX2(C, chunk_cols, col + 0, fp0);
        storeNativeQuantisedLiveAVX2(C, chunk_cols, col + 8, fp1);
        storeNativeQuantisedLiveAVX2(C, chunk_cols, col + 16, fp2);
        storeNativeQuantisedLiveAVX2(C, chunk_cols, col + 24, fp3);
    }

    inline void gemv_avx2_halfchunk_q8(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8,
        float *C,
        int chunk,
        int half,
        int kb_start,
        int kb_end,
        const uint8_t *next_chunk_data = nullptr,
        int next_half = 0) noexcept
    {
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            gemv_avx2_halfchunk_q8_policy<CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, A_q8, C, chunk, half, kb_start, kb_end, next_chunk_data, next_half);
        else
            gemv_avx2_halfchunk_q8_policy<CPUProjectionNumericalPolicy::BackendNative>(
                packed, A_q8, C, chunk, half, kb_start, kb_end, next_chunk_data, next_half);
    }

    /** @brief Execute one 16-column sub-chunk (`z` in `[0, 3]`) of a two-row Q8_0 tile on AVX2. */
    template <bool SumPairs, CPUProjectionNumericalPolicy Policy>
    inline void gemm_2row_q8_subchunk_avx2_policy(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int z,
        int kb_start,
        int kb_end,
        bool accumulate) noexcept
    {
        const int chunk_cols = std::min(64, packed.N - chunk * 64);
        const int col = z * 16;
        const std::size_t block_stride = static_cast<std::size_t>(packed.interleaved_block_stride);
        const std::size_t data_stride = static_cast<std::size_t>(packed.data_stride);
        const uint8_t *unit = packed.interleavedBase() +
            (static_cast<std::size_t>(chunk) * static_cast<std::size_t>(packed.blocks_per_row) +
             static_cast<std::size_t>(kb_start)) * block_stride;
        const __m256i ones = _mm256_set1_epi16(1);
        __m256 fp00 = accumulate ? _mm256_loadu_ps(C_row0 + col + 0) : _mm256_setzero_ps();
        __m256 fp01 = accumulate ? _mm256_loadu_ps(C_row0 + col + 8) : _mm256_setzero_ps();
        __m256 fp10 = (accumulate && !SumPairs) ? _mm256_loadu_ps(C_row1 + col + 0) : _mm256_setzero_ps();
        __m256 fp11 = (accumulate && !SumPairs) ? _mm256_loadu_ps(C_row1 + col + 8) : _mm256_setzero_ps();
        for (int kb = kb_start; kb < kb_end; ++kb, unit += block_stride)
        {
            const Q8_1Block &a0 = A_q8_row0[kb];
            const Q8_1Block &a1 = A_q8_row1[kb];
            const char *const pf = reinterpret_cast<const char *>(
                unit + ((kb + 1 < kb_end) ? block_stride : 0u));
            __m256i d00, d01, d10, d11;
            if (__builtin_expect(q8BlockHasInt8MinAVX2(a0) || q8BlockHasInt8MinAVX2(a1), 0))
            {
                const std::array<const Q8_1Block *, 2> blk{&a0, &a1};
                const auto lo = dotSignedQ8BlockAVX2(unit + (col + 0) * 4, blk);
                const auto hi = dotSignedQ8BlockAVX2(unit + (col + 8) * 4, blk);
                d00 = lo.values[0]; d10 = lo.values[1];
                d01 = hi.values[0]; d11 = hi.values[1];
            }
            else
            {
                d00 = _mm256_setzero_si256(); d01 = _mm256_setzero_si256();
                d10 = _mm256_setzero_si256(); d11 = _mm256_setzero_si256();
                const uint8_t *gp = unit + col * 4;
                const char *pfg = pf + col * 4;
#if defined(__clang__)
#pragma clang loop unroll(disable)
#elif defined(__GNUC__)
#pragma GCC unroll 1
#endif
                for (int g = 0; g < 8; ++g, gp += 256, pfg += 256)
                {
                    _mm_prefetch(pfg, _MM_HINT_T0);
                    const __m256i va0 = _mm256_set1_epi32(nativeActivationWord(a0, g * 4));
                    const __m256i va1 = _mm256_set1_epi32(nativeActivationWord(a1, g * 4));
                    {
                        const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(gp + 0));
                        const __m256i aw = _mm256_abs_epi8(w);
                        d00 = _mm256_add_epi32(d00, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(va0, w)), ones));
                        d10 = _mm256_add_epi32(d10, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(va1, w)), ones));
                    }
                    {
                        const __m256i w = _mm256_load_si256(reinterpret_cast<const __m256i *>(gp + 32));
                        const __m256i aw = _mm256_abs_epi8(w);
                        d01 = _mm256_add_epi32(d01, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(va0, w)), ones));
                        d11 = _mm256_add_epi32(d11, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(va1, w)), ones));
                    }
                }
            }
            _mm_prefetch(pf + data_stride + static_cast<std::size_t>(col) * 2u, _MM_HINT_T0);
            const uint16_t *const sp = reinterpret_cast<const uint16_t *>(unit + data_stride) + col;
            const __m256 s0 = loadScales256(packed, sp + 0);
            const __m256 s1 = loadScales256(packed, sp + 8);
            const float as0 = nativeQuantisedFP16ScaleToFP32(a0.d);
            const float as1 = nativeQuantisedFP16ScaleToFP32(a1.d);
            fp00 = accumulateSingleScaleBlockAVX2Static<Policy>(fp00, d00, s0, as0);
            fp01 = accumulateSingleScaleBlockAVX2Static<Policy>(fp01, d01, s1, as0);
            fp10 = accumulateSingleScaleBlockAVX2Static<Policy>(fp10, d10, s0, as1);
            fp11 = accumulateSingleScaleBlockAVX2Static<Policy>(fp11, d11, s1, as1);
        }
        if constexpr (SumPairs)
        {
            storeNativeQuantisedLiveAVX2(C_row0, chunk_cols, col + 0, _mm256_add_ps(fp00, fp10));
            storeNativeQuantisedLiveAVX2(C_row0, chunk_cols, col + 8, _mm256_add_ps(fp01, fp11));
        }
        else
        {
            storeNativeQuantisedLiveAVX2(C_row0, chunk_cols, col + 0, fp00);
            storeNativeQuantisedLiveAVX2(C_row0, chunk_cols, col + 8, fp01);
            storeNativeQuantisedLiveAVX2(C_row1, chunk_cols, col + 0, fp10);
            storeNativeQuantisedLiveAVX2(C_row1, chunk_cols, col + 8, fp11);
        }
    }

    template <bool SumPairs = false>
    inline void gemm_2row_q8_subchunk_avx2(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *A_q8_row0,
        const Q8_1Block *A_q8_row1,
        float *C_row0,
        float *C_row1,
        int chunk,
        int z,
        int kb_start,
        int kb_end,
        bool accumulate) noexcept
    {
        if (packed.numerical_policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
            gemm_2row_q8_subchunk_avx2_policy<SumPairs, CPUProjectionNumericalPolicy::GPUAlignedExpert>(
                packed, A_q8_row0, A_q8_row1, C_row0, C_row1, chunk, z, kb_start, kb_end, accumulate);
        else
            gemm_2row_q8_subchunk_avx2_policy<SumPairs, CPUProjectionNumericalPolicy::BackendNative>(
                packed, A_q8_row0, A_q8_row1, C_row0, C_row1, chunk, z, kb_start, kb_end, accumulate);
    }

    /**
     * @brief Fold one 64-column AVX2 K partition in device order.
     *
     * The destination is initialized by partition zero and subsequently read,
     * added, and written exactly once for every increasing partition. This is
     * the AVX2 expression of the same placement-invariant tree used by AVX-512,
     * CUDA, and ROCm.
     *
     * @param destination Running 64-column reduction.
     * @param partial Newly completed 64-column partition.
     * @param first_partition Whether @p partial initializes the reduction.
     */
    template <bool Bounded = false>
    inline void foldOrderedAVX2Partition(
        float *destination,
        const float *partial,
        bool first_partition,
        int columns = 64)
    {
        for (int segment = 0; segment < (Bounded ? (columns + 7) / 8 : 8); ++segment)
        {
            const __m256 value = _mm256_load_ps(partial + segment * 8);
            const int offset = segment * 8;
            const auto sum = first_partition ? value : addOrderedAVX2(
                readProjectionOutputVector<Bounded, 8, __m256>(destination, columns, offset, true), value);
            publishProjectionOutputVector<Bounded, 8>(destination, columns, offset, sum);
        }
    }

    /**
     * @brief Execute one AVX2 row with the exact device K-partition tree.
     *
     * The encoding's established AVX2 microkernel produces one partition from
     * positive zero. Immediate task-local folding avoids the complete partial
     * plane and applies equally to nibble, signed Q8, and native Q6 weights.
     *
     * @param packed Prepared matrix carrying its typed physical encoding.
     * @param row Q8_1 activation row.
     * @param output FP32 destination row.
     * @param chunk Sixty-four-column output chunk.
     * @param K_blocks Number of source Q8_1 blocks.
     * @param k_tiles Ordered K-partition count.
     * @param k_blocks_per_tile Consecutive blocks in one partition.
     * @param decode_lut Broadcast decoder for nibble formats.
     */
    inline void gemvAVX2OrderedPartitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *row,
        float *output,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile,
        const __m256i decode_lut,
        const uint8_t *next_chunk_data = nullptr,
        const avx2_cache_plan::Activation4BitLutAVX2 *act_lut = nullptr)
    {
        if (MoEProjectionNumericalContract::
                oneNativeQuantisedBlockPerOrderedPartition(
                    K_blocks *
                    MoEProjectionNumericalContract::
                        native_quantised_values_per_block))
        {
            if (packed.usesNibbleLUT())
            {
                gemv_avx2_chunk_native(
                    packed,
                    row,
                    output,
                    chunk,
                    0,
                    K_blocks,
                    decode_lut,
                    /*accumulate=*/false,
                    64,
                    next_chunk_data);
            }
            else
            {
                gemv_avx2_chunk_non_nibble(
                    packed,
                    row,
                    output,
                    chunk,
                    0,
                    K_blocks,
                    /*accumulate=*/false,
                    64,
                    next_chunk_data,
                    act_lut);
            }
            return;
        }

        if (packed.usesNibbleLUT())
        {
            if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                packed.codebook_id == native_quantised_formats::Q4_K.codebook_id && packed.is_asymmetric)
                return multi_scale::x86::nibbleSingleScaleRowsAVX2<5, 1, multi_scale::Reduction::OrderedPartitions>(
                    packed, std::array{row}, std::array{output}, chunk, 0, K_blocks, false,
                    decode_lut, k_tiles, k_blocks_per_tile, next_chunk_data);
            if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale &&
                packed.codebook_id == native_quantised_formats::IQ4_XS.codebook_id && !packed.is_asymmetric)
                return multi_scale::x86::nibbleSingleScaleRowsAVX2<4, 1, multi_scale::Reduction::OrderedPartitions>(
                    packed, std::array{row}, std::array{output}, chunk, 0, K_blocks, false,
                    decode_lut, k_tiles, k_blocks_per_tile, next_chunk_data);
            if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT)
                return projectPlainNibbleAVX2<1, multi_scale::Reduction::OrderedPartitions>(
                    packed, std::array{row}, std::array{output}, chunk, 0, K_blocks, false,
                    decode_lut, k_tiles, k_blocks_per_tile, next_chunk_data);
            for (int segment = 0; segment < 8; ++segment)
            {
                __m256 reduced = _mm256_setzero_ps();
                for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
                {
                    const int kb_start = k_tile * k_blocks_per_tile;
                    const int kb_end = std::min(
                        kb_start + k_blocks_per_tile, K_blocks);
                    const __m256 partial = accumulateNibbleSegmentAVX2(
                        packed,
                        row,
                        chunk,
                        kb_start,
                        kb_end,
                        decode_lut,
                        segment,
                        _mm256_setzero_ps());
                    reduced = k_tile == 0
                        ? partial
                        : addOrderedAVX2(reduced, partial);
                }
                _mm256_storeu_ps(output + segment * 8, reduced);
            }
            return;
        }

        if (packed.usesCompactMultiScale() &&
            (packed.codebook_id == 7 || (packed.codebook_id >= 9 && packed.codebook_id <= 17)))
        {
            multi_scale::avx2_compact::dispatchOrderedAVX2<1>(
                packed, std::array{row}, std::array{output}, chunk, K_blocks,
                k_tiles, k_blocks_per_tile, 64, next_chunk_data, act_lut);
            return;
        }

        alignas(32) float partial[64];
        for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
        {
            const int kb_start = orderedKTileBegin(k_tile, k_blocks_per_tile, K_blocks);
            const int kb_end = std::min(
                kb_start + k_blocks_per_tile, K_blocks);
            gemv_avx2_chunk_non_nibble(
                packed,
                row,
                partial,
                chunk,
                kb_start,
                kb_end,
                /*accumulate=*/false,
                64,
                next_chunk_data,
                act_lut,
                K_blocks);
            foldOrderedAVX2Partition(
                output, partial, k_tile == 0);
        }
    }

    /**
     * @brief Execute two AVX2 rows with shared decode and exact K folding.
     *
     * Each physical encoding keeps its canonical two-row microkernel. Only one
     * 512-byte task-local partition is materialized before an immediate ordered
     * fold, retaining shared weight decode without a layer-sized scratch plane.
     *
     * @param packed Prepared matrix carrying its typed physical encoding.
     * @param row0 First Q8_1 activation row.
     * @param row1 Second Q8_1 activation row.
     * @param output0 First FP32 destination row.
     * @param output1 Second FP32 destination row.
     * @param chunk Sixty-four-column output chunk.
     * @param K_blocks Number of source Q8_1 blocks.
     * @param k_tiles Ordered K-partition count.
     * @param k_blocks_per_tile Consecutive blocks in one partition.
     * @param decode_lut Broadcast decoder for nibble formats.
     */
    inline void gemmTwoRowsAVX2OrderedPartitions(
        const CPUNativeQuantisedPackedWeights &packed,
        const Q8_1Block *row0,
        const Q8_1Block *row1,
        float *output0,
        float *output1,
        int chunk,
        int K_blocks,
        int k_tiles,
        int k_blocks_per_tile,
        const __m256i decode_lut)
    {
        if (MoEProjectionNumericalContract::
                oneNativeQuantisedBlockPerOrderedPartition(
                    K_blocks *
                    MoEProjectionNumericalContract::
                        native_quantised_values_per_block))
        {
            if (packed.usesNibbleLUT())
            {
                gemm_2row_native_chunk_avx2(
                    packed,
                    row0,
                    row1,
                    output0,
                    output1,
                    chunk,
                    0,
                    K_blocks,
                    decode_lut,
                    /*accumulate=*/false);
            }
            else
            {
                gemm_2row_non_nibble_chunk_avx2(
                    packed,
                    row0,
                    row1,
                    output0,
                    output1,
                    chunk,
                    0,
                    K_blocks,
                    /*accumulate=*/false);
            }
            return;
        }

        if (packed.usesNibbleLUT())
        {
            if (packed.encoding == CPUNativeQuantisedEncoding::Q4KSuperblockCoded &&
                packed.codebook_id == native_quantised_formats::Q4_K.codebook_id && packed.is_asymmetric)
                return multi_scale::x86::nibbleSingleScaleRowsAVX2<5, 2, multi_scale::Reduction::OrderedPartitions>(
                    packed, std::array{row0, row1}, std::array{output0, output1}, chunk, 0, K_blocks, false,
                    decode_lut, k_tiles, k_blocks_per_tile);
            if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUTSourceScale &&
                packed.codebook_id == native_quantised_formats::IQ4_XS.codebook_id && !packed.is_asymmetric)
                return multi_scale::x86::nibbleSingleScaleRowsAVX2<4, 2, multi_scale::Reduction::OrderedPartitions>(
                    packed, std::array{row0, row1}, std::array{output0, output1}, chunk, 0, K_blocks, false,
                    decode_lut, k_tiles, k_blocks_per_tile);
            if (packed.encoding == CPUNativeQuantisedEncoding::NibbleLUT)
                return projectPlainNibbleAVX2<2, multi_scale::Reduction::OrderedPartitions>(
                    packed, std::array{row0, row1}, std::array{output0, output1}, chunk, 0, K_blocks, false,
                    decode_lut, k_tiles, k_blocks_per_tile);
            for (int segment = 0; segment < 8; ++segment)
            {
                __m256 reduced0 = _mm256_setzero_ps();
                __m256 reduced1 = _mm256_setzero_ps();
                for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
                {
                    const int kb_start = k_tile * k_blocks_per_tile;
                    const int kb_end = std::min(
                        kb_start + k_blocks_per_tile, K_blocks);
                    __m256 partial0 = _mm256_setzero_ps();
                    __m256 partial1 = _mm256_setzero_ps();
                    accumulateTwoRowsNibbleSegmentAVX2(
                        packed,
                        row0,
                        row1,
                        chunk,
                        kb_start,
                        kb_end,
                        decode_lut,
                        segment,
                        partial0,
                        partial1);
                    if (k_tile == 0)
                    {
                        reduced0 = partial0;
                        reduced1 = partial1;
                    }
                    else
                    {
                        reduced0 = addOrderedAVX2(reduced0, partial0);
                        reduced1 = addOrderedAVX2(reduced1, partial1);
                    }
                }
                _mm256_storeu_ps(output0 + segment * 8, reduced0);
                _mm256_storeu_ps(output1 + segment * 8, reduced1);
            }
            return;
        }

        alignas(32) float partial0[64];
        alignas(32) float partial1[64];
        for (int k_tile = 0; k_tile < k_tiles; ++k_tile)
        {
            const int kb_start = orderedKTileBegin(k_tile, k_blocks_per_tile, K_blocks);
            const int kb_end = std::min(
                kb_start + k_blocks_per_tile, K_blocks);
            gemm_2row_non_nibble_chunk_avx2(
                packed,
                row0,
                row1,
                partial0,
                partial1,
                chunk,
                kb_start,
                kb_end,
                /*accumulate=*/false);
            foldOrderedAVX2Partition(
                output0, partial0, k_tile == 0);
            foldOrderedAVX2Partition(
                output1, partial1, k_tile == 0);
        }
    }

} // namespace llaminar2::cpu::native_quantised
