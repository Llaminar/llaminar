/**
 * @file Q16QuantizeSIMD.h
 * @brief Bit-exact AVX2 / AVX-512 / portable vector quantization of FP32 spans into Q16_1 blocks.
 *
 * Uses the exhaustively verified half-away-from-zero trick:
 *   trunc(clamped + copysign(0.4999999701976776123046875f, clamped))
 * where 0.4999999701976776123046875f (IEEE-754 0x3effffffu = nextafter(0.5f, 0.0f))
 * produces zero mismatches against static_cast<int16_t>(std::round(clamped)) across
 * all 2,382,363,650 finite FP32 bit patterns in [-32767.0f, +32767.0f].
 *
 * Shared by Q16_1Tensor and CPURingKVCache<Q16_1, Q16_1> so direct ring publication
 * and standalone tensor quantization execute the exact same codec.
 */

#pragma once

#include "BlockStructures.h"
#include "Q16AdaptiveBlockEncoder.h"
#include "../utils/CPUFeatures.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llaminar2::q16_detail
{
    inline constexpr float kMaxQ16 = 32767.0f;
    inline constexpr float kMinQ16 = -32767.0f;
    inline constexpr float kZeroThreshold = 1e-10f;
    inline constexpr uint32_t kSignMaskBits = 0x80000000u;
    inline constexpr uint32_t kAbsMaskBits = 0x7FFFFFFFu;
    /// Exact bit pattern of std::nextafter(0.5f, 0.0f) = 0.4999999701976776123046875f.
    inline constexpr uint32_t kRoundHalfAwayBiasBits = 0x3effffffu;

    /** @brief Portable scalar oracle for one Q16_1 block (32, 64, or 128 elements). */
    template <typename BlockType>
    inline void quantizeQ16BlockScalar(const float *src, BlockType &block, size_t count) noexcept
    {
        constexpr size_t kBlockSize = BlockType::BLOCK_SIZE;
        float max_abs = 0.0f;
        for (size_t i = 0; i < count; ++i)
        {
            max_abs = std::max(max_abs, std::abs(src[i]));
        }

        const float d = (max_abs > kZeroThreshold) ? (max_abs / kMaxQ16) : 0.0f;
        block.d = d;

        int64_t sum_i64 = 0;
        if (d > kZeroThreshold)
        {
            const float inv_d = 1.0f / d;
            for (size_t i = 0; i < count; ++i)
            {
                const float scaled = src[i] * inv_d;
                const float clamped = std::max(kMinQ16, std::min(kMaxQ16, scaled));
                const int16_t quantized = static_cast<int16_t>(std::round(clamped));
                block.qs[i] = quantized;
                sum_i64 += static_cast<int64_t>(quantized);
            }
        }
        else if (count > 0)
        {
            std::memset(block.qs, 0, count * sizeof(int16_t));
        }

        for (size_t i = count; i < kBlockSize; ++i)
        {
            block.qs[i] = 0;
        }
        block.sum_qs = static_cast<int32_t>(sum_i64);
    }

#if defined(__AVX512F__)
    inline __m512 absPsAVX512(__m512 v, __m512i vabs_mask) noexcept
    {
        return _mm512_castsi512_ps(_mm512_and_epi32(_mm512_castps_si512(v), vabs_mask));
    }

    inline __m512i quantizeVecAVX512(
        __m512 v, __m512 vinv_d, __m512 vmin, __m512 vmax,
        __m512i vsign_mask, __m512i vbias_bits) noexcept
    {
        const __m512 scaled = _mm512_mul_ps(v, vinv_d);
        // Keep clamp bounds as the second operand so NaN resolves identically to std::min/std::max.
        const __m512 clamped = _mm512_max_ps(_mm512_min_ps(scaled, vmax), vmin);
        const __m512i sign = _mm512_and_epi32(_mm512_castps_si512(clamped), vsign_mask);
        const __m512 signed_bias = _mm512_castsi512_ps(_mm512_or_epi32(vbias_bits, sign));
        return _mm512_cvttps_epi32(_mm512_add_ps(clamped, signed_bias));
    }

    /** @brief AVX-512F bit-exact quantizer keeping full blocks live in ZMM registers. */
    template <typename BlockType>
    inline void quantizeQ16BlockAVX512(const float *src, BlockType &block, size_t count) noexcept
    {
        constexpr size_t kBlockSize = BlockType::BLOCK_SIZE;
        constexpr size_t kVecs = kBlockSize / 16u;
        static_assert(kBlockSize % 16u == 0u && kVecs >= 2u && kVecs <= 8u);

        const __m512i vabs_mask = _mm512_set1_epi32(static_cast<int>(kAbsMaskBits));
        if (count == kBlockSize)
        {
            __m512 x[kVecs];
            __m512 vmax0 = _mm512_setzero_ps();
            __m512 vmax1 = _mm512_setzero_ps();
            for (size_t k = 0; k < kVecs; k += 2u)
            {
                x[k] = _mm512_loadu_ps(src + k * 16u);
                x[k + 1u] = _mm512_loadu_ps(src + (k + 1u) * 16u);
                vmax0 = _mm512_max_ps(absPsAVX512(x[k], vabs_mask), vmax0);
                vmax1 = _mm512_max_ps(absPsAVX512(x[k + 1u], vabs_mask), vmax1);
            }
            const float max_abs = _mm512_reduce_max_ps(_mm512_max_ps(vmax0, vmax1));
            const float d = (max_abs > kZeroThreshold) ? (max_abs / kMaxQ16) : 0.0f;
            block.d = d;
            if (!(d > kZeroThreshold))
            {
                std::memset(block.qs, 0, sizeof(block.qs));
                block.sum_qs = 0;
                return;
            }

            const __m512 vinv_d = _mm512_set1_ps(1.0f / d);
            const __m512 vmin = _mm512_set1_ps(kMinQ16);
            const __m512 vmax = _mm512_set1_ps(kMaxQ16);
            const __m512i vsign_mask = _mm512_set1_epi32(static_cast<int>(kSignMaskBits));
            const __m512i vbias_bits = _mm512_set1_epi32(static_cast<int>(kRoundHalfAwayBiasBits));
            __m512i vsum0 = _mm512_setzero_si512();
            __m512i vsum1 = _mm512_setzero_si512();
            for (size_t k = 0; k < kVecs; k += 2u)
            {
                const __m512i q0 = quantizeVecAVX512(x[k], vinv_d, vmin, vmax, vsign_mask, vbias_bits);
                const __m512i q1 = quantizeVecAVX512(x[k + 1u], vinv_d, vmin, vmax, vsign_mask, vbias_bits);
                vsum0 = _mm512_add_epi32(vsum0, q0);
                vsum1 = _mm512_add_epi32(vsum1, q1);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(block.qs + k * 16u),
                                    _mm512_cvtepi32_epi16(q0));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(block.qs + (k + 1u) * 16u),
                                    _mm512_cvtepi32_epi16(q1));
            }
            block.sum_qs = _mm512_reduce_add_epi32(_mm512_add_epi32(vsum0, vsum1));
            return;
        }

        __m512 vmax_v = _mm512_setzero_ps();
        size_t i = 0;
        for (; i + 16u <= count; i += 16u)
        {
            vmax_v = _mm512_max_ps(absPsAVX512(_mm512_loadu_ps(src + i), vabs_mask), vmax_v);
        }
        float max_abs = _mm512_reduce_max_ps(vmax_v);
        for (; i < count; ++i)
        {
            max_abs = std::max(max_abs, std::abs(src[i]));
        }

        const float d = (max_abs > kZeroThreshold) ? (max_abs / kMaxQ16) : 0.0f;
        block.d = d;
        int64_t sum_i64 = 0;
        if (d > kZeroThreshold)
        {
            const float inv_d = 1.0f / d;
            const __m512 vinv_d = _mm512_set1_ps(inv_d);
            const __m512 vmin = _mm512_set1_ps(kMinQ16);
            const __m512 vmax = _mm512_set1_ps(kMaxQ16);
            const __m512i vsign_mask = _mm512_set1_epi32(static_cast<int>(kSignMaskBits));
            const __m512i vbias_bits = _mm512_set1_epi32(static_cast<int>(kRoundHalfAwayBiasBits));
            __m512i vsum = _mm512_setzero_si512();
            size_t j = 0;
            for (; j + 16u <= count; j += 16u)
            {
                const __m512i q32 = quantizeVecAVX512(
                    _mm512_loadu_ps(src + j), vinv_d, vmin, vmax, vsign_mask, vbias_bits);
                vsum = _mm512_add_epi32(vsum, q32);
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(block.qs + j),
                                    _mm512_cvtepi32_epi16(q32));
            }
            sum_i64 = static_cast<int64_t>(_mm512_reduce_add_epi32(vsum));
            for (; j < count; ++j)
            {
                const float clamped = std::max(kMinQ16, std::min(kMaxQ16, src[j] * inv_d));
                const int16_t q = static_cast<int16_t>(std::round(clamped));
                block.qs[j] = q;
                sum_i64 += static_cast<int64_t>(q);
            }
        }
        else if (count > 0)
        {
            std::memset(block.qs, 0, count * sizeof(int16_t));
        }

        for (size_t j = count; j < kBlockSize; ++j)
        {
            block.qs[j] = 0;
        }
        block.sum_qs = static_cast<int32_t>(sum_i64);
    }
#endif

#if defined(__AVX2__)
    inline float hmaxPsAVX2(__m256 v) noexcept
    {
        const __m128 hi = _mm256_extractf128_ps(v, 1);
        __m128 lo = _mm256_castps256_ps128(v);
        lo = _mm_max_ps(lo, hi);
        __m128 shuf = _mm_movehdup_ps(lo);
        lo = _mm_max_ps(lo, shuf);
        shuf = _mm_movehl_ps(shuf, lo);
        lo = _mm_max_ss(lo, shuf);
        return _mm_cvtss_f32(lo);
    }

    inline int32_t hsumEpi32AVX2(__m256i v) noexcept
    {
        __m128i lo = _mm256_castsi256_si128(v);
        const __m128i hi = _mm256_extracti128_si256(v, 1);
        lo = _mm_add_epi32(lo, hi);
        lo = _mm_hadd_epi32(lo, lo);
        lo = _mm_hadd_epi32(lo, lo);
        return _mm_extract_epi32(lo, 0);
    }

    inline __m256i quantizeVecAVX2(
        __m256 v, __m256 vinv_d, __m256 vmin, __m256 vmax,
        __m256i vsign_mask, __m256i vbias_bits) noexcept
    {
        const __m256 scaled = _mm256_mul_ps(v, vinv_d);
        const __m256 clamped = _mm256_max_ps(_mm256_min_ps(scaled, vmax), vmin);
        const __m256i sign = _mm256_and_si256(_mm256_castps_si256(clamped), vsign_mask);
        const __m256 signed_bias = _mm256_castsi256_ps(_mm256_or_si256(vbias_bits, sign));
        return _mm256_cvttps_epi32(_mm256_add_ps(clamped, signed_bias));
    }

    /** @brief AVX2 bit-exact quantizer processing 16 elements per iteration. */
    template <typename BlockType>
    inline void quantizeQ16BlockAVX2(const float *src, BlockType &block, size_t count) noexcept
    {
        constexpr size_t kBlockSize = BlockType::BLOCK_SIZE;
        const __m256 vabs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(static_cast<int>(kAbsMaskBits)));

        __m256 vmax0 = _mm256_setzero_ps();
        __m256 vmax1 = _mm256_setzero_ps();
        size_t i = 0;
        for (; i + 16u <= count; i += 16u)
        {
            vmax0 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + i), vabs_mask), vmax0);
            vmax1 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + i + 8u), vabs_mask), vmax1);
        }
        if (i + 8u <= count)
        {
            vmax0 = _mm256_max_ps(_mm256_and_ps(_mm256_loadu_ps(src + i), vabs_mask), vmax0);
            i += 8u;
        }
        float max_abs = hmaxPsAVX2(_mm256_max_ps(vmax0, vmax1));
        for (; i < count; ++i)
        {
            max_abs = std::max(max_abs, std::abs(src[i]));
        }

        const float d = (max_abs > kZeroThreshold) ? (max_abs / kMaxQ16) : 0.0f;
        block.d = d;
        int64_t sum_i64 = 0;
        if (d > kZeroThreshold)
        {
            const float inv_d = 1.0f / d;
            const __m256 vinv_d = _mm256_set1_ps(inv_d);
            const __m256 vmin = _mm256_set1_ps(kMinQ16);
            const __m256 vmax = _mm256_set1_ps(kMaxQ16);
            const __m256i vsign_mask = _mm256_set1_epi32(static_cast<int>(kSignMaskBits));
            const __m256i vbias_bits = _mm256_set1_epi32(static_cast<int>(kRoundHalfAwayBiasBits));
            __m256i vsum = _mm256_setzero_si256();
            size_t j = 0;
            for (; j + 16u <= count; j += 16u)
            {
                const __m256i q0 = quantizeVecAVX2(
                    _mm256_loadu_ps(src + j), vinv_d, vmin, vmax, vsign_mask, vbias_bits);
                const __m256i q1 = quantizeVecAVX2(
                    _mm256_loadu_ps(src + j + 8u), vinv_d, vmin, vmax, vsign_mask, vbias_bits);
                vsum = _mm256_add_epi32(vsum, _mm256_add_epi32(q0, q1));
                const __m256i packed = _mm256_permute4x64_epi64(
                    _mm256_packs_epi32(q0, q1), _MM_SHUFFLE(3, 1, 2, 0));
                _mm256_storeu_si256(reinterpret_cast<__m256i *>(block.qs + j), packed);
            }
            sum_i64 = static_cast<int64_t>(hsumEpi32AVX2(vsum));
            for (; j < count; ++j)
            {
                const float clamped = std::max(kMinQ16, std::min(kMaxQ16, src[j] * inv_d));
                const int16_t q = static_cast<int16_t>(std::round(clamped));
                block.qs[j] = q;
                sum_i64 += static_cast<int64_t>(q);
            }
        }
        else if (count > 0)
        {
            std::memset(block.qs, 0, count * sizeof(int16_t));
        }

        for (size_t j = count; j < kBlockSize; ++j)
        {
            block.qs[j] = 0;
        }
        block.sum_qs = static_cast<int32_t>(sum_i64);
    }
#endif

    /** @brief ISA-dispatched bit-exact Q16_1 block quantizer (hoist @p isa outside loops). */
    template <typename BlockType>
    inline void quantizeQ16Block(const float *src, BlockType &block, size_t count, ISALevel isa) noexcept
    {
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            quantizeQ16BlockAVX512(src, block, count);
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            quantizeQ16BlockAVX2(src, block, count);
            return;
        }
#endif
        // Everywhere else, ARM64 included: the same definition, written once for the vectors of the target.
        (void)isa;
        encodeAdaptiveQ16Block(src, count, block);
    }

} // namespace llaminar2::q16_detail
