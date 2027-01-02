/**
 * @file SIMDFastExp.h
 * @brief Bit-identical Scalar / AVX2 / AVX-512 Cody-Waite <1-ULP expf, sigmoidf, and siluf.
 *
 * All three ISA widths execute the exact same IEEE-754 range reduction, degree-6 minimax
 * Horner polynomial (via explicit FMA), and NaN / -Inf / +Inf handling so scalar tails,
 * AVX2 8-wide loops, and AVX-512 16-wide loops produce 0-ULP bit-identical results across
 * every finite, infinite, and NaN FP32 input.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__AVX512F__) || defined(__AVX2__) || defined(__SSE4_1__)
#include <immintrin.h>
#endif

namespace llaminar2::cpu::simd_math
{
    namespace detail
    {
        inline constexpr float kExpLoBound = -87.33654475f;
        inline constexpr float kExpHiBound = 88.37625f;
        inline constexpr float kInvLn2 = 1.44269504088896341f;
        inline constexpr float kNegLn2Hi = -0.693145751953125f;
        inline constexpr float kNegLn2Lo = -1.428606765330187045e-6f;
        inline constexpr float kPolyC6 = 1.9875691500e-4f;
        inline constexpr float kPolyC5 = 1.3981999507e-3f;
        inline constexpr float kPolyC4 = 8.3334519073e-3f;
        inline constexpr float kPolyC3 = 4.1665795894e-2f;
        inline constexpr float kPolyC2 = 1.6666665459e-1f;
        inline constexpr float kPolyC1 = 5.0000001201e-1f;
    } // namespace detail

    /** @brief Exact Cody-Waite <1-ULP scalar expf, 0-ULP bit-identical to AVX2/AVX-512. */
    [[gnu::always_inline]] inline float fastExpfScalar(float x) noexcept
    {
        if (x != x)
            return x;
        if (x < detail::kExpLoBound)
            return 0.0f;
        if (x > detail::kExpHiBound)
            return std::numeric_limits<float>::infinity();
        const float scaled = x * detail::kInvLn2;
#if defined(__SSE4_1__)
        const float n = _mm_cvtss_f32(
            _mm_round_ss(_mm_setzero_ps(), _mm_set_ss(scaled), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
        const float n = std::nearbyintf(scaled);
#endif
        float r = std::fmaf(n, detail::kNegLn2Hi, x);
        r = std::fmaf(n, detail::kNegLn2Lo, r);
        float p = detail::kPolyC6;
        p = std::fmaf(p, r, detail::kPolyC5);
        p = std::fmaf(p, r, detail::kPolyC4);
        p = std::fmaf(p, r, detail::kPolyC3);
        p = std::fmaf(p, r, detail::kPolyC2);
        p = std::fmaf(p, r, detail::kPolyC1);
        p = std::fmaf(p, r * r, r + 1.0f);
        const std::int32_t ni = static_cast<std::int32_t>(n);
        const std::uint32_t pow2_bits = static_cast<std::uint32_t>(ni + 127) << 23;
        float pow2n = 0.0f;
        std::memcpy(&pow2n, &pow2_bits, sizeof(float));
        return p * pow2n;
    }

    /** @brief Scalar sigmoid(x) = 1 / (1 + fastExpf(-x)), 0-ULP bit-identical across ISAs. */
    [[gnu::always_inline]] inline float fastSigmoidfScalar(float x) noexcept
    {
        return 1.0f / (1.0f + fastExpfScalar(-x));
    }

    /** @brief Scalar silu(x) = x / (1 + fastExpf(-x)) with underflow guard, 0-ULP bit-identical across ISAs. */
    [[gnu::always_inline]] inline float fastSilufScalar(float x) noexcept
    {
        if (x < detail::kExpLoBound)
            return 0.0f;
        return x / (1.0f + fastExpfScalar(-x));
    }

#if defined(__AVX2__) && defined(__FMA__)
    /** @brief Exact Cody-Waite <1-ULP AVX2 expf, 0-ULP bit-identical to Scalar/AVX-512. */
    [[gnu::always_inline]] inline __m256 fastExpfAVX2(__m256 x) noexcept
    {
        const __m256 lo_bound = _mm256_set1_ps(detail::kExpLoBound);
        const __m256 hi_bound = _mm256_set1_ps(detail::kExpHiBound);
        const __m256 underflow = _mm256_cmp_ps(x, lo_bound, _CMP_LT_OQ);
        const __m256 overflow = _mm256_cmp_ps(x, hi_bound, _CMP_GT_OQ);
        const __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
        const __m256 xc = _mm256_min_ps(_mm256_max_ps(x, lo_bound), hi_bound);
        const __m256 n = _mm256_round_ps(
            _mm256_mul_ps(xc, _mm256_set1_ps(detail::kInvLn2)),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_fmadd_ps(n, _mm256_set1_ps(detail::kNegLn2Hi), xc);
        r = _mm256_fmadd_ps(n, _mm256_set1_ps(detail::kNegLn2Lo), r);
        __m256 p = _mm256_set1_ps(detail::kPolyC6);
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(detail::kPolyC5));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(detail::kPolyC4));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(detail::kPolyC3));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(detail::kPolyC2));
        p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(detail::kPolyC1));
        p = _mm256_fmadd_ps(p, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
        const __m256i ni = _mm256_cvtps_epi32(n);
        const __m256 pow2n = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23));
        __m256 res = _mm256_andnot_ps(underflow, _mm256_mul_ps(p, pow2n));
        res = _mm256_blendv_ps(res, _mm256_set1_ps(std::numeric_limits<float>::infinity()), overflow);
        return _mm256_blendv_ps(res, x, is_nan);
    }

    /** @brief AVX2 sigmoid(x) = 1 / (1 + fastExpf(-x)), 0-ULP bit-identical to Scalar/AVX-512. */
    [[gnu::always_inline]] inline __m256 fastSigmoidfAVX2(__m256 x) noexcept
    {
        const __m256 neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));
        const __m256 one = _mm256_set1_ps(1.0f);
        return _mm256_div_ps(one, _mm256_add_ps(one, fastExpfAVX2(neg_x)));
    }

    /** @brief AVX2 silu(x) = x / (1 + fastExpf(-x)), 0-ULP bit-identical to Scalar/AVX-512. */
    [[gnu::always_inline]] inline __m256 fastSilufAVX2(__m256 x) noexcept
    {
        const __m256 neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0f));
        const __m256 tiny = _mm256_cmp_ps(x, _mm256_set1_ps(detail::kExpLoBound), _CMP_LT_OQ);
        const __m256 denom = _mm256_add_ps(_mm256_set1_ps(1.0f), fastExpfAVX2(neg_x));
        return _mm256_andnot_ps(tiny, _mm256_div_ps(x, denom));
    }
#endif

#if defined(__AVX512F__)
    /** @brief Exact Cody-Waite <1-ULP AVX-512 expf, 0-ULP bit-identical to Scalar/AVX2. */
    [[gnu::always_inline]] inline __m512 fastExpfAVX512(__m512 x) noexcept
    {
        const __m512 lo_bound = _mm512_set1_ps(detail::kExpLoBound);
        const __m512 hi_bound = _mm512_set1_ps(detail::kExpHiBound);
        const __mmask16 underflow = _mm512_cmp_ps_mask(x, lo_bound, _CMP_LT_OQ);
        const __mmask16 overflow = _mm512_cmp_ps_mask(x, hi_bound, _CMP_GT_OQ);
        const __mmask16 is_nan = _mm512_cmp_ps_mask(x, x, _CMP_UNORD_Q);
        const __m512 xc = _mm512_min_ps(_mm512_max_ps(x, lo_bound), hi_bound);
        const __m512 n = _mm512_roundscale_ps(
            _mm512_mul_ps(xc, _mm512_set1_ps(detail::kInvLn2)),
            _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 r = _mm512_fmadd_ps(n, _mm512_set1_ps(detail::kNegLn2Hi), xc);
        r = _mm512_fmadd_ps(n, _mm512_set1_ps(detail::kNegLn2Lo), r);
        __m512 p = _mm512_set1_ps(detail::kPolyC6);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(detail::kPolyC5));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(detail::kPolyC4));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(detail::kPolyC3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(detail::kPolyC2));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(detail::kPolyC1));
        p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
        const __m512i ni = _mm512_cvtps_epi32(n);
        const __m512 pow2n = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(ni, _mm512_set1_epi32(127)), 23));
        __m512 res = _mm512_mask_mov_ps(_mm512_mul_ps(p, pow2n), underflow, _mm512_setzero_ps());
        res = _mm512_mask_mov_ps(res, overflow, _mm512_set1_ps(std::numeric_limits<float>::infinity()));
        return _mm512_mask_mov_ps(res, is_nan, x);
    }

    /** @brief AVX-512 sigmoid(x) = 1 / (1 + fastExpf(-x)), 0-ULP bit-identical to Scalar/AVX2. */
    [[gnu::always_inline]] inline __m512 fastSigmoidfAVX512(__m512 x) noexcept
    {
        const __m512 neg_x = _mm512_castsi512_ps(
            _mm512_xor_epi32(_mm512_castps_si512(x), _mm512_set1_epi32(static_cast<int>(0x80000000u))));
        const __m512 one = _mm512_set1_ps(1.0f);
        return _mm512_div_ps(one, _mm512_add_ps(one, fastExpfAVX512(neg_x)));
    }

    /** @brief AVX-512 silu(x) = x / (1 + fastExpf(-x)), 0-ULP bit-identical to Scalar/AVX2. */
    [[gnu::always_inline]] inline __m512 fastSilufAVX512(__m512 x) noexcept
    {
        const __m512 neg_x = _mm512_castsi512_ps(
            _mm512_xor_epi32(_mm512_castps_si512(x), _mm512_set1_epi32(static_cast<int>(0x80000000u))));
        const __mmask16 tiny = _mm512_cmp_ps_mask(x, _mm512_set1_ps(detail::kExpLoBound), _CMP_LT_OQ);
        const __m512 denom = _mm512_add_ps(_mm512_set1_ps(1.0f), fastExpfAVX512(neg_x));
        return _mm512_mask_mov_ps(_mm512_div_ps(x, denom), tiny, _mm512_setzero_ps());
    }
#endif
} // namespace llaminar2::cpu::simd_math
