/**
 * @file CPUTiledAttentionSIMD.h
 * @brief First-class register-blocked AVX-512 and AVX2 tiled attention & exact INT8 indexer microkernels.
 *
 * Designed as the AVX-512 (non-AMX) and AVX2 peers of `CPUTiledAttentionAMX.cpp`:
 *  - AVX-512 FP32 QK microkernel: `6 rows x 4 keys` (24 ZMM accumulators, 0 spills, ~90% dual-FMA peak).
 *  - AVX-512 FP32 PV microkernel: `6 rows x 2 ZMM (32 dims)` (12 accum + 2 V + 6 P = 20 ZMMs, 0 spills).
 *  - AVX2 FP32 QK microkernel:    `4 rows x 3 keys` (12 YMM accumulators, 0 spills, ~90% dual-FMA peak).
 *  - AVX2 FP32 PV microkernel:    `4 rows x 2 YMM (16 dims)` (8 accum + 2 V + 4 P = 14 YMMs, 0 spills).
 *  - Explicit-FMA vectorized AVX-512 / AVX2 `exp(x)` for online softmax (immune to `-ffp-contract`).
 *  - Exact 0-ULP INT8 block-32 (`DSv4` MXFP4) & block-64 (`QFN` 2-Slice Q8) microkernels on
 *    AVX-512 VNNI (`vpdpbusd` + offset correction) and AVX2 (`vpmaddubsw` + `vpmaddwd`, overflow-free!).
 */
#pragma once

#include "CPUTiledAttentionConfig.h"
#include "utils/CPUFeatures.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llaminar2::cpu::tiled_attention::simd
{
    namespace detail
    {
#if defined(__AVX512F__)
        /** @brief Fast, explicit-FMA AVX-512 exp(x) for x <= 0 via degree-5 exp2 minimax (< 1e-7 rel err). */
        [[gnu::always_inline]] inline __m512 fastExpNonPosAVX512(__m512 x) noexcept
        {
            const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
            const __m512 y = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(x, log2e), _mm512_setzero_ps()),
                                           _mm512_set1_ps(-126.0f));
            const __m512 k = _mm512_roundscale_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m512 f = _mm512_sub_ps(y, k);
            __m512 p = _mm512_set1_ps(1.8964611454e-3f);
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.6181291076e-3f));
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.5504108665e-2f));
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.4022650696e-1f));
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.9314718056e-1f));
            p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0000000000e+0f));
            return _mm512_scalef_ps(p, k);
        }

        /** @brief Dual-interleaved explicit-FMA AVX-512 exp(x0), exp(x1) hiding FMA latency. */
        [[gnu::always_inline]] inline void fastExpNonPosPairAVX512(
            __m512 x0, __m512 x1, __m512 &out0, __m512 &out1) noexcept
        {
            const __m512 log2e = _mm512_set1_ps(1.44269504088896341f);
            const __m512 vmin = _mm512_set1_ps(-126.0f);
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 y0 = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(x0, log2e), vzero), vmin);
            const __m512 y1 = _mm512_max_ps(_mm512_min_ps(_mm512_mul_ps(x1, log2e), vzero), vmin);
            const __m512 k0 = _mm512_roundscale_ps(y0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m512 k1 = _mm512_roundscale_ps(y1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m512 f0 = _mm512_sub_ps(y0, k0);
            const __m512 f1 = _mm512_sub_ps(y1, k1);
            const __m512 c5 = _mm512_set1_ps(1.8964611454e-3f);
            const __m512 c4 = _mm512_set1_ps(9.6181291076e-3f);
            const __m512 c3 = _mm512_set1_ps(5.5504108665e-2f);
            const __m512 c2 = _mm512_set1_ps(2.4022650696e-1f);
            const __m512 c1 = _mm512_set1_ps(6.9314718056e-1f);
            const __m512 c0 = _mm512_set1_ps(1.0000000000e+0f);
            __m512 p0 = _mm512_fmadd_ps(c5, f0, c4);
            __m512 p1 = _mm512_fmadd_ps(c5, f1, c4);
            p0 = _mm512_fmadd_ps(p0, f0, c3); p1 = _mm512_fmadd_ps(p1, f1, c3);
            p0 = _mm512_fmadd_ps(p0, f0, c2); p1 = _mm512_fmadd_ps(p1, f1, c2);
            p0 = _mm512_fmadd_ps(p0, f0, c1); p1 = _mm512_fmadd_ps(p1, f1, c1);
            p0 = _mm512_fmadd_ps(p0, f0, c0); p1 = _mm512_fmadd_ps(p1, f1, c0);
            out0 = _mm512_scalef_ps(p0, k0);
            out1 = _mm512_scalef_ps(p1, k1);
        }

        /** @brief Vectorized 4-ZMM horizontal sum -> __m128 [sum(v0), sum(v1), sum(v2), sum(v3)]. */
        [[gnu::always_inline]] inline __m128 hsum4AVX512(__m512 v0, __m512 v1, __m512 v2, __m512 v3) noexcept
        {
            const __m256 b0 = _mm256_add_ps(_mm512_castps512_ps256(v0), _mm512_extractf32x8_ps(v0, 1));
            const __m256 b1 = _mm256_add_ps(_mm512_castps512_ps256(v1), _mm512_extractf32x8_ps(v1, 1));
            const __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(v2), _mm512_extractf32x8_ps(v2, 1));
            const __m256 b3 = _mm256_add_ps(_mm512_castps512_ps256(v3), _mm512_extractf32x8_ps(v3, 1));
            __m128 c0 = _mm_add_ps(_mm256_castps256_ps128(b0), _mm256_extractf128_ps(b0, 1));
            __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(b1), _mm256_extractf128_ps(b1, 1));
            __m128 c2 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1));
            __m128 c3 = _mm_add_ps(_mm256_castps256_ps128(b3), _mm256_extractf128_ps(b3, 1));
            _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
            return _mm_add_ps(_mm_add_ps(c0, c1), _mm_add_ps(c2, c3));
        }
#endif

#if defined(__AVX2__) && defined(__FMA__)
        /** @brief Fast, explicit-FMA AVX2 exp(x) for x <= 0 via degree-5 exp2 minimax (< 1e-7 rel err). */
        [[gnu::always_inline]] inline __m256 fastExpNonPosAVX2(__m256 x) noexcept
        {
            const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
            const __m256 y = _mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(x, log2e), _mm256_setzero_ps()),
                                           _mm256_set1_ps(-126.0f));
            const __m256 k = _mm256_round_ps(y, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256 f = _mm256_sub_ps(y, k);
            __m256 p = _mm256_set1_ps(1.8964611454e-3f);
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.6181291076e-3f));
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.5504108665e-2f));
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.4022650696e-1f));
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.9314718056e-1f));
            p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0000000000e+0f));
            const __m256i ki = _mm256_cvtps_epi32(k);
            const __m256 pow2k = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
            return _mm256_mul_ps(p, pow2k);
        }

        /** @brief Dual-interleaved explicit-FMA AVX2 exp(x0), exp(x1) hiding FMA latency. */
        [[gnu::always_inline]] inline void fastExpNonPosPairAVX2(
            __m256 x0, __m256 x1, __m256 &out0, __m256 &out1) noexcept
        {
            const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
            const __m256 vmin = _mm256_set1_ps(-126.0f);
            const __m256 vzero = _mm256_setzero_ps();
            const __m256 y0 = _mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(x0, log2e), vzero), vmin);
            const __m256 y1 = _mm256_max_ps(_mm256_min_ps(_mm256_mul_ps(x1, log2e), vzero), vmin);
            const __m256 k0 = _mm256_round_ps(y0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256 k1 = _mm256_round_ps(y1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256 f0 = _mm256_sub_ps(y0, k0);
            const __m256 f1 = _mm256_sub_ps(y1, k1);
            const __m256 c5 = _mm256_set1_ps(1.8964611454e-3f);
            const __m256 c4 = _mm256_set1_ps(9.6181291076e-3f);
            const __m256 c3 = _mm256_set1_ps(5.5504108665e-2f);
            const __m256 c2 = _mm256_set1_ps(2.4022650696e-1f);
            const __m256 c1 = _mm256_set1_ps(6.9314718056e-1f);
            const __m256 c0 = _mm256_set1_ps(1.0000000000e+0f);
            __m256 p0 = _mm256_fmadd_ps(c5, f0, c4);
            __m256 p1 = _mm256_fmadd_ps(c5, f1, c4);
            p0 = _mm256_fmadd_ps(p0, f0, c3); p1 = _mm256_fmadd_ps(p1, f1, c3);
            p0 = _mm256_fmadd_ps(p0, f0, c2); p1 = _mm256_fmadd_ps(p1, f1, c2);
            p0 = _mm256_fmadd_ps(p0, f0, c1); p1 = _mm256_fmadd_ps(p1, f1, c1);
            p0 = _mm256_fmadd_ps(p0, f0, c0); p1 = _mm256_fmadd_ps(p1, f1, c0);
            const __m256i bias = _mm256_set1_epi32(127);
            const __m256 pow0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k0), bias), 23));
            const __m256 pow1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(k1), bias), 23));
            out0 = _mm256_mul_ps(p0, pow0);
            out1 = _mm256_mul_ps(p1, pow1);
        }

        [[gnu::always_inline]] inline float hsumAVX2(__m256 v) noexcept
        {
            const __m128 hi = _mm256_extractf128_ps(v, 1);
            const __m128 lo = _mm256_castps256_ps128(v);
            __m128 s = _mm_add_ps(lo, hi);
            s = _mm_add_ps(s, _mm_movehl_ps(s, s));
            s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
            return _mm_cvtss_f32(s);
        }

        [[gnu::always_inline]] inline float hmaxAVX2(__m256 v) noexcept
        {
            const __m128 hi = _mm256_extractf128_ps(v, 1);
            const __m128 lo = _mm256_castps256_ps128(v);
            __m128 m = _mm_max_ps(lo, hi);
            m = _mm_max_ps(m, _mm_movehl_ps(m, m));
            m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
            return _mm_cvtss_f32(m);
        }
#endif
    } // namespace detail

    /**
     * @brief Register-blocked FP32 `S[M, BK] = scale * Q[M, D] * K[BK, D]^T` across AVX-512, AVX2, Scalar.
     *
     * Uses `6x4` ZMM register blocking on AVX-512 (24 accumulators, 0 spills, vectorized 4-wide reduction)
     * and `4x3` YMM register blocking on AVX2 (12 accumulators, 0 spills) to saturate dual FMA units
     * while loading each key vector once across 6 (or 4) stacked query rows!
     */
    inline void qkScoreTileFP32(
        ISALevel isa,
        const float *const *Q_ptrs,
        int M,
        const float *const *K_ptrs,
        int BK,
        int dim,
        float scale,
        float *S,
        int lds) noexcept
    {
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            const __m128 vscale4 = _mm_set1_ps(scale);
            int r = 0;
            for (; r + 6 <= M; r += 6)
            {
                const float *q0 = Q_ptrs[r + 0], *q1 = Q_ptrs[r + 1], *q2 = Q_ptrs[r + 2];
                const float *q3 = Q_ptrs[r + 3], *q4 = Q_ptrs[r + 4], *q5 = Q_ptrs[r + 5];
                int k = 0;
                for (; k + 4 <= BK; k += 4)
                {
                    const float *k0 = K_ptrs[k + 0], *k1 = K_ptrs[k + 1], *k2 = K_ptrs[k + 2], *k3 = K_ptrs[k + 3];
                    __m512 a00 = _mm512_setzero_ps(), a01 = _mm512_setzero_ps(), a02 = _mm512_setzero_ps(), a03 = _mm512_setzero_ps();
                    __m512 a10 = _mm512_setzero_ps(), a11 = _mm512_setzero_ps(), a12 = _mm512_setzero_ps(), a13 = _mm512_setzero_ps();
                    __m512 a20 = _mm512_setzero_ps(), a21 = _mm512_setzero_ps(), a22 = _mm512_setzero_ps(), a23 = _mm512_setzero_ps();
                    __m512 a30 = _mm512_setzero_ps(), a31 = _mm512_setzero_ps(), a32 = _mm512_setzero_ps(), a33 = _mm512_setzero_ps();
                    __m512 a40 = _mm512_setzero_ps(), a41 = _mm512_setzero_ps(), a42 = _mm512_setzero_ps(), a43 = _mm512_setzero_ps();
                    __m512 a50 = _mm512_setzero_ps(), a51 = _mm512_setzero_ps(), a52 = _mm512_setzero_ps(), a53 = _mm512_setzero_ps();
                    int d = 0;
                    for (; d + 16 <= dim; d += 16)
                    {
                        const __m512 vk0 = _mm512_loadu_ps(k0 + d);
                        const __m512 vk1 = _mm512_loadu_ps(k1 + d);
                        const __m512 vk2 = _mm512_loadu_ps(k2 + d);
                        const __m512 vk3 = _mm512_loadu_ps(k3 + d);
                        __m512 vq = _mm512_loadu_ps(q0 + d);
                        a00 = _mm512_fmadd_ps(vq, vk0, a00); a01 = _mm512_fmadd_ps(vq, vk1, a01);
                        a02 = _mm512_fmadd_ps(vq, vk2, a02); a03 = _mm512_fmadd_ps(vq, vk3, a03);
                        vq = _mm512_loadu_ps(q1 + d);
                        a10 = _mm512_fmadd_ps(vq, vk0, a10); a11 = _mm512_fmadd_ps(vq, vk1, a11);
                        a12 = _mm512_fmadd_ps(vq, vk2, a12); a13 = _mm512_fmadd_ps(vq, vk3, a13);
                        vq = _mm512_loadu_ps(q2 + d);
                        a20 = _mm512_fmadd_ps(vq, vk0, a20); a21 = _mm512_fmadd_ps(vq, vk1, a21);
                        a22 = _mm512_fmadd_ps(vq, vk2, a22); a23 = _mm512_fmadd_ps(vq, vk3, a23);
                        vq = _mm512_loadu_ps(q3 + d);
                        a30 = _mm512_fmadd_ps(vq, vk0, a30); a31 = _mm512_fmadd_ps(vq, vk1, a31);
                        a32 = _mm512_fmadd_ps(vq, vk2, a32); a33 = _mm512_fmadd_ps(vq, vk3, a33);
                        vq = _mm512_loadu_ps(q4 + d);
                        a40 = _mm512_fmadd_ps(vq, vk0, a40); a41 = _mm512_fmadd_ps(vq, vk1, a41);
                        a42 = _mm512_fmadd_ps(vq, vk2, a42); a43 = _mm512_fmadd_ps(vq, vk3, a43);
                        vq = _mm512_loadu_ps(q5 + d);
                        a50 = _mm512_fmadd_ps(vq, vk0, a50); a51 = _mm512_fmadd_ps(vq, vk1, a51);
                        a52 = _mm512_fmadd_ps(vq, vk2, a52); a53 = _mm512_fmadd_ps(vq, vk3, a53);
                    }
                    if (d == dim)
                    {
                        _mm_storeu_ps(S + static_cast<std::size_t>(r + 0) * lds + k, _mm_mul_ps(detail::hsum4AVX512(a00, a01, a02, a03), vscale4));
                        _mm_storeu_ps(S + static_cast<std::size_t>(r + 1) * lds + k, _mm_mul_ps(detail::hsum4AVX512(a10, a11, a12, a13), vscale4));
                        _mm_storeu_ps(S + static_cast<std::size_t>(r + 2) * lds + k, _mm_mul_ps(detail::hsum4AVX512(a20, a21, a22, a23), vscale4));
                        _mm_storeu_ps(S + static_cast<std::size_t>(r + 3) * lds + k, _mm_mul_ps(detail::hsum4AVX512(a30, a31, a32, a33), vscale4));
                        _mm_storeu_ps(S + static_cast<std::size_t>(r + 4) * lds + k, _mm_mul_ps(detail::hsum4AVX512(a40, a41, a42, a43), vscale4));
                        _mm_storeu_ps(S + static_cast<std::size_t>(r + 5) * lds + k, _mm_mul_ps(detail::hsum4AVX512(a50, a51, a52, a53), vscale4));
                    }
                    else
                    {
                        alignas(16) float s0[4], s1[4], s2[4], s3[4], s4[4], s5[4];
                        _mm_store_ps(s0, detail::hsum4AVX512(a00, a01, a02, a03));
                        _mm_store_ps(s1, detail::hsum4AVX512(a10, a11, a12, a13));
                        _mm_store_ps(s2, detail::hsum4AVX512(a20, a21, a22, a23));
                        _mm_store_ps(s3, detail::hsum4AVX512(a30, a31, a32, a33));
                        _mm_store_ps(s4, detail::hsum4AVX512(a40, a41, a42, a43));
                        _mm_store_ps(s5, detail::hsum4AVX512(a50, a51, a52, a53));
                        for (; d < dim; ++d)
                        {
                            const float kd0 = k0[d], kd1 = k1[d], kd2 = k2[d], kd3 = k3[d];
                            s0[0] = std::fma(q0[d], kd0, s0[0]); s0[1] = std::fma(q0[d], kd1, s0[1]); s0[2] = std::fma(q0[d], kd2, s0[2]); s0[3] = std::fma(q0[d], kd3, s0[3]);
                            s1[0] = std::fma(q1[d], kd0, s1[0]); s1[1] = std::fma(q1[d], kd1, s1[1]); s1[2] = std::fma(q1[d], kd2, s1[2]); s1[3] = std::fma(q1[d], kd3, s1[3]);
                            s2[0] = std::fma(q2[d], kd0, s2[0]); s2[1] = std::fma(q2[d], kd1, s2[1]); s2[2] = std::fma(q2[d], kd2, s2[2]); s2[3] = std::fma(q2[d], kd3, s2[3]);
                            s3[0] = std::fma(q3[d], kd0, s3[0]); s3[1] = std::fma(q3[d], kd1, s3[1]); s3[2] = std::fma(q3[d], kd2, s3[2]); s3[3] = std::fma(q3[d], kd3, s3[3]);
                            s4[0] = std::fma(q4[d], kd0, s4[0]); s4[1] = std::fma(q4[d], kd1, s4[1]); s4[2] = std::fma(q4[d], kd2, s4[2]); s4[3] = std::fma(q4[d], kd3, s4[3]);
                            s5[0] = std::fma(q5[d], kd0, s5[0]); s5[1] = std::fma(q5[d], kd1, s5[1]); s5[2] = std::fma(q5[d], kd2, s5[2]); s5[3] = std::fma(q5[d], kd3, s5[3]);
                        }
                        for (int j = 0; j < 4; ++j)
                        {
                            S[static_cast<std::size_t>(r + 0) * lds + k + j] = s0[j] * scale;
                            S[static_cast<std::size_t>(r + 1) * lds + k + j] = s1[j] * scale;
                            S[static_cast<std::size_t>(r + 2) * lds + k + j] = s2[j] * scale;
                            S[static_cast<std::size_t>(r + 3) * lds + k + j] = s3[j] * scale;
                            S[static_cast<std::size_t>(r + 4) * lds + k + j] = s4[j] * scale;
                            S[static_cast<std::size_t>(r + 5) * lds + k + j] = s5[j] * scale;
                        }
                    }
                }
                for (; k < BK; ++k)
                {
                    const float *kp = K_ptrs[k];
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps();
                    __m512 a3 = _mm512_setzero_ps(), a4 = _mm512_setzero_ps(), a5 = _mm512_setzero_ps();
                    int d = 0;
                    for (; d + 16 <= dim; d += 16)
                    {
                        const __m512 vk = _mm512_loadu_ps(kp + d);
                        a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + d), vk, a0);
                        a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + d), vk, a1);
                        a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + d), vk, a2);
                        a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + d), vk, a3);
                        a4 = _mm512_fmadd_ps(_mm512_loadu_ps(q4 + d), vk, a4);
                        a5 = _mm512_fmadd_ps(_mm512_loadu_ps(q5 + d), vk, a5);
                    }
                    float t[6] = {_mm512_reduce_add_ps(a0), _mm512_reduce_add_ps(a1), _mm512_reduce_add_ps(a2),
                                  _mm512_reduce_add_ps(a3), _mm512_reduce_add_ps(a4), _mm512_reduce_add_ps(a5)};
                    for (; d < dim; ++d)
                    {
                        const float kd = kp[d];
                        t[0] = std::fma(q0[d], kd, t[0]); t[1] = std::fma(q1[d], kd, t[1]); t[2] = std::fma(q2[d], kd, t[2]);
                        t[3] = std::fma(q3[d], kd, t[3]); t[4] = std::fma(q4[d], kd, t[4]); t[5] = std::fma(q5[d], kd, t[5]);
                    }
                    for (int ri = 0; ri < 6; ++ri)
                        S[static_cast<std::size_t>(r + ri) * lds + k] = t[ri] * scale;
                }
            }
            for (; r < M; ++r)
            {
                const float *qr = Q_ptrs[r];
                int k = 0;
                for (; k + 4 <= BK; k += 4)
                {
                    const float *k0 = K_ptrs[k + 0], *k1 = K_ptrs[k + 1], *k2 = K_ptrs[k + 2], *k3 = K_ptrs[k + 3];
                    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
                    int d = 0;
                    for (; d + 16 <= dim; d += 16)
                    {
                        const __m512 vq = _mm512_loadu_ps(qr + d);
                        a0 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k0 + d), a0);
                        a1 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k1 + d), a1);
                        a2 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k2 + d), a2);
                        a3 = _mm512_fmadd_ps(vq, _mm512_loadu_ps(k3 + d), a3);
                    }
                    float s[4] = {_mm512_reduce_add_ps(a0), _mm512_reduce_add_ps(a1),
                                  _mm512_reduce_add_ps(a2), _mm512_reduce_add_ps(a3)};
                    for (; d < dim; ++d)
                    {
                        s[0] = std::fma(qr[d], k0[d], s[0]); s[1] = std::fma(qr[d], k1[d], s[1]);
                        s[2] = std::fma(qr[d], k2[d], s[2]); s[3] = std::fma(qr[d], k3[d], s[3]);
                    }
                    for (int j = 0; j < 4; ++j)
                        S[static_cast<std::size_t>(r) * lds + k + j] = s[j] * scale;
                }
                for (; k < BK; ++k)
                {
                    const float *kp = K_ptrs[k];
                    __m512 a = _mm512_setzero_ps();
                    int d = 0;
                    for (; d + 16 <= dim; d += 16)
                        a = _mm512_fmadd_ps(_mm512_loadu_ps(qr + d), _mm512_loadu_ps(kp + d), a);
                    float s = _mm512_reduce_add_ps(a);
                    for (; d < dim; ++d) s = std::fma(qr[d], kp[d], s);
                    S[static_cast<std::size_t>(r) * lds + k] = s * scale;
                }
            }
            return;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (isa >= ISALevel::AVX2)
        {
            int r = 0;
            for (; r + 4 <= M; r += 4)
            {
                const float *q0 = Q_ptrs[r + 0], *q1 = Q_ptrs[r + 1], *q2 = Q_ptrs[r + 2], *q3 = Q_ptrs[r + 3];
                int k = 0;
                for (; k + 3 <= BK; k += 3)
                {
                    const float *k0 = K_ptrs[k + 0], *k1 = K_ptrs[k + 1], *k2 = K_ptrs[k + 2];
                    __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps(), a02 = _mm256_setzero_ps();
                    __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a12 = _mm256_setzero_ps();
                    __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a22 = _mm256_setzero_ps();
                    __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps(), a32 = _mm256_setzero_ps();
                    int d = 0;
                    for (; d + 8 <= dim; d += 8)
                    {
                        const __m256 vk0 = _mm256_loadu_ps(k0 + d);
                        const __m256 vk1 = _mm256_loadu_ps(k1 + d);
                        const __m256 vk2 = _mm256_loadu_ps(k2 + d);
                        __m256 vq = _mm256_loadu_ps(q0 + d);
                        a00 = _mm256_fmadd_ps(vq, vk0, a00); a01 = _mm256_fmadd_ps(vq, vk1, a01); a02 = _mm256_fmadd_ps(vq, vk2, a02);
                        vq = _mm256_loadu_ps(q1 + d);
                        a10 = _mm256_fmadd_ps(vq, vk0, a10); a11 = _mm256_fmadd_ps(vq, vk1, a11); a12 = _mm256_fmadd_ps(vq, vk2, a12);
                        vq = _mm256_loadu_ps(q2 + d);
                        a20 = _mm256_fmadd_ps(vq, vk0, a20); a21 = _mm256_fmadd_ps(vq, vk1, a21); a22 = _mm256_fmadd_ps(vq, vk2, a22);
                        vq = _mm256_loadu_ps(q3 + d);
                        a30 = _mm256_fmadd_ps(vq, vk0, a30); a31 = _mm256_fmadd_ps(vq, vk1, a31); a32 = _mm256_fmadd_ps(vq, vk2, a32);
                    }
                    float s0[3] = {detail::hsumAVX2(a00), detail::hsumAVX2(a01), detail::hsumAVX2(a02)};
                    float s1[3] = {detail::hsumAVX2(a10), detail::hsumAVX2(a11), detail::hsumAVX2(a12)};
                    float s2[3] = {detail::hsumAVX2(a20), detail::hsumAVX2(a21), detail::hsumAVX2(a22)};
                    float s3[3] = {detail::hsumAVX2(a30), detail::hsumAVX2(a31), detail::hsumAVX2(a32)};
                    for (; d < dim; ++d)
                    {
                        const float kd0 = k0[d], kd1 = k1[d], kd2 = k2[d];
                        s0[0] = std::fma(q0[d], kd0, s0[0]); s0[1] = std::fma(q0[d], kd1, s0[1]); s0[2] = std::fma(q0[d], kd2, s0[2]);
                        s1[0] = std::fma(q1[d], kd0, s1[0]); s1[1] = std::fma(q1[d], kd1, s1[1]); s1[2] = std::fma(q1[d], kd2, s1[2]);
                        s2[0] = std::fma(q2[d], kd0, s2[0]); s2[1] = std::fma(q2[d], kd1, s2[1]); s2[2] = std::fma(q2[d], kd2, s2[2]);
                        s3[0] = std::fma(q3[d], kd0, s3[0]); s3[1] = std::fma(q3[d], kd1, s3[1]); s3[2] = std::fma(q3[d], kd2, s3[2]);
                    }
                    for (int j = 0; j < 3; ++j)
                    {
                        S[static_cast<std::size_t>(r + 0) * lds + k + j] = s0[j] * scale;
                        S[static_cast<std::size_t>(r + 1) * lds + k + j] = s1[j] * scale;
                        S[static_cast<std::size_t>(r + 2) * lds + k + j] = s2[j] * scale;
                        S[static_cast<std::size_t>(r + 3) * lds + k + j] = s3[j] * scale;
                    }
                }
                for (; k < BK; ++k)
                {
                    const float *kp = K_ptrs[k];
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
                    int d = 0;
                    for (; d + 8 <= dim; d += 8)
                    {
                        const __m256 vk = _mm256_loadu_ps(kp + d);
                        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0 + d), vk, a0);
                        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1 + d), vk, a1);
                        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2 + d), vk, a2);
                        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3 + d), vk, a3);
                    }
                    float t[4] = {detail::hsumAVX2(a0), detail::hsumAVX2(a1), detail::hsumAVX2(a2), detail::hsumAVX2(a3)};
                    for (; d < dim; ++d)
                    {
                        const float kd = kp[d];
                        t[0] = std::fma(q0[d], kd, t[0]); t[1] = std::fma(q1[d], kd, t[1]);
                        t[2] = std::fma(q2[d], kd, t[2]); t[3] = std::fma(q3[d], kd, t[3]);
                    }
                    for (int ri = 0; ri < 4; ++ri)
                        S[static_cast<std::size_t>(r + ri) * lds + k] = t[ri] * scale;
                }
            }
            for (; r < M; ++r)
            {
                const float *qr = Q_ptrs[r];
                for (int k = 0; k < BK; ++k)
                {
                    const float *kp = K_ptrs[k];
                    __m256 a = _mm256_setzero_ps();
                    int d = 0;
                    for (; d + 8 <= dim; d += 8)
                        a = _mm256_fmadd_ps(_mm256_loadu_ps(qr + d), _mm256_loadu_ps(kp + d), a);
                    float s = detail::hsumAVX2(a);
                    for (; d < dim; ++d) s = std::fma(qr[d], kp[d], s);
                    S[static_cast<std::size_t>(r) * lds + k] = s * scale;
                }
            }
            return;
        }
#endif
        (void)isa;
        for (int r = 0; r < M; ++r)
        {
            const float *qr = Q_ptrs[r];
            for (int k = 0; k < BK; ++k)
            {
                const float *kp = K_ptrs[k];
                float s = 0.0f;
                for (int d = 0; d < dim; ++d)
                    s = std::fma(qr[d], kp[d], s);
                S[static_cast<std::size_t>(r) * lds + k] = s * scale;
            }
        }
    }

    /**
     * @brief Vectorized online softmax + register-blocked `O[M, D] += P[M, BK] * V[BK, D]`
     *        for AVX-512 (6 rows x 32 dims in ZMMs) and AVX2 (4 rows x 16 dims in YMMs).
     */
    inline void onlineSoftmaxAndAccumVFP32(
        ISALevel isa,
        float *S,
        int lds,
        int M,
        int BK,
        int key_base_pos,
        const int *row_max_key_pos,
        const int *row_min_key_pos,
        float *row_max,
        float *row_sum,
        const float *const *V_ptrs,
        float *O,
        int ldo,
        int dim) noexcept
    {
        (void)isa;
        const float neg_inf = -std::numeric_limits<float>::infinity();

        // Phase A: Online softmax per row (convert S[r, 0..BK) in-place to probabilities P[r, 0..BK) and rescale O).
        bool any_row_active = false;
        for (int r = 0; r < M; ++r)
        {
            float *s_row = S + static_cast<std::size_t>(r) * lds;
            const int min_k = row_min_key_pos ? std::max(0, row_min_key_pos[r] - key_base_pos) : 0;
            const int max_k_excl = row_max_key_pos ? std::min(BK, row_max_key_pos[r] - key_base_pos + 1) : BK;
            if (min_k >= max_k_excl)
            {
                std::memset(s_row, 0, static_cast<std::size_t>(BK) * sizeof(float));
                continue;
            }
            any_row_active = true;
            for (int k = 0; k < min_k; ++k) s_row[k] = neg_inf;
            for (int k = max_k_excl; k < BK; ++k) s_row[k] = neg_inf;

            float block_max = neg_inf;
            int k = min_k;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                __m512 vm = _mm512_set1_ps(neg_inf);
                for (; k + 16 <= max_k_excl; k += 16)
                    vm = _mm512_max_ps(vm, _mm512_loadu_ps(s_row + k));
                block_max = _mm512_reduce_max_ps(vm);
            }
            else
#endif
#if defined(__AVX2__) && defined(__FMA__)
            if (isa >= ISALevel::AVX2)
            {
                __m256 vm = _mm256_set1_ps(neg_inf);
                for (; k + 8 <= max_k_excl; k += 8)
                    vm = _mm256_max_ps(vm, _mm256_loadu_ps(s_row + k));
                block_max = detail::hmaxAVX2(vm);
            }
#endif
            for (; k < max_k_excl; ++k)
                block_max = std::max(block_max, s_row[k]);

            const float old_max = row_max[r];
            const float new_max = std::max(old_max, block_max);
            const float prev_sum = row_sum[r];
            float alpha = 1.0f;
            if (new_max > old_max && prev_sum > 0.0f)
            {
                alpha = std::exp(old_max - new_max);
                float *o_row = O + static_cast<std::size_t>(r) * ldo;
                int d = 0;
#if defined(__AVX512F__)
                if (isa >= ISALevel::AVX512)
                {
                    const __m512 va = _mm512_set1_ps(alpha);
                    for (; d + 16 <= dim; d += 16)
                        _mm512_storeu_ps(o_row + d, _mm512_mul_ps(_mm512_loadu_ps(o_row + d), va));
                }
                else
#endif
#if defined(__AVX2__) && defined(__FMA__)
                if (isa >= ISALevel::AVX2)
                {
                    const __m256 va = _mm256_set1_ps(alpha);
                    for (; d + 8 <= dim; d += 8)
                        _mm256_storeu_ps(o_row + d, _mm256_mul_ps(_mm256_loadu_ps(o_row + d), va));
                }
#endif
                for (; d < dim; ++d)
                    o_row[d] *= alpha;
            }
            row_max[r] = new_max;

            float sum_add = 0.0f;
            for (int kk = 0; kk < min_k; ++kk) s_row[kk] = 0.0f;
            int kk = min_k;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                const __m512 vnm = _mm512_set1_ps(new_max);
                __m512 vs0 = _mm512_setzero_ps();
                __m512 vs1 = _mm512_setzero_ps();
                for (; kk + 32 <= max_k_excl; kk += 32)
                {
                    __m512 p0, p1;
                    detail::fastExpNonPosPairAVX512(
                        _mm512_sub_ps(_mm512_loadu_ps(s_row + kk), vnm),
                        _mm512_sub_ps(_mm512_loadu_ps(s_row + kk + 16), vnm), p0, p1);
                    _mm512_storeu_ps(s_row + kk, p0);
                    _mm512_storeu_ps(s_row + kk + 16, p1);
                    vs0 = _mm512_add_ps(vs0, p0);
                    vs1 = _mm512_add_ps(vs1, p1);
                }
                for (; kk + 16 <= max_k_excl; kk += 16)
                {
                    const __m512 p = detail::fastExpNonPosAVX512(_mm512_sub_ps(_mm512_loadu_ps(s_row + kk), vnm));
                    _mm512_storeu_ps(s_row + kk, p);
                    vs0 = _mm512_add_ps(vs0, p);
                }
                sum_add = _mm512_reduce_add_ps(_mm512_add_ps(vs0, vs1));
            }
            else
#endif
#if defined(__AVX2__) && defined(__FMA__)
            if (isa >= ISALevel::AVX2)
            {
                const __m256 vnm = _mm256_set1_ps(new_max);
                __m256 vs0 = _mm256_setzero_ps();
                __m256 vs1 = _mm256_setzero_ps();
                for (; kk + 16 <= max_k_excl; kk += 16)
                {
                    __m256 p0, p1;
                    detail::fastExpNonPosPairAVX2(
                        _mm256_sub_ps(_mm256_loadu_ps(s_row + kk), vnm),
                        _mm256_sub_ps(_mm256_loadu_ps(s_row + kk + 8), vnm), p0, p1);
                    _mm256_storeu_ps(s_row + kk, p0);
                    _mm256_storeu_ps(s_row + kk + 8, p1);
                    vs0 = _mm256_add_ps(vs0, p0);
                    vs1 = _mm256_add_ps(vs1, p1);
                }
                for (; kk + 8 <= max_k_excl; kk += 8)
                {
                    const __m256 p = detail::fastExpNonPosAVX2(_mm256_sub_ps(_mm256_loadu_ps(s_row + kk), vnm));
                    _mm256_storeu_ps(s_row + kk, p);
                    vs0 = _mm256_add_ps(vs0, p);
                }
                sum_add = detail::hsumAVX2(_mm256_add_ps(vs0, vs1));
            }
#endif
            for (; kk < max_k_excl; ++kk)
            {
                const float p = std::exp(s_row[kk] - new_max);
                s_row[kk] = p;
                sum_add += p;
            }
            for (int kz = max_k_excl; kz < BK; ++kz) s_row[kz] = 0.0f;
            row_sum[r] = std::fma(prev_sum, alpha, sum_add);
        }

        if (!any_row_active)
            return;

        // Phase B: Register-blocked O[M, dim] += P[M, BK] * V[BK, dim].
#if defined(__AVX512F__)
        if (isa >= ISALevel::AVX512)
        {
            int r = 0;
            for (; r + 6 <= M; r += 6)
            {
                const float *p0 = S + static_cast<std::size_t>(r + 0) * lds;
                const float *p1 = S + static_cast<std::size_t>(r + 1) * lds;
                const float *p2 = S + static_cast<std::size_t>(r + 2) * lds;
                const float *p3 = S + static_cast<std::size_t>(r + 3) * lds;
                const float *p4 = S + static_cast<std::size_t>(r + 4) * lds;
                const float *p5 = S + static_cast<std::size_t>(r + 5) * lds;
                float *o0 = O + static_cast<std::size_t>(r + 0) * ldo;
                float *o1 = O + static_cast<std::size_t>(r + 1) * ldo;
                float *o2 = O + static_cast<std::size_t>(r + 2) * ldo;
                float *o3 = O + static_cast<std::size_t>(r + 3) * ldo;
                float *o4 = O + static_cast<std::size_t>(r + 4) * ldo;
                float *o5 = O + static_cast<std::size_t>(r + 5) * ldo;
                int d = 0;
                for (; d + 32 <= dim; d += 32)
                {
                    __m512 c00 = _mm512_loadu_ps(o0 + d), c01 = _mm512_loadu_ps(o0 + d + 16);
                    __m512 c10 = _mm512_loadu_ps(o1 + d), c11 = _mm512_loadu_ps(o1 + d + 16);
                    __m512 c20 = _mm512_loadu_ps(o2 + d), c21 = _mm512_loadu_ps(o2 + d + 16);
                    __m512 c30 = _mm512_loadu_ps(o3 + d), c31 = _mm512_loadu_ps(o3 + d + 16);
                    __m512 c40 = _mm512_loadu_ps(o4 + d), c41 = _mm512_loadu_ps(o4 + d + 16);
                    __m512 c50 = _mm512_loadu_ps(o5 + d), c51 = _mm512_loadu_ps(o5 + d + 16);
                    for (int k = 0; k < BK; ++k)
                    {
                        const float *vk = V_ptrs[k] + d;
                        const __m512 v0 = _mm512_loadu_ps(vk);
                        const __m512 v1 = _mm512_loadu_ps(vk + 16);
                        __m512 wp = _mm512_set1_ps(p0[k]); c00 = _mm512_fmadd_ps(wp, v0, c00); c01 = _mm512_fmadd_ps(wp, v1, c01);
                        wp = _mm512_set1_ps(p1[k]); c10 = _mm512_fmadd_ps(wp, v0, c10); c11 = _mm512_fmadd_ps(wp, v1, c11);
                        wp = _mm512_set1_ps(p2[k]); c20 = _mm512_fmadd_ps(wp, v0, c20); c21 = _mm512_fmadd_ps(wp, v1, c21);
                        wp = _mm512_set1_ps(p3[k]); c30 = _mm512_fmadd_ps(wp, v0, c30); c31 = _mm512_fmadd_ps(wp, v1, c31);
                        wp = _mm512_set1_ps(p4[k]); c40 = _mm512_fmadd_ps(wp, v0, c40); c41 = _mm512_fmadd_ps(wp, v1, c41);
                        wp = _mm512_set1_ps(p5[k]); c50 = _mm512_fmadd_ps(wp, v0, c50); c51 = _mm512_fmadd_ps(wp, v1, c51);
                    }
                    _mm512_storeu_ps(o0 + d, c00); _mm512_storeu_ps(o0 + d + 16, c01);
                    _mm512_storeu_ps(o1 + d, c10); _mm512_storeu_ps(o1 + d + 16, c11);
                    _mm512_storeu_ps(o2 + d, c20); _mm512_storeu_ps(o2 + d + 16, c21);
                    _mm512_storeu_ps(o3 + d, c30); _mm512_storeu_ps(o3 + d + 16, c31);
                    _mm512_storeu_ps(o4 + d, c40); _mm512_storeu_ps(o4 + d + 16, c41);
                    _mm512_storeu_ps(o5 + d, c50); _mm512_storeu_ps(o5 + d + 16, c51);
                }
                for (; d < dim; ++d)
                {
                    float c0 = o0[d], c1 = o1[d], c2 = o2[d], c3 = o3[d], c4 = o4[d], c5 = o5[d];
                    for (int k = 0; k < BK; ++k)
                    {
                        const float vd = V_ptrs[k][d];
                        c0 = std::fma(p0[k], vd, c0); c1 = std::fma(p1[k], vd, c1); c2 = std::fma(p2[k], vd, c2);
                        c3 = std::fma(p3[k], vd, c3); c4 = std::fma(p4[k], vd, c4); c5 = std::fma(p5[k], vd, c5);
                    }
                    o0[d] = c0; o1[d] = c1; o2[d] = c2; o3[d] = c3; o4[d] = c4; o5[d] = c5;
                }
            }
            for (; r < M; ++r)
            {
                const float *pr = S + static_cast<std::size_t>(r) * lds;
                float *orr = O + static_cast<std::size_t>(r) * ldo;
                int d = 0;
                for (; d + 32 <= dim; d += 32)
                {
                    __m512 c0 = _mm512_loadu_ps(orr + d), c1 = _mm512_loadu_ps(orr + d + 16);
                    for (int k = 0; k < BK; ++k)
                    {
                        const __m512 wp = _mm512_set1_ps(pr[k]);
                        c0 = _mm512_fmadd_ps(wp, _mm512_loadu_ps(V_ptrs[k] + d), c0);
                        c1 = _mm512_fmadd_ps(wp, _mm512_loadu_ps(V_ptrs[k] + d + 16), c1);
                    }
                    _mm512_storeu_ps(orr + d, c0); _mm512_storeu_ps(orr + d + 16, c1);
                }
                for (; d < dim; ++d)
                {
                    float c = orr[d];
                    for (int k = 0; k < BK; ++k) c = std::fma(pr[k], V_ptrs[k][d], c);
                    orr[d] = c;
                }
            }
            return;
        }
#endif
#if defined(__AVX2__) && defined(__FMA__)
        if (isa >= ISALevel::AVX2)
        {
            int r = 0;
            for (; r + 4 <= M; r += 4)
            {
                const float *p0 = S + static_cast<std::size_t>(r + 0) * lds;
                const float *p1 = S + static_cast<std::size_t>(r + 1) * lds;
                const float *p2 = S + static_cast<std::size_t>(r + 2) * lds;
                const float *p3 = S + static_cast<std::size_t>(r + 3) * lds;
                float *o0 = O + static_cast<std::size_t>(r + 0) * ldo;
                float *o1 = O + static_cast<std::size_t>(r + 1) * ldo;
                float *o2 = O + static_cast<std::size_t>(r + 2) * ldo;
                float *o3 = O + static_cast<std::size_t>(r + 3) * ldo;
                int d = 0;
                for (; d + 16 <= dim; d += 16)
                {
                    __m256 c00 = _mm256_loadu_ps(o0 + d), c01 = _mm256_loadu_ps(o0 + d + 8);
                    __m256 c10 = _mm256_loadu_ps(o1 + d), c11 = _mm256_loadu_ps(o1 + d + 8);
                    __m256 c20 = _mm256_loadu_ps(o2 + d), c21 = _mm256_loadu_ps(o2 + d + 8);
                    __m256 c30 = _mm256_loadu_ps(o3 + d), c31 = _mm256_loadu_ps(o3 + d + 8);
                    for (int k = 0; k < BK; ++k)
                    {
                        const float *vk = V_ptrs[k] + d;
                        const __m256 v0 = _mm256_loadu_ps(vk);
                        const __m256 v1 = _mm256_loadu_ps(vk + 8);
                        __m256 wp = _mm256_set1_ps(p0[k]); c00 = _mm256_fmadd_ps(wp, v0, c00); c01 = _mm256_fmadd_ps(wp, v1, c01);
                        wp = _mm256_set1_ps(p1[k]); c10 = _mm256_fmadd_ps(wp, v0, c10); c11 = _mm256_fmadd_ps(wp, v1, c11);
                        wp = _mm256_set1_ps(p2[k]); c20 = _mm256_fmadd_ps(wp, v0, c20); c21 = _mm256_fmadd_ps(wp, v1, c21);
                        wp = _mm256_set1_ps(p3[k]); c30 = _mm256_fmadd_ps(wp, v0, c30); c31 = _mm256_fmadd_ps(wp, v1, c31);
                    }
                    _mm256_storeu_ps(o0 + d, c00); _mm256_storeu_ps(o0 + d + 8, c01);
                    _mm256_storeu_ps(o1 + d, c10); _mm256_storeu_ps(o1 + d + 8, c11);
                    _mm256_storeu_ps(o2 + d, c20); _mm256_storeu_ps(o2 + d + 8, c21);
                    _mm256_storeu_ps(o3 + d, c30); _mm256_storeu_ps(o3 + d + 8, c31);
                }
                for (; d < dim; ++d)
                {
                    float c0 = o0[d], c1 = o1[d], c2 = o2[d], c3 = o3[d];
                    for (int k = 0; k < BK; ++k)
                    {
                        const float vd = V_ptrs[k][d];
                        c0 = std::fma(p0[k], vd, c0); c1 = std::fma(p1[k], vd, c1);
                        c2 = std::fma(p2[k], vd, c2); c3 = std::fma(p3[k], vd, c3);
                    }
                    o0[d] = c0; o1[d] = c1; o2[d] = c2; o3[d] = c3;
                }
            }
            for (; r < M; ++r)
            {
                const float *pr = S + static_cast<std::size_t>(r) * lds;
                float *orr = O + static_cast<std::size_t>(r) * ldo;
                int d = 0;
                for (; d + 16 <= dim; d += 16)
                {
                    __m256 c0 = _mm256_loadu_ps(orr + d), c1 = _mm256_loadu_ps(orr + d + 8);
                    for (int k = 0; k < BK; ++k)
                    {
                        const __m256 wp = _mm256_set1_ps(pr[k]);
                        c0 = _mm256_fmadd_ps(wp, _mm256_loadu_ps(V_ptrs[k] + d), c0);
                        c1 = _mm256_fmadd_ps(wp, _mm256_loadu_ps(V_ptrs[k] + d + 8), c1);
                    }
                    _mm256_storeu_ps(orr + d, c0); _mm256_storeu_ps(orr + d + 8, c1);
                }
                for (; d < dim; ++d)
                {
                    float c = orr[d];
                    for (int k = 0; k < BK; ++k) c = std::fma(pr[k], V_ptrs[k][d], c);
                    orr[d] = c;
                }
            }
            return;
        }
#endif
        for (int r = 0; r < M; ++r)
        {
            const float *pr = S + static_cast<std::size_t>(r) * lds;
            float *orr = O + static_cast<std::size_t>(r) * ldo;
            for (int k = 0; k < BK; ++k)
            {
                const float w = pr[k];
                const float *vk = V_ptrs[k];
                for (int d = 0; d < dim; ++d)
                    orr[d] = std::fma(w, vk[d], orr[d]);
            }
        }
    }

    /**
     * @brief L1d-fused SIMD (AVX-512 / AVX2 / Scalar) attention step over ONE `(K_ptrs, V_ptrs)` tile (`BK <= 128`):
     *        processes `M` stacked rows in 24-row (divisible by both 6 for AVX-512 and 4 for AVX2!) L1d-resident
     *        sub-strips so `S_sub` (<= 12 KiB) stays 100% L1d-hot between QK, online softmax, and PV with ZERO heap scratch.
     */
    inline void fusedAttentionKVTileSIMD(
        ISALevel isa,
        const float *const *Q_ptrs,
        int M,
        const float *const *K_ptrs,
        const float *const *V_ptrs,
        int BK,
        int D_qk,
        int D_v,
        float scale,
        int key_base_pos,
        const int *row_max_key_pos,
        const int *row_min_key_pos,
        float *row_max,
        float *row_sum,
        float *O,
        int ldo) noexcept
    {
        if (M <= 0 || BK <= 0)
            return;
        alignas(64) float S_sub[24 * 128];
        for (int r0 = 0; r0 < M; r0 += 24)
        {
            const int mr = std::min(24, M - r0);
            const int *rmax_pos = row_max_key_pos ? (row_max_key_pos + r0) : nullptr;
            const int *rmin_pos = row_min_key_pos ? (row_min_key_pos + r0) : nullptr;
            if (rmax_pos || rmin_pos)
            {
                bool any_live = false;
                for (int i = 0; i < mr; ++i)
                {
                    const int lo_k = rmin_pos ? std::max(0, rmin_pos[i] - key_base_pos) : 0;
                    const int hi_k = rmax_pos ? std::min(BK, rmax_pos[i] - key_base_pos + 1) : BK;
                    if (lo_k < hi_k) { any_live = true; break; }
                }
                if (!any_live)
                    continue;
            }
            qkScoreTileFP32(isa, Q_ptrs + r0, mr, K_ptrs, BK, D_qk, scale, S_sub, BK);
            onlineSoftmaxAndAccumVFP32(
                isa, S_sub, BK, mr, BK, key_base_pos, rmax_pos, rmin_pos,
                row_max + r0, row_sum + r0, V_ptrs,
                O + static_cast<std::size_t>(r0) * static_cast<std::size_t>(ldo), ldo, D_v);
        }
    }

    /**
     * @brief Exact 0-ULP INT8 block-32 dot GEMM for DSv4 MXFP4 (`e2m1Twice in [-12, 12]`, `q in [-127, 127]`):
     *        `C_i32[M, N] = A_i8[M, 32] * B_i8[N, 32]^T`.
     *
     * Uses unsigned-shifted keys `u = B + 12 in [0, 24]` so AVX-512 VNNI (`_mm512_dpbusd_epi32`)
     * and AVX2 (`_mm256_maddubs_epi16` + `_mm256_madd_epi16`, max pair = 2*127*24 = 6,096 << 32,767!)
     * compute the EXACT signed INT32 inner product with zero overflow!
     *
     * @param q_sum Precomputed `[M]` sum of the 32 signed query bytes `sum_{i=0..31} A[r, i]`.
     * @param B_u8_plus12 `[N, 32]` unsigned bytes equal to `B_i8 + 12` (stride `b_stride >= 32`).
     */
    inline void gemmINT8Block32ExactSIMD(
        ISALevel isa,
        const std::int8_t *A_i8,
        std::size_t a_stride,
        const std::int32_t *q_sum,
        int M,
        const std::uint8_t *B_u8_plus12,
        std::size_t b_stride,
        int N,
        std::int32_t *C_i32,
        int ldc) noexcept
    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512VL__)
        if (isa >= ISALevel::AVX512 && cpu_supports_avx512_vnni())
        {
            const __m256i vzero = _mm256_setzero_si256();
            const __m512i vz512 = _mm512_setzero_si512();
            // Vectorized 4-key horizontal sum from two 512-bit dpbusd outputs (each holding 2 keys of 8x int32).
            auto hsum4From2x512 = [](const __m512i p01, const __m512i p23) noexcept -> __m128i {
                const __m256i v0 = _mm512_castsi512_si256(p01);
                const __m256i v1 = _mm512_extracti64x4_epi64(p01, 1);
                const __m256i v2 = _mm512_castsi512_si256(p23);
                const __m256i v3 = _mm512_extracti64x4_epi64(p23, 1);
                __m128 c0 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1)));
                __m128 c1 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1)));
                __m128 c2 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(v2), _mm256_extracti128_si256(v2, 1)));
                __m128 c3 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(v3), _mm256_extracti128_si256(v3, 1)));
                _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
                return _mm_add_epi32(
                    _mm_add_epi32(_mm_castps_si128(c0), _mm_castps_si128(c1)),
                    _mm_add_epi32(_mm_castps_si128(c2), _mm_castps_si128(c3)));
            };
            const bool packed_b = (b_stride == 32u);
            auto loadPair512 = [&](int k) noexcept -> __m512i {
                if (packed_b)
                    return _mm512_loadu_si512(B_u8_plus12 + static_cast<std::size_t>(k) * 32u);
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(B_u8_plus12 + static_cast<std::size_t>(k + 0) * b_stride));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(B_u8_plus12 + static_cast<std::size_t>(k + 1) * b_stride));
                return _mm512_inserti64x4(_mm512_castsi256_si512(b0), b1, 1);
            };
            int r = 0;
            for (; r + 6 <= M; r += 6)
            {
                const __m512i a0 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r + 0) * a_stride)));
                const __m512i a1 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r + 1) * a_stride)));
                const __m512i a2 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r + 2) * a_stride)));
                const __m512i a3 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r + 3) * a_stride)));
                const __m512i a4 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r + 4) * a_stride)));
                const __m512i a5 = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r + 5) * a_stride)));
                const __m128i vc0 = _mm_set1_epi32(12 * q_sum[r + 0]);
                const __m128i vc1 = _mm_set1_epi32(12 * q_sum[r + 1]);
                const __m128i vc2 = _mm_set1_epi32(12 * q_sum[r + 2]);
                const __m128i vc3 = _mm_set1_epi32(12 * q_sum[r + 3]);
                const __m128i vc4 = _mm_set1_epi32(12 * q_sum[r + 4]);
                const __m128i vc5 = _mm_set1_epi32(12 * q_sum[r + 5]);
                std::int32_t *cr0 = C_i32 + static_cast<std::size_t>(r + 0) * ldc;
                std::int32_t *cr1 = C_i32 + static_cast<std::size_t>(r + 1) * ldc;
                std::int32_t *cr2 = C_i32 + static_cast<std::size_t>(r + 2) * ldc;
                std::int32_t *cr3 = C_i32 + static_cast<std::size_t>(r + 3) * ldc;
                std::int32_t *cr4 = C_i32 + static_cast<std::size_t>(r + 4) * ldc;
                std::int32_t *cr5 = C_i32 + static_cast<std::size_t>(r + 5) * ldc;
                int k = 0;
                for (; k + 4 <= N; k += 4)
                {
                    const __m512i b01 = loadPair512(k + 0);
                    const __m512i b23 = loadPair512(k + 2);
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr0 + k), _mm_sub_epi32(hsum4From2x512(_mm512_dpbusd_epi32(vz512, b01, a0), _mm512_dpbusd_epi32(vz512, b23, a0)), vc0));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr1 + k), _mm_sub_epi32(hsum4From2x512(_mm512_dpbusd_epi32(vz512, b01, a1), _mm512_dpbusd_epi32(vz512, b23, a1)), vc1));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr2 + k), _mm_sub_epi32(hsum4From2x512(_mm512_dpbusd_epi32(vz512, b01, a2), _mm512_dpbusd_epi32(vz512, b23, a2)), vc2));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr3 + k), _mm_sub_epi32(hsum4From2x512(_mm512_dpbusd_epi32(vz512, b01, a3), _mm512_dpbusd_epi32(vz512, b23, a3)), vc3));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr4 + k), _mm_sub_epi32(hsum4From2x512(_mm512_dpbusd_epi32(vz512, b01, a4), _mm512_dpbusd_epi32(vz512, b23, a4)), vc4));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr5 + k), _mm_sub_epi32(hsum4From2x512(_mm512_dpbusd_epi32(vz512, b01, a5), _mm512_dpbusd_epi32(vz512, b23, a5)), vc5));
                }
                for (; k < N; ++k)
                {
                    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(B_u8_plus12 + static_cast<std::size_t>(k) * b_stride));
                    auto dot1 = [&](const __m512i a_dup, std::int32_t corr) noexcept -> std::int32_t {
                        const __m256i p = _mm256_dpbusd_epi32(vzero, b, _mm512_castsi512_si256(a_dup));
                        __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                        s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
                        s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
                        return _mm_cvtsi128_si32(s) - corr;
                    };
                    cr0[k] = dot1(a0, 12 * q_sum[r + 0]); cr1[k] = dot1(a1, 12 * q_sum[r + 1]);
                    cr2[k] = dot1(a2, 12 * q_sum[r + 2]); cr3[k] = dot1(a3, 12 * q_sum[r + 3]);
                    cr4[k] = dot1(a4, 12 * q_sum[r + 4]); cr5[k] = dot1(a5, 12 * q_sum[r + 5]);
                }
            }
            for (; r < M; ++r)
            {
                const __m512i a_dup = _mm512_broadcast_i64x4(_mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r) * a_stride)));
                const __m128i vc = _mm_set1_epi32(12 * q_sum[r]);
                std::int32_t *cr = C_i32 + static_cast<std::size_t>(r) * ldc;
                int k = 0;
                for (; k + 4 <= N; k += 4)
                {
                    const __m512i b01 = loadPair512(k + 0);
                    const __m512i b23 = loadPair512(k + 2);
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr + k),
                        _mm_sub_epi32(hsum4From2x512(_mm512_dpbusd_epi32(vz512, b01, a_dup), _mm512_dpbusd_epi32(vz512, b23, a_dup)), vc));
                }
                const __m256i a = _mm512_castsi512_si256(a_dup);
                const std::int32_t corr = 12 * q_sum[r];
                for (; k < N; ++k)
                {
                    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(B_u8_plus12 + static_cast<std::size_t>(k) * b_stride));
                    const __m256i p = _mm256_dpbusd_epi32(vzero, b, a);
                    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
                    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
                    cr[k] = _mm_cvtsi128_si32(s) - corr;
                }
            }
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256i ones16 = _mm256_set1_epi16(1);
            auto hsum256 = [](const __m256i v) noexcept -> std::int32_t {
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
                s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
                return _mm_cvtsi128_si32(s);
            };
            auto hsum4_256 = [](const __m256i v0, const __m256i v1, const __m256i v2, const __m256i v3) noexcept -> __m128i {
                __m128 c0 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(v0), _mm256_extracti128_si256(v0, 1)));
                __m128 c1 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(v1), _mm256_extracti128_si256(v1, 1)));
                __m128 c2 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(v2), _mm256_extracti128_si256(v2, 1)));
                __m128 c3 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(v3), _mm256_extracti128_si256(v3, 1)));
                _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
                return _mm_add_epi32(
                    _mm_add_epi32(_mm_castps_si128(c0), _mm_castps_si128(c1)),
                    _mm_add_epi32(_mm_castps_si128(c2), _mm_castps_si128(c3)));
            };
            int r = 0;
            for (; r + 4 <= M; r += 4)
            {
                const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r + 0) * a_stride));
                const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r + 1) * a_stride));
                const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r + 2) * a_stride));
                const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r + 3) * a_stride));
                const __m128i vc0 = _mm_set1_epi32(12 * q_sum[r + 0]);
                const __m128i vc1 = _mm_set1_epi32(12 * q_sum[r + 1]);
                const __m128i vc2 = _mm_set1_epi32(12 * q_sum[r + 2]);
                const __m128i vc3 = _mm_set1_epi32(12 * q_sum[r + 3]);
                std::int32_t *cr0 = C_i32 + static_cast<std::size_t>(r + 0) * ldc;
                std::int32_t *cr1 = C_i32 + static_cast<std::size_t>(r + 1) * ldc;
                std::int32_t *cr2 = C_i32 + static_cast<std::size_t>(r + 2) * ldc;
                std::int32_t *cr3 = C_i32 + static_cast<std::size_t>(r + 3) * ldc;
                int k = 0;
                for (; k + 4 <= N; k += 4)
                {
                    const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(B_u8_plus12 + static_cast<std::size_t>(k + 0) * b_stride));
                    const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(B_u8_plus12 + static_cast<std::size_t>(k + 1) * b_stride));
                    const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(B_u8_plus12 + static_cast<std::size_t>(k + 2) * b_stride));
                    const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(B_u8_plus12 + static_cast<std::size_t>(k + 3) * b_stride));
                    // maddubs: unsigned b in [0,24] * signed a in [-127,127] -> max 2*24*127 = 6,096 << 32,767 (exact!).
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr0 + k), _mm_sub_epi32(hsum4_256(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b0, a0), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b1, a0), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b2, a0), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b3, a0), ones16)), vc0));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr1 + k), _mm_sub_epi32(hsum4_256(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b0, a1), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b1, a1), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b2, a1), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b3, a1), ones16)), vc1));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr2 + k), _mm_sub_epi32(hsum4_256(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b0, a2), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b1, a2), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b2, a2), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b3, a2), ones16)), vc2));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(cr3 + k), _mm_sub_epi32(hsum4_256(
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b0, a3), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b1, a3), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b2, a3), ones16),
                        _mm256_madd_epi16(_mm256_maddubs_epi16(b3, a3), ones16)), vc3));
                }
                const std::int32_t c0 = 12 * q_sum[r + 0], c1 = 12 * q_sum[r + 1], c2 = 12 * q_sum[r + 2], c3 = 12 * q_sum[r + 3];
                for (; k < N; ++k)
                {
                    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(B_u8_plus12 + static_cast<std::size_t>(k) * b_stride));
                    cr0[k] = hsum256(_mm256_madd_epi16(_mm256_maddubs_epi16(b, a0), ones16)) - c0;
                    cr1[k] = hsum256(_mm256_madd_epi16(_mm256_maddubs_epi16(b, a1), ones16)) - c1;
                    cr2[k] = hsum256(_mm256_madd_epi16(_mm256_maddubs_epi16(b, a2), ones16)) - c2;
                    cr3[k] = hsum256(_mm256_madd_epi16(_mm256_maddubs_epi16(b, a3), ones16)) - c3;
                }
            }
            for (; r < M; ++r)
            {
                const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(A_i8 + static_cast<std::size_t>(r) * a_stride));
                const std::int32_t corr = 12 * q_sum[r];
                std::int32_t *cr = C_i32 + static_cast<std::size_t>(r) * ldc;
                for (int k = 0; k < N; ++k)
                {
                    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(B_u8_plus12 + static_cast<std::size_t>(k) * b_stride));
                    cr[k] = hsum256(_mm256_madd_epi16(_mm256_maddubs_epi16(b, a), ones16)) - corr;
                }
            }
            return;
        }
#endif
        (void)isa;
        for (int r = 0; r < M; ++r)
        {
            const std::int8_t *ar = A_i8 + static_cast<std::size_t>(r) * a_stride;
            const std::int32_t corr = 12 * q_sum[r];
            for (int k = 0; k < N; ++k)
            {
                const std::uint8_t *bk = B_u8_plus12 + static_cast<std::size_t>(k) * b_stride;
                std::int32_t acc = 0;
                for (int i = 0; i < 32; ++i)
                    acc += static_cast<std::int32_t>(bk[i]) * static_cast<std::int32_t>(ar[i]);
                C_i32[static_cast<std::size_t>(r) * ldc + k] = acc - corr;
            }
        }
    }

    /**
     * @brief Exact INT8 signed-signed dot GEMM for `K = 128` (`QFN` 2-Slice Q8 screener):
     *        `C_i32[M, N] = A_i8[M, 128] * B_i8[N, 128]^T`.
     *
     * Uses unsigned-shifted `B_u8 = B_i8 + 128` (and precomputed `q_sum[r] = sum(A[r])`) on
     * AVX-512 VNNI (`vpdpbusd`) and AVX2 (`maddubs` with `|a| <= 127, u in [0, 255]` -> note
     * `2 * 127 * 255 = 64,770` can exceed INT16, so AVX2 uses exact `_mm256_sign_epi8` trick:
     * `|b| * sign(a, b)` where `|b| <= 127`, `2 * 127 * 127 = 32,258 <= 32,767`, ZERO overflow!!).
     */
    inline void gemmINT8Dim128ExactSIMD(
        ISALevel isa,
        const std::int8_t *A_i8,
        std::size_t a_stride,
        const std::int32_t *q_sum,
        int M,
        const std::int8_t *B_i8,
        std::size_t b_stride,
        int N,
        std::int32_t *C_i32,
        int ldc) noexcept
    {
#if defined(__AVX512F__) && defined(__AVX512VNNI__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512 && cpu_supports_avx512_vnni())
        {
            const __m512i v128 = _mm512_set1_epi8(static_cast<char>(0x80u));
            const __m512i vz = _mm512_setzero_si512();
            auto hsum4I32 = [](__m512i v0, __m512i v1, __m512i v2, __m512i v3) noexcept -> __m128i {
                const __m256i b0 = _mm256_add_epi32(_mm512_castsi512_si256(v0), _mm512_extracti32x8_epi32(v0, 1));
                const __m256i b1 = _mm256_add_epi32(_mm512_castsi512_si256(v1), _mm512_extracti32x8_epi32(v1, 1));
                const __m256i b2 = _mm256_add_epi32(_mm512_castsi512_si256(v2), _mm512_extracti32x8_epi32(v2, 1));
                const __m256i b3 = _mm256_add_epi32(_mm512_castsi512_si256(v3), _mm512_extracti32x8_epi32(v3, 1));
                __m128 c0 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(b0), _mm256_extracti128_si256(b0, 1)));
                __m128 c1 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(b1), _mm256_extracti128_si256(b1, 1)));
                __m128 c2 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(b2), _mm256_extracti128_si256(b2, 1)));
                __m128 c3 = _mm_castsi128_ps(_mm_add_epi32(_mm256_castsi256_si128(b3), _mm256_extracti128_si256(b3, 1)));
                _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
                return _mm_add_epi32(
                    _mm_add_epi32(_mm_castps_si128(c0), _mm_castps_si128(c1)),
                    _mm_add_epi32(_mm_castps_si128(c2), _mm_castps_si128(c3)));
            };
            int r = 0;
            for (; r + 4 <= M; r += 4)
            {
                const __m512i a0_lo = _mm512_loadu_si512(A_i8 + static_cast<std::size_t>(r + 0) * a_stride);
                const __m512i a0_hi = _mm512_loadu_si512(A_i8 + static_cast<std::size_t>(r + 0) * a_stride + 64);
                const __m512i a1_lo = _mm512_loadu_si512(A_i8 + static_cast<std::size_t>(r + 1) * a_stride);
                const __m512i a1_hi = _mm512_loadu_si512(A_i8 + static_cast<std::size_t>(r + 1) * a_stride + 64);
                const __m512i a2_lo = _mm512_loadu_si512(A_i8 + static_cast<std::size_t>(r + 2) * a_stride);
                const __m512i a2_hi = _mm512_loadu_si512(A_i8 + static_cast<std::size_t>(r + 2) * a_stride + 64);
                const __m512i a3_lo = _mm512_loadu_si512(A_i8 + static_cast<std::size_t>(r + 3) * a_stride);
                const __m512i a3_hi = _mm512_loadu_si512(A_i8 + static_cast<std::size_t>(r + 3) * a_stride + 64);
                const __m128i vc0 = _mm_set1_epi32(128 * q_sum[r + 0]);
                const __m128i vc1 = _mm_set1_epi32(128 * q_sum[r + 1]);
                const __m128i vc2 = _mm_set1_epi32(128 * q_sum[r + 2]);
                const __m128i vc3 = _mm_set1_epi32(128 * q_sum[r + 3]);
                int k = 0;
                for (; k + 4 <= N; k += 4)
                {
                    const __m512i b0_lo = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k + 0) * b_stride), v128);
                    const __m512i b0_hi = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k + 0) * b_stride + 64), v128);
                    const __m512i b1_lo = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k + 1) * b_stride), v128);
                    const __m512i b1_hi = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k + 1) * b_stride + 64), v128);
                    const __m512i b2_lo = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k + 2) * b_stride), v128);
                    const __m512i b2_hi = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k + 2) * b_stride + 64), v128);
                    const __m512i b3_lo = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k + 3) * b_stride), v128);
                    const __m512i b3_hi = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k + 3) * b_stride + 64), v128);
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(C_i32 + static_cast<std::size_t>(r + 0) * ldc + k),
                        _mm_sub_epi32(hsum4I32(
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b0_lo, a0_lo), b0_hi, a0_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b1_lo, a0_lo), b1_hi, a0_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b2_lo, a0_lo), b2_hi, a0_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b3_lo, a0_lo), b3_hi, a0_hi)), vc0));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(C_i32 + static_cast<std::size_t>(r + 1) * ldc + k),
                        _mm_sub_epi32(hsum4I32(
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b0_lo, a1_lo), b0_hi, a1_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b1_lo, a1_lo), b1_hi, a1_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b2_lo, a1_lo), b2_hi, a1_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b3_lo, a1_lo), b3_hi, a1_hi)), vc1));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(C_i32 + static_cast<std::size_t>(r + 2) * ldc + k),
                        _mm_sub_epi32(hsum4I32(
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b0_lo, a2_lo), b0_hi, a2_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b1_lo, a2_lo), b1_hi, a2_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b2_lo, a2_lo), b2_hi, a2_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b3_lo, a2_lo), b3_hi, a2_hi)), vc2));
                    _mm_storeu_si128(reinterpret_cast<__m128i *>(C_i32 + static_cast<std::size_t>(r + 3) * ldc + k),
                        _mm_sub_epi32(hsum4I32(
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b0_lo, a3_lo), b0_hi, a3_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b1_lo, a3_lo), b1_hi, a3_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b2_lo, a3_lo), b2_hi, a3_hi),
                            _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b3_lo, a3_lo), b3_hi, a3_hi)), vc3));
                }
                const std::int32_t c0 = 128 * q_sum[r + 0], c1 = 128 * q_sum[r + 1];
                const std::int32_t c2 = 128 * q_sum[r + 2], c3 = 128 * q_sum[r + 3];
                for (; k < N; ++k)
                {
                    const __m512i b_lo = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k) * b_stride), v128);
                    const __m512i b_hi = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k) * b_stride + 64), v128);
                    C_i32[static_cast<std::size_t>(r + 0) * ldc + k] = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b_lo, a0_lo), b_hi, a0_hi)) - c0;
                    C_i32[static_cast<std::size_t>(r + 1) * ldc + k] = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b_lo, a1_lo), b_hi, a1_hi)) - c1;
                    C_i32[static_cast<std::size_t>(r + 2) * ldc + k] = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b_lo, a2_lo), b_hi, a2_hi)) - c2;
                    C_i32[static_cast<std::size_t>(r + 3) * ldc + k] = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b_lo, a3_lo), b_hi, a3_hi)) - c3;
                }
            }
            for (; r < M; ++r)
            {
                const __m512i a_lo = _mm512_loadu_si512(A_i8 + static_cast<std::size_t>(r) * a_stride);
                const __m512i a_hi = _mm512_loadu_si512(A_i8 + static_cast<std::size_t>(r) * a_stride + 64);
                const std::int32_t corr = 128 * q_sum[r];
                for (int k = 0; k < N; ++k)
                {
                    const __m512i b_lo = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k) * b_stride), v128);
                    const __m512i b_hi = _mm512_xor_si512(_mm512_loadu_si512(B_i8 + static_cast<std::size_t>(k) * b_stride + 64), v128);
                    C_i32[static_cast<std::size_t>(r) * ldc + k] =
                        _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(vz, b_lo, a_lo), b_hi, a_hi)) - corr;
                }
            }
            return;
        }
#endif
#if defined(__AVX2__)
        if (isa >= ISALevel::AVX2)
        {
            const __m256i ones16 = _mm256_set1_epi16(1);
            auto hsum256 = [](const __m256i v) noexcept -> std::int32_t {
                __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
                s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
                s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
                return _mm_cvtsi128_si32(s);
            };
            // Exact overflow-free signed-signed dot for |a|, |b| <= 127:
            // abs(b) in [0, 127], sign(a, b) in [-127, 127] -> max pair = 2*127*127 = 32,258 <= 32,767!
            for (int k = 0; k < N; ++k)
            {
                const std::int8_t *bk = B_i8 + static_cast<std::size_t>(k) * b_stride;
                const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bk + 0));
                const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bk + 32));
                const __m256i b2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bk + 64));
                const __m256i b3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(bk + 96));
                const __m256i ab0 = _mm256_abs_epi8(b0);
                const __m256i ab1 = _mm256_abs_epi8(b1);
                const __m256i ab2 = _mm256_abs_epi8(b2);
                const __m256i ab3 = _mm256_abs_epi8(b3);
                for (int r = 0; r < M; ++r)
                {
                    const std::int8_t *ar = A_i8 + static_cast<std::size_t>(r) * a_stride;
                    const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ar + 0));
                    const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ar + 32));
                    const __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ar + 64));
                    const __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(ar + 96));
                    __m256i acc = _mm256_madd_epi16(_mm256_maddubs_epi16(ab0, _mm256_sign_epi8(a0, b0)), ones16);
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ab1, _mm256_sign_epi8(a1, b1)), ones16));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ab2, _mm256_sign_epi8(a2, b2)), ones16));
                    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(ab3, _mm256_sign_epi8(a3, b3)), ones16));
                    C_i32[static_cast<std::size_t>(r) * ldc + k] = hsum256(acc);
                }
            }
            return;
        }
#endif
        (void)isa;
        (void)q_sum;
        for (int r = 0; r < M; ++r)
        {
            const std::int8_t *ar = A_i8 + static_cast<std::size_t>(r) * a_stride;
            for (int k = 0; k < N; ++k)
            {
                const std::int8_t *bk = B_i8 + static_cast<std::size_t>(k) * b_stride;
                std::int32_t acc = 0;
                for (int i = 0; i < 128; ++i)
                    acc += static_cast<std::int32_t>(ar[i]) * static_cast<std::int32_t>(bk[i]);
                C_i32[static_cast<std::size_t>(r) * ldc + k] = acc;
            }
        }
    }

} // namespace llaminar2::cpu::tiled_attention::simd
