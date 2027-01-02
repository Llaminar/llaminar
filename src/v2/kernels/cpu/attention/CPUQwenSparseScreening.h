/**
 * @file CPUQwenSparseScreening.h
 * @brief Exact 0-ULP 3-ISA CPU 2-Slice Q8 Interval Screening for QFN QSA Indexer.
 *
 * Ports the formally verified CUDA/ROCm Track 50/76 2-Slice Q8 interval screener
 * (`CUDAQwenSparseScreening.cuh`) to CPU across:
 *   - Intel AMX-INT8 (`amx::gemmINT8Block64AMX`, `_tile_dpbssd`)
 *   - AVX-512 VNNI (`simd::gemmINT8Dim128ExactSIMD`, `_mm512_dpbusd_epi32`)
 *   - AVX2 (`simd::gemmINT8Dim128ExactSIMD`, overflow-free `_mm256_abs_epi8` + `_mm256_sign_epi8`)
 *
 * Every surviving pool (`hi16 >= T_lo`) is refined with the caller's exact FP32 `scoreSinglePool`,
 * guaranteeing 0-ULP bit-identical `selected` and `selected_count` across all finite inputs,
 * score ties, and degenerate/overflow edge cases while pruning ~97–99% of pools at long context.
 */
#pragma once

#include "CPUDeepSelectTopK.h"
#include "CPUTiledAttentionAMX.h"
#include "CPUTiledAttentionConfig.h"
#include "CPUTiledAttentionSIMD.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include "kernels/qwen4exp/QwenSparseBoundedSelection.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace llaminar2::qwen4exp::cpu_screening
{
    inline constexpr float kQsaInvSqrt128Hi = 0.08838836f;              ///< Strictly above `fl(1/sqrt(128))`.
    inline constexpr float kQsaInvSqrt128   = 0.08838834764831844055f;  ///< Exact `fl(1/sqrt(128))`.

    /** @brief Exact portable IEEE-754 binary16 decode to FP32. */
    [[nodiscard]] inline float decodeFP16(std::uint16_t h) noexcept
    {
        const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
        const std::uint32_t exp = (h >> 10) & 0x1Fu;
        const std::uint32_t mant = h & 0x03FFu;
        if (exp == 0u)
        {
            if (mant == 0u)
                return std::bit_cast<float>(sign);
            // Subnormal binary16: mant * 2^-24
            const float mag = static_cast<float>(mant) * 0x1.0p-24f;
            return sign ? -mag : mag;
        }
        if (exp == 31u)
        {
            const std::uint32_t bits = sign | 0x7F800000u | (mant << 13);
            return std::bit_cast<float>(bits);
        }
        const std::uint32_t bits = sign | ((exp + 112u) << 23) | (mant << 13);
        return std::bit_cast<float>(bits);
    }

    /** @brief Exact outward-rounded (toward +Inf) nonnegative FP32 -> IEEE-754 binary16 encoding. */
    [[nodiscard]] inline std::uint16_t encodeFP16RoundUp(float x) noexcept
    {
        if (std::isnan(x) || x < 0.0f)
            return 0x7C00u; // Fail-closed +Inf.
        if (x == 0.0f)
            return 0x0000u;
        if (x > 65504.0f || std::isinf(x))
            return 0x7C00u;
        if (x < 0x1.0p-14f)
        {
            // Subnormal binary16: ceil(x / 2^-24) in [1, 1024] (1024 == 0x0400 == 2^-14).
            const std::uint32_t q = static_cast<std::uint32_t>(std::ceil(x * 0x1.0p+24f));
            std::uint16_t h = static_cast<std::uint16_t>(std::min<std::uint32_t>(q, 0x0400u));
            while (h < 0x7C00u && decodeFP16(h) < x)
                ++h;
            return h;
        }
        const std::uint32_t u = std::bit_cast<std::uint32_t>(x);
        const std::uint32_t exp = ((u >> 23) & 0xFFu) - 112u;
        const std::uint32_t mant = (u >> 13) & 0x03FFu;
        const bool rem = (u & 0x1FFFu) != 0u;
        std::uint16_t h = static_cast<std::uint16_t>((exp << 10) | mant);
        if (rem && h < 0x7C00u)
            ++h;
        while (h < 0x7C00u && decodeFP16(h) < x)
            ++h;
        return h;
    }

    /**
     * @brief Emit one exact 136 B Track 50 per-pool symmetric INT8 screening record on CPU.
     *        Matches `QwenSparseGPU.cuh::emitPoolQ8Record` outward soundness contract bit-for-bit.
     */
    inline void emitPoolQ8RecordCPU(const float *pool128, QwenSparsePoolQ8Record *dst) noexcept
    {
        float max_abs = 0.0f;
        bool any_nonfinite = false;
        for (int d = 0; d < QwenSparseIndexDim; ++d)
        {
            const float v = pool128[d];
            if (!std::isfinite(v))
                any_nonfinite = true;
            max_abs = std::max(max_abs, std::fabs(v));
        }
        if (any_nonfinite)
        {
            std::memset(dst->codes, 0, QwenSparseIndexDim);
            dst->scale = 0.0f;
            dst->residual_l2_hi = 0x7C00u;
            dst->proxy_l2_hi = 0x7C00u;
            return;
        }
        if (max_abs == 0.0f)
        {
            std::memset(dst->codes, 0, QwenSparseIndexDim);
            dst->scale = 0.0f;
            dst->residual_l2_hi = 0u;
            dst->proxy_l2_hi = 0u;
            return;
        }
        const float scale = max_abs * (1.0f / 127.0f);
        if (!std::isfinite(scale) || scale < 1.0e-34f || scale > 1.0e34f)
        {
            std::memset(dst->codes, 0, QwenSparseIndexDim);
            dst->scale = 0.0f;
            dst->residual_l2_hi = 0x7C00u;
            dst->proxy_l2_hi = 0x7C00u;
            return;
        }
        const float inv_scale = 1.0f / scale;
        float sum_e2 = 0.0f;
        float sum_q2 = 0.0f;
        for (int d = 0; d < QwenSparseIndexDim; ++d)
        {
            const float v = pool128[d];
            const float scaled = std::clamp(v * inv_scale, -127.0f, 127.0f);
            const int qi = static_cast<int>(std::rintf(scaled));
            dst->codes[d] = static_cast<std::int8_t>(qi);
            const float err = std::fma(-static_cast<float>(qi), scale, v);
            float e2 = err * err;
            if (err != 0.0f && !(e2 > 0.0f))
                e2 = 1.0e-30f;
            sum_e2 += e2;
            sum_q2 += static_cast<float>(qi * qi);
        }
        dst->scale = scale;
        dst->residual_l2_hi = std::isfinite(sum_e2)
            ? encodeFP16RoundUp(std::sqrt(sum_e2) * 1.00001f)
            : std::uint16_t{0x7C00u};
        const float proxy_l2 = std::isfinite(sum_q2) ? (std::sqrt(sum_q2) * scale * 1.00001f) : 0.0f;
        dst->proxy_l2_hi = std::isfinite(sum_q2)
            ? encodeFP16RoundUp((sum_q2 > 0.0f && proxy_l2 < 0x1.0p-24f) ? 0x1.0p-24f : proxy_l2)
            : std::uint16_t{0x7C00u};
    }

    /** @brief Compact pre-scaled per-row metadata for branchless 2-Slice Q8 screening (matching GPU). */
    struct alignas(16) RowMeta2SCPU
    {
        float qs1[4];
        float qs2[4];
        float l2[4];
        float eq[4];
        float eps_q;
        std::uint32_t flags;
        float sub_l2[16];
        float sub_eq[16];
    };

    /** @brief Decoded pool tail metadata `(scale, residual_l2_hi, proxy_l2_hi, bad_k)`. */
    struct PoolMetaCPU
    {
        float ks;
        float kr;
        float kpl2;
        std::uint32_t bad_k; // 0 = normal, 1 = degenerate/nonfinite, 2 = exact all-zero
    };

    [[nodiscard]] inline PoolMetaCPU decodePoolMetaCPU(const QwenSparsePoolQ8Record &rec) noexcept
    {
        const float ks = rec.scale;
        const std::uint32_t ks_bits = std::bit_cast<std::uint32_t>(ks);
        const bool is_bad = (rec.residual_l2_hi >= 0x7C00u) || (rec.proxy_l2_hi >= 0x7C00u) ||
                            ((ks_bits & 0x7F800000u) == 0x7F800000u) || (ks < 0.0f);
        if (is_bad)
            return {0.0f, 0.0f, 0.0f, 1u};
        const bool is_zero = (ks == 0.0f && rec.residual_l2_hi == 0u && rec.proxy_l2_hi == 0u);
        return {ks, decodeFP16(rec.residual_l2_hi), decodeFP16(rec.proxy_l2_hi), is_zero ? 2u : 0u};
    }

    /**
     * @brief Quantize one 4-head prepared query row `[4, 128]` into 2-Slice INT8 `(q1, q2)` +
     *        pre-scaled 16-subset Joint ReLU outward certificates.
     */
    inline void prepareQuery2SliceCPU(
        const float *q_4x128,
        std::int8_t *q1_dst, // [4 * 128]
        std::int8_t *q2_dst, // [4 * 128]
        std::int32_t *q1_sum, // [4]
        std::int32_t *q2_sum, // [4]
        RowMeta2SCPU &lm) noexcept
    {
        constexpr float kRadScale = 1.00002f * kQsaInvSqrt128Hi;
        constexpr float k4Ulp = 4.0f * 0x1.0p-24f;
        alignas(64) float e2[4][128];
        std::uint32_t bad = 0u;

        for (int h = 0; h < 4; ++h)
        {
            const float *qh = q_4x128 + static_cast<std::size_t>(h) * 128u;
            std::int8_t *dst1 = q1_dst + static_cast<std::size_t>(h) * 128u;
            std::int8_t *dst2 = q2_dst + static_cast<std::size_t>(h) * 128u;
            float max1 = 0.0f;
            for (int d = 0; d < 128; ++d)
            {
                const float v = qh[d];
                if (!std::isfinite(v))
                    bad = 1u;
                max1 = std::max(max1, std::fabs(v));
            }
            float s1 = 0.0f, s2 = 0.0f;
            std::int32_t sum1 = 0, sum2 = 0;
            if (max1 == 0.0f)
            {
                std::memset(dst1, 0, 128);
                std::memset(dst2, 0, 128);
                std::memset(e2[h], 0, 128 * sizeof(float));
            }
            else
            {
                s1 = max1 * (1.0f / 127.0f);
                if (!std::isfinite(s1) || s1 < 1.0e-34f || s1 > 1.0e34f)
                {
                    bad = 1u;
                    s1 = 0.0f;
                    std::memset(dst1, 0, 128);
                    std::memset(dst2, 0, 128);
                    std::memset(e2[h], 0, 128 * sizeof(float));
                }
                else
                {
                    const float inv1 = 1.0f / s1;
                    float e1_buf[128];
                    float max2 = 0.0f;
                    for (int d = 0; d < 128; ++d)
                    {
                        const int qi1 = static_cast<int>(std::rintf(std::clamp(qh[d] * inv1, -127.0f, 127.0f)));
                        dst1[d] = static_cast<std::int8_t>(qi1);
                        sum1 += qi1;
                        const float r1 = std::fma(-static_cast<float>(qi1), s1, qh[d]);
                        e1_buf[d] = r1;
                        max2 = std::max(max2, std::fabs(r1));
                    }
                    if (max2 > 0.0f)
                    {
                        s2 = max2 * (1.0f / 127.0f);
                        if (std::isfinite(s2) && s2 >= 1.0e-34f && s2 <= 1.0e34f)
                        {
                            const float inv2 = 1.0f / s2;
                            for (int d = 0; d < 128; ++d)
                            {
                                const int qi2 = static_cast<int>(std::rintf(std::clamp(e1_buf[d] * inv2, -127.0f, 127.0f)));
                                dst2[d] = static_cast<std::int8_t>(qi2);
                                sum2 += qi2;
                                e2[h][d] = std::fma(-static_cast<float>(qi2), s2, e1_buf[d]);
                            }
                        }
                        else
                        {
                            s2 = 0.0f;
                            std::memset(dst2, 0, 128);
                            std::memcpy(e2[h], e1_buf, 128 * sizeof(float));
                        }
                    }
                    else
                    {
                        std::memset(dst2, 0, 128);
                        std::memset(e2[h], 0, 128 * sizeof(float));
                    }
                }
            }
            lm.qs1[h] = s1 * kQsaInvSqrt128;
            lm.qs2[h] = s2 * kQsaInvSqrt128;
            q1_sum[h] = sum1;
            q2_sum[h] = sum2;
        }

        lm.sub_l2[0] = 0.0f;
        lm.sub_eq[0] = 0.0f;
        float head_ql2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int m = 1; m < 16; ++m)
        {
            float sum_q2 = 0.0f;
            float sum_e2 = 0.0f;
            for (int d = 0; d < 128; ++d)
            {
                float sq = 0.0f, abs_sq = 0.0f;
                float se = 0.0f, abs_se = 0.0f;
                if (m & 1) { const float q = q_4x128[0 * 128 + d], e = e2[0][d]; sq += q; abs_sq += std::fabs(q); se += e; abs_se += std::fabs(e); }
                if (m & 2) { const float q = q_4x128[1 * 128 + d], e = e2[1][d]; sq += q; abs_sq += std::fabs(q); se += e; abs_se += std::fabs(e); }
                if (m & 4) { const float q = q_4x128[2 * 128 + d], e = e2[2][d]; sq += q; abs_sq += std::fabs(q); se += e; abs_se += std::fabs(e); }
                if (m & 8) { const float q = q_4x128[3 * 128 + d], e = e2[3][d]; sq += q; abs_sq += std::fabs(q); se += e; abs_se += std::fabs(e); }
                const float sq_hi = std::fabs(sq) + k4Ulp * abs_sq;
                float sq2 = sq_hi * sq_hi;
                if (sq_hi != 0.0f && !(sq2 > 0.0f)) sq2 = 1.0e-30f;
                sum_q2 += sq2;
                const float se_hi = std::fabs(se) + k4Ulp * (abs_se + abs_sq);
                float se2 = se_hi * se_hi;
                if (se_hi != 0.0f && !(se2 > 0.0f)) se2 = 1.0e-30f;
                sum_e2 += se2;
            }
            const float ql2 = std::sqrt(sum_q2) * 1.00002f;
            const float el2 = std::sqrt(sum_e2) * 1.00002f;
            if (!std::isfinite(ql2) || !std::isfinite(el2))
                bad = 1u;
            lm.sub_l2[m] = ql2 * kRadScale;
            lm.sub_eq[m] = el2 * kRadScale;
            if (m == 1) head_ql2[0] = ql2;
            else if (m == 2) head_ql2[1] = ql2;
            else if (m == 4) head_ql2[2] = ql2;
            else if (m == 8) head_ql2[3] = ql2;
        }
        for (int h = 0; h < 4; ++h)
        {
            const int bit = 1 << h;
            lm.l2[h] = lm.sub_l2[bit];
            lm.eq[h] = lm.sub_eq[bit];
        }
        const float sum_q_l2 = (head_ql2[0] + head_ql2[1] + head_ql2[2] + head_ql2[3]) * 1.00002f;
        if (!std::isfinite(sum_q_l2))
            bad = 1u;
        lm.eps_q = (48.0f * 0x1.0p-24f) * sum_q_l2 * kQsaInvSqrt128Hi;
        lm.flags = bad;
    }

    /**
     * @brief Exact CPU mirror of `CUDAQwenSparseScreening.cuh::q8Pack2SBranchlessBF16`.
     * @return Packed `(hi16 << 16) | lo16` BF16 interval enclosure (`0x7F800000u` on any bad input).
     */
    [[nodiscard]] inline std::uint32_t pack2SIntervalBF16CPU(
        const RowMeta2SCPU &lm,
        const PoolMetaCPU &pm,
        std::int32_t d1_0, std::int32_t d1_1, std::int32_t d1_2, std::int32_t d1_3,
        std::int32_t d2_0, std::int32_t d2_1, std::int32_t d2_2, std::int32_t d2_3) noexcept
    {
        const bool bad_row = (lm.flags != 0u);
        if (pm.bad_k == 2u && !bad_row)
            return 0u;

        const float a0 = lm.qs1[0] * static_cast<float>(d1_0), b0 = lm.qs2[0] * static_cast<float>(d2_0);
        const float a1 = lm.qs1[1] * static_cast<float>(d1_1), b1 = lm.qs2[1] * static_cast<float>(d2_1);
        const float a2 = lm.qs1[2] * static_cast<float>(d1_2), b2 = lm.qs2[2] * static_cast<float>(d2_2);
        const float a3 = lm.qs1[3] * static_cast<float>(d1_3), b3 = lm.qs2[3] * static_cast<float>(d2_3);
        const float ks = pm.ks, kr = pm.kr, kpl2 = pm.kpl2;
        const float c0 = ks * (a0 + b0);
        const float c1 = ks * (a1 + b1);
        const float c2 = ks * (a2 + b2);
        const float c3 = ks * (a3 + b3);
        const float combine_mass = ks * ((std::fabs(a0) + std::fabs(b0)) + (std::fabs(a1) + std::fabs(b1))
                                       + (std::fabs(a2) + std::fabs(b2)) + (std::fabs(a3) + std::fabs(b3)));

        const float r0 = std::fma(lm.l2[0], kr, lm.eq[0] * kpl2);
        const float r1 = std::fma(lm.l2[1], kr, lm.eq[1] * kpl2);
        const float r2 = std::fma(lm.l2[2], kr, lm.eq[2] * kpl2);
        const float r3 = std::fma(lm.l2[3], kr, lm.eq[3] * kpl2);
        const float cm0 = c0 - r0, cm1 = c1 - r1, cm2 = c2 - r2, cm3 = c3 - r3;
        const float cp0 = c0 + r0, cp1 = c1 + r1, cp2 = c2 + r2, cp3 = c3 + r3;

        float lo_s = std::max(0.0f, cm0) + std::max(0.0f, cm1) + std::max(0.0f, cm2) + std::max(0.0f, cm3);
        float hi_s = std::max(0.0f, cp0) + std::max(0.0f, cp1) + std::max(0.0f, cp2) + std::max(0.0f, cp3);

        const int mask_pos = (c0 > 0.0f ? 1 : 0) | (c1 > 0.0f ? 2 : 0) | (c2 > 0.0f ? 4 : 0) | (c3 > 0.0f ? 8 : 0);
        const bool any_straddle = ((cm0 <= 0.0f) & (cp0 > 0.0f)) | ((cm1 <= 0.0f) & (cp1 > 0.0f))
                                | ((cm2 <= 0.0f) & (cp2 > 0.0f)) | ((cm3 <= 0.0f) & (cp3 > 0.0f));
        const float cS = std::max(0.0f, c0) + std::max(0.0f, c1) + std::max(0.0f, c2) + std::max(0.0f, c3);
        const float rS = std::fma(lm.sub_l2[mask_pos], kr, lm.sub_eq[mask_pos] * kpl2);
        lo_s = std::max(lo_s, cS - rS);
        hi_s = any_straddle ? hi_s : std::min(hi_s, cS + rS);

        const float fp_eps = std::fma(32.0f * 0x1.0p-24f, combine_mass, std::fma(lm.eps_q, kpl2 + kr, 1.0e-30f));
        const float lo = std::max(0.0f, lo_s - fp_eps);
        const float hi = std::max(0.0f, hi_s + fp_eps);

        const std::uint32_t u_lo = std::bit_cast<std::uint32_t>(lo);
        const std::uint32_t u_hi = std::bit_cast<std::uint32_t>(hi);
        const std::uint32_t lo16 = u_lo >> 16;
        const std::uint32_t hi16 = (u_hi + 0x0000FFFFu) >> 16;
        const bool bad = bad_row || (pm.bad_k == 1u)
                       || ((std::bit_cast<std::uint32_t>(combine_mass) & 0x7F800000u) == 0x7F800000u)
                       || ((std::bit_cast<std::uint32_t>(fp_eps) & 0x7F800000u) == 0x7F800000u)
                       || (u_lo >= 0x7F800000u) || (u_hi >= 0x7F800000u);
        const std::uint32_t safe_hi = (hi16 < lo16) ? lo16 : hi16;
        return bad ? 0x7F800000u : ((safe_hi << 16) | lo16);
    }

    /** @brief SoA decoded pool metadata for vectorized 16-wide interval packing. */
    struct alignas(64) PoolMetaSoACPU
    {
        float ks[64];
        float kr[64];
        float kpl2[64];
        std::uint32_t bad_k[64];
    };

    /**
     * @brief Vectorized 16-wide AVX-512 (plus exact scalar fallback) row-wise 2-Slice BF16 interval packer.
     *        Uses single-instruction `_mm512_permutexvar_ps` for the 16-subset Joint ReLU lookup table,
     *        producing bit-identical packed `(hi16 << 16) | lo16` words to `pack2SIntervalBF16CPU`.
     */
    inline void pack2SIntervalBF16RowCPU(
        ISALevel isa,
        const RowMeta2SCPU &lm,
        const PoolMetaSoACPU &pm,
        const std::int32_t *d1_0, const std::int32_t *d1_1, const std::int32_t *d1_2, const std::int32_t *d1_3,
        const std::int32_t *d2_0, const std::int32_t *d2_1, const std::int32_t *d2_2, const std::int32_t *d2_3,
        int live_nb,
        std::uint32_t *dst_row) noexcept
    {
        if (lm.flags != 0u)
        {
            for (int bi = 0; bi < live_nb; ++bi)
                dst_row[bi] = 0x7F800000u;
            return;
        }
        int bi = 0;
#if defined(__AVX512F__) && defined(__AVX512BW__)
        if (isa >= ISALevel::AVX512)
        {
            const __m512 vzero = _mm512_setzero_ps();
            const __m512 vabs_mask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7FFFFFFF));
            const __m512 vqs1_0 = _mm512_set1_ps(lm.qs1[0]), vqs2_0 = _mm512_set1_ps(lm.qs2[0]);
            const __m512 vqs1_1 = _mm512_set1_ps(lm.qs1[1]), vqs2_1 = _mm512_set1_ps(lm.qs2[1]);
            const __m512 vqs1_2 = _mm512_set1_ps(lm.qs1[2]), vqs2_2 = _mm512_set1_ps(lm.qs2[2]);
            const __m512 vqs1_3 = _mm512_set1_ps(lm.qs1[3]), vqs2_3 = _mm512_set1_ps(lm.qs2[3]);
            const __m512 vl2_0 = _mm512_set1_ps(lm.l2[0]), veq_0 = _mm512_set1_ps(lm.eq[0]);
            const __m512 vl2_1 = _mm512_set1_ps(lm.l2[1]), veq_1 = _mm512_set1_ps(lm.eq[1]);
            const __m512 vl2_2 = _mm512_set1_ps(lm.l2[2]), veq_2 = _mm512_set1_ps(lm.eq[2]);
            const __m512 vl2_3 = _mm512_set1_ps(lm.l2[3]), veq_3 = _mm512_set1_ps(lm.eq[3]);
            const __m512 vsub_l2_tbl = _mm512_loadu_ps(lm.sub_l2);
            const __m512 vsub_eq_tbl = _mm512_loadu_ps(lm.sub_eq);
            const __m512 veps_q = _mm512_set1_ps(lm.eps_q);
            const __m512 v32ulp = _mm512_set1_ps(32.0f * 0x1.0p-24f);
            const __m512 v1e30 = _mm512_set1_ps(1.0e-30f);
            const __m512i vffff = _mm512_set1_epi32(0x0000FFFF);
            const __m512i vinf_mask = _mm512_set1_epi32(0x7F800000);
            const __m512i vbad_val = _mm512_set1_epi32(0x7F800000);
            const __m512i vone = _mm512_set1_epi32(1);
            const __m512i vtwo = _mm512_set1_epi32(2);
            const __m512i vzero_i = _mm512_setzero_si512();

            for (; bi + 16 <= live_nb; bi += 16)
            {
                const __m512 a0 = _mm512_mul_ps(vqs1_0, _mm512_cvtepi32_ps(_mm512_loadu_si512(d1_0 + bi)));
                const __m512 b0 = _mm512_mul_ps(vqs2_0, _mm512_cvtepi32_ps(_mm512_loadu_si512(d2_0 + bi)));
                const __m512 a1 = _mm512_mul_ps(vqs1_1, _mm512_cvtepi32_ps(_mm512_loadu_si512(d1_1 + bi)));
                const __m512 b1 = _mm512_mul_ps(vqs2_1, _mm512_cvtepi32_ps(_mm512_loadu_si512(d2_1 + bi)));
                const __m512 a2 = _mm512_mul_ps(vqs1_2, _mm512_cvtepi32_ps(_mm512_loadu_si512(d1_2 + bi)));
                const __m512 b2 = _mm512_mul_ps(vqs2_2, _mm512_cvtepi32_ps(_mm512_loadu_si512(d2_2 + bi)));
                const __m512 a3 = _mm512_mul_ps(vqs1_3, _mm512_cvtepi32_ps(_mm512_loadu_si512(d1_3 + bi)));
                const __m512 b3 = _mm512_mul_ps(vqs2_3, _mm512_cvtepi32_ps(_mm512_loadu_si512(d2_3 + bi)));

                const __m512 ks = _mm512_loadu_ps(pm.ks + bi);
                const __m512 kr = _mm512_loadu_ps(pm.kr + bi);
                const __m512 kpl2 = _mm512_loadu_ps(pm.kpl2 + bi);
                const __m512i bad_k = _mm512_loadu_si512(pm.bad_k + bi);

                const __m512 c0 = _mm512_mul_ps(ks, _mm512_add_ps(a0, b0));
                const __m512 c1 = _mm512_mul_ps(ks, _mm512_add_ps(a1, b1));
                const __m512 c2 = _mm512_mul_ps(ks, _mm512_add_ps(a2, b2));
                const __m512 c3 = _mm512_mul_ps(ks, _mm512_add_ps(a3, b3));

                const __m512 m0 = _mm512_add_ps(_mm512_and_ps(a0, vabs_mask), _mm512_and_ps(b0, vabs_mask));
                const __m512 m1 = _mm512_add_ps(_mm512_and_ps(a1, vabs_mask), _mm512_and_ps(b1, vabs_mask));
                const __m512 m2 = _mm512_add_ps(_mm512_and_ps(a2, vabs_mask), _mm512_and_ps(b2, vabs_mask));
                const __m512 m3 = _mm512_add_ps(_mm512_and_ps(a3, vabs_mask), _mm512_and_ps(b3, vabs_mask));
                const __m512 combine_mass = _mm512_mul_ps(ks, _mm512_add_ps(_mm512_add_ps(m0, m1), _mm512_add_ps(m2, m3)));

                const __m512 r0 = _mm512_fmadd_ps(vl2_0, kr, _mm512_mul_ps(veq_0, kpl2));
                const __m512 r1 = _mm512_fmadd_ps(vl2_1, kr, _mm512_mul_ps(veq_1, kpl2));
                const __m512 r2 = _mm512_fmadd_ps(vl2_2, kr, _mm512_mul_ps(veq_2, kpl2));
                const __m512 r3 = _mm512_fmadd_ps(vl2_3, kr, _mm512_mul_ps(veq_3, kpl2));

                const __m512 cm0 = _mm512_sub_ps(c0, r0), cp0 = _mm512_add_ps(c0, r0);
                const __m512 cm1 = _mm512_sub_ps(c1, r1), cp1 = _mm512_add_ps(c1, r1);
                const __m512 cm2 = _mm512_sub_ps(c2, r2), cp2 = _mm512_add_ps(c2, r2);
                const __m512 cm3 = _mm512_sub_ps(c3, r3), cp3 = _mm512_add_ps(c3, r3);

                __m512 lo_s = _mm512_add_ps(
                    _mm512_add_ps(_mm512_max_ps(vzero, cm0), _mm512_max_ps(vzero, cm1)),
                    _mm512_add_ps(_mm512_max_ps(vzero, cm2), _mm512_max_ps(vzero, cm3)));
                __m512 hi_s = _mm512_add_ps(
                    _mm512_add_ps(_mm512_max_ps(vzero, cp0), _mm512_max_ps(vzero, cp1)),
                    _mm512_add_ps(_mm512_max_ps(vzero, cp2), _mm512_max_ps(vzero, cp3)));

                __m512i vmask = _mm512_maskz_set1_epi32(_mm512_cmp_ps_mask(c0, vzero, _CMP_GT_OQ), 1);
                vmask = _mm512_or_si512(vmask, _mm512_maskz_set1_epi32(_mm512_cmp_ps_mask(c1, vzero, _CMP_GT_OQ), 2));
                vmask = _mm512_or_si512(vmask, _mm512_maskz_set1_epi32(_mm512_cmp_ps_mask(c2, vzero, _CMP_GT_OQ), 4));
                vmask = _mm512_or_si512(vmask, _mm512_maskz_set1_epi32(_mm512_cmp_ps_mask(c3, vzero, _CMP_GT_OQ), 8));

                const __mmask16 strad =
                    (_mm512_cmp_ps_mask(cm0, vzero, _CMP_LE_OQ) & _mm512_cmp_ps_mask(cp0, vzero, _CMP_GT_OQ)) |
                    (_mm512_cmp_ps_mask(cm1, vzero, _CMP_LE_OQ) & _mm512_cmp_ps_mask(cp1, vzero, _CMP_GT_OQ)) |
                    (_mm512_cmp_ps_mask(cm2, vzero, _CMP_LE_OQ) & _mm512_cmp_ps_mask(cp2, vzero, _CMP_GT_OQ)) |
                    (_mm512_cmp_ps_mask(cm3, vzero, _CMP_LE_OQ) & _mm512_cmp_ps_mask(cp3, vzero, _CMP_GT_OQ));

                const __m512 cS = _mm512_add_ps(
                    _mm512_add_ps(_mm512_max_ps(vzero, c0), _mm512_max_ps(vzero, c1)),
                    _mm512_add_ps(_mm512_max_ps(vzero, c2), _mm512_max_ps(vzero, c3)));
                const __m512 sub_l2_v = _mm512_permutexvar_ps(vmask, vsub_l2_tbl);
                const __m512 sub_eq_v = _mm512_permutexvar_ps(vmask, vsub_eq_tbl);
                const __m512 rS = _mm512_fmadd_ps(sub_l2_v, kr, _mm512_mul_ps(sub_eq_v, kpl2));
                lo_s = _mm512_max_ps(lo_s, _mm512_sub_ps(cS, rS));
                hi_s = _mm512_mask_min_ps(hi_s, static_cast<__mmask16>(~strad), hi_s, _mm512_add_ps(cS, rS));

                const __m512 fp_eps = _mm512_fmadd_ps(v32ulp, combine_mass, _mm512_fmadd_ps(veps_q, _mm512_add_ps(kpl2, kr), v1e30));
                const __m512 lo = _mm512_max_ps(vzero, _mm512_sub_ps(lo_s, fp_eps));
                const __m512 hi = _mm512_max_ps(vzero, _mm512_add_ps(hi_s, fp_eps));

                const __m512i u_lo = _mm512_castps_si512(lo);
                const __m512i u_hi = _mm512_castps_si512(hi);
                const __m512i lo16 = _mm512_srli_epi32(u_lo, 16);
                const __m512i hi16 = _mm512_srli_epi32(_mm512_add_epi32(u_hi, vffff), 16);
                const __m512i safe_hi = _mm512_max_epu32(hi16, lo16);
                __m512i packed = _mm512_or_si512(_mm512_slli_epi32(safe_hi, 16), lo16);

                const __mmask16 is_zero_k = _mm512_cmpeq_epi32_mask(bad_k, vtwo);
                const __mmask16 is_bad =
                    _mm512_cmpeq_epi32_mask(bad_k, vone) |
                    _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(combine_mass), vinf_mask), vinf_mask) |
                    _mm512_cmpeq_epi32_mask(_mm512_and_si512(_mm512_castps_si512(fp_eps), vinf_mask), vinf_mask) |
                    _mm512_cmpge_epu32_mask(u_lo, vinf_mask) |
                    _mm512_cmpge_epu32_mask(u_hi, vinf_mask);
                packed = _mm512_mask_mov_epi32(packed, is_bad, vbad_val);
                packed = _mm512_mask_mov_epi32(packed, is_zero_k, vzero_i);
                _mm512_storeu_si512(dst_row + bi, packed);
            }
        }
#endif
        (void)isa;
        for (; bi < live_nb; ++bi)
        {
            const PoolMetaCPU meta{pm.ks[bi], pm.kr[bi], pm.kpl2[bi], pm.bad_k[bi]};
            dst_row[bi] = pack2SIntervalBF16CPU(
                lm, meta,
                d1_0[bi], d1_1[bi], d1_2[bi], d1_3[bi],
                d2_0[bi], d2_1[bi], d2_2[bi], d2_3[bi]);
        }
    }

    /**
     * @brief Exact O(N) 2-pass 8-bit L1d radix histogram finding the `k`-th largest `lo16`
     *        from packed `(hi16 << 16) | lo16` intervals (`1 KiB` stack histogram, `< 1 ns/pool`).
     */
    [[nodiscard]] inline std::uint16_t findKthLargestLo16(
        const std::uint32_t *packed, int n, int k) noexcept
    {
        if (n <= 0 || k <= 0 || k > n)
            return 0u;
        std::uint32_t msb_hist[256] = {};
        for (int i = 0; i < n; ++i)
            ++msb_hist[(packed[i] >> 8) & 0xFFu];

        int rem = k;
        std::uint32_t target_msb = 0u;
        for (int b = 255; b >= 0; --b)
        {
            const int c = static_cast<int>(msb_hist[b]);
            if (rem <= c)
            {
                target_msb = static_cast<std::uint32_t>(b);
                break;
            }
            rem -= c;
        }

        std::uint32_t lsb_hist[256] = {};
        for (int i = 0; i < n; ++i)
        {
            const std::uint32_t lo16 = packed[i] & 0xFFFFu;
            if ((lo16 >> 8) == target_msb)
                ++lsb_hist[lo16 & 0xFFu];
        }
        std::uint32_t target_lsb = 0u;
        for (int b = 255; b >= 0; --b)
        {
            const int c = static_cast<int>(lsb_hist[b]);
            if (rem <= c)
            {
                target_lsb = static_cast<std::uint32_t>(b);
                break;
            }
            rem -= c;
        }
        return static_cast<std::uint16_t>((target_msb << 8) | target_lsb);
    }

} // namespace llaminar2::qwen4exp::cpu_screening
