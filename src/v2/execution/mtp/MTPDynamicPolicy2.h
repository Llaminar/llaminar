/**
 * @file MTPDynamicPolicy2.h
 * @brief Unified Dynamic MTP 2.0 (Regime B, Batch 31 Tracks 104-107) engine
 *        shared identically across CUDA, ROCm, and CPU.
 *
 * Implements the complete factorized per-hop confidence stopping policy:
 *   - Track 107 Factor 1: 5-point D-optimal hardware cost ledger
 *     `(c, V(1), V(4), V(8), V(16))` fitted via widest-span `(8, 15)` plus
 *     optional exact-row residuals (`0.00%` residual on ROCm ExactLogicalRows).
 *   - Track 107 Factor 2: Compact <= 16-bin monotone PAV calibration
 *     `phi(q, hop)` over deterministic shift-invariant logit-margin confidence
 *     `q = tanh(max(0, z_(1) - z_(2)) / 2) in [0, 1]`.
 *   - Track 106: 15-scalar normalized Bellman-Dinkelbach stopping thresholds
 *     `c[0..14]` (`continue iff S_d > lambda * c[d]`, `< 5` FP32 ops/hop) with
 *     exact backward-induction cliff lookahead and unbiased online ratio-of-EMAs
 *     renewal rate update (`lambda = EMA(L) / EMA(T)`).
 *   - Track 105: Exact 32-byte `uint16_t[16]` prefix histogram packed in 8
 *     `int32_t` words for exact counterfactual prefix repricing and telemetry.
 *
 * Every device-reachable helper uses purely scalar arithmetic and `switch`
 * dispatch with zero runtime-indexed local arrays (`PRIV = 0`, `0B` spills on
 * `sm_86`, `gfx906`, and `gfx1100`).
 */
#pragma once

#include "../config/MTPDepthPolicyScope.h"
#include "../config/MTPDepthPolicyTypes.h"

#include <cstdint>

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_MTP2_HD __host__ __device__ __forceinline__
#else
#define LLAMINAR_MTP2_HD inline
#endif

namespace llaminar2::mtp2
{
    inline constexpr uint32_t kMaxDraftDepth = 15u;
    inline constexpr uint32_t kPrefixHistogramBins = 16u;
    inline constexpr uint32_t kPrefixHistogramWords = 8u;
    inline constexpr uint32_t kMaxPAVBins = 16u;

    /**
     * @brief Deterministic, shift-invariant draft confidence signal in [0, 1].
     *
     * Maps the top-1 minus top-2 logit margin `m = max(0, top1 - top2)` through
     * `tanh(m / 2) = (1 - exp(-m)) / (1 + exp(-m))`. Exact ties yield 0.0;
     * large margins saturate smoothly toward 1.0. Because PAV calibration is
     * invariant under strictly increasing transformations of `q`, this bounded
     * signal preserves full ranking fidelity across arbitrary TP widths and CPU.
     */
    LLAMINAR_MTP2_HD float mtpConfidenceFromLogitMargin(
        float top1_val,
        float top2_val) noexcept
    {
        // Guard non-finite inputs conservatively to zero confidence.
        if (!(top1_val == top1_val))
            return 0.0f;
        if (!(top2_val == top2_val) || top2_val <= -1.0e30f)
            return 1.0f;
        const float margin = top1_val - top2_val;
        if (!(margin > 0.0f))
            return 0.0f;
        if (margin >= 16.0f)
            return 1.0f;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        const float e = expf(-margin);
#else
        const float e = std::exp(-margin);
#endif
        const float q = (1.0f - e) / (1.0f + e);
        return q < 0.0f ? 0.0f : (q > 1.0f ? 1.0f : q);
    }

    /** @brief Pack a [0, 1] confidence float into Q15 (`0..32767`) for telemetry. */
    LLAMINAR_MTP2_HD uint16_t packConfidenceQ15(float q) noexcept
    {
        if (!(q > 0.0f))
            return 0u;
        if (q >= 1.0f)
            return 32767u;
        const int v = static_cast<int>(q * 32767.0f + 0.5f);
        return static_cast<uint16_t>(v < 0 ? 0 : (v > 32767 ? 32767 : v));
    }

    /** @brief Unpack a Q15 (`0..32767`) telemetry word back into [0, 1]. */
    LLAMINAR_MTP2_HD constexpr float unpackConfidenceQ15(uint16_t q15) noexcept
    {
        return static_cast<float>(q15 > 32767u ? 32767u : q15) * (1.0f / 32767.0f);
    }

    /** @brief Bit-exact float <-> int32 storage conversion for controller ABI words. */
    LLAMINAR_MTP2_HD int32_t floatToWord(float v) noexcept
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return __float_as_int(v);
#else
        union { float f; int32_t i; } u{v};
        return u.i;
#endif
    }

    /** @brief Bit-exact int32 -> float conversion from controller ABI words. */
    LLAMINAR_MTP2_HD float wordToFloat(int32_t w) noexcept
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return __int_as_float(w);
#else
        union { int32_t i; float f; } u{w};
        return u.f;
#endif
    }

    /**
     * @brief Track 107 Factor 1 hardware cost ledger (`PRIV = 0` scalar access).
     *
     * Represents `T(d) = d * draft_hop_us + V(b(d))` over discrete verifier
     * buckets `b(0)=1, b(1..3)=4, b(4..7)=8, b(8..15)=16`, plus optional exact
     * per-row latencies `r0..r15` so `ExactLogicalRows` backends (e.g. ROCm TP4)
     * retain `0.00%` residual instead of the up-to-5.04% bucket approximation.
     */
    struct MTPHardwareCostLedger
    {
        float draft_hop_us = 0.0f;
        float verifier_m1_us = 0.0f;
        float verifier_m4_us = 0.0f;
        float verifier_m8_us = 0.0f;
        float verifier_m16_us = 0.0f;
        bool has_exact_rows = false;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
        float r8 = 0.0f, r9 = 0.0f, r10 = 0.0f, r11 = 0.0f;
        float r12 = 0.0f, r13 = 0.0f, r14 = 0.0f, r15 = 0.0f;

        LLAMINAR_MTP2_HD constexpr bool valid() const noexcept
        {
            return draft_hop_us >= 0.0f &&
                   verifier_m1_us > 0.0f &&
                   verifier_m4_us > 0.0f &&
                   verifier_m8_us > 0.0f &&
                   verifier_m16_us > 0.0f;
        }

        LLAMINAR_MTP2_HD constexpr float verifierBucketUs(uint32_t d) const noexcept
        {
            if (d == 0u) return verifier_m1_us;
            if (d <= 3u) return verifier_m4_us;
            if (d <= 7u) return verifier_m8_us;
            if (d <= 15u) return verifier_m16_us;
            return 0.0f;
        }

        LLAMINAR_MTP2_HD constexpr float exactRowUs(uint32_t d) const noexcept
        {
            switch (d)
            {
            case 0u: return r0;   case 1u: return r1;   case 2u: return r2;   case 3u: return r3;
            case 4u: return r4;   case 5u: return r5;   case 6u: return r6;   case 7u: return r7;
            case 8u: return r8;   case 9u: return r9;   case 10u: return r10; case 11u: return r11;
            case 12u: return r12; case 13u: return r13; case 14u: return r14; case 15u: return r15;
            default: return 0.0f;
            }
        }

        /** @return Transaction time `T(d)` in microseconds (`0.0f` if out of range). */
        LLAMINAR_MTP2_HD constexpr float transactionTimeUs(uint32_t d) const noexcept
        {
            if (d > kMaxDraftDepth)
                return 0.0f;
            if (has_exact_rows)
            {
                const float exact = exactRowUs(d);
                if (exact > 0.0f)
                    return exact;
            }
            const float v = verifierBucketUs(d);
            return v > 0.0f ? static_cast<float>(d) * draft_hop_us + v : 0.0f;
        }

        /** @return Incremental cost `T(d+1) - T(d)` in microseconds for `d in [0, 14]`. */
        LLAMINAR_MTP2_HD constexpr float stepCostUs(uint32_t d) const noexcept
        {
            if (d >= kMaxDraftDepth)
                return 0.0f;
            const float t_next = transactionTimeUs(d + 1u);
            const float t_curr = transactionTimeUs(d);
            return (t_next > t_curr) ? (t_next - t_curr) : 0.0f;
        }

        /**
         * @brief Exact Track 107 5-point D-optimal bucket fit using the unique
         *        widest-span pair `(8, 15)` (`49x` lower slope variance than adjacent).
         */
        LLAMINAR_MTP2_HD static constexpr MTPHardwareCostLedger fitFivePointDOptimal(
            float t0_us,
            float t3_us,
            float t7_us,
            float t8_us,
            float t15_us) noexcept
        {
            const float c = (t15_us - t8_us) / 7.0f;
            return {
                .draft_hop_us = c,
                .verifier_m1_us = t0_us,
                .verifier_m4_us = t3_us - 3.0f * c,
                .verifier_m8_us = t7_us - 7.0f * c,
                .verifier_m16_us = t8_us - 8.0f * c,
                .has_exact_rows = false,
            };
        }
    };

    /**
     * @brief Compact <= 16-bin PAV monotone calibration table (`PRIV = 0`).
     *
     * Maps confidence `q in [0, 1]` to calibrated conditional acceptance
     * probability `phi(q) in [0, 1]` via uniform binning and scalar `switch`.
     */
    struct MTPConfidencePAVTable
    {
        uint32_t bin_count = 16u;
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        float p4 = 0.0f, p5 = 0.0f, p6 = 0.0f, p7 = 0.0f;
        float p8 = 0.0f, p9 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        float p12 = 0.0f, p13 = 0.0f, p14 = 0.0f, p15 = 0.0f;

        LLAMINAR_MTP2_HD constexpr float binValue(uint32_t bin) const noexcept
        {
            switch (bin)
            {
            case 0u: return p0;   case 1u: return p1;   case 2u: return p2;   case 3u: return p3;
            case 4u: return p4;   case 5u: return p5;   case 6u: return p6;   case 7u: return p7;
            case 8u: return p8;   case 9u: return p9;   case 10u: return p10; case 11u: return p11;
            case 12u: return p12; case 13u: return p13; case 14u: return p14; case 15u: return p15;
            default: return p15;
            }
        }

        LLAMINAR_MTP2_HD constexpr uint32_t binIndex(float q) const noexcept
        {
            const uint32_t n = (bin_count == 0u || bin_count > kMaxPAVBins) ? kMaxPAVBins : bin_count;
            if (!(q > 0.0f))
                return 0u;
            if (q >= 1.0f)
                return n - 1u;
            const uint32_t b = static_cast<uint32_t>(q * static_cast<float>(n));
            return b >= n ? (n - 1u) : b;
        }

        LLAMINAR_MTP2_HD constexpr float lookup(float q) const noexcept
        {
            const float p = binValue(binIndex(q));
            return p < 0.0f ? 0.0f : (p > 1.0f ? 1.0f : p);
        }

        LLAMINAR_MTP2_HD constexpr bool monotoneValid() const noexcept
        {
            if (bin_count == 0u || bin_count > kMaxPAVBins)
                return false;
            float prev = 0.0f;
            for (uint32_t i = 0u; i < bin_count; ++i)
            {
                const float v = binValue(i);
                if (!(v >= prev && v <= 1.0f))
                    return false;
                prev = v;
            }
            return true;
        }
    };

    /**
     * @brief 15 scalar normalized Bellman-Dinkelbach survival cuts (`PRIV = 0`).
     *
     * Entry `c_d` is the normalized zero-crossing in microseconds so the live
     * stopping threshold at renewal rate `lambda` (tokens/us) is
     * `tau_d(lambda) = min(1.0f, lambda * c_d)`. Continue after issuing `d`
     * drafts iff `d < cap && survival > lambda * c_d`.
     */
    struct MTPPerHopThresholdTable
    {
        float c0 = 0.0f;
        float c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f;
        float c5 = 0.0f, c6 = 0.0f, c7 = 0.0f, c8 = 0.0f;
        float c9 = 0.0f, c10 = 0.0f, c11 = 0.0f, c12 = 0.0f;
        float c13 = 0.0f, c14 = 0.0f;

        LLAMINAR_MTP2_HD constexpr float cutAt(uint32_t d) const noexcept
        {
            switch (d)
            {
            case 0u: return c0;   case 1u: return c1;   case 2u: return c2;
            case 3u: return c3;   case 4u: return c4;   case 5u: return c5;
            case 6u: return c6;   case 7u: return c7;   case 8u: return c8;
            case 9u: return c9;   case 10u: return c10; case 11u: return c11;
            case 12u: return c12; case 13u: return c13; case 14u: return c14;
            default: return 1.0e30f;
            }
        }

        LLAMINAR_MTP2_HD constexpr float thresholdAt(uint32_t d, float lambda_tok_per_us) const noexcept
        {
            if (d >= kMaxDraftDepth)
                return 1.0f;
            if (!(lambda_tok_per_us > 0.0f))
                return 0.0f;
            const float tau = lambda_tok_per_us * cutAt(d);
            return tau <= 0.0f ? 0.0f : (tau >= 1.0f ? 1.0f : tau);
        }
    };

    /** @brief Complete immutable versioned Regime B policy entry. */
    struct MTPDynamicPolicy2Entry
    {
        uint32_t schema_version = 0u;
        bool valid = false;
        MTPHardwareCostLedger ledger{};
        MTPConfidencePAVTable pav{};
        MTPPerHopThresholdTable cuts{};
        float initial_lambda_tok_per_us = 0.0f;
        float ema_eta = 0.0625f;
        float prior_tokens = 4.0f;
        int initial_depth = 7;
    };

    /**
     * @brief Core Track 106 per-hop stopping predicate (`< 5` GPU FP32 ops, `PRIV = 0`).
     *
     * @param issued_drafts Number of drafts now issued including this hop (`1..cap`).
     * @param min_depth Admitted minimum draft depth (continue unconditionally while `< min_depth`).
     * @param max_depth Admitted maximum draft depth cap (`<= 15`).
     * @param calibrated_p Calibrated conditional acceptance `phi(q, hop)` in `[0, 1]`.
     * @param lambda_tok_per_us Current online renewal rate `EMA(L)/EMA(T)` in tokens/us.
     * @param cuts Normalized 15-scalar Bellman-Dinkelbach cuts.
     * @param survival In/out cumulative prefix survival `S_d`.
     * @return True iff the controller should issue draft hop `issued_drafts` (0-indexed).
     */
    /**
     * @brief Scalar-cut per-hop stopping step (`PRIV = 0`, zero local structs).
     */
    LLAMINAR_MTP2_HD bool afterDraftHopScalar(
        uint32_t issued_drafts,
        uint32_t min_depth,
        uint32_t max_depth,
        float calibrated_p,
        float lambda_tok_per_us,
        float cut_us,
        float &survival) noexcept
    {
        if (!(calibrated_p >= 0.0f && calibrated_p <= 1.0f))
        {
            survival = 0.0f;
            return false;
        }
        survival *= calibrated_p;
        if (issued_drafts >= max_depth || issued_drafts >= kMaxDraftDepth)
            return false;
        if (issued_drafts < min_depth)
            return true;
        if (!(lambda_tok_per_us > 0.0f) || !(cut_us > 0.0f))
            return true;
        const float prod = lambda_tok_per_us * cut_us;
        const float tau = prod >= 1.0f ? 1.0f : prod;
        return survival > tau;
    }

    LLAMINAR_MTP2_HD bool afterDraftHop(
        uint32_t issued_drafts,
        uint32_t min_depth,
        uint32_t max_depth,
        float calibrated_p,
        float lambda_tok_per_us,
        const MTPPerHopThresholdTable &cuts,
        float &survival) noexcept
    {
        return afterDraftHopScalar(
            issued_drafts, min_depth, max_depth, calibrated_p,
            lambda_tok_per_us, cuts.cutAt(issued_drafts), survival);
    }

    /**
     * @brief Track 106 unbiased online ratio-of-EMAs renewal rate update (`PRIV = 0`).
     *
     * Updates `EMA(L)` and `EMA(T)` separately so `lambda = EMA(L) / EMA(T)`
     * tracks the true renewal ratio `E[L] / E[T]` without the Jensen bias of
     * `EMA(L / T)`.
     */
    LLAMINAR_MTP2_HD float mtp2AddRn(float lhs, float rhs) noexcept
    {
#if defined(__CUDA_ARCH__)
        float value;
        asm("add.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(lhs), "f"(rhs));
        return value;
#elif defined(__HIP_DEVICE_COMPILE__)
        return __fadd_rn(lhs, rhs);
#else
        volatile float value = lhs + rhs;
        return value;
#endif
    }

    LLAMINAR_MTP2_HD float mtp2MulRn(float lhs, float rhs) noexcept
    {
#if defined(__CUDA_ARCH__)
        float value;
        asm("mul.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(lhs), "f"(rhs));
        return value;
#elif defined(__HIP_DEVICE_COMPILE__)
        return __fmul_rn(lhs, rhs);
#else
        volatile float value = lhs * rhs;
        return value;
#endif
    }

    LLAMINAR_MTP2_HD float mtp2DivRn(float num, float den) noexcept
    {
#if defined(__CUDA_ARCH__)
        float value;
        asm("div.rn.f32 %0, %1, %2;" : "=f"(value) : "f"(num), "f"(den));
        return value;
#elif defined(__HIP_DEVICE_COMPILE__)
        return __fdiv_rn(num, den);
#else
        volatile float value = num / den;
        return value;
#endif
    }

    LLAMINAR_MTP2_HD float updateRenewalRateEMA(
        float &ema_L,
        float &ema_T,
        float verified_progress,
        float transaction_cost_us,
        float eta) noexcept
    {
        if (verified_progress > 0.0f && transaction_cost_us > 0.0f &&
            eta > 0.0f && eta <= 1.0f)
        {
            if (!(ema_L > 0.0f && ema_T > 0.0f))
            {
                ema_L = verified_progress;
                ema_T = transaction_cost_us;
            }
            else
            {
                // Keep every multiply, add, and divide at an explicit binary32 RNE boundary
                // so CPU, CUDA (--use_fast_math), and ROCm publish bitwise-identical words.
                const float one_minus_eta = mtp2AddRn(1.0f, -eta);
                ema_L = mtp2AddRn(mtp2MulRn(one_minus_eta, ema_L), mtp2MulRn(eta, verified_progress));
                ema_T = mtp2AddRn(mtp2MulRn(one_minus_eta, ema_T), mtp2MulRn(eta, transaction_cost_us));
            }
        }
        return (ema_L > 0.0f && ema_T > 0.0f) ? mtp2DivRn(ema_L, ema_T) : 0.0f;
    }

    /**
     * @brief Enforce the Bellman-Dinkelbach serial-decode lower bound
     *        `lambda >= 1 / T(0)` (`PRIV = 0`, binary32 RNE bit-exact).
     *
     * Because the serial `d = 0` action always achieves renewal rate `1 / T(0)`,
     * the optimal Bellman-Dinkelbach rate satisfies `lambda* >= 1 / T(0)`.
     * Allowing the online EMA ratio `EMA(L) / EMA(T)` to fall below `1 / T(0)`
     * during low-acceptance regimes drives per-hop stopping thresholds
     * `tau_d = lambda * c_d` toward zero, creating a positive-feedback spiral
     * that drafts deeper as acceptance degrades. Clamping `lambda` at `1 / T(0)`
     * breaks that spiral while remaining inactive whenever speculation beats `d = 0`.
     */
    LLAMINAR_MTP2_HD float clampRenewalRateToSerialFloor(
        float lambda_tok_per_us,
        float serial_cost_t0_us) noexcept
    {
        if (!(serial_cost_t0_us > 0.0f))
            return lambda_tok_per_us;
        const float serial_floor = mtp2DivRn(1.0f, serial_cost_t0_us);
        return (lambda_tok_per_us >= serial_floor) ? lambda_tok_per_us : serial_floor;
    }

    /**
     * @brief Track 105 exact 32-byte prefix histogram (`uint16_t[16]` in 8 `int32_t` words).
     *
     * Pure scalar bit operations; zero local device arrays (`PRIV = 0`).
     * Supports exact counterfactual progress evaluation for every shorter prefix
     * `k <= played_depth` from verifier feedback alone.
     */
    struct MTPPrefixHistogram32B
    {
        /** @brief Increment bin `accepted_prefix in [0..15]` (saturating at 65535). */
        LLAMINAR_MTP2_HD static void record(int32_t *words8, uint32_t accepted_prefix) noexcept
        {
            if (!words8 || accepted_prefix >= kPrefixHistogramBins)
                return;
            const uint32_t word_idx = accepted_prefix >> 1u;
            const uint32_t shift = (accepted_prefix & 1u) ? 16u : 0u;
            const uint32_t packed = static_cast<uint32_t>(words8[word_idx]);
            const uint32_t count = (packed >> shift) & 0xFFFFu;
            if (count < 0xFFFFu)
            {
                const uint32_t next = (packed & ~(0xFFFFu << shift)) | ((count + 1u) << shift);
                words8[word_idx] = static_cast<int32_t>(next);
            }
        }

        /** @brief Read exact count for `accepted_prefix in [0..15]`. */
        LLAMINAR_MTP2_HD static uint16_t countAt(const int32_t *words8, uint32_t accepted_prefix) noexcept
        {
            if (!words8 || accepted_prefix >= kPrefixHistogramBins)
                return 0u;
            const uint32_t packed = static_cast<uint32_t>(words8[accepted_prefix >> 1u]);
            const uint32_t shift = (accepted_prefix & 1u) ? 16u : 0u;
            return static_cast<uint16_t>((packed >> shift) & 0xFFFFu);
        }

        /** @brief Total recorded eligible transactions across all 16 bins. */
        LLAMINAR_MTP2_HD static uint32_t totalRuns(const int32_t *words8) noexcept
        {
            if (!words8)
                return 0u;
            uint32_t sum = 0u;
            for (uint32_t b = 0u; b < kPrefixHistogramBins; ++b)
                sum += static_cast<uint32_t>(countAt(words8, b));
            return sum;
        }

        /**
         * @brief Exact counterfactual verified progress `sum_L hist[L] * (1 + min(L, k))`
         *        for any prefix `k <= played_depth`.
         */
        LLAMINAR_MTP2_HD static uint64_t counterfactualProgress(
            const int32_t *words8,
            uint32_t k) noexcept
        {
            if (!words8)
                return 0u;
            uint64_t progress = 0u;
            for (uint32_t l = 0u; l < kPrefixHistogramBins; ++l)
            {
                const uint64_t c = static_cast<uint64_t>(countAt(words8, l));
                const uint64_t eff = (l < k) ? l : k;
                progress += c * (1u + eff);
            }
            return progress;
        }

        /** @brief Clear all 8 words (32 bytes). */
        LLAMINAR_MTP2_HD static void clear(int32_t *words8) noexcept
        {
            if (!words8)
                return;
            for (uint32_t i = 0u; i < kPrefixHistogramWords; ++i)
                words8[i] = 0;
        }

        /**
         * @brief Halve all 16 bin counts in place (`c >>= 1`, `PRIV = 0`).
         *
         * Provides exponential forgetting (~8-transaction effective window when
         * invoked every 4 transactions) so Regime A adapts rapidly across prompt
         * regime shifts without losing counterfactual smoothness.
         */
        LLAMINAR_MTP2_HD static void decayHalf(int32_t *words8) noexcept
        {
            if (!words8)
                return;
            for (uint32_t w = 0u; w < kPrefixHistogramWords; ++w)
            {
                const uint32_t packed = static_cast<uint32_t>(words8[w]);
                const uint32_t lo = (packed & 0xFFFFu) >> 1u;
                const uint32_t hi = ((packed >> 16u) & 0xFFFFu) >> 1u;
                words8[w] = static_cast<int32_t>(lo | (hi << 16u));
            }
        }

        /**
         * @brief Exact Track 105 counterfactual depth selector over the 32B
         *        prefix histogram and hardware cost ledger (`PRIV = 0`).
         *
         * Evaluates `counterfactualProgress(k) / (totalRuns * T(k))` for every
         * `k in [min_depth, min(max_depth, observed_horizon)]`, returning the
         * exact highest-rate depth (ties favor smaller depth).
         */
        LLAMINAR_MTP2_HD static uint32_t bestCounterfactualDepth(
            const int32_t *words8,
            const MTPHardwareCostLedger &ledger,
            uint32_t min_depth,
            uint32_t max_depth,
            uint32_t fallback_depth) noexcept
        {
            const uint32_t runs = totalRuns(words8);
            if (runs == 0u || !ledger.valid() || min_depth == 0u || max_depth < min_depth)
                return fallback_depth;
            const uint32_t hi = max_depth > kMaxDraftDepth ? kMaxDraftDepth : max_depth;
            uint32_t best_d = fallback_depth < min_depth ? min_depth : (fallback_depth > hi ? hi : fallback_depth);
            float best_rate = -1.0f;
            for (uint32_t k = min_depth; k <= hi; ++k)
            {
                const float cost = ledger.transactionTimeUs(k);
                if (!(cost > 0.0f))
                    continue;
                const float prog = static_cast<float>(counterfactualProgress(words8, k));
                const float rate = prog / (static_cast<float>(runs) * cost);
                if (rate > best_rate)
                {
                    best_rate = rate;
                    best_d = k;
                }
            }
            return best_d;
        }
    };

    /**
     * @brief Track 105 unified Regime A counterfactual + Kaplan-Meier depth selector (`PRIV = 0`).
     *
     * Used on execution engines without mid-transaction device conditionals
     * (e.g., ROCm `HostScheduledCapturedTransactions` and `TieredOverlay`
     * exact-row branch families). Evaluates EVERY depth `k in [min_depth, max_depth]`:
     *   - For `k <= current_depth`: exact counterfactual progress from the 32B
     *     prefix histogram `sum_L hist[L] * (1 + min(L, k)) / N`.
     *   - For `k > current_depth`: Kaplan-Meier geometric tail extrapolation from
     *     observed full-accept mass `f = sum_{L >= current} hist[L] / N`.
     * Divides by exact hardware transaction time `cost_fn(k)` (us) to maximize
     * verified renewal rate `E[L_k] / T(k)` with hysteresis and bounded upward probes.
     */
    template <typename CostFn>
    LLAMINAR_MTP2_HD uint32_t selectNextDepthFromHistogram32B(
        const int32_t *hist_words8,
        uint32_t current_depth,
        uint32_t min_depth,
        uint32_t max_depth,
        CostFn &&cost_fn,
        float hysteresis_ratio = 1.015f) noexcept
    {
        if (!hist_words8 || min_depth == 0u || max_depth < min_depth || max_depth > kMaxDraftDepth)
            return current_depth;
        const uint32_t total_runs = MTPPrefixHistogram32B::totalRuns(hist_words8);
        if (total_runs == 0u)
            return current_depth;

        const float inv_n = 1.0f / static_cast<float>(total_runs);
        uint32_t full_count = 0u;
        for (uint32_t l = current_depth; l < kPrefixHistogramBins; ++l)
            full_count += static_cast<uint32_t>(MTPPrefixHistogram32B::countAt(hist_words8, l));
        const float full_mass = static_cast<float>(full_count) * inv_n;

        float p_tail = 0.0f;
        if (full_mass > 1e-6f && current_depth > 0u)
        {
            const float raw_p = ::expf(::logf(full_mass) / static_cast<float>(current_depth));
            p_tail = raw_p > 0.96f ? 0.96f : (raw_p < 0.0f ? 0.0f : raw_p);
        }

        const float base_progress_curr =
            static_cast<float>(MTPPrefixHistogram32B::counterfactualProgress(hist_words8, current_depth)) * inv_n;
        const float curr_cost = cost_fn(current_depth);
        const float curr_rate = (curr_cost > 0.0f) ? (base_progress_curr / curr_cost) : 0.0f;

        uint32_t best_k = current_depth;
        float best_rate = curr_rate;
        for (uint32_t k = min_depth; k <= max_depth; ++k)
        {
            float expected_progress = 0.0f;
            if (k <= current_depth)
            {
                expected_progress =
                    static_cast<float>(MTPPrefixHistogram32B::counterfactualProgress(hist_words8, k)) * inv_n;
            }
            else
            {
                float tail = 0.0f;
                float p_pow = p_tail;
                for (uint32_t step = current_depth; step < k; ++step)
                {
                    tail += p_pow;
                    p_pow *= p_tail;
                }
                expected_progress = base_progress_curr + full_mass * tail;
            }
            const float cost_us = cost_fn(k);
            if (!(cost_us > 0.0f))
                continue;
            const float rate = expected_progress / cost_us;
            if (rate > best_rate)
            {
                best_rate = rate;
                best_k = k;
            }
        }

        if (best_k == current_depth || !(best_rate > curr_rate * hysteresis_ratio))
            return current_depth;
        if (best_k > current_depth)
        {
            // Bound upward exploration per window so the tail is empirically verified;
            // allow crossing the d=7->8 cliff directly when beneficial.
            const uint32_t cap = (current_depth == 7u && best_k >= 8u)
                ? (current_depth + 4u)
                : (current_depth + 3u);
            return best_k < cap ? best_k : cap;
        }
        // Downward moves are 100% exact counterfactuals (zero extrapolation).
        return best_k;
    }

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    /**
     * @brief Exact host-side Pool Adjacent Violators (PAV) weighted isotonic regression.
     *
     * Solves `min_{f_0 <= ... <= f_{B-1}} sum_i w_i * (raw_i - f_i)^2` in O(B)
     * time and verifies KKT dual feasibility on the output.
     */
    struct PAVFitResult
    {
        bool valid = false;
        std::vector<double> fitted;
        double weighted_mse_reduction = 0.0;
        bool kkt_verified = false;
    };

    inline PAVFitResult fitPAVMonotone(
        const std::vector<double> &raw,
        const std::vector<double> &weights)
    {
        PAVFitResult out;
        if (raw.empty() || raw.size() != weights.size())
            return out;
        struct Block { size_t l; size_t r; double sum_wy; double sum_w; };
        std::vector<Block> blocks;
        blocks.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i)
        {
            if (!(weights[i] > 0.0) || !std::isfinite(raw[i]) || !std::isfinite(weights[i]))
                return out;
            blocks.push_back({i, i + 1, weights[i] * raw[i], weights[i]});
            while (blocks.size() > 1)
            {
                const Block &prev = blocks[blocks.size() - 2];
                const Block &curr = blocks.back();
                if (prev.sum_wy * curr.sum_w <= curr.sum_wy * prev.sum_w)
                    break;
                blocks[blocks.size() - 2] = {
                    prev.l, curr.r, prev.sum_wy + curr.sum_wy, prev.sum_w + curr.sum_w};
                blocks.pop_back();
            }
        }
        out.fitted.assign(raw.size(), 0.0);
        for (const Block &b : blocks)
        {
            const double val = std::clamp(b.sum_wy / b.sum_w, 0.0, 1.0);
            for (size_t i = b.l; i < b.r; ++i)
                out.fitted[i] = val;
        }
        // Verify monotonicity and KKT prefix-sum conditions (Track 107 Theorem 14).
        double flow = 0.0;
        bool kkt = true;
        for (size_t i = 0; i < raw.size(); ++i)
        {
            if (i > 0 && out.fitted[i] + 1e-12 < out.fitted[i - 1])
                kkt = false;
            flow += weights[i] * (raw[i] - out.fitted[i]);
            if (flow < -1e-7)
                kkt = false;
            if (i + 1 == raw.size() || out.fitted[i] < out.fitted[i + 1] - 1e-12)
            {
                if (std::abs(flow) > 1e-6)
                    kkt = false;
            }
        }
        out.kkt_verified = kkt;
        out.valid = kkt;
        return out;
    }

    /** @brief Discrete atom `(weight, calibrated_p)` for one hop's signal law. */
    struct SignalAtom
    {
        double weight = 0.0;
        double calibrated_p = 0.0;
    };

    /** @brief Result of exact Track 106 piecewise-affine Bellman-Dinkelbach optimization. */
    struct BellmanStoppingSolution
    {
        bool valid = false;
        double optimal_rate_tok_per_us = 0.0;
        double best_fixed_rate_tok_per_us = 0.0;
        int best_fixed_depth = 1;
        MTPPerHopThresholdTable cuts{};
        std::array<double, kMaxDraftDepth> tau{};
        std::array<double, kMaxDraftDepth> myopic_tau{};
    };

    /**
     * @brief Exact Track 106 backward-induction piecewise-affine Bellman-Dinkelbach
     *        solver for arbitrary discrete per-hop signal laws and hardware ledgers.
     *
     * Computes exact normalized cuts `c[d]` (`tau_d = min(1, lambda * c[d])`),
     * optimal renewal rate `lambda*`, and best positive fixed-depth rate for
     * strict Jensen dominance verification.
     */
    inline BellmanStoppingSolution solvePerHopBellmanDinkelbach(
        const MTPHardwareCostLedger &ledger,
        const std::array<std::vector<SignalAtom>, kMaxDraftDepth> &hop_laws,
        bool force_first_draft = true)
    {
        BellmanStoppingSolution sol;
        if (!ledger.valid())
            return sol;

        struct AffinePiece { double cut; double g; double t; };
        using Curve = std::vector<AffinePiece>;

        auto hop_mean = [](const std::vector<SignalAtom> &atoms) -> double {
            double m = 0.0;
            for (const auto &a : atoms)
                m += a.weight * a.calibrated_p;
            return m;
        };

        // Best positive fixed depth (d = 1..15) seeds Dinkelbach iteration.
        double best_fixed_rate = 0.0;
        int best_fixed_d = 1;
        double surv = 1.0;
        double exp_prog = 1.0;
        for (uint32_t d = 1u; d <= kMaxDraftDepth; ++d)
        {
            surv *= hop_mean(hop_laws[d - 1u]);
            exp_prog += surv;
            const double cost = static_cast<double>(ledger.transactionTimeUs(d));
            if (!(cost > 0.0))
                return sol;
            const double rate = exp_prog / cost;
            if (rate > best_fixed_rate)
            {
                best_fixed_rate = rate;
                best_fixed_d = static_cast<int>(d);
            }
        }
        sol.best_fixed_rate_tok_per_us = best_fixed_rate;
        sol.best_fixed_depth = best_fixed_d;

        const uint32_t start_d = force_first_draft ? 1u : 0u;
        std::array<Curve, kMaxDraftDepth + 1u> curves;

        // Backward induction in normalized coordinate x = S / lambda (Track 106).
        for (int d = static_cast<int>(kMaxDraftDepth) - 1; d >= static_cast<int>(start_d); --d)
        {
            const auto &atoms = hop_laws[static_cast<size_t>(d)];
            double w_sum = 0.0;
            for (const auto &a : atoms)
            {
                if (!(a.weight > 0.0) || !(a.calibrated_p >= 0.0 && a.calibrated_p <= 1.0))
                    return sol;
                w_sum += a.weight;
            }
            if (std::abs(w_sum - 1.0) > 1e-6)
                return sol;

            const double step_cost = static_cast<double>(ledger.stepCostUs(static_cast<uint32_t>(d)));
            if (!(step_cost > 0.0))
                return sol;

            // Pull back child breakpoints: x_parent = x_child / p, slope delta = w * p * dg.
            std::vector<std::pair<double, double>> events;
            const Curve &child = curves[static_cast<size_t>(d + 1)];
            for (const auto &a : atoms)
            {
                if (a.calibrated_p <= 0.0)
                    continue;
                double prev_g = 0.0;
                for (const auto &line : child)
                {
                    const double dg = line.g - prev_g;
                    if (dg > 0.0)
                        events.emplace_back(line.cut / a.calibrated_p, a.weight * a.calibrated_p * dg);
                    prev_g = line.g;
                }
            }
            std::sort(events.begin(), events.end(),
                      [](const auto &a, const auto &b) { return a.first < b.first; });

            // Coalesce identical x breakpoints.
            std::vector<std::pair<double, double>> merged;
            for (const auto &ev : events)
            {
                if (!merged.empty() && std::abs(merged.back().first - ev.first) <= 1e-12 * std::max(1.0, ev.first))
                    merged.back().second += ev.second;
                else
                    merged.push_back(ev);
            }

            double g = hop_mean(atoms);
            double t = step_cost;
            Curve out;
            for (const auto &[x, dg] : merged)
            {
                if (out.empty() && g > 0.0 && g * x > t)
                    out.push_back({t / g, g, t});
                g += dg;
                t += x * dg;
                if (!out.empty())
                    out.push_back({x, g, t});
            }
            if (out.empty() && g > 0.0)
                out.push_back({t / g, g, t});
            curves[static_cast<size_t>(d)] = std::move(out);
        }

        auto active_piece = [](const Curve &c, double s, double lam) -> std::pair<double, double> {
            if (c.empty() || !(lam > 0.0))
                return {0.0, 0.0};
            const double x = s / lam;
            // Stop on a tie: strictly greater than cut.
            size_t idx = 0;
            while (idx < c.size() && c[idx].cut < x - 1e-15)
                ++idx;
            return idx > 0 ? std::make_pair(c[idx - 1].g, c[idx - 1].t) : std::make_pair(0.0, 0.0);
        };

        // Finite Dinkelbach fixed-point iteration starting from best fixed rate.
        double lam = best_fixed_rate;
        for (int iter = 0; iter < 64; ++iter)
        {
            double progress = 1.0;
            double time_us = static_cast<double>(ledger.transactionTimeUs(start_d));
            if (force_first_draft)
            {
                for (const auto &a : hop_laws[0])
                {
                    const auto [g, t] = active_piece(curves[1], a.calibrated_p, lam);
                    progress += a.weight * a.calibrated_p * (1.0 + g);
                    time_us += a.weight * t;
                }
            }
            else
            {
                const auto [g, t] = active_piece(curves[0], 1.0, lam);
                progress += g;
                time_us += t;
            }
            const double next_lam = progress / time_us;
            if (std::abs(next_lam - lam) <= 1e-12 * std::max(1.0, lam))
            {
                lam = next_lam;
                break;
            }
            lam = next_lam;
        }

        sol.optimal_rate_tok_per_us = lam;
        auto set_cut = [&](uint32_t d, float val) {
            switch (d)
            {
            case 0u: sol.cuts.c0 = val; break;   case 1u: sol.cuts.c1 = val; break;
            case 2u: sol.cuts.c2 = val; break;   case 3u: sol.cuts.c3 = val; break;
            case 4u: sol.cuts.c4 = val; break;   case 5u: sol.cuts.c5 = val; break;
            case 6u: sol.cuts.c6 = val; break;   case 7u: sol.cuts.c7 = val; break;
            case 8u: sol.cuts.c8 = val; break;   case 9u: sol.cuts.c9 = val; break;
            case 10u: sol.cuts.c10 = val; break; case 11u: sol.cuts.c11 = val; break;
            case 12u: sol.cuts.c12 = val; break; case 13u: sol.cuts.c13 = val; break;
            case 14u: sol.cuts.c14 = val; break;
            default: break;
            }
        };
        set_cut(0u, 0.0f);
        sol.tau[0] = 0.0;
        sol.myopic_tau[0] = 0.0;
        for (uint32_t d = start_d; d < kMaxDraftDepth; ++d)
        {
            const Curve &c = curves[d];
            const double mu = hop_mean(hop_laws[d]);
            const double step = static_cast<double>(ledger.stepCostUs(d));
            const double cut_us = c.empty() ? 1.0e30 : c.front().cut;
            set_cut(d, static_cast<float>(cut_us));
            sol.tau[d] = c.empty() ? 1.0 : std::clamp(lam * cut_us, 0.0, 1.0);
            sol.myopic_tau[d] = (mu > 0.0) ? std::clamp(lam * step / mu, 0.0, 1.0) : 1.0;
        }
        sol.valid = true;
        return sol;
    }
#endif // host-only solvers
} // namespace llaminar2::mtp2

#include "MTPDynamicPolicy2Generated.inc"

#undef LLAMINAR_MTP2_HD
