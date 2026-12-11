/**
 * @file MTPDepthPolicyBellmanDinkelbach.h
 * @brief Exact Track 79B backward-induction Bellman DP and shared-rate
 *        Dinkelbach fixed-point calibration over discrete verifier bucket cliffs.
 *
 * This header implements the exact finite-horizon speculative stopping
 * mathematics for discrete verifier cost cliffs (M in {1, 4, 8, 16}):
 *   - Renewal objective: maximize lambda = E[L_pi] / E[T_pi].
 *   - Fractional linearization: lambda is optimal iff
 *     max_pi (E[L_pi] - lambda * E[T_pi]) = 0.
 *   - Backward-induction Bellman DP:
 *       G_D = 0,
 *       G_d = max(0, delta_d(lambda) + G_{d+1}),
 *       delta_d(lambda) = S_d * p_d - lambda * (T(d+1) - T(d)),
 *     with ties stopping at the earliest depth d.
 *   - Shared-rate Dinkelbach calibration across weighted observable classes:
 *     evaluate the Bellman DP for every class at one shared lambda, then update
 *     lambda <- E[L] / E[T] until zero aggregate surplus (finite convergence).
 *   - Spill-free, zero-array device/host online selector: estimates the exact
 *     closed-form two-stage truncated-geometric MLE (p0, p_tail) with a
 *     1-sigma Beta(A+1, R-F+1) lower confidence bound on unseen extension hops,
 *     enforces censored-prefix and single-bucket-tier horizon safety plus
 *     finite-sample window maturity, and runs scalar backward-induction
 *     Bellman + Dinkelbach directly over the admitted discrete bucket ledger.
 *
 * No dynamic allocation, clocks, host mirrors, or runtime-indexed local device
 * arrays are used in the live device/host selector path.
 */
#pragma once

#include <cstdint>
#include <type_traits>

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include <array>
#include <cmath>
#include <stdexcept>
#endif

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_MTP_BELLMAN_HD __host__ __device__ __forceinline__
#else
#define LLAMINAR_MTP_BELLMAN_HD inline
#endif

namespace llaminar2
{
    /** @brief Maximum speculative draft depth supported by Track 79B stopping. */
    inline constexpr uint32_t kMTPBellmanMaxDepth = 15u;

    /**
     * @brief Map speculative draft depth d (producing 1 + d verifier rows) to
     *        its discrete verifier bucket capacity in {1, 4, 8, 16}.
     * @param depth Speculative draft depth in [0, 15].
     * @return Smallest bucket capacity b in {1, 4, 8, 16} with 1 + depth <= b,
     *         or 0 if depth > 15.
     */
    LLAMINAR_MTP_BELLMAN_HD constexpr uint32_t mtpVerifierDiscreteBucketCapacity(
        uint32_t depth) noexcept
    {
        if (depth == 0u)
            return 1u;
        if (depth <= 3u)
            return 4u;
        if (depth <= 7u)
            return 8u;
        if (depth <= 15u)
            return 16u;
        return 0u;
    }

    /**
     * @brief Immutable discrete verifier bucket cost model T(d) = d*c + V(b(d)).
     *
     * Stores only scalar microseconds for draft hop cost c and the four
     * discrete verifier bucket residuals V(1), V(4), V(8), V(16). Keeping all
     * fields scalar avoids local device array indexing and guarantees zero
     * register spills on CUDA and ROCm targets.
     */
    struct MTPDiscreteBucketCostModel
    {
        double draft_hop_us = 0.0; ///< Per-hop draft cost c (microseconds).
        double verifier_m1_us = 0.0; ///< Residual verifier time for M = 1 (d = 0).
        double verifier_m4_us = 0.0; ///< Residual verifier time for M = 4 (d = 1..3).
        double verifier_m8_us = 0.0; ///< Residual verifier time for M = 8 (d = 4..7).
        double verifier_m16_us = 0.0; ///< Residual verifier time for M = 16 (d = 8..15).

        /** @return Whether all verifier bucket prices are strictly positive and c >= 0. */
        LLAMINAR_MTP_BELLMAN_HD constexpr bool valid() const noexcept
        {
            return draft_hop_us >= 0.0 &&
                   verifier_m1_us > 0.0 &&
                   verifier_m4_us > 0.0 &&
                   verifier_m8_us > 0.0 &&
                   verifier_m16_us > 0.0;
        }

        /** @return Residual verifier price V(b(d)) in microseconds, or 0 if invalid. */
        LLAMINAR_MTP_BELLMAN_HD constexpr double verifierResidualUs(
            uint32_t depth) const noexcept
        {
            if (depth == 0u)
                return verifier_m1_us;
            if (depth <= 3u)
                return verifier_m4_us;
            if (depth <= 7u)
                return verifier_m8_us;
            if (depth <= 15u)
                return verifier_m16_us;
            return 0.0;
        }

        /** @return Total transaction cost T(d) = d*c + V(b(d)) in microseconds. */
        LLAMINAR_MTP_BELLMAN_HD constexpr double transactionTimeUs(
            uint32_t depth) const noexcept
        {
            const double v = verifierResidualUs(depth);
            return v > 0.0 ? static_cast<double>(depth) * draft_hop_us + v : 0.0;
        }

        /** @return Verifier cliff jump V(b(d+1)) - V(b(d)) in microseconds. */
        LLAMINAR_MTP_BELLMAN_HD constexpr double verifierJumpUs(
            uint32_t depth) const noexcept
        {
            if (depth >= kMTPBellmanMaxDepth)
                return 0.0;
            return verifierResidualUs(depth + 1u) - verifierResidualUs(depth);
        }

        /** @return Incremental transaction cost T(d+1) - T(d) = c + delta_V(d). */
        LLAMINAR_MTP_BELLMAN_HD constexpr double stepCostUs(
            uint32_t depth) const noexcept
        {
            if (depth >= kMTPBellmanMaxDepth)
                return 0.0;
            return draft_hop_us + verifierJumpUs(depth);
        }

        /**
         * @brief Calibrated Track 79B 2xRTX 3090 (sm_86, TP=2) discrete bucket ledger.
         *
         * Matches track79_exp.py exactly:
         *   HEAD = 4521 us, BLOCK = 3585 us -> c = 8106 / 15 = 540.4 us,
         *   V(1) = 7197.0 us, V(8) = 15865 - 7*c = 12082.2 us,
         *   V(4) = (V(1) + V(8)) / 2 = 9639.6 us,
         *   V(16) = 24220 - 15*c = 16114.0 us.
         */
        LLAMINAR_MTP_BELLMAN_HD static constexpr MTPDiscreteBucketCostModel
        rtx3090TP2Track79B() noexcept
        {
            return {
                .draft_hop_us = 8106.0 / 15.0,
                .verifier_m1_us = 7197.0,
                .verifier_m4_us = 9639.6,
                .verifier_m8_us = 12082.2,
                .verifier_m16_us = 16114.0,
            };
        }

        /**
         * @brief Calibrated live Release 2xRTX 3090 (sm_86, TP=2, DynamicDeviceEnvelope) ledger.
         *
         * Fitted to measured Release dynamic-mode decode transaction latencies across
         * UD-IQ1_S and UD-IQ1_M at all five observed depths (<= 0.08 ms error):
         *   T(0) = 7.25 ms, T(3) = 12.10 ms, T(6) = 14.63 ms, T(7) = 15.54 ms, T(15) = 22.50 ms,
         *   draft_hop_us = 870.0 us, verifier buckets V = {7.25, 9.49, 9.49, 9.50} ms.
         */
        LLAMINAR_MTP_BELLMAN_HD static constexpr MTPDiscreteBucketCostModel
        cudaTP2RTX3090Live() noexcept
        {
            return {
                .draft_hop_us = 870.0,
                .verifier_m1_us = 7250.0,
                .verifier_m4_us = 9490.0,
                .verifier_m8_us = 9490.0,
                .verifier_m16_us = 9500.0,
            };
        }

        /**
         * @brief Calibrated live Release 2xRTX 3090 + 4xMI50 TieredOverlay (ExactLogicalRows) ledger.
         *
         * Fitted to measured Switch #1 (1,2,3,4) post-R2_MI50 (fc526d703) Release decode latencies
         * across UD-Q4_K_XL / UD-Q6_K_XL / Q8_0:
         *   T(0) = 12.60 ms, T(3) = 19.80 ms, T(6) = 25.50 ms, T(7) = 27.40 ms, T(15) = 43.20 ms.
         * ExactLogicalRows executes exact M = d + 1 routed rows on the 4xMI50 mapped follower
         * (~1.90 ms/step draft+follower slope plus a +0.60 ms M=8 -> M=16 step).
         */
        LLAMINAR_MTP_BELLMAN_HD static constexpr MTPDiscreteBucketCostModel
        cudaTieredOverlay2x3090_4xMI50() noexcept
        {
            return {
                .draft_hop_us = 1900.0,
                .verifier_m1_us = 12600.0,
                .verifier_m4_us = 14100.0,
                .verifier_m8_us = 14100.0,
                .verifier_m16_us = 14700.0,
            };
        }

        /**
         * @brief Calibrated live Release heterogeneous 2xRTX 3090 + 4xMI50 Pipeline Parallel ledger.
         *
         * Fitted to measured Switch #1 (1,2,3,4) Release PP UD-Q4_K_XL decode latencies:
         *   T(0) = 7.55 ms, T(3) = 13.20 ms, T(7) = 17.34 ms, T(15) = 27.40 ms,
         *   draft_hop_us = 650.0 us.
         */
        LLAMINAR_MTP_BELLMAN_HD static constexpr MTPDiscreteBucketCostModel
        heterogeneousPP2x3090_4xMI50() noexcept
        {
            return {
                .draft_hop_us = 650.0,
                .verifier_m1_us = 7550.0,
                .verifier_m4_us = 11250.0,
                .verifier_m8_us = 12790.0,
                .verifier_m16_us = 17650.0,
            };
        }
    };

    /**
     * @brief 4-byte scalar selector for calibrated discrete bucket profiles.
     *
     * Using a scalar enum with direct constexpr switch arithmetic avoids
     * passing or returning a 40-byte struct inside GPU commit kernels, keeping
     * AMDGPU private_segment_fixed_size = 0 (PRIV=0) on gfx906 and gfx1100.
     */
    enum class MTPDiscreteBucketCostProfileId : uint32_t
    {
        None = 0u,
        RTX3090TP2Track79B = 1u,
        CUDATieredOverlay2x3090_4xMI50 = 2u,
        HeterogeneousPP2x3090_4xMI50 = 3u,
        CUDATP2RTX3090Live = 4u,
    };

    /** @brief Scalar transaction cost T(d) = d*c + V(b(d)) without struct storage. */
    LLAMINAR_MTP_BELLMAN_HD constexpr double mtpDiscreteBucketProfileTimeUs(
        MTPDiscreteBucketCostProfileId profile_id, uint32_t depth) noexcept
    {
        if (depth > kMTPBellmanMaxDepth)
            return 0.0;
        switch (profile_id)
        {
        case MTPDiscreteBucketCostProfileId::RTX3090TP2Track79B:
        {
            const double v = depth == 0u ? 7197.0
                : depth <= 3u ? 9639.6
                : depth <= 7u ? 12082.2 : 16114.0;
            return static_cast<double>(depth) * (8106.0 / 15.0) + v;
        }
        case MTPDiscreteBucketCostProfileId::CUDATieredOverlay2x3090_4xMI50:
        {
            const double v = depth == 0u ? 12600.0
                : depth <= 3u ? 14100.0
                : depth <= 7u ? 14100.0 : 14700.0;
            return static_cast<double>(depth) * 1900.0 + v;
        }
        case MTPDiscreteBucketCostProfileId::HeterogeneousPP2x3090_4xMI50:
        {
            const double v = depth == 0u ? 7550.0
                : depth <= 3u ? 11250.0
                : depth <= 7u ? 12790.0 : 17650.0;
            return static_cast<double>(depth) * 650.0 + v;
        }
        case MTPDiscreteBucketCostProfileId::CUDATP2RTX3090Live:
        {
            const double v = depth == 0u ? 7250.0
                : depth <= 3u ? 9490.0
                : depth <= 7u ? 9490.0 : 9500.0;
            return static_cast<double>(depth) * 870.0 + v;
        }
        case MTPDiscreteBucketCostProfileId::None:
            break;
        }
        return 0.0;
    }

    /** @brief Materialize host/test MTPDiscreteBucketCostModel from a scalar profile ID. */
    LLAMINAR_MTP_BELLMAN_HD constexpr MTPDiscreteBucketCostModel
    mtpDiscreteBucketCostModelForProfile(MTPDiscreteBucketCostProfileId profile_id) noexcept
    {
        switch (profile_id)
        {
        case MTPDiscreteBucketCostProfileId::RTX3090TP2Track79B:
            return MTPDiscreteBucketCostModel::rtx3090TP2Track79B();
        case MTPDiscreteBucketCostProfileId::CUDATieredOverlay2x3090_4xMI50:
            return MTPDiscreteBucketCostModel::cudaTieredOverlay2x3090_4xMI50();
        case MTPDiscreteBucketCostProfileId::HeterogeneousPP2x3090_4xMI50:
            return MTPDiscreteBucketCostModel::heterogeneousPP2x3090_4xMI50();
        case MTPDiscreteBucketCostProfileId::CUDATP2RTX3090Live:
            return MTPDiscreteBucketCostModel::cudaTP2RTX3090Live();
        case MTPDiscreteBucketCostProfileId::None:
            break;
        }
        return {};
    }

    /** @brief Host/device scalar double square root without pulling non-device overloads. */
    LLAMINAR_MTP_BELLMAN_HD double mtpBellmanSqrt(double x) noexcept
    {
        if (x <= 0.0)
            return 0.0;
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return ::sqrt(x);
#else
        return std::sqrt(x);
#endif
    }

    /**
     * @brief Single-bucket-tier censored search horizon for online upward promotion.
     *
     * Prevents blind extrapolation across two unseen discrete verifier cliffs
     * (e.g., jumping M=4 [d=3] or partial M=8 [d=4..6] into M=16 [d=8..15] without
     * first observing the full M=8 horizon d=7) and prevents bimodal/periodic
     * prompts with zero-accept runs from crossing UP into M=16 without strong
     * zero-failure M=8 saturation (Z == 0 and F/R >= 75%). When full_accepts == 0,
     * never extrapolates above current_depth.
     */
    LLAMINAR_MTP_BELLMAN_HD constexpr uint32_t mtpBellmanSearchHorizon(
        uint32_t current_depth,
        uint64_t runs,
        uint64_t zero_accepts,
        uint64_t full_accepts,
        uint32_t max_depth) noexcept
    {
        if (full_accepts == 0u)
            return current_depth < max_depth ? current_depth : max_depth;
        if (current_depth < 7u)
            return max_depth < 7u ? max_depth : 7u;
        if (current_depth == 7u)
        {
            const bool strong_m8_sat = (zero_accepts == 0u) && (4u * full_accepts >= 3u * runs);
            return strong_m8_sat ? max_depth : (max_depth < 7u ? max_depth : 7u);
        }
        return max_depth;
    }

    /**
     * @brief Finite-sample maturity gate preventing sub-window anti-correlated thrashing.
     *
     * Because the device controller continues accumulating observations up to window_size=16
     * whenever the policy holds (target_depth == current_depth), holding immature windows
     * until a full window R >= min_mature_runs (16) eliminates small-sample 7<->3 and
     * 7->15->7 oscillations while permitting early exit on unambiguous regime extremes:
     *   - severe acceptance collapse (mean accepted <= 0.50 with R >= 6 from d >= 3, or 0 accepts),
     *   - sustained M=4 saturation (>= 75% full accepts with R >= 8 at d <= 3),
     *   - unanimous M=8 saturation (100% full accepts and Z == 0 with R >= 12 at d >= 7).
     */
    LLAMINAR_MTP_BELLMAN_HD constexpr bool mtpBellmanWindowReadyForMove(
        uint32_t current_depth,
        uint64_t runs,
        uint64_t accepted,
        uint64_t zero_accepts,
        uint64_t full_accepts,
        uint32_t min_mature_runs = 16u) noexcept
    {
        if (runs >= min_mature_runs)
            return true;
        const bool total_zero = (current_depth > 1u) && (accepted == 0u);
        const bool severe_collapse = (current_depth > 2u) && (runs >= 6u) &&
                                     (2u * accepted <= runs);
        const bool clear_low_sat = (current_depth <= 3u) && (runs >= 8u) &&
                                   (4u * full_accepts >= 3u * runs);
        const bool clear_high_sat = (current_depth >= 7u) && (runs >= 12u) &&
                                    (zero_accepts == 0u) && (full_accepts == runs);
        return total_zero || severe_collapse || clear_low_sat || clear_high_sat;
    }

    /**
     * @brief Asymmetric hysteresis margin in basis points.
     *
     * Observed-horizon demotions (optimal_depth < current_depth) require the full
     * base_margin_bps (200 bps = 2.0%) to protect against finite-sample and bursty
     * acceptance variance. Unobserved-horizon promotions require base_margin_bps
     * (+100 bps if R < 16, +200 bps when crossing UP across the M=8 -> M=16 cliff).
     */
    LLAMINAR_MTP_BELLMAN_HD constexpr uint32_t mtpBellmanEffectiveMarginBps(
        uint32_t current_depth,
        uint32_t optimal_depth,
        uint64_t runs,
        uint32_t base_margin_bps) noexcept
    {
        if (optimal_depth < current_depth)
            return base_margin_bps;
        uint32_t bps = base_margin_bps + (runs < 16u ? 100u : 0u);
        if (current_depth <= 7u && optimal_depth > 7u)
            bps += 200u;
        return bps;
    }

    /**
     * @brief Trust-region right-censoring floor on non-collapse downward steps.
     *
     * True low-acceptance / collapse regimes (mean accepted <= 1.00, i.e. A <= R)
     * jump immediately to optimal_depth (e.g. 7 -> 1..3) in one window. In moderate
     * regimes (A > R), exits from M=16 (d > 7) return immediately to d = 7, while
     * intra-M=8 trims (d <= 7) step down by at most 1 hop per window to preserve
     * 6-token burst runs and prevent right-censoring overshoot and subsequent bounce.
     */
    LLAMINAR_MTP_BELLMAN_HD constexpr uint32_t mtpBellmanClampDemoteTarget(
        uint32_t current_depth,
        uint32_t optimal_depth,
        uint32_t min_depth,
        uint64_t runs,
        uint64_t accepted) noexcept
    {
        if (optimal_depth >= current_depth)
            return optimal_depth;
        if (accepted == 0u || accepted <= runs)
            return optimal_depth;
        if (current_depth > 7u)
            return optimal_depth >= 7u ? optimal_depth : (7u < min_depth ? min_depth : 7u);
        uint32_t floor_d = current_depth > 1u ? (current_depth - 1u) : min_depth;
        if (floor_d < min_depth)
            floor_d = min_depth;
        return optimal_depth > floor_d ? optimal_depth : floor_d;
    }

    /** @brief 1-sigma Beta(A+1, R-F+1) posterior lower confidence bound for unseen extension hops. */
    LLAMINAR_MTP_BELLMAN_HD double mtpBellmanExtensionRateLCB(
        uint64_t runs,
        uint64_t accepted,
        uint64_t full_accepts,
        double p_tail) noexcept
    {
        if (full_accepts == 0u)
            return 0.0;
        const double alpha = static_cast<double>(accepted) + 1.0;
        const double beta = static_cast<double>(runs - full_accepts) + 1.0;
        const double total = alpha + beta;
        const double mean = alpha / total;
        const double sd = mtpBellmanSqrt((alpha * beta) / (total * total * (total + 1.0)));
        const double lcb = mean > sd ? (mean - sd) : 0.0;
        return p_tail < lcb ? p_tail : lcb;
    }

    /** @brief Exact closed-form two-stage truncated-geometric MLE parameters. */
    struct MTPTwoStageSurvivalEstimate
    {
        double p0 = 0.0; ///< Empirical first-hop survival S_1 = (R - Z) / R.
        double p_tail = 0.0; ///< Exact MLE continuation rate on observed hops 1..d-1.
        double p_ext = 0.0; ///< Jeffreys-capped extension rate on unseen hops >= d (0 if F == 0).
    };

    /**
     * @brief Estimate exact two-stage survival probabilities from window counts.
     *
     * For truncated geometric outcomes L_j in {0..d} across R eligible runs:
     *   - Total accepted hops = A, total zero prefixes = Z, total full prefixes = F.
     *   - Exact empirical first-hop survival: p0 = (R - Z) / R.
     *   - Exact closed-form MLE for hops 1..d-1 conditioned on L >= 1:
     *       p_tail = (A - (R - Z)) / (A - F),
     *     which recovers p exactly for every stationary geometric chain (d >= 2),
     *     exact bimodal laws, and Track 79B's dip counterexample (2/5, 99/100, 99/100).
     *   - For unseen extension hops >= d when F > 0, apply the Jeffreys-smoothed
     *     geometric upper-tail cap min(p_tail, (A + 0.5) / (A + R - F + 1.0)) to
     *     prevent small-window overshooting; when F == 0, p_ext = 0 (censored tail).
     */
    LLAMINAR_MTP_BELLMAN_HD MTPTwoStageSurvivalEstimate estimateMTPTwoStageSurvivalMLE(
        uint32_t observed_depth,
        uint64_t runs,
        uint64_t accepted,
        uint64_t zero_accepts,
        uint64_t full_accepts) noexcept
    {
        MTPTwoStageSurvivalEstimate est{};
        if (observed_depth == 0u || observed_depth > kMTPBellmanMaxDepth ||
            runs == 0u || zero_accepts > runs || full_accepts > runs - zero_accepts ||
            accepted > static_cast<uint64_t>(observed_depth) * runs ||
            accepted == 0u || zero_accepts == runs)
        {
            return est;
        }
        const uint64_t nonzero = runs - zero_accepts;
        if (accepted < nonzero)
            return est;
        est.p0 = static_cast<double>(nonzero) / static_cast<double>(runs);
        if (observed_depth == 1u)
        {
            est.p_tail = est.p0;
        }
        else
        {
            const uint64_t tail_successes = accepted - nonzero;
            const uint64_t tail_trials = accepted > full_accepts ? (accepted - full_accepts) : 0u;
            est.p_tail = tail_trials > 0u
                ? static_cast<double>(tail_successes) / static_cast<double>(tail_trials)
                : 1.0;
            if (est.p_tail > 1.0)
                est.p_tail = 1.0;
        }
        if (full_accepts > 0u)
            est.p_ext = mtpBellmanExtensionRateLCB(runs, accepted, full_accepts, est.p_tail);
        return est;
    }

    /** @brief Compute S_k = prod_{i=0}^{k-1} p_i without local arrays or pow(). */
    LLAMINAR_MTP_BELLMAN_HD double mtpTwoStageSurvivalAt(
        uint32_t depth,
        uint32_t observed_depth,
        const MTPTwoStageSurvivalEstimate &est) noexcept
    {
        if (depth == 0u)
            return 1.0;
        double s = est.p0;
        for (uint32_t i = 1u; i < depth; ++i)
            s *= (i < observed_depth) ? est.p_tail : est.p_ext;
        return s;
    }

    /** @brief Compute E_d = sum_{k=0}^{d} S_k without local arrays or pow(). */
    LLAMINAR_MTP_BELLMAN_HD double mtpTwoStageExpectedProgressAt(
        uint32_t depth,
        uint32_t observed_depth,
        const MTPTwoStageSurvivalEstimate &est) noexcept
    {
        double expected = 1.0;
        double s = 1.0;
        for (uint32_t i = 0u; i < depth; ++i)
        {
            s *= (i == 0u) ? est.p0 : ((i < observed_depth) ? est.p_tail : est.p_ext);
            expected += s;
        }
        return expected;
    }

    /** @brief Result of the spill-free online Bellman-Dinkelbach window decision. */
    struct MTPBellmanWindowDecision
    {
        bool valid = false;
        uint32_t target_depth = 1u;
        uint32_t optimal_depth = 1u;
        double optimal_rate_per_us = 0.0;
        double incumbent_rate_per_us = 0.0;
    };

    /**
     * @brief Select the next depth via exact backward-induction Bellman DP and
     *        Dinkelbach renewal iteration over discrete verifier bucket cliffs.
     *
     * Executes identically on CPU host and CUDA/ROCm device threads with zero
     * allocations, zero local arrays, and fixed scalar arithmetic order:
     *   1. Validate integer window invariants and discrete bucket cost model.
     *   2. Compute the closed-form two-stage truncated-geometric MLE.
     *   3. Enforce censored-prefix safety: when full_accepts == 0, cap the
     *      search horizon at current_depth so no upward move occurs without
     *      observed full-prefix survival evidence.
     *   4. Run Dinkelbach fixed-point iteration with exact backward-induction
     *      Bellman DP (G_D = 0, G_d = max(0, delta_d + G_{d+1}), earliest-stop
     *      tie break) across [min_depth, search_max] to obtain the exact rate-
     *      maximizing depth d* over discrete verifier bucket cliffs.
     *   5. Move to d* only when its renewal rate exceeds incumbent_rate by more
     *      than stability_margin_bps basis points (default 200 bps = 2.0%),
     *      eliminating boundary churn while jumping immediately across bucket
     *      cliffs whenever justified.
     */
    LLAMINAR_MTP_BELLMAN_HD MTPBellmanWindowDecision selectMTPBellmanDepthFromWindow(
        uint32_t current_depth,
        uint64_t runs,
        uint64_t accepted,
        uint64_t zero_accepts,
        uint64_t full_accepts,
        uint32_t min_depth,
        uint32_t max_depth,
        const MTPDiscreteBucketCostModel &cost_model,
        uint32_t stability_margin_bps = 200u) noexcept
    {
        MTPBellmanWindowDecision out{};
        if (!cost_model.valid() ||
            min_depth == 0u || max_depth > kMTPBellmanMaxDepth || min_depth > max_depth ||
            current_depth < min_depth || current_depth > max_depth ||
            runs == 0u || zero_accepts > runs || full_accepts > runs - zero_accepts ||
            accepted > static_cast<uint64_t>(current_depth) * runs ||
            accepted < static_cast<uint64_t>(current_depth) * full_accepts)
        {
            return out;
        }
        const uint64_t nonzero = runs - zero_accepts;
        if (accepted < nonzero)
            return out;

        const MTPTwoStageSurvivalEstimate est = estimateMTPTwoStageSurvivalMLE(
            current_depth, runs, accepted, zero_accepts, full_accepts);

        // Censored-prefix & single-bucket-tier horizon invariant:
        // never extrapolate above current_depth when F == 0, never leap across
        // M=8 -> M=16 from d < 7, and require zero-failure M=8 saturation at d == 7.
        uint32_t search_max = mtpBellmanSearchHorizon(
            current_depth, runs, zero_accepts, full_accepts, max_depth);
        if (search_max < min_depth)
            search_max = min_depth;

        double lambda = 0.0;
        uint32_t optimal_depth = min_depth;
        for (uint32_t iter = 0u; iter < 8u; ++iter)
        {
            double continuation = 0.0;
            uint32_t stop_depth = search_max;
            for (uint32_t d = search_max; d-- > min_depth;)
            {
                const double s_next = mtpTwoStageSurvivalAt(d + 1u, current_depth, est);
                const double dt = cost_model.transactionTimeUs(d + 1u) -
                                  cost_model.transactionTimeUs(d);
                const double delta = s_next - lambda * dt;
                continuation += delta;
                if (continuation <= 0.0)
                {
                    continuation = 0.0;
                    stop_depth = d;
                }
            }
            const double e_stop = mtpTwoStageExpectedProgressAt(stop_depth, current_depth, est);
            const double t_stop = cost_model.transactionTimeUs(stop_depth);
            const double next_lambda = e_stop / t_stop;
            optimal_depth = stop_depth;
            if (next_lambda <= lambda * (1.0 + 1e-12))
            {
                lambda = next_lambda;
                break;
            }
            lambda = next_lambda;
        }

        const double e_cur = mtpTwoStageExpectedProgressAt(current_depth, current_depth, est);
        const double t_cur = cost_model.transactionTimeUs(current_depth);
        const double incumbent_rate = e_cur / t_cur;
        const bool mature = mtpBellmanWindowReadyForMove(
            current_depth, runs, accepted, zero_accepts, full_accepts);
        const uint32_t eff_margin_bps = mtpBellmanEffectiveMarginBps(
            current_depth, optimal_depth, runs, stability_margin_bps);
        const double margin_factor = 1.0 + static_cast<double>(eff_margin_bps) * 1e-4;

        uint32_t target_depth = current_depth;
        if (mature && optimal_depth != current_depth && lambda > margin_factor * incumbent_rate)
        {
            if (optimal_depth < current_depth)
            {
                const uint32_t clamped = mtpBellmanClampDemoteTarget(
                    current_depth, optimal_depth, min_depth, runs, accepted);
                if (clamped == optimal_depth)
                {
                    target_depth = optimal_depth;
                }
                else if (clamped < current_depth)
                {
                    const double clamped_rate =
                        mtpTwoStageExpectedProgressAt(clamped, current_depth, est) /
                        cost_model.transactionTimeUs(clamped);
                    if (clamped_rate > 1.005 * incumbent_rate)
                        target_depth = clamped;
                }
            }
            else
            {
                target_depth = optimal_depth;
            }
        }

        out.valid = true;
        out.optimal_depth = optimal_depth;
        out.optimal_rate_per_us = lambda;
        out.incumbent_rate_per_us = incumbent_rate;
        out.target_depth = target_depth;
        return out;
    }

    /**
     * @brief Zero-struct-storage scalar wrapper for GPU commit kernels (PRIV=0).
     *
     * Executes the exact same two-stage MLE + backward-induction Bellman DP +
     * Dinkelbach iteration as selectMTPBellmanDepthFromWindow(), returning the
     * selected target depth in [min_depth, max_depth] or 0 on invalid inputs.
     * Avoids all multi-word struct locals so AMDGPU allocates 0B private scratch.
     */
    LLAMINAR_MTP_BELLMAN_HD uint32_t selectMTPBellmanTargetDepthScalar(
        uint32_t current_depth,
        uint64_t runs,
        uint64_t accepted,
        uint64_t zero_accepts,
        uint64_t full_accepts,
        uint32_t min_depth,
        uint32_t max_depth,
        MTPDiscreteBucketCostProfileId profile_id,
        uint32_t stability_margin_bps = 200u) noexcept
    {
        if (profile_id == MTPDiscreteBucketCostProfileId::None ||
            min_depth == 0u || max_depth > kMTPBellmanMaxDepth || min_depth > max_depth ||
            current_depth < min_depth || current_depth > max_depth ||
            runs == 0u || zero_accepts > runs || full_accepts > runs - zero_accepts ||
            accepted > static_cast<uint64_t>(current_depth) * runs ||
            accepted < static_cast<uint64_t>(current_depth) * full_accepts)
        {
            return 0u;
        }
        const uint64_t nonzero = runs - zero_accepts;
        if (accepted < nonzero)
            return 0u;

        if (!mtpBellmanWindowReadyForMove(current_depth, runs, accepted, zero_accepts, full_accepts))
            return current_depth;

        double p0 = 0.0;
        double p_tail = 0.0;
        double p_ext = 0.0;
        if (accepted > 0u && nonzero > 0u)
        {
            p0 = static_cast<double>(nonzero) / static_cast<double>(runs);
            if (current_depth == 1u)
            {
                p_tail = p0;
            }
            else
            {
                const uint64_t tail_successes = accepted - nonzero;
                const uint64_t tail_trials = accepted > full_accepts ? (accepted - full_accepts) : 0u;
                p_tail = tail_trials > 0u
                    ? static_cast<double>(tail_successes) / static_cast<double>(tail_trials)
                    : 1.0;
                if (p_tail > 1.0)
                    p_tail = 1.0;
            }
            if (full_accepts > 0u)
                p_ext = mtpBellmanExtensionRateLCB(runs, accepted, full_accepts, p_tail);
        }

        uint32_t search_max = mtpBellmanSearchHorizon(
            current_depth, runs, zero_accepts, full_accepts, max_depth);
        if (search_max < min_depth)
            search_max = min_depth;

        double lambda = 0.0;
        uint32_t optimal_depth = min_depth;
        for (uint32_t iter = 0u; iter < 8u; ++iter)
        {
            double continuation = 0.0;
            uint32_t stop_depth = search_max;
            for (uint32_t d = search_max; d-- > min_depth;)
            {
                double s_next = p0;
                for (uint32_t i = 1u; i <= d; ++i)
                    s_next *= (i < current_depth) ? p_tail : p_ext;
                const double dt = mtpDiscreteBucketProfileTimeUs(profile_id, d + 1u) -
                                  mtpDiscreteBucketProfileTimeUs(profile_id, d);
                continuation += (s_next - lambda * dt);
                if (continuation <= 0.0)
                {
                    continuation = 0.0;
                    stop_depth = d;
                }
            }
            double e_stop = 1.0;
            double s = 1.0;
            for (uint32_t i = 0u; i < stop_depth; ++i)
            {
                s *= (i == 0u) ? p0 : ((i < current_depth) ? p_tail : p_ext);
                e_stop += s;
            }
            const double next_lambda = e_stop / mtpDiscreteBucketProfileTimeUs(profile_id, stop_depth);
            optimal_depth = stop_depth;
            if (next_lambda <= lambda * (1.0 + 1e-12))
            {
                lambda = next_lambda;
                break;
            }
            lambda = next_lambda;
        }

        double e_cur = 1.0;
        double s_cur = 1.0;
        for (uint32_t i = 0u; i < current_depth; ++i)
        {
            s_cur *= (i == 0u) ? p0 : p_tail;
            e_cur += s_cur;
        }
        const double incumbent_rate = e_cur / mtpDiscreteBucketProfileTimeUs(profile_id, current_depth);
        const uint32_t eff_margin_bps = mtpBellmanEffectiveMarginBps(
            current_depth, optimal_depth, runs, stability_margin_bps);
        const double margin_factor = 1.0 + static_cast<double>(eff_margin_bps) * 1e-4;
        if (optimal_depth == current_depth || lambda <= margin_factor * incumbent_rate)
            return current_depth;
        if (optimal_depth > current_depth)
            return optimal_depth;
        const uint32_t clamped = mtpBellmanClampDemoteTarget(
            current_depth, optimal_depth, min_depth, runs, accepted);
        if (clamped == optimal_depth)
            return optimal_depth;
        if (clamped >= current_depth)
            return current_depth;
        double e_clamped = 1.0;
        double s_clamped = 1.0;
        for (uint32_t i = 0u; i < clamped; ++i)
        {
            s_clamped *= (i == 0u) ? p0 : p_tail;
            e_clamped += s_clamped;
        }
        const double clamped_rate = e_clamped / mtpDiscreteBucketProfileTimeUs(profile_id, clamped);
        return clamped_rate > 1.005 * incumbent_rate ? clamped : current_depth;
    }

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    /**
     * @brief Exact reduced rational number (128-bit signed numerator/denominator)
     *        for host-side offline calibration and Track 79B algebraic proofs.
     *
     * Eliminates floating-point rounding error when proving exact Dinkelbach
     * fixed-point optimality, zero surplus, and discrete bucket-cliff witnesses.
     */
    struct MTPExactRational
    {
        __int128 num = 0;
        __int128 den = 1;

        static __int128 abs128(__int128 v) noexcept { return v < 0 ? -v : v; }

        static __int128 gcd128(__int128 a, __int128 b) noexcept
        {
            a = abs128(a);
            b = abs128(b);
            while (b != 0)
            {
                const __int128 r = a % b;
                a = b;
                b = r;
            }
            return a == 0 ? 1 : a;
        }

        void normalize()
        {
            if (den == 0)
                throw std::invalid_argument("MTPExactRational division by zero");
            if (den < 0)
            {
                num = -num;
                den = -den;
            }
            if (num == 0)
            {
                den = 1;
                return;
            }
            const __int128 g = gcd128(num, den);
            num /= g;
            den /= g;
        }

        MTPExactRational() = default;
        MTPExactRational(__int128 n, __int128 d = 1) : num(n), den(d) { normalize(); }

        double toDouble() const noexcept
        {
            return static_cast<double>(num) / static_cast<double>(den);
        }

        static __int128 checkedMul(__int128 a, __int128 b)
        {
            __int128 result = 0;
            if (__builtin_mul_overflow(a, b, &result))
                throw std::overflow_error("MTPExactRational 128-bit multiplication overflow");
            return result;
        }

        static __int128 checkedAdd(__int128 a, __int128 b)
        {
            __int128 result = 0;
            if (__builtin_add_overflow(a, b, &result))
                throw std::overflow_error("MTPExactRational 128-bit addition overflow");
            return result;
        }

        static __int128 checkedSub(__int128 a, __int128 b)
        {
            __int128 result = 0;
            if (__builtin_sub_overflow(a, b, &result))
                throw std::overflow_error("MTPExactRational 128-bit subtraction overflow");
            return result;
        }

        bool operator==(const MTPExactRational &o) const noexcept
        {
            return num == o.num && den == o.den;
        }
        bool operator!=(const MTPExactRational &o) const noexcept { return !(*this == o); }
        bool operator<(const MTPExactRational &o) const
        {
            return checkedMul(num, o.den) < checkedMul(o.num, den);
        }
        bool operator<=(const MTPExactRational &o) const { return !(o < *this); }
        bool operator>(const MTPExactRational &o) const { return o < *this; }
        bool operator>=(const MTPExactRational &o) const { return !(*this < o); }

        MTPExactRational operator+(const MTPExactRational &o) const
        {
            const __int128 g = gcd128(den, o.den);
            const __int128 left = checkedMul(num, o.den / g);
            const __int128 right = checkedMul(o.num, den / g);
            return MTPExactRational(checkedAdd(left, right), checkedMul(den / g, o.den));
        }
        MTPExactRational operator-(const MTPExactRational &o) const
        {
            const __int128 g = gcd128(den, o.den);
            const __int128 left = checkedMul(num, o.den / g);
            const __int128 right = checkedMul(o.num, den / g);
            return MTPExactRational(checkedSub(left, right), checkedMul(den / g, o.den));
        }
        MTPExactRational operator*(const MTPExactRational &o) const
        {
            const __int128 g1 = gcd128(num, o.den);
            const __int128 g2 = gcd128(o.num, den);
            return MTPExactRational(
                checkedMul(num / g1, o.num / g2),
                checkedMul(den / g2, o.den / g1));
        }
        MTPExactRational operator/(const MTPExactRational &o) const
        {
            if (o.num == 0)
                throw std::invalid_argument("MTPExactRational division by zero");
            const __int128 g1 = gcd128(num, o.num);
            const __int128 g2 = gcd128(o.den, den);
            return MTPExactRational(
                checkedMul(num / g1, o.den / g2),
                checkedMul(den / g2, o.num / g1));
        }
    };

    /** @brief Exact curve for one observable class up to horizon <= 15. */
    struct MTPBellmanExactCurve
    {
        uint32_t max_depth = 0u; ///< Horizon D in [0, 15].
        std::array<MTPExactRational, kMTPBellmanMaxDepth> hop_prob{}; ///< p[0..D-1] in [0, 1].
        std::array<MTPExactRational, kMTPBellmanMaxDepth + 1u> survival{}; ///< S[0..D].
        std::array<MTPExactRational, kMTPBellmanMaxDepth + 1u> expected{}; ///< E[0..D].
        std::array<MTPExactRational, kMTPBellmanMaxDepth + 1u> time{}; ///< T[0..D] > 0.
    };

    /**
     * @brief Build an exact Track 79B stopping curve from per-hop probabilities,
     *        per-depth verifier residuals V[0..D], and draft hop cost c.
     */
    inline MTPBellmanExactCurve buildMTPBellmanExactCurve(
        uint32_t max_depth,
        const MTPExactRational *hop_probs,
        const MTPExactRational *verifier_residuals,
        const MTPExactRational &draft_cost)
    {
        if (max_depth > kMTPBellmanMaxDepth || !verifier_residuals ||
            (max_depth > 0u && !hop_probs) || draft_cost < MTPExactRational(0))
            throw std::invalid_argument("Invalid Track 79B exact curve parameters");
        MTPBellmanExactCurve curve{};
        curve.max_depth = max_depth;
        curve.survival[0] = MTPExactRational(1);
        curve.expected[0] = MTPExactRational(1);
        for (uint32_t d = 0u; d <= max_depth; ++d)
        {
            curve.time[d] = MTPExactRational(static_cast<__int128>(d)) * draft_cost +
                            verifier_residuals[d];
            if (curve.time[d] <= MTPExactRational(0))
                throw std::invalid_argument("Transaction time must be strictly positive");
            if (d < max_depth)
            {
                if (hop_probs[d] < MTPExactRational(0) || hop_probs[d] > MTPExactRational(1))
                    throw std::invalid_argument("Conditional acceptance probability must lie in [0, 1]");
                curve.hop_prob[d] = hop_probs[d];
                curve.survival[d + 1u] = curve.survival[d] * hop_probs[d];
                curve.expected[d + 1u] = curve.expected[d] + curve.survival[d + 1u];
            }
        }
        return curve;
    }

    /** @brief Exact Bellman backward-induction result for one curve at rate lambda. */
    struct MTPBellmanExactResult
    {
        uint32_t stop_depth = 0u;
        MTPExactRational bellman_value{};
        std::array<MTPExactRational, kMTPBellmanMaxDepth + 1u> continuation{}; ///< G[0..D].
        std::array<MTPExactRational, kMTPBellmanMaxDepth + 1u> surplus{}; ///< F[d] = E[d] - lambda*T[d].
    };

    /**
     * @brief Exact backward-induction Bellman DP (Track 79B Theorem bellman_exact).
     *
     * Computes G_D = 0, G_d = max(0, delta_d(lambda) + G_{d+1}) for d = D-1..min_depth.
     * Ties (G_d <= 0) select the earliest stop, matching track79_exp.py::backward().
     */
    inline MTPBellmanExactResult solveMTPBellmanStoppingExact(
        const MTPBellmanExactCurve &curve,
        const MTPExactRational &rate,
        uint32_t min_depth = 0u)
    {
        if (min_depth > curve.max_depth)
            throw std::invalid_argument("Bellman min_depth exceeds curve max_depth");
        MTPBellmanExactResult res{};
        for (uint32_t d = 0u; d <= curve.max_depth; ++d)
            res.surplus[d] = curve.expected[d] - rate * curve.time[d];

        MTPExactRational best(0);
        uint32_t depth = curve.max_depth;
        res.continuation[curve.max_depth] = MTPExactRational(0);
        for (uint32_t d = curve.max_depth; d-- > min_depth;)
        {
            const MTPExactRational step =
                (curve.expected[d + 1u] - curve.expected[d]) -
                rate * (curve.time[d + 1u] - curve.time[d]);
            best = best + step;
            if (best <= MTPExactRational(0))
            {
                best = MTPExactRational(0);
                depth = d;
            }
            res.continuation[d] = best;
        }
        res.stop_depth = depth;
        res.bellman_value = res.surplus[min_depth] + best;
        return res;
    }

    /**
     * @brief Myopic 1-step stopping baseline (stops at first d with delta_d < 0).
     */
    inline uint32_t solveMTPMyopicStoppingExact(
        const MTPBellmanExactCurve &curve,
        const MTPExactRational &rate,
        uint32_t min_depth = 0u)
    {
        if (min_depth > curve.max_depth)
            throw std::invalid_argument("Myopic min_depth exceeds curve max_depth");
        for (uint32_t d = min_depth; d < curve.max_depth; ++d)
        {
            const MTPExactRational step =
                (curve.expected[d + 1u] - curve.expected[d]) -
                rate * (curve.time[d + 1u] - curve.time[d]);
            if (step < MTPExactRational(0))
                return d;
        }
        return curve.max_depth;
    }

    /**
     * @brief Exact 1-step marginal acceptance threshold tau_d(lambda) =
     *        lambda * (T(d+1) - T(d)) / S_d across a bucket boundary.
     */
    inline MTPExactRational mtpBucketCliffMarginalThresholdExact(
        const MTPBellmanExactCurve &curve,
        const MTPExactRational &rate,
        uint32_t depth)
    {
        if (depth >= curve.max_depth || curve.survival[depth] <= MTPExactRational(0))
            throw std::invalid_argument("Marginal threshold requires depth < D and positive survival");
        return (rate * (curve.time[depth + 1u] - curve.time[depth])) / curve.survival[depth];
    }

    /** @brief Exact shared-rate Dinkelbach mixture calibration result. */
    template <std::size_t NumClasses>
    struct MTPDinkelbachExactResult
    {
        MTPExactRational rate{}; ///< Optimal shared renewal rate (tokens / us).
        MTPExactRational expected_progress{}; ///< Aggregate E[L].
        MTPExactRational expected_time{}; ///< Aggregate E[T] (us).
        std::array<uint32_t, NumClasses> stop_depths{}; ///< Optimal Bellman depth per class.
        uint32_t iterations = 0u; ///< Exact Dinkelbach passes to zero surplus.
    };

    /**
     * @brief Shared-rate Dinkelbach fixed-point calibration over K observable classes.
     *
     * Evaluates solveMTPBellmanStoppingExact for every class at the SAME renewal
     * rate lambda and updates lambda <- E[L]/E[T] until exact aggregate surplus
     * E[L] - lambda*E[T] == 0 (Track 79B Theorem optimal_rate_zero).
     */
    template <std::size_t NumClasses>
    inline MTPDinkelbachExactResult<NumClasses> solveMTPDinkelbachMixtureExact(
        const std::array<MTPBellmanExactCurve, NumClasses> &curves,
        const std::array<MTPExactRational, NumClasses> &weights,
        uint32_t min_depth = 0u)
    {
        static_assert(NumClasses > 0u, "Dinkelbach mixture requires at least one class");
        MTPExactRational weight_sum(0);
        for (std::size_t k = 0u; k < NumClasses; ++k)
        {
            if (weights[k] <= MTPExactRational(0))
                throw std::invalid_argument("Class weights must be strictly positive");
            weight_sum = weight_sum + weights[k];
        }
        if (weight_sum != MTPExactRational(1))
            throw std::invalid_argument("Class weights must sum to 1");

        MTPDinkelbachExactResult<NumClasses> out{};
        MTPExactRational rate(0);
        for (uint32_t pass = 1u; pass <= 64u; ++pass)
        {
            MTPExactRational gain(0);
            MTPExactRational agg_e(0);
            MTPExactRational agg_t(0);
            for (std::size_t k = 0u; k < NumClasses; ++k)
            {
                const auto bellman = solveMTPBellmanStoppingExact(curves[k], rate, min_depth);
                out.stop_depths[k] = bellman.stop_depth;
                gain = gain + weights[k] * bellman.bellman_value;
                agg_e = agg_e + weights[k] * curves[k].expected[bellman.stop_depth];
                agg_t = agg_t + weights[k] * curves[k].time[bellman.stop_depth];
            }
            out.iterations = pass;
            out.expected_progress = agg_e;
            out.expected_time = agg_t;
            if (gain == MTPExactRational(0))
            {
                out.rate = rate;
                return out;
            }
            rate = agg_e / agg_t;
        }
        throw std::runtime_error("Dinkelbach fixed-point iteration failed to converge");
    }

    /** @brief FP64 stopping curve for one observable class up to horizon <= 15. */
    struct MTPBellmanDoubleCurve
    {
        uint32_t max_depth = 0u;
        std::array<double, kMTPBellmanMaxDepth> hop_prob{};
        std::array<double, kMTPBellmanMaxDepth + 1u> survival{};
        std::array<double, kMTPBellmanMaxDepth + 1u> expected{};
        std::array<double, kMTPBellmanMaxDepth + 1u> time{};
    };

    /** @brief Build an FP64 Track 79B stopping curve over a discrete bucket cost model. */
    inline MTPBellmanDoubleCurve buildMTPBellmanDoubleCurve(
        uint32_t max_depth,
        const double *hop_probs,
        const MTPDiscreteBucketCostModel &cost_model)
    {
        if (max_depth > kMTPBellmanMaxDepth || !cost_model.valid() ||
            (max_depth > 0u && !hop_probs))
            throw std::invalid_argument("Invalid FP64 Track 79B curve inputs");
        MTPBellmanDoubleCurve curve{};
        curve.max_depth = max_depth;
        curve.survival[0] = 1.0;
        curve.expected[0] = 1.0;
        for (uint32_t d = 0u; d <= max_depth; ++d)
        {
            curve.time[d] = cost_model.transactionTimeUs(d);
            if (!(curve.time[d] > 0.0) || !std::isfinite(curve.time[d]))
                throw std::invalid_argument("Transaction time must be finite and positive");
            if (d < max_depth)
            {
                if (!std::isfinite(hop_probs[d]) || hop_probs[d] < 0.0 || hop_probs[d] > 1.0)
                    throw std::invalid_argument("Hop probability must lie in [0, 1]");
                curve.hop_prob[d] = hop_probs[d];
                curve.survival[d + 1u] = curve.survival[d] * hop_probs[d];
                curve.expected[d + 1u] = curve.expected[d] + curve.survival[d + 1u];
            }
        }
        return curve;
    }

    /** @brief Fast FP64 Bellman backward-induction result for arbitrary per-depth arrays. */
    struct MTPBellmanDoubleResult
    {
        uint32_t stop_depth = 0u;
        double bellman_value = 0.0;
        double expected_progress = 0.0;
        double transaction_time = 0.0;
        std::array<double, kMTPBellmanMaxDepth + 1u> continuation{};
        std::array<double, kMTPBellmanMaxDepth + 1u> surplus{};
    };

    /**
     * @brief FP64 backward-induction Bellman DP over arbitrary per-depth costs.
     */
    inline MTPBellmanDoubleResult solveMTPBellmanStoppingDouble(
        uint32_t max_depth,
        const double *hop_probs,
        const double *transaction_times,
        double rate,
        uint32_t min_depth = 0u)
    {
        if (max_depth > kMTPBellmanMaxDepth || min_depth > max_depth ||
            !transaction_times || (max_depth > 0u && !hop_probs) || !std::isfinite(rate))
            throw std::invalid_argument("Invalid FP64 Bellman inputs");
        std::array<double, kMTPBellmanMaxDepth + 1u> survival{};
        std::array<double, kMTPBellmanMaxDepth + 1u> expected{};
        survival[0] = 1.0;
        expected[0] = 1.0;
        for (uint32_t d = 0u; d <= max_depth; ++d)
        {
            if (!(transaction_times[d] > 0.0) || !std::isfinite(transaction_times[d]))
                throw std::invalid_argument("Transaction times must be finite and positive");
            if (d < max_depth)
            {
                if (!std::isfinite(hop_probs[d]) || hop_probs[d] < 0.0 || hop_probs[d] > 1.0)
                    throw std::invalid_argument("Hop probabilities must lie in [0, 1]");
                survival[d + 1u] = survival[d] * hop_probs[d];
                expected[d + 1u] = expected[d] + survival[d + 1u];
            }
        }
        MTPBellmanDoubleResult out{};
        for (uint32_t d = 0u; d <= max_depth; ++d)
            out.surplus[d] = expected[d] - rate * transaction_times[d];

        double best = 0.0;
        uint32_t stop = max_depth;
        out.continuation[max_depth] = 0.0;
        for (uint32_t d = max_depth; d-- > min_depth;)
        {
            const double delta = survival[d + 1u] - rate * (transaction_times[d + 1u] - transaction_times[d]);
            best += delta;
            if (best <= 0.0)
            {
                best = 0.0;
                stop = d;
            }
            out.continuation[d] = best;
        }
        out.stop_depth = stop;
        out.bellman_value = out.surplus[min_depth] + best;
        out.expected_progress = expected[stop];
        out.transaction_time = transaction_times[stop];
        return out;
    }

    /** @brief FP64 backward-induction Bellman DP over a prebuilt curve. */
    inline MTPBellmanDoubleResult solveMTPBellmanStoppingDouble(
        const MTPBellmanDoubleCurve &curve,
        double rate,
        uint32_t min_depth = 0u)
    {
        return solveMTPBellmanStoppingDouble(
            curve.max_depth, curve.hop_prob.data(), curve.time.data(), rate, min_depth);
    }

    /** @brief FP64 myopic 1-step stopping baseline over a prebuilt curve. */
    inline uint32_t solveMTPMyopicStoppingDouble(
        const MTPBellmanDoubleCurve &curve,
        double rate,
        uint32_t min_depth = 0u)
    {
        if (min_depth > curve.max_depth || !std::isfinite(rate))
            throw std::invalid_argument("Invalid FP64 myopic inputs");
        for (uint32_t d = min_depth; d < curve.max_depth; ++d)
        {
            const double delta =
                (curve.expected[d + 1u] - curve.expected[d]) -
                rate * (curve.time[d + 1u] - curve.time[d]);
            if (delta < 0.0)
                return d;
        }
        return curve.max_depth;
    }

    /** @brief FP64 1-step bucket-cliff threshold tau_d(lambda) = lambda*(T(d+1)-T(d))/S_d. */
    inline double mtpBucketCliffMarginalThresholdDouble(
        const MTPBellmanDoubleCurve &curve,
        double rate,
        uint32_t depth)
    {
        if (depth >= curve.max_depth || !(curve.survival[depth] > 0.0) || !std::isfinite(rate))
            throw std::invalid_argument("Invalid FP64 marginal threshold inputs");
        return rate * (curve.time[depth + 1u] - curve.time[depth]) / curve.survival[depth];
    }

    /** @brief FP64 shared-rate Dinkelbach mixture calibration result. */
    template <std::size_t NumClasses>
    struct MTPDinkelbachDoubleResult
    {
        double rate = 0.0; ///< Optimal shared renewal rate (tokens / us).
        double expected_progress = 0.0; ///< Aggregate E[L].
        double expected_time = 0.0; ///< Aggregate E[T] (us).
        std::array<uint32_t, NumClasses> stop_depths{}; ///< Optimal Bellman depth per class.
        uint32_t iterations = 0u; ///< Dinkelbach passes to fixed point.
    };

    /**
     * @brief Shared-rate Dinkelbach fixed-point calibration in FP64 over K classes.
     */
    template <std::size_t NumClasses>
    inline MTPDinkelbachDoubleResult<NumClasses> solveMTPDinkelbachMixtureDouble(
        const std::array<MTPBellmanDoubleCurve, NumClasses> &curves,
        const std::array<double, NumClasses> &weights,
        uint32_t min_depth = 0u)
    {
        static_assert(NumClasses > 0u, "Dinkelbach mixture requires at least one class");
        double weight_sum = 0.0;
        for (std::size_t k = 0u; k < NumClasses; ++k)
        {
            if (!std::isfinite(weights[k]) || !(weights[k] > 0.0))
                throw std::invalid_argument("Class weights must be finite and positive");
            weight_sum += weights[k];
        }
        if (std::fabs(weight_sum - 1.0) > 1e-12)
            throw std::invalid_argument("Class weights must sum to 1");

        MTPDinkelbachDoubleResult<NumClasses> out{};
        double rate = 0.0;
        for (uint32_t pass = 1u; pass <= 64u; ++pass)
        {
            double gain = 0.0;
            double agg_e = 0.0;
            double agg_t = 0.0;
            for (std::size_t k = 0u; k < NumClasses; ++k)
            {
                const auto bellman = solveMTPBellmanStoppingDouble(curves[k], rate, min_depth);
                out.stop_depths[k] = bellman.stop_depth;
                gain += weights[k] * bellman.bellman_value;
                agg_e += weights[k] * bellman.expected_progress;
                agg_t += weights[k] * bellman.transaction_time;
            }
            out.iterations = pass;
            out.expected_progress = agg_e;
            out.expected_time = agg_t;
            const double next_rate = agg_e / agg_t;
            if (std::fabs(gain) <= 1e-13 || next_rate <= rate * (1.0 + 1e-15))
            {
                out.rate = next_rate;
                return out;
            }
            rate = next_rate;
        }
        throw std::runtime_error("FP64 Dinkelbach fixed-point iteration failed to converge");
    }
#endif // !__CUDA_ARCH__ && !__HIP_DEVICE_COMPILE__
} // namespace llaminar2

#undef LLAMINAR_MTP_BELLMAN_HD
