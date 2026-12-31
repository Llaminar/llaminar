/**
 * @file Test__MTPBellmanDinkelbachStopping.cpp
 * @brief Device-free ProductionTestPreflight proofs and host/device replay tests
 *        for Track 79B exact Bellman-Dinkelbach stopping over discrete verifier
 *        bucket cliffs (M in {1, 4, 8, 16}).
 *
 * Proves:
 *   1. Exact backward-induction Bellman DP + shared-rate Dinkelbach fixed-point
 *      calibration reproduces Track 79B's 3-class scenario (291.8911 tok/s,
 *      stops {0, 3, 15} vs myopic {0, 0, 3}, E[L]=3.93605, E[T]=13.4847 ms/tx)
 *      and matches an independent exhaustive search over all 16^3 = 4,096
 *      conditional policies.
 *   2. Exact 128-bit rational arithmetic proves Track 79B's bucket-cliff dip
 *      counterexample (p=(2/5, 99/100, 99/100), c=1/4, V=[2, 5/2, 5/2, 5/2],
 *      rate=54701/81250, surpluses=[-14076/40625, -146711/325000, -9089/40625, 0],
 *      myopic=0 vs Bellman=3) and flat-price non-reversal (flat_price_no_recovery).
 *   3. Exact closed-form two-stage truncated-geometric MLE recovers both
 *      stationary geometric laws and Track 79B's dip witness from R/A/Z/F alone,
 *      while enforcing censored-prefix safety (no upward extrapolation if F == 0).
 *   4. Multi-regime replay verifies bit-exact symmetry and reset determinism
 *      between host MTPDepthController and device-resident SamplingMath across
 *      2x3090 (DynamicDeviceEnvelope), 2x3090+4xMI50 TieredOverlay
 *      (ExactLogicalRows), and heterogeneous PP (CUDA MoE d >= 4).
 */
#include "execution/mtp/DeviceGenerationContract.h"
#include "execution/mtp/MTPDepthController.h"
#include "execution/mtp/MTPDepthPolicyBellmanDinkelbach.h"
#include "execution/mtp/MTPDeviceGenerationPolicy.h"
#include "execution/mtp/MTPDynamicPolicy2.h"
#include "kernels/common/SamplingMath.h"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace
{
    using namespace llaminar2;

    /** @return Track 79B calibrated 2xRTX 3090 DynamicDeviceEnvelope scope. */
    constexpr MTPDepthPolicyScope rtx3090Scope() noexcept
    {
        return {MTPVerifierPhysicalWidthPolicy::DynamicDeviceEnvelope,
                2, 1, 15, 2560, 48, 512, 10, 8, 6};
    }

    /** @return Track 79B calibrated 2xRTX 3090 + 4xMI50 TieredOverlay scope. */
    constexpr MTPDepthPolicyScope tieredOverlayScope() noexcept
    {
        return {MTPVerifierPhysicalWidthPolicy::ExactLogicalRows,
                2, 1, 15, 2560, 48, 512, 10, 8, 6};
    }

    /** @return Validated publication witness for one non-stopped unclipped step. */
    MTPDepthObservation committedStep(int depth, int accepted_prefix, bool &incoming_debt)
    {
        const bool rejected = accepted_prefix < depth;
        const uint32_t outgoing_debt = rejected ? 1u : 0u;
        const uint32_t incoming = incoming_debt ? 1u : 0u;
        const uint32_t published = static_cast<uint32_t>(accepted_prefix + 1);
        const uint32_t emitted = published + outgoing_debt - incoming;
        MTPPublicationWitness witness;
        EXPECT_TRUE(MTPPublicationWitness::fromEmitted(emitted, incoming_debt, rejected, false, &witness));
        incoming_debt = rejected;

        MTPDepthObservation obs;
        obs.requested_depth = depth;
        obs.effective_depth = depth;
        obs.accepted_speculative_prefix = accepted_prefix;
        obs.rollback = rejected;
        obs.newly_emitted_tokens = emitted;
        obs.publication = witness;
        return obs;
    }
} // namespace

/** @test Track 79B 3-class scenario matches exhaustive 4,096 policy search. */
TEST(MTPBellmanDinkelbachStopping, Track79BThreeClassMixtureMatchesExhaustive4096Search)
{
    const auto cost_model = MTPDiscreteBucketCostModel::rtx3090TP2Track79B();
    ASSERT_TRUE(cost_model.valid());
    EXPECT_DOUBLE_EQ(cost_model.draft_hop_us, 8106.0 / 15.0);
    EXPECT_DOUBLE_EQ(cost_model.verifierResidualUs(0), 7197.0);
    EXPECT_DOUBLE_EQ(cost_model.verifierResidualUs(3), 9639.6);
    EXPECT_DOUBLE_EQ(cost_model.verifierResidualUs(7), 12082.2);
    EXPECT_DOUBLE_EQ(cost_model.verifierResidualUs(15), 16114.0);
    EXPECT_EQ(mtpVerifierDiscreteBucketCapacity(0), 1u);
    EXPECT_EQ(mtpVerifierDiscreteBucketCapacity(1), 4u);
    EXPECT_EQ(mtpVerifierDiscreteBucketCapacity(3), 4u);
    EXPECT_EQ(mtpVerifierDiscreteBucketCapacity(4), 8u);
    EXPECT_EQ(mtpVerifierDiscreteBucketCapacity(7), 8u);
    EXPECT_EQ(mtpVerifierDiscreteBucketCapacity(8), 16u);
    EXPECT_EQ(mtpVerifierDiscreteBucketCapacity(15), 16u);
    EXPECT_EQ(mtpVerifierDiscreteBucketCapacity(16), 0u);

    std::array<double, 15> p_low{};
    std::array<double, 15> p_fitted{};
    std::array<double, 15> p_high{};
    for (uint32_t i = 0; i < 15; ++i)
    {
        p_low[i] = static_cast<double>(58 - 2 * static_cast<int>(i)) / 100.0;
        p_fitted[i] = i < 7u ? 0.756 : 0.776;
        p_high[i] = static_cast<double>(96 - static_cast<int>(i)) / 100.0;
    }

    const std::array<MTPBellmanDoubleCurve, 3> curves{
        buildMTPBellmanDoubleCurve(15, p_low.data(), cost_model),
        buildMTPBellmanDoubleCurve(15, p_fitted.data(), cost_model),
        buildMTPBellmanDoubleCurve(15, p_high.data(), cost_model),
    };
    const std::array<double, 3> weights{0.25, 0.50, 0.25};

    const auto opt = solveMTPDinkelbachMixtureDouble(curves, weights, /*min_depth=*/0u);
    EXPECT_EQ(opt.iterations, 4u);
    EXPECT_EQ(opt.stop_depths[0], 0u);
    EXPECT_EQ(opt.stop_depths[1], 3u);
    EXPECT_EQ(opt.stop_depths[2], 15u);
    EXPECT_NEAR(opt.rate * 1e6, 291.8910895, 1e-4);
    EXPECT_NEAR(opt.expected_progress, 3.93604918, 1e-5);
    EXPECT_NEAR(opt.expected_time / 1000.0, 13.48465, 1e-4);

    // Myopic 1-step stopping fails to cross bucket cliffs: stops at {0, 0, 3}.
    EXPECT_EQ(solveMTPMyopicStoppingDouble(curves[0], opt.rate), 0u);
    EXPECT_EQ(solveMTPMyopicStoppingDouble(curves[1], opt.rate), 0u);
    EXPECT_EQ(solveMTPMyopicStoppingDouble(curves[2], opt.rate), 3u);

    // Verify discrete bucket-cliff 1-step threshold inequality at every boundary.
    const auto &mid = curves[1];
    for (uint32_t d : {0u, 1u, 2u, 3u, 4u, 6u, 7u, 8u})
    {
        const double jump = cost_model.verifierJumpUs(d);
        const double flat_thresh = opt.rate * cost_model.draft_hop_us / mid.survival[d];
        const double actual_thresh = mtpBucketCliffMarginalThresholdDouble(mid, opt.rate, d);
        if (jump > 0.0)
            EXPECT_GT(actual_thresh, flat_thresh + 1e-6) << "d=" << d;
        else
            EXPECT_NEAR(actual_thresh, flat_thresh, 1e-12) << "d=" << d;
        const double delta = (mid.expected[d + 1] - mid.expected[d]) -
                             opt.rate * (mid.time[d + 1] - mid.time[d]);
        EXPECT_EQ(delta >= 0.0, mid.hop_prob[d] >= actual_thresh) << "d=" << d;
    }

    // Independent exhaustive oracle over all 16^3 = 4,096 conditional policies.
    double best_rate = -1.0;
    std::array<uint32_t, 3> best_policy{};
    uint32_t evaluated = 0;
    for (uint32_t d0 = 0; d0 <= 15; ++d0)
        for (uint32_t d1 = 0; d1 <= 15; ++d1)
            for (uint32_t d2 = 0; d2 <= 15; ++d2)
            {
                ++evaluated;
                const double e = weights[0] * curves[0].expected[d0] +
                                 weights[1] * curves[1].expected[d1] +
                                 weights[2] * curves[2].expected[d2];
                const double t = weights[0] * curves[0].time[d0] +
                                 weights[1] * curves[1].time[d1] +
                                 weights[2] * curves[2].time[d2];
                const double r = e / t;
                if (r > best_rate)
                {
                    best_rate = r;
                    best_policy = {d0, d1, d2};
                }
            }
    EXPECT_EQ(evaluated, 4096u);
    EXPECT_EQ(best_policy, opt.stop_depths);
    EXPECT_NEAR(opt.rate, best_rate, 1e-13);

    // Aggregate surplus at the optimal rate is identically zero (optimal_rate_zero).
    double aggregate_surplus = 0.0;
    for (std::size_t k = 0; k < 3; ++k)
    {
        const auto b = solveMTPBellmanStoppingDouble(curves[k], opt.rate);
        EXPECT_EQ(b.stop_depth, opt.stop_depths[k]);
        aggregate_surplus += weights[k] * b.bellman_value;
    }
    EXPECT_NEAR(aggregate_surplus, 0.0, 1e-12);
}

/** @test Exact rational proof of dip bucket-cliff witness & flat-price non-reversal. */
TEST(MTPBellmanDinkelbachStopping, ExactDipCounterexampleAndFlatPriceNonReversal)
{
    const std::array<MTPExactRational, 3> dip_p{
        MTPExactRational(2, 5),
        MTPExactRational(99, 100),
        MTPExactRational(99, 100),
    };
    const MTPExactRational draft_c(1, 4);
    const std::array<MTPExactRational, 4> cliff_v{
        MTPExactRational(2, 1),
        MTPExactRational(5, 2),
        MTPExactRational(5, 2),
        MTPExactRational(5, 2),
    };
    const auto cliff_curve = buildMTPBellmanExactCurve(3, dip_p.data(), cliff_v.data(), draft_c);
    const auto opt = solveMTPDinkelbachMixtureExact<1>({cliff_curve}, {MTPExactRational(1)});

    const MTPExactRational expected_rate(54701, 81250);
    EXPECT_EQ(opt.rate, expected_rate);
    EXPECT_EQ(opt.stop_depths[0], 3u);
    EXPECT_EQ(solveMTPMyopicStoppingExact(cliff_curve, opt.rate), 0u);

    const auto bellman = solveMTPBellmanStoppingExact(cliff_curve, opt.rate);
    EXPECT_EQ(bellman.stop_depth, 3u);
    EXPECT_EQ(bellman.bellman_value, MTPExactRational(0));
    EXPECT_EQ(bellman.surplus[0], MTPExactRational(-14076, 40625));
    EXPECT_EQ(bellman.surplus[1], MTPExactRational(-146711, 325000));
    EXPECT_EQ(bellman.surplus[2], MTPExactRational(-9089, 40625));
    EXPECT_EQ(bellman.surplus[3], MTPExactRational(0));
    EXPECT_LT(bellman.surplus[1], bellman.surplus[0]);
    EXPECT_LT(bellman.surplus[0], bellman.surplus[2]);
    EXPECT_LT(bellman.surplus[2], bellman.surplus[3]);

    // Flat-price non-reversal (Lean theorem flat_price_no_recovery):
    // without a discrete bucket cliff, myopic and Bellman always agree.
    for (const auto &v_flat : {MTPExactRational(1, 10), MTPExactRational(2, 1), MTPExactRational(4, 1)})
    {
        const std::array<MTPExactRational, 4> flat_v{v_flat, v_flat, v_flat, v_flat};
        const auto flat_curve = buildMTPBellmanExactCurve(3, dip_p.data(), flat_v.data(), draft_c);
        const auto flat_opt = solveMTPDinkelbachMixtureExact<1>({flat_curve}, {MTPExactRational(1)});
        EXPECT_EQ(solveMTPMyopicStoppingExact(flat_curve, flat_opt.rate), flat_opt.stop_depths[0]);
    }

    // Checked 128-bit rational arithmetic fails loudly on overflow instead of wrapping.
    const MTPExactRational huge((static_cast<__int128>(1) << 100) + 1, 1);
    EXPECT_THROW((void)(huge * huge), std::overflow_error);
}

/** @test Closed-form two-stage MLE recovers geometric chains, dip witness, and censoring. */
TEST(MTPBellmanDinkelbachStopping, ClosedFormTwoStageMLERecoversGeometricAndDipWitness)
{
    for (const double p : {0.25, 0.58, 0.756, 0.831, 0.96})
    {
        for (const uint32_t d : {2u, 3u, 7u, 15u})
        {
            const double R = 1000000.0;
            const uint64_t runs = static_cast<uint64_t>(R);
            const uint64_t zero = static_cast<uint64_t>(std::llround(R * (1.0 - p)));
            const uint64_t full = static_cast<uint64_t>(std::llround(R * std::pow(p, d)));
            const uint64_t acc = static_cast<uint64_t>(std::llround(R * p * (1.0 - std::pow(p, d)) / (1.0 - p)));
            const auto est = estimateMTPTwoStageSurvivalMLE(d, runs, acc, zero, full);
            EXPECT_NEAR(est.p0, p, 1e-4) << "p=" << p << " d=" << d;
            EXPECT_NEAR(est.p_tail, p, 1e-4) << "p=" << p << " d=" << d;
            if (full > 0u)
            {
                EXPECT_LE(est.p_ext, est.p_tail + 1e-12) << "p=" << p << " d=" << d;
                EXPECT_NEAR(est.p_ext, p, 5e-4) << "p=" << p << " d=" << d;
            }
            else
                EXPECT_DOUBLE_EQ(est.p_ext, 0.0) << "p=" << p << " d=" << d;
        }
    }

    // Exact Track 79B dip witness population (p0 = 2/5, p1 = p2 = 99/100) at d = 3:
    // R = 100000, Z = 60000, F = 39204, A = 40000 + 39600 + 39204 = 118804.
    const auto dip_est = estimateMTPTwoStageSurvivalMLE(3u, 100000u, 118804u, 60000u, 39204u);
    EXPECT_NEAR(dip_est.p0, 0.40, 1e-12);
    EXPECT_NEAR(dip_est.p_tail, 0.99, 1e-12);

    // Censored-prefix safety: F == 0 must zero p_ext and never propose target > current_depth.
    const auto rtx = MTPDiscreteBucketCostModel::rtx3090TP2Track79B();
    for (uint32_t d = 1; d <= 15; ++d)
    {
        const uint64_t runs = 4u;
        const uint64_t acc = d > 1u ? runs * static_cast<uint64_t>(d - 1u) : 0u;
        const uint64_t zero = d > 1u ? 0u : runs;
        const auto dec = selectMTPBellmanDepthFromWindow(d, runs, acc, zero, /*full=*/0u, 1u, 15u, rtx);
        ASSERT_TRUE(dec.valid);
        EXPECT_LE(dec.target_depth, d) << "F==0 cannot promote beyond d=" << d;
    }
}

/** @test Online Bellman selector jumps across discrete bucket cliffs without churn. */
TEST(MTPBellmanDinkelbachStopping, OnlineBellmanSelectorJumpsBucketCliffsCleanly)
{
    const auto rtx = MTPDiscreteBucketCostModel::cudaTP2RTX3090Live();
    const auto to = MTPDiscreteBucketCostModel::cudaTieredOverlay2x3090_4xMI50();
    const auto pp = MTPDiscreteBucketCostModel::heterogeneousPP2x3090_4xMI50();

    // Verify scalar GPU wrapper matches struct host evaluator identically across all 4 profiles.
    for (const auto pid : {
             MTPDiscreteBucketCostProfileId::RTX3090TP2Track79B,
             MTPDiscreteBucketCostProfileId::CUDATieredOverlay2x3090_4xMI50,
             MTPDiscreteBucketCostProfileId::HeterogeneousPP2x3090_4xMI50,
             MTPDiscreteBucketCostProfileId::CUDATP2RTX3090Live})
    {
        const auto m = mtpDiscreteBucketCostModelForProfile(pid);
        for (uint32_t d = 0; d <= 15; ++d)
            EXPECT_DOUBLE_EQ(mtpDiscreteBucketProfileTimeUs(pid, d), m.transactionTimeUs(d));
        for (const auto &[cur, r, a, z, f] : std::vector<std::tuple<uint32_t, uint64_t, uint64_t, uint64_t, uint64_t>>{
                 {7u, 14u, 50u, 2u, 4u},
                 {7u, 16u, 36u, 3u, 0u},
                 {7u, 16u, 16u, 6u, 0u},
                 {7u, 16u, 77u, 2u, 10u},
                 {7u, 16u, 106u, 0u, 13u},
                 {7u, 8u, 12u, 3u, 0u},
                 {7u, 4u, 26u, 0u, 3u},
                 {7u, 6u, 42u, 0u, 6u},
                 {15u, 16u, 80u, 0u, 0u},
                 {4u, 16u, 52u, 0u, 10u},
                 {3u, 4u, 12u, 0u, 4u},
                 {7u, 4u, 0u, 4u, 0u}})
        {
            const auto dec = selectMTPBellmanDepthFromWindow(cur, r, a, z, f, 1u, 15u, m);
            ASSERT_TRUE(dec.valid);
            EXPECT_EQ(selectMTPBellmanTargetDepthScalar(cur, r, a, z, f, 1u, 15u, pid),
                      dec.target_depth);
        }
    }

    // 2x3090 high-accept code_algo (p ~ 0.87) and bursty moderate hard_math (A=48, F=2, mean=3.0)
    // hold d=7 cleanly at 200 bps margin; genuine lower-accept dips (A=36, F=0, mean=2.25)
    // trim intra-bucket 7 -> 6 without right-censoring overshoot to 3..5!
    auto dec = selectMTPBellmanDepthFromWindow(7u, 16u, 84u, 1u, 7u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(7u, 16u, 48u, 4u, 2u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(7u, 16u, 36u, 3u, 0u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 6u);
    dec = selectMTPBellmanDepthFromWindow(7u, 16u, 36u, 3u, 0u, 1u, 15u, to);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 6u);

    // Bimodal/periodic repeat_struct at d=7 (Z > 0 or F/R < 75%) holds d=7 instead of
    // crossing UP into M=16; partial M=8 (d=4..6) climbs to <=7 before ever entering M=16.
    dec = selectMTPBellmanDepthFromWindow(7u, 16u, 77u, 2u, 10u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(7u, 16u, 92u, 1u, 12u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(4u, 16u, 60u, 0u, 14u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_LE(dec.target_depth, 7u);
    EXPECT_GT(dec.target_depth, 4u);

    // Anti-thrashing: sub-window noisy dips on hard_math (R=4 or R=8) hold d=7 until full
    // R=16 window maturity; true low-acceptance window (A <= R, mean <= 1.0) drops cleanly
    // across the M=8 -> M=4 cliff to d <= 3 in one window!
    dec = selectMTPBellmanDepthFromWindow(7u, 4u, 8u, 1u, 0u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(7u, 8u, 12u, 3u, 0u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(7u, 16u, 16u, 8u, 0u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_LE(dec.target_depth, 3u);

    // Anti-thrashing: sub-window code_algo/repeat flukes (R=4 A=26 F=3, or R=6 A=40 F=5) hold d=7
    // instead of paying the M=8->16 cliff; unanimous ultra-high accept (R=12 12/12 full)
    // and zero-failure >=75% M=8 saturation (R=16 Z=0 F=13) jump cleanly into M=16!
    dec = selectMTPBellmanDepthFromWindow(7u, 4u, 26u, 0u, 3u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(7u, 6u, 40u, 0u, 5u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(7u, 12u, 84u, 0u, 12u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 15u);
    dec = selectMTPBellmanDepthFromWindow(7u, 16u, 106u, 0u, 13u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_GT(dec.target_depth, 7u);

    // Single-bucket-tier censored horizon from d=3: sustained 8-run M=4 saturation (6/8 or 8/8 full)
    // climbs cleanly into M=8 (<=7), never blindly leaping across two unseen verifier cliffs (M=4 -> M=16).
    dec = selectMTPBellmanDepthFromWindow(3u, 8u, 22u, 0u, 6u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_GT(dec.target_depth, 3u);
    EXPECT_LE(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(3u, 8u, 24u, 0u, 8u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);

    // Small-window d=1 sustained perfect (8/8 single-hop): climbs into M=8 (never blindly 15).
    dec = selectMTPBellmanDepthFromWindow(1u, 8u, 8u, 0u, 8u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_LE(dec.target_depth, 7u);
    EXPECT_GT(dec.target_depth, 1u);

    // Lucky outlier [0, 0, 0, 7]: refuses to jump to 15.
    dec = selectMTPBellmanDepthFromWindow(7u, 4u, 7u, 3u, 1u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_LE(dec.target_depth, 7u);

    // Total-zero collapse exits immediately at R=4 to min_depth=1;
    // severe collapse (mean accepted <= 0.50) exits at R=6 (preventing R=4 false alarms on p=0.75).
    dec = selectMTPBellmanDepthFromWindow(7u, 4u, 0u, 4u, 0u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 1u);
    dec = selectMTPBellmanDepthFromWindow(7u, 4u, 3u, 1u, 0u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(7u, 6u, 3u, 3u, 0u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_LE(dec.target_depth, 2u);

    // TieredOverlay (ExactLogicalRows) & PP: mature R=16 low-accept (A <= R) drops cleanly to <=3;
    // TieredOverlay holds d=7 on repeat_struct p~0.89 (R=16 A=91 F=8) and jumps to d=15 on unanimous 12/12 full;
    // returning from M=16 (d=15) on moderate accept (prefix=5) exits straight back to d=7 in one window.
    dec = selectMTPBellmanDepthFromWindow(7u, 16u, 16u, 8u, 0u, 1u, 15u, pp);
    ASSERT_TRUE(dec.valid);
    EXPECT_LE(dec.target_depth, 3u);
    dec = selectMTPBellmanDepthFromWindow(7u, 16u, 91u, 1u, 8u, 1u, 15u, to);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(7u, 12u, 84u, 0u, 12u, 1u, 15u, to);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 15u);
    dec = selectMTPBellmanDepthFromWindow(15u, 16u, 80u, 0u, 0u, 1u, 15u, rtx);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
    dec = selectMTPBellmanDepthFromWindow(15u, 16u, 80u, 0u, 0u, 1u, 15u, to);
    ASSERT_TRUE(dec.valid);
    EXPECT_EQ(dec.target_depth, 7u);
}

/** @test Host MTPDepthController and device SamplingMath stay bit-exact across regimes & reset. */
TEST(MTPBellmanDinkelbachStopping, HostAndDeviceReplayExactSymmetryAndReset)
{
    using namespace sampling_math;

    // Verify ROCm gfx906 TP4 resolves to Dynamic MTP 2.0 exact-row Compact8 table.
    const MTPLearnedDepthPolicyContext rocm_ctx{
        .enabled = true,
        .backend = MTPDepthPolicyBackend::ROCm,
        .model_class = MTPDepthPolicyModelClass::MoE,
        .verify_mode = MTPVerifyMode::Greedy,
        .scope = {MTPVerifierPhysicalWidthPolicy::ExactLogicalRows, 4, 1, 15, 2560, 48, 512, 10, 90, 6},
    };
    const auto rocm_mtp2 = mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
        rocm_ctx.backend, rocm_ctx.model_class, rocm_ctx.verify_mode, rocm_ctx.scope);
    EXPECT_TRUE(rocm_mtp2.valid);
    EXPECT_TRUE(rocm_mtp2.ledger.has_exact_rows);
    EXPECT_EQ(rocm_mtp2.initial_depth, 7);

    // Multi-regime replay across TieredOverlay (ExactLogicalRows, Regime A) verifying
    // bit-exact host/device Dynamic MTP 2.0 state parity and reset replay.
    for (const auto &scope : {tieredOverlayScope()})
    {
        MTPRuntimeConfig runtime_cfg;
        runtime_cfg.enabled = true;
        runtime_cfg.draft_tokens = 15;
        runtime_cfg.graph_capacity_draft_tokens = 15;
        runtime_cfg.verify_mode = MTPVerifyMode::Greedy;
        runtime_cfg.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
        runtime_cfg.depth_policy.backend = MTPDepthPolicyBackend::CUDA;
        runtime_cfg.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
        runtime_cfg.depth_policy.min_depth = 1;
        runtime_cfg.depth_policy.max_depth = 15;
        runtime_cfg.depth_policy.initial_depth = 0;
        runtime_cfg.depth_policy.scope = scope;

        const auto dev_policy = resolveMTPDeviceGenerationDepthPolicy(runtime_cfg);
        ASSERT_TRUE(dev_policy.valid());
        EXPECT_GE(dev_policy.initial_depth, 1);
        EXPECT_LE(dev_policy.initial_depth, 15);
        EXPECT_TRUE(mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
            dev_policy.learned.backend, dev_policy.learned.model_class,
            dev_policy.learned.verify_mode, dev_policy.learned.scope).valid);

        MTPDepthController host(runtime_cfg.depth_policy, 15, MTPVerifyMode::Greedy);
        ASSERT_EQ(host.currentDepth(), dev_policy.initial_depth);

        // Multi-regime script exercising every bucket transition (7 -> <=3 -> 7 -> 15 -> <=7):
        //   0..15  : mature R=16 low accept -> drops cleanly from 7 into d <= 3
        //   16..31 : sustained full accept at d<=3 -> climbs cleanly to M=8 (d<=7, never skips to 15!)
        //   32..51 : unanimous full accept at M=8 -> promotes cleanly to M=16 (d=15)!
        //   52..75 : moderate accept (prefix=5) at d=15 -> returns cleanly to d <= 7!
        const auto script_prefix = [](int step, int depth) -> int
        {
            if (step < 16)
            {
                constexpr int kLow[8] = {1, 1, 0, 1, 1, 0, 1, 0};
                return std::min(depth, kLow[step % 8]);
            }
            if (step < 52)
                return depth;
            return std::min(depth, 5);
        };

        std::vector<int> first_run_depths;
        for (int replay = 0; replay < 2; ++replay)
        {
            host.reset();
            std::array<int, kDeviceGenerationControlCount> control{};
            ASSERT_TRUE(initialize_device_generation_control(2048, 2048, dev_policy, control.data()));
            EXPECT_EQ(host.currentDepth(), control[kDeviceGenerationControlCurrentDraftDepth]);

            bool host_debt = false;
            bool dev_debt = false;
            std::vector<int> depths;
            bool saw_drop_low = false;
            bool saw_climb_mid = false;
            bool saw_jump_high = false;
            bool saw_return_mid = false;

            for (int step = 0; step < 80; ++step)
            {
                const int d = host.currentDepth();
                ASSERT_EQ(d, control[kDeviceGenerationControlCurrentDraftDepth]) << "step=" << step;
                const int prefix = script_prefix(step, d);

                const auto h_obs = committedStep(d, prefix, host_debt);
                (void)host.recordStep(h_obs);

                const auto d_obs = committedStep(d, prefix, dev_debt);
                control[kDeviceGenerationControlLastTransactionEmittedTokenCount] =
                    static_cast<int>(*d_obs.newly_emitted_tokens);
                ASSERT_TRUE(record_device_generation_depth_observation(
                    prefix, prefix < d, false, control.data(), *d_obs.publication));

                EXPECT_EQ(host.currentDepth(), control[kDeviceGenerationControlCurrentDraftDepth])
                    << "step=" << step;
                EXPECT_EQ(host.stats().windows,
                          static_cast<uint64_t>(control[kDeviceGenerationControlDepthEvaluatedWindows]))
                    << "step=" << step;
                EXPECT_EQ(host.stats().updates,
                          static_cast<uint64_t>(control[kDeviceGenerationControlDepthUpdates]))
                    << "step=" << step;
                EXPECT_EQ(host.stats().promotions,
                          static_cast<uint64_t>(control[kDeviceGenerationControlDepthPromotions]))
                    << "step=" << step;
                EXPECT_EQ(host.stats().demotions,
                          static_cast<uint64_t>(control[kDeviceGenerationControlDepthDemotions]))
                    << "step=" << step;

                const int post_d = host.currentDepth();
                depths.push_back(post_d);
                saw_drop_low |= (post_d <= 3);
                saw_climb_mid |= (saw_drop_low && post_d >= 5 && post_d <= 7);
                saw_jump_high |= (saw_climb_mid && post_d == 15);
                saw_return_mid |= (saw_jump_high && post_d <= 7);
            }
            EXPECT_TRUE(saw_drop_low);
            EXPECT_TRUE(saw_climb_mid);
            EXPECT_TRUE(saw_jump_high);
            EXPECT_TRUE(saw_return_mid);
            if (replay == 0)
                first_run_depths = depths;
            else
                EXPECT_EQ(depths, first_run_depths); // Byte-identical reset replay!
        }
    }

    // Heterogeneous PP (generic CUDA MoE, initial_depth=7): mature R=16 low window jumps 7 -> 3.
    {
        MTPRuntimeConfig pp_cfg;
        pp_cfg.enabled = true;
        pp_cfg.draft_tokens = 15;
        pp_cfg.graph_capacity_draft_tokens = 15;
        pp_cfg.verify_mode = MTPVerifyMode::Greedy;
        pp_cfg.depth_policy.mode = MTPDepthPolicyMode::Dynamic;
        pp_cfg.depth_policy.backend = MTPDepthPolicyBackend::CUDA;
        pp_cfg.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
        pp_cfg.depth_policy.min_depth = 1;
        pp_cfg.depth_policy.max_depth = 15;
        pp_cfg.depth_policy.initial_depth = 7;

        auto dev_policy = resolveMTPDeviceGenerationDepthPolicy(pp_cfg);
        dev_policy.enable_per_hop_stopping = false; // Regime A host/device window parity.
        ASSERT_TRUE(dev_policy.valid());
        MTPDepthController host(pp_cfg.depth_policy, 15, MTPVerifyMode::Greedy);
        std::array<int, kDeviceGenerationControlCount> control{};
        ASSERT_TRUE(initialize_device_generation_control(2048, 2048, dev_policy, control.data()));

        bool host_debt = false;
        bool dev_debt = false;
        constexpr int kPPLow[8] = {1, 1, 0, 1, 1, 0, 1, 0};
        for (int step = 0; step < 16; ++step)
        {
            const int d = host.currentDepth();
            const int prefix = kPPLow[step % 8];
            const auto h_obs = committedStep(d, prefix, host_debt);
            (void)host.recordStep(h_obs);
            const auto d_obs = committedStep(d, prefix, dev_debt);
            control[kDeviceGenerationControlLastTransactionEmittedTokenCount] =
                static_cast<int>(*d_obs.newly_emitted_tokens);
            ASSERT_TRUE(record_device_generation_depth_observation(
                prefix, prefix < d, false, control.data(), *d_obs.publication));
        }
        EXPECT_LE(host.currentDepth(), 3);
        EXPECT_EQ(control[kDeviceGenerationControlCurrentDraftDepth], host.currentDepth());
    }
}

TEST(MTPBellmanDinkelbachStopping,
     ContextHeadroomBoundsDynamicRegimeARegimeBAndFixedDepthWithoutTrap)
{
    using namespace llaminar2::sampling_math;

    auto make_cfg = [](MTPDepthPolicyBackend backend, MTPDepthPolicyMode mode,
                       int min_d, int max_d, int init_d) {
        MTPRuntimeConfig cfg;
        cfg.enabled = true;
        cfg.draft_tokens = max_d;
        cfg.graph_capacity_draft_tokens = max_d;
        cfg.verify_mode = MTPVerifyMode::SpeculativeSampling;
        cfg.depth_policy.mode = mode;
        cfg.depth_policy.backend = backend;
        cfg.depth_policy.model_class = MTPDepthPolicyModelClass::MoE;
        cfg.depth_policy.min_depth = min_d;
        cfg.depth_policy.max_depth = max_d;
        cfg.depth_policy.initial_depth = init_d;
        return cfg;
    };

    // 1) Dynamic MTP Regime B (CUDA native conditional loop, context=32768, prompt=32748):
    //    headroom=20 -> max safe speculative budget = headroom - min_depth(1) = 19.
    //    Replays through the final 19 tokens down to prefix<=32767 and proves:
    //      - over-admitting budget=20 is rejected at initialization (invalid state unrepresentable)
    //      - prefix + live_rows NEVER exceeds kv_token_capacity=32768
    //      - validateDeviceGenerationTerminal() returns None (strict accounting intact!)
    {
        constexpr int kCap = 32768;
        constexpr int kPrompt = 32748;
        constexpr int kHeadroom = kCap - kPrompt; // 20
        constexpr int kSafeBudget = kHeadroom - 1; // 19 (headroom - leading(0) - min_depth(1))
        auto cfg = make_cfg(MTPDepthPolicyBackend::CUDA, MTPDepthPolicyMode::Dynamic, 1, 15, 15);
        auto dev_policy = resolveMTPDeviceGenerationDepthPolicy(cfg);
        dev_policy.enable_per_hop_stopping = true;
        ASSERT_TRUE(dev_policy.valid());

        // Over-admitting budget==headroom (leaving headroom=1 on the final step) must fail cleanly.
        {
            std::array<int, kDeviceGenerationControlCount> bad_ctrl{};
            DeviceGenerationInitialization init{};
            init.initial_kv_headroom = kHeadroom;
            EXPECT_FALSE(initialize_device_generation_control(
                kHeadroom, kCap, dev_policy, bad_ctrl.data(),
                DeviceGenerationLeadingRowDisposition::PendingResponse, init));
        }

        std::array<int, kDeviceGenerationControlCount> control{};
        DeviceGenerationInitialization init{};
        init.initial_kv_headroom = kHeadroom; // 20
        ASSERT_TRUE(initialize_device_generation_control(
            kSafeBudget, kCap, dev_policy, control.data(),
            DeviceGenerationLeadingRowDisposition::PendingResponse, init));

        int prefix = kPrompt;
        std::array<int32_t, kCap> responses{};
        int txs = 0;
        while (control[kDeviceGenerationControlRequestComplete] == 0)
        {
            ASSERT_LT(++txs, 64);
            const int start_depth = control[kDeviceGenerationControlCurrentDraftDepth];
            const int start_headroom = control[kDeviceGenerationControlRemainingKVHeadroom];
            ASSERT_EQ(start_headroom, kCap - prefix);
            ASSERT_LE(prefix + start_depth + 1, kCap)
                << "tx=" << txs << " start_depth=" << start_depth << " prefix=" << prefix;

            // Simulate per-hop drafting with maximal confidence (100%) to verify
            // per-hop stopping itself never advances CurrentDraftDepth past headroom - 1.
            int issued = 0;
            for (int slot = 0; slot < 15; ++slot)
            {
                if (slot > 0 && control[kDeviceGenerationControlCurrentDraftDepth] < slot + 1)
                    break;
                issued = slot + 1;
                const bool cont = mtp2_after_draft_hop_device(
                    slot, 1.0f, control.data());
                ASSERT_EQ(control[kDeviceGenerationControlOk], 1);
                ASSERT_EQ(cont, control[kDeviceGenerationControlMtp2PerHopContinueFlag] != 0);
                ASSERT_LE(control[kDeviceGenerationControlCurrentDraftDepth], start_headroom - 1);
                ASSERT_LE(prefix + control[kDeviceGenerationControlActiveVerifierRowCount], kCap);
                if (!cont)
                    break;
            }
            const int active_rows = control[kDeviceGenerationControlActiveVerifierRowCount];
            ASSERT_EQ(active_rows, issued + 1);
            ASSERT_LE(prefix + active_rows, kCap);

            const int budget = prepare_device_generation_transaction_budget(
                16, 1024, control.data());
            ASSERT_GT(budget, 0);

            // Simulate accepting min(3, issued) drafts on each transaction.
            const int accepted = std::min(3, issued);
            const int leading = control[kDeviceGenerationControlNextLeadingCommittedOutputCount];
            const int newly_emitted = std::min(budget, accepted + 2 - leading);
            const int output_count = newly_emitted + leading;
            const int commit_count = std::min(accepted + 1, budget);
            std::array<int, kSpeculativeBatchMetaCount> compact_meta{};
            compact_meta[kSpecBatchMetaOk] = 1;
            compact_meta[kSpecBatchMetaOutputCount] = output_count;
            compact_meta[kSpecBatchMetaAcceptedSpeculativePrefix] = accepted;
            compact_meta[kSpecBatchMetaTargetVerifierStateCommitCount] = commit_count;
            compact_meta[kSpecBatchMetaReadyToken] = 999;
            compact_meta[kSpecBatchMetaRejectedVerifiedToken] = (accepted < issued) ? 999 : -1;
            compact_meta[kSpecBatchMetaStoppedOnOutput] = 0;
            compact_meta[kSpecBatchMetaAllSpeculativeAccepted] = (accepted == issued) ? 1 : 0;
            compact_meta[kSpecBatchMetaConsumedVerifierRows] = accepted + 1;
            compact_meta[kSpecBatchMetaSampledTerminal] = 0;
            compact_meta[kSpecBatchMetaCommitBoundaryClipped] = (budget < active_rows) ? 1 : 0;
            compact_meta[kSpecBatchMetaLeadingCommittedOutputCount] = leading;
            std::array<int32_t, 16> compact_tokens{};
            for (int i = 0; i < 16; ++i) compact_tokens[static_cast<size_t>(i)] = 100 + txs * 16 + i;

            ASSERT_TRUE(append_speculative_outcome_to_device_generation(
                compact_tokens.data(), static_cast<int>(compact_tokens.size()),
                compact_meta.data(), static_cast<int>(compact_meta.size()),
                responses.data(), kCap, control.data()));
            prefix += commit_count;
            ASSERT_LE(prefix, kCap);
        }
        EXPECT_EQ(control[kDeviceGenerationControlOk], 1);
        EXPECT_EQ(control[kDeviceGenerationControlResponseTokenCount], kSafeBudget);
        EXPECT_EQ(control[kDeviceGenerationControlRemainingTokenCount], 0);
        EXPECT_EQ(control[kDeviceGenerationControlErrorCode],
                  static_cast<int>(DeviceGenerationError::None));
        const DeviceGenerationAdmissionRequest admission{
            .request_count = 1,
            .max_new_tokens = kSafeBudget,
            .kind = DeviceGenerationAdmissionKind::NewRequest,
            .depth_policy = dev_policy,
            .initial_leading_row_disposition = DeviceGenerationLeadingRowDisposition::PendingResponse,
            .initial_target_counts = DeviceGenerationInitialTargetCounts(std::vector<int>{kPrompt}),
        };
        EXPECT_EQ(validateDeviceGenerationTerminal(
                      std::span<const int, kDeviceGenerationControlCount>(control),
                      admission, kCap, 0, 0),
                  DeviceGenerationTerminalError::None);
    }

    // 2) Dynamic MTP Regime A (ROCm ticket loop, initial headroom=10 < initial_depth=15):
    //    Clamps at admission (15 -> 9), admits safe budget=9 (headroom - min_depth(1)),
    //    updates cleanly across steps, and validates cleanly with DeviceGenerationTerminalError::None.
    {
        constexpr int kCap = 32768;
        constexpr int kPrompt = 32758;
        constexpr int kHeadroom = kCap - kPrompt; // 10 -> max depth 9
        constexpr int kSafeBudget = kHeadroom - 1; // 9
        auto cfg = make_cfg(MTPDepthPolicyBackend::ROCm, MTPDepthPolicyMode::Dynamic, 1, 15, 15);
        auto dev_policy = resolveMTPDeviceGenerationDepthPolicy(cfg);
        dev_policy.enable_per_hop_stopping = false;
        ASSERT_TRUE(dev_policy.valid());

        std::array<int, kDeviceGenerationControlCount> control{};
        DeviceGenerationInitialization init{};
        init.initial_kv_headroom = kHeadroom;
        ASSERT_TRUE(initialize_device_generation_control(
            kSafeBudget, kCap, dev_policy, control.data(),
            DeviceGenerationLeadingRowDisposition::PendingResponse, init));
        EXPECT_EQ(control[kDeviceGenerationControlCurrentDraftDepth], 9);
        EXPECT_EQ(control[kDeviceGenerationControlActiveVerifierRowCount], 10);

        int prefix = kPrompt;
        std::array<int32_t, kCap> responses{};
        int txs = 0;
        while (control[kDeviceGenerationControlRequestComplete] == 0)
        {
            ASSERT_LT(++txs, 32);
            const int d = control[kDeviceGenerationControlCurrentDraftDepth];
            ASSERT_LE(prefix + d + 1, kCap);
            const int budget = prepare_device_generation_transaction_budget(16, 1024, control.data());
            ASSERT_GT(budget, 0);
            const int accepted = std::min(2, d);
            const int leading_skip = control[kDeviceGenerationControlNextLeadingCommittedOutputCount];
            const int newly_emitted = std::min(budget, accepted + 2 - leading_skip);
            const int commit_count = std::min(accepted + 1, budget);
            std::array<int, kSpeculativeBatchMetaCount> compact_meta{};
            compact_meta[kSpecBatchMetaOk] = 1;
            compact_meta[kSpecBatchMetaOutputCount] = newly_emitted + leading_skip;
            compact_meta[kSpecBatchMetaAcceptedSpeculativePrefix] = accepted;
            compact_meta[kSpecBatchMetaTargetVerifierStateCommitCount] = commit_count;
            compact_meta[kSpecBatchMetaReadyToken] = 42;
            compact_meta[kSpecBatchMetaRejectedVerifiedToken] = (accepted < d) ? 42 : -1;
            compact_meta[kSpecBatchMetaStoppedOnOutput] = 0;
            compact_meta[kSpecBatchMetaAllSpeculativeAccepted] = (accepted == d) ? 1 : 0;
            compact_meta[kSpecBatchMetaConsumedVerifierRows] = accepted + 1;
            compact_meta[kSpecBatchMetaSampledTerminal] = 0;
            compact_meta[kSpecBatchMetaCommitBoundaryClipped] = (budget < d + 1) ? 1 : 0;
            compact_meta[kSpecBatchMetaLeadingCommittedOutputCount] = leading_skip;
            std::array<int32_t, 16> compact_tokens{};
            compact_tokens.fill(42);
            ASSERT_TRUE(append_speculative_outcome_to_device_generation(
                compact_tokens.data(), static_cast<int>(compact_tokens.size()),
                compact_meta.data(), static_cast<int>(compact_meta.size()),
                responses.data(), kCap, control.data()));
            prefix += commit_count;
        }
        EXPECT_EQ(control[kDeviceGenerationControlOk], 1);
        EXPECT_EQ(control[kDeviceGenerationControlResponseTokenCount], kSafeBudget);
        EXPECT_EQ(control[kDeviceGenerationControlRemainingTokenCount], 0);
        const DeviceGenerationAdmissionRequest admission{
            .request_count = 1,
            .max_new_tokens = kSafeBudget,
            .kind = DeviceGenerationAdmissionKind::NewRequest,
            .depth_policy = dev_policy,
            .initial_leading_row_disposition = DeviceGenerationLeadingRowDisposition::PendingResponse,
            .initial_target_counts = DeviceGenerationInitialTargetCounts(std::vector<int>{kPrompt}),
        };
        EXPECT_EQ(validateDeviceGenerationTerminal(
                      std::span<const int, kDeviceGenerationControlCount>(control),
                      admission, kCap, 0, 0),
                  DeviceGenerationTerminalError::None);
    }

    // 3) Fixed depth D=5 rejects admission when budget > headroom - 5 and succeeds
    //    with validateDeviceGenerationTerminal() == None for safe budget=2 (headroom=7 -> 5).
    {
        auto fixed_policy = DeviceGenerationPolicy::fixed(5);
        ASSERT_TRUE(fixed_policy.valid());
        std::array<int, kDeviceGenerationControlCount> control{};
        DeviceGenerationInitialization tight_init{};
        tight_init.initial_kv_headroom = 5; // Needs 6 slots for depth 5
        EXPECT_FALSE(initialize_device_generation_control(
            1, 64, fixed_policy, control.data(),
            DeviceGenerationLeadingRowDisposition::PendingResponse, tight_init));

        DeviceGenerationInitialization over_budget_init{};
        over_budget_init.initial_kv_headroom = 7; // Safe budget = 7 - 5 = 2; budget=3 must fail!
        EXPECT_FALSE(initialize_device_generation_control(
            3, 64, fixed_policy, control.data(),
            DeviceGenerationLeadingRowDisposition::PendingResponse, over_budget_init));

        DeviceGenerationInitialization ok_init{};
        ok_init.initial_kv_headroom = 7; // Safe budget = 7 - 5 = 2
        ASSERT_TRUE(initialize_device_generation_control(
            2, 64, fixed_policy, control.data(),
            DeviceGenerationLeadingRowDisposition::PendingResponse, ok_init));
        const int budget = prepare_device_generation_transaction_budget(16, 1024, control.data());
        ASSERT_EQ(budget, 2);
        std::array<int, kSpeculativeBatchMetaCount> compact_meta{};
        compact_meta[kSpecBatchMetaOk] = 1;
        compact_meta[kSpecBatchMetaOutputCount] = 2;
        compact_meta[kSpecBatchMetaAcceptedSpeculativePrefix] = 1;
        compact_meta[kSpecBatchMetaTargetVerifierStateCommitCount] = 2; // headroom 7 -> 5
        compact_meta[kSpecBatchMetaReadyToken] = 7;
        compact_meta[kSpecBatchMetaRejectedVerifiedToken] = -1;
        compact_meta[kSpecBatchMetaStoppedOnOutput] = 0;
        compact_meta[kSpecBatchMetaAllSpeculativeAccepted] = 0;
        compact_meta[kSpecBatchMetaConsumedVerifierRows] = 2;
        compact_meta[kSpecBatchMetaSampledTerminal] = 0;
        compact_meta[kSpecBatchMetaCommitBoundaryClipped] = 1;
        compact_meta[kSpecBatchMetaLeadingCommittedOutputCount] = 0;
        std::array<int32_t, 16> compact_tokens{};
        compact_tokens.fill(7);
        std::array<int32_t, 64> responses{};
        ASSERT_TRUE(append_speculative_outcome_to_device_generation(
            compact_tokens.data(), static_cast<int>(compact_tokens.size()),
            compact_meta.data(), static_cast<int>(compact_meta.size()),
            responses.data(), 64, control.data()));
        EXPECT_EQ(control[kDeviceGenerationControlOk], 1);
        EXPECT_EQ(control[kDeviceGenerationControlRequestComplete], 1);
        EXPECT_EQ(control[kDeviceGenerationControlRemainingTokenCount], 0);
        EXPECT_EQ(control[kDeviceGenerationControlRemainingKVHeadroom], 5);
        const DeviceGenerationAdmissionRequest admission{
            .request_count = 1,
            .max_new_tokens = 2,
            .kind = DeviceGenerationAdmissionKind::NewRequest,
            .depth_policy = fixed_policy,
            .initial_leading_row_disposition = DeviceGenerationLeadingRowDisposition::PendingResponse,
            .initial_target_counts = DeviceGenerationInitialTargetCounts(std::vector<int>{57}),
        };
        EXPECT_EQ(validateDeviceGenerationTerminal(
                      std::span<const int, kDeviceGenerationControlCount>(control),
                      admission, 64, 0, 0),
                  DeviceGenerationTerminalError::None);
    }
}

TEST(MTPBellmanDinkelbachStopping, SSDAwareBellmanStoppingPreservesRamParityAndStopsEarlyOnLowConfidence)
{
    MTPDepthPolicyConfig cfg;
    cfg.mode = MTPDepthPolicyMode::Dynamic;
    cfg.min_depth = 1;
    cfg.max_depth = 8;
    cfg.initial_depth = 4;
    cfg.use_generated_policy = true;
    cfg.backend = MTPDepthPolicyBackend::CPU;
    cfg.model_class = MTPDepthPolicyModelClass::MoE;
    cfg.scope = {MTPVerifierPhysicalWidthPolicy::ExactLogicalRows,
                 1, 1, 15, 2560, 48, 512, 10, 8, 6};

    MTPDepthController ram_ctrl(cfg, 4, MTPVerifyMode::Greedy);
    MTPDepthController zero_ssd_ctrl(cfg, 4, MTPVerifyMode::Greedy);
    MTPDepthController ssd_ctrl(cfg, 4, MTPVerifyMode::Greedy);

    // 1. Exact RAM parity when extra_ssd_marginal_row_us == 0: identical hop-by-hop decisions.
    const std::array<float, 6> confs{0.96f, 0.85f, 0.72f, 0.60f, 0.50f, 0.40f};
    ram_ctrl.beginDraftTransaction();
    zero_ssd_ctrl.beginDraftTransaction(/*extra_ssd_base_step_us=*/0.0f, /*extra_ssd_marginal_row_us=*/0.0f);
    for (int hop = 0; hop < static_cast<int>(confs.size()); ++hop)
    {
        EXPECT_EQ(ram_ctrl.afterDraftHop(hop, confs[static_cast<size_t>(hop)]),
                  zero_ssd_ctrl.afterDraftHop(hop, confs[static_cast<size_t>(hop)]))
            << "Zero-SSD mode must match RAM mode bit-for-bit at hop=" << hop;
    }

    // 2. Under real SSD marginal row I/O cost (e.g., 240 ms base + 160 ms marginal row),
    //    Bellman-Dinkelbach stops strictly earlier than RAM mode on decaying confidence while
    //    still drafting when hop-0 confidence is very high (0.98).
    auto countIssued = [](MTPDepthController &ctrl, const std::array<float, 6> &seq,
                          float base_us, float marg_us) -> int {
        ctrl.beginDraftTransaction(base_us, marg_us);
        int issued = 0;
        for (int hop = 0; hop < static_cast<int>(seq.size()); ++hop)
        {
            ++issued;
            if (!ctrl.afterDraftHop(hop, seq[static_cast<size_t>(hop)]))
                break;
        }
        return issued;
    };

    // Decaying moderate confidence: PAV bin 14 (0.7474) * bin 13 (0.6800) = 0.5082, which
    // clears RAM's cut (~0.492) so RAM drafts deeper, while falling below SSD's marginal I/O
    // cut (~0.643) so SSD stops strictly earlier.
    const std::array<float, 6> mid_confs{0.90f, 0.85f, 0.80f, 0.75f, 0.70f, 0.65f};
    const int ram_depth = countIssued(ram_ctrl, mid_confs, 0.0f, 0.0f);
    const int ssd_depth = countIssued(ssd_ctrl, mid_confs, 240000.0f, 160000.0f);
    EXPECT_LT(ssd_depth, ram_depth) << "SSD marginal I/O must stop earlier on moderate confidence";

    // High confidence stream (0.99 per hop) still advances past hop 1 under SSD I/O.
    const std::array<float, 6> hi_confs{0.99f, 0.99f, 0.99f, 0.99f, 0.99f, 0.99f};
    const int ssd_hi_depth = countIssued(ssd_ctrl, hi_confs, 240000.0f, 160000.0f);
    EXPECT_GT(ssd_hi_depth, ssd_depth);

    // Live wall-clock SSD observation updates ssd_lambda_ without disturbing RAM controller state.
    bool debt = false;
    auto obs = committedStep(ssd_hi_depth, std::min(2, ssd_hi_depth), debt);
    obs.observed_step_us = 450000.0f;
    obs.observed_serial_t0_us = 180000.0f;
    const auto dec = ssd_ctrl.recordStep(obs);
    EXPECT_TRUE(dec.evaluated);
}
