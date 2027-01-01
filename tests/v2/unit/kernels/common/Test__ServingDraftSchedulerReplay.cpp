/**
 * @file Test__ServingDraftSchedulerReplay.cpp
 * @brief Replay and exactness tests for cross-request load-dependent draft scheduling (Issue #135).
 */
#include "kernels/common/ServingCostCalibration.h"
#include "kernels/common/ServingDraftScheduler.h"

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>

namespace
{
using namespace llaminar2::serving_draft;

// 2x H100 NVL measured fit from issue #135: ~3.7 ms fixed + ~1.1 ms per row.
constexpr AffineRowCost kH100Cost{3'700'000ULL, 1'100'000ULL};

TEST(Test__ServingDraftSchedulerReplay, SingleRequestAdmitsHighConfidenceAndStopsEarly)
{
    CrossRequestDraftInput in{};
    in.requests = 1;
    in.capacity[0] = 5;
    // Marginal p = [0.95, 0.90, 0.80, 0.10, 0.99] -> cumulative survival.
    // Proposal 3 has low confidence (0.10), so frontier scan MUST stop before proposal 4.
    const float logits[5]{2.9444f, 2.1972f, 1.3863f, -2.1972f, 4.5951f};
    ASSERT_TRUE(dsparkConfidenceSurvival(logits, 5, in.survival[0]));
    in.max_total_rows = 8;

    const auto sched = scheduleCrossRequestDrafts(in, kH100Cost);
    ASSERT_TRUE(sched.valid);
    EXPECT_EQ(sched.admitted[0], 3u);
    EXPECT_EQ(sched.total_rows, 4u);
}

TEST(Test__ServingDraftSchedulerReplay, HighLoadThrottlesDraftingComparedToSingleRequest)
{
    // Same per-request confidence: generous when alone (n=1), tightly throttled under load (n=4).
    const float logits[5]{1.4f, 1.0f, 0.6f, 0.2f, 0.0f}; // ~[0.80, 0.73, 0.65, 0.55, 0.50]

    CrossRequestDraftInput single{};
    single.requests = 1;
    single.capacity[0] = 5;
    ASSERT_TRUE(dsparkConfidenceSurvival(logits, 5, single.survival[0]));
    single.max_total_rows = 8;

    CrossRequestDraftInput loaded{};
    loaded.requests = 4;
    loaded.max_total_rows = 8;
    for (std::uint32_t i = 0; i < loaded.requests; ++i)
    {
        loaded.capacity[i] = 5;
        ASSERT_TRUE(dsparkConfidenceSurvival(logits, 5, loaded.survival[i]));
    }

    const auto s1 = scheduleCrossRequestDrafts(single, kH100Cost);
    const auto s4 = scheduleCrossRequestDrafts(loaded, kH100Cost);
    ASSERT_TRUE(s1.valid && s4.valid);
    EXPECT_GT(s1.admitted[0], s4.admitted[0]);
    EXPECT_LE(s4.total_rows, 8u);
}

TEST(Test__ServingDraftSchedulerReplay, SelectionBiasInvarianceLaterProposalsNeverAffectAdmission)
{
    // Exactness requirement from Issue #135: changing proposal k+1's confidence must NEVER
    // change whether proposal j <= k is verified.
    CrossRequestDraftInput a{};
    a.requests = 2;
    a.capacity[0] = 5;
    a.capacity[1] = 5;
    a.max_total_rows = 8;
    const float la0[5]{2.0f, 1.5f, -3.0f, -5.0f, -5.0f};
    const float la1[5]{1.8f, 0.5f, -4.0f, -5.0f, -5.0f};
    ASSERT_TRUE(dsparkConfidenceSurvival(la0, 5, a.survival[0]));
    ASSERT_TRUE(dsparkConfidenceSurvival(la1, 5, a.survival[1]));

    CrossRequestDraftInput b = a;
    // Flip proposal 4 of both requests from awful (-5) to near-certain (+10).
    const float lb0[5]{2.0f, 1.5f, -3.0f, 10.0f, 10.0f};
    const float lb1[5]{1.8f, 0.5f, -4.0f, 10.0f, 10.0f};
    ASSERT_TRUE(dsparkConfidenceSurvival(lb0, 5, b.survival[0]));
    ASSERT_TRUE(dsparkConfidenceSurvival(lb1, 5, b.survival[1]));

    const auto sa = scheduleCrossRequestDrafts(a, kH100Cost);
    const auto sb = scheduleCrossRequestDrafts(b, kH100Cost);
    ASSERT_TRUE(sa.valid && sb.valid);
    EXPECT_EQ(sa.admitted[0], sb.admitted[0]);
    EXPECT_EQ(sa.admitted[1], sb.admitted[1]);
    EXPECT_EQ(sa.total_rows, sb.total_rows);
}

TEST(Test__ServingDraftSchedulerReplay, NextNRunningAcceptancePrioritizesHigherAcceptanceRequest)
{
    CrossRequestDraftInput in{};
    in.requests = 2;
    in.capacity[0] = 3;
    in.capacity[1] = 3;
    in.max_total_rows = 5; // 2 anchors + 3 draft slots to share.
    // Request 0 has high acceptance (9/10), request 1 has low acceptance (1/10).
    nextnSurvivalEstimate(9, 10, 3, in.survival[0]);
    nextnSurvivalEstimate(1, 10, 3, in.survival[1]);

    const auto sched = scheduleCrossRequestDrafts(in, kH100Cost);
    ASSERT_TRUE(sched.valid);
    EXPECT_GT(sched.admitted[0], sched.admitted[1]);
}

TEST(Test__ServingDraftSchedulerReplay, MixedVerificationBatchPacksContiguouslyWithoutPadding)
{
    const std::uint32_t seats[3]{4, 1, 7};
    const std::uint32_t positions[3]{120, 45, 900};
    const std::uint32_t admitted[3]{2, 0, 1}; // widths: 3, 1, 2 -> total 6 live rows.

    MixedVerificationBatch batch{};
    ASSERT_TRUE(packMixedVerificationRows(3, seats, positions, admitted, batch));
    EXPECT_EQ(batch.requests, 3u);
    EXPECT_EQ(batch.total_rows, 6u);

    EXPECT_EQ(batch.req_first_row[0], 0u);
    EXPECT_EQ(batch.req_width[0], 3u);
    EXPECT_EQ(batch.req_first_row[1], 3u);
    EXPECT_EQ(batch.req_width[1], 1u);
    EXPECT_EQ(batch.req_first_row[2], 4u);
    EXPECT_EQ(batch.req_width[2], 2u);

    EXPECT_EQ(batch.row_seat[0], 4u);
    EXPECT_EQ(batch.row_position[0], 120u);
    EXPECT_EQ(batch.row_position[2], 122u);
    EXPECT_EQ(batch.row_seat[3], 1u);
    EXPECT_EQ(batch.row_position[3], 45u);
    EXPECT_EQ(batch.row_seat[4], 7u);
    EXPECT_EQ(batch.row_position[4], 900u);
    EXPECT_EQ(batch.row_position[5], 901u);
}

TEST(Test__ServingDraftSchedulerReplay, RejectsInvalidInputsAndZeroCost)
{
    CrossRequestDraftInput in{};
    in.requests = 0;
    in.max_total_rows = 4;
    EXPECT_FALSE(scheduleCrossRequestDrafts(in, kH100Cost).valid);

    in.requests = 2;
    in.max_total_rows = 1; // Less than anchor count.
    EXPECT_FALSE(scheduleCrossRequestDrafts(in, kH100Cost).valid);

    const std::uint64_t zero_curve[4]{0, 0, 0, 0};
    const TargetRowCostCurve curve{zero_curve, 4};
    in.max_total_rows = 3;
    EXPECT_FALSE(scheduleCrossRequestDrafts(in, curve).valid);
}

TEST(Test__ServingDraftSchedulerReplay, ScheduleStepDraftsCalibratedH100WaveBoundaryLookahead)
{
    using namespace llaminar2::serving_step;
    using namespace llaminar2::sampling_math;

    constexpr std::uint32_t kSeats = 8u;
    std::vector<Seat> seats(kSeats);
    std::vector<std::uint32_t> page_rows(kSeats, 16u);
    std::vector<std::int32_t> policies(kSeats * kDeviceGenerationControlCount, 0);
    State s{};
    s.seats = seats.data();
    s.pages.rows = page_rows.data();
    s.seat_count = kSeats;
    s.context = 256u;
    s.most_body_rows = 32u;
    s.most_drafts = 5u;
    s.block_drafts = 5u;
    s.batched_block_drafts = 1u;
    s.mixed_block_verify = 1u;
    s.confidence_scheduled = 1u;
    s.depth_policies = policies.data();
    // Calibrated 1x H100 Release affine ledger (us).
    s.cost_target_base_us = 19800u;
    s.cost_target_row_us = 1760u;
    s.cost_draft_start_us = 4600u;
    s.cost_draft_per_us = 80u;

    for (std::uint32_t i = 0u; i < kSeats; ++i)
    {
        seats[i].phase = Phase::Decode;
        seats[i].drafts = 5u;
        seats[i].prompt_tokens = 12u;
        seats[i].tokens = 16u;
        seats[i].max_output = 64u;
        seats[i].permitted = 64u;
        seats[i].forced_until = 0u;
        seats[i].rounds = 4u;
        auto *p = policies.data() + i * kDeviceGenerationControlCount;
        p[kDeviceGenerationControlDepthPolicyMode] = static_cast<std::int32_t>(DeviceGenerationPolicyMode::Dynamic);
        p[kDeviceGenerationControlMinimumDraftDepth] = 1;
        p[kDeviceGenerationControlMaximumDraftDepth] = 5;
        p[kDeviceGenerationControlCurrentDraftDepth] = 5;
    }

    // 1) Moderate confidence across 8 requests: wave-1 cap B=32 (8 anchors + 24 drafts) should beat
    //    crossing into wave-2 (+19,800 us cliff).
    Window w{};
    w.step.decode_rows = kSeats;
    for (std::uint32_t i = 0u; i < kSeats; ++i)
    {
        w.step.decode_seat[i] = i;
        w.step.drafts[i] = 5u;
        float *logits = w.draft_confidence + i * kMaxDrafts;
        // Per-hop ~[0.90, 0.85, 0.78, 0.60, 0.50] -> cumulative ~[0.90, 0.765, 0.597, 0.358, 0.179]
        logits[0] = 2.197f;
        logits[1] = 1.735f;
        logits[2] = 1.266f;
        logits[3] = 0.405f;
        logits[4] = 0.000f;
    }
    scheduleStepDrafts(s, w);
    std::uint32_t total_rows_mod = 0u;
    for (std::uint32_t i = 0u; i < kSeats; ++i) total_rows_mod += 1u + w.step.drafts[i];
    EXPECT_LE(total_rows_mod, 32u);
    EXPECT_GE(total_rows_mod, 24u);

    // 2) Global wave-boundary lookahead (Track 112 overflow_can_win): when sunk draft cost dominates
    //    the target wave cliff (B=8, base=4000, row=300, start=12000, per=500 -> sunk=14000 for n=4),
    //    a myopic 1-row test at R=8->9 drops E/T (0.391 -> 0.363 tok/ms across the wave cliff),
    //    whereas exact global lookahead sees R=24 (3 full waves, E/T=0.717 tok/ms) strictly wins!
    State s2 = s;
    s2.most_body_rows = 8u;
    s2.cost_target_base_us = 4000u;
    s2.cost_target_row_us = 300u;
    s2.cost_draft_start_us = 12000u;
    s2.cost_draft_per_us = 500u;
    Window w_hi{};
    w_hi.step.decode_rows = 4u;
    for (std::uint32_t i = 0u; i < 4u; ++i)
    {
        w_hi.step.decode_seat[i] = i;
        w_hi.step.drafts[i] = 5u;
        float *logits = w_hi.draft_confidence + i * kMaxDrafts;
        for (std::uint32_t j = 0u; j < 5u; ++j) logits[j] = 6.0f;
    }
    scheduleStepDrafts(s2, w_hi);
    std::uint32_t total_rows_hi = 0u;
    for (std::uint32_t i = 0u; i < 4u; ++i) total_rows_hi += 1u + w_hi.step.drafts[i];
    EXPECT_EQ(total_rows_hi, 24u);
}

TEST(Test__ServingDraftSchedulerReplay, ScheduleStepDraftsHeterogeneousMixedAndLockedSeats)
{
    using namespace llaminar2::serving_step;
    using namespace llaminar2::sampling_math;

    constexpr std::uint32_t kSeats = 3u;
    std::vector<Seat> seats(kSeats);
    std::vector<std::uint32_t> page_rows(kSeats, 16u);
    std::vector<std::int32_t> policies(kSeats * kDeviceGenerationControlCount, 0);
    State s{};
    s.seats = seats.data();
    s.pages.rows = page_rows.data();
    s.seat_count = kSeats;
    s.context = 256u;
    s.most_body_rows = 32u;
    s.most_drafts = 5u;
    s.block_drafts = 5u;
    s.batched_block_drafts = 1u;
    s.mixed_block_verify = 1u;
    s.confidence_scheduled = 1u;
    s.depth_policies = policies.data();
    s.cost_target_base_us = 19800u;
    s.cost_target_row_us = 1760u;
    s.cost_draft_start_us = 4600u;
    s.cost_draft_per_us = 80u;

    for (std::uint32_t i = 0u; i < kSeats; ++i)
    {
        seats[i].phase = Phase::Decode;
        seats[i].drafts = (i == 2u) ? 3u : 5u;
        seats[i].prompt_tokens = 12u;
        seats[i].tokens = 16u;
        seats[i].max_output = 64u;
        seats[i].permitted = 64u;
        seats[i].rounds = 4u;
        auto *p = policies.data() + i * kDeviceGenerationControlCount;
        p[kDeviceGenerationControlDepthPolicyMode] = static_cast<std::int32_t>(
            i == 2u ? DeviceGenerationPolicyMode::Fixed : DeviceGenerationPolicyMode::Dynamic);
        p[kDeviceGenerationControlMinimumDraftDepth] = 1;
        p[kDeviceGenerationControlMaximumDraftDepth] = 5;
        p[kDeviceGenerationControlCurrentDraftDepth] = static_cast<std::int32_t>(seats[i].drafts);
    }

    Window w{};
    w.step.decode_rows = kSeats;
    for (std::uint32_t i = 0u; i < kSeats; ++i)
    {
        w.step.decode_seat[i] = i;
        w.step.drafts[i] = seats[i].drafts;
    }
    // Seat 0 (Dynamic): high confidence -> should verify deep (4..5).
    const float hi[5]{3.5f, 3.0f, 2.5f, 2.0f, 1.5f};
    // Seat 1 (Dynamic): very low confidence -> should trim to 0.
    const float lo[5]{-3.0f, -3.0f, -3.0f, -3.0f, -3.0f};
    // Seat 2 (Fixed, d=3): must stay locked at 3 regardless of confidence.
    for (std::uint32_t j = 0u; j < 5u; ++j)
    {
        w.draft_confidence[0 * kMaxDrafts + j] = hi[j];
        w.draft_confidence[1 * kMaxDrafts + j] = lo[j];
        w.draft_confidence[2 * kMaxDrafts + j] = lo[j];
    }

    scheduleStepDrafts(s, w);
    EXPECT_GE(w.step.drafts[0], 4u);
    EXPECT_EQ(w.step.drafts[1], 0u);
    EXPECT_EQ(w.step.drafts[2], 3u);
}

TEST(Test__ServingDraftSchedulerReplay, StartupCalibrationRecoversExactAffineLedgersAcrossRegimes)
{
    using namespace llaminar2::serving_cost;

    const auto simulate = [](const CalibrationGeometry &g, double base, double row, double start, double per) {
        const auto probes = planCalibrationProbes(g);
        EXPECT_FALSE(probes.empty());
        std::vector<CalibrationSample> samples;
        samples.reserve(probes.size());
        for (const auto &p : probes)
        {
            const double R = static_cast<double>(p.seats * (1u + p.draft_depth));
            double t = base + row * R;
            if (p.draft_depth > 0u)
            {
                const double draft_once = start + per * static_cast<double>(p.seats);
                t += g.block_drafts ? draft_once : static_cast<double>(p.draft_depth) * draft_once;
            }
            samples.push_back({p, t});
        }
        return fitStepCostLedger(g, samples);
    };

    // 1) 1x H100 IQ1_S DeepSeek-V4 + batched DSpark (seats=32, B=32)
    {
        const CalibrationGeometry g{32u, 32u, 5u, 5u, 1u, 1u, 4096u, 128u, 64u};
        const auto fit = simulate(g, 19800.0, 1760.0, 4600.0, 80.0);
        EXPECT_EQ(fit.target_base_us, 19800u);
        EXPECT_EQ(fit.target_row_us, 1760u);
        EXPECT_EQ(fit.draft_start_us, 4600u);
        EXPECT_EQ(fit.draft_per_us, 80u);
    }

    // 2) 2x H100 NVL FP8 DeepSeek-V4 + batched DSpark (seats=16, B=32)
    {
        const CalibrationGeometry g{16u, 32u, 5u, 5u, 1u, 1u, 4096u, 128u, 64u};
        const auto fit = simulate(g, 6000.0, 970.0, 1200.0, 300.0);
        EXPECT_EQ(fit.target_base_us, 6000u);
        EXPECT_EQ(fit.target_row_us, 970u);
        EXPECT_EQ(fit.draft_start_us, 1200u);
        EXPECT_EQ(fit.draft_per_us, 300u);
    }

    // 3) Inline MTP (Qwen4Exp on L4/A100, block_drafts=0, seats=16, B=16)
    {
        const CalibrationGeometry g{16u, 16u, 3u, 0u, 0u, 0u, 4096u, 128u, 64u};
        const auto fit = simulate(g, 14000.0, 2900.0, 1200.0, 400.0);
        EXPECT_EQ(fit.target_base_us, 14000u);
        EXPECT_EQ(fit.target_row_us, 2900u);
        EXPECT_EQ(fit.draft_start_us, 1200u);
        EXPECT_EQ(fit.draft_per_us, 400u);
    }

    // 4) Unbatched block drafter (LearnedNextN, batched_block_drafts=0, w_draft=1)
    {
        const CalibrationGeometry g{8u, 32u, 3u, 3u, 0u, 0u, 4096u, 128u, 64u};
        const auto fit = simulate(g, 8200.0, 1150.0, 0.0, 2400.0);
        EXPECT_EQ(fit.target_base_us, 8200u);
        EXPECT_EQ(fit.target_row_us, 1150u);
        EXPECT_EQ(fit.draft_start_us, 0u);
        EXPECT_EQ(fit.draft_per_us, 2400u);
    }

    // 5) Single-seat session (seats=1, --parallel 1) with DSpark block drafter
    {
        const CalibrationGeometry g{1u, 32u, 5u, 5u, 1u, 1u, 4096u, 64u, 64u};
        const auto fit = simulate(g, 19800.0, 1760.0, 4600.0, 80.0);
        EXPECT_EQ(fit.target_base_us, 19800u);
        EXPECT_EQ(fit.target_row_us, 1760u);
        EXPECT_EQ(fit.draft_start_us, 0u);
        EXPECT_EQ(fit.draft_per_us, 4680u); // Exact total draft(1) = start + per
    }

    // 6) Small multi-seat sessions (seats=2 and seats=4) with batched DSpark
    for (const std::uint32_t seats : {2u, 4u})
    {
        const CalibrationGeometry g{seats, 32u, 5u, 5u, 1u, 1u, 4096u, 64u, 64u};
        const auto fit = simulate(g, 11000.0, 1300.0, 3100.0, 210.0);
        EXPECT_EQ(fit.target_base_us, 11000u) << "seats=" << seats;
        EXPECT_EQ(fit.target_row_us, 1300u) << "seats=" << seats;
        EXPECT_EQ(fit.draft_start_us, 3100u) << "seats=" << seats;
        EXPECT_EQ(fit.draft_per_us, 210u) << "seats=" << seats;
    }

    // 7) Noisy/non-monotonic timings remain positive, finite, and valid; activeStepCostLedger honors calibrated 0s.
    {
        const CalibrationGeometry g{8u, 32u, 5u, 5u, 1u, 1u, 4096u, 64u, 64u};
        const auto probes = planCalibrationProbes(g);
        std::vector<CalibrationSample> noisy;
        for (const auto &p : probes) noisy.push_back({p, 500.0}); // Flat noisy durations
        const auto fit = fitStepCostLedger(g, noisy);
        EXPECT_TRUE(fit.valid());
        EXPECT_GE(fit.target_base_us, 1u);
        EXPECT_GE(fit.target_row_us, 1u);
        EXPECT_GE(fit.draft_start_us + fit.draft_per_us, 1u);

        llaminar2::serving_step::State s{};
        s.block_drafts = 5u;
        s.cost_target_base_us = 10000u;
        s.cost_target_row_us = 1200u;
        s.cost_draft_start_us = 0u;
        s.cost_draft_per_us = 3500u;
        const auto active = llaminar2::serving_step::activeStepCostLedger(s);
        EXPECT_EQ(active.target_base_us, 10000u);
        EXPECT_EQ(active.target_row_us, 1200u);
        EXPECT_EQ(active.draft_start_us, 0u); // Zero must not fall back to default 1200u
        EXPECT_EQ(active.draft_per_us, 3500u);
    }

    // 8) Sparse-MoE inline MTP where cross-seat decode rows (row_seat) activate more distinct experts
    //    than same-seat speculative verification rows (row_verify < row_seat), so T(1,1) < T(2,0).
    //    The same-seat hop-slope estimator must still recover the true draft_start_us instead of
    //    clamping to 1 us.
    {
        const CalibrationGeometry g{8u, 16u, 5u, 0u, 0u, 0u, 8192u, 128u, 64u};
        const auto probes = planCalibrationProbes(g);
        ASSERT_FALSE(probes.empty());
        const double base = 14000.0;
        const double row_seat = 3300.0;
        const double row_verify = 1800.0;
        const double draft_start = 1200.0;
        const double draft_per = 200.0;
        std::vector<CalibrationSample> samples;
        samples.reserve(probes.size());
        for (const auto &p : probes)
        {
            const double P = static_cast<double>(p.seats);
            const double k = static_cast<double>(p.draft_depth);
            // Cross-seat decode pays row_seat per seat; speculative hops pay row_verify + draft_per per seat + draft_start.
            const double t = base + row_seat * P + k * (draft_start + P * (row_verify + draft_per));
            samples.push_back({p, t});
        }
        const auto fit = fitStepCostLedger(g, samples);
        EXPECT_TRUE(fit.valid());
        EXPECT_EQ(fit.target_base_us, 14000u);
        EXPECT_EQ(fit.target_row_us, 3300u);
        EXPECT_EQ(fit.draft_start_us, 1200u);
        EXPECT_EQ(fit.draft_per_us, 0u);
        EXPECT_EQ(fit.target_knee_rows, 0u);
        EXPECT_EQ(fit.target_row_hi_us, 0u);
    }
}

TEST(Test__ServingDraftSchedulerReplay, StartupCalibrationRecoversTwoSegmentConcaveCurveAndKeepsDraftingActive)
{
    using namespace llaminar2::serving_cost;
    using namespace llaminar2::serving_step;
    using namespace llaminar2::sampling_math;

    const auto simulateConcave = [](const CalibrationGeometry &g,
                                    double base, double row_lo, double knee, double row_hi,
                                    double start, double per) {
        const auto probes = planCalibrationProbes(g);
        EXPECT_FALSE(probes.empty());
        std::vector<CalibrationSample> samples;
        samples.reserve(probes.size());
        for (const auto &p : probes)
        {
            const double R = static_cast<double>(p.seats * (1u + p.draft_depth));
            double t = base + row_lo * std::min(R, knee) + row_hi * std::max(0.0, R - knee);
            if (p.draft_depth > 0u)
            {
                const double draft_once = start + per * static_cast<double>(p.seats);
                t += g.block_drafts ? draft_once : static_cast<double>(p.draft_depth) * draft_once;
            }
            samples.push_back({p, t});
        }
        return fitStepCostLedger(g, samples);
    };

    // 1) 3-point exact recovery on Issue #163 2x H100 concave curve (P=8, B=48, k=5 -> R in {1, 8, 24}).
    {
        const CalibrationGeometry g{8u, 48u, 5u, 5u, 1u, 1u, 4096u, 128u, 64u};
        const auto fit = simulateConcave(g, 6000.0, 830.0, 8.0, 425.0, 1200.0, 300.0);
        ASSERT_TRUE(fit.valid());
        EXPECT_EQ(fit.target_base_us, 6000u);
        EXPECT_EQ(fit.target_row_us, 830u);
        EXPECT_EQ(fit.target_knee_rows, 8u);
        EXPECT_EQ(fit.target_row_hi_us, 425u);
        EXPECT_EQ(fit.draft_start_us, 1200u);
        EXPECT_EQ(fit.draft_per_us, 300u);
    }

    // 2) 4-point OLS recovery on high-concurrency block drafter (P=32, B=64, k=5 -> R in {1, 8, 24, 32}).
    {
        const CalibrationGeometry g{32u, 64u, 5u, 5u, 1u, 1u, 4096u, 256u, 64u};
        const auto fit = simulateConcave(g, 6000.0, 830.0, 8.0, 425.0, 1200.0, 300.0);
        ASSERT_TRUE(fit.valid());
        EXPECT_EQ(fit.target_base_us, 6000u);
        EXPECT_EQ(fit.target_row_us, 830u);
        EXPECT_EQ(fit.target_knee_rows, 8u);
        EXPECT_EQ(fit.target_row_hi_us, 425u);
        EXPECT_EQ(fit.draft_start_us, 1200u);
        EXPECT_EQ(fit.draft_per_us, 300u);
    }

    // 3) Inline-MTP (block_drafts == 0) 4-point concave recovery: drafter fitter must subtract
    //    the 2-segment target increment delta_target(P) = T(2P) - T(P) rather than P * row_lo.
    {
        const CalibrationGeometry g{16u, 16u, 3u, 0u, 0u, 0u, 4096u, 256u, 64u};
        const auto fit = simulateConcave(g, 10000.0, 3000.0, 4.0, 1000.0, 1000.0, 500.0);
        ASSERT_TRUE(fit.valid());
        EXPECT_EQ(fit.target_base_us, 10000u);
        EXPECT_EQ(fit.target_row_us, 3000u);
        EXPECT_EQ(fit.target_knee_rows, 4u);
        EXPECT_EQ(fit.target_row_hi_us, 1000u);
        EXPECT_EQ(fit.draft_start_us, 1000u);
        EXPECT_EQ(fit.draft_per_us, 500u);

        // Extreme concavity where hop_D < hop_1 (row_lo=3000, row_hi=100) still recovers exact draft params.
        const auto fit_steep = simulateConcave(g, 10000.0, 3000.0, 4.0, 100.0, 1000.0, 100.0);
        ASSERT_TRUE(fit_steep.valid());
        EXPECT_EQ(fit_steep.target_base_us, 10000u);
        EXPECT_EQ(fit_steep.target_row_us, 3000u);
        EXPECT_EQ(fit_steep.target_knee_rows, 4u);
        EXPECT_EQ(fit_steep.target_row_hi_us, 100u);
        EXPECT_EQ(fit_steep.draft_start_us, 1000u);
        EXPECT_EQ(fit_steep.draft_per_us, 100u);
    }

    // 4) Pure affine curve stays affine (target_knee_rows == 0).
    {
        const CalibrationGeometry g{8u, 48u, 5u, 5u, 1u, 1u, 4096u, 128u, 64u};
        const auto fit = simulateConcave(g, 6000.0, 830.0, 8.0, 830.0, 1200.0, 300.0);
        ASSERT_TRUE(fit.valid());
        EXPECT_EQ(fit.target_knee_rows, 0u);
        EXPECT_EQ(fit.target_row_hi_us, 0u);
        EXPECT_EQ(fit.target_base_us, 6000u);
        EXPECT_EQ(fit.target_row_us, 830u);
    }

    // 4) scheduleStepDrafts on P=8, B=48 with concave ledger admits significantly more draft rows
    //    than an affine model stuck on the steep R=1..8 slope (830 us/row).
    {
        constexpr std::uint32_t kSeats = 8u;
        std::vector<Seat> seats(kSeats);
        std::vector<std::uint32_t> page_rows(kSeats, 16u);
        std::vector<std::int32_t> policies(kSeats * kDeviceGenerationControlCount, 0);
        State s{};
        s.seats = seats.data();
        s.pages.rows = page_rows.data();
        s.seat_count = kSeats;
        s.context = 256u;
        s.most_body_rows = 48u;
        s.most_drafts = 5u;
        s.block_drafts = 5u;
        s.batched_block_drafts = 1u;
        s.mixed_block_verify = 1u;
        s.confidence_scheduled = 1u;
        s.depth_policies = policies.data();
        s.cost_target_base_us = 6000u;
        s.cost_target_row_us = 830u;
        s.cost_draft_start_us = 1200u;
        s.cost_draft_per_us = 300u;
        for (std::uint32_t i = 0u; i < kSeats; ++i)
        {
            seats[i].phase = Phase::Decode;
            seats[i].drafts = 5u;
            seats[i].prompt_tokens = 12u;
            seats[i].tokens = 16u;
            seats[i].max_output = 64u;
            seats[i].permitted = 64u;
            seats[i].rounds = 4u;
            auto *p = policies.data() + i * kDeviceGenerationControlCount;
            p[kDeviceGenerationControlDepthPolicyMode] = static_cast<std::int32_t>(DeviceGenerationPolicyMode::Dynamic);
            p[kDeviceGenerationControlMinimumDraftDepth] = 1;
            p[kDeviceGenerationControlMaximumDraftDepth] = 5;
            p[kDeviceGenerationControlCurrentDraftDepth] = 5;
        }
        const auto runWith = [&](std::uint32_t knee, std::uint32_t row_hi) {
            State st = s;
            st.cost_target_knee_rows = knee;
            st.cost_target_row_hi_us = row_hi;
            Window w{};
            w.step.decode_rows = kSeats;
            for (std::uint32_t i = 0u; i < kSeats; ++i)
            {
                w.step.decode_seat[i] = i;
                w.step.drafts[i] = 5u;
                float *logits = w.draft_confidence + i * kMaxDrafts;
                // Marginal ~[0.75, 0.72, 0.68, 0.62, 0.55] -> cumulative ~[0.75, 0.54, 0.37, 0.23, 0.13]
                logits[0] = 1.099f;
                logits[1] = 0.944f;
                logits[2] = 0.754f;
                logits[3] = 0.490f;
                logits[4] = 0.201f;
            }
            scheduleStepDrafts(st, w);
            std::uint32_t total = 0u;
            for (std::uint32_t i = 0u; i < kSeats; ++i) total += w.step.drafts[i];
            return total;
        };
        const std::uint32_t drafts_aff = runWith(0u, 0u);
        const std::uint32_t drafts_concave = runWith(8u, 425u);
        EXPECT_GT(drafts_concave, drafts_aff);
    }
}

} // namespace
