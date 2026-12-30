/**
 * @file Test__ServingDraftSchedulerReplay.cpp
 * @brief Replay and exactness tests for cross-request load-dependent draft scheduling (Issue #135).
 */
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

} // namespace
