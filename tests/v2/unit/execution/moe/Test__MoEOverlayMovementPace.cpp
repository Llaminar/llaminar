/**
 * @file Test__MoEOverlayMovementPace.cpp
 * @brief Replays recorded step and wave sequences through the measured price of expert movement.
 *
 * Times and token counts stand for the DeepSeek-V4 placement of issue #171: a decode step takes about 23 ms, a
 * prefill chunk of 4,096 tokens about 2.2 s. The clock is an argument, so every replay is exact.
 */
#include "execution/moe/MoEOverlayMovementPace.h"

#include <gtest/gtest.h>

#include <cmath>
#include <vector>

namespace llaminar2
{
    namespace
    {
        constexpr std::uint64_t kMs = 1'000'000u;
        constexpr auto kDecode = ExpertHistogramSource::DecodeToken;
        constexpr auto kPrefill = ExpertHistogramSource::PrefillChunk;

        /** @brief Drives an observer with a virtual clock. */
        struct Replay
        {
            MoEOverlayMovementPaceObserver observer;
            std::uint64_t now = 1'000u * kMs;

            void request() { observer.beginRequest(now); }
            void step(ExpertHistogramSource source, std::uint64_t tokens, std::uint64_t ns)
            { observer.completeStep(source, tokens, now += ns); }
        };
    }

    TEST(MoEOverlayMovementPace, UnmeasuredMovementCountsItsCompleteTransfer)
    {
        Replay replay;
        replay.request();
        for (int i = 0; i < 10; ++i) replay.step(kDecode, 1u, 23u * kMs);
        const auto pace = replay.observer.pace();
        EXPECT_FALSE(pace.cost_measured);
        EXPECT_DOUBLE_EQ(pace.exposed_per_transfer_ns, 1.0);
        EXPECT_NEAR(replay.observer.usualStep(0u, 64u)->first.ns, 23.0 * kMs, 1.0);
        EXPECT_FALSE(replay.observer.usualStep(1u, 64u));
    }

    /** The same slowdown must give the same price, whatever number of requests shares a step. */
    TEST(MoEOverlayMovementPace, MeasuresTheSlowdownForOneFourAndEightRequests)
    {
        for (const auto &[requests, step_ns] : {std::pair<std::uint64_t, std::uint64_t>{1u, 23u * kMs}, {4u, 34u * kMs}, {8u, 50u * kMs}})
        {
            SCOPED_TRACE(requests);
            Replay replay;
            replay.request();
            for (int i = 0; i < 20; ++i) replay.step(kDecode, requests, step_ns);
            // Twenty waves of ten steps, each step 20% slower. The calibrated transfer equals the undisturbed time.
            for (int wave = 0; wave < 20; ++wave)
            {
                replay.observer.beginWave();
                for (int i = 0; i < 9; ++i) replay.step(kDecode, requests, step_ns * 6u / 5u);
                replay.observer.endWave(10u * step_ns);
                replay.step(kDecode, requests, step_ns * 6u / 5u);
                for (int i = 0; i < 4; ++i) replay.step(kDecode, requests, step_ns);
            }
            const auto pace = replay.observer.pace();
            EXPECT_TRUE(pace.cost_measured);
            EXPECT_GE(pace.exposed_per_transfer_ns, 0.20) << "The first bound may fade but not hide a cost";
            EXPECT_LE(pace.exposed_per_transfer_ns, 0.22);
            const auto step = replay.observer.usualStep(0u, 64u);
            ASSERT_TRUE(step);
            EXPECT_EQ(step->second, requests);
            EXPECT_NEAR(step->first.ns, double(step_ns), 1.0);
        }
    }

    /** Steps of several requests in a serving session are grouped demand for the experts. Without a time of its own that demand would price no move. */
    TEST(MoEOverlayMovementPace, StepsOfAServingSessionGiveGroupedDemandATime)
    {
        constexpr auto grouped = ExpertHistogramSource::GroupedVerifier;
        const auto phase = expertHistogramProductionSourceIndex(grouped);
        Replay replay;
        replay.request();
        for (int i = 0; i < 10; ++i) replay.step(grouped, 8u, 50u * kMs);
        const auto step = replay.observer.usualStep(phase, 64u); // A demand window spans several steps.
        ASSERT_TRUE(step);
        EXPECT_EQ(step->second, 8u);
        EXPECT_NEAR(step->first.ns, 50.0 * kMs, 1.0);
        EXPECT_FALSE(replay.observer.usualStep(0u, 64u)) << "a step of one request is another kind of demand";
        replay.step(kPrefill, 512u, 400u * kMs); // A piece of a prompt between two steps has its own time.
        replay.step(grouped, 8u, 50u * kMs);
        EXPECT_NEAR(replay.observer.usualStep(phase, 64u)->first.ns, 50.0 * kMs, 1.0);
    }

    /** A wave is shorter than a prefill chunk. Its cost shows only when the chunk completes. */
    TEST(MoEOverlayMovementPace, SettlesAWaveThatEndsInsideAPrefillChunk)
    {
        Replay replay;
        replay.request();
        for (int i = 0; i < 3; ++i) replay.step(kPrefill, 4096u, 2'200u * kMs);
        replay.observer.beginWave();
        replay.observer.endWave(800u * kMs);
        EXPECT_FALSE(replay.observer.pace().cost_measured);
        replay.step(kPrefill, 4096u, 2'280u * kMs);
        const auto pace = replay.observer.pace();
        EXPECT_TRUE(pace.cost_measured);
        EXPECT_NEAR(pace.exposed_per_transfer_ns, (0.25 * 800.0 + 80.0) / (1.25 * 800.0), 1e-9);
    }

    TEST(MoEOverlayMovementPace, UsesOnlyComparableStepsAndNoIdleTime)
    {
        Replay replay;
        replay.request();
        for (int i = 0; i < 5; ++i) replay.step(kDecode, 1u, 23u * kMs);
        // Eight requests arrive during a wave. Their longer step is no evidence of a slowdown.
        replay.observer.beginWave();
        replay.step(kDecode, 8u, 50u * kMs);
        replay.observer.endWave(300u * kMs);
        replay.step(kDecode, 8u, 50u * kMs);
        EXPECT_FALSE(replay.observer.pace().cost_measured);

        // A wave between two requests, and a long pause, slow nothing.
        replay.step(kDecode, 8u, 50u * kMs);
        replay.observer.beginWave();
        replay.observer.endWave(300u * kMs);
        replay.now += 60'000u * kMs;
        replay.request();
        replay.step(kDecode, 8u, 50u * kMs);
        EXPECT_FALSE(replay.observer.pace().cost_measured);
        EXPECT_LT(replay.observer.usualStep(0u, 64u)->first.ns, 51.0 * kMs) << "The pause must not count as inference";
    }

    /** A prefill chunk that waves slow by 3% must not make movement look free or expensive in decode. */
    TEST(MoEOverlayMovementPace, PricesEachPhaseFromItsOwnSteps)
    {
        Replay replay;
        replay.request();
        for (int i = 0; i < 3; ++i) replay.step(kPrefill, 4096u, 2'200u * kMs);
        for (int i = 0; i < 8; ++i)
        {
            replay.observer.beginWave();
            replay.observer.endWave(400u * kMs);
            replay.step(kPrefill, 4096u, 2'220u * kMs);
        }
        EXPECT_LT(replay.observer.pace().exposed_per_transfer_ns, 0.1);
        replay.step(kDecode, 1u, 23u * kMs);
        EXPECT_FALSE(replay.observer.pace().cost_measured);
        EXPECT_DOUBLE_EQ(replay.observer.pace().exposed_per_transfer_ns, 1.0);
    }

    /** Recorded in issue #171: one-time work made the first chunk three times as long as all others. */
    TEST(MoEOverlayMovementPace, AWarmUpStepDoesNotHideTheCostOfMovement)
    {
        Replay replay;
        replay.request();
        replay.step(kPrefill, 4096u, 6'343u * kMs);
        replay.step(kPrefill, 4096u, 2'226u * kMs);
        replay.observer.beginWave();
        replay.observer.endWave(400u * kMs);
        replay.step(kPrefill, 4096u, 2'297u * kMs);
        EXPECT_NEAR(replay.observer.pace().exposed_per_transfer_ns, (100.0 + 71.0) / 500.0, 1e-9);
    }

    TEST(MoEOverlayMovementPace, AsksForAnUndisturbedStepNowAndThen)
    {
        Replay replay;
        replay.request();
        replay.step(kPrefill, 4096u, 2'200u * kMs);
        for (int i = 0; i < 8; ++i)
        {
            EXPECT_FALSE(replay.observer.needsUndisturbedStep());
            replay.observer.beginWave();
            replay.step(kPrefill, 4096u, 2'250u * kMs);
            replay.observer.endWave(400u * kMs);
        }
        EXPECT_TRUE(replay.observer.needsUndisturbedStep());
        replay.step(kPrefill, 4096u, 2'000u * kMs);
        EXPECT_TRUE(replay.observer.needsUndisturbedStep()) << "The last wave reached into this step";
        replay.step(kPrefill, 4096u, 1'700u * kMs);
        EXPECT_FALSE(replay.observer.needsUndisturbedStep());
        EXPECT_NEAR(replay.observer.usualStep(1u, 4096u)->first.ns, 1'700.0 * kMs, 1.0) << "A faster placement counts at once";

        // Recorded in issue #171: short chunks at the end of a prompt kept the baseline of long ones outdated.
        for (int i = 0; i < 8; ++i)
        {
            replay.observer.beginWave();
            replay.step(kPrefill, 4096u, 1'750u * kMs);
            replay.observer.endWave(400u * kMs);
        }
        replay.step(kPrefill, 4096u, 1'700u * kMs);
        replay.step(kPrefill, 256u, 280u * kMs);
        EXPECT_FALSE(replay.observer.needsUndisturbedStep());
        replay.observer.beginWave();
        replay.step(kPrefill, 4096u, 1'750u * kMs);
        EXPECT_TRUE(replay.observer.needsUndisturbedStep()) << "A short step says nothing about a long one";
    }

    TEST(MoEOverlayMovementPace, AbandonedWavesAreNoEvidence)
    {
        Replay replay;
        replay.request();
        for (int i = 0; i < 5; ++i) replay.step(kDecode, 1u, 23u * kMs);
        replay.observer.beginWave();
        replay.step(kDecode, 1u, 40u * kMs);
        replay.observer.endWave(0u);
        replay.step(kDecode, 1u, 23u * kMs);
        EXPECT_FALSE(replay.observer.pace().cost_measured);
    }

    TEST(MoEOverlayServiceTimeScale, IsAnUpperBoundUntilPlacementsDiffer)
    {
        MoEOverlayServiceTimeScale scale;
        EXPECT_DOUBLE_EQ(scale.value(), 0.0);
        scale.observe(60.0, 0.0, 64u); // No undisturbed step yet.
        EXPECT_DOUBLE_EQ(scale.value(), 0.0);
        for (int i = 0; i < 5; ++i) scale.observe(60.0, 24.0, 64u);
        EXPECT_DOUBLE_EQ(scale.value(), 0.4);
    }

    TEST(MoEOverlayServiceTimeScale, SeparatesTheFixedPartOnceTheModelSpreads)
    {
        // Real step = 20 + 0.1 * model. The ratio alone would claim four times the true gain.
        MoEOverlayServiceTimeScale scale;
        for (const double predicted : {60.0, 50.0, 40.0, 30.0, 20.0}) scale.observe(predicted, 20.0 + 0.1 * predicted, 64u);
        EXPECT_NEAR(scale.value(), 0.1, 1e-9);
        // A placement that looks better but is not faster saves nothing.
        MoEOverlayServiceTimeScale flat;
        for (const double predicted : {60.0, 40.0, 20.0, 10.0}) flat.observe(predicted, 24.0, 64u);
        EXPECT_NEAR(flat.value(), 0.0, 1e-9);
    }

    namespace
    {
        /** @return Demand of one advantage of 100 calls among 140 per window, minus two standard deviations. */
        double certainWindows(int windows) { return double(windows) - 2.0 * std::sqrt(140.0 * windows) / 100.0; }

        /** @return One decode window over four experts of one layer. */
        std::vector<std::uint64_t> window(std::array<std::uint64_t, 4> counts)
        {
            std::vector<std::uint64_t> all(3u * counts.size(), 0u);
            std::copy(counts.begin(), counts.end(), all.begin());
            return all;
        }
        constexpr std::array<MoEOverlayDemandHistory::Edge, 2> kPromote2Demote0{{{2u, 1}, {0u, -1}}};
    }

    TEST(MoEOverlayDemandHistory, LastingDemandAddsUpAcrossMergedWindows)
    {
        MoEOverlayDemandHistory history;
        EXPECT_DOUBLE_EQ(history.persistence(kPromote2Demote0)[0], 1.0);
        for (int i = 1; i <= 100; ++i)
        {
            history.observe(window({20, 30, 120, 20}), 64u);
            EXPECT_NEAR(history.persistence(kPromote2Demote0)[0], certainWindows(i), 1e-9);
        }
        EXPECT_DOUBLE_EQ(history.persistence(kPromote2Demote0)[1], 1.0) << "No prefill window was seen";
        EXPECT_EQ(history.tokens(), 6'400u);
    }

    TEST(MoEOverlayDemandHistory, AChangedTopicStartsAnewAndAlternatingTopicsNeverAddUp)
    {
        MoEOverlayDemandHistory history;
        for (int i = 0; i < 20; ++i) history.observe(window({120, 30, 20, 20}), 64u);
        history.observe(window({20, 30, 120, 20}), 64u);
        EXPECT_NEAR(history.persistence(kPromote2Demote0)[0], certainWindows(1), 1e-9);
        history.observe(window({20, 30, 120, 20}), 64u);
        EXPECT_NEAR(history.persistence(kPromote2Demote0)[0], certainWindows(2), 1e-9);
        for (int i = 0; i < 20; ++i)
        {
            history.observe(window({120, 30, 20, 20}), 64u);
            EXPECT_DOUBLE_EQ(history.persistence(kPromote2Demote0)[0], 1.0);
            history.observe(window({20, 30, 120, 20}), 64u);
            EXPECT_LE(history.persistence(kPromote2Demote0)[0], certainWindows(2)) << "Only the two windows in a row add up";
        }
        EXPECT_LE(history.persistence(kPromote2Demote0)[0], 1.0);
    }

    /** The best of many candidates in one short window is mostly luck. Repeated luck of other experts is not demand. */
    TEST(MoEOverlayDemandHistory, FewCallsAreNoCertainDemand)
    {
        MoEOverlayDemandHistory history;
        history.observe(window({0, 2, 3, 1}), 64u);
        EXPECT_DOUBLE_EQ(history.persistence(kPromote2Demote0)[0], 0.0);
        for (int i = 0; i < 9; ++i) history.observe(window({1, 2, 3, 1}), 64u);
        EXPECT_GT(history.persistence(kPromote2Demote0)[0], 3.0) << "The same small lead in ten windows is demand";
    }

    TEST(MoEOverlayMovementQuote, LastingDemandPaysAndAFasterTransferPaysSooner)
    {
        MoEOverlayMovementPace pace; // Unmeasured: 10 ms of transfer cost 10 ms.
        const auto quote = [&](double persistence)
        {
            return quoteMoEOverlayMovement({4.0 * kMs, 0.0, 0.0}, {persistence, 9.0, 9.0}, {0.5, 1.0, 1.0}, pace, 10u * kMs, 0u);
        };
        EXPECT_EQ(quote(1.0).service_gain_ns, 2u * kMs);
        EXPECT_EQ(quote(1.0).exposed_cost_ns, 10u * kMs);
        EXPECT_GT(quote(6.0).service_gain_ns, quote(6.0).exposed_cost_ns);
        pace.exposed_per_transfer_ns = 0.1;
        pace.cost_measured = true;
        EXPECT_GT(quote(1.0).service_gain_ns, quote(1.0).exposed_cost_ns);
        EXPECT_EQ(quoteMoEOverlayMovement({}, {}, {}, pace, 10u * kMs, 7u * kMs).exposed_cost_ns, 7u * kMs)
            << "A calibration beside inference is used as it is";
    }
} // namespace llaminar2
