/**
 * @file DeepSeekV4DSparkDecisionReplay.h
 * @brief Share the independent generation-decision tape decoder between host and retained CUDA tests.
 * No probability computation, decision inference or kernel launch belongs in this fixture adapter.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4DSparkStatePublication.h"

#include <array>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2::test
{
/** @brief Literal operands for one exact-width target leaf after native comparison. */
struct DeepSeekV4DSparkDecisionReplayCase
{
    static constexpr int support = 4;
    int context, vocab;
    std::int32_t eos, frontier, remaining, carried;
    std::uint64_t seed;
    std::vector<std::int32_t> input, argmax, targetIds;
    std::vector<float> targetProbabilities;
    std::vector<deepseek4::DSparkVerificationRow> decisions;

    /** @brief Reject malformed tape extents before forming any native view. */
    DeepSeekV4DSparkDecisionReplayCase(const nlohmann::json &full, const nlohmann::json &entry)
        : context(full.at("generation_decision").at("context")), vocab(full.at("vocab")), eos(full.at("eos")),
          frontier(entry.at("frontier")), remaining(entry.at("remaining")), carried(entry.at("carried").get<bool>() ? 1 : 0),
          seed(entry.at("seed")), input(entry.at("inputs").get<std::vector<std::int32_t>>()),
          argmax(entry.at("argmax").get<std::vector<std::int32_t>>())
    {
        using D = deepseek4::DSparkVerificationDecision;
        for (const auto &row : entry.at("decisions"))
            decisions.push_back({row.at("accepted").get<bool>() ? D::Accepted : D::Corrected, row.at("token"), row.at("acceptance")});
        for (const auto &row : entry.at("target_ids"))
        {
            if (row.size() != support) throw std::invalid_argument("invalid taped target ID support");
            for (const auto &id : row) targetIds.push_back(id);
        }
        for (const auto &row : entry.at("target_probs"))
        {
            if (row.size() != support) throw std::invalid_argument("invalid taped target probability support");
            for (const auto &p : row) targetProbabilities.push_back(p);
        }
        if (input.empty() || argmax.size() != input.size() || decisions.size() + 1 != input.size() ||
            targetIds.size() != input.size() * support || targetProbabilities.size() != targetIds.size())
            throw std::invalid_argument("incomplete exact-width generation decision tape");
    }

    /** @return Actual target input rows including the anchor. */
    [[nodiscard]] int width() const noexcept { return static_cast<int>(input.size()); }

    /** @brief Check the typed decision against the independent literal row/prefix/output expectations. */
    void check(const deepseek4::DSparkGenerationDecision &out, const nlohmann::json &want) const
    {
        using Next = deepseek4::DSparkNextCondition;
        ASSERT_TRUE(out.valid());
        const auto next = want.at("next").get<std::string>();
        ASSERT_TRUE(next == "terminal" || next == "correction" || next == "bonus");
        EXPECT_EQ(out.next(), next == "terminal" ? Next::Terminal : next == "correction" ? Next::CarriedCorrection : Next::FreshBonus);
        EXPECT_EQ(out.nextToken(), want.at("token"));
        EXPECT_EQ(out.stoppedOnToken(), want.at("stopped").get<bool>());
        EXPECT_EQ(out.firstNewInputRow(), carried);
        const auto &p = out.prefix();
        ASSERT_EQ(p.targetRowsToCommit, want.at("committed"));
        ASSERT_GE(p.targetRowsToCommit, carried);
        ASSERT_LE(p.targetRowsToCommit, width());
        std::vector<std::int32_t> response(input.begin() + carried, input.begin() + p.targetRowsToCommit);
        EXPECT_EQ(p.correction, want.at("correction"));
        if (p.correction >= 0) response.push_back(p.correction);
        EXPECT_EQ(response, want.at("output").get<std::vector<std::int32_t>>());
        EXPECT_EQ(p.emitted, response.size());
    }
};
/** @brief A recorded initial response prefix and its existing controller/anchor destinations. */
struct DeepSeekV4DSparkResponseReplayLedger
{
    static constexpr int poison = -431;
    std::array<int, sampling_math::kDeviceGenerationControlCount> control{};
    std::vector<std::int32_t> response;
    std::int32_t anchor;

    /** @brief Initialize canonical words without mimicking the algorithm's output. */
    DeepSeekV4DSparkResponseReplayLedger(const DeepSeekV4DSparkDecisionReplayCase &t, int capacity)
        : response(capacity, poison), anchor(t.input.front())
    {
        using namespace sampling_math;
        control[kDeviceGenerationControlOk] = 1;
        control[kDeviceGenerationControlRemainingTokenCount] = t.remaining;
        control[kDeviceGenerationControlResponseTokenCount] = t.carried;
        control[kDeviceGenerationControlNextLeadingCommittedOutputCount] = t.carried;
        if (t.carried) response[0] = anchor;
    }

    /** @return View of this same controller/response for host replay. */
    [[nodiscard]] deepseek4::DSparkResponsePublication view(int vocab)
    { return {control.data(), response.data(), &anchor, static_cast<int>(response.size()), vocab}; }

    /** @brief Check the canonical response delta and work counters against the independent tape. */
    void check(const DeepSeekV4DSparkDecisionReplayCase &t, const nlohmann::json &want) const
    {
        using namespace sampling_math;
        auto expected = want.at("output").get<std::vector<std::int32_t>>();
        const auto emitted = static_cast<int>(expected.size());
        if (t.carried) expected.insert(expected.begin(), t.input.front());
        expected.resize(response.size(), poison);
        EXPECT_EQ(response, expected);
        EXPECT_EQ(anchor, want.at("token"));
        EXPECT_EQ(control[kDeviceGenerationControlOk], 1);
        EXPECT_EQ(control[kDeviceGenerationControlErrorCode], 0);
        EXPECT_EQ(control[kDeviceGenerationControlResponseTokenCount], emitted + t.carried);
        EXPECT_EQ(control[kDeviceGenerationControlRemainingTokenCount], t.remaining - emitted);
        EXPECT_EQ(control[kDeviceGenerationControlNextLeadingCommittedOutputCount], want.at("next") == "correction" ? 1 : 0);
        EXPECT_EQ(control[kDeviceGenerationControlRequestComplete], want.at("finished").get<bool>() ? 1 : 0);
        EXPECT_EQ(control[kDeviceGenerationControlModelStopped], want.at("stopped").get<bool>() ? 1 : 0);
        EXPECT_EQ(control[kDeviceGenerationControlTransactionCount], 1);
        EXPECT_EQ(control[kDeviceGenerationControlAttemptedDraftTokenCount], t.width() - 1);
        EXPECT_EQ(control[kDeviceGenerationControlVerifierTokenCount], t.width());
        const int committed = want.at("committed");
        EXPECT_EQ(control[kDeviceGenerationControlPublishedStateCommitCount], committed);
        EXPECT_EQ(control[kDeviceGenerationControlAcceptedSpeculativeTokenCount], committed - 1);
        EXPECT_EQ(control[kDeviceGenerationControlLastTransactionEmittedTokenCount], emitted);
    }
};
} // namespace llaminar2::test
