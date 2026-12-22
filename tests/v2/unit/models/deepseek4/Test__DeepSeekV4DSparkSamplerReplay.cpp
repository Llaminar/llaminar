/**
 * @file Test__DeepSeekV4DSparkSamplerReplay.cpp
 * @brief Replay compact rows recorded from the converted tiny DSpark pair
 * through production host sampling and verification.
 *
 * This test checks sampling and commitment, not DSpark model evaluation or
 * equivalence of grouped and serial target projection arithmetic.
 */
#include "DeepSeekV4DSparkSamplerReplay.generated.h"
#include "execution/mtp/MTPRejectionSampler.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace llaminar2::test::dsv4
{
    namespace
    {
        using Json = nlohmann::json;
        constexpr int kWidth = 5;
        constexpr int kTopK = 16;
        constexpr uint64_t kDraftSeedDomain = 0xD1B54A32D192ED03ull;

        struct ReplayRow
        {
            std::vector<SamplingDistributionEntry> distribution;
            float threshold;
            int expected_token;
        };

        /** @brief Validate one recorded row and rebuild its production distribution. */
        ReplayRow readRow(const Json &row, uint64_t seed, int position, float temperature, int vocabulary)
        {
            const auto ids = row.at("ids").get<std::array<int, kTopK>>();
            const auto scores = row.at("logits").get<std::array<float, kTopK>>();
            if (row.at("ids").size() != kTopK || row.at("logits").size() != kTopK ||
                row.at("position") != position)
                throw std::invalid_argument("DSpark replay row shape or position differs");
            for (int i = 0; i < kTopK; ++i)
            {
                if (ids[i] < 0 || ids[i] >= vocabulary || !std::isfinite(scores[i]) ||
                    (i && (scores[i - 1] < scores[i] ||
                           (scores[i - 1] == scores[i] && ids[i - 1] >= ids[i]))))
                    throw std::invalid_argument("DSpark replay row has invalid or unsorted support");
                for (int j = 0; j < i; ++j)
                    if (ids[j] == ids[i])
                        throw std::invalid_argument("DSpark replay row repeats a token");
            }
            const float threshold = sampling_math::mtp_spec_threshold_from_seed(seed, position, 0);
            EXPECT_EQ(static_cast<uint32_t>(threshold * 16777216.0f), row.at("draw_u24").get<uint32_t>());
            const int expected = row.at("token").get<int>();
            if (temperature == 0.0f)
                return {{{ids.front(), 1.0f}}, threshold, expected};

            std::array<int, kTopK> selected{};
            std::array<float, kTopK> probs{}, scratch{};
            sampling_math::build_topk_topp_distribution_from_sorted(
                scores.data(), ids.data(), kTopK, 1.0f, temperature,
                selected.data(), probs.data(), scratch.data());
            std::vector<SamplingDistributionEntry> distribution;
            for (int i = 0; i < kTopK; ++i)
                if (selected[i] >= 0 && probs[i] > 0.0f)
                    distribution.push_back({selected[i], probs[i]});
            return {std::move(distribution), threshold, expected};
        }

        /** @brief Replay from the recorded prompt boundary with no retained state across runs. */
        void replay(const Json &report)
        {
            ASSERT_EQ(report.at("version"), 1);
            ASSERT_EQ(report.at("block_size"), kWidth);
            ASSERT_EQ(report.at("top_k"), kTopK);
            const uint64_t seed = report.at("seed").get<uint64_t>();
            const float temperature = report.at("temperature").get<float>();
            ASSERT_NE(seed, 0u);
            ASSERT_TRUE(temperature == 0.0f || temperature == 1.0f);
            const int vocabulary = report.at("vocab_size").get<int>();
            ASSERT_GE(vocabulary, kTopK);
            const auto prompt = report.at("prompt").get<std::vector<int>>();
            ASSERT_GE(prompt.size(), 2u);
            for (const int token : prompt)
                ASSERT_TRUE(token >= 0 && token < vocabulary);
            ASSERT_TRUE(report.at("transactions").is_array());
            ASSERT_FALSE(report.at("transactions").empty());
            std::vector<int32_t> stream;
            for (const auto &step : report.at("transactions"))
            {
                const int start = static_cast<int>(prompt.size() + stream.size());
                SCOPED_TRACE(start);
                ASSERT_EQ(step.at("draft").size(), kWidth);
                ASSERT_EQ(step.at("target").size(), kWidth);
                ASSERT_EQ(step.at("confidence").size(), kWidth);
                for (const auto &value : step.at("confidence"))
                    ASSERT_TRUE(std::isfinite(value.get<float>()));
                const auto anchor = readRow(step.at("anchor"), seed, start - 1, temperature, vocabulary);
                const auto anchor_token = sampleMTPDistributionWithThreshold(anchor.distribution, anchor.threshold);
                ASSERT_EQ(anchor_token, anchor.expected_token);
                MTPDecodeCatchupGreedyRequest request;
                request.draft_tokens.push_back(anchor_token);
                std::vector<MTPRejectionSampleRowResult> rows;
                for (int i = 0; i < kWidth; ++i)
                {
                    SCOPED_TRACE(i);
                    const auto draft = readRow(step.at("draft").at(i), seed ^ kDraftSeedDomain,
                                               start + i, temperature, vocabulary);
                    const auto proposal = sampleMTPDistributionWithThreshold(draft.distribution, draft.threshold);
                    ASSERT_EQ(proposal, draft.expected_token);
                    request.draft_tokens.push_back(proposal);
                    const auto target = readRow(step.at("target").at(i), seed, start + i, temperature, vocabulary);
                    const auto &decision = rows.emplace_back(
                        sampleMTPSerialEquivalentTargetRow(target.distribution, proposal, target.threshold));
                    ASSERT_TRUE(decision.ok) << decision.error;
                    EXPECT_EQ(decision.token, target.expected_token);
                    EXPECT_EQ(decision.accepted, proposal == target.expected_token);
                }
                const int accepted = step.at("accepted").get<int>();
                ASSERT_GE(accepted, 0);
                ASSERT_LE(accepted, kWidth);
                ASSERT_EQ(step.at("bonus").is_null(), accepted != kWidth);
                std::optional<int32_t> bonus;
                if (!step.at("bonus").is_null())
                {
                    const auto row = readRow(step.at("bonus"), seed, start + kWidth, temperature, vocabulary);
                    bonus = sampleMTPDistributionWithThreshold(row.distribution, row.threshold);
                    ASSERT_EQ(*bonus, row.expected_token);
                }
                const auto outcome = summarizeAllPositionMTPRejectionBatch(request, rows, bonus);
                ASSERT_TRUE(outcome.ok) << outcome.error;
                EXPECT_EQ(outcome.accepted_speculative_prefix, accepted);
                EXPECT_EQ(outcome.consumed_verifier_rows, step.at("consumed").get<int>());
                EXPECT_EQ(outcome.target_verifier_state_commit_count, accepted + 1);
                EXPECT_EQ(outcome.ready_token, bonus.value_or(-1));
                EXPECT_EQ(outcome.output_tokens, step.at("output").get<std::vector<int32_t>>());
                stream.insert(stream.end(), outcome.output_tokens.begin(), outcome.output_tokens.end());
            }
            EXPECT_EQ(stream, report.at("serial").get<std::vector<int32_t>>());
        }
    }

    /** @test Both greedily and stochastically recorded transactions survive a fresh replay. */
    TEST(DeepSeekV4DSparkSamplerReplay, ReplaysRecordedDraftAndVerifierRows)
    {
        const auto reports = Json::parse(kDSparkSamplerReplay);
        ASSERT_TRUE(reports.is_array());
        ASSERT_EQ(reports.size(), 4u);
        for (const auto i : {0, 2})
        {
            ASSERT_EQ(reports.at(i).at("temperature"), 0.0f);
            ASSERT_EQ(reports.at(i + 1).at("temperature"), 1.0f);
            ASSERT_EQ(reports.at(i).at("prompt"), reports.at(i + 1).at("prompt"));
        }
        ASSERT_LT(reports.at(0).at("prompt").size(), 16u);
        ASSERT_GT(reports.at(2).at("prompt").size(), 16u);
        for (const auto &report : reports)
        {
            ASSERT_NO_FATAL_FAILURE(replay(report));
            ASSERT_NO_FATAL_FAILURE(replay(report));
        }
    }
}
