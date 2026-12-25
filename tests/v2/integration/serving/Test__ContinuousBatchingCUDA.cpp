/**
 * @file Test__ContinuousBatchingCUDA.cpp
 * @brief The complete path of a request on the page pool of one GPU: runner, planner, model graph, captured window.
 *
 * The model is a generated Qwen3.5-MoE with gated delta nets, attention, routed and shared experts. Its weights are
 * random. Requests are compared by their tokens and by the bytes of all logits behind them.
 *
 * A process can own one runner of a GPU, so CTest runs each test in a process of its own.
 */
#include "app/InferenceRunnerAdapter.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "utils/TestOrchestrationHelper.h"
#include "utils/TinyModelGGUF.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <unistd.h>
#include <vector>

namespace llaminar2
{
namespace
{
using namespace llaminar2::test;
constexpr int kSeats = 8;

struct Answer
{
    std::vector<std::int32_t> tokens;
    ServingFinishReason finish = ServingFinishReason::None;
    std::vector<std::uint64_t> logits; ///< Digests of the complete logits behind each token.
    int cached = 0;
    bool operator==(const Answer &other) const { return tokens == other.tokens && finish == other.finish && logits == other.logits; }
};
using Answers = std::map<std::uint64_t, Answer>;

/** @brief Tokens that look random; the first @p shared of them do not depend on the request. */
ServingBatchRequest request(std::uint64_t id, int prompt, int output, float temperature, int shared = 0)
{
    ServingBatchRequest r;
    r.id = id;
    for (int i = 0; i < prompt; ++i)
        r.prompt.push_back(static_cast<std::int32_t>(100u + ((i < shared ? 1u : static_cast<std::uint32_t>(id) * 7919u) + 31u * static_cast<std::uint32_t>(i)) * 2654435761u % 30000u));
    r.max_new_tokens = output;
    r.record_logit_digests = true;
    r.sampling.temperature = temperature;
    r.sampling.top_k = temperature == 0.0f ? 1 : 40;
    r.sampling.top_p = temperature == 0.0f ? 1.0f : 0.95f;
    r.sampling.seed = static_cast<unsigned>(1000 + id);
    return r;
}

class Test__ContinuousBatchingCUDA : public ::testing::Test
{
protected:
    static void SetUpTestSuite()
    {
        path_ = (std::filesystem::temp_directory_path() / ("llaminar-tiny-qwen35moe-" + std::to_string(::getpid()) + ".gguf")).string();
        writeTinyQwen35MoE(path_);
    }
    static void TearDownTestSuite() { std::filesystem::remove(path_); }

    void start(bool reuse, bool benchmark = false)
    {
        auto config = TestOrchestrationHelper::buildSimpleConfig(path_, DeviceId::cuda(0), 1024);
        config.serve_mode = !benchmark;
        config.local_requests = config.benchmark_mode = benchmark;
        config.batch_size = kSeats;
        config.deterministic = false;
        config.prefix_cache.enabled = reuse;
        config.prefix_cache.storage_mode = PrefixCacheStorageMode::Ram;
        runner_ = TestOrchestrationHelper::create(config);
        ASSERT_NE(runner_, nullptr);
        runner_->recordServingLogits();
        ASSERT_TRUE(runner_->initialize()) << runner_->lastError();
        ASSERT_EQ(runner_->servingBatchUnsupportedReason(), "") << "the model must run on the page pool";
        ASSERT_GE(runner_->servingBatchCapacity(), kSeats);
    }

    /** @brief Serve requests; `entries[step]` arrive before that step. */
    Answers serve(const std::map<int, std::vector<ServingBatchRequest>> &entries)
    {
        Answers answers;
        for (int step = 0; step < 2000; ++step)
        {
            if (const auto now = entries.find(step); now != entries.end())
                for (const auto &r : now->second) EXPECT_TRUE(runner_->submitServingRequest(r)) << runner_->lastError();
            for (const auto &event : runner_->stepServingBatch())
            {
                auto &answer = answers[event.id];
                answer.tokens.insert(answer.tokens.end(), event.tokens.begin(), event.tokens.end());
                answer.logits.insert(answer.logits.end(), event.logit_digests.begin(), event.logit_digests.end());
                answer.cached = std::max(answer.cached, event.cached_prompt_tokens);
                EXPECT_EQ(event.error, "");
                if (event.finished()) answer.finish = event.finish;
            }
            if (!runner_->servingBatchFailure().empty())
            {
                ADD_FAILURE() << runner_->servingBatchFailure();
                break;
            }
            if (runner_->servingBatchIdle() && (entries.empty() || step >= entries.rbegin()->first)) break;
        }
        return answers;
    }
    /** @brief One request after another. Prompts that the pool keeps outlive a session. */
    Answers alone(const std::vector<ServingBatchRequest> &requests)
    {
        Answers answers;
        for (const auto &r : requests)
        {
            EXPECT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
            answers.merge(serve({{0, {r}}}));
            runner_->endServingBatch();
        }
        return answers;
    }

    static inline std::string path_;
    std::unique_ptr<IOrchestrationRunner> runner_;
};

/** @test Prompts of every length class, greedy and sampled, that start together or later give what they give alone. */
TEST_F(Test__ContinuousBatchingCUDA, RequestsTogetherEqualTheirRunAlone)
{
    start(false);
    const std::vector<ServingBatchRequest> requests{request(1, 1, 40, 0.0f), request(2, 17, 33, 0.8f), request(3, 64, 50, 0.0f), request(4, 65, 21, 0.9f),
        request(5, 300, 40, 0.0f), request(6, 511, 30, 0.7f), request(7, 700, 25, 0.0f), request(8, 38, 60, 1.0f)};
    const auto want = alone(requests);
    for (const auto &[id, answer] : want)
    {
        EXPECT_EQ(answer.tokens.size(), static_cast<std::size_t>(requests[id - 1].max_new_tokens)) << id;
        EXPECT_EQ(answer.logits.size(), answer.tokens.size()) << id;
    }

    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto together = serve({{0, requests}});
    runner_->endServingBatch();
    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto staggered = serve({{0, {requests[4], requests[1]}}, {2, {requests[6]}}, {3, {requests[0], requests[7], requests[2]}}, {5, {requests[5], requests[3]}}});
    runner_->endServingBatch();
    for (const auto &r : requests)
    {
        EXPECT_TRUE(together.at(r.id) == want.at(r.id)) << "together: request " << r.id;
        EXPECT_TRUE(staggered.at(r.id) == want.at(r.id)) << "staggered: request " << r.id;
    }
}

/** @test A short piece of a prompt has the bytes of the same tokens decoded one after another. */
TEST_F(Test__ContinuousBatchingCUDA, AShortPieceEqualsSingleDecodes)
{
    start(false);
    for (const int rows : {2, 4, 8, 16, 23}) // The last one is pieces of 16, 4, 2 and 1.
    {
        const auto piece = request(1, rows, 6, 0.0f);
        auto single = piece;
        single.prompt.resize(1);
        single.max_new_tokens += rows - 1;
        single.paced = true;
        const auto want = alone({piece}).at(1);
        ASSERT_EQ(want.logits.size(), 6u);

        ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
        ASSERT_TRUE(runner_->submitServingRequest(single)) << runner_->lastError();
        for (int i = 1; i < rows; ++i) runner_->forceServingToken(single.id, piece.prompt[static_cast<std::size_t>(i)]);
        runner_->grantServingTokens(single.id, 6);
        auto got = serve({});
        runner_->endServingBatch();
        ASSERT_EQ(got.at(1).logits.size(), static_cast<std::size_t>(rows + 5));
        EXPECT_TRUE(std::ranges::equal(std::span(got.at(1).logits).last(6), want.logits)) << rows << " rows";
        EXPECT_TRUE(std::ranges::equal(std::span(got.at(1).tokens).last(6), want.tokens)) << rows << " rows";
    }
}

/** @test A repeated prompt starts from its pages and its saved recurrent state, with the tokens of its cold run. */
TEST_F(Test__ContinuousBatchingCUDA, AReusedPrefixEqualsAColdRun)
{
    start(true);
    const std::vector<ServingBatchRequest> requests{request(1, 400, 30, 0.8f, 384), request(2, 200, 30, 0.0f), request(3, 64, 30, 0.0f)};
    const auto cold = alone(requests);
    for (const auto &[id, answer] : cold) EXPECT_EQ(answer.cached, 0) << "request " << id;
    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto sibling = request(4, 400, 30, 0.0f, 384); // The same 384 tokens, then others.
    const auto warm = serve({{0, {requests[0], requests[1], requests[2], sibling}}});
    runner_->endServingBatch();
    EXPECT_EQ(warm.at(1).cached, 384);
    EXPECT_EQ(warm.at(2).cached, 192);
    EXPECT_EQ(warm.at(3).cached, 0) << "the last token of a prompt is computed, and its page with it";
    EXPECT_EQ(warm.at(4).cached, 384) << "another request with the same start";
    for (const auto &r : requests) EXPECT_TRUE(warm.at(r.id) == cold.at(r.id)) << "request " << r.id;
}

/** @test The benchmark computes each prompt again, and a runner ends the session that is still open when it shuts down. */
TEST_F(Test__ContinuousBatchingCUDA, ABenchmarkReusesNothingAndMayOutliveTheRunner)
{
    start(true, true);
    const auto r = request(1, 200, 16, 0.0f);
    ASSERT_TRUE(runner_->beginServingBatch(1)) << runner_->lastError();
    EXPECT_EQ(serve({{0, {r}}}).at(1).cached, 0);
    EXPECT_EQ(serve({{0, {r}}}).at(1).cached, 0) << "every measured prompt is computed";
    runner_->endServingBatch();
    InferenceRunnerAdapter adapter(runner_.get());
    const std::vector<int> prompt(r.prompt.begin(), r.prompt.end());
    ASSERT_TRUE(adapter.forward(prompt.data(), static_cast<int>(prompt.size())));
    runner_->shutdown(); // The session of the adapter still holds a request, pages and a graph.
    EXPECT_FALSE(runner_->submitServingRequest(r));
}
} // namespace
} // namespace llaminar2
