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
    std::string source; ///< The tier that the cached part came from.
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

    struct Options
    {
        bool reuse = false, benchmark = false;
        PrefixCacheStorageMode storage = PrefixCacheStorageMode::Device;
        std::size_t gpu_megabytes = 0; ///< Zero: whatever is free.
        std::size_t ram_megabytes = 0; ///< Zero: the default.
        int drafts = 0; ///< With any, the model has a predictor.
    };
    /**
     * @brief Start with the least GPU memory that the server accepts.
     *
     * The planner refuses a pool without room for one full context, so this one has little more than 16 pages of 64 tokens.
     * A number in the test would stop being tight whenever the memory plan changes.
     */
    void startTight(Options options)
    {
        std::size_t refused = 0, enough = 8192;
        while (enough - refused > 4)
        {
            options.gpu_megabytes = (refused + enough) / 2;
            create(options);
            ASSERT_NE(runner_, nullptr);
            (runner_->initialize() ? enough : refused) = options.gpu_megabytes;
            runner_.reset();
        }
        ASSERT_LT(enough, 8192u);
        options.gpu_megabytes = enough;
        start(options);
    }
    void start(const Options &options)
    {
        create(options);
        ASSERT_NE(runner_, nullptr);
        ASSERT_TRUE(runner_->initialize()) << runner_->lastError();
        ASSERT_EQ(runner_->servingBatchUnsupportedReason(), "") << "the model must run on the page pool";
        ASSERT_GE(runner_->servingBatchCapacity(), kSeats);
    }
    void create(const Options &options)
    {
        if (options.drafts) writeTinyQwen35MoEWithPredictor(path_);
        auto config = TestOrchestrationHelper::buildSimpleConfig(path_, DeviceId::cuda(0), 1024);
        config.mtp.enabled = options.drafts != 0;
        config.mtp.draft_tokens = std::max(1, options.drafts);
        config.mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;
        config.serve_mode = !options.benchmark;
        config.local_requests = config.benchmark_mode = options.benchmark;
        config.batch_size = kSeats;
        config.deterministic = false;
        config.prefix_cache.enabled = options.reuse;
        config.prefix_cache.storage_mode = options.storage;
        config.prefix_cache.disk_dir = store_ = path_ + ".store";
        config.prefix_cache.disk_budget_bytes = 256u << 20;
        if (options.ram_megabytes)
        {
            config.prefix_cache.ram_budget_bytes = options.ram_megabytes << 20;
            config.prefix_cache.ram_budget_authored = true;
        }
        if (options.gpu_megabytes)
        {
            config.max_gpu_memory_mb = options.gpu_megabytes;
            config.prefix_cache.device_budget_bytes = 0; // Nothing extra for prompts that nobody runs.
        }
        runner_ = TestOrchestrationHelper::create(config);
        if (runner_) runner_->recordServingLogits();
    }

    /** @brief Serve requests; `entries[step]` arrive before that step. */
    Answers serve(const std::map<int, std::vector<ServingBatchRequest>> &entries)
    {
        Answers answers;
        for (int step = 0; step < 6000; ++step)
        {
            if (const auto now = entries.find(step); now != entries.end())
                for (const auto &r : now->second) EXPECT_TRUE(runner_->submitServingRequest(r)) << runner_->lastError();
            for (const auto &event : runner_->stepServingBatch())
            {
                auto &answer = answers[event.id];
                answer.tokens.insert(answer.tokens.end(), event.tokens.begin(), event.tokens.end());
                answer.logits.insert(answer.logits.end(), event.logit_digests.begin(), event.logit_digests.end());
                answer.cached = std::max(answer.cached, event.cached_prompt_tokens);
                if (event.cached_prompt_tokens) answer.source = event.pooled_source_tier;
                EXPECT_EQ(event.error, "");
                if (event.finished()) answer.finish = event.finish;
                if (event.mtp) { drafted_ += event.mtp->summary.draft_steps; accepted_ += event.mtp->summary.accepted_tokens; }
                else if (event.prompt_ready_at) runner_->grantServingTokens(event.id, single_outputs_ ? 1 : 5); // Of use to paced requests only.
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

    void TearDown() override
    {
        runner_.reset(); // Its shutdown still writes there.
        if (!store_.empty()) std::filesystem::remove_all(store_);
    }

    static inline std::string path_;
    std::string store_;
    std::uint64_t drafted_ = 0, accepted_ = 0;
    bool single_outputs_ = false; ///< Paced requests get one output at a time.
    std::unique_ptr<IOrchestrationRunner> runner_;
};

/** @test Prompts of every length class, greedy and sampled, that start together or later give what they give alone. */
TEST_F(Test__ContinuousBatchingCUDA, RequestsTogetherEqualTheirRunAlone)
{
    start({});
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

/**
 * @test With a predictor a request gives the tokens, and the bytes of all logits, that it gives one token at a time.
 *
 * A request that may produce only one output cannot draft, so the same runner gives the reference.
 */
TEST_F(Test__ContinuousBatchingCUDA, DraftsEqualSingleTokens)
{
    startTight({.reuse = true, .storage = PrefixCacheStorageMode::Ram, .drafts = 2});
    std::vector<ServingBatchRequest> requests;
    for (std::uint64_t id = 1; id <= kSeats; ++id)
    {
        requests.push_back(request(id, id < 4 ? static_cast<int>(id * id * 7) : 120 + 40 * static_cast<int>(id), 200, id % 2 ? 0.0f : 40.0f, id % 3 ? 0 : 64));
        auto &sampling = requests.back().sampling;
        if (id == 3 || id == 6) { sampling.presence_penalty = 1.5f; sampling.repetition_penalty = 1.1f; } // Drafts count for the rows behind them.
        if (id == 5) { sampling.dry_multiplier = 0.8f; sampling.dry_allowed_length = 2; } // It never drafts.
    }
    single_outputs_ = true;
    auto one_by_one = requests;
    for (auto &r : one_by_one) r.paced = true;
    const auto want = alone(one_by_one);
    single_outputs_ = false;
    EXPECT_EQ(drafted_, 0u) << "a request with room for one output cannot draft";
    const auto by_itself = alone(requests);
    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto together = serve({{0, requests}});
    const auto occupancy = runner_->servingBatchOccupancy();
    runner_->endServingBatch();
    EXPECT_GT(occupancy.suspensions, 0u) << "the pool was meant to be too small";
    std::printf("%lu of %lu drafts accepted\n", static_cast<unsigned long>(accepted_), static_cast<unsigned long>(drafted_));
    EXPECT_GT(drafted_, 200u);
    EXPECT_GT(accepted_, drafted_ / 10) << "the generated predictor is meant to agree often";
    EXPECT_LT(accepted_, drafted_) << "and not always";
    for (const auto &r : requests)
    {
        ASSERT_EQ(want.at(r.id).tokens.size(), 200u);
        EXPECT_TRUE(by_itself.at(r.id) == want.at(r.id)) << "alone: request " << r.id;
        EXPECT_TRUE(together.at(r.id) == want.at(r.id)) << "together: request " << r.id;
    }
}

/** @test A short piece of a prompt has the bytes of the same tokens decoded one after another. */
TEST_F(Test__ContinuousBatchingCUDA, AShortPieceEqualsSingleDecodes)
{
    start({});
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
    start({.reuse = true});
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

/** @test A pool that is too small for its requests: the youngest gives way to RAM and returns. All logits stay the same. */
TEST_F(Test__ContinuousBatchingCUDA, SuspendedRequestsEqualTheirRunAlone)
{
    startTight({.reuse = true, .storage = PrefixCacheStorageMode::Ram});
    std::vector<ServingBatchRequest> requests;
    for (std::uint64_t id = 1; id <= kSeats; ++id) requests.push_back(request(id, 150 + 40 * static_cast<int>(id), 220, id % 2 ? 0.0f : 0.9f));
    const auto want = alone(requests);
    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto got = serve({{0, requests}});
    const auto suspensions = runner_->servingBatchOccupancy().suspensions;
    runner_->endServingBatch();
    EXPECT_GT(suspensions, 0u) << "the pool was meant to be too small";
    for (const auto &r : requests) EXPECT_TRUE(got.at(r.id) == want.at(r.id)) << "request " << r.id;
}

/** @test Prompts that the pool had to drop come back from RAM, and after a new session from disk. */
TEST_F(Test__ContinuousBatchingCUDA, PromptsComeBackFromRamAndDisk)
{
    startTight({.reuse = true, .storage = PrefixCacheStorageMode::Tiered});
    std::vector<ServingBatchRequest> requests;
    for (std::uint64_t id = 1; id <= 12; ++id) requests.push_back(request(id, 200 + 30 * static_cast<int>(id), 12, id % 2 ? 0.0f : 0.8f));
    for (auto &r : requests) r.paced = true; // Like a client of the server, which asks for output once its prompt is ready.
    std::map<std::string, int> sources;
    Answers cold;
    for (int round = 0; round < 3; ++round)
    {
        SCOPED_TRACE("round " + std::to_string(round));
        if (round != 1) ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
        const auto answers = serve({{0, requests}});
        if (round) runner_->endServingBatch(); // Writes what is only in RAM to the disk.
        if (!round) { cold = answers; continue; }
        for (const auto &r : requests)
        {
            EXPECT_EQ(answers.at(r.id).tokens, cold.at(r.id).tokens) << "request " << r.id;
            EXPECT_TRUE(answers.at(r.id) == cold.at(r.id)) << "logits of request " << r.id;
            EXPECT_EQ(answers.at(r.id).cached, static_cast<int>(r.prompt.size())) << "request " << r.id << " from " << answers.at(r.id).source;
            ++sources[answers.at(r.id).source];
        }
    }
    EXPECT_GT(sources["ram"], 0);
    EXPECT_GT(sources["disk"], 0);
}

/** @test The benchmark computes each prompt again, and a runner ends the session that is still open when it shuts down. */
TEST_F(Test__ContinuousBatchingCUDA, ABenchmarkReusesNothingAndMayOutliveTheRunner)
{
    start({.reuse = true, .benchmark = true});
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
