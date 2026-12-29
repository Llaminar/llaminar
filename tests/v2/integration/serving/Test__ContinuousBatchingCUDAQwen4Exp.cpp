/**
 * @file Test__ContinuousBatchingCUDAQwen4Exp.cpp
 * @brief Complete single-GPU paged serving path for Qwen4Exp (GDN + sparse QSA + PLE + routed MoE + MTP).
 *
 * Uses the reduced-layer/reduced-expert Qwen4Exp generator (8 main layers = 6 GDN + 2 QSA, 16 experts, PLE at layer 1,
 * optional separate predictor file). Every request is compared by its tokens and the SHA-256/FNV digests of all logits.
 *
 * A process can own one runner of a GPU, so CTest runs each test in a process of its own.
 */
#include "app/InferenceRunnerAdapter.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "loaders/ImmutableRowTablePolicy.h"
#include "utils/ReducedQwen4ExpGGUF.h"
#include "utils/TestOrchestrationHelper.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <unistd.h>
#include <vector>

namespace llaminar2
{
namespace
{
using namespace llaminar2::test;
constexpr int kSeats = 8;
/**
 * GPU memory for the reduced Qwen4Exp model, its graphs, and a pool holding ~20-40 pages of 64 tokens
 * (enough for a few contexts, not all eight) so suspension and RAM/disk prefix eviction execute.
 */
constexpr std::size_t kTightMegabytes = 3846;

struct Answer
{
    std::vector<std::int32_t> tokens;
    ServingFinishReason finish = ServingFinishReason::None;
    std::vector<std::uint64_t> logits;
    int cached = 0;
    std::string source;
    bool operator==(const Answer &other) const { return tokens == other.tokens && finish == other.finish && logits == other.logits; }
};
using Answers = std::map<std::uint64_t, Answer>;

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
    r.sampling.seed = static_cast<unsigned>(2000 + id);
    return r;
}

class Test__ContinuousBatchingCUDAQwen4Exp : public ::testing::Test
{
protected:
    static void SetUpTestSuite()
    {
        const std::string pid = std::to_string(::getpid());
        main_path_ = (std::filesystem::temp_directory_path() / ("llaminar-reduced-qwen4exp-" + pid + ".gguf")).string();
        quiet_path_ = (std::filesystem::temp_directory_path() / ("llaminar-quiet-qwen4exp-" + pid + ".gguf")).string();
        predictor_path_ = (std::filesystem::temp_directory_path() / ("llaminar-quiet-qwen4exp-pred-" + pid + ".gguf")).string();
    }
    static void TearDownTestSuite()
    {
        std::filesystem::remove(main_path_);
        std::filesystem::remove(quiet_path_);
        std::filesystem::remove(predictor_path_);
    }

    struct Options
    {
        int context = 1024;
        int seats = kSeats;
        int drafts = 0;
        bool reuse = false;
        PrefixCacheStorageMode storage = PrefixCacheStorageMode::Device;
        std::size_t gpu_megabytes = 0;
        std::string kv_precision = "auto";
        ImmutableRowStoragePreference ngram_storage = ImmutableRowStoragePreference::VRAM;
    };

    void start(const Options &options)
    {
        std::string model_path = main_path_;
        if (options.drafts)
        {
            if (!std::filesystem::exists(quiet_path_)) writeQuietQwen4Exp(quiet_path_);
            if (!std::filesystem::exists(predictor_path_)) writeQuietQwen4ExpPredictor(predictor_path_);
            model_path = quiet_path_;
        }
        else if (!std::filesystem::exists(main_path_))
        {
            writeReducedQwen4ExpMain(main_path_);
        }

        auto config = TestOrchestrationHelper::buildSimpleConfig(model_path, DeviceId::cuda(0), options.context);
        if (options.drafts) config.shared_predictor.emplace(predictor_path_);
        config.mtp.enabled = options.drafts != 0;
        config.mtp.draft_tokens = std::max(1, options.drafts);
        config.mtp.depth_policy.mode = MTPDepthPolicyMode::Fixed;
        config.serve_mode = true;
        config.batch_size = options.seats;
        config.deterministic = false;
        config.kv_cache_precision = options.kv_precision;
        config.ngram_table_policy.storage = options.ngram_storage;
        config.prefix_cache.enabled = options.reuse;
        config.prefix_cache.storage_mode = options.storage;
        config.prefix_cache.disk_dir = store_ = main_path_ + ".store";
        config.prefix_cache.disk_budget_bytes = 512u << 20;
        if (options.gpu_megabytes)
        {
            config.max_gpu_memory_mb = options.gpu_megabytes;
            config.prefix_cache.device_budget_bytes = 0;
        }
        runner_ = TestOrchestrationHelper::create(config);
        ASSERT_NE(runner_, nullptr);
        runner_->recordServingLogits();
        ASSERT_TRUE(runner_->initialize()) << runner_->lastError();
        ASSERT_EQ(runner_->servingBatchUnsupportedReason(), "") << "Qwen4Exp must run on the CUDA page pool";
        ASSERT_GE(runner_->servingBatchCapacity(), options.seats);
    }

    Answers serve(const std::map<int, std::vector<ServingBatchRequest>> &entries)
    {
        Answers answers;
        for (int step = 0; step < 8000; ++step)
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
                else if (event.prompt_ready_at) runner_->grantServingTokens(event.id, single_outputs_ ? 1 : 5);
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

    Answers alone(const std::vector<ServingBatchRequest> &requests, int seats = kSeats)
    {
        Answers answers;
        for (const auto &r : requests)
        {
            EXPECT_TRUE(runner_->beginServingBatch(seats)) << runner_->lastError();
            answers.merge(serve({{0, {r}}}));
            runner_->endServingBatch();
        }
        return answers;
    }

    void TearDown() override
    {
        runner_.reset();
        if (!store_.empty()) std::filesystem::remove_all(store_);
    }

    static inline std::string main_path_, quiet_path_, predictor_path_;
    std::string store_;
    std::uint64_t drafted_ = 0, accepted_ = 0;
    bool single_outputs_ = false;
    std::unique_ptr<IOrchestrationRunner> runner_;
};

/** @test Prompts of every length class, greedy and sampled, together and staggered, match their run alone bit-for-bit. */
TEST_F(Test__ContinuousBatchingCUDAQwen4Exp, RequestsTogetherEqualTheirRunAlone)
{
    start({});
    const std::vector<ServingBatchRequest> requests{
        request(1, 1, 24, 0.0f), request(2, 17, 20, 0.8f), request(3, 64, 24, 0.0f), request(4, 65, 18, 0.9f),
        request(5, 300, 20, 0.0f), request(6, 511, 18, 0.7f), request(7, 700, 16, 0.0f), request(8, 38, 28, 1.0f)};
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
    const auto staggered = serve({
        {0, {requests[4], requests[1]}}, {2, {requests[6]}},
        {3, {requests[0], requests[7], requests[2]}}, {5, {requests[5], requests[3]}}});
    runner_->endServingBatch();
    for (const auto &r : requests)
    {
        EXPECT_TRUE(together.at(r.id) == want.at(r.id)) << "together: request " << r.id;
        EXPECT_TRUE(staggered.at(r.id) == want.at(r.id)) << "staggered: request " << r.id;
    }
}

/** @test Short prompt pieces (2, 4, 8, 16, 23) give the exact logits of single-token decodes. */
TEST_F(Test__ContinuousBatchingCUDAQwen4Exp, AShortPieceEqualsSingleDecodes)
{
    start({});
    for (const int rows : {2, 4, 8, 16, 23})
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

/** @test Reused GPU prefixes restore GDN, QSA partial keys, and PLE histories bit-identically. */
TEST_F(Test__ContinuousBatchingCUDAQwen4Exp, AReusedPrefixEqualsAColdRun)
{
    start({.reuse = true});
    const std::vector<ServingBatchRequest> requests{
        request(1, 400, 20, 0.8f, 384), request(2, 200, 20, 0.0f), request(3, 64, 20, 0.0f)};
    const auto cold = alone(requests);
    for (const auto &[id, answer] : cold) EXPECT_EQ(answer.cached, 0) << "request " << id;
    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto sibling = request(4, 400, 20, 0.0f, 384);
    const auto warm = serve({{0, {requests[0], requests[1], requests[2], sibling}}});
    runner_->endServingBatch();
    EXPECT_EQ(warm.at(1).cached, 384);
    EXPECT_EQ(warm.at(2).cached, 192);
    EXPECT_EQ(warm.at(3).cached, 0);
    EXPECT_EQ(warm.at(4).cached, 384);
    for (const auto &r : requests) EXPECT_TRUE(warm.at(r.id) == cold.at(r.id)) << "request " << r.id;
}

/** @test Prompts exceeding 2051 tokens exercise paged QSA pool scoring and top-512 selection. */
TEST_F(Test__ContinuousBatchingCUDAQwen4Exp, LongContextRankingEqualsRunAlone)
{
    start({.context = 4096, .seats = 4, .reuse = true});
    const std::vector<ServingBatchRequest> requests{
        request(1, 2100, 16, 0.0f, 2048), request(2, 2300, 16, 0.7f),
        request(3, 2100, 16, 0.0f, 2048), request(4, 40, 16, 0.0f)};
    const auto want = alone(requests, 4);
    ASSERT_TRUE(runner_->beginServingBatch(4)) << runner_->lastError();
    const auto together = serve({{0, requests}});
    runner_->endServingBatch();
    EXPECT_GE(together.at(1).cached, 2048);
    EXPECT_GE(together.at(3).cached, 2048);
    for (const auto &r : requests)
    {
        EXPECT_EQ(together.at(r.id).tokens.size(), 16u) << r.id;
        EXPECT_TRUE(together.at(r.id) == want.at(r.id)) << "long-context ranking request " << r.id;
    }
}

/** @test With the Qwen4Exp predictor, drafted tokens and all logit digests match single-token decode bit-for-bit. */
TEST_F(Test__ContinuousBatchingCUDAQwen4Exp, DraftsEqualSingleTokens)
{
    start({.drafts = 2, .reuse = true, .storage = PrefixCacheStorageMode::Ram});
    std::vector<ServingBatchRequest> requests;
    for (std::uint64_t id = 1; id <= kSeats; ++id)
    {
        requests.push_back(request(id, id < 4 ? static_cast<int>(id * id * 7) : 100 + 30 * static_cast<int>(id), 64, id % 2 ? 0.0f : 40.0f, id % 3 ? 0 : 64));
        auto &sampling = requests.back().sampling;
        if (id == 3 || id == 6) { sampling.presence_penalty = 1.5f; sampling.repetition_penalty = 1.1f; }
        if (id == 5) { sampling.dry_multiplier = 0.8f; sampling.dry_allowed_length = 2; }
    }
    single_outputs_ = true;
    auto one_by_one = requests;
    for (auto &r : one_by_one) r.paced = true;
    const auto want = alone(one_by_one);
    single_outputs_ = false;
    EXPECT_EQ(drafted_, 0u);
    const auto by_itself = alone(requests);
    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto together = serve({{0, requests}});
    runner_->endServingBatch();
    std::printf("%lu of %lu Qwen4Exp drafts accepted\n", static_cast<unsigned long>(accepted_), static_cast<unsigned long>(drafted_));
    EXPECT_GT(drafted_, 100u);
    EXPECT_GT(accepted_, drafted_ / 20);
    EXPECT_LT(accepted_, drafted_);
    for (const auto &r : requests)
    {
        ASSERT_EQ(want.at(r.id).tokens.size(), 64u);
        EXPECT_TRUE(by_itself.at(r.id) == want.at(r.id)) << "alone: request " << r.id;
        EXPECT_TRUE(together.at(r.id) == want.at(r.id)) << "together: request " << r.id;
    }
}

/** @test HostProvider RAM n-gram lookup (Decision 95) works inside the CUDA WHILE loop with batching, prefixes, and drafts. */
TEST_F(Test__ContinuousBatchingCUDAQwen4Exp, HostProviderRamNgramEqualsSingleTokens)
{
    start({.drafts = 2, .reuse = true, .storage = PrefixCacheStorageMode::Ram, .ngram_storage = ImmutableRowStoragePreference::RAM});
    const std::vector<ServingBatchRequest> requests{
        request(1, 1, 24, 0.0f), request(2, 65, 24, 0.8f, 64), request(3, 180, 24, 0.0f, 64), request(4, 24, 24, 0.0f)};
    single_outputs_ = true;
    auto one_by_one = requests;
    for (auto &r : one_by_one) r.paced = true;
    const auto want = alone(one_by_one);
    single_outputs_ = false;
    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto together = serve({{0, requests}});
    runner_->endServingBatch();
    EXPECT_GT(drafted_, 20u);
    for (const auto &r : requests)
        EXPECT_TRUE(together.at(r.id) == want.at(r.id)) << "HostProvider RAM request " << r.id;
}

/** @test HostProvider mmap n-gram lookup works inside the CUDA WHILE loop across short pieces, prefixes, drafts, and batched decode. */
TEST_F(Test__ContinuousBatchingCUDAQwen4Exp, HostProviderMmapNgramMatchesAlone)
{
    start({.drafts = 2, .reuse = true, .storage = PrefixCacheStorageMode::Ram, .ngram_storage = ImmutableRowStoragePreference::MemoryMapped});
    const std::vector<ServingBatchRequest> requests{
        request(1, 16, 20, 0.0f), request(2, 130, 20, 0.8f, 128), request(3, 130, 20, 0.0f, 128), request(4, 290, 20, 0.0f)};
    single_outputs_ = true;
    auto one_by_one = requests;
    for (auto &r : one_by_one) r.paced = true;
    const auto want = alone(one_by_one);
    single_outputs_ = false;
    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto together = serve({{0, requests}});
    runner_->endServingBatch();
    EXPECT_GT(drafted_, 20u);
    for (const auto &r : requests)
        EXPECT_TRUE(together.at(r.id) == want.at(r.id)) << "HostProvider mmap request " << r.id;
}

/** @test A pool that is too small for its Qwen4Exp requests suspends the youngest to RAM and resumes bit-identically. */
TEST_F(Test__ContinuousBatchingCUDAQwen4Exp, SuspendedRequestsEqualTheirRunAlone)
{
    start({.reuse = true, .storage = PrefixCacheStorageMode::Ram, .gpu_megabytes = kTightMegabytes});
    std::vector<ServingBatchRequest> requests;
    for (std::uint64_t id = 1; id <= kSeats; ++id)
        requests.push_back(request(id, 150 + 40 * static_cast<int>(id), 180, id % 2 ? 0.0f : 0.9f));
    const auto want = alone(requests);
    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto got = serve({{0, requests}});
    const auto suspensions = runner_->servingBatchOccupancy().suspensions;
    runner_->endServingBatch();
    EXPECT_GT(suspensions, 0u) << "the pool was meant to be too small: see kTightMegabytes";
    for (const auto &r : requests) EXPECT_TRUE(got.at(r.id) == want.at(r.id)) << "request " << r.id;
}

/** @test Evicted Qwen4Exp prefixes (KV + pooled index + GDN + QSA partial + PLE history) return from RAM and disk bit-identically. */
TEST_F(Test__ContinuousBatchingCUDAQwen4Exp, PromptsComeBackFromRamAndDisk)
{
    start({.reuse = true, .storage = PrefixCacheStorageMode::Tiered, .gpu_megabytes = kTightMegabytes});
    std::vector<ServingBatchRequest> requests;
    for (std::uint64_t id = 1; id <= 12; ++id)
        requests.push_back(request(id, 200 + 30 * static_cast<int>(id), 12, id % 2 ? 0.0f : 0.8f));
    for (auto &r : requests) r.paced = true;
    std::map<std::string, int> sources;
    Answers cold;
    for (int round = 0; round < 3; ++round)
    {
        SCOPED_TRACE("round " + std::to_string(round));
        if (round != 1) ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
        const auto answers = serve({{0, requests}});
        if (round) runner_->endServingBatch();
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

/** @test Q8_1 KV codec works with sparse paged QSA across batched decode and short prompt pieces. */
TEST_F(Test__ContinuousBatchingCUDAQwen4Exp, Q8KVCodecMatchesAlone)
{
    start({.kv_precision = "q8_1"});
    const std::vector<ServingBatchRequest> requests{
        request(1, 15, 20, 0.0f), request(2, 64, 20, 0.8f), request(3, 270, 20, 0.0f), request(4, 9, 20, 0.9f)};
    const auto want = alone(requests);
    ASSERT_TRUE(runner_->beginServingBatch(kSeats)) << runner_->lastError();
    const auto together = serve({{0, requests}});
    runner_->endServingBatch();
    for (const auto &r : requests)
        EXPECT_TRUE(together.at(r.id) == want.at(r.id)) << "Q8_1 request " << r.id;
}
} // namespace
} // namespace llaminar2
