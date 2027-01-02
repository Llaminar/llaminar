/**
 * @file Test__DeepSeekV41Engine.cpp
 * @brief The tiny DeepSeek-V4.1 model through the production loader, planner, runner, graph and executor.
 *
 * The model file comes from scripts/deepseek41/write_tiny_model_gguf.py, the expected logits from the Python reference
 * (make_tiny_model_golden.py). Both use the weights of tiny_model.py.
 */
#include "DeepSeekV41Conversations.h"

#include "backends/BackendManager.h"
#include "execution/local_execution/graph/IGraphExecutor.h"
#include "execution/runner/OrchestrationRunner.h"
#include "interfaces/IModelContext.h"
#include "loaders/HostImmutableRowProvider.h"
#include "loaders/ModelLoader.h"
#include "tensors/TensorClasses.h"
#include "tensors/TensorFactory.h"
#include "utils/MPIContext.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"
#include "utils/TestOrchestrationHelper.h"

#include <gtest/gtest.h>
#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace llaminar2
{
/** @brief Reach the inference runner: no request of the public interface asks for the logits of every position. */
class OrchestrationRunnerResolvedAdmissionTestAccess
{
public:
    static IInferenceRunner &inference(IOrchestrationRunner &runner) { return *dynamic_cast<OrchestrationRunner &>(runner).runner_; }
};
} // namespace llaminar2

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
#include "../../../unit/models/deepseek41/fixtures/deepseek41_tiny_model_golden.inc"

constexpr int kVocab = 50, kContext = 64, kChecked = static_cast<int>(std::size(kLogits)) / kVocab,
              kLength = static_cast<int>(std::size(kTokens));
using Logits = std::vector<float>;

std::vector<std::int32_t> prompt(int length) { return {kTokens, kTokens + length}; }

std::unique_ptr<IOrchestrationRunner> makeRunner(const std::string &model, const std::function<void(OrchestrationConfig &)> &adjust = {})
{
    if (!hasCPUBackend()) initCPUBackend(0);
    auto config = TestOrchestrationHelper::buildSimpleConfig(model, DeviceId::cpu(), kContext);
    config.prefix_cache.enabled = false;
    if (adjust) adjust(config);
    auto runner = TestOrchestrationHelper::create(config);
    if (!runner || !runner->initialize()) throw std::runtime_error(runner ? runner->lastError() : "no runner");
    return runner;
}

Logits lastRow(IOrchestrationRunner &runner)
{
    const float *logits = runner.lastLogits();
    if (!logits) throw std::runtime_error("no logits");
    return {logits, logits + kVocab};
}

Logits prefill(IOrchestrationRunner &runner, const std::vector<std::int32_t> &tokens)
{
    runner.clearCache();
    if (!runner.prefill(tokens)) throw std::runtime_error(runner.lastError());
    return lastRow(runner);
}

/** @brief Largest number of prompt rows per forward of the runners made during its life. */
struct ChunkRows
{
    explicit ChunkRows(int rows) { mutableDebugEnv().execution.prefill_graph_bucket_sizes = {rows}; }
    ~ChunkRows() { mutableDebugEnv().execution.prefill_graph_bucket_sizes = before; }
    std::vector<int> before = debugEnv().execution.prefill_graph_bucket_sizes;
};

void feed(IOrchestrationRunner &runner, std::int32_t token)
{
    if (const auto result = runner.forceDecodeToken(token); !result.error.empty()) throw std::runtime_error(result.error);
}

/**
 * @brief Logits of every test token, fed one by one.
 * @details Every layer then computes every row, which makes this the full recompute that a bounded prefill must equal.
 */
std::vector<Logits> rowByRow(const std::string &model)
{
    const auto runner = makeRunner(model);
    std::vector<Logits> rows{prefill(*runner, prompt(1))};
    feed(*runner, kTokens[1]);
    // A fed token waits for the next one, so the logits after token n + 1 belong to row n.
    for (int next = 2; next <= kLength; ++next)
    {
        feed(*runner, next < kLength ? kTokens[next] : 0);
        rows.push_back(lastRow(*runner));
    }
    return rows;
}

void expectSameBytes(const Logits &actual, const Logits &expected, const std::string &what)
{
    ASSERT_EQ(std::memcmp(actual.data(), expected.data(), kVocab * sizeof(float)), 0) << what;
}

/** @brief Prefill @p length tokens, then feed the remaining test tokens one by one, and compare every row. */
void expectRowsOf(IOrchestrationRunner &runner, int length, const std::vector<Logits> &expected, const std::string &what)
{
    expectSameBytes(prefill(runner, prompt(length)), expected[length - 1], what + ", prompt " + std::to_string(length));
    for (int next = length; next < kLength; ++next)
    {
        feed(runner, kTokens[next]);
        if (next > length)
            expectSameBytes(lastRow(runner), expected[next - 1], what + ", prompt " + std::to_string(length) + ", decoded row " + std::to_string(next - 1));
    }
}
} // namespace

TEST(DeepSeekV41Engine, MatchesTheReferenceDecoder)
{
    const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL);
    float worst = 0;
    for (int length = 1; length <= kChecked; ++length)
    {
        const auto logits = prefill(*runner, prompt(length));
        for (int v = 0; v < kVocab; ++v)
        {
            ASSERT_TRUE(std::isfinite(logits[v])) << "prompt " << length;
            worst = std::max(worst, std::abs(logits[v] - kLogits[(length - 1) * kVocab + v]));
        }
    }
    RecordProperty("worst", std::to_string(worst));
    EXPECT_LT(worst, 2e-4f);
}

/** @brief The table that the plan admitted is the one the graph reads, in RAM or mapped, with the same values. */
TEST(DeepSeekV41Engine, EngramTableLivesWhereItWasAdmitted)
{
    const auto run = [](ImmutableRowStoragePreference requested, ImmutableRowStorage expected) {
        const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL, [&](auto &config) { config.ngram_table_policy.storage = requested; });
        const auto *context = runner->modelContextForDiagnostics();
        if (!context || !context->hostImmutableRowProvider()) throw std::runtime_error("the engine holds no Engram table");
        EXPECT_EQ(context->hostImmutableRowProvider()->wholeStorage(), expected);
        return prefill(*runner, prompt(9));
    };
    EXPECT_EQ(run(ImmutableRowStoragePreference::Automatic, ImmutableRowStorage::RAM),
              run(ImmutableRowStoragePreference::MemoryMapped, ImmutableRowStorage::MemoryMapped));
}

/** @brief A separate drafter is refused with the reason, for any file and also while MTP is off. */
/** @brief A card reads BF16 weights from the mapped file. A CPU gets a copy with the same words, because it keeps them. */
TEST(DeepSeekV41Engine, CardsReadBF16WeightsFromTheMappedFile)
{
    const MPIContext alone(0, 1, MPI_COMM_NULL);
    TensorFactory factory(alone);
    ModelLoader loader(&factory);
    ASSERT_TRUE(loader.loadModel(DEEPSEEK41_TINY_MODEL_BF16));
    const std::string name = "blk.0.attn_output_a.weight";
    const auto shape = loader.getTensorShape(name).value();
    const auto compare = [&](const std::shared_ptr<TensorBase> &card, const std::shared_ptr<TensorBase> &cpu) {
        ASSERT_TRUE(card && cpu);
        ASSERT_EQ(card->native_type(), TensorType::BF16);
        EXPECT_TRUE(card->is_mmap_data());
        EXPECT_FALSE(cpu->is_mmap_data());
        ASSERT_EQ(card->shape(), cpu->shape());
        ASSERT_EQ(card->size_bytes(), cpu->size_bytes());
        EXPECT_EQ(std::memcmp(card->raw_data(), cpu->raw_data(), cpu->size_bytes()), 0);
        std::vector<float> a(card->shape()[0] * card->shape()[1]), b(a.size());
        card->to_fp32(a.data());
        cpu->to_fp32(b.data());
        EXPECT_EQ(a, b);
        EXPECT_THROW((void)dynamic_cast<BF16Tensor &>(*card).mutable_bf16_data(), std::logic_error);
        card->release_host_weight_data();
        EXPECT_EQ(card->raw_data(), nullptr);
        EXPECT_FALSE(card->is_mmap_data());
    };
    compare(loader.loadTensor(name, DeviceId::cuda(0)), loader.loadTensor(name, DeviceId::cpu()));
    compare(loader.loadTensorRowSlice(name, shape[0] / 2, shape[0], DeviceId::cuda(1)), loader.loadTensorRowSlice(name, shape[0] / 2, shape[0], DeviceId::cpu()));
}

TEST(DeepSeekV41Engine, RefusesASeparateDrafter)
{
    for (const auto policy : {MTPActivationPolicy::Disabled, MTPActivationPolicy::Automatic})
        try
        {
            (void)makeRunner(DEEPSEEK41_TINY_MODEL, [&](auto &config) {
                config.shared_predictor.emplace(DEEPSEEK41_TINY_MODEL_BF16);
                config.mtp_activation_policy = policy;
            });
            ADD_FAILURE() << "accepted";
        }
        catch (const std::runtime_error &error)
        {
            EXPECT_NE(std::string(error.what()).find("drafters are not implemented; remove --mtp-model"), std::string::npos) << error.what();
        }
}

/** @brief Middle chunks run the attention of the layers up to the last KV source, and nothing that the last logits do not need. */
TEST(DeepSeekV41Engine, MiddleChunksLeaveOutTheRestOfTheModel)
{
    const ChunkRows chunk(8);
    struct CountStages
    {
        CountStages() { mutableDebugEnv().execution.executor_profiling = true; }
        ~CountStages() { mutableDebugEnv().execution.executor_profiling = false; }
    } count;
    const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL);
    runner->resetExecutorStats();
    (void)prefill(*runner, prompt(32));
    const auto *stats = runner->executorStats();
    ASSERT_NE(stats, nullptr);
    const auto ran = [&](const char *stage) { const auto found = stats->stage_type_counts.find(stage); return found == stats->stage_type_counts.end() ? std::size_t{0} : found->second; };
    // Window 4, last KV source 4: layers 5 to 7 read the last 10, 7 and 4 prompt rows, so the second to last chunk runs
    // only layer 5 behind the source, and only its attention half: layer 6 starts one row later.
    EXPECT_EQ(ran("DEEPSEEK_V41_PRE_ATTENTION"), 5u + 5u + 6u + 8u);
    // The FFN of the last source has rows to compute only when layer 5 reads some.
    EXPECT_EQ(ran("DEEPSEEK_V41_ENTER_FFN"), 4u + 4u + 5u + 8u);
    EXPECT_EQ(ran("DEEPSEEK_V41_WRITE_FFN"), 4u + 4u + 5u + 8u);
    EXPECT_EQ(ran("DEEPSEEK_V41_HEAD_READ"), 1u);
    EXPECT_EQ(ran("LM_HEAD"), 1u);
}

/** @brief The arena holds one chunk, so the switches of GPU graph capture must not decide whether a CPU prompt is cut. */
TEST(DeepSeekV41Engine, PromptsAreCutWithoutGPUGraphs)
{
    struct Switches
    {
        ~Switches() { mutableDebugEnv().execution.gpu_graphs = graphs; mutableDebugEnv().execution.prefill_graph_buckets = buckets; }
        const bool graphs = debugEnv().execution.gpu_graphs, buckets = debugEnv().execution.prefill_graph_buckets;
    } restore;
    const ChunkRows chunk(8);
    const auto expected = prefill(*makeRunner(DEEPSEEK41_TINY_MODEL), prompt(30));
    for (const auto &[graphs, buckets] : {std::pair{false, true}, {true, false}, {false, false}})
    {
        mutableDebugEnv().execution.gpu_graphs = graphs;
        mutableDebugEnv().execution.prefill_graph_buckets = buckets;
        const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL);
        expectSameBytes(prefill(*runner, prompt(30)), expected, std::string("graphs ") + (graphs ? "on" : "off") + ", buckets " + (buckets ? "on" : "off"));
    }
}

/** @brief Logits of every position need every row in every layer. They exist for a prompt of one chunk; a longer one is refused. */
TEST(DeepSeekV41Engine, AllPositionLogitsWithinOneChunk)
{
    constexpr int kChunk = 32;
    const auto expected = rowByRow(DEEPSEEK41_TINY_MODEL);
    const ChunkRows chunk(kChunk);
    const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL);
    auto &inference = OrchestrationRunnerResolvedAdmissionTestAccess::inference(*runner);
    const auto run = [&](int length) {
        runner->clearCache(); // This also ends the mode.
        return inference.setComputeAllPositionLogits(true) && runner->prefill(prompt(length));
    };
    for (const int length : {kChunk, 9, 1})
    {
        ASSERT_TRUE(run(length)) << runner->lastError();
        const float *logits = inference.getAllPositionLogits();
        ASSERT_NE(logits, nullptr);
        for (int row = 0; row < length; ++row)
            expectSameBytes({logits + row * kVocab, logits + (row + 1) * kVocab}, expected[row], "prompt " + std::to_string(length) + ", row " + std::to_string(row));
    }
    EXPECT_FALSE(run(kChunk + 1));
    EXPECT_NE(runner->lastError().find("does not support prefill chunk scheduling"), std::string::npos) << runner->lastError();
    expectRowsOf(*runner, kChunk + 1, expected, "after all-position logits");
}

/** @brief A conversation that is continued from its slot gives the bytes of a full read, wherever the prompt before it ended. */
TEST(DeepSeekV41Engine, ContinuedConversationsGiveTheBytesOfAFullRead)
{
    const ChunkRows chunk(8);
    const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL_BF16, [](auto &config) {
        config.prefix_cache.enabled = true;
        config.prefix_cache.slots = 4;
    });
    DeepSeekV41Conversations conversations(*runner, [&] { return lastRow(*runner); }, prompt(kLength), kVocab);
    conversations.continueEvery({1, 2, 3, 4, 7, 8, 9, 16, 21}, {1, 2, 3, 4, 7, 8, 9, 10, 11, 17, 30}, 3);
    conversations.expectOnlyWholePrompts(13, 6);
    conversations.expectConversationsToShare(4, 9, 6);
    conversations.expectAnyOrderToGiveTheSameBytes({1, 5, 8, 9, 14, 22, 31, 44}, 3, 60, 1);
    for (const int shared : {7, 8, 13}) conversations.expectConversationsToShareTheirBeginning(shared, 11);
    std::cout << conversations.compared << " requests compared" << std::endl;
    // The saved conversations outlive a request that fails.
    conversations.forget();
    (void)conversations.ask(prompt(9), 1);
    runner->clearCache();
    EXPECT_FALSE(runner->prefill(std::vector<std::int32_t>(kContext + 1, 1)));
    (void)conversations.ask(prompt(20), 0);
    EXPECT_EQ(conversations.reused(), 9);
}

/** @brief The prompt runs its experts as prefill. No expert work counts as MTP, which the model refuses. */
TEST(DeepSeekV41Engine, CountsPromptRowsAsPrefill)
{
    struct Collect
    {
        Collect() { ::setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1); PerfStatsCollector::reset(); }
        ~Collect() { ::unsetenv("LLAMINAR_PERF_STATS_SUMMARY"); PerfStatsCollector::reset(); }
    } collect;
    const ChunkRows chunk(8);
    const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL_Q8_0);
    (void)prefill(*runner, prompt(32));
    for (int next = 32; next < 36; ++next) feed(*runner, kTokens[next]);
    double routed = 0, shared = 0;
    for (const auto &record : PerfStatsCollector::snapshot({}))
    {
        EXPECT_FALSE(record.domain == "mtp" && record.name.starts_with("moe_")) << record.name;
        if (record.domain != "prefill") continue;
        EXPECT_EQ(record.phase, "prefill") << record.name;
        if (record.name == "moe_routed_grouped_decode_equivalent_prefill_rows") routed += record.value;
        if (record.name == "moe_shared_grouped_decode_equivalent_prefill_rows") shared += record.value;
    }
    // Four layers compute all 32 rows, the last KV source 10, the layers behind it 7 and 4. The last layer computes one row,
    // which runs like a decoded one and has no grouped counter.
    EXPECT_EQ(routed, 4 * 32 + 10 + 7 + 4);
    EXPECT_EQ(shared, routed);
}

/**
 * @brief Chunk split, decode, request order and thread count change no byte, in every encoding.
 * @details Stored state is rounded coarsely, so one differing bit upstream can move an entry by a whole step.
 */
class DeepSeekV41EngineBytes : public ::testing::TestWithParam<const char *>
{
};

TEST_P(DeepSeekV41EngineBytes, BoundedChunksAndDecodeGiveTheRowsOfAFullRecompute)
{
    const auto expected = rowByRow(GetParam());
    for (const int rows : {1, 2, 3, 7, 32, kContext})
    {
        const ChunkRows chunk(rows);
        const auto runner = makeRunner(GetParam());
        // Long requests first: a later short one must not see their state.
        for (const int length : {kLength, 45, 30, 14, 13, 10, 3, 1})
        {
            expectRowsOf(*runner, length, expected, "chunks of " + std::to_string(rows));
            if (HasFatalFailure()) return;
        }
    }
}

TEST_P(DeepSeekV41EngineBytes, ThreadCountDoesNotMatter)
{
    const auto expected = rowByRow(GetParam());
    const int before = omp_get_max_threads();
    for (const int threads : {1, 3, 8})
    {
        omp_set_num_threads(threads);
        const ChunkRows chunk(32);
        const auto runner = makeRunner(GetParam());
        expectRowsOf(*runner, 45, expected, std::to_string(threads) + " threads");
    }
    omp_set_num_threads(before);
}

std::string encodingName(const ::testing::TestParamInfo<const char *> &info)
{
    constexpr std::array names{"FP32", "BF16_MXFP4", "Q8_0_MXFP4"};
    return names[info.index];
}
INSTANTIATE_TEST_SUITE_P(Encodings, DeepSeekV41EngineBytes,
                         ::testing::Values(DEEPSEEK41_TINY_MODEL, DEEPSEEK41_TINY_MODEL_BF16, DEEPSEEK41_TINY_MODEL_Q8_0), encodingName);
