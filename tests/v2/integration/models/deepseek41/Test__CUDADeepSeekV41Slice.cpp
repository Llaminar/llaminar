/**
 * @file Test__CUDADeepSeekV41Slice.cpp
 * @brief Leading layers of the released DeepSeek-V4.1 weights on one card: prompts in chunks, then decode.
 *
 * Needs a slice of scripts/deepseek41/slice_gguf_layers.py and its histories, named by DEEPSEEK41_SLICE and DEEPSEEK41_HISTORIES, and
 * a directory for the results in DEEPSEEK41_OUTPUT; without them the tests are skipped. DEEPSEEK41_CHUNK is the largest chunk, 512 by
 * default. DEEPSEEK41_PLACEMENT holds command line arguments of another placement, for example "--expert-tier cards=cuda:0,cuda:1;priority=0
 * --moe-residency-maintenance off"; DEEPSEEK41_CARD_EXPERTS gives each layer its own number of experts on the cards. PrefillsAndDecodes writes, per case:
 *   rows/<case>.f32  logits of the last prompt row and of the decoded rows, in the form that scripts/deepseek41/frozen_history_panel.py scores,
 *   <case>.trace     every stage value of the last prompt chunk (side 0) and of every decoded row (sides 1, 2, ...).
 */
#include "DeepSeekV41Conversations.h"
#include "DeepSeekV41EngineTrace.h"

#include "backends/BackendManager.h"
#include "backends/HostMemoryCapacity.h"
#include "config/OrchestrationConfigParser.h"
#include "kernels/common/FloatingPointVerifierLaunch.h"
#include "loaders/ModelLoader.h"
#include "tensors/TensorFactory.h"
#include "utils/DebugEnv.h"
#include "utils/MPIContext.h"
#include "utils/PrefillGraphBucketDefaults.h"
#include "utils/NUMATopology.h"
#include "utils/TestOrchestrationHelper.h"

#include <gtest/gtest.h>
#include <mpi.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <fcntl.h>
#include <set>
#include <sstream>
#include <thread>
#include <unistd.h>

using namespace llaminar2;
using namespace llaminar2::test;
using Access = OrchestrationRunnerResolvedAdmissionTestAccess;

namespace
{
struct Case
{
    std::string id;
    std::vector<std::int32_t> prompt, continuation;
    int decoded = 0;
};

/** @brief The runner of the placement, without a prefix cache unless the placement names --prefix-cache. */
std::unique_ptr<IOrchestrationRunner> makeRunner(const std::string &model, int context, std::vector<int> buckets)
{
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    std::vector<std::string> arguments{"llaminar2", "-m", model, "-c", std::to_string(context), "--no-prefix-cache"};
    const char *const placement = std::getenv("DEEPSEEK41_PLACEMENT");
    if (!placement || std::string_view(placement).find("--ngram-storage") == std::string_view::npos) arguments.insert(arguments.end(), {"--ngram-storage", "mmap"});
    std::istringstream words(placement ? placement : "--device cuda:0");
    for (std::string word; words >> word;) arguments.push_back(word);
    std::vector<char *> argv;
    for (auto &argument : arguments) argv.push_back(argument.data());
    auto config = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
    if (const char *const quotas = std::getenv("DEEPSEEK41_CARD_EXPERTS"))
    {
        // Runs of layers such as "300*20 150*20": experts of each layer on the cards, the others on the CPUs.
        auto &tiers = config.moe_routed_expert_plan->routed_tiers;
        std::istringstream runs(quotas);
        for (std::string run; runs >> run;)
            for (int n = std::stoi(run.substr(run.find('*') + 1)); n > 0; --n)
            {
                tiers[0].resolved_live_experts_per_layer.push_back(std::stoi(run));
                tiers[1].resolved_live_experts_per_layer.push_back(deepseek41::ReleaseGeometry::experts - std::stoi(run));
            }
    }
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = std::move(buckets);
    auto runner = TestOrchestrationHelper::create(config);
    if (!runner || !runner->initialize()) throw std::runtime_error(runner ? runner->lastError() : "no runner");
    runner->setSkipLogitsGatherDecode(false);
    runner->setSkipLogitsGatherPrefill(false);
    return runner;
}
/** @return Whether this rank only served the CPU experts of its node, until the first rank ended the requests. */
bool servedOtherRank(IOrchestrationRunner &runner)
{
    int ranks = 1, rank = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (ranks == 1) return false;
    runner.setMPICoordinatedMode(true);
    if (rank == runner.coordinatedRootRank()) return false;
    runner.runMPIWorkerLoop();
    return true;
}
void prefill(IOrchestrationRunner &runner, const std::vector<std::int32_t> &tokens)
{
    runner.clearCache();
    if (!runner.prefill(tokens)) throw std::runtime_error(runner.lastError());
}
/** @brief Give the next token. It waits for the one after it, so the logits then belong to the token before. */
void feed(IOrchestrationRunner &runner, std::int32_t token)
{
    if (const auto result = runner.forceDecodeToken(token); !result.error.empty()) throw std::runtime_error(result.error);
}
/** @brief Logits of the last computed row; this waits for the card. */
std::vector<float> logitsOf(IOrchestrationRunner &runner, int vocab)
{
    const float *out = Access::inference(runner).logits();
    if (!out) throw std::runtime_error("no logits");
    return {out, out + vocab};
}
void append(std::ofstream &out, const std::vector<float> &values) { out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * 4)); }
/** @brief Values as "side key rows columns\\n" and raw FP32 words. */
void write(std::ofstream &out, int side, const DeepSeekV41LaunchTrace &trace)
{
    for (const auto &key : trace.order)
    {
        const auto &v = trace.of(key, side == 0);
        out << side << " " << key << " " << v.rows << " " << v.columns << "\n";
        append(out, v.host);
    }
}

/** @brief The named workload; empty when nothing was named. */
struct Workload
{
    std::string model;
    std::filesystem::path directory;
    int vocab = 0, layers = 10, chunk = 512;
    std::vector<Case> cases;
    Workload()
    {
        const char *file = std::getenv("DEEPSEEK41_SLICE"), *histories = std::getenv("DEEPSEEK41_HISTORIES"), *output = std::getenv("DEEPSEEK41_OUTPUT"),
                   *rows = std::getenv("DEEPSEEK41_CHUNK");
        if (!file || !histories || !output) return;
        model = file;
        directory = output;
        if (rows) chunk = std::atoi(rows);
        std::filesystem::create_directories(directory / "rows");
        nlohmann::json workload;
        std::ifstream(histories) >> workload;
        vocab = workload.at("vocabulary");
        for (const auto &c : workload.at("cases"))
            cases.push_back({.id = c.at("id"), .prompt = c.at("prompt_ids"), .continuation = c.at("continuation_ids"), .decoded = c.at("decode_rows")});
    }
    /** @brief A prompt of @p rows tokens, made of the longest case. */
    std::vector<std::int32_t> longPrompt(std::size_t rows) const
    {
        const auto &longest = std::ranges::max_element(cases, {}, [](const Case &c) { return c.prompt.size(); })->prompt;
        std::vector<std::int32_t> tokens;
        while (tokens.size() < rows) tokens.insert(tokens.end(), longest.begin(), longest.begin() + static_cast<std::ptrdiff_t>(std::min(longest.size(), rows - tokens.size())));
        return tokens;
    }
};
/** @brief Logits behind the prompt and behind every decoded token of a case. */
std::vector<float> rowsOf(IOrchestrationRunner &runner, const Case &c, int vocab)
{
    prefill(runner, c.prompt);
    auto all = logitsOf(runner, vocab);
    feed(runner, c.continuation[0]);
    for (int n = 1; n <= c.decoded; ++n)
    {
        feed(runner, c.continuation[static_cast<std::size_t>(n)]);
        const auto row = logitsOf(runner, vocab);
        all.insert(all.end(), row.begin(), row.end());
    }
    return all;
}
} // namespace

TEST(CUDADeepSeekV41Slice, PrefillsAndDecodes)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    // The observer adds copies to the graphs that it sees being captured.
    DeepSeekV41LaunchTrace trace(work.layers);
    // One graph size, so that the trace of the last chunk is not beside older values of a larger graph.
    const auto runner = makeRunner(work.model, 2048, {work.chunk});
    std::map<std::string, std::vector<float>> first;
    for (const auto &c : work.cases)
    {
        prefill(*runner, c.prompt);
        (void)logitsOf(*runner, work.vocab);
        trace.download();
        std::ofstream stages(work.directory / (c.id + ".trace"), std::ios::binary);
        write(stages, 0, trace);
        feed(*runner, c.continuation[0]);
        for (int row = 1; row <= c.decoded; ++row)
        {
            feed(*runner, c.continuation[static_cast<std::size_t>(row)]);
            (void)logitsOf(*runner, work.vocab);
            trace.download();
            write(stages, row, trace);
        }
        first[c.id] = rowsOf(*runner, c, work.vocab);
        ASSERT_TRUE(std::ranges::all_of(first[c.id], [](float v) { return std::isfinite(v); })) << c.id;
        std::ofstream out(work.directory / "rows" / (c.id + ".f32"), std::ios::binary);
        append(out, first[c.id]);
        std::cout << c.id << ": " << c.prompt.size() << " prompt rows, " << c.decoded << " decoded rows" << std::endl;
    }
    // The same requests again, in another order.
    for (auto c = work.cases.rbegin(); c != work.cases.rend(); ++c) EXPECT_EQ(rowsOf(*runner, *c, work.vocab), first[c->id]) << c->id << " differs when it is repeated";
}

/** @brief Another chunk size gives the bytes that PrefillsAndDecodes wrote. */
TEST(CUDADeepSeekV41Slice, OtherChunksGiveTheSameBytes)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    const auto runner = makeRunner(work.model, 2048, prefillGraphBucketSizes(work.chunk));
    for (const auto &c : work.cases)
    {
        const auto rows = rowsOf(*runner, c, work.vocab);
        std::vector<float> expected(rows.size());
        std::ifstream in(work.directory / "rows" / (c.id + ".f32"), std::ios::binary);
        in.read(reinterpret_cast<char *>(expected.data()), static_cast<std::streamsize>(expected.size() * 4));
        ASSERT_TRUE(in) << "PrefillsAndDecodes has not run";
        EXPECT_EQ(std::memcmp(rows.data(), expected.data(), rows.size() * 4), 0) << c.id << " with chunks of " << work.chunk;
    }
}

/**
 * @brief Every way to a prompt row gives its bytes: alone, as the end of a bounded prefill, and behind an earlier prompt.
 * @details Chunks of a single token are the full recompute, because every layer then computes every row. The tiny model proves the same for the
 * grids, but its vocabulary is too small for the tensor-core head of the released one.
 */
TEST(CUDADeepSeekV41Slice, EveryWayToARowGivesItsBytes)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    constexpr int kRows = 700;
    const auto tokens = work.longPrompt(kRows);
    const auto runner = makeRunner(work.model, 2048, prefillGraphBucketSizes(work.chunk));
    const auto head = [&](int length) { return std::vector<std::int32_t>(tokens.begin(), tokens.begin() + length); };
    std::vector<std::vector<float>> expected;
    prefill(*runner, head(1));
    expected.push_back(logitsOf(*runner, work.vocab));
    for (int row = 1; row < kRows; ++row)
    {
        Access::rows(*runner, tokens.data() + row, 1);
        expected.push_back(logitsOf(*runner, work.vocab));
    }
    std::size_t compared = 0;
    const auto same = [&](const float *actual, int row, const std::string &what) {
        ++compared;
        EXPECT_EQ(std::memcmp(actual, expected[static_cast<std::size_t>(row)].data(), static_cast<std::size_t>(work.vocab) * sizeof(float)), 0) << what << ", row " << row << " differs";
    };
    // Long prompts first, and some twice: a later one must not see the state of an earlier one. Layer 9 computes at most 128 rows.
    for (const int length : {kRows, 513, 512, 511, 300, 257, 129, 128, 127, 33, 2, 1, kRows, 300, 1})
    {
        prefill(*runner, head(length));
        same(logitsOf(*runner, work.vocab).data(), length - 1, "a prompt of " + std::to_string(length));
    }
    for (const int first : {1, 127, 300})
    {
        prefill(*runner, head(first));
        Access::rows(*runner, tokens.data() + first, kRows - first);
        same(logitsOf(*runner, work.vocab).data(), kRows - 1, "a prompt behind " + std::to_string(first) + " rows");
    }
    std::cout << compared << " rows compared" << std::endl;
}

/**
 * @brief A prompt that continues a saved conversation has the bytes of the same prompt read from the start, as have the rows decoded behind it.
 * @details The numbers of new rows lie around the window of 128 rows and around the 2,414 rows that layer 21 of the complete model reads.
 */
TEST(CUDADeepSeekV41Slice, SavedConversationsGiveTheBytesOfAFullRead)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    const char *const placement = std::getenv("DEEPSEEK41_PLACEMENT");
    if (!placement || std::string_view(placement).find("--prefix-cache ") == std::string_view::npos) GTEST_SKIP() << "the placement has no --prefix-cache";
    const auto runner = makeRunner(work.model, 8704, prefillGraphBucketSizes(work.chunk));
    if (servedOtherRank(*runner)) return;
    DeepSeekV41Conversations conversations(*runner, [&] { return DeviceGraphOrchestratorModelStateTestAccess::cardLogits(*runner, work.vocab); }, work.longPrompt(5600), work.vocab);
    conversations.continueEvery({1, 100, 127, 128, 2047, 2048, 2049, 3001}, {1, 127, 128, 129, 2413, 2414}, 5);
    conversations.expectOnlyWholePrompts(301, 130);
    conversations.expectConversationsToShare(runner->executionPlan().runtime.prefix_cache.slots.value(), 500, 129);
    conversations.expectAnyOrderToGiveTheSameBytes({64, 127, 301, 700, 2048, 2600}, 4, 80, 1);
    for (const int shared : {127, 2049, 2501}) conversations.expectConversationsToShareTheirBeginning(shared, 130);
    std::cout << conversations.compared << " requests compared" << std::endl;
    runner->shutdownMPIWorkers();
}

/**
 * @brief A row has the same logits alone and beside others in one call of the vocabulary head, and they are those of the engine.
 * @details A request never gives the head several rows on a card, so this calls the tensor-core head of the released vocabulary itself.
 */
TEST(CUDADeepSeekV41Slice, HeadGivesARowItsBytesBesideOthers)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    constexpr int kRows = 40;
    const int width = deepseek41::ReleaseGeometry::hidden;
    const auto rowBytes = static_cast<std::size_t>(work.vocab) * sizeof(float);
    std::vector<float> inputs;
    std::vector<std::vector<float>> expected;
    {
        DeepSeekV41LaunchTrace trace(work.layers);
        const auto runner = makeRunner(work.model, 2048, {64});
        const auto tokens = work.longPrompt(kRows + 4);
        prefill(*runner, {tokens.begin(), tokens.begin() + 2});
        feed(*runner, tokens[2]);
        for (int row = 0; row < kRows; ++row)
        {
            feed(*runner, tokens[static_cast<std::size_t>(row) + 3]);
            expected.push_back(logitsOf(*runner, work.vocab));
            const auto &input = trace.of("deepseek41_head_grid/head_input", false);
            ASSERT_EQ(input.host.size(), static_cast<std::size_t>(width));
            inputs.resize(inputs.size() + static_cast<std::size_t>(width));
            ASSERT_EQ(cudaMemcpy(inputs.data() + inputs.size() - width, input.device, static_cast<std::size_t>(width) * sizeof(float), cudaMemcpyDeviceToHost), cudaSuccess);
        }
    }
    const MPIContext mpi(0, 1, MPI_COMM_NULL);
    TensorFactory factory(mpi);
    ModelLoader loader(&factory);
    ASSERT_TRUE(loader.loadModel(work.model));
    const auto weight = loader.loadTensor("output.weight");
    ASSERT_TRUE(weight && weight->native_type() == TensorType::BF16);
    ASSERT_EQ(weight->size_bytes(), static_cast<std::size_t>(work.vocab) * static_cast<std::size_t>(width) * 2);
    struct Device
    {
        void *data = nullptr;
        explicit Device(std::size_t bytes) { if (cudaMalloc(&data, bytes) != cudaSuccess) throw std::runtime_error("no memory on the card"); }
        ~Device() { cudaFree(data); }
    } weights(weight->size_bytes()), rows(inputs.size() * sizeof(float)), out(kRows * rowBytes);
    ASSERT_EQ(cudaMemcpy(weights.data, weight->raw_data(), weight->size_bytes(), cudaMemcpyHostToDevice), cudaSuccess);
    ASSERT_EQ(cudaMemcpy(rows.data, inputs.data(), inputs.size() * sizeof(float), cudaMemcpyHostToDevice), cudaSuccess);
    cudaStream_t stream;
    ASSERT_EQ(cudaStreamCreate(&stream), cudaSuccess);
    std::vector<float> logits(static_cast<std::size_t>(work.vocab));
    for (const int together : {1, 2, 7, 8, 31, 32, 33, kRows})
        for (int first = 0; first + together <= kRows; first += together)
        {
            ASSERT_TRUE(cudaFp32xBf16_exact_3limb_tc_lmhead(static_cast<const float *>(rows.data) + static_cast<std::ptrdiff_t>(first) * width, weights.data, static_cast<float *>(out.data),
                                                            together, work.vocab, width, 0, stream));
            ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
            for (int row = 0; row < together; ++row)
            {
                ASSERT_EQ(cudaMemcpy(logits.data(), static_cast<const float *>(out.data) + static_cast<std::ptrdiff_t>(row) * work.vocab, rowBytes, cudaMemcpyDeviceToHost), cudaSuccess);
                ASSERT_EQ(std::memcmp(logits.data(), expected[static_cast<std::size_t>(first + row)].data(), rowBytes), 0) << together << " rows in one call, row " << first + row;
            }
        }
    ASSERT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

/** @brief The ordinary generation loop: greedy output follows the logits, and a seed fixes a sampled output. */
TEST(CUDADeepSeekV41Slice, GeneratesWithSampling)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    const auto runner = makeRunner(work.model, 2048, prefillGraphBucketSizes(work.chunk));
    runner->setStopTokens({});
    for (const auto &c : work.cases)
    {
        const auto generate = [&](float temperature, unsigned seed) {
            runner->clearCache();
            const auto result = runner->generate(c.prompt, 24, SamplingParams{.temperature = temperature, .top_p = temperature > 0 ? 0.95f : 1.0f, .seed = seed});
            if (!result.error.empty()) throw std::runtime_error(result.error);
            return result.tokens;
        };
        const auto greedy = generate(0, 0);
        ASSERT_EQ(greedy.size(), 24u);
        prefill(*runner, c.prompt);
        for (std::size_t n = 0; n < greedy.size(); ++n)
        {
            if (n == 1) feed(*runner, greedy[0]);
            if (n > 0) feed(*runner, greedy[n]);
            const auto row = logitsOf(*runner, work.vocab);
            ASSERT_EQ(std::ranges::max_element(row) - row.begin(), greedy[n]) << c.id << ", token " << n;
        }
        const auto sampled = generate(1, 7);
        EXPECT_EQ(sampled, generate(1, 7)) << c.id;
        std::set<std::vector<std::int32_t>> outputs{sampled};
        for (unsigned seed = 8; seed < 12; ++seed) outputs.insert(generate(1, seed));
        EXPECT_GT(outputs.size(), 1u) << c.id << ": every seed gives the same tokens";
        std::cout << c.id << " sampled:";
        for (const auto token : sampled) std::cout << " " << token;
        std::cout << std::endl;
    }
}

/**
 * @brief The same cases with seeded noise of 1e-7 in the engine: how far two correct runs of it lie apart.
 * @details Every draw multiplies each value of the two norm gains of every layer by 1 + 1e-7 * normal, equally on all cards. Draw 0 is the
 * plain engine. Writes draws/<draw>/<case>.f32; DEEPSEEK41_DRAWS is their number.
 */
TEST(CUDADeepSeekV41Slice, DISABLED_Draws)
{
    const Workload work;
    const char *const count = std::getenv("DEEPSEEK41_DRAWS");
    if (work.cases.empty() || !count) GTEST_SKIP() << "no slice of the released weights or no number of draws was named";
    DeepSeekV41LaunchTrace trace(work.layers, DeepSeekV41LaunchTrace::Keep::Gains);
    const auto runner = makeRunner(work.model, 2048, {work.chunk});
    for (const auto &c : work.cases) (void)rowsOf(*runner, c, work.vocab);
    struct Norm { float *address; std::vector<float> values; unsigned seed; };
    std::vector<Norm> norms;
    for (const auto &[stage, gains] : trace.gains)
    {
        const auto name = stage.substr(stage.find(':') + 1); // Without the card: all of them get the same noise.
        if (name.find("_grid_L") == std::string::npos) continue;
        ASSERT_GE(gains.front().elements, 64u); // The stream read declares its gain first.
        Norm norm{const_cast<float *>(gains.front().address), std::vector<float>(gains.front().elements), static_cast<unsigned>(std::hash<std::string>{}(name))};
        ASSERT_EQ(cudaMemcpy(norm.values.data(), norm.address, norm.values.size() * 4, cudaMemcpyDeviceToHost), cudaSuccess);
        norms.push_back(std::move(norm));
    }
    ASSERT_GE(norms.size(), 2u * static_cast<std::size_t>(work.layers));
    for (int draw = 0; draw < std::atoi(count); ++draw)
    {
        for (const auto &norm : norms)
        {
            std::mt19937 random(norm.seed + static_cast<unsigned>(draw) * 7919u);
            std::normal_distribution<double> noise(0, 1e-7);
            auto values = norm.values;
            if (draw)
                for (auto &v : values) v = static_cast<float>(v * (1 + noise(random)));
            ASSERT_EQ(cudaMemcpy(norm.address, values.data(), values.size() * 4, cudaMemcpyHostToDevice), cudaSuccess);
        }
        const auto directory = work.directory / "draws" / std::to_string(draw);
        std::filesystem::create_directories(directory);
        for (const auto &c : work.cases)
        {
            std::ofstream out(directory / (c.id + ".f32"), std::ios::binary);
            append(out, rowsOf(*runner, c, work.vocab));
        }
    }
}

/** @brief Where the time of a chunk and of a decode step goes: the mean time from the end of one stage to the end of the next, per card. */
TEST(CUDADeepSeekV41Slice, DISABLED_Timeline)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    DeepSeekV41LaunchTrace trace(work.layers, DeepSeekV41LaunchTrace::Keep::Times);
    const auto runner = makeRunner(work.model, 8704, prefillGraphBucketSizes(work.chunk));
    const auto tokens = work.longPrompt(static_cast<std::size_t>(3 * work.chunk));
    const auto report = [&](const char *what, int repeats, int forwards) {
        std::map<std::string, std::pair<double, int>> sums;
        std::map<std::string, std::chrono::steady_clock::time_point> before;
        const std::lock_guard lock(trace.mutex);
        for (const auto &[stage, time] : trace.times)
        {
            const auto colon = stage.find(':');
            const std::string card = colon == std::string::npos ? "card0" : stage.substr(0, colon);
            if (before.contains(card))
            {
                auto &[sum, n] = sums[card + " " + stage.substr(colon == std::string::npos ? 0 : colon + 1)];
                sum += std::chrono::duration<double, std::milli>(time - before[card]).count();
                ++n;
            }
            before[card] = time;
        }
        std::cout << "== " << what << std::endl;
        for (const auto &[stage, sum] : sums) std::cout << stage << ": " << sum.first / (repeats * forwards) << " ms per forward" << std::endl;
        trace.times.clear();
    };
    prefill(*runner, tokens);
    (void)logitsOf(*runner, work.vocab);
    for (int n = 0; n < 3; ++n) feed(*runner, tokens[static_cast<std::size_t>(n)]);
    (void)logitsOf(*runner, work.vocab);
    { const std::lock_guard lock(trace.mutex); trace.times.clear(); }
    for (int repeat = 0; repeat < 3; ++repeat) { prefill(*runner, tokens); (void)logitsOf(*runner, work.vocab); }
    report("prefill, three chunks", 3, 3);
    for (int n = 0; n < 100; ++n) { feed(*runner, tokens[static_cast<std::size_t>(n)]); (void)logitsOf(*runner, work.vocab); }
    report("decode", 100, 1);
}

/** @return Bytes that this process holds and the kernel cannot drop: anonymous pages and shared memory. */
std::size_t heldBytes()
{
    std::ifstream status("/proc/self/status");
    std::size_t sum = 0, kilobytes = 0;
    for (std::string line; std::getline(status, line);)
        if (line.starts_with("RssAnon:") || line.starts_with("RssShmem:")) sum += (std::istringstream(line.substr(line.find(':') + 1)) >> kilobytes, kilobytes * 1024);
    return sum;
}
/** @return Anonymous bytes of this process on NUMA node @p node. */
std::size_t anonymousBytesOn(int node)
{
    std::ifstream maps("/proc/self/numa_maps");
    const std::string key = "N" + std::to_string(node) + "=";
    std::size_t sum = 0;
    for (std::string line; std::getline(maps, line);)
    {
        if (line.find(" anon=") == std::string::npos) continue;
        std::istringstream words(line);
        std::size_t pages = 0, kilobytes = 4;
        for (std::string word; words >> word;)
        {
            if (word.starts_with(key)) pages = std::stoull(word.substr(key.size()));
            if (word.starts_with("kernelpagesize_kB=")) kilobytes = std::stoull(word.substr(18));
        }
        sum += pages * kilobytes * 1024;
    }
    return sum;
}
/** @brief Largest heldBytes() during its life: loading holds copies that are gone when the model is ready. */
struct PeakOfHeldBytes
{
    std::atomic<std::size_t> most{0};
    std::jthread sampler{[this](std::stop_token stop) {
        for (; !stop.stop_requested(); std::this_thread::sleep_for(std::chrono::milliseconds(50))) most = std::max(most.load(), heldBytes());
    }};
};
/** @brief Every rank holds at most the host memory that the plan has for it, while it loads and after the largest chunk and a decode step. */
TEST(CUDADeepSeekV41Slice, HoldsThePlannedHostMemory)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    const auto before = heldBytes();
    PeakOfHeldBytes peak;
    const auto runner = makeRunner(work.model, 8704, prefillGraphBucketSizes(work.chunk));
    const auto memory = Access::memory(*runner);
    ASSERT_TRUE(memory);
    const bool root = !servedOtherRank(*runner);
    if (root)
    {
        prefill(*runner, work.longPrompt(5000));
        feed(*runner, 1);
        (void)logitsOf(*runner, work.vocab);
    }
    // The reader of the n-gram table maps also the parts that other ranks pay for.
    const auto borrowed = Access::borrowedTableBytes(*runner, memory->worldRank());
    const auto own = [&](std::size_t bytes) { return static_cast<std::size_t>(static_cast<std::ptrdiff_t>(bytes - before) - std::max<std::ptrdiff_t>(borrowed, 0)); };
    const auto held = own(heldBytes()), most = own(peak.most);
    const auto *const plan = memory->admission()->plan().find({memory->worldRank(), DeviceId::cpu()});
    ASSERT_NE(plan, nullptr);
    const auto lent = static_cast<std::size_t>(std::max<std::ptrdiff_t>(-borrowed, 0)), planned = plan->totalBytes() - lent;
    std::cout << "rank " << memory->worldRank() << " borrows " << borrowed / 1048576 << " MiB of the table, has " << anonymousBytesOn(0) / 1048576 << " and " << anonymousBytesOn(1) / 1048576
              << " MiB on nodes 0 and 1, planned " << planned / 1048576 << " MiB of host memory and holds " << held / 1048576 << " MiB, at most "
              << most / 1048576 << std::endl;
    std::cout << memory->rankAttestationSummary(false) << std::endl;
    // Code, allocator slack and the runtimes of the driver and of MPI are no part of the plan.
    std::size_t unplanned = kUnplannedHostBytesPerRank;
#ifdef ENABLE_PIPELINE_SNAPSHOTS
    // Such a build also keeps three snapshot buffers per card in host memory. A Release build has none.
    using G = deepseek41::ReleaseGeometry;
    if (root) unplanned += static_cast<std::size_t>(work.chunk) * (G::heads * G::headDim + 2 * 2 * G::hidden) * sizeof(float);
#endif
    EXPECT_LE(most, planned + unplanned);
    if (borrowed > 0) EXPECT_GE(anonymousBytesOn(1), static_cast<std::size_t>(borrowed)) << "the borrowed part is not on the other node";
    if (root) runner->shutdownMPIWorkers();
}

/** @brief Take the times of LLAMINAR_DEEPSEEK41_GRID_RECORDS, and with @p what print them: the sums over a decode step and, by layer, the waits. */
void reportGridRecords(IOrchestrationRunner &runner, const char *what)
{
    using Times = deepseek41::GridTimes;
    static constexpr const char *kPre[]{"streams", "n-gram project", "n-gram write", "read", "project read", "normalize", "project query", "rotate", "score", "select", "logits", "softmax", "values", "finish heads", "output down", "output up", "send"},
        *kPost[]{"write attention", "read", "route", "dispatch", "send to CPUs", "order", "gate up", "down", "collect from CPUs", "send"};
    for (int card = 0; card < 2; ++card)
    {
        const auto records = DeviceGraphOrchestratorModelStateTestAccess::takeGridRecords(runner, card);
        if (!what || records.empty()) continue;
        const auto forwards = static_cast<double>(records[0][Times::kForwards]);
        if (forwards == 0) throw std::runtime_error("no timed decode grid has run");
        const auto sum = [&](int first, int step, int from, int to) {
            std::uint64_t all = 0;
            for (std::size_t g = static_cast<std::size_t>(first); g < records.size(); g += static_cast<std::size_t>(step))
                for (int w = from; w < to; ++w) all += records[g][static_cast<std::size_t>(w)];
            return static_cast<double>(all) / forwards / 1e6;
        };
        const auto layers = static_cast<int>(records.size()) / 2;
        const auto start = static_cast<double>(records[0][Times::kBetween] + records[2][Times::kBetween]) / forwards / 1e6;
        // The head grid is the last even record; its waves are no part of the layers.
        const auto head = sum(2 * layers, 2, Times::kWaves, Times::kWords);
        std::cout << "grid times, " << what << ", card " << card << ", " << forwards << " forwards, ms per forward: pre grids " << sum(0, 2, Times::kWaves, Times::kWords) - head << ", post grids "
                  << sum(1, 2, Times::kWaves, Times::kWords) << ", wait for the other card " << sum(0, 1, Times::kPeer, Times::kHosted) << ", for the CPU of this rank " << sum(1, 2, Times::kHosted, Times::kLanes)
                  << ", then for other ranks " << sum(1, 2, Times::kLanes, Times::kLanesAlone) << " (alone " << sum(1, 2, Times::kLanesAlone, Times::kWaves) << "), between grids " << sum(0, 1, Times::kBetween, Times::kPeer) - start
                  << ", start of the forward and wait for its n-gram rows " << start << ", head grid " << head << std::endl;
        for (const int post : {0, 1})
        {
            std::cout << (post ? "  post waves, us:" : "  pre waves, us:");
            for (int w = 0; w < (post ? static_cast<int>(std::size(kPost)) : static_cast<int>(std::size(kPre))); ++w)
                std::cout << " " << (post ? kPost[w] : kPre[w]) << " " << std::lround(1000 * sum(post, 2, Times::kWaves + w, Times::kWaves + w + 1)) << ",";
            std::cout << std::endl;
        }
        std::cout << "  by layer, us, pre/post/other card/own CPU/other ranks:";
        for (int layer = 0; layer < layers; ++layer)
        {
            const auto &pre = records[static_cast<std::size_t>(2 * layer)], &post = records[static_cast<std::size_t>(2 * layer + 1)];
            const auto us = [&](std::uint64_t ns) { return std::lround(static_cast<double>(ns) / forwards / 1000); };
            const auto waves = [](const auto &r) { return std::accumulate(r.begin() + Times::kWaves, r.end(), std::uint64_t{0}); };
            std::cout << " " << us(waves(pre)) << "/" << us(waves(post)) << "/" << us(pre[Times::kPeer] + pre[Times::kPeerRetired] + post[Times::kPeer] + post[Times::kPeerRetired]) << "/" << us(post[Times::kHosted]) << "/" << us(post[Times::kLanes]);
        }
        std::cout << std::endl;
    }
}

/** @brief Texts by name from DEEPSEEK41_TEXTS; with DEEPSEEK41_TEXT only the named one. */
std::map<std::string, std::vector<std::int32_t>> namedTexts()
{
    std::map<std::string, std::vector<std::int32_t>> texts;
    const char *const file = std::getenv("DEEPSEEK41_TEXTS"), *const only = std::getenv("DEEPSEEK41_TEXT");
    if (!file) return texts;
    nlohmann::json all;
    std::ifstream(file) >> all;
    for (const auto &[name, ids] : all.items())
        if (!only || name == only) texts[name] = ids.get<std::vector<std::int32_t>>();
    return texts;
}
/** @brief Compute a text, three quarters as a prompt and the rest, at most 400 tokens, as decoded ones. */
void computeText(IOrchestrationRunner &runner, const std::vector<std::int32_t> &tokens, int vocab)
{
    const auto split = tokens.begin() + static_cast<std::ptrdiff_t>(tokens.size() - std::min<std::size_t>(tokens.size() / 4, 400));
    prefill(runner, {tokens.begin(), split});
    for (auto token = split; token != tokens.end(); ++token) feed(runner, *token);
    (void)logitsOf(runner, vocab);
}
/** @brief Routes of a text as tools/mk_prior.py reads them. */
nlohmann::json routesAsJson(const DeepSeekV41RouteCounts &counts) { return {{"decode", counts[0]}, {"prefill", counts[1]}}; }

/**
 * @brief The routes that `--moe-residency-maintenance observe` counts are those that the grids chose, for the texts of DEEPSEEK41_TEXTS.
 * @details Writes the chosen routes to routing.json, from the trace and not from the counters, the logits behind every text to texts.f32, and the
 * experts of every card to placement.txt. With --moe-routing-prior-export in DEEPSEEK41_PLACEMENT the runner writes its prior at the end.
 */
TEST(CUDADeepSeekV41Slice, DISABLED_CountsItsRoutes)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    constexpr std::size_t kExperts = deepseek41::ReleaseGeometry::experts;
    DeepSeekV41LaunchTrace trace(work.layers, DeepSeekV41LaunchTrace::Keep::Routes);
    const auto runner = makeRunner(work.model, 8704, prefillGraphBucketSizes(work.chunk));
    if (servedOtherRank(*runner)) return;
    const auto texts = namedTexts();
    ASSERT_FALSE(texts.empty());
    nlohmann::json routing;
    std::ofstream logits(work.directory / "texts.f32", std::ios::binary);
    bool observes = false;
    for (const auto &[name, tokens] : texts)
    {
        // The trace does not know the first content of a buffer, so every text runs twice.
        computeText(*runner, tokens, work.vocab);
        (void)Access::takeRoutes(*runner);
        for (const int card : {0, 1}) (void)trace.takeRoutes(card, kExperts);
        computeText(*runner, tokens, work.vocab);
        append(logits, logitsOf(*runner, work.vocab));
        const auto counted = Access::takeRoutes(*runner), chosen = trace.takeRoutes(0, kExperts);
        observes |= !counted[0].empty();
        if (observes) EXPECT_EQ(counted, chosen) << name;
        std::uint64_t rows = 0;
        for (const auto count : chosen[1][0]) rows += count;
        std::cout << name << ": " << tokens.size() << " tokens, " << rows / 6 << " prompt rows in layer 0, " << (observes ? "counted" : "not counted") << std::endl;
        routing[name] = routesAsJson(chosen);
    }
    std::ofstream(work.directory / "routing.json") << routing;
    if (observes)
    {
        // For the prior of this run: each text once.
        for (const auto &[name, tokens] : texts) computeText(*runner, tokens, work.vocab);
    }
    runner->shutdown();
}
/** @brief Write which experts every card holds, by layer, for a comparison of two priors. */
TEST(CUDADeepSeekV41Slice, DISABLED_WritesItsPlacement)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    DeepSeekV41LaunchTrace trace(work.layers, DeepSeekV41LaunchTrace::Keep::Gains);
    const auto runner = makeRunner(work.model, 2048, prefillGraphBucketSizes(work.chunk));
    if (servedOtherRank(*runner)) return;
    prefill(*runner, work.longPrompt(300));
    std::ofstream logits(work.directory / "placement.f32", std::ios::binary);
    append(logits, logitsOf(*runner, work.vocab));
    std::ofstream out(work.directory / "placement.txt");
    for (int layer = 0; layer < work.layers; ++layer)
        for (const int card : {0, 1})
        {
            out << "layer " << layer << " card " << card << ":";
            for (const int expert : trace.expertsOn(card, layer)) out << " " << expert;
            out << "\n";
        }
    runner->shutdown();
}

/** @brief Wall time without any observer: prompts by length, and decode steps behind them. */
TEST(CUDADeepSeekV41Slice, DISABLED_Timing)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto milliseconds = [](auto from, auto to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
    const char *const longest = std::getenv("DEEPSEEK41_LONGEST_PROMPT");
    const std::size_t limit = longest ? std::stoull(longest) : 8000;
    const char *const wanted = std::getenv("DEEPSEEK41_DECODE_STEPS");
    const int decodes = wanted ? std::stoi(wanted) : 200;
    const auto begun = now();
    const auto runner = makeRunner(work.model, static_cast<int>(limit) + 504 + decodes, prefillGraphBucketSizes(work.chunk));
    std::cout << "ready after " << milliseconds(begun, now()) / 1000 << " s" << std::endl;
    if (servedOtherRank(*runner)) return;
    std::ofstream logits(work.directory / "timing.f32", std::ios::binary); // Of every prompt and of the last token behind it, to compare placements.
    prefill(*runner, work.longPrompt(300));
    (void)logitsOf(*runner, work.vocab);
    const auto decoded = work.longPrompt(static_cast<std::size_t>(decodes));
    const bool records = debugEnv().runtime_debug.deepseek41_grid_records;
    // With DEEPSEEK41_COLD_TABLE, the file of the n-gram table, its rows come from the disk in every measured prompt and decode.
    const char *const table = std::getenv("DEEPSEEK41_COLD_TABLE");
    const auto dropTable = [table] {
        if (!table) return;
        const int fd = ::open(table, O_RDONLY | O_CLOEXEC);
        if (fd < 0 || ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) != 0) throw std::runtime_error("cannot drop the n-gram table from the page cache");
        ::close(fd);
    };
    const auto measure = [&](const std::string &name, const std::vector<std::int32_t> &tokens, int repeats) {
        std::vector<double> times;
        for (int repeat = 0; repeat < repeats; ++repeat)
        {
            if (!runner->purgePrefixCache()) throw std::runtime_error(runner->lastError());
            runner->clearCache();
            dropTable();
            const auto start = now();
            if (!runner->prefill(tokens)) throw std::runtime_error(runner->lastError());
            const auto row = logitsOf(*runner, work.vocab);
            times.push_back(milliseconds(start, now()));
            if (repeat + 1 == repeats) append(logits, row);
        }
        std::ranges::sort(times);
        if (records) reportGridRecords(*runner, nullptr);
        std::vector<double> steps;
        dropTable();
        for (int n = 0; n < decodes; ++n)
        {
            const auto start = now();
            feed(*runner, decoded[static_cast<std::size_t>(n)]);
            const auto row = logitsOf(*runner, work.vocab);
            steps.push_back(milliseconds(start, now()));
            if (n + 1 == decodes) append(logits, row);
        }
        std::ranges::sort(steps);
        if (records) reportGridRecords(*runner, ("decode behind " + name).c_str());
        std::cout << "chunk " << work.chunk << ", prompt " << name << ": median " << times[times.size() / 2] << " ms (" << times.front() << " to " << times.back() << "), "
                  << static_cast<double>(tokens.size()) / times[times.size() / 2] * 1000 << " tokens/s; decode behind it: median " << steps[steps.size() / 2] << " ms, 10% " << steps[steps.size() / 10]
                  << ", 90% " << steps[steps.size() * 9 / 10] << std::endl;
    };
    // With a prefix cache: the next round of a conversation, which reads the answer and 300 more tokens, and a prompt that is saved as a whole.
    const auto measureRounds = [&](std::size_t rows) {
        const auto tokens = work.longPrompt(rows), longer = work.longPrompt(rows + 300);
        const auto ask = [&](const std::vector<std::int32_t> &prompt) {
            runner->clearCache();
            const auto start = now();
            if (!runner->prefill(prompt)) throw std::runtime_error(runner->lastError());
            (void)logitsOf(*runner, work.vocab);
            return milliseconds(start, now());
        };
        std::vector<double> whole, round, full;
        for (int repeat = 0; repeat < 5; ++repeat)
        {
            (void)runner->purgePrefixCache();
            full.push_back(ask(longer));
            (void)runner->purgePrefixCache();
            (void)ask(tokens);
            whole.push_back(ask(tokens));
            round.push_back(ask(longer));
            if (runner->requestRuntimeSummary().prefix_request.matched_tokens != static_cast<int>(rows)) return;
        }
        for (auto *const times : {&whole, &round, &full}) std::ranges::sort(*times);
        std::cout << "chunk " << work.chunk << ", conversation of " << rows << " saved tokens: median " << whole[2] << " ms for the same prompt again, " << round[2] << " ms with 300 more tokens, " << full[2]
                  << " ms for that prompt from the start" << std::endl;
    };
    for (const std::size_t rows : {16u, 300u, 1399u, 1600u, 8000u, 32000u})
    {
        if (rows > limit) continue;
        measure(std::to_string(rows), work.longPrompt(rows), rows > 8000 ? 3 : 7);
        measureRounds(rows);
    }
    // Other texts: one prompt that mixes them, and under `--moe-residency-maintenance observe` the routes of each.
    nlohmann::json routing;
    for (const auto &[name, tokens] : namedTexts())
    {
        if (name.starts_with("varied")) { measure(name, tokens, 7); continue; }
        if (Access::takeRoutes(*runner)[0].empty()) continue;
        computeText(*runner, tokens, work.vocab);
        routing[name] = routesAsJson(Access::takeRoutes(*runner));
    }
    if (!routing.empty()) std::ofstream(work.directory / "routing.json") << routing;
    runner->shutdownMPIWorkers();
}
