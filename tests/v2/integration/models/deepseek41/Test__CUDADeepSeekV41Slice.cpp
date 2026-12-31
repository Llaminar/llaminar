/**
 * @file Test__CUDADeepSeekV41Slice.cpp
 * @brief Leading layers of the released DeepSeek-V4.1 weights on one card: prompts in chunks, then decode.
 *
 * Needs a slice of scripts/deepseek41/slice_gguf_layers.py and its histories, named by DEEPSEEK41_SLICE and DEEPSEEK41_HISTORIES, and
 * a directory for the results in DEEPSEEK41_OUTPUT; without them the tests are skipped. DEEPSEEK41_CHUNK is the largest chunk, 512 by
 * default. PrefillsAndDecodes writes, per case:
 *   rows/<case>.f32  logits of the last prompt row and of the decoded rows, in the form that scripts/deepseek41/frozen_history_panel.py scores,
 *   <case>.trace     every stage value of the last prompt chunk (side 0) and of every decoded row (sides 1, 2, ...).
 */
#include "DeepSeekV41EngineTrace.h"

#include "backends/BackendManager.h"
#include "utils/DebugEnv.h"
#include "utils/PrefillGraphBucketDefaults.h"
#include "utils/TestOrchestrationHelper.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <set>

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

std::unique_ptr<IOrchestrationRunner> makeRunner(const std::string &model, int context, std::vector<int> buckets)
{
    if (!hasCPUBackend()) initCPUBackend(0);
    auto config = TestOrchestrationHelper::buildSimpleConfig(model, DeviceId::cuda(0), context);
    config.prefix_cache.enabled = false;
    config.ngram_table_policy.storage = ImmutableRowStoragePreference::MemoryMapped;
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = std::move(buckets);
    auto runner = TestOrchestrationHelper::create(config);
    if (!runner || !runner->initialize()) throw std::runtime_error(runner ? runner->lastError() : "no runner");
    return runner;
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

/** @brief Wall time without any observer: prompts by length, and decode steps behind them. */
TEST(CUDADeepSeekV41Slice, DISABLED_Timing)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    const auto runner = makeRunner(work.model, 8704, prefillGraphBucketSizes(work.chunk));
    const auto now = [] { return std::chrono::steady_clock::now(); };
    const auto milliseconds = [](auto from, auto to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
    prefill(*runner, work.longPrompt(300));
    (void)logitsOf(*runner, work.vocab);
    const auto decoded = work.longPrompt(200);
    for (const std::size_t rows : {16u, 300u, 1399u, 1600u, 8000u})
    {
        const auto tokens = work.longPrompt(rows);
        std::vector<double> times;
        for (int repeat = 0; repeat < 7; ++repeat)
        {
            runner->clearCache();
            const auto start = now();
            if (!runner->prefill(tokens)) throw std::runtime_error(runner->lastError());
            (void)logitsOf(*runner, work.vocab);
            times.push_back(milliseconds(start, now()));
        }
        std::ranges::sort(times);
        std::vector<double> steps;
        for (int n = 0; n < 200; ++n)
        {
            const auto start = now();
            feed(*runner, decoded[static_cast<std::size_t>(n)]);
            (void)logitsOf(*runner, work.vocab);
            steps.push_back(milliseconds(start, now()));
        }
        std::ranges::sort(steps);
        std::cout << "chunk " << work.chunk << ", prompt " << rows << ": median " << times[3] << " ms (" << times.front() << " to " << times.back() << "), " << static_cast<double>(rows) / times[3] * 1000
                  << " tokens/s; decode behind it: median " << steps[100] << " ms, 10% " << steps[20] << ", 90% " << steps[180] << std::endl;
    }
}
