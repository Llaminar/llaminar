/**
 * @file Test__CUDADeepSeekV41Slice.cpp
 * @brief Leading layers of the released DeepSeek-V4.1 weights on one card, from prompt states that the CPU engine made.
 *
 * Needs a slice of scripts/deepseek41/slice_gguf_layers.py and its histories, named by DEEPSEEK41_SLICE and DEEPSEEK41_HISTORIES, and
 * a directory for the results in DEEPSEEK41_OUTPUT; without them the tests are skipped. The CPU test leaves its states there, so it
 * needs no card; the card's test reads them. Together they write, per case:
 *   state/<case>.f32  logits of the last prompt row (CPU) and of the rows that the card computed behind the CPU's state,
 *   rows/<case>.f32   the same rows with every prompt row computed on the card,
 *   <case>.trace      every stage value of the first decoded row, CPU and card, both from the CPU's state.
 * The .f32 files have the form that scripts/deepseek41/frozen_history_panel.py scores.
 */
#include "DeepSeekV41EngineTrace.h"

#include "backends/BackendManager.h"
#include "utils/DebugEnv.h"
#include "utils/TestOrchestrationHelper.h"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>

using namespace llaminar2;
using namespace llaminar2::test;
using Access = OrchestrationRunnerResolvedAdmissionTestAccess;
using State = DeviceGraphOrchestratorModelStateTestAccess;

namespace
{
constexpr int kContext = 2048;
struct Case
{
    std::string id;
    std::vector<std::int32_t> prompt, continuation;
    int decoded = 0;
    DeepSeekV41RequestState state;
    std::vector<float> logits; ///< Of the last prompt row, from the CPU.
};

std::unique_ptr<IOrchestrationRunner> makeRunner(const std::string &model, DeviceId device)
{
    if (!hasCPUBackend()) initCPUBackend(0);
    auto config = TestOrchestrationHelper::buildSimpleConfig(model, device, kContext);
    config.prefix_cache.enabled = false;
    config.ngram_table_policy.storage = ImmutableRowStoragePreference::MemoryMapped;
    auto runner = TestOrchestrationHelper::create(config);
    if (!runner || !runner->initialize()) throw std::runtime_error(runner ? runner->lastError() : "no runner");
    return runner;
}
void prefill(IOrchestrationRunner &runner, const std::vector<std::int32_t> &tokens)
{
    runner.clearCache();
    if (!runner.prefill(tokens)) throw std::runtime_error(runner.lastError());
}
/** @brief Logits of the last computed row; this waits for the card. */
std::vector<float> logitsOf(IOrchestrationRunner &runner, int vocab)
{
    const float *out = Access::inference(runner).logits();
    if (!out) throw std::runtime_error("no logits");
    return {out, out + vocab};
}
void append(std::ofstream &out, const std::vector<float> &values) { out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * 4)); }
/** @brief Values as "side key count\\n" and raw FP32 words. */
void write(std::ofstream &out, int side, const DeepSeekV41LaunchTrace &trace)
{
    for (const auto &key : trace.order)
    {
        const auto &v = trace.values.at(key).host;
        out << side << " " << key << " " << v.size() << "\n";
        append(out, v);
    }
}

/** @brief The named workload; empty when nothing was named. */
struct Workload
{
    std::string model;
    std::filesystem::path directory;
    int vocab = 0, layers = 10;
    std::vector<Case> cases;
    Workload()
    {
        const char *file = std::getenv("DEEPSEEK41_SLICE"), *histories = std::getenv("DEEPSEEK41_HISTORIES"), *output = std::getenv("DEEPSEEK41_OUTPUT");
        if (!file || !histories || !output) return;
        model = file;
        directory = output;
        for (const char *name : {"state", "rows"}) std::filesystem::create_directories(directory / name);
        nlohmann::json workload;
        std::ifstream(histories) >> workload;
        vocab = workload.at("vocabulary");
        for (const auto &c : workload.at("cases"))
            cases.push_back({.id = c.at("id"), .prompt = c.at("prompt_ids"), .continuation = c.at("continuation_ids"), .decoded = c.at("decode_rows")});
    }
    std::filesystem::path stateFile(const Case &c) const { return directory / (c.id + ".state"); }
    void save(const Case &c) const
    {
        std::ofstream out(stateFile(c), std::ios::binary);
        append(out, c.logits);
        for (const auto &[id, bytes] : c.state.banks) out.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    }
    /** @brief Read a state into banks of the sizes that the card's runner has. */
    void load(Case &c, IOrchestrationRunner &runner) const
    {
        c.state = State::take(runner, static_cast<int>(c.prompt.size()));
        c.logits.resize(static_cast<std::size_t>(vocab));
        std::ifstream in(stateFile(c), std::ios::binary);
        in.read(reinterpret_cast<char *>(c.logits.data()), static_cast<std::streamsize>(c.logits.size() * 4));
        for (auto &[id, bytes] : c.state.banks) in.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
        if (!in || in.peek() != std::ifstream::traits_type::eof()) throw std::runtime_error("the saved state of " + c.id + " has another size");
    }
};
} // namespace

TEST(CUDADeepSeekV41Slice, CPUWritesTheStates)
{
    Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    const auto &directory = work.directory;
    const int vocab = work.vocab;
    auto &cases = work.cases;
    {
        const auto cpu = makeRunner(work.model, DeviceId::cpu());
        for (auto &c : cases)
        {
            prefill(*cpu, c.prompt);
            c.logits = logitsOf(*cpu, vocab);
            c.state = State::take(*cpu, static_cast<int>(c.prompt.size()));
            DeepSeekV41LaunchTrace trace(work.layers);
            Access::row(*cpu, c.continuation[0]);
            (void)logitsOf(*cpu, vocab);
            std::ofstream out(directory / (c.id + ".trace"), std::ios::binary);
            write(out, 0, trace);
            work.save(c);
            std::cout << "CPU " << c.id << ": state at " << c.prompt.size() << std::endl;
        }
    }
}

TEST(CUDADeepSeekV41Slice, DecodesBehindTheCPUPrefill)
{
    Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    const auto &directory = work.directory;
    const int vocab = work.vocab;
    auto &cases = work.cases;
    const DeepSeekV41DecodeOnlyScope admission;
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {1};
    {
        // The observer adds copies to the graphs that it sees being captured, so the timed rows below pay for them too.
        DeepSeekV41LaunchTrace trace(work.layers);
        const auto gpu = makeRunner(work.model, DeviceId::cuda(0));
        for (auto &c : cases)
        {
            prefill(*gpu, {c.prompt[0]});
            (void)logitsOf(*gpu, vocab);
            work.load(c, *gpu);
            State::put(*gpu, c.state);
            std::ofstream out(directory / "state" / (c.id + ".f32"), std::ios::binary);
            append(out, c.logits);
            for (int n = 0; n < static_cast<int>(c.continuation.size()); ++n)
            {
                Access::row(*gpu, c.continuation[n]);
                const auto row = logitsOf(*gpu, vocab);
                ASSERT_TRUE(std::ranges::all_of(row, [](float v) { return std::isfinite(v); })) << c.id << ", decoded row " << n;
                if (n < c.decoded) append(out, row);
                if (n) continue;
                trace.download();
                std::ofstream stages(directory / (c.id + ".trace"), std::ios::binary | std::ios::app);
                write(stages, 1, trace);
            }
            std::cout << "GPU " << c.id << ": " << c.continuation.size() << " rows behind the CPU's state" << std::endl;
        }
        for (const auto &c : cases)
        {
            auto tokens = c.prompt;
            tokens.insert(tokens.end(), c.continuation.begin(), c.continuation.begin() + c.decoded);
            const auto start = std::chrono::steady_clock::now();
            std::ofstream out(directory / "rows" / (c.id + ".f32"), std::ios::binary);
            prefill(*gpu, c.prompt);
            append(out, logitsOf(*gpu, vocab));
            const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
            for (int n = 0; n < c.decoded; ++n)
            {
                Access::row(*gpu, c.continuation[n]);
                append(out, logitsOf(*gpu, vocab));
            }
            std::cout << "GPU " << c.id << ": " << c.prompt.size() << " prompt rows one by one, " << elapsed.count() / static_cast<double>(c.prompt.size()) << " ms per row with trace copies" << std::endl;
        }
    }
}

/** @brief Wall time of one step without any observer. */
TEST(CUDADeepSeekV41Slice, DISABLED_StepTime)
{
    const Workload work;
    if (work.cases.empty()) GTEST_SKIP() << "no slice of the released weights was named";
    const auto &tokens = std::ranges::max_element(work.cases, {}, [](const Case &c) { return c.prompt.size(); })->prompt;
    const DeepSeekV41DecodeOnlyScope admission;
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {1};
    const auto gpu = makeRunner(work.model, DeviceId::cuda(0));
    prefill(*gpu, {tokens[0]});
    std::vector<double> times;
    for (std::size_t n = 1; n < tokens.size(); ++n)
    {
        const auto start = std::chrono::steady_clock::now();
        Access::row(*gpu, tokens[n]);
        (void)Access::inference(*gpu).logits();
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    for (const auto &[from, to] : {std::pair<std::size_t, std::size_t>{16, 216}, {times.size() - 200, times.size()}})
    {
        std::vector<double> part(times.begin() + static_cast<std::ptrdiff_t>(from), times.begin() + static_cast<std::ptrdiff_t>(to));
        std::ranges::sort(part);
        std::cout << "step time, rows " << from << " to " << to << ": median " << part[part.size() / 2] << " ms, 10% " << part[part.size() / 10] << ", 90% " << part[part.size() * 9 / 10] << std::endl;
    }
}
