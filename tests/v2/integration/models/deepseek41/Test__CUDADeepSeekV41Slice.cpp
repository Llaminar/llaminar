/**
 * @file Test__CUDADeepSeekV41Slice.cpp
 * @brief Leading layers of the released DeepSeek-V4.1 weights on one card: prompts in chunks, then decode.
 *
 * Needs a slice of scripts/deepseek41/slice_gguf_layers.py and its histories, named by DEEPSEEK41_SLICE and DEEPSEEK41_HISTORIES, and
 * a directory for the results in DEEPSEEK41_OUTPUT; without them the tests are skipped. DEEPSEEK41_CHUNK is the largest chunk, 512 by
 * default. DEEPSEEK41_PLACEMENT holds command line arguments of another placement, for example "--expert-tier cards=cuda:0,cuda:1;priority=0
 * --moe-residency-maintenance off". PrefillsAndDecodes writes, per case:
 *   rows/<case>.f32  logits of the last prompt row and of the decoded rows, in the form that scripts/deepseek41/frozen_history_panel.py scores,
 *   <case>.trace     every stage value of the last prompt chunk (side 0) and of every decoded row (sides 1, 2, ...).
 */
#include "DeepSeekV41EngineTrace.h"

#include "backends/BackendManager.h"
#include "config/OrchestrationConfigParser.h"
#include "utils/DebugEnv.h"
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
#include <random>
#include <set>
#include <sstream>
#include <thread>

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
    const auto numa = NUMATopology::detectLocalNUMANode();
    if (!hasCPUBackend()) initCPUBackend(numa.detection_succeeded ? numa.local_numa_node : 0);
    std::vector<std::string> arguments{"llaminar2", "-m", model, "-c", std::to_string(context), "--no-prefix-cache"};
    const char *const placement = std::getenv("DEEPSEEK41_PLACEMENT");
    if (!placement || std::string_view(placement).find("--ngram-storage") == std::string_view::npos) arguments.insert(arguments.end(), {"--ngram-storage", "mmap"});
    std::istringstream words(placement ? placement : "--device cuda:0");
    for (std::string word; words >> word;) arguments.push_back(word);
    std::vector<char *> argv;
    for (auto &argument : arguments) argv.push_back(argument.data());
    const auto config = OrchestrationConfigParser{}.parseArgs(static_cast<int>(argv.size()), argv.data());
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
    std::size_t unplanned = std::size_t{3} << 29;
#ifdef ENABLE_PIPELINE_SNAPSHOTS
    // Such a build also keeps three snapshot buffers per card in host memory. A Release build has none.
    using G = deepseek41::ReleaseGeometry;
    if (root) unplanned += static_cast<std::size_t>(work.chunk) * (G::heads * G::headDim + 2 * 2 * G::hidden) * sizeof(float);
#endif
    EXPECT_LE(most, planned + unplanned);
    if (borrowed > 0) EXPECT_GE(anonymousBytesOn(1), static_cast<std::size_t>(borrowed)) << "the borrowed part is not on the other node";
    if (root) runner->shutdownMPIWorkers();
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
    for (const std::size_t rows : {16u, 300u, 1399u, 1600u, 8000u, 32000u})
    {
        if (rows > limit) continue;
        const int repeats = rows > 8000 ? 3 : 7;
        const auto tokens = work.longPrompt(rows);
        std::vector<double> times;
        for (int repeat = 0; repeat < repeats; ++repeat)
        {
            runner->clearCache();
            const auto start = now();
            if (!runner->prefill(tokens)) throw std::runtime_error(runner->lastError());
            const auto row = logitsOf(*runner, work.vocab);
            times.push_back(milliseconds(start, now()));
            if (repeat + 1 == repeats) append(logits, row);
        }
        std::ranges::sort(times);
        std::vector<double> steps;
        for (int n = 0; n < decodes; ++n)
        {
            const auto start = now();
            feed(*runner, decoded[static_cast<std::size_t>(n)]);
            const auto row = logitsOf(*runner, work.vocab);
            steps.push_back(milliseconds(start, now()));
            if (n + 1 == decodes) append(logits, row);
        }
        std::ranges::sort(steps);
        std::cout << "chunk " << work.chunk << ", prompt " << rows << ": median " << times[times.size() / 2] << " ms (" << times.front() << " to " << times.back() << "), " << static_cast<double>(rows) / times[times.size() / 2] * 1000
                  << " tokens/s; decode behind it: median " << steps[steps.size() / 2] << " ms, 10% " << steps[steps.size() / 10] << ", 90% " << steps[steps.size() * 9 / 10] << std::endl;
    }
    runner->shutdownMPIWorkers();
}
