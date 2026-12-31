/**
 * @file Test__CUDADeepSeekV41Engine.cpp
 * @brief The tiny DeepSeek-V4.1 model through the production loader, planner, runner and captured graph on one CUDA card.
 *
 * GPU prefill does not exist, so a user is refused. The test opens the admission and feeds prompts row by row: every row then runs
 * through the decode grids. A process owns a card's memory authority once, so every test makes one GPU runner and CTest starts a
 * process per test.
 */
#include "DeepSeekV41EngineTrace.h"

#include "backends/BackendManager.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"
#include "utils/TestOrchestrationHelper.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
#include "../../../unit/models/deepseek41/fixtures/deepseek41_tiny_model_golden.inc"

constexpr int kVocab = 50, kContext = 64, kLength = static_cast<int>(std::size(kTokens));
using Logits = std::vector<float>;

std::vector<std::int32_t> prompt(int length) { return {kTokens, kTokens + length}; }

struct ChunkRows
{
    explicit ChunkRows(int rows) { mutableDebugEnv().execution.prefill_graph_bucket_sizes = {rows}; }
    ~ChunkRows() { mutableDebugEnv().execution.prefill_graph_bucket_sizes = before; }
    std::vector<int> before = debugEnv().execution.prefill_graph_bucket_sizes;
};

std::unique_ptr<IOrchestrationRunner> makeRunner(const std::string &model, DeviceId device)
{
    if (!hasCPUBackend()) initCPUBackend(0);
    auto config = TestOrchestrationHelper::buildSimpleConfig(model, device, kContext);
    config.prefix_cache.enabled = false;
    auto runner = TestOrchestrationHelper::create(config);
    if (!runner || !runner->initialize()) throw std::runtime_error(runner ? runner->lastError() : "no runner");
    return runner;
}

Logits lastRow(IOrchestrationRunner &runner)
{
    const float *logits = runner.lastLogits();
    if (!logits) throw std::runtime_error("no logits: " + runner.lastError());
    return {logits, logits + kVocab};
}
Logits prefill(IOrchestrationRunner &runner, const std::vector<std::int32_t> &tokens)
{
    runner.clearCache();
    if (!runner.prefill(tokens)) throw std::runtime_error(runner.lastError());
    return lastRow(runner);
}
void feed(IOrchestrationRunner &runner, std::int32_t token)
{
    if (const auto result = runner.forceDecodeToken(token); !result.error.empty()) throw std::runtime_error(result.error);
}
float largestDifference(const Logits &a, const Logits &b)
{
    float worst = 0;
    for (int v = 0; v < kVocab; ++v) worst = std::max(worst, std::abs(a[v] - b[v]));
    return worst;
}
} // namespace

/** @brief Without the test admission the model stays on the CPU. */
TEST(CUDADeepSeekV41Engine, UsersAreRefused)
{
    try
    {
        (void)makeRunner(DEEPSEEK41_TINY_MODEL_BF16, DeviceId::cuda(0));
        ADD_FAILURE() << "accepted";
    }
    catch (const std::exception &error)
    {
        EXPECT_NE(std::string(error.what()).find("only the CPU backend is implemented"), std::string::npos) << error.what();
    }
}

/** @brief A file that no grid can read is refused by name before its weights are loaded. */
TEST(CUDADeepSeekV41Engine, UnsupportedFilesAreRefused)
{
    const DeepSeekV41DecodeOnlyScope admission;
    const auto refusal = [](const char *model) -> std::string {
        try { (void)makeRunner(model, DeviceId::cuda(0)); }
        catch (const std::exception &error) { return error.what(); }
        return "accepted";
    };
    const auto message = refusal(DEEPSEEK41_TINY_MODEL);
    EXPECT_NE(message.find("blk.0.ffn_gate_exps.weight is FP32; routed experts need MXFP4"), std::string::npos) << message;
}

/**
 * @brief Every row, computed by the card from the CPU's state, agrees with the CPU stage by stage.
 * @details Both engines round stored values coarsely. A value on a rounding boundary may fall to either side, and everything that
 * reads it then differs visibly. Each row therefore starts from the CPU's own state, its stages are compared in order, and a row
 * may stop early only at a stage that rounds, with at most two values on another step. Most rows must close completely.
 */
class CUDADeepSeekV41Encodings : public ::testing::TestWithParam<const char *>
{
};
TEST_P(CUDADeepSeekV41Encodings, EveryStageOfEveryRowMatchesTheCPUEngine)
{
    using Access = OrchestrationRunnerResolvedAdmissionTestAccess;
    using State = DeviceGraphOrchestratorModelStateTestAccess;
    using Rows = std::vector<std::map<std::string, std::vector<float>>>;
    const DeepSeekV41DecodeOnlyScope admission;
    const ChunkRows chunk(1);
    std::vector<DeepSeekV41RequestState> states;
    Rows rows[2];
    std::vector<Logits> logits[2];
    for (const int side : {0, 1})
    {
        DeepSeekV41LaunchTrace trace(8);
        const auto runner = makeRunner(GetParam(), side ? DeviceId::cuda(0) : DeviceId::cpu());
        const auto keep = [&] {
            // Reading the logits waits for the card; the trace is complete only then.
            const float *out = Access::inference(*runner).logits();
            ASSERT_NE(out, nullptr);
            logits[side].emplace_back(out, out + kVocab);
            trace.download();
            auto &row = rows[side].emplace_back();
            for (const auto &[key, value] : trace.values) row[key] = value.host;
        };
        (void)prefill(*runner, prompt(1));
        keep();
        for (int n = 1; n < kLength; ++n)
        {
            if (side == 0) states.push_back(State::take(*runner, n));
            else State::put(*runner, states[n - 1]);
            Access::row(*runner, kTokens[n]);
            keep();
        }
    }

    struct Pair { std::string cpu, gpu; bool rounds; };
    std::vector<std::vector<Pair>> order;
    for (int l = 0; l < 8; ++l)
    {
        const auto number = std::to_string(l);
        const std::string pre[2]{"deepseek41_pre_attention_L" + number + "/", "deepseek41_pre_grid_L" + number + "/"};
        const std::string post[2]{"DEEPSEEK_V41_ENTER_FFN_L" + number + "/", "deepseek41_post_grid_L" + number + "/"};
        auto &stages = order.emplace_back();
        for (const auto &[name, rounds] : std::initializer_list<std::pair<const char *, bool>>{
                 {"streams", false}, {"stream_read", false}, {"mixes", false}, {"read_weights", false}, {"write_weights", false}, {"stream_mixing", false}, {"query_rank", false},
                 {"window_kv", true}, {"window_ring", false}, {"compressor_kv", false}, {"compressor_score", false}, {"carry_kv", false}, {"carry_score", false},
                 {"compressed_kv", true}, {"index_keys", true}, {"query", false}, {"index_query", true}, {"index_weights", false}, {"shortlist", false}, {"candidates", false},
                 {"attended", true}, {"output_low", false}})
            stages.push_back({pre[0] + name, pre[1] + name, rounds});
        stages.push_back({pre[0] + "attn_output_b", pre[1] + "attention_output", false});
        for (const char *name : {"streams", "stream_read", "mixes", "read_weights", "write_weights", "stream_mixing"}) stages.push_back({post[0] + name, post[1] + name, false});
        // The routed experts round their activations to Q8.
        stages.push_back({"DEEPSEEK_V41_WRITE_FFN_L" + number + "/block", "", true});
        if (l == 7) stages.push_back({"DEEPSEEK_V41_HEAD_READ/head_input", "deepseek41_head_grid/head_input", false});
    }
    // The vocabulary head is the engine's shared stage. Its Q8_0 kernels round activations differently on the CPU and on a card.
    const float allowed = std::string(GetParam()) == DEEPSEEK41_TINY_MODEL_Q8_0 ? 0.1f : 1e-5f;
    float head = 0;
    int closed = 0;
    std::size_t compared = 0;
    double largest = 0;
    for (int n = 0; n < kLength; ++n)
    {
        auto &cpu = rows[0][n], &gpu = rows[1][n];
        bool stopped = false;
        for (int l = 0; l < 8 && !stopped; ++l)
            for (const auto &stage : order[l])
            {
                const auto found = cpu.find(stage.cpu);
                if (found == cpu.end()) continue; // The layer has no such stage.
                std::vector<float> expected = found->second, actual;
                const bool ffn = stage.gpu.empty();
                if (ffn)
                {
                    const auto prefix = "deepseek41_post_grid_L" + std::to_string(l) + "/";
                    const auto &slots = gpu.at(prefix + "route_outputs"), &weights = gpu.at(prefix + "route_weights");
                    actual = gpu.at(prefix + "shared_output");
                    for (std::size_t r = 0; r < weights.size(); ++r)
                        for (std::size_t d = 0; d < actual.size(); ++d) actual[d] += weights[r] * slots[r * actual.size() + d];
                }
                else actual = gpu.at(stage.gpu);
                const auto name = stage.cpu.substr(stage.cpu.find('/') + 1);
                const bool words = name == "window_ring" || name == "compressed_kv" || name == "index_keys" || name == "shortlist" || name == "candidates";
                // The card's scratch rows carry one more word, and its chunk is one row.
                const auto count = std::min(expected.size(), actual.size());
                double top = 0, worst = 0, step = 0;
                int differ = 0;
                for (std::size_t i = 0; i < count; ++i) top = std::max(top, static_cast<double>(std::abs(expected[i])));
                for (std::size_t i = 0; i < count; ++i)
                {
                    const double error = words ? std::memcmp(&expected[i], &actual[i], 4) != 0 : std::abs(static_cast<double>(expected[i]) - actual[i]) / std::max(top, 1e-30);
                    if (error > 3e-6) ++differ, step = std::max(step, error);
                    else if (!words) worst = std::max(worst, error);
                }
                ++compared;
                largest = std::max(largest, worst);
                if (!differ) continue;
                std::cout << "row " << n << " leaves the CPU at " << stage.cpu << ": " << differ << " of " << count << " values, largest step " << step << "\n";
                // One of 127 codes of one activation moves an output by less than a hundredth of the largest one.
                EXPECT_TRUE(!ffn || step < 1e-2) << "row " << n << ", " << stage.cpu << ": " << step;
                // A block of a record shares its scale, so one value may move a whole block; an expert's activation moves every output.
                EXPECT_TRUE(stage.rounds && (ffn || differ <= (words ? 9 : 2))) << "row " << n << ", " << stage.cpu << ": " << differ << " values differ";
                stopped = true;
                break;
            }
        if (stopped) continue;
        ++closed;
        ASSERT_TRUE(cpu.contains("DEEPSEEK_V41_HEAD_READ/head_input"));
        head = std::max(head, largestDifference(logits[0][n], logits[1][n]));
    }
    std::cout << closed << " of " << kLength << " rows close in every stage; " << compared << " stages compared, largest relative difference " << largest
              << ", largest logit difference " << head << "\n";
    EXPECT_LT(head, allowed);
    EXPECT_GE(closed, kLength * 9 / 10);
}

/** @brief A repeated request, a request after a longer one, and rows fed as decode instead of prompt rows give the same bytes. */
TEST_P(CUDADeepSeekV41Encodings, ReplayAndDecodeGiveTheSameBytes)
{
    const DeepSeekV41DecodeOnlyScope admission;
    const ChunkRows chunk(1);
    const std::string model = GetParam();
    {
        const auto runner = makeRunner(model, DeviceId::cuda(0));
        std::vector<Logits> rows;
        for (int length = 1; length <= kLength; ++length) rows.push_back(prefill(*runner, prompt(length)));
        for (const int length : {kLength, 3, 30, 1, 14})
            ASSERT_EQ(std::memcmp(prefill(*runner, prompt(length)).data(), rows[length - 1].data(), kVocab * sizeof(float)), 0) << model << ", prompt " << length << " again";
        for (const int length : {1, 9, 22})
        {
            (void)prefill(*runner, prompt(length));
            for (int next = length; next < kLength; ++next)
            {
                feed(*runner, kTokens[next]);
                // A fed token waits for the next one, so the logits after it belong to the row before.
                if (next > length)
                    ASSERT_EQ(std::memcmp(lastRow(*runner).data(), rows[next - 1].data(), kVocab * sizeof(float)), 0) << model << ", prompt " << length << ", decoded row " << next - 1;
            }
        }
    }
}
INSTANTIATE_TEST_SUITE_P(Models, CUDADeepSeekV41Encodings, ::testing::Values(DEEPSEEK41_TINY_MODEL_BF16, DEEPSEEK41_TINY_MODEL_Q8_0),
                         [](const auto &info) { return std::string(info.index ? "Q8_0_MXFP4" : "BF16_MXFP4"); });

/**
 * @brief The captured graphs hold one pre and one post grid per layer and nothing else that computes a layer.
 * @details The engine exports the kernel nodes of every graph it captures. The other nodes are the exchange, the control launches and
 * the shared stages around the layers.
 */
TEST(CUDADeepSeekV41Engine, CapturedGraphsHoldTwoGridsPerLayer)
{
    struct Collect
    {
        Collect()
        {
            ::setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
            mutableDebugEnv().runtime_debug.gpu_graph_kernel_inventory = true;
            PerfStatsCollector::reset();
        }
        ~Collect()
        {
            ::unsetenv("LLAMINAR_PERF_STATS_SUMMARY");
            mutableDebugEnv().runtime_debug.gpu_graph_kernel_inventory = false;
        }
    } collect;
    const DeepSeekV41DecodeOnlyScope admission;
    const ChunkRows chunk(1);
    const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL_BF16, DeviceId::cuda(0));
    (void)prefill(*runner, prompt(5));
    for (int next = 5; next < 12; ++next) feed(*runner, kTokens[next]);
    (void)lastRow(*runner);
    struct Count { int pre = 0, post = 0, head = 0, exchange = 0, other = 0; };
    std::map<std::string, Count> graphs;
    double downloaded = 0;
    for (const auto &record : PerfStatsCollector::snapshot({}))
    {
        if (record.domain == "gpu_graph_inventory" && record.name == "kernel_nodes")
        {
            const auto &t = record.tags;
            const auto &kernel = t.at("kernel");
            const int nodes = static_cast<int>(record.value);
            auto &c = graphs[t.at("fragment")];
            const auto has = [&](const char *text) { return kernel.find(text) != std::string::npos; };
            // PreGridKind::Head is the fifth kind.
            if (has("deepSeekV41PreGrid")) (has("PreGridKindE4") || has("(llaminar2::deepseek41::PreGridKind)4") ? c.head : c.pre) += nodes;
            else if (has("deepSeekV41PostGrid")) c.post += nodes;
            else if (has("EngramRows")) c.exchange += nodes;
            else
            {
                c.other += nodes;
                const std::initializer_list<const char *> shared{"embedding", "Projection", "RowSelect", "sequence_state_advance", "verifier_geometry", "argmax"};
                EXPECT_TRUE(std::ranges::any_of(shared, has)) << "unexpected launch " << kernel;
            }
        }
        else if (record.domain == "transfer" && record.name == "d2h_bytes") downloaded += record.value;
    }
    int decoding = 0;
    for (const auto &[name, c] : graphs)
    {
        std::cout << "graph " << name << ": pre " << c.pre << ", post " << c.post << ", head " << c.head << ", exchange " << c.exchange << ", other " << c.other << "\n";
        if (c.pre + c.post == 0) continue;
        ++decoding;
        // One name may stand for several captured variants; each reads the head once.
        ASSERT_GE(c.head, 1) << name;
        EXPECT_EQ(c.pre, 8 * c.head) << name;
        EXPECT_EQ(c.post, 8 * c.head) << name;
        EXPECT_EQ(c.exchange, 2 * c.head) << name;
    }
    EXPECT_GE(decoding, 2) << "prompt rows and decoded rows have their own graphs";
    // Twelve rows were computed and two rows of logits read.
    EXPECT_EQ(downloaded, 2.0 * kVocab * sizeof(float));
}
