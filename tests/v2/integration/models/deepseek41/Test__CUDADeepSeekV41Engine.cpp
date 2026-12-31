/**
 * @file Test__CUDADeepSeekV41Engine.cpp
 * @brief The tiny DeepSeek-V4.1 model through the production loader, planner, runner and captured graphs on one CUDA card.
 *
 * Prompts run in chunks, whose graphs the engine captures with and without a vocabulary head; fed tokens run through the decode grids.
 * A process owns a card's memory authority once, so every test makes one GPU runner and CTest starts a process per test.
 */
#include "DeepSeekV41EngineTrace.h"

#include "backends/BackendManager.h"
#include "models/deepseek41/DeepSeekV41BufferLayout.h"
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

constexpr int kVocab = 50, kContext = 64, kLength = static_cast<int>(std::size(kTokens)), kLayers = 8, kLastSource = 4, kWindow = 4;
using Logits = std::vector<float>;
using Access = OrchestrationRunnerResolvedAdmissionTestAccess;
using State = DeviceGraphOrchestratorModelStateTestAccess;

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
/** @brief Rows that a layer reads of a chunk with @p after prompt rows behind it; the layer count names the head. */
int inputRows(int layer, int rows, int after)
{
    if (layer <= kLastSource) return rows;
    return std::clamp(1 + (kWindow - 1) * (kLayers - layer) - after, 0, rows);
}

/** @brief Values of one operand after a launch; row @c rows - 1 is the last one. */
struct Operand
{
    std::size_t rows, columns;
    std::vector<float> values;
    const float *trailing(int back) const { return values.data() + (rows - static_cast<std::size_t>(back)) * columns; }
};
using Launch = std::map<std::string, Operand>;
/** @brief What the two engines computed for the same chunk. */
struct ChunkTrace
{
    int first = 0, rows = 0;
    Launch launch[2];
    Logits logits[2];
};
enum class RowsOf { Inputs, Queries, State };
struct Stage
{
    std::string cpu, gpu;
    RowsOf rows;
    bool rounds; ///< The stage rounds coarsely, so a value on a boundary may fall to either side.
};
std::vector<Stage> stagesOf(int layer)
{
    const auto number = std::to_string(layer);
    const std::string pre[2]{"deepseek41_pre_attention_L" + number + "/", "deepseek41_pre_grid_L" + number + "/"};
    const std::string post[2]{"DEEPSEEK_V41_ENTER_FFN_L" + number + "/", "deepseek41_post_grid_L" + number + "/"};
    std::vector<Stage> stages;
    using enum RowsOf;
    for (const auto &[name, rows, rounds] : std::initializer_list<std::tuple<const char *, RowsOf, bool>>{
             {"streams", Inputs, false}, {"stream_read", Inputs, false}, {"mixes", Queries, false}, {"read_weights", Queries, false}, {"write_weights", Queries, false},
             {"stream_mixing", Queries, false}, {"query_rank", Queries, false}, {"window_kv", Inputs, true}, {"window_ring", State, false}, {"compressor_kv", Inputs, false},
             {"compressor_score", Inputs, false}, {"carry_kv", State, false}, {"carry_score", State, false}, {"compressed_kv", State, true}, {"index_keys", State, true},
             {"query", Queries, false}, {"index_query", Queries, true}, {"index_weights", Queries, false}, {"shortlist", Queries, false}, {"candidates", Queries, false},
             {"attended", Queries, true}, {"output_low", Queries, false}})
        stages.push_back({pre[0] + name, pre[1] + name, rows, rounds});
    stages.push_back({pre[0] + "attn_output_b", pre[1] + "attention_output", Queries, false});
    for (const char *name : {"streams", "stream_read", "mixes", "read_weights", "write_weights", "stream_mixing"}) stages.push_back({post[0] + name, post[1] + name, Queries, false});
    // The routed experts round their activations to Q8.
    stages.push_back({"DEEPSEEK_V41_WRITE_FFN_L" + number + "/block", "", Queries, true});
    if (layer + 1 == kLayers) stages.push_back({"DEEPSEEK_V41_HEAD_READ/head_input", "deepseek41_head_grid/head_input", Queries, false});
    return stages;
}
bool packed(const std::string &operand)
{
    return operand == "window_ring" || operand == "compressed_kv" || operand == "index_keys" || operand == "shortlist" || operand == "candidates";
}
} // namespace

TEST(CUDADeepSeekV41Engine, UnsupportedParticipantsAreRefused)
{
    const auto refusal = [](DeviceId device) -> std::string {
        try { (void)makeRunner(DEEPSEEK41_TINY_MODEL_BF16, device); }
        catch (const std::exception &error) { return error.what(); }
        return "accepted";
    };
    const auto message = refusal(DeviceId::rocm(0));
    EXPECT_NE(message.find("the CPU and CUDA backends are implemented; ROCm is not"), std::string::npos) << message;
}

/** @brief A file that no grid can read is refused by name before its weights are loaded. */
TEST(CUDADeepSeekV41Engine, UnsupportedFilesAreRefused)
{
    const auto refusal = [](const char *model) -> std::string {
        try { (void)makeRunner(model, DeviceId::cuda(0)); }
        catch (const std::exception &error) { return error.what(); }
        return "accepted";
    };
    const auto message = refusal(DEEPSEEK41_TINY_MODEL);
    EXPECT_NE(message.find("blk.0.ffn_gate_exps.weight is FP32; routed experts need MXFP4"), std::string::npos) << message;
}

/**
 * @brief Every row of every chunk, computed by the card from the CPU's state, agrees with the CPU stage by stage.
 * @details Both engines round stored values coarsely. A value on a rounding boundary may fall to either side, and everything that
 * reads it then differs visibly. Each chunk therefore starts from the CPU's own state and its stages are compared in order. A row that
 * leaves the CPU must do so at a stage that rounds, with at most two values on another step; the rows behind it may read it and are not
 * compared further, the rows before it cannot. Most rows must close completely. The last chunk does not fill its graph.
 */
class CUDADeepSeekV41Stages : public ::testing::TestWithParam<std::tuple<const char *, int>>
{
};
TEST_P(CUDADeepSeekV41Stages, EveryRowMatchesTheCPUEngine)
{
    const auto [model, chunkRows] = GetParam();
    const ChunkRows chunk(chunkRows);
    std::vector<DeepSeekV41RequestState> states;
    std::vector<ChunkTrace> chunks;
    for (const int side : {0, 1})
    {
        DeepSeekV41LaunchTrace trace(kLayers);
        const auto runner = makeRunner(model, side ? DeviceId::cuda(0) : DeviceId::cpu());
        int index = 0;
        for (int first = 0; first < kLength; first += chunkRows, ++index)
        {
            const int rows = std::min(chunkRows, kLength - first);
            if (side == 0) chunks.push_back({.first = first, .rows = rows});
            if (first == 0) (void)prefill(*runner, prompt(rows));
            else
            {
                // The CPU's state must hold every ring, so its prompt ends here; the card continues from the same state.
                if (side == 0) states.push_back(State::take(*runner, first));
                else State::put(*runner, states[static_cast<std::size_t>(index) - 1]);
                Access::rows(*runner, kTokens + first, rows);
            }
            // Reading the logits waits for the card; the trace is complete only then.
            const float *out = Access::inference(*runner).logits();
            ASSERT_NE(out, nullptr) << first;
            auto &c = chunks[static_cast<std::size_t>(index)];
            c.logits[side].assign(out, out + kVocab);
            trace.download();
            for (const auto &[key, sizes] : trace.values)
            {
                const auto &v = trace.of(key, true);
                c.launch[side][key] = {v.rows, v.columns, v.host};
            }
        }
    }

    int closed = 0;
    std::size_t compared = 0;
    double largest = 0;
    float head = 0;
    for (auto &c : chunks)
    {
        int open = c.rows; // Rows before this one have agreed so far.
        for (int l = 0; l < kLayers && open > 0; ++l)
            for (const auto &stage : stagesOf(l))
            {
                const auto found = c.launch[0].find(stage.cpu);
                const int count = stage.rows == RowsOf::State ? 0 : inputRows(stage.rows == RowsOf::Inputs ? l : l + 1, c.rows, 0);
                if (found == c.launch[0].end()) continue; // The layer has no such stage.
                const auto name = stage.cpu.substr(stage.cpu.find('/') + 1);
                const bool words = packed(name);
                const auto compare = [&](const float *expected, const float *actual, std::size_t values, const std::string &what) {
                    double top = 0, worst = 0, step = 0;
                    int differ = 0;
                    for (std::size_t i = 0; i < values && !words; ++i) top = std::max(top, static_cast<double>(std::abs(expected[i])));
                    for (std::size_t i = 0; i < values; ++i)
                    {
                        const double error = words ? std::memcmp(&expected[i], &actual[i], 4) != 0 : std::abs(static_cast<double>(expected[i]) - actual[i]) / std::max(top, 1e-30);
                        if (error > 3e-6) ++differ, step = std::max(step, error);
                        else if (!words) worst = std::max(worst, error);
                    }
                    ++compared;
                    largest = std::max(largest, worst);
                    if (!differ) return true;
                    const bool ffn = stage.gpu.empty();
                    std::cout << what << " leaves the CPU at " << stage.cpu << ": " << differ << " of " << values << " values, largest step " << step << "\n";
                    // One of 127 codes of one activation moves an output by less than a hundredth of the largest one.
                    EXPECT_TRUE(!ffn || step < 1e-2) << what << ", " << stage.cpu << ": " << step;
                    // A block of a record shares its scale, so one value may move a whole block; an expert's activation moves every output.
                    EXPECT_TRUE(stage.rounds && (ffn || differ <= (words ? 9 : 2))) << what << ", " << stage.cpu << ": " << differ << " values differ";
                    return false;
                };
                if (stage.rows == RowsOf::State)
                {
                    const auto &gpu = c.launch[1].at(stage.gpu);
                    if (open == c.rows && !compare(found->second.values.data(), gpu.values.data(), found->second.values.size(), "chunk at " + std::to_string(c.first))) open = 0;
                    continue;
                }
                for (int back = count; back > 0; --back)
                {
                    const int row = c.rows - back;
                    if (row >= open) break;
                    const auto &cpu = found->second;
                    const float *actual;
                    std::vector<float> block;
                    std::size_t values = cpu.columns;
                    if (stage.gpu.empty())
                    {
                        const auto prefix = "deepseek41_post_grid_L" + std::to_string(l) + "/";
                        const auto &slots = c.launch[1].at(prefix + "route_outputs"), &weights = c.launch[1].at(prefix + "route_weights"), &shared = c.launch[1].at(prefix + "shared_output");
                        const auto at = [&](const Operand &o) { return o.values.data() + static_cast<std::size_t>(row) * o.columns; };
                        block.assign(at(shared), at(shared) + shared.columns);
                        for (std::size_t r = 0; r < weights.columns; ++r)
                            for (std::size_t d = 0; d < block.size(); ++d) block[d] += at(weights)[r] * at(slots)[r * block.size() + d];
                        actual = block.data();
                    }
                    else
                    {
                        // Row r of the chunk lies at row r on the card, whatever its graph could hold. The CPU packs some operands.
                        const auto &gpu = c.launch[1].at(stage.gpu);
                        ASSERT_GE(gpu.rows, static_cast<std::size_t>(c.rows)) << stage.gpu;
                        ASSERT_GE(gpu.columns, values) << stage.gpu;
                        actual = gpu.values.data() + static_cast<std::size_t>(row) * gpu.columns;
                    }
                    if (!compare(cpu.trailing(back), actual, values, "row " + std::to_string(c.first + row))) open = row;
                }
            }
        closed += open;
        if (open == c.rows)
            for (int v = 0; v < kVocab; ++v) head = std::max(head, std::abs(c.logits[0][v] - c.logits[1][v]));
    }
    std::cout << closed << " of " << kLength << " rows close in every stage; " << compared << " stage rows compared, largest relative difference " << largest
              << ", largest logit difference " << head << "\n";
    // The vocabulary head is the engine's shared stage. Its Q8_0 kernels round activations differently on the CPU and on a card.
    EXPECT_LT(head, std::string(model) == DEEPSEEK41_TINY_MODEL_Q8_0 ? 0.1f : 1e-5f);
    // One value on another step ends the comparison of its whole chunk, so a single large chunk may end early.
    EXPECT_GE(closed, chunkRows <= 8 ? kLength * 8 / 10 : 20);
}
INSTANTIATE_TEST_SUITE_P(Models, CUDADeepSeekV41Stages, ::testing::Combine(::testing::Values(DEEPSEEK41_TINY_MODEL_BF16, DEEPSEEK41_TINY_MODEL_Q8_0), ::testing::Values(1, 8, 64)),
                         [](const auto &info) { return std::string(std::get<0>(info.param) == std::string(DEEPSEEK41_TINY_MODEL_Q8_0) ? "Q8_0_C" : "BF16_C") + std::to_string(std::get<1>(info.param)); });

/**
 * @brief Chunk split, decode, request order and repetition change no byte.
 * @details The expected rows come from the decode grids, one token after the other: every layer then computes every row, which makes
 * them the full recompute that a bounded prefill must equal.
 */
class CUDADeepSeekV41Bytes : public ::testing::TestWithParam<std::tuple<const char *, int>>
{
};
TEST_P(CUDADeepSeekV41Bytes, BoundedChunksAndDecodeGiveTheRowsOfAFullRecompute)
{
    const auto [model, rows] = GetParam();
    const ChunkRows chunk(rows);
    const auto runner = makeRunner(model, DeviceId::cuda(0));
    std::vector<Logits> expected{prefill(*runner, prompt(1))};
    feed(*runner, kTokens[1]);
    // A fed token waits for the next one, so the logits after token n + 1 belong to row n.
    for (int next = 2; next <= kLength; ++next)
    {
        feed(*runner, next < kLength ? kTokens[next] : 0);
        expected.push_back(lastRow(*runner));
    }
    const auto same = [&](const Logits &actual, int row, const std::string &what) {
        ASSERT_EQ(std::memcmp(actual.data(), expected[static_cast<std::size_t>(row)].data(), kVocab * sizeof(float)), 0) << what;
    };
    // Long requests first: a later short one must not see their state. The repetitions replay captured graphs.
    for (const int length : {kLength, 45, 30, 14, 13, 10, 3, 1, kLength, 2, 9})
    {
        same(prefill(*runner, prompt(length)), length - 1, "prompt " + std::to_string(length));
        if (HasFatalFailure()) return;
        for (int next = length; next < std::min(kLength, length + 12); ++next)
        {
            feed(*runner, kTokens[next]);
            if (next > length) same(lastRow(*runner), next - 1, "prompt " + std::to_string(length) + ", decoded row " + std::to_string(next - 1));
            if (HasFatalFailure()) return;
        }
    }
    // A prompt that continues a request, as a next turn does.
    (void)prefill(*runner, prompt(11));
    Access::rows(*runner, kTokens + 11, 30);
    same(lastRow(*runner), 40, "a prompt of 30 rows behind 11");
}
INSTANTIATE_TEST_SUITE_P(Models, CUDADeepSeekV41Bytes, ::testing::Combine(::testing::Values(DEEPSEEK41_TINY_MODEL_BF16, DEEPSEEK41_TINY_MODEL_Q8_0), ::testing::Values(1, 2, 3, 7, 32, 64)),
                         [](const auto &info) { return std::string(std::get<0>(info.param) == std::string(DEEPSEEK41_TINY_MODEL_Q8_0) ? "Q8_0_C" : "BF16_C") + std::to_string(std::get<1>(info.param)); });

/**
 * @brief The captured graphs hold one pre and one post grid per layer and nothing else that computes a layer, and every launch of a
 * chunk has the size of its live rows.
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
    const ChunkRows chunk(8);
    const auto runner = makeRunner(DEEPSEEK41_TINY_MODEL_BF16, DeviceId::cuda(0));
    // Three chunks: two without a head, and five rows in the graph with a head.
    (void)prefill(*runner, prompt(21));
    const auto blocks = State::chunkWords(*runner);
    for (int next = 21; next < 28; ++next) feed(*runner, kTokens[next]);
    (void)lastRow(*runner);
    struct Count { int pre = 0, post = 0, head = 0, request = 0, receive = 0, ahead = 0, control = 0, other = 0; };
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
            else if (has("requestEngram")) c.request += nodes;
            else if (has("receiveEngram")) c.receive += nodes;
            else if (has("askEngramAhead")) c.ahead += nodes;
            else if (has("sizeChunkLaunches")) c.control += nodes;
            else
            {
                c.other += nodes;
                const std::initializer_list<const char *> shared{"embedding", "Projection", "RowSelect", "sequence_state_advance", "verifier_geometry", "argmax", "preparePrefillChunkView"};
                EXPECT_TRUE(std::ranges::any_of(shared, has)) << "unexpected launch " << kernel;
            }
        }
        else if (record.domain == "transfer" && record.name == "d2h_bytes") downloaded += record.value;
    }
    int with = 0, without = 0, decoding = 0;
    for (const auto &[name, c] : graphs)
    {
        std::cout << "graph " << name << ": pre " << c.pre << ", post " << c.post << ", head " << c.head << ", request " << c.request << ", receive " << c.receive << ", ask ahead " << c.ahead
                  << ", control " << c.control << ", other " << c.other << "\n";
        if (c.pre + c.post == 0) continue;
        // One name may stand for several captured variants; each asks for its n-gram rows once.
        ASSERT_GE(c.request, 1) << name;
        EXPECT_EQ(c.pre, kLayers * c.request) << name;
        EXPECT_EQ(c.post, kLayers * c.request) << name;
        EXPECT_EQ(c.receive, c.request) << name;
        EXPECT_EQ(c.head + c.ahead, c.request) << name << ": either a head or a chunk behind";
        with += std::min(c.head, c.control);
        without += c.ahead;
        decoding += c.request - c.control;
    }
    EXPECT_GE(with, 1);
    EXPECT_GE(without, 1);
    EXPECT_GE(decoding, 1);
    // Two rows of logits were read, none by a chunk in the middle of the prompt.
    EXPECT_EQ(downloaded, 2.0 * kVocab * sizeof(float));

    // Last chunk of 21 rows: five live rows in a graph for eight, behind an open transaction, with the head. The widest wave of a tiny post
    // grid has 17 tiles for up to four rows; a grid for eight rows whenever fewer live would have 34 everywhere.
    std::cout << "blocks of the last chunk:";
    for (int i = 0; i < 2 * kLayers + 3; ++i) std::cout << " " << blocks[i];
    std::cout << "\n";
    EXPECT_EQ(blocks[0], 0) << "the rows were asked for by the chunk before";
    EXPECT_EQ(blocks[1], 5) << "one block receives the table rows of one token";
    const auto groups = [](int rows) { return (rows + 3) / 4; };
    for (int l = 0; l < kLayers; ++l) EXPECT_EQ(blocks[3 + 2 * l], 17 * groups(inputRows(l + 1, 5, 0))) << "post grid " << l;
    // Layers 5 and 7 are of one kind; layer 7 reads fewer rows.
    EXPECT_EQ(blocks[2 + 2 * 5] * groups(inputRows(7, 5, 0)), blocks[2 + 2 * 7] * groups(inputRows(5, 5, 0)));
    EXPECT_EQ(blocks[2 + 2 * kLayers], 1) << "the head reads one row";
}
