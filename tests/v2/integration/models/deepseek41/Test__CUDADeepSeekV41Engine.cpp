/**
 * @file Test__CUDADeepSeekV41Engine.cpp
 * @brief The tiny DeepSeek-V4.1 model through the production loader, planner, runner and captured graphs on one CUDA card.
 *
 * Prompts run in chunks, whose graphs the engine captures with and without a vocabulary head; fed tokens run through the decode grids.
 * A process owns a card's memory authority once, so every test makes one GPU runner and CTest starts a process per test.
 */
#include "DeepSeekV41Conversations.h"
#include "DeepSeekV41EngineTrace.h"

#include "backends/BackendManager.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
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
#include <numeric>
#include <string>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
#include "../../../unit/models/deepseek41/fixtures/deepseek41_tiny_model_golden.inc"

constexpr int kVocab = 50, kContext = 64, kLength = static_cast<int>(std::size(kTokens)), kLayers = 8, kLastSource = 4, kWindow = 4, kHeadDim = 64;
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

/** @param slots Conversations that the participant keeps; 0 runs without a prefix cache. */
std::unique_ptr<IOrchestrationRunner> makeRunner(const std::string &model, DeviceId device, int slots = 0)
{
    if (!hasCPUBackend()) initCPUBackend(0);
    auto config = TestOrchestrationHelper::buildSimpleConfig(model, device, kContext);
    config.prefix_cache.enabled = slots > 0;
    if (slots) config.prefix_cache.slots = slots;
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
/** @brief What the CPU computed for one row, and its state in front of the row. */
struct RowTrace
{
    DeepSeekV41RequestState state;
    Launch launch;
    Logits logits;
};
Launch launchOf(DeepSeekV41LaunchTrace &trace)
{
    trace.download();
    Launch launch;
    for (const auto &[key, sizes] : trace.values)
    {
        const auto &v = trace.of(key, true);
        launch[key] = {v.rows, v.columns, v.host};
    }
    return launch;
}
/**
 * @brief Whether the Q8 activations of two almost equal FFN inputs differ, and only where the value lies on the boundary of two codes.
 * @details One other code moves every output of the row's experts. Nothing else may explain that a whole FFN row leaves the CPU.
 */
bool inputLiesOnATie(const float *cpu, const float *card, std::size_t values)
{
    namespace q8 = device_q8_activation_contract;
    int ties = 0;
    for (std::size_t block = 0; block < values; block += 32)
    {
        const float *const x[2]{cpu + block, card + block};
        float scale[2];
        for (const int side : {0, 1})
        {
            float top = 0;
            for (int i = 0; i < 32; ++i) top = q8::maximumAbsoluteValue(top, x[side][i]);
            scale[side] = q8::scale(top);
        }
        if (scale[0] != scale[1]) return false;
        for (int i = 0; i < 32; ++i)
        {
            const int codes[2]{q8::quantize(x[0][i], scale[0]), q8::quantize(x[1][i], scale[1])};
            if (codes[0] == codes[1]) continue;
            const double at[2]{static_cast<double>(x[0][i]) / scale[0], static_cast<double>(x[1][i]) / scale[1]}, boundary = 0.5 * (codes[0] + codes[1]);
            std::cout << "  input value " << block + i << " has code " << codes[0] << " on the CPU and " << codes[1] << " on the card: " << at[0] << " and " << at[1] << "\n";
            if (std::abs(codes[0] - codes[1]) != 1 || std::abs(at[0] - boundary) > 1e-3 || std::abs(at[1] - boundary) > 1e-3) return false;
            ++ties;
        }
    }
    return ties > 0;
}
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
 * @brief Every row, computed by the card in chunks or in decode steps from the CPU's state, agrees with the CPU stage by stage.
 * @details Both engines round stored values coarsely. A value on a rounding boundary may fall to either side, and everything that
 * reads it then differs visibly. A row that leaves the CPU must do so at a stage that rounds, with at most two values on another step; the
 * rows before it cannot see it. The next chunk then starts right behind that row, from the CPU's own state, so every row is compared.
 * The second parameter is the largest chunk, or kDecodeSteps.
 */
constexpr int kDecodeSteps = 0;
class CUDADeepSeekV41Stages : public ::testing::TestWithParam<std::tuple<const char *, int>>
{
};
TEST_P(CUDADeepSeekV41Stages, EveryRowMatchesTheCPUEngine)
{
    const auto [model, limit] = GetParam();
    const bool steps = limit == kDecodeSteps;
    const int chunkRows = std::max(limit, 1);
    const bool quantized = std::string(model) == DEEPSEEK41_TINY_MODEL_Q8_0;
    const ChunkRows chunk(chunkRows);
    std::vector<RowTrace> cpu(kLength);
    {
        DeepSeekV41LaunchTrace trace(kLayers);
        const auto runner = makeRunner(model, DeviceId::cpu());
        for (int row = 0; row < kLength; ++row)
        {
            auto &c = cpu[static_cast<std::size_t>(row)];
            if (row == 0) (void)prefill(*runner, prompt(1));
            else
            {
                c.state = State::take(*runner, row);
                Access::rows(*runner, kTokens + row, 1);
            }
            const float *out = Access::inference(*runner).logits();
            ASSERT_NE(out, nullptr) << row;
            c.logits.assign(out, out + kVocab);
            c.launch = launchOf(trace);
        }
    }

    int left = 0;
    std::size_t compared = 0;
    double largest = 0;
    float head = 0;
    DeepSeekV41LaunchTrace trace(kLayers);
    const auto runner = makeRunner(model, DeviceId::cuda(0));
    for (int first = 0; first < kLength;)
    {
        const int rows = std::min(chunkRows, kLength - first);
        if (first == 0) (void)prefill(*runner, prompt(rows));
        else
        {
            State::put(*runner, cpu[static_cast<std::size_t>(first)].state);
            // A fed token waits for the next one, which starts its step.
            if (steps) feed(*runner, first + 1 < kLength ? kTokens[first + 1] : 0);
            else Access::rows(*runner, kTokens + first, rows);
        }
        // Reading the logits waits for the card; the trace is complete only then.
        const float *out = Access::inference(*runner).logits();
        ASSERT_NE(out, nullptr) << first;
        const Logits logits(out, out + kVocab);
        const auto card = launchOf(trace);
        if (steps && first == 0) feed(*runner, kTokens[1]);

        int open = rows; // Rows before this one have agreed so far.
        for (int l = 0; l < kLayers; ++l)
            for (const auto &stage : stagesOf(l))
            {
                const auto &last = cpu[static_cast<std::size_t>(first + rows - 1)].launch;
                if (!last.contains(stage.cpu)) continue; // The layer has no such stage.
                const bool words = packed(stage.cpu.substr(stage.cpu.find('/') + 1)), ffn = stage.gpu.empty();
                // Returns whether the values agree; otherwise this row, or the state behind the chunk, has left the CPU.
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
                    std::cout << what << " leaves the CPU at " << stage.cpu << ": " << differ << " of " << values << " values, largest step " << step << "\n";
                    // One of 127 codes of one activation moves an output by less than a hundredth of the largest one.
                    EXPECT_TRUE(!ffn || step < 1e-2) << what << ", " << stage.cpu << ": " << step;
                    // A block of a record shares its scale, so one value may move a whole block; an expert's activation moves every output.
                    EXPECT_TRUE(stage.rounds && (ffn || differ <= (words ? 9 : 2))) << what << ", " << stage.cpu << ": " << differ << " values differ";
                    return false;
                };
                if (stage.rows == RowsOf::State)
                {
                    const auto &expected = last.at(stage.cpu).values;
                    // Of a carry only the rows of the open group are read again.
                    const auto ratio = expected.size() / kHeadDim;
                    const auto live = stage.cpu.find("/carry_") == std::string::npos ? expected.size() : static_cast<std::size_t>(first + rows) % ratio * kHeadDim;
                    if (open == rows && !compare(expected.data(), card.at(stage.gpu).values.data(), live, "state behind row " + std::to_string(first + rows - 1))) open = rows - 1;
                    continue;
                }
                for (int row = rows - inputRows(stage.rows == RowsOf::Inputs ? l : l + 1, rows, 0); row < open; ++row)
                {
                    // Row r of the chunk lies at row r on the card, whatever its graph could hold. The CPU packs some operands.
                    const auto &reference = cpu[static_cast<std::size_t>(first + row)].launch;
                    const auto &expected = reference.at(stage.cpu);
                    const auto at = [&](const std::string &name) {
                        const auto &o = card.at(name);
                        EXPECT_GE(o.rows, static_cast<std::size_t>(rows)) << name;
                        return o.values.data() + static_cast<std::size_t>(row) * o.columns;
                    };
                    std::vector<float> block;
                    if (ffn)
                    {
                        const auto prefix = "deepseek41_post_grid_L" + std::to_string(l) + "/";
                        const float *const shared = at(prefix + "shared_output"), *const slots = at(prefix + "route_outputs");
                        block.assign(shared, shared + expected.columns);
                        for (std::size_t r = 0; r < card.at(prefix + "route_weights").columns; ++r)
                            for (std::size_t d = 0; d < block.size(); ++d) block[d] += slots[r * block.size() + d];
                    }
                    else ASSERT_GE(card.at(stage.gpu).columns, expected.columns) << stage.gpu;
                    if (compare(expected.trailing(1), ffn ? block.data() : at(stage.gpu), expected.columns, "row " + std::to_string(first + row))) continue;
                    open = row;
                    if (!ffn) break;
                    const auto read = std::string("L") + std::to_string(l) + "/stream_read";
                    const auto &input = reference.at("DEEPSEEK_V41_ENTER_FFN_" + read);
                    // Dense Q8_0 products of the shared expert round their own activations, which the trace does not hold.
                    EXPECT_TRUE(inputLiesOnATie(input.trailing(1), at("deepseek41_post_grid_" + read), input.columns) || quantized) << "row " << first + row << " leaves without a tie";
                    break;
                }
            }
        if (open == rows)
        {
            const auto &expected = cpu[static_cast<std::size_t>(first + rows - 1)].logits;
            for (int v = 0; v < kVocab; ++v) head = std::max(head, std::abs(expected[v] - logits[v]));
            first += rows;
        }
        else
        {
            ++left;
            first += open + 1;
        }
    }
    std::cout << left << " of " << kLength << " rows leave the CPU on a rounding boundary; " << compared << " stage rows compared, largest relative difference " << largest
              << ", largest logit difference " << head << "\n";
    // The vocabulary head is the engine's shared stage. Its Q8_0 kernels round activations differently on the CPU and on a card.
    EXPECT_LT(head, quantized ? 0.1f : 1e-5f);
    EXPECT_LE(left, kLength / 8);
}
INSTANTIATE_TEST_SUITE_P(Models, CUDADeepSeekV41Stages, ::testing::Combine(::testing::Values(DEEPSEEK41_TINY_MODEL_BF16, DEEPSEEK41_TINY_MODEL_Q8_0), ::testing::Values(kDecodeSteps, 1, 8, 64)),
                         [](const auto &info) { return std::string(std::get<0>(info.param) == std::string(DEEPSEEK41_TINY_MODEL_Q8_0) ? "Q8_0_" : "BF16_") + (std::get<1>(info.param) == kDecodeSteps ? "Decode" : "C" + std::to_string(std::get<1>(info.param))); });

/**
 * @brief Chunk split, request order and repetition change no byte.
 * @details The expected rows are chunks of a single token, each with its logits: every layer then computes every row, which makes them the
 * full recompute that a bounded prefill must equal. A decode step gives the same bytes when the dense weights are Q8_0. With BF16 weights
 * its dense products round differently, so a decoded row has a tolerance and must repeat its own bytes. In the rows of kTieRows an FFN
 * input lies on the boundary of two activation codes (CUDADeepSeekV41Stages shows both values): a chunk takes one code, a decode step and
 * the CPU the other. A decoded row at or behind a decoded tie therefore has no tolerance to the prefilled one, only its repetition.
 */
constexpr int kTieRows[]{2, 16};
class CUDADeepSeekV41Bytes : public ::testing::TestWithParam<std::tuple<const char *, int>>
{
};
TEST_P(CUDADeepSeekV41Bytes, BoundedChunksAndDecodeGiveTheRowsOfAFullRecompute)
{
    const auto [model, rows] = GetParam();
    const ChunkRows chunk(rows);
    const auto runner = makeRunner(model, DeviceId::cuda(0));
    std::vector<Logits> expected{prefill(*runner, prompt(1))};
    for (int row = 1; row < kLength; ++row)
    {
        Access::rows(*runner, kTokens + row, 1);
        expected.push_back(lastRow(*runner));
    }
    const auto same = [&](const Logits &actual, int row, const std::string &what) {
        ASSERT_EQ(std::memcmp(actual.data(), expected[static_cast<std::size_t>(row)].data(), kVocab * sizeof(float)), 0) << what;
    };
    const bool exactDecode = std::string(model) == DEEPSEEK41_TINY_MODEL_Q8_0;
    std::map<std::pair<int, int>, Logits> decoded;
    float largest = 0;
    int close = 0;
    const auto sameDecode = [&](const Logits &actual, int length, int row) {
        const auto what = "prompt " + std::to_string(length) + ", decoded row " + std::to_string(row);
        if (exactDecode) return same(actual, row, what);
        const auto [found, isNew] = decoded.try_emplace({length, row}, actual);
        ASSERT_EQ(std::memcmp(actual.data(), found->second.data(), kVocab * sizeof(float)), 0) << what << " does not repeat";
        if (std::ranges::any_of(kTieRows, [&](int tie) { return length <= tie && tie <= row; })) return;
        ++close;
        for (int v = 0; v < kVocab; ++v) largest = std::max(largest, std::abs(actual[v] - expected[static_cast<std::size_t>(row)][v]));
    };
    // Long requests first: a later short one must not see their state. The repetitions replay captured graphs.
    for (const int length : {kLength, 45, 30, 14, 13, 10, 3, 1, kLength, 2, 9, 30, 1})
    {
        same(prefill(*runner, prompt(length)), length - 1, "prompt " + std::to_string(length));
        if (HasFatalFailure()) return;
        for (int next = length; next < std::min(kLength, length + 12); ++next)
        {
            // A fed token waits for the next one, so these logits belong to the row before.
            feed(*runner, kTokens[next]);
            if (next > length) sameDecode(lastRow(*runner), length, next - 1);
            if (HasFatalFailure()) return;
        }
    }
    // A prompt that continues a request, as a next turn does.
    (void)prefill(*runner, prompt(11));
    Access::rows(*runner, kTokens + 11, 30);
    same(lastRow(*runner), 40, "a prompt of 30 rows behind 11");
    if (exactDecode) return;
    std::cout << close << " decoded rows in front of a tie, largest logit difference " << largest << "\n";
    EXPECT_LT(largest, 1e-4f);
    EXPECT_GE(close, 30);
}
INSTANTIATE_TEST_SUITE_P(Models, CUDADeepSeekV41Bytes, ::testing::Combine(::testing::Values(DEEPSEEK41_TINY_MODEL_BF16, DEEPSEEK41_TINY_MODEL_Q8_0), ::testing::Values(1, 2, 3, 7, 32, 64)),
                         [](const auto &info) { return std::string(std::get<0>(info.param) == std::string(DEEPSEEK41_TINY_MODEL_Q8_0) ? "Q8_0_C" : "BF16_C") + std::to_string(std::get<1>(info.param)); });

/** @brief Saved conversations: the bytes of a full read for every split of a prompt, for any order of requests, and by replaying the graphs that exist. */
class CUDADeepSeekV41Conversations : public ::testing::TestWithParam<const char *>
{
};
TEST_P(CUDADeepSeekV41Conversations, GiveTheBytesOfAFullRead)
{
    struct Collect
    {
        Collect() { ::setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1); mutableDebugEnv().runtime_debug.gpu_graph_kernel_inventory = true; PerfStatsCollector::reset(); }
        ~Collect() { ::unsetenv("LLAMINAR_PERF_STATS_SUMMARY"); mutableDebugEnv().runtime_debug.gpu_graph_kernel_inventory = false; }
    } collect;
    const auto count = [](const std::string &domain, const std::string &name) {
        double sum = 0;
        for (const auto &record : PerfStatsCollector::snapshot({}))
            if (record.domain == domain && record.name == name) sum += record.value;
        return sum;
    };
    mutableDebugEnv().execution.prefill_graph_bucket_sizes = {2, 8};
    const auto runner = makeRunner(GetParam(), DeviceId::cuda(0), 4);
    DeepSeekV41Conversations conversations(*runner, [&] { return lastRow(*runner); }, prompt(kLength), kVocab);
    (void)conversations.fromTheStart(prompt(21), 2);
    (void)conversations.fromTheStart(prompt(2), 2);
    (void)conversations.fromTheStart(prompt(11), 2);
    const auto captured = count("gpu_graph_inventory", "kernel_nodes");
    ASSERT_GT(captured, 0);
    std::vector<int> saved(24), more(20);
    std::iota(saved.begin(), saved.end(), 1);
    std::iota(more.begin(), more.end(), 1);
    conversations.continueEvery(saved, more, 3);
    conversations.expectOnlyWholePrompts(13, 6);
    conversations.expectOnlyWholePrompts(3, 1);
    conversations.expectConversationsToShare(4, 9, 6);
    conversations.expectAnyOrderToGiveTheSameBytes({1, 3, 5, 8, 9, 14, 22, 31, 44, 57}, 4, 300, 1);
    for (const int shared : {2, 7, 8, 9, 13, 21}) conversations.expectConversationsToShareTheirBeginning(shared, 11);
    std::cout << conversations.compared << " requests compared, " << count("prefix_cache", "slot_restores") << " restored, " << count("prefix_cache", "slot_saves") << " saved" << std::endl;
    EXPECT_EQ(count("gpu_graph_inventory", "kernel_nodes"), captured) << "a continued request captured a graph";

    // A prompt that is saved as a whole computes nothing: the card holds the state that stood behind it before the answer.
    conversations.forget();
    (void)conversations.ask(prompt(23), 0);
    const auto before = State::take(*runner, 23);
    (void)conversations.ask(conversations.prompt(40, 1), 5);
    const auto schedules = count("prefix_cache", "slot_restores");
    (void)conversations.ask(prompt(23), 0);
    EXPECT_EQ(conversations.reused(), 23);
    EXPECT_EQ(count("prefix_cache", "slot_restores"), schedules + 1);
    const auto after = State::take(*runner, 23);
    const DeepSeekV41StateLayout layout(DeepSeekV41MemoryGeometry::fromConfig(State::model(*runner)), kContext);
    for (const auto id : {BufferId::DSV41_RING, BufferId::DSV41_CARRY_KV, BufferId::DSV41_CARRY_SCORE, BufferId::DSV41_TOKEN_HISTORY}) EXPECT_EQ(before.banks.at(id), after.banks.at(id)) << bufferIdName(id);
    for (const auto id : {BufferId::DSV41_KV_POOL, BufferId::DSV41_INDEX_POOL})
        for (std::size_t source = 0; source < layout.sources(); ++source)
        {
            const bool kv = id == BufferId::DSV41_KV_POOL;
            const auto begin = kv ? layout.kvPoolOffset(source) : layout.indexPoolOffset(source);
            const auto row = static_cast<std::size_t>(kv ? layout.geometry().compressedFormat().bytes() : layout.geometry().indexFormat().bytes());
            EXPECT_EQ(std::memcmp(before.banks.at(id).data() + begin * 4, after.banks.at(id).data() + begin * 4, row * static_cast<std::size_t>(23 / layout.ratio(source))), 0) << bufferIdName(id) << " " << source;
        }
    // The saved conversations outlive a request that fails.
    runner->clearCache();
    EXPECT_FALSE(runner->prefill(std::vector<std::int32_t>(kContext + 1, 1)));
    (void)conversations.ask(prompt(30), 0);
    EXPECT_EQ(conversations.reused(), 23);
}
INSTANTIATE_TEST_SUITE_P(Models, CUDADeepSeekV41Conversations, ::testing::Values(DEEPSEEK41_TINY_MODEL_BF16, DEEPSEEK41_TINY_MODEL_Q8_0),
                         [](const auto &info) { return std::string(info.index ? "Q8_0" : "BF16"); });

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

    // Last chunk of 21 rows: five live rows in a graph for eight, behind an open transaction, with the head. The widest wave of a tiny grid
    // has four tiles for every row, and a dense tile holds more rows than the chunk has, so a grid for eight rows would have 32 blocks.
    std::cout << "blocks of the last chunk:";
    for (int i = 0; i < 2 * kLayers + 3; ++i) std::cout << " " << blocks[i];
    std::cout << "\n";
    EXPECT_EQ(blocks[0], 0) << "the rows were asked for by the chunk before";
    EXPECT_EQ(blocks[1], 5) << "one block receives the table rows of one token";
    for (int l = 0; l < kLayers; ++l)
    {
        EXPECT_EQ(blocks[2 + 2 * l], 4 * inputRows(l, 5, 0)) << "pre grid " << l;
        EXPECT_EQ(blocks[3 + 2 * l], 4 * inputRows(l + 1, 5, 0)) << "post grid " << l;
    }
    EXPECT_EQ(blocks[2 + 2 * kLayers], 1) << "the head reads one row";
}
