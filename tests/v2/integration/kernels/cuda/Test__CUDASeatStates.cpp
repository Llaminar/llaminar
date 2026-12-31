/**
 * @file Test__CUDASeatStates.cpp
 * @brief Recurrent kernels with state by seat give each request the bytes of its run alone.
 *
 * Every shape of a serving step is captured once: one token of n requests, and a chunk of one request. The
 * list of seats is device data and changes between launches. Outputs and states must equal those of the
 * same kernels with one request and one state, and seats that are not in the list must not change.
 */
#include "kernels/common/SeatStateScope.h"
#include "kernels/cuda/gdn/CUDAGatedDeltaNet.h"
#include "kernels/cuda/gdn/CUDAShortConvolution.h"
#include "kernels/cuda/serving/CUDAServingDrafts.h"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cstring>
#include <functional>
#include <tuple>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
using namespace llaminar2;

void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }
struct Floats
{
    float *device = nullptr;
    std::size_t count;
    explicit Floats(std::size_t n) : count(n) { check(cudaMalloc(&device, n * sizeof(float))); check(cudaMemset(device, 0, n * sizeof(float))); }
    ~Floats() { cudaFree(device); }
    Floats(const Floats &) = delete;
    Floats &operator=(const Floats &) = delete;
    void write(const std::vector<float> &v, std::size_t at = 0) { check(cudaMemcpy(device + at, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice)); }
    std::vector<float> read(std::size_t at, std::size_t n) const { std::vector<float> v(n); check(cudaMemcpy(v.data(), device + at, n * sizeof(float), cudaMemcpyDeviceToHost)); return v; }
};
bool same(const std::vector<float> &a, const std::vector<float> &b) { return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0; }

/** @brief Requests in the body, and rows of each. */
struct Shape { int requests, rows; };
std::string nameOf(const testing::TestParamInfo<Shape> &i) { return "n" + std::to_string(i.param.requests) + "_rows" + std::to_string(i.param.rows); }

class Test__CUDASeatStates : public testing::TestWithParam<Shape>
{
protected:
    static constexpr int kSeats = 7, kHeads = 4, kKey = 64, kValue = 128, kWidth = kHeads * (2 * kKey + kValue), kKernel = 4;
    Shape s = GetParam();
    cudaStream_t stream{};
    std::mt19937 random{17};
    int rows = s.requests * s.rows;

    void SetUp() override { check(cudaStreamCreate(&stream)); }
    void TearDown() override { cudaStreamDestroy(stream); }
    /** @brief Launch a kernel that another file defines. */
    template <class... Arguments> void launchKernel(const void *kernel, dim3 grid, Arguments... arguments)
    {
        void *all[]{&arguments...};
        check(cudaLaunchKernel(kernel, grid, dim3(cuda::serving::kSettleLanes), all, 0, stream));
    }
    std::vector<float> normal(std::size_t n, float sigma = 1.0f)
    {
        std::normal_distribution<float> d(0.0f, sigma);
        std::vector<float> v(n);
        for (auto &x : v) x = d(random);
        return v;
    }
    using Launch = std::function<bool(int requests, std::size_t first_row, float *output, float *states)>;
    /**
     * @param launch Records the kernels for some requests from a row on; states start at the given address.
     * @param row_floats Output of one row. @param state_floats State of one request.
     */
    void compare(const Launch &launch, std::size_t row_floats, std::size_t state_floats)
    {
        const auto start = normal(kSeats * state_floats);
        Floats states(kSeats * state_floats), alone_state(state_floats), output(rows * row_floats), alone_output(rows * row_floats);
        std::uint32_t *seats = nullptr;
        check(cudaMalloc(&seats, s.requests * sizeof(std::uint32_t)));
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        bool recorded = false;
        { const SeatStateScope scope(seats); recorded = launch(s.requests, 0, output.device, states.device); }
        check(cudaStreamEndCapture(stream, &graph));
        ASSERT_TRUE(recorded);
        ASSERT_EQ(SeatStateScope::seats(), nullptr);
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 4; ++replay)
        {
            std::vector<std::uint32_t> order(kSeats);
            for (int i = 0; i < kSeats; ++i) order[i] = i;
            std::shuffle(order.begin(), order.end(), random);
            order.resize(s.requests);
            check(cudaMemcpy(seats, order.data(), order.size() * sizeof(std::uint32_t), cudaMemcpyHostToDevice));
            states.write(start);
            check(cudaGraphLaunch(exec, stream));
            check(cudaStreamSynchronize(stream));
            for (int i = 0; i < s.requests; ++i)
            {
                const std::vector<float> own(start.begin() + order[i] * state_floats, start.begin() + (order[i] + 1) * state_floats);
                alone_state.write(own);
                const std::size_t first = std::size_t(i) * s.rows;
                ASSERT_TRUE(launch(1, first, alone_output.device + first * row_floats, alone_state.device));
                check(cudaStreamSynchronize(stream));
                EXPECT_TRUE(same(output.read(first * row_floats, s.rows * row_floats), alone_output.read(first * row_floats, s.rows * row_floats)))
                    << "output of request " << i << " in seat " << order[i];
                const auto after = states.read(order[i] * state_floats, state_floats);
                EXPECT_TRUE(same(after, alone_state.read(0, state_floats))) << "state in seat " << order[i];
                EXPECT_FALSE(same(after, own)) << "the state did not advance";
            }
            for (std::uint32_t seat = 0; seat < kSeats; ++seat)
                if (std::ranges::find(order, seat) == order.end())
                    EXPECT_TRUE(same(states.read(seat * state_floats, state_floats), {start.begin() + seat * state_floats, start.begin() + (seat + 1) * state_floats}))
                        << "seat " << seat << " has no request in this step";
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        check(cudaFree(seats));
    }
};

TEST_P(Test__CUDASeatStates, ShortConvolution)
{
    const Floats input(std::size_t(rows) * kWidth), weight(kWidth * kKernel);
    const_cast<Floats &>(input).write(normal(input.count));
    const_cast<Floats &>(weight).write(normal(weight.count, 0.5f));
    compare([&](int requests, std::size_t first, float *output, float *states) {
        const float *from = input.device + first * kWidth;
        return requests == 1
            ? cudaGDN_short_conv1d(from, weight.device, nullptr, output, states, states, s.rows, kWidth, kKernel, true, nullptr, 0, 0, 0, stream)
            : cudaGDN_short_conv1d_batched(from, weight.device, nullptr, output, states, states, requests, s.rows, kWidth, kKernel, true, nullptr, nullptr, 0, 0, 0, stream);
    }, kWidth, std::size_t(kWidth) * (kKernel - 1));
}

TEST_P(Test__CUDASeatStates, Recurrence)
{
    const std::size_t qk = kHeads * kKey, v = kHeads * kValue;
    const auto keep_q = normal(rows * qk), keep_k = normal(rows * qk), keep_a = normal(std::size_t(rows) * kHeads), keep_b = normal(std::size_t(rows) * kHeads);
    Floats Q(rows * qk), K(rows * qk), V(rows * v), alpha(std::size_t(rows) * kHeads), beta(std::size_t(rows) * kHeads), a_log(kHeads), bias(kHeads);
    V.write(normal(rows * v)); a_log.write(normal(kHeads, 0.2f)); bias.write(normal(kHeads, 0.2f));
    // Every row of every request is live. Allocated here: a recording must not allocate.
    int *lengths = nullptr;
    const std::vector<int> full(kSeats, s.rows);
    check(cudaMalloc(&lengths, full.size() * sizeof(int)));
    check(cudaMemcpy(lengths, full.data(), full.size() * sizeof(int), cudaMemcpyHostToDevice));
    // Longer chunks prepare their input in place, so a second launch would find it changed.
    Floats q0(Q.count), k0(K.count), a0(alpha.count), b0(beta.count);
    q0.write(keep_q); k0.write(keep_k); a0.write(keep_a); b0.write(keep_b);
    compare([&](int requests, std::size_t first, float *output, float *states) {
        const std::size_t n = std::size_t(requests) * s.rows;
        for (const auto &[to, from, width] : {std::tuple{&Q, &q0, qk}, {&K, &k0, qk}, {&alpha, &a0, std::size_t(kHeads)}, {&beta, &b0, std::size_t(kHeads)}})
            check(cudaMemcpyAsync(to->device + first * width, from->device + first * width, n * width * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        return cudaGDN_chunk_forward_batched_effective(Q.device + first * qk, K.device + first * qk, V.device + first * v, alpha.device + first * kHeads,
            beta.device + first * kHeads, a_log.device, bias.device, output, states, states, static_cast<int>(n), requests, s.rows, kHeads, kKey, kValue, true,
            lengths, nullptr, 0, 0, 0, stream);
    }, v, std::size_t(kHeads) * kKey * kValue);
    check(cudaFree(lengths));
}

/** @brief One token of each request, straight from the merged projection. */
class Test__CUDASeatStatesMerged : public Test__CUDASeatStates {};
TEST_P(Test__CUDASeatStatesMerged, RecurrenceOverMergedRows)
{
    Floats merged(std::size_t(rows) * kWidth), alpha(std::size_t(rows) * kHeads), beta(std::size_t(rows) * kHeads), a_log(kHeads), bias(kHeads);
    merged.write(normal(merged.count)); alpha.write(normal(alpha.count)); beta.write(normal(beta.count)); a_log.write(normal(kHeads, 0.2f)); bias.write(normal(kHeads, 0.2f));
    for (const auto layout : {GDNRecurrenceStateLayout::KeyMajorValueContiguous, GDNRecurrenceStateLayout::ValueMajorKeyContiguous})
        compare([&](int requests, std::size_t first, float *output, float *states) {
            return gdn::launchCUDAMergedRecurrence({.rows = DeviceRequestRowRanges::fullyActiveRequests(requests, s.rows), .key_heads = kHeads, .value_heads = kHeads,
                .key_width = kKey, .value_width = kValue, .global_value_offset = 0, .use_qk_l2norm = true, .merged = merged.device + first * kWidth,
                .alpha = alpha.device + first * kHeads, .beta_raw = beta.device + first * kHeads, .A_log = a_log.device, .dt_bias = bias.device, .output = output,
                .initial_state = states, .updated_state = states, .snapshots = nullptr, .snapshot_stride_floats = 0, .max_snapshot_rows = 0,
                .recurrence_layout = layout}, stream);
        }, std::size_t(kHeads) * kValue, std::size_t(kHeads) * kKey * kValue);
}

/** @brief A few tokens at once give the outputs and the state of the same tokens one after another. */
TEST_P(Test__CUDASeatStatesMerged, RowsOfAPieceAreThoseOfSingleTokens)
{
    const std::size_t value = std::size_t(kHeads) * kValue, state = value * kKey;
    Floats merged(std::size_t(rows) * kWidth), alpha(std::size_t(rows) * kHeads), beta(alpha.count), a_log(kHeads), bias(kHeads);
    merged.write(normal(merged.count)); alpha.write(normal(alpha.count)); beta.write(normal(beta.count)); a_log.write(normal(kHeads, 0.2f)); bias.write(normal(kHeads, 0.2f));
    const auto start = normal(state);
    Floats together(rows * value), single(rows * value), a(state), b(state);
    a.write(start); b.write(start);
    const auto run = [&](std::size_t first, int count, float *output, float *states) {
        return gdn::launchCUDAMergedRecurrence({.rows = DeviceRequestRowRanges::fullyActiveRequests(1, count), .key_heads = kHeads, .value_heads = kHeads,
            .key_width = kKey, .value_width = kValue, .global_value_offset = 0, .use_qk_l2norm = true, .merged = merged.device + first * kWidth,
            .alpha = alpha.device + first * kHeads, .beta_raw = beta.device + first * kHeads, .A_log = a_log.device, .dt_bias = bias.device,
            .output = output + first * value, .initial_state = states, .updated_state = states, .snapshots = nullptr, .snapshot_stride_floats = 0,
            .max_snapshot_rows = 0, .recurrence_layout = GDNRecurrenceStateLayout::KeyMajorValueContiguous}, stream);
    };
    ASSERT_TRUE(run(0, s.rows, together.device, a.device));
    for (int row = 0; row < s.rows; ++row) ASSERT_TRUE(run(row, 1, single.device, b.device));
    check(cudaStreamSynchronize(stream));
    EXPECT_TRUE(same(together.read(0, s.rows * value), single.read(0, s.rows * value)));
    EXPECT_TRUE(same(a.read(0, state), b.read(0, state)));
}

/**
 * @brief Rows that may not count: a body leaves the states alone, and then those are applied that count.
 *
 * Outputs, states and hidden rows have the bytes of single tokens, for each number of rows that count and every order of
 * seats. The graph is recorded once.
 */
class Test__CUDADraftRows : public Test__CUDASeatStates {};
TEST_P(Test__CUDADraftRows, WhatCountsEqualsSingleTokens)
{
    constexpr int kHidden = 640;
    // The second one is Qwen3.5-35B-A3B: two value heads share a query and a key.
    struct Model { int heads, key_heads, key, value; };
    for (const Model model : {Model{4, 4, 64, 128}, {32, 16, 128, 128}})
    {
    SCOPED_TRACE(std::to_string(model.heads) + " heads");
    const int kHeads = model.heads, kKey = model.key, kValue = model.value, kWidth = 2 * model.key_heads * kKey + kHeads * kValue;
    const std::size_t value = std::size_t(kHeads) * kValue, matrix = value * kKey, history = std::size_t(kWidth) * (kKernel - 1);
    const int trace_floats = serving_drafts::recurrenceTraceFloats(kKey, kValue);
    Floats input(std::size_t(rows) * kWidth), weight(kWidth * kKernel), alpha(std::size_t(rows) * kHeads), beta(alpha.count), a_log(kHeads), bias(kHeads);
    input.write(normal(input.count)); weight.write(normal(weight.count, 0.5f)); alpha.write(normal(alpha.count)); beta.write(normal(beta.count));
    a_log.write(normal(kHeads, 0.2f)); bias.write(normal(kHeads, 0.2f));
    Floats hidden(std::size_t(rows) * kHidden), pending(std::size_t(kSeats) * kHidden), drafted(pending.count), pairs(hidden.count);
    hidden.write(normal(hidden.count));
    for (const auto layout : {GDNRecurrenceStateLayout::KeyMajorValueContiguous, GDNRecurrenceStateLayout::ValueMajorKeyContiguous})
    {
        Floats states(kSeats * matrix), inputs(kSeats * history), convolved(input.count), output(rows * value), trace(std::size_t(rows) * kHeads * trace_floats), kept(input.count);
        const auto start_states = normal(states.count), start_inputs = normal(inputs.count), start_pending = normal(pending.count);
        const auto convolve = [&](int requests, int count, const float *from, float *to, float *state, float *rows_kept) {
            return cudaGDN_short_conv1d_batched(from, weight.device, nullptr, to, state, state, requests, count, kWidth, kKernel, true, nullptr, nullptr, 0, 0, 0, stream, rows_kept);
        };
        const auto recur = [&](int requests, int count, std::size_t first, const float *merged, float *to, float *state, float *rows_kept) {
            return gdn::launchCUDAMergedRecurrence({.rows = DeviceRequestRowRanges::fullyActiveRequests(requests, count), .key_heads = model.key_heads, .value_heads = kHeads,
                .key_width = kKey, .value_width = kValue, .global_value_offset = 0, .use_qk_l2norm = true, .merged = merged, .alpha = alpha.device + first * kHeads,
                .beta_raw = beta.device + first * kHeads, .A_log = a_log.device, .dt_bias = bias.device, .output = to, .initial_state = state, .updated_state = state,
                .snapshots = nullptr, .snapshot_stride_floats = 0, .max_snapshot_rows = 0, .recurrence_layout = layout, .trace = rows_kept}, stream);
        };
        serving_step::Window *window = nullptr;
        serving_drafts::TracedState *traced = nullptr;
        check(cudaMalloc(&window, sizeof(*window)));
        check(cudaMalloc(&traced, 2 * sizeof(*traced)));
        serving_drafts::TracedState of[2]{
            {states.device, trace.device, matrix, 0, kHeads, kKey, kValue, 0, 0, layout == GDNRecurrenceStateLayout::KeyMajorValueContiguous},
            {inputs.device, kept.device, history, 0, 0, 0, 0, kWidth, kKernel - 1, 0}};
        of[1].first_block = serving_drafts::blocksOf(of[0]);
        check(cudaMemcpy(traced, of, sizeof(of), cudaMemcpyHostToDevice));
        const serving_drafts::DraftBinding binding{.hidden = hidden.device, .predicted = nullptr, .pending = pending.device, .drafted = drafted.device, .pairs = pairs.device,
            .width = kHidden, .state_count = 2, .blocks = of[1].first_block + serving_drafts::blocksOf(of[1]), .states = traced};
        serving_step::Window plan{};
        plan.settled = s.requests;
        plan.width = plan.settle_width = s.rows;
        plan.settles_states = 1;
        cudaGraph_t graph{};
        cudaGraphExec_t exec{};
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        bool recorded = false;
        {
            const SeatStateScope scope(window->owner, true);
            recorded = convolve(s.requests, s.rows, input.device, convolved.device, inputs.device, kept.device) &&
                recur(s.requests, s.rows, 0, convolved.device, output.device, states.device, trace.device);
        }
        check(cuda::serving::recordPairs(window, binding, cuda::serving::PairSource::Model, rows, stream));
        launchKernel(cuda::serving::settleKernel(), dim3(cuda::serving::settleBlocks(plan, binding), s.requests), window, binding);
        check(cudaStreamEndCapture(stream, &graph));
        ASSERT_TRUE(recorded);
        check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int replay = 0; replay < 2 * s.rows + 2; ++replay)
        {
            std::vector<std::uint32_t> order(kSeats);
            for (int i = 0; i < kSeats; ++i) order[i] = i;
            std::shuffle(order.begin(), order.end(), random);
            for (int i = 0; i < s.requests; ++i)
            {
                plan.owner[i] = plan.settle_seat[i] = order[i];
                plan.settle_row[i] = i * s.rows + (replay < s.rows ? replay : random() % s.rows);
            }
            check(cudaMemcpy(window, &plan, sizeof(plan), cudaMemcpyHostToDevice));
            states.write(start_states); inputs.write(start_inputs); pending.write(start_pending);
            check(cudaGraphLaunch(exec, stream));
            check(cudaStreamSynchronize(stream));
            const auto rows_out = output.read(0, output.count), rows_hidden = hidden.read(0, hidden.count), rows_pairs = pairs.read(0, pairs.count);
            for (int seat = 0, i; seat < kSeats; ++seat)
            {
                i = static_cast<int>(std::ranges::find(order, static_cast<std::uint32_t>(seat)) - order.begin());
                const auto part = [&](const std::vector<float> &v, std::size_t n, std::size_t at) { return std::vector<float>(v.begin() + at * n, v.begin() + (at + 1) * n); };
                if (i >= s.requests)
                {
                    EXPECT_TRUE(same(states.read(seat * matrix, matrix), part(start_states, matrix, seat)));
                    EXPECT_TRUE(same(inputs.read(seat * history, history), part(start_inputs, history, seat)));
                    EXPECT_TRUE(same(pending.read(seat * kHidden, kHidden), part(start_pending, kHidden, seat)));
                    continue;
                }
                SCOPED_TRACE("seat " + std::to_string(seat) + ", " + std::to_string(plan.settle_row[i] % s.rows + 1) + " of " + std::to_string(s.rows) + " rows count");
                Floats state(matrix), remembered(history), one(kWidth), single(value);
                state.write(part(start_states, matrix, seat)); remembered.write(part(start_inputs, history, seat));
                std::uint32_t *zero = nullptr;
                check(cudaMalloc(&zero, sizeof(*zero)));
                check(cudaMemset(zero, 0, sizeof(*zero)));
                const SeatStateScope scope(zero);
                std::vector<float> kept_state, kept_inputs;
                for (int row = i * s.rows; row < (i + 1) * s.rows; ++row)
                {
                    ASSERT_TRUE(convolve(1, 1, input.device + std::size_t(row) * kWidth, one.device, remembered.device, nullptr));
                    ASSERT_TRUE(recur(1, 1, row, one.device, single.device, state.device, nullptr));
                    check(cudaStreamSynchronize(stream));
                    EXPECT_TRUE(same(single.read(0, value), part(rows_out, value, row))) << "output of row " << row;
                    if (row == static_cast<int>(plan.settle_row[i])) { kept_state = state.read(0, matrix); kept_inputs = remembered.read(0, history); }
                    EXPECT_TRUE(same(part(rows_pairs, kHidden, row), row % s.rows ? part(rows_hidden, kHidden, row - 1) : part(start_pending, kHidden, seat))) << "pair of row " << row;
                }
                check(cudaFree(zero));
                EXPECT_TRUE(same(states.read(seat * matrix, matrix), kept_state));
                EXPECT_TRUE(same(inputs.read(seat * history, history), kept_inputs));
                EXPECT_TRUE(same(pending.read(seat * kHidden, kHidden), part(rows_hidden, kHidden, plan.settle_row[i])));
            }
        }
        check(cudaGraphExecDestroy(exec));
        check(cudaGraphDestroy(graph));
        check(cudaFree(window));
        check(cudaFree(traced));
    }
    }
}

const std::vector<Shape> kDecode{{1, 1}, {2, 1}, {3, 1}, {5, 1}, {7, 1}}, kPieces{{1, 2}, {1, 4}, {1, 8}, {1, 16}, {1, 64}, {1, 512}};
INSTANTIATE_TEST_SUITE_P(Tokens, Test__CUDASeatStates, testing::ValuesIn(kDecode), nameOf);
INSTANTIATE_TEST_SUITE_P(Chunks, Test__CUDASeatStates, testing::ValuesIn(kPieces), nameOf);
INSTANTIATE_TEST_SUITE_P(Tokens, Test__CUDASeatStatesMerged, testing::ValuesIn(kDecode), nameOf);
INSTANTIATE_TEST_SUITE_P(Drafts, Test__CUDADraftRows, testing::Values(Shape{1, 2}, Shape{1, 4}, Shape{2, 2}, Shape{3, 3}, Shape{7, 2}, Shape{7, 4}), nameOf);
INSTANTIATE_TEST_SUITE_P(Pieces, Test__CUDASeatStatesMerged, testing::Values(Shape{1, 2}, Shape{1, 4}, Shape{1, 8}, Shape{1, 16}, Shape{3, 4}), nameOf);
} // namespace
