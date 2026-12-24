/**
 * @file Test__CUDADeepSeekV4NextNInput.cpp
 * @brief Replay captured NextN row selection, joint input, carry and proposal publication without a model.
 *
 * One captured append serves every live count, including none and the first
 * token of a sequence. The CPU join is the arithmetic oracle; its reductions
 * run in another order, so values are compared within rounding, while row
 * lists, counts, untouched rows and the carry are compared exactly.
 */
#include "backends/cuda/CUDAGraphCapture.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4NextNContext.h"
#include "kernels/cuda/ops/CUDANextNInput.h"
#include "kernels/deepseek4/DeepSeekV4NextNKernels.h"

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

namespace llaminar2::test
{
namespace
{
using namespace deepseek4;
constexpr int kCapacity = 48, kWindow = 16, kHC = 4, kHidden = 512, kVocab = 1000;
constexpr float kEps = 1e-6f, kPoison = -77.f;

/** @brief Turn a CUDA status into a test failure with its reason. */
void check(cudaError_t status) { if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status)); }

/** @brief A host image and its fixed device address. */
template <class T> struct Bank
{
    explicit Bank(std::size_t count, T fill = {}) : host(count, fill) { check(cudaMalloc(reinterpret_cast<void **>(&device), count * sizeof(T))); }
    ~Bank() { (void)cudaFree(device); }
    Bank(const Bank &) = delete;
    Bank &operator=(const Bank &) = delete;
    void push(cudaStream_t s) { check(cudaMemcpyAsync(device, host.data(), host.size() * sizeof(T), cudaMemcpyHostToDevice, s)); }
    std::vector<T> pull(cudaStream_t s) const
    {
        std::vector<T> out(host.size());
        check(cudaMemcpyAsync(out.data(), device, out.size() * sizeof(T), cudaMemcpyDeviceToHost, s));
        check(cudaStreamSynchronize(s));
        return out;
    }
    std::vector<T> host;
    T *device = nullptr;
};

/** @brief One explicit stream, joined before its banks are released. */
struct Lane
{
    Lane() { check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Lane() { (void)cudaStreamSynchronize(stream); (void)cudaStreamDestroy(stream); }
    cudaStream_t stream = nullptr;
};
} // namespace

/** @test Large, small, empty and first-token appends through one capture equal the CPU join. */
TEST(CUDADeepSeekV4NextNInputReplay, CommittedAppendMatchesCPUAcrossLiveCounts)
{
    Lane lane;
    const auto s = lane.stream;
    std::mt19937 random(11);
    std::normal_distribution<float> normal(0.f, 1.f);
    const auto fill = [&](std::vector<float> &v) { std::ranges::generate(v, [&] { return normal(random); }); };
    Bank<float> table(kVocab * kHidden), residuals(kCapacity * kHC * kHidden), carry(kHC * kHidden), embedGain(kHidden), hiddenGain(kHidden);
    Bank<float> joint(kWindow * kHC * 2 * kHidden, kPoison);
    Bank<std::int32_t> count(1), tokens(kCapacity), positions(kCapacity), words(2 * kWindow + 2, -5), rowPositions(kWindow, -5);
    for (auto *b : {&table, &residuals, &carry, &embedGain, &hiddenGain}) { fill(b->host); b->push(s); }
    const CUDANextNRows rows{words.device + 2 * kWindow, words.device, rowPositions.device, words.device + kWindow};
    CUDAGraphCapture graph(s, 0);
    ASSERT_TRUE(graph.beginCapture());
    recordCUDANextNCommittedRows({.count = count.device, .tokens = tokens.device, .positions = positions.device, .capacity = kCapacity,
        .window = kWindow, .contextLimit = 4096, .vocab = kVocab}, rows, kHC, s);
    recordCUDANextNJoin({.rows = rows, .capacity = kWindow, .counted = true, .hidden = kHidden, .hc = kHC, .vocab = kVocab, .normEps = kEps,
        .embeddingSource = table.device, .sourceType = TensorType::FP32, .packedLayout = {}, .tables = {}, .leading = carry.device,
        .residuals = residuals.device, .embeddingGain = embedGain.device, .hiddenGain = hiddenGain.device, .output = joint.device}, s);
    recordCUDANextNCarry(count.device, kCapacity, residuals.device, carry.device, kHC * kHidden, s);
    ASSERT_TRUE(graph.endCapture());
    ASSERT_TRUE(graph.instantiate());
    EXPECT_EQ(graph.loweredLiveLaunchSiteCount(), 2u) << "only the join and the carry have device-selected grids";

    const auto width = static_cast<std::size_t>(kHC) * kHidden;
    for (const auto &[live, first] : {std::pair{40, 0}, {3, 40}, {0, 43}, {1, 43}, {16, 44}, {17, 60}, {1, 0}, {5, 0}, {48, 900}})
    {
        SCOPED_TRACE(live);
        count.host[0] = live;
        for (int i = 0; i < kCapacity; ++i)
        {
            tokens.host[i] = i < live ? static_cast<int>(random() % kVocab) : -9;
            positions.host[i] = i < live ? first + i : -9;
        }
        fill(residuals.host);
        std::ranges::fill(joint.host, kPoison);
        count.push(s); tokens.push(s); positions.push(s); residuals.push(s); joint.push(s);
        ASSERT_TRUE(graph.launch());
        const auto gotWords = words.pull(s), gotPositions = rowPositions.pull(s);
        const auto gotJoint = joint.pull(s), gotCarry = carry.pull(s);

        int begin = std::max(0, live - kWindow);
        if (live && first + begin == 0) ++begin;
        const int expectedRows = live - begin;
        ASSERT_EQ(gotWords[2 * kWindow], expectedRows);
        ASSERT_EQ(gotWords[2 * kWindow + 1], expectedRows * kHC);
        std::vector<float> expected(joint.host.size(), kPoison);
        for (int r = 0; r < expectedRows; ++r)
        {
            const int source = begin + r;
            ASSERT_EQ(gotWords[r], tokens.host[source]);
            ASSERT_EQ(gotPositions[r], first + source - 1);
            ASSERT_EQ(gotWords[kWindow + r], source - 1);
            const std::int32_t position = first + source - 1;
            const float *residual = source ? residuals.host.data() + (source - 1) * width : carry.host.data();
            runCPUDeepSeekV4NextNJoin({.rows = 1, .hc = kHC, .hidden = kHidden, .normEps = kEps, .positions = &position,
                .embedding = table.host.data() + static_cast<std::size_t>(tokens.host[source]) * kHidden, .leading = nullptr,
                .residuals = residual, .embeddingGain = embedGain.host.data(), .hiddenGain = hiddenGain.host.data(),
                .output = expected.data() + r * 2 * width});
        }
        for (std::size_t i = 0; i < expected.size(); ++i)
            ASSERT_NEAR(gotJoint[i], expected[i], i < expectedRows * 2 * width ? 2e-5f : 0.f) << i;
        if (live) std::copy_n(residuals.host.data() + (live - 1) * width, width, carry.host.data());
        ASSERT_EQ(gotCarry, carry.host) << "the carry must be the last committed residual, or unchanged";
    }
}

/** @test The captured context read has the bits of the general projection and read for every live count, and leaves the other rows alone. */
TEST(CUDADeepSeekV4NextNInputReplay, ContextReadEqualsGeneralKernelsAcrossLiveCounts)
{
    Lane lane;
    const auto s = lane.stream;
    const auto general = createCUDADeepSeekV4Kernels();
    ASSERT_NE(general, nullptr);
    constexpr int rows = 40; // More than two tiles of the general projection.
    const auto width = static_cast<std::size_t>(kHC) * kHidden;
    std::mt19937 random(23);
    std::normal_distribution<float> normal(0.f, 1.f);
    const auto fill = [&](std::vector<float> &v, float scale) { std::ranges::generate(v, [&] { return scale * normal(random); }); };
    Bank<float> weights(kHC * width), trunk(rows * width), scale(3, 0.5f), base(kHC), gain(kHidden);
    Bank<std::uint16_t> narrow(kHC * width);
    fill(weights.host, 0.02f); fill(trunk.host, 1.f); fill(base.host, 0.1f); fill(gain.host, 1.f);
    std::ranges::generate(narrow.host, [&] { return static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(0.02f * normal(random)) >> 16); });
    for (auto *b : {&weights, &trunk, &scale, &base, &gain}) b->push(s);
    narrow.push(s);
    Bank<std::int32_t> count(1);
    for (const auto format : {WeightFormat::FP32, WeightFormat::BF16})
    {
        SCOPED_TRACE(static_cast<int>(format));
        Bank<float> mixes(rows * kHC, kPoison), output(rows * kHidden, kPoison), wantedMixes(rows * kHC, kPoison), wantedOutput(rows * kHidden, kPoison);
        const auto projection = [&](Bank<float> &to) {
            return GroupedProjectionArgs{.extent = {rows, count.device}, .groups = 1, .rank = kHC, .groupWidth = static_cast<int>(width), .format = format,
                .weight = format == WeightFormat::FP32 ? static_cast<const void *>(weights.device) : narrow.device, .input = trunk.device, .output = to.device};
        };
        const auto read = [&](Bank<float> &mixed, Bank<float> &to) {
            return HCReadArgs{.extent = {rows, count.device}, .hc = kHC, .hidden = kHidden, .head = true, .normEps = kEps, .hcEps = kEps, .sinkhornIters = 5,
                .trunk = trunk.device, .mixes = mixed.device, .scale = scale.device, .base = base.device, .gain = gain.device, .outputEps = kEps, .output = to.device};
        };
        CUDAGraphCapture graph(s, 0);
        ASSERT_TRUE(graph.beginCapture());
        recordCUDADeepSeekV4NextNContextRead(projection(mixes), read(mixes, output), s);
        ASSERT_TRUE(graph.endCapture());
        ASSERT_TRUE(graph.instantiate());
        for (const int live : {40, 1, 0, 2, 6, 16, 17, 3})
        {
            SCOPED_TRACE(live);
            count.host[0] = live;
            count.push(s);
            for (auto *b : {&mixes, &output, &wantedMixes, &wantedOutput}) b->push(s);
            ASSERT_TRUE(graph.launch());
            general->groupedProjection(projection(wantedMixes), s);
            general->hcRead(read(wantedMixes, wantedOutput), s);
            const auto gotMixes = mixes.pull(s), gotOutput = output.pull(s), expectedMixes = wantedMixes.pull(s), expectedOutput = wantedOutput.pull(s);
            ASSERT_EQ(std::memcmp(gotMixes.data(), expectedMixes.data(), gotMixes.size() * sizeof(float)), 0);
            ASSERT_EQ(std::memcmp(gotOutput.data(), expectedOutput.data(), gotOutput.size() * sizeof(float)), 0);
            for (std::size_t i = 0; i < gotMixes.size(); ++i) ASSERT_EQ(gotMixes[i] == kPoison, i >= std::size_t(live) * kHC) << i;
            for (std::size_t i = 0; i < gotOutput.size(); ++i) ASSERT_EQ(gotOutput[i] == kPoison, i >= std::size_t(live) * kHidden) << i;
        }
    }
}

/** @test Steps chain through the realized proposal, and confidence equals the winner's log-odds. */
TEST(CUDADeepSeekV4NextNInputReplay, StepRowsAndProposalPublication)
{
    Lane lane;
    const auto s = lane.stream;
    constexpr int steps = 3, large = 129280;
    Bank<std::int32_t> frontier(1), anchor(1), proposals(steps, -1), support(steps, -1), winner(1), words(2 * kWindow + 2, -5), position(1, -5);
    Bank<float> logits(large), top(1), partials(CUDANextNProposal{.vocab = large}.partialCount()), mass(steps, -1.f), confidence(steps, -1.f);
    Bank<std::uint32_t> ring(5000), pending(5000, 1u);
    std::mt19937 random(5);
    std::ranges::generate(ring.host, [&] { return static_cast<std::uint32_t>(random()); });
    ring.push(s); pending.push(s); proposals.push(s); support.push(s); mass.push(s); confidence.push(s);
    frontier.host[0] = 77; anchor.host[0] = 12; frontier.push(s); anchor.push(s);
    const CUDANextNRows rows{words.device + 2 * kWindow, words.device, position.device, words.device + kWindow};
    recordCUDANextNRingCopy(ring.device, pending.device, ring.host.size() * 4, s);
    EXPECT_EQ(pending.pull(s), ring.host);
    int previous = anchor.host[0];
    for (int step = 0; step < steps; ++step)
    {
        recordCUDANextNStepRow({.frontier = frontier.device, .anchor = anchor.device, .proposals = proposals.device, .step = step,
            .contextLimit = 4096, .vocab = large}, rows, kHC, s);
        const auto w = words.pull(s);
        EXPECT_EQ(w[0], previous);
        EXPECT_EQ(w[kWindow], step ? 0 : -1);
        EXPECT_EQ(w[2 * kWindow], 1);
        EXPECT_EQ(w[2 * kWindow + 1], kHC);
        EXPECT_EQ(position.pull(s)[0], 76 + step);
        std::normal_distribution<float> normal(0.f, 2.f);
        std::ranges::generate(logits.host, [&] { return normal(random); });
        winner.host[0] = 1 + static_cast<int>(random() % (large - 1));
        logits.host[winner.host[0]] = 14.f + step;
        top.host[0] = logits.host[winner.host[0]];
        logits.push(s); winner.push(s); top.push(s);
        recordCUDANextNProposal({.step = step, .vocab = large, .supportStride = 1, .logits = logits.device, .winner = winner.device,
            .winnerLogit = top.device, .partials = partials.device, .support = support.device, .proposals = proposals.device,
            .probability = mass.device, .confidence = confidence.device}, s);
        double others = 0;
        for (int t = 0; t < large; ++t)
            if (t != winner.host[0]) others += std::exp(static_cast<double>(logits.host[t]) - top.host[0]);
        EXPECT_NEAR(confidence.pull(s)[step], -std::log(others), 1e-4);
        EXPECT_EQ(proposals.pull(s)[step], winner.host[0]);
        EXPECT_EQ(support.pull(s)[step], winner.host[0]);
        EXPECT_EQ(mass.pull(s)[step], 1.f);
        previous = winner.host[0];
    }
}
} // namespace llaminar2::test
