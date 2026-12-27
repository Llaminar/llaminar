/**
 * @file Test__CUDADeepSeekV4DSparkCompactVerifier.cpp
 * @brief Replay independent compact p/q and position-keyed outcomes on native CUDA leaves.
 *
 * Only this diagnostic moves observed values from device to host. It checks
 * retained launch extents too: empty work records no kernel, a smaller leaf
 * never submits capacity rows, and its untouched output remains poisoned.
 */
#include "execution/mtp/MTPVerifierOutcomeGraph.h"
#include "kernels/deepseek4/DeepSeekV4DSparkFullVerifier.h"
#include "kernels/deepseek4/DeepSeekV4DSparkVerifierRandom.h"
#include "../../../utils/FullVocabularyOracle.h"
#include "DeepSeekV4DSparkVerificationReplay.generated.h"
#include "backends/BackendManager.h"
#include "backends/cuda/CUDAGraphCapture.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAParent.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAGreedyTarget.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDACompactTarget.h"
#include "kernels/deepseek4/DeepSeekV4DSparkStatePublication.h"
#include "kernels/deepseek4/DeepSeekV4DSparkDepthPolicy.h"
#include "kernels/deepseek4/DeepSeekV4DSparkCompactVerifier.h"
#include "kernels/deepseek4/DeepSeekV4DSparkGenerationDecision.h"
#include <cmath>
#include <random>
#include <cuda_runtime_api.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <span>
#include <stdexcept>

namespace llaminar2::test
{
namespace
{
using namespace deepseek4;
using Json = nlohmann::json;

/** @brief Fail closed if diagnostic native execution or observation is unavailable. */
void check(cudaError_t status)
{
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

/** @brief Own the exact fixture device extent outside all retained replays. */
template <class T, std::size_t N> class DeviceBuffer
{
public:
    /** @brief Reserve this one test root on the selected native device. */
    DeviceBuffer() { check(cudaMalloc(reinterpret_cast<void **>(&pointer_), N * sizeof(T))); }
    DeviceBuffer(const DeviceBuffer &) = delete;
    /** @brief Retire the root after the observed streams and retained leaves. */
    ~DeviceBuffer() { if (pointer_ && cudaFree(pointer_) != cudaSuccess) std::terminate(); }
    /** @return Stable typed device address, never host-accessible. */
    T *data() const noexcept { return pointer_; }
    /** @brief Publish fixture inputs before launching any retained consumer. */
    void upload(std::span<const T, N> values) const { check(cudaMemcpy(pointer_, values.data(), N * sizeof(T), cudaMemcpyHostToDevice)); }
    /** @return Completed diagnostic readback of this exact test root. */
    std::array<T, N> read() const
    {
        std::array<T, N> out{};
        check(cudaMemcpy(out.data(), pointer_, N * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
private:
    T *pointer_ = nullptr;
};

/** @brief Lexical explicit test stream for every graph definition and its terminal observation. */
struct TestStream
{
    cudaStream_t handle = nullptr;
    /** @brief Make an independent non-default test timeline. */
    TestStream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking)); }
    /** @brief Retire stream only after all retained leaf consumers are gone. */
    ~TestStream() { if (cudaStreamDestroy(handle) != cudaSuccess) std::terminate(); }
};

/** @brief Retain one exact live geometry without recapturing across requests. */
class VerifierLeaf
{
public:
    /** @brief Capture the actual native definition, then prove its submitted block geometry. */
    VerifierLeaf(cudaStream_t stream, int rows, const std::function<void()> &record, bool greedy = false) : stream_(stream)
    {
        check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
        record();
        check(cudaStreamEndCapture(stream_, &graph_));
        std::size_t count = 0;
        check(cudaGraphGetNodes(graph_, nullptr, &count));
        if (count != (greedy ? 3u : rows > 0 ? 1u : 0u)) throw std::logic_error("unexpected native verifier node count");
        if (greedy)
        {
            std::array<cudaGraphNode_t, 3> nodes;
            check(cudaGraphGetNodes(graph_, nodes.data(), &count));
            std::array<std::pair<unsigned, unsigned>, 3> grids;
            for (std::size_t i = 0; i < nodes.size(); ++i)
            {
                cudaKernelNodeParams params{};
                check(cudaGraphKernelNodeGetParams(nodes[i], &params));
                if (params.gridDim.z != 1) throw std::logic_error("unexpected greedy grid depth");
                grids[i] = {params.gridDim.x, params.gridDim.y};
            }
            std::ranges::sort(grids);
            if (grids != std::array{std::pair{1u, 1u}, std::pair{1u, static_cast<unsigned>(rows)},
                                    std::pair{static_cast<unsigned>(rows), 1u}})
                throw std::logic_error("unexpected greedy decision live grids");
        }
        else if (rows > 0)
        {
            cudaGraphNode_t kernel{};
            check(cudaGraphGetNodes(graph_, &kernel, &count));
            cudaKernelNodeParams params{};
            check(cudaGraphKernelNodeGetParams(kernel, &params));
            if (params.gridDim.x != static_cast<unsigned>(rows) || params.gridDim.y != 1 || params.gridDim.z != 1)
                throw std::logic_error("compact-verifier native grid contains inactive work");
        }
        check(cudaGraphInstantiate(&executable_, graph_, 0));
    }
    VerifierLeaf(const VerifierLeaf &) = delete;
    /** @brief Retire the immutable recorded graph family after the last observation. */
    ~VerifierLeaf()
    {
        if (cudaGraphExecDestroy(executable_) != cudaSuccess || cudaGraphDestroy(graph_) != cudaSuccess) std::terminate();
    }
    /** @brief Execute precisely this leaf and join its terminal diagnostic result. */
    void run() const
    {
        check(cudaGraphLaunch(executable_, stream_));
        check(cudaStreamSynchronize(stream_));
    }
private:
    cudaStream_t stream_;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t executable_ = nullptr;
};
} // namespace

TEST(CUDADeepSeekV4DSparkCompactVerifierReplay, OriginalPairLawsAndRetainedLiveGrid)
{
    check(cudaSetDevice(0));
    const auto source = Json::parse(dsv4::kDSparkVerificationReplay);
    ASSERT_EQ(source.at("schema"), "llaminar.deepseek4.dspark.verification.v1");
    constexpr int full = 5, pWidth = 4, qWidth = 3, pCapacity = 6, qCapacity = 4, pStride = 7, qStride = 5;
    const auto &rows = source.at("rows");
    ASSERT_EQ(rows.size(), full);
    const auto vocab = source.at("vocab").get<int>();
    std::array<std::int32_t, full * pStride> pIds{};
    std::array<std::int32_t, full * qStride> qIds{};
    std::array<float, full * pStride> pMass{};
    std::array<float, full * qStride> qMass{};
    pIds.fill(std::numeric_limits<std::int32_t>::max());
    qIds.fill(std::numeric_limits<std::int32_t>::max());
    pMass.fill(std::numeric_limits<float>::quiet_NaN());
    qMass.fill(std::numeric_limits<float>::quiet_NaN());
    std::array<std::int32_t, full> tokens{};
    std::array<DSparkVerificationDraws, full> draws{};
    for (int i = 0; i < full; ++i)
    {
        const auto &r = rows.at(i);
        const auto p = r.at("target_ids").get<std::array<std::int32_t, pWidth>>();
        const auto q = r.at("draft_ids").get<std::array<std::int32_t, qWidth>>();
        const auto pv = r.at("target_probs").get<std::array<float, pWidth>>();
        const auto qv = r.at("draft_probs").get<std::array<float, qWidth>>();
        std::ranges::copy(p, pIds.begin() + i * pStride);
        std::ranges::copy(q, qIds.begin() + i * qStride);
        std::ranges::copy(pv, pMass.begin() + i * pStride);
        std::ranges::copy(qv, qMass.begin() + i * qStride);
        tokens[i] = r.at("proposal");
        draws[i] = {r.at("accept_draw"), r.at("residual_draw")};
    }
    DeviceBuffer<std::int32_t, pIds.size()> idsP;
    DeviceBuffer<std::int32_t, qIds.size()> idsQ;
    DeviceBuffer<float, pMass.size()> massP;
    DeviceBuffer<float, qMass.size()> massQ;
    DeviceBuffer<std::int32_t, full> proposal;
    DeviceBuffer<std::int32_t, 1> activeP, activeQ, frontier;
    DeviceBuffer<std::uint64_t, 1> seed;
    DeviceBuffer<DSparkVerificationRow, full> output;
    DeviceBuffer<DSparkVerificationDraws, full> literal;
    idsP.upload(pIds); idsQ.upload(qIds); massP.upload(pMass); massQ.upload(qMass); proposal.upload(tokens); literal.upload(draws);
    activeP.upload(std::array<std::int32_t, 1>{pWidth});
    activeQ.upload(std::array<std::int32_t, 1>{qWidth});
    TestStream stream;
    const auto input = [&](int live) {
        return DSparkCompactVerifyArgs{live, vocab, {idsP.data(), massP.data(), pCapacity, pStride, activeP.data()},
            {idsQ.data(), massQ.data(), qCapacity, qStride, activeQ.data()}, proposal.data(), output.data()};
    };
    const auto recordSeeded = [&](int live) {
        return VerifierLeaf(stream.handle, live, [&] {
            runCUDADeepSeekV4DSparkCompactVerifier(input(live), {seed.data(), frontier.data()}, stream.handle);
        });
    };
    auto fullLeaf = recordSeeded(full), smallLeaf = recordSeeded(1), emptyLeaf = recordSeeded(0);
    VerifierLeaf literalLeaf(stream.handle, full, [&] {
        replayCUDADeepSeekV4DSparkCompactVerifier(input(full), literal.data(), stream.handle);
    });
    std::array<DSparkVerificationRow, full> poison;
    poison.fill({DSparkVerificationDecision::Invalid, -31337, -2.0});
    const auto verify = [&](VerifierLeaf &leaf, int live, const Json &expected) {
        output.upload(poison);
        leaf.run();
        const auto values = output.read();
        for (int i = 0; i < full; ++i)
        {
            SCOPED_TRACE(i);
            if (i < live)
            {
                const auto &want = expected.at(i);
                EXPECT_EQ(values[i].token, want.at("token").get<int>());
                EXPECT_EQ(values[i].decision, want.at("accepted").get<bool>() ? DSparkVerificationDecision::Accepted
                                                                             : DSparkVerificationDecision::Corrected);
                EXPECT_DOUBLE_EQ(values[i].acceptProbability, want.at("acceptance").get<double>());
            }
            else
            {
                EXPECT_EQ(values[i].token, poison[i].token);
                EXPECT_EQ(values[i].decision, poison[i].decision);
                EXPECT_EQ(values[i].acceptProbability, poison[i].acceptProbability);
            }
        }
    };
    const auto &seeded = source.at("seeded_verifier");
    ASSERT_EQ(seeded.at("schema"), "llaminar.deepseek4.dspark.seeded_verifier.v1");
    for (const auto &scenario : seeded.at("cases"))
    {
        frontier.upload(std::array<std::int32_t, 1>{scenario.at("frontier")});
        seed.upload(std::array<std::uint64_t, 1>{scenario.at("seed")});
        verify(fullLeaf, full, scenario.at("expected"));
        verify(smallLeaf, 1, scenario.at("expected"));
        verify(emptyLeaf, 0, scenario.at("expected"));
        verify(fullLeaf, full, scenario.at("expected"));
    }
    Json literalExpected = Json::array();
    for (const auto &row : rows) literalExpected.push_back(row.at("expected"));
    verify(literalLeaf, full, literalExpected);
}

/** @test Retained target decisions preserve literal correction, bonus and stop outcomes across requests. */
TEST(CUDADeepSeekV4DSparkCompactVerifierReplay, RetainedTargetDecisionReceipt)
{
    check(cudaSetDevice(0));
    const auto device = DeviceId::cuda(0);
    auto *backend = getBackendFor(device);
    ASSERT_NE(backend, nullptr);
    DeviceBuffer<std::int32_t, 3> tokens, winners, partialIds;
    DeviceBuffer<float, 48> logits;
    DeviceBuffer<float, 3> scores, partialScores;
    DeviceBuffer<std::int32_t, 2> counts;
    DeviceBuffer<std::int32_t, 1> width, frontier, remaining, leading, stop, activeStops;
    DeviceBuffer<deepseek4::DSparkGenerationDecision, 1> output;
    TestStream stream;
    width.upload(std::array<std::int32_t, 1>{3});
    frontier.upload(std::array<std::int32_t, 1>{7});
    remaining.upload(std::array<std::int32_t, 1>{6});
    leading.upload(std::array<std::int32_t, 1>{0});
    tokens.upload(std::array<std::int32_t, 3>{1, 2, 3});
    stop.upload(std::array<std::int32_t, 1>{2});
    const deepseek4::DSparkCUDAGenerationDecisionArgs args{32, 16, 3, width.data(), tokens.data(), frontier.data(),
        remaining.data(), leading.data(), stop.data(), 1, output.data(), nullptr, activeStops.data(), counts.data()};
    VerifierLeaf leaf(stream.handle, 3, [&] {
        deepseek4::recordDSparkCUDAGreedyTargetDecision(*backend, device,
            {logits.data(), winners.data(), scores.data(), partialIds.data(), partialScores.data(), 3},
            args, ExplicitGPUStream(stream.handle));
    }, true);
    using namespace sampling_math;
    DeviceBuffer<std::int32_t, kDeviceGenerationControlCount> control;
    DeviceBuffer<std::int32_t, 6> response;
    DeviceBuffer<std::int32_t, 1> anchor, joinedFrontier;
    VerifierLeaf publish(stream.handle, 1, [&] {
        deepseek4::runCUDADeepSeekV4DSparkFinalizeResponse(output.data(), tokens.data(), joinedFrontier.data(),
            {control.data(), response.data(), anchor.data(), 6, 16}, stream.handle);
    });
    using Next = deepseek4::DSparkNextCondition;
    struct Case { std::array<std::int32_t, 3> argmax; int stops, committed, nextToken; Next next; };
    for (const auto &c : {Case{{2, 3, 4}, 0, 3, 4, Next::FreshBonus}, Case{{5, 3, 4}, 0, 1, 5, Next::CarriedCorrection},
                         Case{{2, 3, 4}, 1, 2, -1, Next::Terminal}, Case{{2, 3, 4}, 0, 3, 4, Next::FreshBonus}})
    {
        std::array<float, 48> input{};
        for (std::size_t row = 0; row < c.argmax.size(); ++row)
        {
            // Tie with a higher ID to observe the ordinary argmax tie law.
            input[row * 16 + c.argmax[row]] = 2.0f;
            input[row * 16 + 15] = 2.0f;
        }
        logits.upload(input);
        activeStops.upload(std::array<std::int32_t, 1>{c.stops});
        leaf.run();
        EXPECT_EQ(winners.read(), c.argmax);
        const auto result = output.read().front();
        EXPECT_TRUE(result.valid());
        EXPECT_EQ(result.originalFrontier(), 7);
        EXPECT_EQ(result.executedRows(), 3);
        EXPECT_EQ(counts.read(), (std::array<std::int32_t, 2>{3, c.committed}));
        EXPECT_EQ(result.prefix().targetRowsToCommit, c.committed);
        EXPECT_EQ(result.next(), c.next);
        EXPECT_EQ(result.nextToken(), c.nextToken);
        EXPECT_EQ(result.stoppedOnToken(), c.stops != 0);
        std::array<std::int32_t, kDeviceGenerationControlCount> initial{};
        initial[kDeviceGenerationControlOk] = 1;
        initial[kDeviceGenerationControlRemainingTokenCount] = 6;
        const std::array<std::int32_t, 6> guards{-9, -9, -9, -9, -9, -9};
        control.upload(initial);
        response.upload(guards);
        anchor.upload(std::array<std::int32_t, 1>{1});
        joinedFrontier.upload(std::array<std::int32_t, 1>{7});
        publish.run();
        EXPECT_EQ(control.read()[kDeviceGenerationControlOk], 0);
        EXPECT_EQ(response.read(), guards);
        control.upload(initial);
        joinedFrontier.upload(std::array<std::int32_t, 1>{7 + c.committed});
        publish.run();
        auto expected = guards;
        expected[0] = 1;
        expected[1] = c.next == Next::CarriedCorrection ? 5 : 2;
        if (c.committed == 3) expected[2] = 3;
        EXPECT_EQ(response.read(), expected);
        EXPECT_EQ(anchor.read()[0], c.nextToken);
        const auto published = control.read();
        EXPECT_EQ(published[kDeviceGenerationControlOk], 1);
        EXPECT_EQ(published[kDeviceGenerationControlResponseTokenCount], c.committed == 3 ? 3 : 2);
        EXPECT_EQ(published[kDeviceGenerationControlPublishedStateCommitCount], c.committed);
    }
}

/** @test Independent point-mass q yields exact acceptance, recovery and bonus through native compact p. */
TEST(CUDADeepSeekV4DSparkCompactVerifierReplay, CompactTargetPointMassContract)
{
    check(cudaSetDevice(0));
    const auto device = DeviceId::cuda(0);
    auto *backend = getBackendFor(device);
    ASSERT_TRUE(backend);
    DeviceBuffer<float, 32> logits;
    DeviceBuffer<float, 2> mass;
    DeviceBuffer<std::int32_t, 2> tokens, ids, counts;
    DeviceBuffer<float, 512> partialValues;
    DeviceBuffer<std::int32_t, 512> partialIds;
    DeviceBuffer<std::int32_t, 1> width, frontier, remaining, leading, draftId;
    DeviceBuffer<float, 1> draftMass;
    DeviceBuffer<std::uint64_t, 1> seed;
    DeviceBuffer<deepseek4::DSparkVerificationRow, 1> compared;
    DeviceBuffer<deepseek4::DSparkGenerationDecision, 1> output;
    TestStream stream;
    width.upload(std::array<std::int32_t, 1>{2});
    frontier.upload(std::array<std::int32_t, 1>{7});
    remaining.upload(std::array<std::int32_t, 1>{4});
    leading.upload(std::array<std::int32_t, 1>{0});
    tokens.upload(std::array<std::int32_t, 2>{1, 2});
    draftId.upload(std::array<std::int32_t, 1>{2});
    draftMass.upload(std::array<float, 1>{1});
    seed.upload(std::array<std::uint64_t, 1>{42});
    const deepseek4::DSparkCUDAGenerationDecisionArgs args{32, 16, 2, width.data(), tokens.data(), frontier.data(),
        remaining.data(), leading.data(), nullptr, 0, output.data(), nullptr, nullptr, counts.data()};
    CUDAGraphCapture leaf(stream.handle, device.ordinal);
    ASSERT_TRUE(leaf.beginCapture());
    deepseek4::recordDSparkCUDACompactTargetDecision(*backend, device,
        {logits.data(), ids.data(), mass.data(), partialIds.data(), partialValues.data(), 512},
        {1, 0.94f, 0.8f}, {draftId.data(), draftMass.data(), 1}, seed.data(), compared.data(), args,
        ExplicitGPUStream(stream.handle));
    ASSERT_TRUE(leaf.endCapture());
    ASSERT_TRUE(leaf.instantiate());
    using Next = deepseek4::DSparkNextCondition;
    for (int winner : {2, 5, 2})
    {
        std::array<float, 32> input{};
        input[winner] = 2;
        input[16 + 4] = 2;
        logits.upload(input);
        ASSERT_TRUE(leaf.launch());
        check(cudaStreamSynchronize(stream.handle));
        EXPECT_EQ(ids.read(), (std::array<std::int32_t, 2>{winner, 4}));
        EXPECT_EQ(mass.read(), (std::array<float, 2>{1, 1}));
        EXPECT_EQ(counts.read(), (std::array<std::int32_t, 2>{2, winner == 2 ? 2 : 1}));
        const auto result = output.read().front();
        EXPECT_EQ(result.next(), winner == 2 ? Next::FreshBonus : Next::CarriedCorrection);
        EXPECT_EQ(result.nextToken(), winner == 2 ? 4 : 5);
    }
}
/**
 * @test Without top-k, acceptance, correction and the boundary draw of every row equal the host calculation over the sorted vocabulary.
 * @details Rows with equal logits at the cutoff, without finite logits, and with one certain token are included. One capture serves all requests.
 */
TEST(CUDADeepSeekV4DSparkCompactVerifierReplay, CompleteVocabularyMatchesHostLaw)
{
    using namespace deepseek4;
    constexpr int kWidth = 6, kVocab = 5003;
    check(cudaSetDevice(0));
    DeviceBuffer<float, kWidth * kVocab> logits;
    DeviceBuffer<std::int32_t, kWidth + 1> tokens_;
    DeviceBuffer<std::int32_t, kWidth> next;
    DeviceBuffer<std::int32_t, kVocab> counts;
    DeviceBuffer<MTPGreedyPenaltyPolicy, 1> policy;
    DeviceBuffer<std::int32_t, 1> frontier;
    DeviceBuffer<std::uint64_t, 1> seed;
    DeviceBuffer<float, kWidth> mass;
    DeviceBuffer<DSparkVerificationRow, kWidth> decisions;
    TestStream stream;
    std::mt19937 random(7);
    std::normal_distribution<float> normal(0.f, 2.f);
    static std::array<float, kWidth * kVocab> values;
    std::array<std::int32_t, kWidth> tokens{};
    for (int row = 0; row < kWidth; ++row)
    {
        float *const z = values.data() + row * kVocab;
        for (int i = 0; i < kVocab; ++i) z[i] = row == 1 ? std::round(normal(random)) : normal(random);
        if (row == 2) std::fill_n(z, kVocab, std::numeric_limits<float>::quiet_NaN());
        if (row == 3) z[4711] = 90.f;
        tokens[row] = static_cast<int>(row % 2 ? random() % kVocab : std::max_element(z, z + kVocab) - z);
    }
    logits.upload(values);
    std::array<std::int32_t, kWidth + 1> input{17};
    std::ranges::copy(tokens, input.begin() + 1);
    tokens_.upload(input);
    static std::array<std::int32_t, kVocab> history{};
    for (int i = 0; i < kVocab; i += 5) history[i] = 1 + i % 3;
    counts.upload(history);
    int accepted = 0, corrected = 0;
    // Without penalties, then with an anchor that is not yet counted, then with one that is.
    for (const int law : {0, 1, 2})
    {
    static std::array<float, kWidth * kVocab> effective;
    effective = values;
    if (law)
    {
        policy.upload(std::array{MTPGreedyPenaltyPolicy{.presence_penalty = 0.75f, .frequency_penalty = 0.125f, .first_token_already_in_history = law - 1, .enabled = 1}});
        for (int row = 0; row < kWidth; ++row)
            for (int i = 0; i < kVocab; ++i)
            {
                int count = history[i];
                for (int seen = law - 1; seen <= row; ++seen) count += input[seen] == i;
                if (count) effective[row * kVocab + i] -= 0.75f + 0.125f * static_cast<float>(count);
            }
    }
    for (const auto [temperature, topP] : {std::pair{1.f, 1.f}, {0.3f, 1.f}, {1.f, 0.95f}, {0.8f, 0.5f}, {1.f, 1e-4f}})
        for (int width : {kWidth, 1, 3})
        {
            CUDAGraphCapture leaf(stream.handle, 0);
            ASSERT_TRUE(leaf.beginCapture());
            runCUDADeepSeekV4DSparkFullVerifier({.logits = logits.data(), .width = width, .vocab = kVocab, .temperature = temperature, .topP = topP,
                .input = tokens_.data(), .seed = seed.data(), .frontier = frontier.data(), .decisions = decisions.data(), .next = next.data(),
                .mass = mass.data(), .penalties = law ? DSparkPenaltyHistory{counts.data(), policy.data()} : DSparkPenaltyHistory{}}, stream.handle);
            ASSERT_TRUE(leaf.endCapture());
            ASSERT_TRUE(leaf.instantiate());
            for (std::uint64_t request = 1; request <= 24; ++request)
            {
                const int start = static_cast<int>(request * 13);
                seed.upload(std::array{request});
                frontier.upload(std::array<std::int32_t, 1>{start});
                ASSERT_TRUE(leaf.launch());
                check(cudaStreamSynchronize(stream.handle));
                const auto drawn = next.read();
                const auto compared = decisions.read();
                for (int row = 0; row < width; ++row)
                {
                    const auto draws = dsparkVerifierDraws(request, start, row);
                    const float *const z = effective.data() + row * kVocab;
                    const auto boundary = llaminar2::test::fullVocabularyOracle(z, kVocab, temperature, topP, -1, 0.f,
                        dsparkVerifierUniform(request, start + row, DSparkVerifierDrawPurpose::BoundarySample));
                    ASSERT_EQ(drawn[row], boundary.token) << "row " << row << " request " << request;
                    if (row + 1 == width) continue;
                    const auto expected = llaminar2::test::fullVocabularyOracle(z, kVocab, temperature, topP, tokens[row], draws.accept, draws.residual);
                    ASSERT_EQ(compared[row].token, expected.token) << "row " << row << " request " << request;
                    ASSERT_EQ(compared[row].decision, expected.token < 0 ? DSparkVerificationDecision::Invalid
                        : expected.accepted ? DSparkVerificationDecision::Accepted : DSparkVerificationDecision::Corrected);
                    ASSERT_NEAR(compared[row].acceptProbability, expected.probability, 1e-9);
                    accepted += expected.accepted;
                    corrected += expected.token >= 0 && !expected.accepted;
                }
            }
        }
    }
    EXPECT_GT(accepted, 100);
    EXPECT_GT(corrected, 100);
}
/** @test Retained selector overwrites every predicate but only writes live verifier operands. */
TEST(CUDADeepSeekV4DSparkCompactVerifierReplay, ExactTargetWidthContract)
{
    check(cudaSetDevice(0));
    using namespace deepseek4;
    TestStream stream;
    DeviceBuffer<DSparkDepthBand, 1> bands;
    DeviceBuffer<std::int32_t, 4> request;
    DeviceBuffer<std::int32_t, 1> remaining, width;
    DeviceBuffer<std::int32_t, 2> proposal;
    DeviceBuffer<std::int32_t, 3> tokens, positions;
    DeviceBuffer<std::uint32_t, 3> predicates;
    DeviceBuffer<std::uint32_t, 1> draft;
    bands.upload(std::array{DSparkDepthBand{1, 1, 2}});
    request.upload(std::array<std::int32_t, 4>{1, 7, 1, 0});
    proposal.upload(std::array<std::int32_t, 2>{2, 3});
    const DSparkCUDAVerificationDepthArgs args{.mode = DSparkVerificationDepthMode::Fixed,
        .blockRows = 2, .contextLimit = 32, .draftContextLimit = 32, .vocab = 16,
        .bands = bands.data(), .bandCount = 1, .activeRequests = request.data(), .frontier = request.data() + 1,
        .remainingOutputs = remaining.data(), .anchor = request.data() + 2, .leadingOutputAlreadyEmitted = request.data() + 3,
        .stopIds = nullptr, .stopCount = 0, .confidence = nullptr, .price = {}, .targetInputRows = width.data(),
        .input = {proposal.data(), tokens.data(), positions.data(), 3}, .exactWidthPredicates = predicates.data()};
    VerifierLeaf gate(stream.handle, 1, [&] { runCUDADeepSeekV4DSparkGateDraft(args, draft.data(), stream.handle); });
    VerifierLeaf selector(stream.handle, 1, [&] { runCUDADeepSeekV4DSparkSelectDepth(args, stream.handle); });
    for (const int live : {3, 1, 2, 3})
    {
        remaining.upload(std::array<std::int32_t, 1>{live});
        tokens.upload(std::array<std::int32_t, 3>{-9, -9, -9});
        positions.upload(std::array<std::int32_t, 3>{-9, -9, -9});
        gate.run();
        selector.run();
        EXPECT_EQ(draft.read()[0], live > 1 ? 1u : 0u);
        EXPECT_EQ(width.read()[0], live);
        EXPECT_EQ(predicates.read(), (std::array<std::uint32_t, 3>{live == 1, live == 2, live == 3}));
        EXPECT_EQ(tokens.read(), (std::array<std::int32_t, 3>{1, live >= 2 ? 2 : -9, live == 3 ? 3 : -9}));
        EXPECT_EQ(positions.read(), (std::array<std::int32_t, 3>{7, live >= 2 ? 8 : -9, live == 3 ? 9 : -9}));
    }
}
/** @test The native DSpark parent runs only the named width and honors terminal state across launches. */
TEST(CUDADeepSeekV4DSparkCompactVerifierReplay, NativeParentSelectionContract)
{
    check(cudaSetDevice(0));
    using namespace sampling_math;
    TestStream stream;
    DeviceBuffer<std::int32_t, kDeviceGenerationControlCount> control;
    DeviceBuffer<std::uint32_t, 4> predicates;
    DeviceBuffer<std::int32_t, 8> observations;
    const auto record = [&](void *out, int fill) {
        auto leaf = std::make_unique<CUDAGraphCapture>(stream.handle, 0);
        if (!leaf->beginCapture()) throw std::runtime_error("begin native fixture capture");
        check(cudaMemsetAsync(out, fill, sizeof(std::uint32_t), stream.handle));
        if (!leaf->endCapture()) throw std::runtime_error("end native fixture capture");
        return leaf;
    };
    auto gate = record(observations.data(), 1);
    auto draft = record(observations.data() + 1, 1);
    auto choose = record(observations.data() + 2, 1);
    auto one = record(observations.data() + 3, 1);
    auto two = record(observations.data() + 4, 1);
    auto three = record(observations.data() + 5, 1);
    auto bank = record(observations.data() + 6, 1);
    auto context = record(observations.data() + 7, 1);
    auto frontier = record(predicates.data() + 3, 0);
    auto response = record(control.data() + kDeviceGenerationControlRequestComplete, 1);
    const std::array<const IGPUGraphCapture *, 3> children{one.get(), two.get(), three.get()};
    CUDAGraphCapture parent(stream.handle, 0);
    deepseek4::buildDSparkCUDAGenerationParent(parent, {*gate, *draft, predicates.data() + 3,
        *choose, children, {predicates.data(), 3}, *bank, *context, *frontier, *response}, control.data());
    ASSERT_TRUE(parent.instantiate());
    constexpr int written = 0x01010101;
    for (const int width : {3, 1, 2, 0, 3})
    {
        std::array<std::int32_t, kDeviceGenerationControlCount> state{};
        state[kDeviceGenerationControlOk] = 1;
        state[kDeviceGenerationControlRequestComplete] = width == 0;
        control.upload(state);
        observations.upload(std::array<std::int32_t, 8>{});
        predicates.upload(std::array<std::uint32_t, 4>{width == 1, width == 2, width == 3, width > 1});
        ASSERT_TRUE(parent.launch());
        check(cudaStreamSynchronize(stream.handle));
        const int executed = width ? written : 0;
        EXPECT_EQ(observations.read(), (std::array<std::int32_t, 8>{executed, width > 1 ? written : 0, executed,
            width == 1 ? written : 0, width == 2 ? written : 0, width == 3 ? written : 0, executed, executed}));
    }
}

/**
 * @test Every iteration of one launch selects its width anew, and an iteration without a width runs no target.
 * @details The fragments are device copies only. A scripted queue moves up by one cell per iteration, and the executed
 * width pushes its mark onto a trace, so the trace is the exact order of target forwards.
 */
TEST(CUDADeepSeekV4DSparkParentReplay, EveryIterationSelectsItsOwnWidth)
{
    check(cudaSetDevice(0));
    using namespace sampling_math;
    constexpr std::array script{2, 1, 0, 3, 3, 0, 1};
    constexpr std::size_t steps = script.size();
    TestStream stream;
    DeviceBuffer<std::int32_t, kDeviceGenerationControlCount> control;
    DeviceBuffer<std::uint32_t, 4> predicates;
    DeviceBuffer<std::uint32_t, 4 * steps> queue;
    DeviceBuffer<std::int32_t, steps> complete, trace, beats;
    DeviceBuffer<std::int32_t, 4> marks, scratch;
    const auto copy = [&](auto *to, const auto *from, std::size_t cells) {
        check(cudaMemcpyAsync(to, from, cells * sizeof(*to), cudaMemcpyDeviceToDevice, stream.handle));
    };
    const auto push = [&](std::int32_t *cells, const std::int32_t *value) {
        for (std::size_t i = steps - 1; i > 0; --i) copy(cells + i, cells + i - 1, 1);
        copy(cells, value, 1);
    };
    const auto record = [&](const std::function<void()> &work) {
        auto leaf = std::make_unique<CUDAGraphCapture>(stream.handle, 0);
        if (!leaf->beginCapture()) throw std::runtime_error("begin native fixture capture");
        work();
        if (!leaf->endCapture()) throw std::runtime_error("end native fixture capture");
        return leaf;
    };
    const auto idle = [&](int cell) {
        return record([&] { check(cudaMemsetAsync(scratch.data() + cell, 1, sizeof(std::int32_t), stream.handle)); });
    };
    auto gate = idle(0), draft = idle(1), context = idle(2), frontier = idle(3);
    auto choose = record([&] {
        copy(predicates.data(), queue.data(), 4);
        for (std::size_t i = 0; i + 1 < steps; ++i) copy(queue.data() + 4 * i, queue.data() + 4 * (i + 1), 4);
    });
    auto one = record([&] { push(trace.data(), marks.data() + 1); });
    auto two = record([&] { push(trace.data(), marks.data() + 2); });
    auto three = record([&] { push(trace.data(), marks.data() + 3); });
    auto bank = record([&] { push(beats.data(), marks.data() + 1); });
    auto response = record([&] {
        copy(control.data() + kDeviceGenerationControlRequestComplete, complete.data(), 1);
        for (std::size_t i = 0; i + 1 < steps; ++i) copy(complete.data() + i, complete.data() + i + 1, 1);
    });
    const std::array<const IGPUGraphCapture *, 3> children{one.get(), two.get(), three.get()};
    CUDAGraphCapture parent(stream.handle, 0);
    deepseek4::buildDSparkCUDAGenerationParent(parent, {*gate, *draft, predicates.data() + 3,
        *choose, children, {predicates.data(), 3}, *bank, *context, *frontier, *response}, control.data());
    ASSERT_TRUE(parent.instantiate());
    marks.upload(std::array<std::int32_t, 4>{0, 1, 2, 3});
    std::array<std::uint32_t, 4 * steps> words{};
    std::array<std::int32_t, steps> last{}, order{};
    std::size_t executed = 0;
    for (std::size_t i = 0; i < steps; ++i)
        if (script[i]) words[4 * i + script[i] - 1] = 1u;
    for (std::size_t i = steps; i-- > 0;)
        if (script[i]) order[executed++] = script[i];
    last.back() = 1;
    for (int launch = 0; launch < 2; ++launch)
    {
        SCOPED_TRACE(launch);
        std::array<std::int32_t, kDeviceGenerationControlCount> state{};
        state[kDeviceGenerationControlOk] = 1;
        control.upload(state);
        predicates.upload(std::array<std::uint32_t, 4>{});
        queue.upload(words);
        complete.upload(last);
        trace.upload(std::array<std::int32_t, steps>{});
        beats.upload(std::array<std::int32_t, steps>{});
        ASSERT_TRUE(parent.launch());
        check(cudaStreamSynchronize(stream.handle));
        EXPECT_EQ(trace.read(), order) << "target forwards, latest first";
        const auto counted = beats.read();
        EXPECT_EQ(std::ranges::count(counted, 1), static_cast<std::ptrdiff_t>(steps)) << "iterations";
    }
}
} // namespace llaminar2::test
