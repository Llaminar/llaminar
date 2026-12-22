/**
 * @file DeepSeekV4DSparkHCTapeReplay.inc
 * @brief Compare native fused HC tape bytes with the original singleton-width law.
 *
 * The original fixed kernel supplies only updated trunk lanes. Build the
 * independent suffix and mean on the host from those observed lanes.
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4CountedHC.h"

#include <stdexcept>

/** @test Retained counted and static HC writes preserve original trunk, suffix order, and disjoint slices. */
TEST_F(DeepSeekV4CUDAKernels, DSparkHCTapeReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    constexpr int capacity = 17, hidden = 95, hc = 4, kept = 5, layers = 3, capture = 1;
    constexpr float guard = -19021.0f;
    DeviceBuffer<std::int32_t> count(3);
    DeviceBuffer<float> trunk(capacity * hidden * hc + 2), block(capacity * hidden),
        post(capacity * hc), comb(capacity * hc * hc), tape(kept * layers * hidden + 2);
    auto initial = randomVector(trunk.count, 123, .75f);
    initial.front() = initial.back() = guard;
    const std::vector<float> guardedTape(tape.count, guard);
    upload(block, randomVector(block.count, 355, .25f));
    upload(post, randomVector(post.count, 567, .5f));
    upload(comb, randomVector(comb.count, 733, .625f));
    auto *const root = trunk.data + 1;
    const backend::DSparkHCTape interior{{tape.data + 1, tape.count - 2}, kept, layers, capture};
    const HCWriteArgs counted{{capacity, count.data + 1}, hc, hidden, block.data, post.data, comb.data, root, root};
    HCWriteArgs fixed = counted;
    fixed.extent = {kept, nullptr};
    auto badTape = interior;
    badTape.bank = {root + 1, tape.count - 2};
    EXPECT_THROW(backend::recordDSparkHCWrite(counted, badTape, stream_), std::exception);
    badTape = interior;
    badTape.bank = badTape.bank.first(badTape.bank.size() - 1);
    EXPECT_THROW(backend::recordDSparkHCWrite(counted, badTape, stream_), std::exception);
    EXPECT_THROW(backend::recordDSparkHCWrite(counted, interior, nullptr), std::exception);
    auto incomplete = fixed;
    incomplete.extent.rows++;
    EXPECT_THROW(backend::recordDSparkHCWrite(incomplete, interior, stream_), std::invalid_argument);
    EXPECT_THROW(backend::recordDSparkHCWrite(fixed, interior, stream_), std::invalid_argument);

    llaminar2::CUDAGraphCapture countedGraph(stream_, ordinal), exactGraph(stream_, ordinal);
    ASSERT_TRUE(countedGraph.beginCapture());
    backend::recordDSparkHCWrite(counted, interior, stream_);
    ASSERT_TRUE(countedGraph.endCapture());
    ASSERT_TRUE(countedGraph.instantiate());
    ASSERT_EQ(countedGraph.computeNodeCount(), 2u);
    ASSERT_EQ(countedGraph.loweredLiveLaunchSiteCount(), 1u);
    ASSERT_TRUE(exactGraph.beginCapture());
    backend::recordDSparkHCWrite(fixed, interior, stream_);
    ASSERT_TRUE(exactGraph.endCapture());
    ASSERT_TRUE(exactGraph.instantiate());
    ASSERT_EQ(exactGraph.computeNodeCount(), 1u);
    ASSERT_EQ(exactGraph.loweredLiveLaunchSiteCount(), 0u);

    struct Observation
    {
        int live;
        std::vector<float> trunk;
        std::vector<float> tape;
    };
    const auto observeOriginal = [&](int live) {
        upload(trunk, initial);
        if (live)
        {
            auto original = fixed;
            original.extent.rows = live;
            gpu_->hcWrite(original, stream_);
        }
        const auto reference = download(trunk);
        auto expected = guardedTape;
        const int retained = std::min(live, kept);
        for (int r = 0; r < retained; ++r)
            for (int d = 0; d < hidden; ++d)
            {
                const auto start = 1 + (live - retained + r) * hc * hidden + d;
                float sum = reference[start];
                for (int lane = 1; lane < hc; ++lane) sum += reference[start + lane * hidden];
                expected[1 + (r * layers + capture) * hidden + d] = sum / hc;
            }
        return Observation{live, reference, expected};
    };
    const auto full = observeOriginal(capacity), shortChunk = observeOriginal(3), empty = observeOriginal(0),
        singleton = observeOriginal(1), exact = observeOriginal(kept);
    const auto replay = [&](llaminar2::CUDAGraphCapture &graph, const Observation &record) {
        SCOPED_TRACE(record.live);
        upload(trunk, initial);
        upload(tape, guardedTape);
        const std::vector<std::int32_t> originalCount{701, record.live, 901};
        upload(count, originalCount);
        ASSERT_TRUE(graph.launch());
        const auto actualTrunk = download(trunk), actualTape = download(tape);
        EXPECT_EQ(std::memcmp(actualTrunk.data(), record.trunk.data(), record.trunk.size() * sizeof(float)), 0);
        EXPECT_EQ(std::memcmp(actualTape.data(), record.tape.data(), record.tape.size() * sizeof(float)), 0);
        EXPECT_EQ(download(count), originalCount);
    };
    for (const auto *record : {&full, &shortChunk, &empty, &singleton, &full}) replay(countedGraph, *record);
    replay(exactGraph, exact);
    replay(exactGraph, exact);
}
