/**
 * @file DeepSeekV4CountedHCReplay.inc
 * @brief Captured replay of the stand-alone DeepSeek-V4 HC edges used by dense TP.
 *
 * An original fixed-prefix CUDA oracle and one retained device-selected graph
 * consume identical saved inputs. No collective is synthesized in this test.
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4CountedHC.h"

namespace llaminar2::test
{
    cudaError_t recordDeepSeekV4HCSerialOracle(deepseek4::HCReadArgs args, cudaStream_t stream, bool parallel = false);
}

/** @test Parallel coefficient lanes retain the serial FP32 order at odd hidden widths. */
TEST_F(DeepSeekV4CUDAKernels, OrderedHCReadReplay)
{
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    constexpr int rows = 3;
    for (const int hidden : {93, 161, 4096})
    for (const int hc : {1, 2, 3, 4})
    {
        SCOPED_TRACE(hidden);
        SCOPED_TRACE(hc);
        const int mixWidth = (2 + hc) * hc;
        DeviceBuffer<float> trunk(rows * hc * hidden), mix(rows * mixWidth), scale(3), base(mixWidth), gain(hidden),
            destination(rows * hidden), post(rows * hc), comb(rows * hc * hc);
        upload(mix, randomVector(mix.count, 669, 0.75f));
        upload(scale, std::vector<float>{0.25f, -0.5f, 0.125f});
        upload(base, randomVector(base.count, 655, 0.25f));
        upload(gain, randomVector(gain.count, 664, 1.0f));
        const HCReadArgs read{.extent = {rows, nullptr}, .hc = hc, .hidden = hidden, .sinkhornIters = 20,
            .trunk = trunk.data, .mixes = mix.data, .scale = scale.data, .base = base.data, .gain = gain.data,
            .output = destination.data, .post = post.data, .comb = comb.data};
        llaminar2::CUDAGraphCapture candidate(stream_, ordinal), reference(stream_, ordinal);
        ASSERT_TRUE(candidate.beginCapture());
        gpu_->hcRead(read, stream_);
        ASSERT_TRUE(candidate.endCapture());
        ASSERT_TRUE(reference.beginCapture());
        CUDA_OK(llaminar2::test::recordDeepSeekV4HCSerialOracle(read, stream_));
        ASSERT_TRUE(reference.endCapture());
        llaminar2::CUDAGraphCapture paired(stream_, ordinal);
        ASSERT_TRUE(paired.beginCapture());
        CUDA_OK(llaminar2::test::recordDeepSeekV4HCSerialOracle(read, stream_, true));
        ASSERT_TRUE(paired.endCapture());
        ASSERT_TRUE(candidate.instantiate() && reference.instantiate() && paired.instantiate());
        const std::array observed{&destination, &post, &comb};
        const auto replay = [&](auto &graph) {
            for (auto *bank : observed) upload(*bank, std::vector<float>(bank->count, -17033.f));
            EXPECT_TRUE(graph.launch());
            std::vector<std::vector<float>> outputs;
            for (auto *bank : observed) outputs.push_back(download(*bank));
            return outputs;
        };
        for (const int seed : {442, 447, 442})
        {
            upload(trunk, randomVector(trunk.count, seed, 0.625f));
            const auto expected = replay(reference);
            for (auto *graph : {&candidate, &paired})
            {
                const auto actual = replay(*graph);
                for (std::size_t i = 0; i < observed.size(); ++i)
                    EXPECT_EQ(std::memcmp(actual[i].data(), expected[i].data(), actual[i].size() * sizeof(float)), 0)
                        << "HC read bank " << i;
            }
        }
    }
}

/** @test Full, partial, empty and repeated HC rows preserve original bytes and inactive tails. */
TEST_F(DeepSeekV4CUDAKernels, CountedHCReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    constexpr int capacity = 17, hidden = 96, hc = 4, mixWidth = (2 + hc) * hc;
    constexpr float guard = -17033.f;
    DeviceBuffer<std::int32_t> live(3);
    DeviceBuffer<float> tokens(capacity * hidden), trunk(capacity * hidden * hc), mixes(capacity * mixWidth),
        scale(3), base(mixWidth), gain(hidden), output(capacity * hidden), post(capacity * hc), comb(capacity * hc * hc),
        result(capacity * hidden * hc);
    upload(tokens, randomVector(tokens.count, 244, .25f));
    upload(mixes, randomVector(mixes.count, 362, .5f));
    upload(base, randomVector(base.count, 1241, .125f));
    upload(gain, std::vector<float>(gain.count, 1.f));
    upload(scale, std::vector{0.25f, 0.125f, -0.5f});
    const std::array observed{&trunk, &output, &post, &comb, &result};
    const auto reset = [&] {
        for (auto *bank : observed) upload(*bank, std::vector<float>(bank->count, guard));
    };
    const RowExtent counted{capacity, live.data + 1};
    const HCExpandArgs expand{counted, hc, hidden, tokens.data, trunk.data};
    const HCReadArgs read{.extent = counted, .hc = hc, .hidden = hidden, .trunk = trunk.data,
        .mixes = mixes.data, .scale = scale.data, .base = base.data, .gain = gain.data,
        .output = output.data, .post = post.data, .comb = comb.data};
    const HCWriteArgs write{counted, hc, hidden, output.data, post.data, comb.data, trunk.data, result.data};
    llaminar2::CUDAGraphCapture graph(stream_, ordinal);
    ASSERT_TRUE(graph.beginCapture());
    backend::recordCountedHCExpand(expand, stream_);
    backend::recordCountedHCRead(read, stream_);
    backend::recordCountedHCWrite(write, stream_);
    ASSERT_TRUE(graph.endCapture());
    ASSERT_EQ(graph.computeNodeCount(), 6u);
    ASSERT_TRUE(graph.instantiate());
    EXPECT_EQ(graph.loweredLiveLaunchSiteCount(), 3u);
    for (const int active : {capacity, 3, 0, 1, capacity})
    {
        SCOPED_TRACE(active);
        reset();
        if (active)
        {
            auto e = expand; e.extent = {active, nullptr}; gpu_->hcExpand(e, stream_);
            auto r = read; r.extent = {active, nullptr}; gpu_->hcRead(r, stream_);
            auto w = write; w.extent = {active, nullptr}; gpu_->hcWrite(w, stream_);
        }
        std::vector<std::vector<float>> reference;
        for (const auto *bank : observed) reference.push_back(download(*bank));
        reset();
        upload(live, std::vector<std::int32_t>{877, active, 991});
        ASSERT_TRUE(graph.launch());
        for (std::size_t i = 0; i < observed.size(); ++i)
        {
            const auto v = download(*observed[i]);
            EXPECT_EQ(std::memcmp(v.data(), reference[i].data(), v.size() * sizeof(float)), 0) << "HC bank " << i;
        }
        EXPECT_EQ(download(live), (std::vector<std::int32_t>{877, active, 991}));
    }
}

/** @test Vision uses the same work node as text HC; row maps can change without recapture. */
TEST_F(DeepSeekV4CUDAKernels, CountedImageHCExpansionReplay)
{
    namespace backend = llaminar2::deepseek4::cuda;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    constexpr int n = 7, hidden = 93, hc = 4, bankRows = 3, mapRows = 19;
    constexpr float guard = -1973.f;
    const auto vocabulary = randomVector(n * hidden, 534);
    const auto imageRows = randomVector(bankRows * hidden, 318);
    const std::vector<std::int32_t> ids{7, 1000, 1002, 1003, 1004, 1002, 8};
    const std::vector<std::int32_t> positions{10, 11, 12, 13, 14, 15, 16};
    const std::vector<std::int32_t> first{2, 1, 2, 3, 1, 0, 3};
    const std::vector<std::int32_t> changed{3, 3, 1, 2, 3, 2, 1};
    const std::vector<std::int32_t> cleared(n, 0);
    DeviceBuffer<float> tokenRows(vocabulary.size()), bank(imageRows.size()), trunk(n * hidden * hc);
    DeviceBuffer<std::int32_t> live(1), tokens(n), pos(n), map(mapRows);
    upload(tokenRows, vocabulary); upload(bank, imageRows); upload(tokens, ids); upload(pos, positions);
    const HCExpandArgs args{{n, live.data}, hc, hidden, tokenRows.data, trunk.data,
        {bankRows, mapRows, {1000, 5}, tokens.data, pos.data, bank.data, map.data}};
    llaminar2::CUDAGraphCapture graph(stream_, ordinal);
    ASSERT_TRUE(graph.beginCapture());
    backend::recordCountedHCExpand(args, stream_);
    ASSERT_TRUE(graph.endCapture());
    ASSERT_EQ(graph.computeNodeCount(), 2u);
    ASSERT_TRUE(graph.instantiate());
    ASSERT_EQ(graph.loweredLiveLaunchSiteCount(), 1u);

    const auto verify = [&](int active, const std::vector<std::int32_t> &entries, bool captured) {
        SCOPED_TRACE(active);
        std::vector<std::int32_t> mapWords(mapRows, -1); // unowned positions must not be read
        std::copy(entries.begin(), entries.end(), mapWords.begin() + positions.front());
        std::vector<float> expected(trunk.count, guard);
        for (int r = 0; r < active; ++r)
        {
            // Text rows 0 and 6 keep vocabulary even when their map is nonzero.
            const int replacement = r == 0 || r == n - 1 ? 0 : entries[r];
            const auto source = replacement ? imageRows.data() + (replacement - 1) * hidden : vocabulary.data() + r * hidden;
            for (int copy = 0; copy < hc; ++copy)
                std::copy_n(source, hidden, expected.data() + (r * hc + copy) * hidden);
        }
        upload(map, mapWords); upload(live, std::vector<std::int32_t>{active});
        upload(trunk, std::vector<float>(trunk.count, guard));
        if (captured) ASSERT_TRUE(graph.launch());
        else { auto fixed = args; fixed.extent = {active, nullptr}; gpu_->hcExpand(fixed, stream_); }
        const auto actual = download(trunk);
        EXPECT_EQ(std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(float)), 0);
        EXPECT_EQ(download(tokenRows), vocabulary);
        EXPECT_EQ(download(bank), imageRows);
    };
    verify(n, first, false);
    verify(n, first, true);
    verify(3, changed, true);
    verify(0, changed, true);
    verify(2, cleared, true);
    verify(n, changed, true);
}
