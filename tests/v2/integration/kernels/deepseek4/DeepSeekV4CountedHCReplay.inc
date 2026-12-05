/**
 * @file DeepSeekV4CountedHCReplay.inc
 * @brief Captured replay of the stand-alone DeepSeek-V4 HC edges used by dense TP.
 *
 * An original fixed-prefix CUDA oracle and one retained device-selected graph
 * consume identical saved inputs. No collective is synthesized in this test.
 */
#include "kernels/cuda/deepseek4/CUDADeepSeekV4CountedHC.h"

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
