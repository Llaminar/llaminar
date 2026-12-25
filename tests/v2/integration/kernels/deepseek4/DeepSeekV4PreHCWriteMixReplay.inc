/**
 * @file DeepSeekV4PreHCWriteMixReplay.inc
 * @brief The pre-attention kernel's joint HC write and mixer against separate phases, bit for bit.
 *
 * Included in Test__DeepSeekV4CUDAKernels.cpp.
 */
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "DeepSeekV4PreHCWriteMixReplay.h"

/**
 * @test One pass over the streams equals the write followed by one mixer per stream and their ordered sum: full and partial
 * 64-row tiles, fewer tiles than CTAs, more than one tile per CTA, a block in two halves and a complete one with negative
 * zeros. The upper half of every row pitch and the rows past the live ones stay untouched, and a second run over used scratch
 * memory repeats the bytes.
 */
TEST_F(DeepSeekV4CUDAKernels, PreHCWriteMixReplay)
{
    constexpr std::size_t width = 16384, hidden = 4096, capacity = 450;
    std::mt19937 rng(731);
    const auto half = [&] { return static_cast<std::uint32_t>(((rng() & 1u) << 15) | ((124u + rng() % 4u) << 7) | (rng() & 0x7fu)); };
    std::vector<float> trunk(capacity * width), own(capacity * hidden / 2), peer(own.size());
    for (auto *v : {&trunk, &own, &peer})
        for (auto &x : *v) x = std::bit_cast<float>(half() | (half() << 16));
    for (std::size_t i = 0; i < own.size(); i += 97) own[i] = std::bit_cast<float>(0x80008000u);
    const auto post = randomVector(capacity * 4, 732), comb = randomVector(capacity * 16, 733), weights = randomVector(24 * width, 734, 0.05f);
    DeviceBuffer<float> dTrunk(trunk.size()), dOwn(own.size()), dPeer(peer.size()), dPost(post.size()), dComb(comb.size()),
        dWeights(weights.size()), dPlane(32 * width / 2), dStreams(capacity * 24 * 4), dMix(capacity * 24);
    upload(dOwn, own);
    upload(dPeer, peer);
    upload(dPost, post);
    upload(dComb, comb);
    upload(dWeights, weights);
    for (const bool halves : {true, false})
        for (const unsigned rows : {1u, 64u, 65u, 193u, 449u})
        {
            SCOPED_TRACE(testing::Message() << "rows " << rows << " block in halves " << halves);
            llaminar2::test::PreHCWriteMixCase c{};
            c.write.hc = 4;
            c.write.hidden = static_cast<int>(hidden);
            c.write.trunk = dTrunk.data;
            c.write.output = dTrunk.data;
            c.write.block = dOwn.data;
            c.write.post = dPost.data;
            c.write.comb = dComb.data;
            c.received = halves ? reinterpret_cast<const std::uint16_t *>(dPeer.data) : nullptr;
            c.weights = dWeights.data;
            c.plane = reinterpret_cast<std::uint16_t *>(dPlane.data);
            c.streams = dStreams.data;
            c.output = dMix.data;
            std::vector<float> oracleTrunk, oracleMix;
            for (int run = 0; run < 3; ++run)
            {
                upload(dTrunk, trunk);
                upload(dMix, std::vector<float>(dMix.count, -3.0f));
                CUDA_OK(llaminar2::test::runDeepSeekV4PreHCWriteMix(run != 0, c, rows, stream_));
                CUDA_OK(cudaStreamSynchronize(stream_));
                const auto gotTrunk = download(dTrunk), gotMix = download(dMix);
                if (!run)
                {
                    oracleTrunk = gotTrunk;
                    oracleMix = gotMix;
                    ASSERT_NE(std::memcmp(oracleTrunk.data(), trunk.data(), width * 2), 0);
                    ASSERT_EQ(std::memcmp(oracleTrunk.data() + rows * width, trunk.data() + rows * width, (capacity - rows) * width * 4), 0);
                    for (std::size_t i = 0; i < oracleMix.size(); ++i) ASSERT_EQ(oracleMix[i] == -3.0f, i >= rows * 24u) << i;
                    continue;
                }
                EXPECT_EQ(std::memcmp(gotTrunk.data(), oracleTrunk.data(), oracleTrunk.size() * 4), 0) << "trunk, run " << run;
                EXPECT_EQ(std::memcmp(gotMix.data(), oracleMix.data(), oracleMix.size() * 4), 0) << "mixer, run " << run;
            }
        }
}
#else
// Manual filters must fail, not pass with zero executed tests; CMake registers the replay for Hopper split builds only.
TEST_F(DeepSeekV4CUDAKernels, PreHCWriteMixReplay)
{
    FAIL() << "The joint HC pass requires the CUDA 13 Hopper split build";
}
#endif
