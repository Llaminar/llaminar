/**
 * @file DeepSeekV4HCWriteMixReplay.inc
 * @brief The post kernel's joint HC write and mixer against the separate phases, bit for bit.
 *
 * Included in Test__DeepSeekV4CUDAKernels.cpp.
 */
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
namespace llaminar2::test
{
cudaError_t runDeepSeekV4HCWriteMix(bool joint, deepseek4::HCWriteArgs h, bool block16, unsigned rows, const float *weights,
    float *wide, float *parts, float *mix, cudaStream_t stream);
}

/**
 * @test One pass over the streams equals write, join and mixer: full and partial 128-row tiles, fewer tiles than CTAs, a BF16
 * and an FP32 attention block. The upper half of every row pitch and the rows past the live ones stay untouched, and a
 * second run over used scratch memory repeats the bytes.
 */
TEST_F(DeepSeekV4CUDAKernels, HCWriteMixReplay)
{
    constexpr std::size_t width = 16384, hidden = 4096, capacity = 450;
    std::mt19937 rng(640);
    // BF16 pairs with magnitudes 2^-3 .. 2^0 and random signs and mantissas; the pitch of a trunk row is that of its FP32 form.
    const auto half = [&] { return static_cast<std::uint32_t>(((rng() & 1u) << 15) | ((124u + rng() % 4u) << 7) | (rng() & 0x7fu)); };
    std::vector<float> trunk(capacity * width), block16(capacity * hidden / 2);
    for (auto *v : {&trunk, &block16})
        for (auto &x : *v) x = std::bit_cast<float>(half() | (half() << 16));
    const auto block32 = randomVector(capacity * hidden, 641), post = randomVector(capacity * 4, 642),
        comb = randomVector(capacity * 16, 643), weights = randomVector(24 * width, 644, 0.05f);
    DeviceBuffer<float> dTrunk(trunk.size()), dBlock16(block16.size()), dBlock32(block32.size()), dPost(post.size()), dComb(comb.size()),
        dWeights(weights.size()), dWide(trunk.size()), dParts(capacity * 24 * 8), dMix(capacity * 24);
    upload(dBlock16, block16);
    upload(dBlock32, block32);
    upload(dPost, post);
    upload(dComb, comb);
    upload(dWeights, weights);
    for (const bool compact : {true, false})
        for (const unsigned rows : {1u, 65u, 128u, 193u, 449u})
        {
            SCOPED_TRACE(testing::Message() << "rows " << rows << " BF16 block " << compact);
            llaminar2::deepseek4::HCWriteArgs h{};
            h.hc = 4;
            h.hidden = static_cast<int>(hidden);
            h.trunk = dTrunk.data;
            h.output = dTrunk.data;
            h.block = compact ? dBlock16.data : dBlock32.data;
            h.post = dPost.data;
            h.comb = dComb.data;
            std::vector<float> oracleTrunk, oracleMix;
            for (int run = 0; run < 3; ++run)
            {
                upload(dTrunk, trunk);
                upload(dMix, std::vector<float>(dMix.count, -3.0f));
                CUDA_OK(llaminar2::test::runDeepSeekV4HCWriteMix(run != 0, h, compact, rows, dWeights.data, dWide.data, dParts.data,
                    dMix.data, stream_));
                CUDA_OK(cudaStreamSynchronize(stream_));
                const auto gotTrunk = download(dTrunk), gotMix = download(dMix);
                if (!run)
                {
                    oracleTrunk = gotTrunk;
                    oracleMix = gotMix;
                    ASSERT_NE(std::memcmp(oracleTrunk.data(), trunk.data(), width * 2), 0);
                    ASSERT_NE(oracleMix[(rows - 1) * 24 + 23], -3.0f);
                    ASSERT_EQ(std::memcmp(oracleTrunk.data() + rows * width, trunk.data() + rows * width, (capacity - rows) * width * 4), 0);
                    continue;
                }
                EXPECT_EQ(std::memcmp(gotTrunk.data(), oracleTrunk.data(), oracleTrunk.size() * 4), 0) << "trunk, run " << run;
                EXPECT_EQ(std::memcmp(gotMix.data(), oracleMix.data(), oracleMix.size() * 4), 0) << "mixer, run " << run;
            }
        }
}
#else
// Manual filters must fail, not pass with zero executed tests; CMake registers the replay for Hopper split builds only.
TEST_F(DeepSeekV4CUDAKernels, HCWriteMixReplay)
{
    FAIL() << "The joint HC pass requires the CUDA 13 Hopper split build";
}
#endif
