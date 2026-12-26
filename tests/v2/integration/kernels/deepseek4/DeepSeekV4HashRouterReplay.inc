/**
 * @file DeepSeekV4HashRouterReplay.inc
 * @brief The 256-expert prefill router with a hash table, image rows and a score ranking against the general phase, bit for bit.
 *
 * Included in Test__DeepSeekV4CUDAKernels.cpp.
 */
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "DeepSeekV4HashRouterReplay.h"

/**
 * @test Probabilities, expert IDs and route weights are equal for full and partial 128-row tiles. The table holds experts with
 * equal scores and rows that name an expert twice; image rows of a hash layer are ranked. Rows past the live ones stay untouched.
 */
TEST_F(DeepSeekV4CUDAKernels, HashRouterReplay)
{
    constexpr std::size_t hidden = 4096, experts = 256, topK = 6, capacity = 450;
    constexpr int vocabulary = 1000, imageBase = 960, imageCount = 30;
    std::mt19937 rng(718);
    const auto words = [&](std::size_t n, float scale) {
        std::uniform_real_distribution<float> u(-scale, scale);
        std::vector<std::uint16_t> v(n);
        for (auto &x : v) x = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(u(rng)) >> 16);
        return v;
    };
    const auto rounded = words(capacity * hidden, 1.7f);
    auto gate = words(experts * hidden, 0.035f);
    for (const std::size_t same : {11, 200}) // equal scores: the lower expert wins
        std::copy_n(gate.begin() + 10 * hidden, hidden, gate.begin() + same * hidden);
    auto bias = randomVector(experts, 719, 0.3f);
    bias[11] = bias[200] = bias[10];
    const auto image = randomVector(experts, 720, 0.3f);
    std::vector<std::int32_t> text(capacity), mixed(capacity), table(vocabulary * topK);
    for (std::size_t row = 0; row < capacity; ++row)
    {
        text[row] = static_cast<std::int32_t>(rng() % imageBase);
        mixed[row] = row % 7 == 3 ? imageBase + static_cast<std::int32_t>(rng() % imageCount) : text[row];
    }
    for (std::size_t token = 0; token < vocabulary; ++token)
    {
        auto *const chosen = table.data() + token * topK;
        const auto first = rng() % experts;
        for (std::size_t k = 0; k < topK; ++k) chosen[k] = static_cast<std::int32_t>((first + k * 37u) % experts);
        if (token % 16 == 1) { chosen[0] = 11; chosen[3] = 200; chosen[5] = 10; }
        if (token % 16 == 2) chosen[4] = chosen[1];
    }
    DeviceBuffer<std::uint16_t> dRounded(rounded.size()), dGate(gate.size());
    DeviceBuffer<float> dBias(experts), dImage(experts), logits(capacity * experts), ids(capacity * topK), weights(capacity * topK);
    DeviceBuffer<std::int32_t> dText(capacity), dMixed(capacity), dTable(table.size());
    upload(dRounded, rounded);
    upload(dGate, gate);
    upload(dBias, bias);
    upload(dImage, image);
    upload(dText, text);
    upload(dMixed, mixed);
    upload(dTable, table);
    for (const bool hashed : {true, false})
        for (const bool images : {false, true})
            for (const unsigned rows : {1u, 65u, 128u, 193u, 449u})
            {
                SCOPED_TRACE(testing::Message() << "rows " << rows << " hash " << hashed << " images " << images);
                const llaminar2::test::HashRouterCase c{dRounded.data, dGate.data, hashed ? nullptr : dBias.data,
                    hashed ? dTable.data : nullptr, hashed ? vocabulary : 0, images ? dMixed.data : hashed ? dText.data : nullptr,
                    images ? dImage.data : nullptr, imageBase, imageCount, images ? 1.0f : 1.5f, logits.data, ids.data, weights.data};
                std::vector<float> oracle[3];
                for (int run = 0; run < 3; ++run)
                {
                    upload(logits, std::vector<float>(logits.count, -3.0f));
                    upload(ids, std::vector<float>(ids.count, -3.0f));
                    upload(weights, std::vector<float>(weights.count, -3.0f));
                    CUDA_OK(llaminar2::test::runDeepSeekV4HashRouter(run == 0, c, rows, stream_));
                    CUDA_OK(cudaStreamSynchronize(stream_));
                    std::vector<float> got[] = {download(logits), download(ids), download(weights)};
                    if (!run)
                    {
                        for (int part = 0; part < 3; ++part) oracle[part] = got[part];
                        ASSERT_NE(oracle[1][(rows - 1) * topK + topK - 1], -3.0f);
                        ASSERT_EQ(oracle[1][rows * topK], -3.0f);
                        if (hashed && !images) // The oracle itself follows the table.
                            for (std::size_t row = 0; row < rows; ++row)
                            {
                                const auto *const chosen = table.data() + text[row] * topK;
                                ASSERT_NE(std::find(chosen, chosen + topK, static_cast<std::int32_t>(oracle[1][row * topK])), chosen + topK);
                            }
                        continue;
                    }
                    for (int part = 0; part < 3; ++part)
                        EXPECT_EQ(std::memcmp(got[part].data(), oracle[part].data(), oracle[part].size() * 4), 0)
                            << (part == 0 ? "probabilities" : part == 1 ? "expert IDs" : "weights") << ", run " << run;
                }
            }
}
#else
// Manual filters must fail, not pass with zero executed tests; CMake registers the replay for Hopper split builds only.
TEST_F(DeepSeekV4CUDAKernels, HashRouterReplay)
{
    FAIL() << "The 256-expert router replay requires the CUDA 13 Hopper split build";
}
#endif
