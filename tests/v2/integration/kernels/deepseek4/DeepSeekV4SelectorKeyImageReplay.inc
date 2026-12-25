/**
 * @file DeepSeekV4SelectorKeyImageReplay.inc
 * @brief The prefill shortlist over the contiguous key image against direct reads of the key records, bit for bit.
 *
 * Included in Test__DeepSeekV4CUDAKernels.cpp.
 */
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "DeepSeekV4SelectorKeyImageReplay.h"

/**
 * @test Scores and selections: chunks without a competitive row, across the first one, with one row, off a 64-key tile and up to the last
 * pool row, several score passes, a striped participant, and a second run over the used bank.
 */
TEST_F(DeepSeekV4CUDAKernels, SelectorKeyImageReplay)
{
    using namespace llaminar2::deepseek4;
    constexpr int capacity = 700, poolRows = 1601, scoreRows = 96, topK = 512;
    constexpr std::size_t stride = IndexQuerySlot::strideBytes, entry = 132;
    std::mt19937 rng(730);
    // Finite E4M3 codes: exponent bit 6 stays clear.
    std::vector<std::uint8_t> query(capacity * stride), pool(poolRows * entry);
    for (auto *bytes : {&query, &pool})
        for (auto &b : *bytes) b = static_cast<std::uint8_t>(rng() & 0xbfu);
    const auto scale = [&](std::uint8_t *to) { const float v = std::ldexp(1.0f, int(rng() % 4u) - 2); std::memcpy(to, &v, 4); };
    for (int r = 0; r < capacity; ++r)
        for (unsigned h = 0; h < 64; ++h) scale(query.data() + r * stride + IndexQuerySlot::scaleOffset + 4 * h);
    for (int k = 0; k < poolRows; ++k) scale(pool.data() + k * entry + 128);
    auto weights = randomVector(capacity * 64, 731);
    for (auto &w : weights) w = std::fabs(w);
    DeviceBuffer<std::uint8_t> dQuery(query.size()), dPool(pool.size()), bank(selectorKeyImageBytes(poolRows));
    DeviceBuffer<float> dWeights(weights.size()), scores(std::size_t(scoreRows) * poolRows);
    DeviceBuffer<std::int32_t> positions(capacity), selected(std::size_t(capacity) * topK);
    upload(dQuery, query);
    upload(dPool, pool);
    upload(dWeights, weights);
    struct Case { int start, rows, degree, rank; };
    for (const auto &c : {Case{0, 600, 0, 0}, Case{1800, 700, 0, 0}, Case{2051, 1, 0, 0}, Case{3001, 333, 0, 0}, Case{5705, 699, 0, 0}, Case{2500, 700, 2, 1}})
    {
        SCOPED_TRACE(testing::Message() << "start " << c.start << " rows " << c.rows << " stripes " << c.degree);
        std::vector<std::int32_t> position(capacity);
        std::iota(position.begin(), position.end(), c.start);
        upload(positions, position);
        IndexerTopKArgs a{};
        a.extent.rows = c.rows;
        a.heads = 64;
        a.format = kHopperIndexerFormat;
        a.ratio = 4;
        a.topK = topK;
        a.poolRows = poolRows;
        a.scoreRows = scoreRows;
        a.positions = positions.data;
        a.query = reinterpret_cast<const float *>(dQuery.data);
        a.weights = dWeights.data;
        a.weightScale = 0.125f;
        a.pool = dPool.data;
        a.scores = scores.data;
        a.selected = selected.data;
        std::vector<std::vector<std::uint32_t>> oracle;
        for (int run = 0; run < 3; ++run)
        {
            upload(scores, std::vector<float>(scores.count, -7.0f));
            upload(selected, std::vector<std::int32_t>(selected.count, -9));
            if (run == 1) upload(bank, std::vector<std::uint8_t>(bank.count, 0x3cu));
            CUDA_OK(llaminar2::test::runDeepSeekV4SelectorShortlist(run != 0, a, bank.data, stream_));
            CUDA_OK(cudaStreamSynchronize(stream_));
            const auto s = download(scores);
            const auto ids = download(selected);
            std::vector<std::vector<std::uint32_t>> got(2);
            for (float v : s) got[0].push_back(std::bit_cast<std::uint32_t>(v));
            for (auto v : ids) got[1].push_back(static_cast<std::uint32_t>(v));
            if (!run)
            {
                oracle = got;
                const bool competitive = c.start + c.rows > (topK + 1) * 4 - 1;
                ASSERT_EQ(std::any_of(s.begin(), s.end(), [](float v) { return v != -7.0f; }), competitive);
                ASSERT_NE(ids[0], -9);
                continue;
            }
            EXPECT_TRUE(got[0] == oracle[0]) << "scores, run " << run;
            EXPECT_TRUE(got[1] == oracle[1]) << "selected keys, run " << run;
        }
    }
}
#else
// Manual filters must fail, not pass with zero executed tests; CMake registers the replay for Hopper split builds only.
TEST_F(DeepSeekV4CUDAKernels, SelectorKeyImageReplay)
{
    FAIL() << "The selector key image requires the CUDA 13 Hopper split build";
}
#endif
