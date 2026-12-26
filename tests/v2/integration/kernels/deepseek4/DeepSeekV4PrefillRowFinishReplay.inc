/**
 * @file DeepSeekV4PrefillRowFinishReplay.inc
 * @brief The prefill row finishers with one warp per row against the block-wide forms, bit for bit.
 *
 * Included in Test__DeepSeekV4CUDAKernels.cpp.
 */
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "DeepSeekV4PrefillRowFinishReplay.h"

/**
 * @test Compressor records, compressor carry, bottleneck rows and raw keys: chunks that start on and between interval borders, at
 * position zero and with fewer rows than one interval, operands off a 16-byte address, and a second run over used shared memory.
 */
TEST_F(DeepSeekV4CUDAKernels, PrefillRowFinishReplay)
{
    using namespace llaminar2::deepseek4;
    constexpr int capacity = 2049, poolRows = 1100;
    struct Stream
    {
        int width;
        std::vector<float> kv, score, ape, gain, stateKV, stateScore;
        DeviceBuffer<float> dKV, dScore, dApe, dGain, dStateKV, dStateScore;
        DeviceBuffer<std::uint8_t> pool;
        Stream(int d, unsigned seed, int entryBytes)
            : width(d), kv(randomVector(capacity * 2 * d, seed)), score(randomVector(capacity * 2 * d, seed + 1)),
              ape(randomVector(8 * d, seed + 2)), gain(randomVector(d, seed + 3)), stateKV(randomVector(16 * d, seed + 4)),
              stateScore(randomVector(16 * d, seed + 5)), dKV(kv.size() + 1), dScore(score.size() + 1), dApe(ape.size() + 1),
              dGain(gain.size() + 1), dStateKV(stateKV.size()), dStateScore(stateScore.size()), pool(std::size_t(poolRows) * entryBytes) {}
    };
    const CompressorGeometry attention{4, 512, poolRows, CompressedStream::Attention, 64};
    const CompressorGeometry indexer{4, 128, poolRows, CompressedStream::Indexer, 0, IndexerStorage::HopperE4M3};
    Stream main(512, 700, attention.entryBytes()), index(128, 710, indexer.entryBytes());
    const auto bottleneck = randomVector(capacity * 1024, 720), raw = randomVector(capacity * 512, 721), gainA = randomVector(1024, 722),
        gainR = randomVector(512, 723);
    DeviceBuffer<float> dBottleneck(bottleneck.size() + 1), dRaw(raw.size() + 1), dGainA(gainA.size() + 1), dGainR(gainR.size() + 1);
    DeviceBuffer<std::int32_t> positions(capacity);
    const auto rope = RopePolicy::make(64, 10000.0f, 0, 1.0f, 32.0f, 1.0f);
    const auto place = [&](DeviceBuffer<float> &to, const std::vector<float> &from, unsigned shift) {
        std::vector<float> image(to.count, -3.0f);
        std::copy(from.begin(), from.end(), image.begin() + shift);
        upload(to, image);
    };
    for (const unsigned shift : {0u, 1u})
        for (const auto &[start, rows] : {std::pair{0, 2048u}, std::pair{512, 2049u}, std::pair{1021, 1027u}, std::pair{5, 7u}, std::pair{2, 1u}, std::pair{3, 1u}})
        {
            SCOPED_TRACE(testing::Message() << "start " << start << " rows " << rows << " shift " << shift);
            std::vector<std::int32_t> position(capacity);
            std::iota(position.begin(), position.end(), start);
            upload(positions, position);
            llaminar2::test::PrefillRowFinishWork work{};
            work.rows = rows;
            work.aligned = !shift;
            const auto bind = [&](Stream &s, const CompressorGeometry &g, llaminar2::deepseek4::cuda::IngressCompactStateBinding &to) {
                auto &a = to.pool;
                a.geometry = g;
                a.positions = positions.data;
                a.kv = s.dKV.data + shift;
                a.score = s.dScore.data + shift;
                a.ape = s.dApe.data + shift;
                a.gain = s.dGain.data + shift;
                a.stateKV = to.stateKV = s.dStateKV.data;
                a.stateScore = to.stateScore = s.dStateScore.data;
                if (g.ropeDim) a.rope = rope;
                a.pool = s.pool.data;
            };
            bind(main, attention, work.attention);
            bind(index, indexer, work.indexer);
            work.bottleneck.headDim = 1024;
            work.bottleneck.gain = dGainA.data + shift;
            work.bottleneck.rope.ropeDim = 0;
            work.bottleneck.positions = positions.data;
            work.bottleneck.data = dBottleneck.data + shift;
            work.raw = work.bottleneck;
            work.raw.headDim = 512;
            work.raw.gain = dGainR.data + shift;
            work.raw.rope = rope;
            work.raw.quant = ActivationQuant::FP8NopeBF16Rope;
            work.raw.data = dRaw.data + shift;
            place(dGainA, gainA, shift);
            place(dGainR, gainR, shift);
            std::vector<std::vector<std::uint8_t>> oracle;
            for (int run = 0; run < 3; ++run)
            {
                for (auto *s : {&main, &index})
                {
                    place(s->dKV, s->kv, shift);
                    place(s->dScore, s->score, shift);
                    place(s->dApe, s->ape, shift);
                    place(s->dGain, s->gain, shift);
                    upload(s->dStateKV, s->stateKV);
                    upload(s->dStateScore, s->stateScore);
                    upload(s->pool, std::vector<std::uint8_t>(s->pool.count, 0xc3u));
                }
                place(dBottleneck, bottleneck, shift);
                place(dRaw, raw, shift);
                CUDA_OK(llaminar2::test::runDeepSeekV4PrefillRowFinish(run != 0, work, stream_));
                CUDA_OK(cudaStreamSynchronize(stream_));
                std::vector<std::vector<std::uint8_t>> got;
                const auto keep = [&](auto &buffer) {
                    const auto values = download(buffer);
                    const auto *const bytes = reinterpret_cast<const std::uint8_t *>(values.data());
                    got.emplace_back(bytes, bytes + values.size() * sizeof(values[0]));
                };
                for (auto *s : {&main, &index})
                {
                    keep(s->pool);
                    keep(s->dStateKV);
                    keep(s->dStateScore);
                }
                keep(dBottleneck);
                keep(dRaw);
                if (!run)
                {
                    oracle = got;
                    const auto published = std::count_if(oracle[0].begin(), oracle[0].end(), [](std::uint8_t b) { return b != 0xc3u; });
                    ASSERT_EQ(published > 0, (start + static_cast<int>(rows)) / 4 > start / 4);
                    ASSERT_NE(std::memcmp(oracle[7].data() + shift * 4, raw.data(), 512 * 4), 0);
                    continue;
                }
                for (std::size_t i = 0; i < oracle.size(); ++i)
                {
                    std::size_t differ = 0, at = 0;
                    for (std::size_t b = 0; b < oracle[i].size(); ++b)
                        if (got[i][b] != oracle[i][b] && !differ++) at = b;
                    EXPECT_EQ(differ, 0u) << "output " << i << ", run " << run << ": first at byte " << at << ", "
                        << int(got[i][at]) << " instead of " << int(oracle[i][at]);
                }
            }
        }
}
#else
// Manual filters must fail, not pass with zero executed tests; CMake registers the replay for Hopper split builds only.
TEST_F(DeepSeekV4CUDAKernels, PrefillRowFinishReplay)
{
    FAIL() << "The prefill row finishers require the CUDA 13 Hopper split build";
}
#endif
