/**
 * @file DeepSeekV4PrefillTileReplay.inc
 * @brief Verify explicit live BK64 tile addressing against the original native CUDA grid.
 */
#include "DeepSeekV4PrefillTileReplay.h"

/** @test Shrinking and empty replays preserve original packed-format bytes and exact native work. */
TEST_F(DeepSeekV4CUDAKernels, ResidentPrefillTensorTileReplay)
{
    namespace backend = llaminar2::test;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    const auto device = llaminar2::DeviceId::cuda(ordinal);
    ASSERT_NE(llaminar2::getBackendFor(device), nullptr);
    ASSERT_TRUE(llaminar2::cuda::prepareNativeIQGridTablesCUDA(ordinal));
    constexpr int n = 137, k = 256, capacity = 53;
    DeviceBuffer<std::int8_t> codes(capacity * k);
    DeviceBuffer<float> scales(capacity * k / 32), output(capacity * n + 2);
    DeviceBuffer<unsigned> counts(5);
    std::vector<std::int8_t> input(codes.count);
    for (std::size_t i = 0u; i < input.size(); ++i)
        input[i] = static_cast<std::int8_t>((i * 13u + (i / 59u) * 7u) % 255u - 127);
    upload(codes, input);
    upload(scales, randomVector(scales.count, 347, 0.075f));
    const std::vector<float> poison(output.count, -1503.125f);
    for (const auto *name : {"Q4_K", "Q8_0"})
    {
        SCOPED_TRACE(name);
        auto source = backend::quantizedVerifierFormat(name).create({n, k}, 933);
        auto prepared = backend::makeGpuPreparedGemm(source.get(), device, std::string("dsv4.qfn.prefill.tile.") + name);
        llaminar2::DeviceNativeQuantisedMatrixDesc weights;
        ASSERT_TRUE(prepared.kernel->inspectPreparedNativeQuantisedMatrixDesc(weights));
        const backend::PrefillTileReplayBinding live{weights, codes.data, scales.data, output.data + 1,
            counts.data, counts.data + 1, counts.data + 2, capacity};
        llaminar2::CUDAGraphCapture graph(stream_, ordinal);
        ASSERT_TRUE(graph.beginCapture());
        const auto recording = backend::recordResidentPrefillTileReplay(stream_, live);
        ASSERT_TRUE(graph.endCapture());
        CUDA_OK(recording);
        ASSERT_EQ(graph.computeNodeCount(), 2u); // One necessary selector plus one actual tile kernel.
        ASSERT_TRUE(graph.instantiate());
        EXPECT_EQ(graph.loweredLiveLaunchSiteCount(), 1u);
        for (const unsigned rows : {53u, 37u, 0u, 1u, 16u, 53u, 0u, 17u})
        {
            SCOPED_TRACE(rows);
            upload(output, poison);
            if (rows) CUDA_OK(backend::submitOriginalPrefillTileReplay(stream_, live, rows));
            const auto reference = download(output);
            upload(output, poison);
            constexpr unsigned guard = 0x7b83a291u;
            upload(counts, std::vector<unsigned>{rows, 0u, 0u, guard, guard});
            ASSERT_TRUE(graph.launch());
            const auto actual = download(output);
            const auto expectedTiles = ((rows + 15u) / 16u) * ((n + 63u) / 64u);
            EXPECT_EQ(download(counts), (std::vector<unsigned>{rows, std::min(expectedTiles, 3u), expectedTiles, guard, guard}));
            EXPECT_EQ(std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)), 0);
            EXPECT_EQ(actual.front(), poison.front());
            const auto suffix = 1u + static_cast<std::size_t>(rows) * n;
            EXPECT_TRUE(std::equal(actual.begin() + suffix, actual.end(), poison.begin() + suffix));
        }
    }
}
