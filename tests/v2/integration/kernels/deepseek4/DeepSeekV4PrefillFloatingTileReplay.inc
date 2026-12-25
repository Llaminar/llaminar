/**
 * @file DeepSeekV4PrefillFloatingTileReplay.inc
 * @brief Verify the resident floating projection tile against the original fixed-order block projection.
 */
#include "DeepSeekV4PrefillFloatingTileReplay.h"
#include <limits>

/** @test Every native floating encoding and delivery form keeps original bytes across row, column and K tails and reused scratch. */
TEST_F(DeepSeekV4CUDAKernels, ResidentPrefillFloatingTileReplay)
{
    namespace backend = llaminar2::test;
    using Encoding = backend::PrefillFloatingTileEncoding;
    using Form = backend::PrefillFloatingTileForm;
    int ordinal = -1;
    CUDA_OK(cudaGetDevice(&ordinal));
    // Fewer than 32 rows keeps the independent control on the original one-cell block projection.
    constexpr unsigned capacity = 21u, maxColumns = 137u, maxReduction = 16384u;
    constexpr unsigned rowTile = 8u, columnTile = 8u;
    struct Shape { unsigned columns, reduction; };
    // Column tails 1 and 5 of 8, a single column tile narrower than a warp set, K below one
    // lane set, K with a two-term second step, an unaligned multi-step K, and aligned K.
    // The position-major forms additionally see the released FFN HC mixer (N24, K16384),
    // an odd complete-step count against a two-step lookahead (K768) and N below one
    // tree round of a pass (N3, K513). Live rows 1-4 skip the second four-row pass.
    constexpr Shape shapes[]{{137u, 258u}, {5u, 31u}, {9u, 1000u}, {64u, 1024u}, {8u, 256u}, {17u, 1u},
        {24u, 16384u}, {24u, 768u}, {3u, 513u}};
    struct Case { Encoding encoding; Form form; };
    constexpr Case cases[]{{Encoding::FP32, Form::WarpColumn}, {Encoding::FP16, Form::WarpColumn},
        {Encoding::BF16, Form::WarpColumn}, {Encoding::FP32, Form::PositionMajor8x2},
        {Encoding::FP32, Form::PositionMajor8x1}, {Encoding::FP32, Form::PositionMajor4x2}};
    const auto formName = [](Form form) {
        switch (form)
        {
            case Form::PositionMajor8x2: return "position-major 8x2";
            case Form::PositionMajor8x1: return "position-major 8x1";
            case Form::PositionMajor4x2: return "position-major 4x2";
            default: return "warp-column";
        }
    };
    DeviceBuffer<float> input(capacity * maxReduction), output(capacity * maxColumns + 2u);
    DeviceBuffer<float> weights32(maxColumns * maxReduction);
    DeviceBuffer<std::uint16_t> weights16(maxColumns * maxReduction);
    DeviceBuffer<unsigned> counts(5);
    DeviceBuffer<const float *> aRefs(1), bRefs(1);
    DeviceBuffer<float *> cRefs(1);
    const std::vector<float> poison(output.count, -1503.125f);
    const auto bits = [](float value) { std::uint32_t word; std::memcpy(&word, &value, sizeof(word)); return word; };
    unsigned frame = 0u;
    for (const auto [encoding, form] : cases)
    {
        SCOPED_TRACE(encoding == Encoding::FP32 ? "FP32" : encoding == Encoding::FP16 ? "FP16" : "BF16");
        SCOPED_TRACE(formName(form));
        for (const auto [columns, reduction] : shapes)
        {
            SCOPED_TRACE(columns);
            SCOPED_TRACE(reduction);
            const auto values = randomVector(static_cast<std::size_t>(columns) * reduction, 6101u + frame, 0.07f);
            const void *weights = weights32.data;
            if (encoding == Encoding::FP32)
                upload(weights32, values);
            else
            {
                std::vector<std::uint16_t> words(values.size());
                std::mt19937 rng(7307u + frame);
                for (std::size_t i = 0u; i < words.size(); ++i)
                    // BF16 is the high half of the FP32 pattern. FP16 uses finite normal patterns
                    // with exponents 2^-7 to 2^3; both expand to FP32 without rounding.
                    words[i] = encoding == Encoding::BF16 ? static_cast<std::uint16_t>(bits(values[i]) >> 16)
                        : static_cast<std::uint16_t>((rng() & 0x8000u) | ((8u + rng() % 11u) << 10) | (rng() & 0x03ffu));
                upload(weights16, words);
                weights = weights16.data;
            }
            const backend::PrefillFloatingTileReplayBinding live{input.data, weights, output.data + 1,
                counts.data, counts.data + 1, counts.data + 2, capacity, columns, reduction, encoding, form};
            llaminar2::CUDAGraphCapture graph(stream_, ordinal);
            ASSERT_TRUE(graph.beginCapture());
            const auto recording = backend::recordResidentPrefillFloatingTileReplay(stream_, live);
            ASSERT_TRUE(graph.endCapture());
            CUDA_OK(recording);
            ASSERT_EQ(graph.computeNodeCount(), 2u); // One selector plus one tile kernel.
            ASSERT_TRUE(graph.instantiate());
            EXPECT_EQ(graph.loweredLiveLaunchSiteCount(), 1u);
            for (const unsigned rows : {21u, 8u, 0u, 1u, 7u, 9u, 16u, 17u, 21u, 0u, 3u})
            {
                SCOPED_TRACE(rows);
                // Mixed magnitudes make the K-chain partition and the reduction tree observable;
                // every row beyond the live prefix is NaN and must reach no output.
                auto activations = randomVector(static_cast<std::size_t>(capacity) * reduction, 911u + frame++, 0.23f);
                for (std::size_t i = 0u; i < activations.size(); ++i)
                {
                    if (i % 7u == 3u) activations[i] *= 4096.0f;
                    if (i % 11u == 5u) activations[i] *= 1.0f / 4096.0f;
                    if (i >= static_cast<std::size_t>(rows) * reduction) activations[i] = std::numeric_limits<float>::quiet_NaN();
                }
                upload(input, activations);
                upload(output, poison);
                if (rows)
                {
                    const float *hostA[]{input.data}, *hostB[]{static_cast<const float *>(weights)};
                    float *hostC[]{output.data + 1};
                    ASSERT_TRUE(cudaFp32_stage_batched_projection_pointers(aRefs.data, bRefs.data, cRefs.data,
                        hostA, hostB, hostC, 1, ordinal, stream_));
                    if (encoding == Encoding::FP32)
                        ASSERT_TRUE(cudaFp32_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data,
                            static_cast<int>(rows), static_cast<int>(columns), static_cast<int>(reduction), 1, ordinal, stream_));
                    else
                        ASSERT_TRUE(cudaFp32x16_tiny_batched_projection(aRefs.data, bRefs.data, cRefs.data,
                            static_cast<int>(rows), static_cast<int>(columns), static_cast<int>(reduction), 1,
                            encoding == Encoding::BF16 ? 1 : 0, ordinal, stream_));
                }
                const auto reference = download(output);
                upload(output, poison);
                constexpr unsigned guard = 0x7b83a291u;
                upload(counts, std::vector<unsigned>{rows, 0u, 0u, guard, guard});
                ASSERT_TRUE(graph.launch());
                const auto actual = download(output);
                const auto expectedTiles = ((rows + rowTile - 1u) / rowTile) * ((columns + columnTile - 1u) / columnTile);
                EXPECT_EQ(download(counts), (std::vector<unsigned>{rows,
                    std::min(expectedTiles, backend::kPrefillFloatingTileReplayCTAs), expectedTiles, guard, guard}));
                EXPECT_EQ(std::memcmp(reference.data(), actual.data(), actual.size() * sizeof(float)), 0);
                EXPECT_EQ(actual.front(), poison.front());
                // Stride of the destination is the projection's own column count.
                const auto suffix = 1u + static_cast<std::size_t>(rows) * columns;
                EXPECT_TRUE(std::equal(actual.begin() + suffix, actual.end(), poison.begin() + suffix));
                for (std::size_t i = 1u; i < suffix; ++i)
                    ASSERT_FALSE(std::isnan(actual[i])) << "inactive input reached output " << i - 1u;
            }
        }
    }
    // Signed-zero witness: every chain starts at +0, so FFMA(-0, +1, +0) = +0 and every
    // published cell is +0. A first term folded into a multiply would publish -0.
    {
        constexpr unsigned columns = 8u, reduction = 768u, rows = 8u;
        constexpr unsigned guard = 0x7b83a291u;
        upload(weights32, std::vector<float>(static_cast<std::size_t>(columns) * reduction, 1.0f));
        for (const auto form : {Form::WarpColumn, Form::PositionMajor8x2, Form::PositionMajor8x1, Form::PositionMajor4x2})
        {
            SCOPED_TRACE(formName(form));
            const backend::PrefillFloatingTileReplayBinding live{input.data, weights32.data, output.data + 1,
                counts.data, counts.data + 1, counts.data + 2, capacity, columns, reduction, Encoding::FP32, form};
            llaminar2::CUDAGraphCapture graph(stream_, ordinal);
            ASSERT_TRUE(graph.beginCapture());
            const auto recording = backend::recordResidentPrefillFloatingTileReplay(stream_, live);
            ASSERT_TRUE(graph.endCapture());
            CUDA_OK(recording);
            ASSERT_TRUE(graph.instantiate());
            upload(input, std::vector<float>(static_cast<std::size_t>(capacity) * reduction, -0.0f));
            upload(output, poison);
            upload(counts, std::vector<unsigned>{rows, 0u, 0u, guard, guard});
            ASSERT_TRUE(graph.launch());
            const auto actual = download(output);
            for (std::size_t i = 1u; i <= static_cast<std::size_t>(rows) * columns; ++i)
                ASSERT_EQ(bits(actual[i]), 0u) << "cell " << i - 1u;
            EXPECT_EQ(actual[1u + rows * columns], poison.front());
        }
    }
}
