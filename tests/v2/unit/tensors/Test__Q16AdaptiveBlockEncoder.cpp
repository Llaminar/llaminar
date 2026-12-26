/**
 * @file Test__Q16AdaptiveBlockEncoder.cpp
 * @brief The Q16_1 block encoders give the bytes of their scalar definition.
 */
#include "tensors/BlockStructures.h"
#include "tensors/Q16AdaptiveBlockEncoder.h"
#include "tensors/Q16QuantizeSIMD.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace llaminar2
{
namespace
{
/** @brief The codec as defined: one coordinate after the other, halves rounded away from zero. */
template <typename Block>
Block defined(const float *source, std::size_t count)
{
    Block block{};
    float max_abs = 0.0f;
    for (std::size_t i = 0; i < count; ++i) max_abs = std::max(max_abs, std::abs(source[i]));
    const float d = (max_abs > 1e-10f) ? (max_abs / 32767.0f) : 0.0f;
    block.d = d;
    std::int64_t sum = 0;
    if (d > 1e-10f)
    {
        const float inv_d = 1.0f / d;
        for (std::size_t i = 0; i < count; ++i)
        {
            const float clamped = std::max(-32767.0f, std::min(32767.0f, source[i] * inv_d));
            block.qs[i] = static_cast<std::int16_t>(std::round(clamped));
            sum += block.qs[i];
        }
    }
    block.sum_qs = static_cast<std::int32_t>(sum);
    return block;
}

template <typename Block>
void expectEqual(const Block &block, const Block &expected)
{
    EXPECT_EQ(std::bit_cast<std::uint32_t>(block.d), std::bit_cast<std::uint32_t>(expected.d));
    EXPECT_EQ(block.sum_qs, expected.sum_qs);
    EXPECT_TRUE(std::equal(std::begin(block.qs), std::end(block.qs), std::begin(expected.qs)));
}

/** @brief Pages use the first encoder; tensors and the ring use the second, which picks the instruction set at run time. */
template <typename Block>
void expectDefined(const std::vector<float> &source)
{
    const auto expected = defined<Block>(source.data(), source.size());
    Block page, tensor;
    std::memset(&page, 0x5a, sizeof(page));
    std::memset(&tensor, 0x5a, sizeof(tensor));
    encodeAdaptiveQ16Block(source.data(), source.size(), page);
    q16_detail::quantizeQ16Block(source.data(), tensor, source.size(), activeISALevel());
    expectEqual(page, expected);
    expectEqual(tensor, expected);
}

template <typename Block>
void expectDefinedForManyInputs()
{
    constexpr float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
    std::uint32_t seed = 7;
    const auto next = [&] { seed = 1664525u * seed + 1013904223u; return seed >> 8; };
    for (std::size_t count = 1; count <= Block::BLOCK_SIZE; ++count)
        for (int kind = 0; kind < 8; ++kind)
        {
            SCOPED_TRACE(testing::Message() << count << " coordinates, input " << kind);
            std::vector<float> source(count);
            for (auto &value : source)
            {
                value = static_cast<float>(static_cast<int>(next()) - (1 << 23)) / 65536.0f;
                if (kind == 1) value = static_cast<float>(static_cast<int>(next() % 65535) - 32767) / 2.0f; // Many halves.
                if (kind == 2) value *= 1e-13f;
                if (kind == 3) value *= 1e34f;
                if (kind == 4) value = next() % 3 ? 0.0f : -0.0f;
                if (kind == 5 && next() % 5 == 0) value = nan;
                if (kind == 6 && next() % 5 == 0) value = next() % 2 ? inf : -inf;
                if (kind == 7) value = std::bit_cast<float>(next() % 0x1000u);
            }
            // The largest value is a code of exactly 32767, so the codes of kind 1 are exact halves.
            if (kind == 1) source[count / 2] = next() % 2 ? 32767.0f : -32767.0f;
            expectDefined<Block>(source);
        }
}
} // namespace

/** @test Every block size and count, with halves, tiny, huge, zero, NaN and infinite coordinates. */
TEST(Q16AdaptiveBlockEncoder, BytesEqualTheScalarDefinition)
{
    expectDefinedForManyInputs<Q16_1Block>();
    expectDefinedForManyInputs<Q16_1Block_64>();
    expectDefinedForManyInputs<Q16_1Block_128>();
}

/** @test The rounding without a library call gives the integer of std::round(), here for every 101st float up to the largest code. */
TEST(Q16AdaptiveBlockEncoder, RoundingEqualsTheLibrary)
{
    std::uint64_t different = 0;
    for (std::uint32_t bits = 0; bits <= std::bit_cast<std::uint32_t>(32767.0f); bits += 101)
        for (const float value : {std::bit_cast<float>(bits), -std::bit_cast<float>(bits)})
            different += static_cast<std::int32_t>(value + std::copysign(0x1.fffffep-2f, value)) !=
                static_cast<std::int32_t>(std::round(value));
    EXPECT_EQ(different, 0u);
}
} // namespace llaminar2
