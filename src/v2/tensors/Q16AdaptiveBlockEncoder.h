/**
 * @file Q16AdaptiveBlockEncoder.h
 * @brief Canonical adaptive Q16_1 codebook for tensor and packed KV publication.
 *
 * Every block owns its scale and exact integer sum. Callers choose physical
 * destination and work distribution; block boundaries, clipping, rounding,
 * and zero fill are identical whether bytes enter a ring or a packed page.
 * The arithmetic is written once for the vector registers of the target.
 * Each lane is exact IEEE arithmetic, so the bytes do not depend on the width.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace llaminar2
{
/**
 * @brief Encode one independently scaled Q16_1 block.
 * @param source First live coordinate of the input block.
 * @param count Number of live coordinates, at most Block::BLOCK_SIZE.
 * @param block Caller-owned native destination; no allocation or other blocks are touched.
 */
template <typename Block>
inline void encodeAdaptiveQ16Block(const float *source, std::size_t count, Block &block)
{
#if defined(__AVX512F__)
    constexpr std::size_t kBytes = 64;
#elif defined(__AVX2__)
    constexpr std::size_t kBytes = 32;
#else
    constexpr std::size_t kBytes = 16;
#endif
    constexpr std::size_t kLanes = kBytes / sizeof(float);
    static_assert(Block::BLOCK_SIZE % kLanes == 0);
    using Floats [[gnu::vector_size(kBytes)]] = float;
    using Ints [[gnu::vector_size(kBytes)]] = std::int32_t;
    using Codes [[gnu::vector_size(kBytes / 2)]] = std::int16_t;

    // Coordinates past count are zero: they get code 0 and change neither the scale nor the sum.
    const auto load = [&](std::size_t at) {
        Floats lanes{};
        if (count - at >= kLanes) std::memcpy(&lanes, source + at, sizeof(lanes));
        else std::memcpy(&lanes, source + at, (count - at) * sizeof(float));
        return lanes;
    };
    Floats largest{};
    for (std::size_t at = 0; at < count; at += kLanes)
    {
        const Floats value = load(at);
        const Floats magnitude = value < 0.0f ? -value : value;
        largest = largest < magnitude ? magnitude : largest; // NaN never becomes the scale.
    }
    float max_abs = 0.0f;
    for (std::size_t lane = 0; lane < kLanes; ++lane)
        max_abs = std::max(max_abs, largest[lane]);

    const float d = (max_abs > 1e-10f) ? (max_abs / 32767.0f) : 0.0f;
    block.d = d;
    block.sum_qs = 0;
    std::size_t at = 0;
    if (d > 1e-10f)
    {
        const float inv_d = 1.0f / d;
        Ints sums{};
        for (; at < count; at += kLanes)
        {
            const Floats scaled = load(at) * inv_d;
            const Floats upper = scaled < 32767.0f ? scaled : 32767.0f; // NaN becomes the largest code.
            const Floats clamped = upper > -32767.0f ? upper : -32767.0f;
            // Halves are rounded away from zero. x86 has no such instruction, but
            // adding the largest float below one half and truncating gives the same integer.
            const Floats half = clamped < 0.0f ? -0x1.fffffep-2f : (Floats{} + 0x1.fffffep-2f);
            const Ints codes = __builtin_convertvector(clamped + half, Ints);
            sums += codes;
            const Codes stored = __builtin_convertvector(codes, Codes);
            std::memcpy(block.qs + at, &stored, sizeof(stored));
        }
        for (std::size_t lane = 0; lane < kLanes; ++lane)
            block.sum_qs += sums[lane];
    }
    std::fill(block.qs + at, block.qs + Block::BLOCK_SIZE, std::int16_t{0});
}
} // namespace llaminar2
