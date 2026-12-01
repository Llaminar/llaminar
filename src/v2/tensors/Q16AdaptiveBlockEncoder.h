/**
 * @file Q16AdaptiveBlockEncoder.h
 * @brief Canonical adaptive Q16_1 codebook for tensor and packed KV publication.
 *
 * Every block owns its scale and exact integer sum. Callers choose physical
 * destination and work distribution; block boundaries, clipping, rounding,
 * and zero fill are identical whether bytes enter a ring or a packed page.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace llaminar2
{
/**
 * @brief Encode one independently scaled Q16_1 block.
 * @param source First live coordinate of the input block.
 * @param count Number of live coordinates, at most Block::BLOCK_SIZE.
 * @param block Caller-owned native destination; no allocation or other blocks are touched.
 */
template <typename Block>
void encodeAdaptiveQ16Block(const float *source, std::size_t count, Block &block)
{
    float max_abs = 0.0f;
    for (std::size_t i = 0; i < count; ++i)
        max_abs = std::max(max_abs, std::abs(source[i]));

    const float d = (max_abs > 1e-10f) ? (max_abs / 32767.0f) : 0.0f;
    block.d = d;
    std::int64_t sum = 0;
    if (d > 1e-10f)
    {
        const float inv_d = 1.0f / d;
        for (std::size_t i = 0; i < count; ++i)
        {
            const float scaled = source[i] * inv_d;
            const float clamped = std::max(-32767.0f, std::min(32767.0f, scaled));
            const auto code = static_cast<std::int16_t>(std::round(clamped));
            block.qs[i] = code;
            sum += static_cast<std::int64_t>(code);
        }
    }
    else
        std::fill_n(block.qs, count, 0);
    std::fill(block.qs + count, block.qs + Block::BLOCK_SIZE, 0);
    block.sum_qs = static_cast<std::int32_t>(sum);
}
} // namespace llaminar2
