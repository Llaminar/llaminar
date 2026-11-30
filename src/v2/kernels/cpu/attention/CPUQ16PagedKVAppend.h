/**
 * @file CPUQ16PagedKVAppend.h
 * @brief Produce native Q16_1 K/V blocks directly into an admitted packed layer.
 *
 * The caller has already selected the request's projection basis. This
 * producer encodes live rows only and preserves the ring encoder's scale,
 * rounding and block sum. A PMA append transaction owns the destination;
 * neither a temporary tensor nor a contiguous history is materialized.
 */
#pragma once

#include "kernels/cpu/rotation/ActivationRotation.h"
#include "kernels/kvcache/KVStorageLayout.h"
#include "planning/PhysicalPagePool.h"
#include "tensors/BlockStructures.h"
#include "tensors/Q16AdaptiveBlockEncoder.h"

#include <algorithm>
#include <array>
#include <span>
#include <stdexcept>

namespace llaminar2
{
/**
 * @brief Append token-major K then V native blocks for each live row of one layer.
 * @param destination The original append frontier; its caller seats the exact bytes.
 * @param layer Named physical layer receiving this row interval.
 * @param keys Exact FP32 K projection rows.
 * @param values Exact FP32 V projection rows.
 * @param heads Actual local KV heads.
 * @param dimension Coordinates per head; heads must end at native block boundaries.
 * @param rotation The graph's original per-head rotation, or null for plain Q16.
 * @throws std::invalid_argument On invalid or overlapping source banks.
 */
inline void appendCPUQ16KVRows(PhysicalPagePool::AppendPlan &destination,
    PhysicalPagePool::FrameLayer layer, std::span<const float> keys,
    std::span<const float> values, int heads, int dimension, const ActivationRotation *rotation)
{
    const auto head = Q16KVBlockLayout::forHead(dimension);
    if (!head.wholeHeadBlocks() || dimension > Q16KVBlockLayout::kMaxAttentionHeadDimension ||
        (rotation && dimension % rotation->block_dim() != 0) ||
        heads <= 0 || keys.empty() || values.size() != keys.size())
        throw std::invalid_argument("Packed Q16 KV append requires exact rows of whole native head blocks");
    const auto width = static_cast<std::size_t>(heads) * dimension;
    if (keys.size() % width || destination.overlaps(std::as_bytes(keys)) ||
        destination.overlaps(std::as_bytes(values)))
        throw std::invalid_argument("Packed Q16 KV append requires disjoint complete source rows");

    const auto encode = [&]<typename Block>() {
        constexpr auto coordinates = Block::BLOCK_SIZE;
        alignas(64) std::array<float, Q16KVBlockLayout::kMaxAttentionHeadDimension> rotated;
        for (std::size_t row = 0; row < keys.size(); row += width)
        {
            for (const auto operand : {keys.subspan(row, width), values.subspan(row, width)})
            {
                for (std::size_t h = 0; h < width; h += dimension)
                {
                    const float *source = operand.data() + h;
                    if (rotation)
                    {
                        // A head owns whole rotation blocks. Rotating this copy is
                        // byte-equivalent to rotating the whole ring append row.
                        std::copy_n(source, dimension, rotated.data());
                        rotation->rotate_inplace(rotated.data(), dimension);
                        source = rotated.data();
                    }
                    for (std::size_t i = 0; i < static_cast<std::size_t>(dimension); i += coordinates)
                    {
                        Block block;
                        encodeAdaptiveQ16Block(source + i, coordinates, block);
                        destination.copyLayerNext(layer, std::as_bytes(std::span<const Block, 1>(&block, 1)));
                    }
                }
            }
        }
    };
    switch (head.blockSize())
    {
    case Q16BlockSize::BLOCK_32: return encode.template operator()<Q16_1Block>();
    case Q16BlockSize::BLOCK_64: return encode.template operator()<Q16_1Block_64>();
    case Q16BlockSize::BLOCK_128: return encode.template operator()<Q16_1Block_128>();
    }
    throw std::logic_error("Packed Q16 KV append lost its native block codec");
}
} // namespace llaminar2
