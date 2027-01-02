/**
 * @file DeepSeekV41EngramLookup.h
 * @brief Host lookup of the n-gram rows that one chunk adds to the residual streams.
 *
 * An n-gram that ends at the first token of a chunk reaches back into earlier chunks. The request keeps the compressed
 * ids of its last maximumOrder - 1 tokens, position p in slot p % (maximumOrder - 1). Positions decide what may be read,
 * so a new request needs no clearing. The table itself belongs to HostImmutableRowProvider, in RAM or memory-mapped.
 */
#pragma once

#include "DeepSeekV41Config.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace llaminar2
{
class HostImmutableRowProvider;

/** @brief Hash, gather and decode for one admitted table; all storage belongs to the caller. */
class DeepSeekV41EngramLookup
{
public:
    /** @throws std::invalid_argument for a table that does not match the geometry. */
    DeepSeekV41EngramLookup(const DeepSeekV41EngramGeometry &geometry, std::shared_ptr<HostImmutableRowProvider> table);

    std::size_t historySlots() const noexcept { return static_cast<std::size_t>(geometry_.maximumOrder) - 1; }
    std::size_t rowBytes() const noexcept { return row_bytes_; }

    /**
     * @brief Table rows of every token for one Engram layer, by token, order and head.
     * @param layerIndex Position in the Engram layer list.
     * @param tokens Vocabulary ids of the chunk.
     * @param firstPosition Position of tokens[0].
     * @param history historySlots() compressed ids of earlier positions.
     * @param ids Receives tokens.size() * rowsPerLayer() rows.
     * @throws std::invalid_argument for wrong extents or a token outside the vocabulary.
     */
    void rowIds(int layerIndex, std::span<const std::int32_t> tokens, int firstPosition, std::span<const std::int32_t> history,
                std::span<std::int64_t> ids) const;
    /**
     * @brief Read and decode rows.
     * @param native ids.size() * rowBytes() bytes of scratch.
     * @param output ids.size() * rowElements values.
     */
    void gather(std::span<const std::int64_t> ids, std::span<std::byte> native, std::span<float> output) const;
    /** @brief Keep the chunk's last tokens; call after every layer of the chunk has hashed. */
    void storeHistory(std::span<const std::int32_t> tokens, int firstPosition, std::span<std::int32_t> history) const;

private:
    std::int32_t compressed(std::int32_t token) const;
    const DeepSeekV41EngramGeometry &geometry_;
    std::shared_ptr<HostImmutableRowProvider> table_;
    std::size_t row_bytes_ = 0;
};
} // namespace llaminar2
