/**
 * @file DeepSeekV4ArchiveGeometry.h
 * @brief Exact live extents of DeepSeek-V4 attention state at prefix-cache boundaries.
 *
 * DeepSeek-V4 keeps its attention state in model-owned arena banks (see
 * DeepSeekV4BufferLayout.h). For a prefix archive the banks split into two
 * kinds of payload:
 *
 *  - Block payload: the compressed pool rows (and, on ratio-4 layers, the
 *    lightning-indexer key rows) completed inside one logical token block.
 *    Pools are append-only, so these rows are immutable once written and can
 *    be shared by every request whose prompt extends the block.
 *  - Endpoint payload: the state that only exists at the archive frontier L.
 *    The raw window ring holds positions [L - (window - 1), L), which is the
 *    oldest position sparse attention reads for any later row. The compressor
 *    state rings hold the positions a later pooled block still reads: the
 *    incomplete block, plus the previous block for ratio 4 because its pooled
 *    windows overlap.
 *
 * Every extent here is a pure function of immutable coordinates (layer ratio,
 * block range, frontier), so archive producers, consumers and memory admission
 * agree without observing live state. Allocation capacity is never a copy
 * extent: positions before the frontier that no reader can reach are omitted.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace llaminar2::deepseek4
{
/** @brief Archive-relevant geometry of one model layer. */
struct DeepSeekV4LayerArchive
{
    int ratio = 0;          ///< Compression ratio: 0 (window only), 4 (CSA) or 128 (HCA).
    int compressorWidth = 0; ///< FP32 channels of one main compressor state row (0 when ratio is 0).
    int indexerWidth = 0;    ///< FP32 channels of one indexer compressor state row (ratio 4 only).
};

/** @brief Half-open position or row range. */
struct DeepSeekV4ArchiveRange
{
    int begin = 0;
    int end = 0;
    [[nodiscard]] int count() const noexcept { return end > begin ? end - begin : 0; }
};

/** @brief Exact archive extents for one admitted DeepSeek-V4 bank layout. */
struct DeepSeekV4ArchiveGeometry
{
    int window = 0;              ///< Raw ring rows (the attention window).
    int contextTokens = 0;       ///< Admitted per-request context.
    std::size_t kvEntryBytes = 0;      ///< Packed raw/pool KV record.
    std::size_t indexerEntryBytes = 0; ///< Packed indexer key record.
    std::vector<DeepSeekV4LayerArchive> layers; ///< In model layer order.

    /** @brief Validate the declared geometry before any extent is published. */
    void validate() const
    {
        if (window <= 1 || contextTokens <= 0 || kvEntryBytes == 0 || indexerEntryBytes == 0 || layers.empty())
            throw std::invalid_argument("DeepSeek-V4 archive geometry is incomplete");
        for (const auto &layer : layers)
            if (!(layer.ratio == 0 || layer.ratio == 4 || layer.ratio == 128) ||
                (layer.ratio == 0) != (layer.compressorWidth == 0) || layer.compressorWidth < 0 ||
                (layer.ratio == 4) != (layer.indexerWidth > 0) || layer.indexerWidth < 0)
                throw std::invalid_argument("DeepSeek-V4 archive layer geometry is inconsistent");
    }

    /**
     * @brief Pool rows completed by positions [first, first + count).
     * @details Block b completes at position b * ratio + ratio - 1, so the rows
     * are [floor(first / ratio), floor((first + count) / ratio)).
     */
    [[nodiscard]] static DeepSeekV4ArchiveRange poolRows(int ratio, int first, int count)
    {
        if (ratio <= 0) return {};
        return {first / ratio, (first + count) / ratio};
    }

    /** @brief Positions of the raw window ring a row at or after @p frontier can read. */
    [[nodiscard]] DeepSeekV4ArchiveRange ringPositions(int frontier) const
    {
        return {std::max(0, frontier - (window - 1)), frontier};
    }

    /**
     * @brief Carried compressor positions a block completed at or after @p frontier reads.
     * @details The first such block starts at floor(frontier / ratio) * ratio.
     * Ratio 4 also reads the previous block (overlapping windows).
     */
    [[nodiscard]] static DeepSeekV4ArchiveRange carriedPositions(int ratio, int frontier)
    {
        if (ratio <= 0) return {};
        const int block = frontier / ratio * ratio;
        return {std::max(0, block - (ratio == 4 ? ratio : 0)), frontier};
    }

    /** @brief Block payload bytes of model layer @p layer for positions [first, first + count). */
    [[nodiscard]] std::size_t blockBytes(int layer, int first, int count) const
    {
        const auto &l = layerAt(layer);
        requireRange(first, count);
        const auto rows = static_cast<std::size_t>(poolRows(l.ratio, first, count).count());
        return rows * kvEntryBytes + (l.ratio == 4 ? rows * indexerEntryBytes : 0);
    }

    /** @brief Endpoint payload bytes of model layer @p layer at @p frontier. */
    [[nodiscard]] std::size_t layerEndpointBytes(int layer, int frontier) const
    {
        const auto &l = layerAt(layer);
        requireRange(0, frontier);
        std::size_t bytes = static_cast<std::size_t>(ringPositions(frontier).count()) * kvEntryBytes;
        const auto carried = static_cast<std::size_t>(carriedPositions(l.ratio, frontier).count());
        // Two FP32 banks per stream: projected kv and score + ape.
        bytes += carried * 2 * sizeof(float) * static_cast<std::size_t>(l.compressorWidth);
        bytes += carried * 2 * sizeof(float) * static_cast<std::size_t>(l.indexerWidth);
        return bytes;
    }

    /** @brief Endpoint payload bytes of every layer at @p frontier. */
    [[nodiscard]] std::size_t endpointBytes(int frontier) const
    {
        std::size_t bytes = 0;
        for (int layer = 0; layer < static_cast<int>(layers.size()); ++layer)
            bytes += layerEndpointBytes(layer, frontier);
        return bytes;
    }

    /**
     * @brief Largest block payload of all layers for any block of @p blockSize tokens.
     * @details Blocks start at multiples of @p blockSize. Completed-row counts
     * depend only on the start modulo each ratio, which repeats within 128
     * blocks, so the scan is bounded independently of the context.
     */
    [[nodiscard]] std::size_t maximumBlockBytes(int blockSize) const
    {
        if (blockSize <= 0) throw std::invalid_argument("DeepSeek-V4 archive block size must be positive");
        std::size_t maximum = 0;
        for (int block = 0; block <= 128; ++block)
        {
            const long long start = static_cast<long long>(block) * blockSize;
            if (start >= contextTokens) break;
            const int first = static_cast<int>(start);
            const int count = std::min(blockSize, contextTokens - first);
            std::size_t bytes = 0;
            for (int layer = 0; layer < static_cast<int>(layers.size()); ++layer)
                bytes += blockBytes(layer, first, count);
            maximum = std::max(maximum, bytes);
        }
        return maximum;
    }

    /**
     * @brief Largest endpoint payload at any admitted frontier.
     * @details Ring and carried counts are periodic in the frontier modulo 128
     * once it exceeds the window, so the scan covers the first window plus
     * one 256-position period below the context.
     */
    [[nodiscard]] std::size_t maximumEndpointBytes() const
    {
        std::size_t maximum = 0;
        const auto consider = [&](int frontier) { maximum = std::max(maximum, endpointBytes(frontier)); };
        for (int frontier = 0; frontier <= std::min(contextTokens, window + 256); ++frontier) consider(frontier);
        for (int frontier = std::max(0, contextTokens - 256); frontier <= contextTokens; ++frontier) consider(frontier);
        return maximum;
    }

private:
    const DeepSeekV4LayerArchive &layerAt(int layer) const
    {
        if (layer < 0 || layer >= static_cast<int>(layers.size()))
            throw std::out_of_range("DeepSeek-V4 archive layer is outside the model");
        return layers[static_cast<std::size_t>(layer)];
    }
    void requireRange(int first, int count) const
    {
        if (first < 0 || count < 0 || first > contextTokens || count > contextTokens - first)
            throw std::invalid_argument("DeepSeek-V4 archive range exceeds the admitted context");
    }
};
} // namespace llaminar2::deepseek4
