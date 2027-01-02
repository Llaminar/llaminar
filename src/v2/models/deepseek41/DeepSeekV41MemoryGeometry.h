/**
 * @file DeepSeekV41MemoryGeometry.h
 * @brief DeepSeek-V4.1 dimensions for memory planning, without the graph or the model file.
 */
#pragma once

#include "kernels/deepseek41/DeepSeekV41KVFormat.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace llaminar2
{
class DeepSeekV41Config;

/** @brief Metadata-only geometry; planning prices with it exactly the arena roots that the graph allocates. */
struct DeepSeekV41MemoryGeometry
{
    std::uint32_t layers = 0, hidden = 0, heads = 0, head_dim = 0, q_rank = 0, output_groups = 0, output_rank = 0, window = 0;
    std::uint32_t index_heads = 0, index_dim = 0, index_topk = 0, candidate_blocks = 0, candidate_block_size = 0;
    std::uint32_t vocab = 0, experts = 0, routes = 0, expert_width = 0;
    std::uint32_t engram_order = 0, engram_rows_per_layer = 0, engram_row_elements = 0;
    std::uint32_t engram_table_type = 0, engram_row_bytes = 0; ///< GGUFTensorType and native bytes of one row.
    std::uint64_t engram_table_rows = 0;
    std::vector<std::uint32_t> engram_layers; ///< Layers that read the table, in layer order.
    std::vector<std::uint32_t> source_layers; ///< KV sources in layer order.
    std::vector<std::uint32_t> source_ratios; ///< Tokens per compressed entry of each source.
    static DeepSeekV41MemoryGeometry fromConfig(const DeepSeekV41Config &model);
    /** @throws std::invalid_argument for geometry without a stored format or with inconsistent sources. */
    void validate() const;
    deepseek41::WindowKVFormat windowFormat() const noexcept { return {static_cast<int>(head_dim)}; }
    deepseek41::CompressedKVFormat compressedFormat() const noexcept { return {static_cast<int>(head_dim)}; }
    deepseek41::IndexKeyFormat indexFormat() const noexcept { return {static_cast<int>(index_dim)}; }
    bool operator==(const DeepSeekV41MemoryGeometry &) const = default;
};

/** @brief What one of several participants computes of the dense layers. Everything that is not named here is computed by each of them. */
struct DeepSeekV41DenseShare
{
    std::uint32_t heads = 0, output_groups = 0; ///< Whole output groups of the attention and the heads that they read.
    std::uint32_t shared_width = 0;             ///< Inner values of the shared expert.
    std::uint32_t participants = 1;
    /** @return The share of a participant that computes the dense layers alone. */
    static DeepSeekV41DenseShare whole(const DeepSeekV41MemoryGeometry &g) noexcept { return {g.heads, g.output_groups, g.expert_width, 1}; }
    bool operator==(const DeepSeekV41DenseShare &) const = default;
};

/**
 * @brief Where each layer's state lies in the persistent banks of one request.
 * @details Every layer owns a raw window ring. Only a KV source owns compressed KV, index keys and, above ratio 1, an
 * open compressor group; layers behind it read them. Packed banks are addressed in INT32 words, carries in FP32 elements.
 */
class DeepSeekV41StateLayout
{
public:
    /** @throws std::invalid_argument for invalid geometry or a non-positive context. */
    DeepSeekV41StateLayout(DeepSeekV41MemoryGeometry geometry, int contextTokens);

    const DeepSeekV41MemoryGeometry &geometry() const noexcept { return geometry_; }
    int contextTokens() const noexcept { return context_; }
    std::size_t sources() const noexcept { return geometry_.source_layers.size(); }
    /** @return Position of @p layer among the KV sources, or -1. */
    int sourceOrdinal(int layer) const noexcept;
    int ratio(std::size_t source) const { return static_cast<int>(geometry_.source_ratios.at(source)); }
    /** @return Entries that can complete inside the context; at least one so that every bank has storage. */
    int poolRows(std::size_t source) const;

    std::size_t ringWords() const noexcept { return ring_words_; }
    std::size_t ringOffset(int layer) const;
    std::size_t kvPoolOffset(std::size_t source) const;
    std::size_t indexPoolOffset(std::size_t source) const;
    /** @return Element offset of a source's open group in the KV carry and in the score carry. */
    std::size_t carryOffset(std::size_t source) const;

    std::size_t ringBankWords() const noexcept { return ring_words_ * geometry_.layers; }
    std::size_t kvPoolBankWords() const { return kvPoolOffset(sources()); }
    std::size_t indexPoolBankWords() const { return indexPoolOffset(sources()); }
    std::size_t carryBankElements() const;
    /** @return Compressed ids of earlier tokens that the n-grams of the next token need. */
    std::size_t tokenHistoryWords() const noexcept { return std::max<std::size_t>(1, geometry_.engram_order - 1u); }

private:
    DeepSeekV41MemoryGeometry geometry_;
    int context_ = 0;
    std::size_t ring_words_ = 0;
};

/**
 * @brief One saved copy of the state of a request, in INT32 words: every bank at its full extent, then the logits of the last prompt row.
 * @details The pools only fill up to the saved length, so a copy moves their live rows and the fixed banks. Rings and open groups are valid at
 * the saved length only, therefore a slot is continued at its end or not at all.
 */
struct DeepSeekV41PrefixSlotLayout
{
    explicit DeepSeekV41PrefixSlotLayout(const DeepSeekV41StateLayout &state);
    std::size_t ring = 0, kvPool = 0, indexPool = 0, carryKV = 0, carryScore = 0, tokenHistory = 0, logits = 0;
    std::size_t words = 0; ///< Extent of one slot.
};
} // namespace llaminar2
