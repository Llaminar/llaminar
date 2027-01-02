/**
 * @file DeepSeekV41MemoryGeometry.cpp
 * @brief Checked bank offsets shared by the arena, the state owner and memory planning.
 */
#include "DeepSeekV41MemoryGeometry.h"

#include "DeepSeekV41Config.h"
#include "DeepSeekV41SizeArithmetic.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
using deepseek41::product;
using deepseek41::sum;

DeepSeekV41MemoryGeometry DeepSeekV41MemoryGeometry::fromConfig(const DeepSeekV41Config &m)
{
    const auto u = [](int value) { return static_cast<std::uint32_t>(value); };
    DeepSeekV41MemoryGeometry g{
        .layers = u(m.layers), .hidden = u(m.hidden), .heads = u(m.heads), .head_dim = u(m.headDim), .q_rank = u(m.qLoraRank),
        .output_groups = u(m.outputGroups), .output_rank = u(m.outputLoraRank), .window = u(m.window),
        .index_heads = u(m.indexerHeads), .index_dim = u(m.indexerHeadDim), .index_topk = u(m.indexerTopK),
        .candidate_blocks = u(m.candidateBlocks), .candidate_block_size = u(m.candidateBlockSize),
        .vocab = u(m.vocab), .experts = u(m.experts), .routes = u(m.expertsUsed), .expert_width = u(m.expertIntermediate),
        .engram_order = u(m.engram.maximumOrder), .engram_rows_per_layer = u(m.engram.rowsPerLayer()),
        .engram_row_elements = u(m.engram.rowElements), .engram_table_type = m.engram.tableType,
        .engram_row_bytes = static_cast<std::uint32_t>(m.engram.rowBytes), .engram_table_rows = m.engram.rows};
    for (const int layer : m.engram.layers) g.engram_layers.push_back(u(layer));
    for (int layer = 0; layer < m.layers; ++layer)
        if (m.layer(layer).kind == DeepSeekV41AttentionKind::Source)
        {
            g.source_layers.push_back(u(layer));
            g.source_ratios.push_back(u(m.layer(layer).ratio));
        }
    g.validate();
    return g;
}

void DeepSeekV41MemoryGeometry::validate() const
{
    const auto require = [](bool condition, const char *message) {
        if (!condition) throw std::invalid_argument(std::string("DeepSeek-V4.1 memory geometry: ") + message);
    };
    require(layers && hidden && heads && q_rank && output_groups && output_rank && window && index_heads && index_topk &&
                candidate_blocks && candidate_block_size && vocab && experts && routes && expert_width && engram_order && engram_rows_per_layer && engram_row_elements &&
                engram_row_bytes && engram_table_rows,
            "every dimension must be positive");
    require(windowFormat().valid() && compressedFormat().valid() && indexFormat().valid(), "a stored record is not representable");
    require(!source_layers.empty() && source_layers.size() == source_ratios.size() && source_layers.back() < layers &&
                std::ranges::adjacent_find(source_layers, std::greater_equal<>{}) == source_layers.end(),
            "KV sources must be increasing layers with one ratio each");
    require(!engram_layers.empty() && engram_layers.back() <= source_layers.back() &&
                std::ranges::adjacent_find(engram_layers, std::greater_equal<>{}) == engram_layers.end(),
            "n-gram layers must be increasing and not behind the last KV source");
    require(std::ranges::all_of(source_ratios, [](auto ratio) { return ratio == 1 || ratio == 2; }), "unsupported compression ratio");
}

DeepSeekV41StateLayout::DeepSeekV41StateLayout(DeepSeekV41MemoryGeometry geometry, int contextTokens)
    : geometry_(std::move(geometry)), context_(contextTokens)
{
    geometry_.validate();
    if (contextTokens <= 0) throw std::invalid_argument("DeepSeek-V4.1 state banks require a positive context");
    ring_words_ = product(geometry_.window, static_cast<std::size_t>(geometry_.windowFormat().bytes()) / 4);
}

int DeepSeekV41StateLayout::sourceOrdinal(int layer) const noexcept
{
    const auto found = std::ranges::find(geometry_.source_layers, static_cast<std::uint32_t>(layer));
    return layer < 0 || found == geometry_.source_layers.end() ? -1 : static_cast<int>(found - geometry_.source_layers.begin());
}

int DeepSeekV41StateLayout::poolRows(std::size_t source) const { return std::max(1, context_ / ratio(source)); }

std::size_t DeepSeekV41StateLayout::ringOffset(int layer) const
{
    if (layer < 0 || static_cast<std::uint32_t>(layer) >= geometry_.layers) throw std::out_of_range("DeepSeek-V4.1 ring layer");
    return product(static_cast<std::size_t>(layer), ring_words_);
}

std::size_t DeepSeekV41StateLayout::kvPoolOffset(std::size_t source) const
{
    std::size_t words = 0;
    for (std::size_t s = 0; s < source; ++s)
        words = sum(words, product(static_cast<std::size_t>(poolRows(s)), static_cast<std::size_t>(geometry_.compressedFormat().bytes()) / 4));
    return words;
}

std::size_t DeepSeekV41StateLayout::indexPoolOffset(std::size_t source) const
{
    std::size_t words = 0;
    for (std::size_t s = 0; s < source; ++s)
        words = sum(words, product(static_cast<std::size_t>(poolRows(s)), static_cast<std::size_t>(geometry_.indexFormat().bytes()) / 4));
    return words;
}

std::size_t DeepSeekV41StateLayout::carryOffset(std::size_t source) const
{
    std::size_t elements = 0;
    for (std::size_t s = 0; s < source; ++s)
        if (ratio(s) > 1) elements = sum(elements, product(static_cast<std::size_t>(ratio(s)), geometry_.head_dim));
    return elements;
}

std::size_t DeepSeekV41StateLayout::carryBankElements() const { return std::max<std::size_t>(1, carryOffset(sources())); }

DeepSeekV41PrefixSlotLayout::DeepSeekV41PrefixSlotLayout(const DeepSeekV41StateLayout &state)
{
    constexpr std::size_t kLine = 16;
    const auto place = [&](std::size_t &offset, std::size_t extent) {
        offset = words;
        words = sum(words, product((extent + kLine - 1) / kLine, kLine));
    };
    place(ring, state.ringBankWords());
    place(kvPool, state.kvPoolBankWords());
    place(indexPool, state.indexPoolBankWords());
    place(carryKV, state.carryBankElements());
    place(carryScore, state.carryBankElements());
    place(tokenHistory, state.tokenHistoryWords());
    place(logits, state.geometry().vocab);
}
} // namespace llaminar2
