/**
 * @file ImmutableRowTableDescription.cpp
 * @brief Project the typed geometry of each model with an n-gram table to the neutral description.
 */
#include "ImmutableRowTableDescription.h"

#include "ModelMemoryProfile.h"
#include "loaders/ModelLoader.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
ImmutableRowTableExtent ImmutableRowTableDescription::extent() const
{
    if (row_bytes > std::numeric_limits<std::size_t>::max()) throw std::invalid_argument("Ngram planning requires representable source rows");
    const auto extent = ImmutableRowTableExtent::fromNative(static_cast<GGUFTensorType>(gguf_type), rows, static_cast<std::size_t>(row_bytes));
    if (extent.nativeBytes() != native_bytes) throw std::invalid_argument("Ngram native source extent disagrees with exact model metadata");
    return extent;
}

std::size_t ImmutableRowTableDescription::readersIn(int first_layer, int last_layer) const noexcept
{
    return static_cast<std::size_t>(std::ranges::count_if(reader_layers, [&](std::uint32_t layer) {
        return static_cast<std::int64_t>(layer) >= first_layer && static_cast<std::int64_t>(layer) <= last_layer;
    }));
}

std::optional<ImmutableRowTableDescription> immutableRowTableDescription(const ModelMemoryProfile &profile)
{
    if (const auto &g = profile.flash_next)
        return ImmutableRowTableDescription{.gguf_type = g->ple_table_gguf_type, .row_elements = g->ple_row_elements, .rows = g->ple_table_rows,
            .row_bytes = g->ple_table_row_bytes, .native_bytes = g->ple_table_native_bytes, .rows_per_token = g->ple_heads,
            .reader_layers = {g->ple_decoder_layer}};
    if (const auto &g = profile.deepseek_v41)
        return ImmutableRowTableDescription{.gguf_type = g->engram_table_type, .row_elements = g->engram_row_elements, .rows = g->engram_table_rows,
            .row_bytes = g->engram_row_bytes, .native_bytes = g->engram_table_rows * g->engram_row_bytes, .rows_per_token = g->engram_rows_per_layer,
            .reader_layers = g->engram_layers};
    return std::nullopt;
}
} // namespace llaminar2
