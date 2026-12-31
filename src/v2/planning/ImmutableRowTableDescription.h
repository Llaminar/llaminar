/**
 * @file ImmutableRowTableDescription.h
 * @brief What planning needs to know about the native n-gram row table of a model, whatever the model does with it.
 */
#pragma once

#include "loaders/ImmutableRowTableExtent.h"

#include <cstdint>
#include <optional>
#include <vector>

namespace llaminar2
{
struct ModelMemoryProfile;

/** @brief Original row geometry and the decoder layers that read it. */
struct ImmutableRowTableDescription
{
    std::uint32_t gguf_type = 0;        ///< Original GGUFTensorType.
    std::uint32_t row_elements = 0;     ///< Logical columns.
    std::uint64_t rows = 0, row_bytes = 0, native_bytes = 0;
    std::uint32_t rows_per_token = 0;   ///< Rows that one token reads for one reader layer; one gather serves one layer.
    std::vector<std::uint32_t> reader_layers; ///< Increasing decoder layers.

    /** @throws std::invalid_argument when the extent disagrees with the rows. */
    ImmutableRowTableExtent extent() const;
    /** @return Reader layers inside the inclusive layer range. */
    std::size_t readersIn(int first_layer, int last_layer) const noexcept;
    bool operator==(const ImmutableRowTableDescription &) const = default;
};

/** @return The table of the model, or nothing for a model without one. */
std::optional<ImmutableRowTableDescription> immutableRowTableDescription(const ModelMemoryProfile &profile);
} // namespace llaminar2
