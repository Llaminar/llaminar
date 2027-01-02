/**
 * @file DeepSeekV41EngramLookup.cpp
 * @brief Chunk-invariant n-gram rows over the shared immutable row table.
 */
#include "DeepSeekV41EngramLookup.h"

#include "../../kernels/qwen4exp/ImmutableLookupKernels.h" // The row decoder is shared; nothing else of that model is used.
#include "../../loaders/HostImmutableRowProvider.h"
#include "../../loaders/ModelLoader.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace llaminar2
{
namespace
{
constexpr std::size_t kMaximumOrder = 16;
void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeek-V4.1 Engram: ") + message);
}
} // namespace

DeepSeekV41EngramLookup::DeepSeekV41EngramLookup(const DeepSeekV41EngramGeometry &geometry, std::shared_ptr<HostImmutableRowProvider> table)
    : geometry_(geometry), table_(std::move(table))
{
    require(geometry_.maximumOrder >= 2 && static_cast<std::size_t>(geometry_.maximumOrder) <= kMaximumOrder, "unsupported n-gram order");
    require(table_ != nullptr, "the row table was not admitted");
    const auto &source = table_->source();
    require(source.rows == geometry_.rows && std::cmp_equal(source.row_elements, geometry_.rowElements), "the row table differs from the model directory");
    row_bytes_ = source.rowBytes();
}

std::int32_t DeepSeekV41EngramLookup::compressed(std::int32_t token) const
{
    require(token >= 0 && static_cast<std::size_t>(token) < geometry_.tokenMap.size(), "token outside the vocabulary");
    return geometry_.tokenMap[static_cast<std::size_t>(token)];
}

void DeepSeekV41EngramLookup::rowIds(int layerIndex, std::span<const std::int32_t> tokens, int firstPosition,
                                     std::span<const std::int32_t> history, std::span<std::int64_t> ids) const
{
    const auto width = static_cast<std::size_t>(geometry_.rowsPerLayer());
    require(firstPosition >= 0 && history.size() == historySlots() && ids.size() == tokens.size() * width, "lookup extents do not match");
    std::array<std::int32_t, kMaximumOrder> ngram;
    for (std::size_t row = 0; row < tokens.size(); ++row)
    {
        for (int back = 0; back < geometry_.maximumOrder; ++back)
        {
            const auto position = static_cast<std::int64_t>(firstPosition) + static_cast<std::int64_t>(row) - back;
            ngram[static_cast<std::size_t>(back)] = position < 0 ? geometry_.compressedPad
                : position >= firstPosition ? compressed(tokens[static_cast<std::size_t>(position - firstPosition)])
                                            : history[static_cast<std::size_t>(position) % history.size()];
        }
        geometry_.hash(layerIndex, std::span(ngram).first(static_cast<std::size_t>(geometry_.maximumOrder)), ids.subspan(row * width, width));
    }
}

void DeepSeekV41EngramLookup::gather(std::span<const std::int64_t> ids, std::span<std::byte> native, std::span<float> output) const
{
    require(native.size() == ids.size() * row_bytes_ && output.size() == ids.size() * static_cast<std::size_t>(geometry_.rowElements),
            "gather extents do not match");
    if (ids.empty()) return;
    (void)table_->gather(ids, native);
    qwen4exp::decodeCPUImmutableLookupRows(ggufToTensorType(table_->source().format), geometry_.rowElements, row_bytes_, native.data(),
                                           ids.size(), output.data());
}

void DeepSeekV41EngramLookup::storeHistory(std::span<const std::int32_t> tokens, int firstPosition, std::span<std::int32_t> history) const
{
    require(firstPosition >= 0 && history.size() == historySlots(), "history extent does not match");
    for (std::size_t row = tokens.size() - std::min(tokens.size(), history.size()); row < tokens.size(); ++row)
        history[(static_cast<std::size_t>(firstPosition) + row) % history.size()] = compressed(tokens[row]);
}
} // namespace llaminar2
