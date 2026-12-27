/**
 * @file DeepSeekV4ServingSeats.cpp
 * @brief Regions and page sections in the order of DeepSeekV4MemoryGeometry::servingState().
 */
#include "models/deepseek4/DeepSeekV4ServingSeats.h"

#include <stdexcept>
#include <string>

namespace llaminar2
{
deepseek4::PreAttentionSeats deepSeekV4ServingSeats(const DeepSeekV4MemoryGeometry &model, const PagedBodyBinding &body, int layer)
{
    const auto require = [&](bool ok, const char *why) {
        if (!ok) throw std::invalid_argument("DeepSeek-V4 serving state of layer " + std::to_string(layer) + ": " + why);
    };
    require(body.model && body.seats && body.width == 1, "the body has no state of the model with one row for each request");
    const auto &session = *body.model;
    const auto declared = model.servingState();
    require(layer >= 0 && layer < static_cast<int>(model.compress_ratios.size()) && session.regions.size() == declared.regions.size() &&
                session.sections.size() == declared.sections.size(), "the session was built for another model");
    const auto at = model.servingLayer(layer);
    const auto ratio = model.compress_ratios[static_cast<std::size_t>(layer)];
    deepseek4::PreAttentionSeats seats{.seat = body.seats, .ring = reinterpret_cast<std::uint8_t *>(session.regions[at.region])};
    const auto compressor = [&](int index, std::size_t region) {
        const auto &section = session.sections[static_cast<std::size_t>(index)];
        const auto &expected = declared.sections[static_cast<std::size_t>(index)];
        require(section.row_bytes == expected.row_bytes && section.row_tokens == static_cast<std::uint32_t>(expected.row_tokens), "a page section has other rows");
        const auto entries = deepseek4::PagedEntries::of(section.rows, 0, session.frame_bytes, session.table, session.pages_per_request, section.row_bytes, session.page_tokens, ratio);
        require(entries.table != nullptr, "the rows of a page are no power of two");
        return deepseek4::PreAttentionSeats::Compressor{session.regions[region], session.regions[region + 1], entries};
    };
    if (at.pool >= 0) seats.attention = compressor(at.pool, at.region + 1);
    if (at.indexer >= 0) seats.indexer = compressor(at.indexer, at.region + 3);
    return seats;
}
} // namespace llaminar2
