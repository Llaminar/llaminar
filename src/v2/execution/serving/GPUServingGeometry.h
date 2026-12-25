/**
 * @file GPUServingGeometry.h
 * @brief Sizes of a serving session on one GPU, for the planner and for the session itself.
 */
#pragma once

#include "execution/serving/GPUServingPages.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace llaminar2
{
/** @brief Sizes of a session, fixed before any allocation. */
struct GPUServingGeometry
{
    std::uint32_t seats = 0, context = 0, page_rows = 0, frames = 0;
    std::uint32_t most_chunk_rows = 0;  ///< Rows of a prompt chunk, a power of two.
    std::uint32_t most_steps = 0;       ///< Of a window.
    std::uint32_t vocabulary = 0;
    GPUServingPages pages;              ///< What a frame holds.

    /** @return Why no session can have this geometry, or empty. */
    [[nodiscard]] std::string refusal() const;
    /** @return Bytes of the frames, and of all other memory of the session on the device. */
    [[nodiscard]] std::size_t frameBytes() const;
    [[nodiscard]] std::size_t controlBytes() const;
    /**
     * @brief Set @c frames to the pages that fit into @p bytes together with everything else of the session.
     * @param most_frames More are of no use.
     * @return False if not even one request with a full context fits.
     */
    [[nodiscard]] bool fit(std::size_t bytes, std::size_t most_frames);
    /** @return Pages of a request with a full context. */
    [[nodiscard]] std::uint32_t pagesPerRequest() const { return page_rows ? (context + page_rows - 1u) / page_rows : 0u; }

    /** @brief A named array of the session. This list gives the price, the allocation and the addresses. */
    struct Array { const char *name; std::size_t bytes; };
    [[nodiscard]] std::vector<Array> arrays() const;
    static constexpr std::size_t kArrayAlignment = 256;
    /** Commands of one seat between two windows: release, admit, force, and permit or cancel. */
    static constexpr std::size_t kCommandsPerSeat = 4;
};
} // namespace llaminar2
