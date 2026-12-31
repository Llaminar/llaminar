/**
 * @file ServingPoolShape.h
 * @brief The numbers that decide how a pool of KV pages behaves, whatever its pages hold.
 */
#pragma once

#include <algorithm>
#include <cstddef>

namespace llaminar2
{
/**
 * @brief How many of everything a pool has.
 *
 * The ranks of a tensor-parallel server make every decision about their pools
 * alike. That needs pools of one shape, so each rank plans its own, and then
 * all of them take the smallest of each number.
 */
struct ServingPoolShape
{
    std::size_t frames = 0;        ///< Pages of the main history.
    std::size_t idle_prefixes = 0; ///< Cached prompts besides one per seat.
    std::size_t terminal_rows = 0; ///< Kept logits.
    std::size_t images = 0;        ///< Saved recurrent states.

    /** @return A shape that fits wherever @p a or @p b fits. */
    static ServingPoolShape smallest(const ServingPoolShape &a, const ServingPoolShape &b) noexcept
    {
        return {std::min(a.frames, b.frames), std::min(a.idle_prefixes, b.idle_prefixes),
            std::min(a.terminal_rows, b.terminal_rows), std::min(a.images, b.images)};
    }
    friend bool operator==(const ServingPoolShape &, const ServingPoolShape &) = default;
};
} // namespace llaminar2
