/**
 * @file OrderedVisibleTileWork.h
 * @brief Device-callable native CTA indexing for monotonically visible prefixes.
 *
 * The row at absolute position p sees floor((p+1)/interval) entries. Each CTA
 * consumes one visible tile first and then grid-strides that row if more tiles
 * are visible than its admitted per-row parallelism. A selector and consumer
 * can use the same integer proof without a host count or a persistent row map.
 */
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_ORDERED_TILE_HD __host__ __device__
#else
#define LLAMINAR_ORDERED_TILE_HD
#endif

namespace llaminar2
{
    /** @brief Contiguous score rows after clipping a noncompetitive prefix. */
    struct OrderedVisibleTileSpan
    {
        std::uint32_t first;   ///< First absolute position after clipping.
        std::uint32_t rows;    ///< Live rows remaining, possibly zero.
        std::uint32_t skipped; ///< Prefix rows omitted from the original pass.

        /** @brief Clip the pass before counting or assigning its score CTAs. */
        [[nodiscard]] static LLAMINAR_ORDERED_TILE_HD constexpr OrderedVisibleTileSpan atOrAfter(
            std::uint32_t begin, std::uint32_t count, std::uint32_t firstAllowed) noexcept
        {
            const auto omit = firstAllowed > begin ? firstAllowed - begin : 0u;
            const auto skip = omit < count ? omit : count;
            return {begin + skip, count - skip, skip};
        }
    };

    /** @brief Original compact-score geometry with an admitted per-row parallelism bound. */
    struct OrderedVisibleTileWork
    {
        std::uint32_t interval; ///< Positive number of positions per completed entry.
        std::uint32_t tile;     ///< Positive number of entries per scoring CTA sweep.
        std::uint32_t cap;      ///< Positive max CTAs per row from pool and scheduling limits.

        /** @brief Sum capped tile counts at positions below one exclusive bound. */
        [[nodiscard]] LLAMINAR_ORDERED_TILE_HD constexpr std::uint64_t prefix(std::uint32_t end) const noexcept
        {
            // ceil(floor((p+1)/interval)/tile) = floor((p+1+(tile-1)*interval)/(tile*interval)).
            // The complete periods form a triangle up to cap; the remaining
            // (including all fully saturated periods) have the same height.
            const auto period = static_cast<std::uint64_t>(interval) * tile;
            const auto bias = static_cast<std::uint64_t>(interval) * (tile - 1u) + 1u;
            const auto endpoint = static_cast<std::uint64_t>(end) + bias;
            const auto full = endpoint / period;
            const auto ramp = full < cap ? full : cap;
            const auto inside = ramp == 0 ? 0u : (ramp - 1u) * ramp * period / 2u;
            return inside + ramp * (endpoint - ramp * period);
        }

        /** @brief Exact compact CTA count, using an admitted absolute half-open row span. */
        [[nodiscard]] LLAMINAR_ORDERED_TILE_HD constexpr std::uint64_t count(OrderedVisibleTileSpan span) const noexcept
        {
            return prefix(span.first + span.rows) - prefix(span.first);
        }

        /** @brief Locate the original pass-row and first tile within that row. */
        [[nodiscard]] LLAMINAR_ORDERED_TILE_HD constexpr bool locate(OrderedVisibleTileSpan span, std::uint64_t cta,
            std::uint32_t &passRow, std::uint32_t &keyTile) const noexcept
        {
            if (cta >= count(span)) return false;
            const auto target = prefix(span.first) + cta;
            std::uint32_t lo = 0, hi = span.rows;
            while (lo < hi)
            {
                const auto mid = lo + (hi - lo) / 2u;
                if (prefix(span.first + mid + 1u) <= target) lo = mid + 1u;
                else hi = mid;
            }
            passRow = span.skipped + lo;
            keyTile = static_cast<std::uint32_t>(target - prefix(span.first + lo));
            return true;
        }
    };
}

#undef LLAMINAR_ORDERED_TILE_HD
