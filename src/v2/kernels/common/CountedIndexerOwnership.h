/** @file CountedIndexerOwnership.h
 * @brief Assign live score tiles without splitting an already saturated row wave.
 */
#pragma once

#include "CountedIndexerKeyRanges.h"

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_INDEXER_OWNER_HD __host__ __device__
#else
#define LLAMINAR_INDEXER_OWNER_HD
#endif

namespace llaminar2::deepseek4
{
    /** @brief Nonempty consecutive keys of one original query group. */
    struct CountedIndexerOwnedRange { unsigned group, firstTile, pastTile; };

    /** @brief The same work domain has row or key cuts according to available parallelism. */
    struct CountedIndexerOwnership
    {
        CountedIndexerKeyRanges keys;
        unsigned ctas;

        struct Cursor
        {
            std::uint64_t next, end;
            unsigned group, step;
            [[nodiscard]] LLAMINAR_INDEXER_OWNER_HD constexpr bool more() const { return next < end; }
        };

        /** @brief Grid envelope required by one competitive pass, independent of radix. */
        [[nodiscard]] LLAMINAR_INDEXER_OWNER_HD constexpr unsigned scoreBlocks() const
        {
            if (keys.groups() >= ctas) return ctas;
            const auto tiles = keys.prefix(keys.groups());
            return tiles < ctas ? static_cast<unsigned>(tiles) : ctas;
        }

        /** @brief Use exactly the live-pitch cyclic group map when row groups fill the grid. */
        [[nodiscard]] LLAMINAR_INDEXER_OWNER_HD constexpr Cursor begin(unsigned block) const
        {
            const auto groups = keys.groups();
            if (groups >= ctas) return {block, groups, block, ctas};
            const auto tiles = keys.prefix(groups);
            const auto lo = keys.boundary(tiles, block, ctas);
            const auto hi = keys.boundary(tiles, block + 1u, ctas);
            return {lo, hi, lo < hi ? keys.locate(lo) : groups, 0u};
        }

        /** @brief Advance without prefix or locate work for any row-aligned cursor. */
        [[nodiscard]] LLAMINAR_INDEXER_OWNER_HD constexpr CountedIndexerOwnedRange take(Cursor &cursor) const
        {
            const auto group = cursor.group;
            const auto tiles = keys.tiles(group);
            if (cursor.step)
            {
                cursor.next += cursor.step;
                cursor.group += cursor.step;
                return {group, 0u, tiles};
            }
            const auto base = keys.prefix(group);
            const auto groupEnd = base + tiles;
            const auto stop = cursor.end < groupEnd ? cursor.end : groupEnd;
            const auto first = cursor.next;
            cursor.next = stop;
            ++cursor.group;
            return {group, static_cast<unsigned>(first - base), static_cast<unsigned>(stop - base)};
        }
    };
}

#undef LLAMINAR_INDEXER_OWNER_HD
