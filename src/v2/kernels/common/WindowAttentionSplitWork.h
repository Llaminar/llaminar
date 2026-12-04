/**
 * @file WindowAttentionSplitWork.h
 * @brief Device-owned active prefix of an immutable split attention program.
 *
 * Partition boundaries are numerical. Compact selection stops at its visible
 * prefix but the original partition plan spans topK logical slots. Omitting
 * only empty suffix partitions keeps every live key in its original tile.
 */
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_WINDOW_SPLIT_HD __host__ __device__
#else
#define LLAMINAR_WINDOW_SPLIT_HD
#endif

namespace llaminar2
{
    /** @brief Fixed original window geometry for one history-bearing row. */
    struct WindowAttentionSplitWork
    {
        std::uint32_t window;
        std::uint32_t interval; ///< Zero only for the raw-window policy.
        std::uint32_t selectionCap; ///< Zero for raw/exhaustive, otherwise original shortlist pitch.
        std::uint32_t partitions; ///< Positive immutable split count.

        /** @return Number of original partitions containing at least one key at the supplied position. */
        [[nodiscard]] LLAMINAR_WINDOW_SPLIT_HD constexpr unsigned activeChunks(unsigned position, unsigned tile) const noexcept
        {
            const auto frontier = static_cast<std::uint64_t>(position) + 1u;
            const auto raw = frontier < window ? frontier : window;
            const auto visible = interval ? frontier / interval : 0u;
            const auto nominal = raw + (selectionCap ? selectionCap : visible);
            const auto live = raw + (selectionCap && selectionCap < visible ? selectionCap : visible);
            const auto nominalTiles = 1u + (nominal - 1u) / tile;
            const auto liveTiles = 1u + (live - 1u) / tile;
            const auto tilesPerPartition = 1u + (nominalTiles - 1u) / partitions;
            return static_cast<unsigned>(1u + (liveTiles - 1u) / tilesPerPartition);
        }
    };
}
#undef LLAMINAR_WINDOW_SPLIT_HD
