/** @file CountedIndexerKeyRanges.h
 * @brief Allocation-free balanced assignments of live key tiles to resident score CTAs.
 */
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_KEY_RANGES_HD __host__ __device__
#else
#define LLAMINAR_KEY_RANGES_HD
#endif

namespace llaminar2::deepseek4
{
    /** @brief Ragged ordered key tiles of consecutive competitive query groups. */
    struct CountedIndexerKeyRanges
    {
        unsigned first, rows, groupRows, ratio, keyTile, pool;

        /** @brief Number of query groups, including the last partial group. */
        [[nodiscard]] LLAMINAR_KEY_RANGES_HD constexpr unsigned groups() const noexcept
        {
            return rows ? 1u + (rows - 1u) / groupRows : 0u;
        }

        /** @brief Live key tiles at the end of one query group. */
        [[nodiscard]] LLAMINAR_KEY_RANGES_HD constexpr unsigned tiles(unsigned group) const noexcept
        {
            const auto groupEnd = (group + 1u) * groupRows;
            const auto visible = (first + (groupEnd < rows ? groupEnd : rows)) / ratio;
            const auto keys = visible < pool ? visible : pool;
            return keys ? 1u + (keys - 1u) / keyTile : 0u;
        }

        /** @brief Number of key tiles strictly before one group, including clamping to the packed pool. */
        [[nodiscard]] LLAMINAR_KEY_RANGES_HD constexpr std::uint64_t prefix(unsigned end) const noexcept
        {
            if (!end) return 0;
            // ceil(floor((first + groupEnd)/ratio)/keyTile) equals
            // floor((first + groupEnd + ratio*(keyTile-1))/(ratio*keyTile)).
            // All group ends in this sum have the same step except a ragged tail.
            const bool tail = end == groups() && rows % groupRows != 0;
            const std::uint64_t n = end - static_cast<unsigned>(tail);
            const std::uint64_t period = std::uint64_t(ratio) * keyTile;
            const std::uint64_t bias = std::uint64_t(first) + groupRows + std::uint64_t(ratio) * (keyTile - 1u);
            const std::uint64_t maxTiles = 1u + (pool - 1u) / keyTile;
            const std::uint64_t sat = maxTiles * period;
            const auto beforeSat = bias < sat ? 1u + (sat - 1u - bias) / groupRows : 0u;
            const auto ramp = n < beforeSat ? n : beforeSat;
            return sumFloors(ramp, period, groupRows, bias) + (n - ramp) * maxTiles +
                (tail ? tiles(end - 1u) : 0u);
        }

        /** @brief Find the group containing a flattened, in-range live tile. */
        [[nodiscard]] LLAMINAR_KEY_RANGES_HD constexpr unsigned locate(std::uint64_t tile) const noexcept
        {
            unsigned lo=0, hi=groups();
            while (lo<hi)
            {
                const auto mid=lo+(hi-lo)/2u;
                if (prefix(mid+1u)<=tile) lo=mid+1u;
                else hi=mid;
            }
            return lo;
        }

        /** @brief Divide a live tile interval into adjacent balanced CTA ranges. */
        [[nodiscard]] static LLAMINAR_KEY_RANGES_HD constexpr std::uint64_t boundary(
            std::uint64_t total, unsigned block, unsigned grid) noexcept
        {
            return (total / grid) * block + (total % grid) * block / grid;
        }

    private:
        // Sum floor((a*i+b)/m) for 0 <= i < n in logarithmic time.
        static LLAMINAR_KEY_RANGES_HD constexpr std::uint64_t sumFloors(
            std::uint64_t n, std::uint64_t m, std::uint64_t a, std::uint64_t b) noexcept
        {
            if (!n) return 0;
            std::uint64_t sum=0;
            for (;;)
            {
                sum += n*(n-1u)/2u*(a/m) + n*(b/m);
                a%=m; b%=m;
                const auto end=a*n+b;
                if (end<m) return sum;
                n=end/m; b=end%m;
                const auto old=m; m=a; a=old;
            }
        }
    };
}

#undef LLAMINAR_KEY_RANGES_HD
