/**
 * @file DeepSeekV4DSparkContextLayout.h
 * @brief Allocation and exact live archive extents of the draft's committed context rings.
 *
 * The owning target frontier determines the single source of live positions.
 * Unlike the target's causal raw KV archive, every one of the draft window's
 * retained positions is required by each fixed-width block query. Temporary
 * block projections and speculative controller state are never serialized.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief Two physically contiguous runs represent one logical window in order. */
struct DSparkArchiveRun
{
    std::size_t ringOffset;    ///< Bytes relative to the ring origin being described.
    std::size_t archiveOffset; ///< Bytes relative to the archive origin being described.
    std::size_t bytes;
};

/** @brief Exact committed endpoint extent, independent of the allocated ring capacity. */
struct DSparkContextEndpoint
{
    int firstPosition;
    int frontier;
    std::size_t stageBytes;
    std::size_t totalBytes;
    std::array<DSparkArchiveRun, 2> runs;
};

/** @brief Typed layout shared by per-stage packed storage, archive movement and fit calculation. */
class DeepSeekV4DSparkContextLayout
{
public:
    /** @brief Validate representable context coordinates and physical packed byte extents before allocation. */
    DeepSeekV4DSparkContextLayout(int contextLimit, int window, std::size_t stages, std::size_t entryBytes)
        : limit_(contextLimit), window_(window), stages_(stages), entryBytes_(entryBytes)
    {
        constexpr auto max = std::numeric_limits<std::size_t>::max();
        if (window_ <= 0 || limit_ < window_ || stages_ == 0 || entryBytes_ == 0 ||
            static_cast<std::size_t>(window_) > max / entryBytes_ || stages_ > max / stageBytes())
            throw std::invalid_argument("DeepSeek-V4 DSpark context layout exceeds admitted geometry");
    }

    /** @return Original authenticated absolute-position limit of the paired artifacts. */
    [[nodiscard]] int contextLimit() const noexcept { return limit_; }
    /** @return Number of chronological draft records retained by each stage. */
    [[nodiscard]] int window() const noexcept { return window_; }
    /** @return Number of native packed draft rings, in manifest order. */
    [[nodiscard]] std::size_t stages() const noexcept { return stages_; }
    /** @return Exact byte stride from the original packed KV record contract. */
    [[nodiscard]] std::size_t entryBytes() const noexcept { return entryBytes_; }
    bool operator==(const DeepSeekV4DSparkContextLayout &) const = default;

    /** @return Allocated bytes for one stage, which may exceed the live endpoint extent. */
    [[nodiscard]] std::size_t stageBytes() const noexcept { return static_cast<std::size_t>(window_) * entryBytes_; }
    /** @return Allocated bytes for all stage rings. */
    [[nodiscard]] std::size_t ringBytes() const noexcept { return stages_ * stageBytes(); }
    /** @return Oldest position still visible at the passed frontier (zero for a partial window). */
    [[nodiscard]] int firstPosition(int frontier) const noexcept { return std::max(0, frontier - window_); }
    /** @return Packed-ring offset for one already-validated stage and live logical position. */
    [[nodiscard]] std::size_t offset(std::size_t stage, int position) const noexcept
    {
        return stage * stageBytes() + static_cast<std::size_t>(position % window_) * entryBytes_;
    }

    /**
     * @brief Archive only the physical slots needed at the exact committed endpoint.
     * @details Store them in logical order, so wrap affects only movement
     * runs, not the canonical archived record order. This never borrows a
     * target raw KV extent, whose causal visibility omits the oldest row.
     */
    [[nodiscard]] DSparkContextEndpoint endpoint(int frontier) const
    {
        if (frontier < 0 || frontier > limit_)
            throw std::invalid_argument("DeepSeek-V4 DSpark context archive frontier is out of range");
        const int first = firstPosition(frontier);
        const int count = frontier - first;
        const int slot = first % window_;
        const auto firstBytes = static_cast<std::size_t>(std::min(count, window_ - slot)) * entryBytes_;
        const auto live = static_cast<std::size_t>(count) * entryBytes_;
        return {first, frontier, live, live * stages_, {{{static_cast<std::size_t>(slot) * entryBytes_, 0, firstBytes},
                                                         {0, firstBytes, live - firstBytes}}}};
    }

    /**
     * @brief Visit ready-to-copy spans of the single ring and endpoint roots.
     * @param frontier Exact target-owned committed endpoint; for import this is the authenticated archived frontier.
     * @param copy Receives one live slice with absolute root offsets. Host and device cache adapters
     *        use the same recipe; the visitor owns the transfer and its ordering, not the frontier.
     * @return The compact extent, excluding unused slots and temporary/durable target banks.
     */
    template <class Copy>
    std::size_t forEachEndpointRun(int frontier, Copy &&copy) const
    {
        const auto e = endpoint(frontier);
        for (std::size_t stage = 0; stage < stages_; ++stage)
            for (const auto &run : e.runs)
                if (run.bytes != 0)
                    copy(DSparkArchiveRun{stage * stageBytes() + run.ringOffset,
                                         stage * e.stageBytes + run.archiveOffset, run.bytes});
        return e.totalBytes;
    }

private:
    int limit_;
    int window_;
    std::size_t stages_;
    std::size_t entryBytes_;
};
} // namespace llaminar2::deepseek4
