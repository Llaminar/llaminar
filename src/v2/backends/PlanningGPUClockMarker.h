/**
 * @file PlanningGPUClockMarker.h
 * @brief Exact-stream fixed-frequency device timestamp instrumentation for startup graphs.
 */
#pragma once
#include <cstdint>

#ifdef __CUDACC__
#define LLAMINAR_PLANNING_CLOCK_HD __host__ __device__
#else
#define LLAMINAR_PLANNING_CLOCK_HD
#endif

namespace llaminar2
{
    /// Maximum plausible nanosecond advance between two back-to-back %globaltimer reads in one thread.
    inline constexpr std::uint64_t kPlanningClockMaxAdjacentReadDeltaNs = 10'000'000ULL;

    /// Bounded retry budget for rejecting transient GPU fixed-clock upper-word glitches/rollovers.
    inline constexpr int kPlanningClockMaxReadAttempts = 64;

    /**
     * @brief Validate one triple-read CUDA %globaltimer sample against rollover and upper-word glitches.
     *
     * Rejects zero ticks, reversed adjacent reads, upper-32-bit mismatch against an
     * independent %globaltimer_hi read, implausible adjacent jumps (> 10 ms), and
     * causal reversal against a preceding same-stream window-start timestamp.
     */
    LLAMINAR_PLANNING_CLOCK_HD constexpr bool isConsistentPlanningClockRead(
        std::uint64_t first_tick,
        std::uint32_t middle_hi,
        std::uint64_t second_tick,
        std::uint64_t minimum_tick = 0u) noexcept
    {
        if (first_tick == 0u || second_tick < first_tick)
            return false;
        if ((second_tick - first_tick) > kPlanningClockMaxAdjacentReadDeltaNs)
            return false;
        const auto first_hi = static_cast<std::uint32_t>(first_tick >> 32);
        const auto second_hi = static_cast<std::uint32_t>(second_tick >> 32);
        if (middle_hi != first_hi || middle_hi != second_hi)
            return false;
        if (minimum_tick != 0u && second_tick < minimum_tick)
            return false;
        return true;
    }

    /** @brief Resolve CUDA marker function attributes on the original worker before any capture. */
    bool prepareCUDAPlanningClock();
    /** @brief Resolve HIP marker function attributes on the original worker before any capture. */
    bool prepareROCmPlanningClock();
    /**
     * @brief Write one CUDA globaltimer nanosecond tick with one captured thread; false is fatal.
     * @param destination Device slot receiving the observed monotonic tick.
     * @param stream Exact non-null CUDA stream owning capture.
     * @param causal_predecessor Optional preceding same-stream window-start slot that must satisfy `*destination >= *causal_predecessor`.
     */
    bool recordCUDAPlanningClock(
        std::uint64_t *destination,
        void *stream,
        const std::uint64_t *causal_predecessor = nullptr);
    /** @brief Write one HIP wall_clock64 tick with one captured thread; false is fatal. */
    bool recordROCmPlanningClock(std::uint64_t *destination, void *stream);
}

#undef LLAMINAR_PLANNING_CLOCK_HD
