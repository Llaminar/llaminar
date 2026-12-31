/**
 * @file PooledCompletionPlan.h
 * @brief Completion-order arithmetic for pooled serving admission and steps.
 *
 * The pool overcommits only future growth, never physical frames. A set of
 * running requests is admissible when some order exists in which each one
 * can grow to its peak and finish, one after another, releasing its frames
 * as it goes. Each request is described by two numbers:
 *
 *  - growth: fresh frames it still needs to reach its peak;
 *  - release: frames it holds now that no other running request holds,
 *    which return to the pool (directly or as reclaimable idle state) when it
 *    finishes. Its growth returns as well, so finishing raises the available
 *    frames by exactly its release.
 *
 * Because finishing never lowers the available frames, running the request
 * with the smallest growth first is optimal; the frames the whole set needs
 * up front are max_k(growth_k - sum of release_j for j before k) in that
 * order. Shared frames are counted once by the caller when it computes each
 * request's release.
 */
#pragma once
#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace llaminar2
{
/** @brief One running (or proposed) request in a completion plan. */
struct PooledPlanEntry
{
    int slot = -1;           ///< Serving seat, or -1 for a proposed request.
    std::size_t growth = 0;  ///< Fresh frames still needed to reach the peak.
    std::size_t release = 0; ///< Frames held only by this request, freed when it finishes.
};

/**
 * @brief Frames that must be available now for every entry to finish in some order.
 * @param entries Requests of the plan; reordered in place (smallest growth first).
 * @return The minimal available-frame count that admits a completion order.
 */
inline std::size_t pooledPlanRequiredFrames(std::span<PooledPlanEntry> entries)
{
    std::stable_sort(entries.begin(), entries.end(),
        [](const PooledPlanEntry &a, const PooledPlanEntry &b) { return a.growth < b.growth; });
    std::size_t required = 0;
    std::size_t released = 0;
    for (const auto &entry : entries)
    {
        if (entry.growth > released)
            required = std::max(required, entry.growth - released);
        released += entry.release;
    }
    return required;
}

/** @return True when @p available frames admit a completion order for @p entries. */
inline bool pooledPlanFeasible(std::vector<PooledPlanEntry> entries, std::size_t available)
{
    return pooledPlanRequiredFrames(entries) <= available;
}
} // namespace llaminar2
