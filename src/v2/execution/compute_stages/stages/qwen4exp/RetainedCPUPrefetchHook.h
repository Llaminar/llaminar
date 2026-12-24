/**
 * @file RetainedCPUPrefetchHook.h
 * @brief Lightweight read-only interface for preloading immutable CPU megakernel weights
 *        into worker L2 caches during immediately preceding MasterSingle stages.
 */

#pragma once

#include <atomic>
#include <cstdint>

namespace llaminar2
{
    /**
     * @brief Optional read-only hook for CollectiveTeam CPU megakernel stages whose immutable
     *        prepared weights can be preloaded into worker L2 caches while Thread 0 executes an
     *        immediately preceding MasterSingle stage (e.g., TPAllreduceStage).
     */
    struct ICPURetainedIdlePrefetch
    {
        virtual ~ICPURetainedIdlePrefetch() = default;

        /**
         * @brief Prefetch worker `tid`'s upcoming immutable weights until `done_gen == target_gen`.
         *
         * Invoked exclusively on worker threads (`tid > 0`) inside a retained CPU OpenMP team
         * while Thread 0 runs the immediately preceding MasterSingle stage. Implementations must
         * touch only already-prepared immutable weight storage (never arena activations), mutate
         * no shared state, and return within ~50 ns once `done_gen.load(acquire) == target_gen`.
         */
        virtual void prefetchIdleDuringPredecessor(
            int tid,
            int nt,
            const std::atomic<std::uint64_t> &done_gen,
            std::uint64_t target_gen) const noexcept = 0;
    };
} // namespace llaminar2
