/**
 * @file GraphReplayEvidence.h
 * @brief Distinguish the cache implementation from the native transaction it owns.
 *
 * A device timeline uses GraphSegmentCache even though it has no manual segments.
 * Describe the admitted policy, not the C++ storage used for all three policies.
 * Definition keys use frozen workload geometry, never a request's live row count.
 */
#pragma once

#include "DeviceGraphExecutor.h"
#include "utils/PerfStatsCollector.h"

namespace llaminar2
{
    /** @brief Include the original prefill bucket in the native definition census only. */
    [[nodiscard]] inline std::string nativeInventoryContext(const DeviceGraphExecutor::GraphSegmentCache &cache)
    {
        const auto &work = cache.replay_workload;
        if (!work.valid() || work.decode)
            return cache.perf_context;
        return cache.perf_context + "/seq:" + std::to_string(work.seq_len) +
            "/batch:" + std::to_string(work.batch_size) + "/epoch:" + std::to_string(work.moe_placement_epoch);
    }

    /** @brief One vocabulary for common-cache setup, launch and ordered prefill observations. */
    struct PrefillReplayEvidence
    {
        const char *plan;
        const char *reason;
        const char *counter;

        /** @brief Classify the policy sealed by the cache, including a composed parent. */
        [[nodiscard]] static constexpr PrefillReplayEvidence forPolicy(DeviceGraphExecutor::GraphReplayPlanPolicy policy)
        {
            using Policy = DeviceGraphExecutor::GraphReplayPlanPolicy;
            if (DeviceGraphExecutor::isRetainedParentPlanPolicy(policy))
                return {"retained_sparse_parent", "retained_sparse_parent", "prefill_retained_sparse_parent_graph"};
            if (policy == Policy::RequireFullGraph)
                return {"device_timeline_full_graph", "device_timeline_full_graph", "prefill_device_timeline_graph"};
            return {"heterogeneous_segments", "heterogeneous_boundary_segmentation", "prefill_heterogeneous_segmented_graph"};
        }

        /** @brief Materialization is never counted as a submitted transaction. */
        void materialized(DeviceId device, int bucket) const
        {
            PerfStatsCollector::addCounter("forward_graph", "prefill_graph_materialized_without_launch",
                1.0, "setup", device.toString(), {{"bucket_seq_len", std::to_string(bucket)}, {"replay_plan", plan}});
        }

        /** @brief Publish only after successful native submission and terminal state publication. */
        void submitted(DeviceId device, int bucket, int real, const char *transaction) const
        {
            PerfStatsCollector::addCounter("forward_graph", counter, 1.0, "prefill", device.toString(),
                {{"transaction", transaction}, {"real_seq_len", std::to_string(real)},
                 {"bucket_seq_len", std::to_string(bucket)}, {"replay_plan", plan}});
        }
    };
}
