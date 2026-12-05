/**
 * @file CUDAStableExpertRowScatter.cuh
 * @brief One canonical ordered prefill group scan for original expert slots.
 *
 * The standalone launch and resident megakernel each run the same integer
 * scatter on original runtime planes. Block collectives stay inline in the
 * launching CUDA kernel so their synchronization state never crosses a
 * relocatable function ABI.
 */
#pragma once

#include "kernels/common/DeviceIntegerBlockScan.h"
#include <cuda_runtime.h>

namespace llaminar2::cuda::moe
{
    /**
     * @brief Scatter one expert into its canonical ascending prefix interval.
     * @tparam Threads Exact number of lanes of the cooperating block.
     * @tparam Diagnostic Whether a standalone failure callback may print context.
     * @param routes Exact route planes with a native ownership predicate and stable destinations.
     * @param original_to_grouped Existing original-slot to grouped-slot inverse plane.
     * @param current_slots Exact live original route extent.
     * @param max_slots Original admitted route capacity.
     * @param expert Logical descriptor identity, independent of CTA index.
     * @param prefix Exact exclusive count of preceding experts.
     * @param scan This CTA's exclusive deterministic integer tree.
     * @param fail Failure callback taking the invalid prefix and count.
     */
    template<int Threads, bool Diagnostic, class Routes, class Fail>
    __device__ __forceinline__ void scatterStableExpertRoutePlanes(const Routes &routes,
        int *original_to_grouped, int current_slots, int max_slots, int expert, int prefix,
        device_integer_scan::Scratch<Threads> &scan, Fail fail)
    {
        const int count = routes.count(expert);
        if (prefix < 0 || count < 0 || prefix + count > max_slots)
        {
            if (threadIdx.x == 0) fail(prefix, count);
            return;
        }
        // The parent owns the exact expert prefix, even when its count is
        // zero. The empty expert has no route scan or publication work.
        if (count == 0)
            return;
        const int expert_end = prefix + count;
        int running_count = 0;

        // Slots beyond current_slots cannot be retained. The preceding clear
        // owns padded outputs; grouping need not read that unused capacity.
        for (int chunk_start = 0; chunk_start < current_slots; chunk_start += Threads)
        {
            // In the resident path the joined, exact histogram seals the
            // destination extent. As soon as the last member is written, the
            // unvisited suffix cannot own another destination for this expert.
            if constexpr (!Diagnostic)
                if (running_count == count) break;
            const int slot = chunk_start + threadIdx.x;
            const int keep = slot < current_slots && routes.belongs(slot, expert);

            const auto local = llaminar2::device_integer_scan::exclusive(keep, scan);

            if (keep)
            {
                const int dest = prefix + running_count + local.exclusive;
                if (dest < expert_end)
                {
                    routes.write(dest, slot);
                    original_to_grouped[slot] = dest;
                }
            }
            // Every lane carries the same chunk total. Prefixes keep the exact
            // ascending route order without a lane-zero flag scan.
            running_count += local.total;
        }
        if constexpr (!Diagnostic)
            if (running_count != count) __trap();
    }

    /** @brief Dynamic execution-bank adapter retaining the original route ownership predicate. */
    template<class Runtime>
    struct RuntimeExpertRoutePlanes
    {
        Runtime *runtime;
        /** @return Warm integer histogram from the original owner. */
        __device__ int count(int expert) const { return runtime->expert_counts[expert]; }
        /** @return True only for a live route assigned to this participant. */
        __device__ bool belongs(int slot, int expert) const
        {
            return runtime->route_expert_ids[slot] == expert &&
                runtime->route_participant_ids[slot] == static_cast<int>(runtime->participant_id);
        }
        /** @brief Publish the original slot and weight without arithmetic. */
        __device__ void write(int dest, int source) const
        {
            runtime->grouped_token_ids[dest] = source;
            runtime->grouped_route_weights[dest] = runtime->route_weights[source];
        }
    };

    /** @brief Record the canonical stable scatter on the ordinary runtime-owned route planes. */
    template<int Threads, bool Diagnostic, class Runtime, class Fail>
    __device__ __forceinline__ void scatterStableExpertRows(Runtime *runtime,
        int *original_to_grouped, int current_slots, int max_slots, int expert,
        device_integer_scan::Scratch<Threads> &scan, Fail fail)
    {
        int preceding_count = 0;
        for (int e = static_cast<int>(threadIdx.x); e < expert; e += Threads)
            preceding_count += runtime->expert_counts[e];
        const int prefix = device_integer_scan::exclusive(preceding_count, scan).total;
        const int count = runtime->expert_counts[expert];
        if (prefix < 0 || count < 0 || prefix + count > max_slots)
        {
            if (threadIdx.x == 0) fail(prefix, count);
            return;
        }
        if (threadIdx.x == 0)
            runtime->expert_offsets[expert] = prefix;
        scatterStableExpertRoutePlanes<Threads, Diagnostic>(RuntimeExpertRoutePlanes<Runtime>{runtime},
            original_to_grouped, current_slots, max_slots, expert, prefix, scan, fail);
    }
} // namespace llaminar2::cuda::moe
