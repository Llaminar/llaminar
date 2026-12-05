/**
 * @file ROCmStableExpertRowScatter.cuh
 * @brief One canonical ordered prefill group scan for original expert slots (HIP).
 *
 * The standalone launch and resident megakernel each run the same integer
 * scatter on original runtime planes. Block collectives stay inline in the
 * launching kernel so their synchronization state never crosses a relocatable
 * function ABI. This is the HIP twin of CUDAStableExpertRowScatter.cuh with
 * device-fatal traps expressed through the HIP builtin.
 */
#pragma once

#include "kernels/common/DeviceIntegerBlockScan.h"
#include <hip/hip_runtime.h>

namespace llaminar2::rocm::moe
{
    /**
     * @brief Publish one expert's ascending prefix and stable slot scatter.
     * @tparam Threads Exact number of lanes of the cooperating block.
     * @tparam Diagnostic Whether a standalone failure callback may print context.
     * @param runtime Original published slot/count authority.
     * @param original_to_grouped Existing original-slot to grouped-slot inverse plane.
     * @param current_slots Exact live original route extent.
     * @param max_slots Original admitted route capacity.
     * @param expert Logical descriptor identity, independent of CTA index.
     * @param scan This CTA's exclusive deterministic integer tree.
     * @param fail Failure callback taking the invalid prefix and count.
     */
    template<int Threads, bool Diagnostic, class Runtime, class Fail>
    __device__ __forceinline__ void scatterStableExpertRows(Runtime *runtime,
        int *original_to_grouped, int current_slots, int max_slots, int expert,
        device_integer_scan::Scratch<Threads> &scan, Fail fail)
    {
        int preceding_count = 0;
        for (int preceding_expert = static_cast<int>(threadIdx.x);
             preceding_expert < expert; preceding_expert += Threads)
            preceding_count += runtime->expert_counts[preceding_expert];
        const int prefix = llaminar2::device_integer_scan::exclusive(preceding_count, scan).total;
        const int count = runtime->expert_counts[expert];
        if (prefix < 0 || count < 0 || prefix + count > max_slots)
        {
            if (threadIdx.x == 0) fail(prefix, count);
            return;
        }
        if (threadIdx.x == 0)
            runtime->expert_offsets[expert] = prefix;
        // Empty experts still publish their prefix, but do not rescan every
        // route. This return is block-uniform after the cooperative prefix.
        if (count == 0)
            return;
        const int expert_end = prefix + count;
        const int participant_id = static_cast<int>(runtime->participant_id);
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
            const int keep =
                slot < current_slots &&
                runtime->route_expert_ids[slot] == expert &&
                runtime->route_participant_ids[slot] == participant_id;

            const auto local = llaminar2::device_integer_scan::exclusive(keep, scan);

            if (keep)
            {
                const int dest = prefix + running_count + local.exclusive;
                if (dest < expert_end)
                {
                    runtime->grouped_token_ids[dest] = slot;
                    runtime->grouped_route_weights[dest] = runtime->route_weights[slot];
                    original_to_grouped[slot] = dest;
                }
            }
            // Every lane carries the same chunk total. Prefixes keep the exact
            // ascending route order without a lane-zero flag scan.
            running_count += local.total;
        }
        if constexpr (!Diagnostic)
            if (running_count != count) __builtin_trap();
    }
} // namespace llaminar2::rocm::moe
