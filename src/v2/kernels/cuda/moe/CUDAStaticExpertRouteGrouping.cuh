/**
 * @file CUDAStaticExpertRouteGrouping.cuh
 * @brief Device-local stable route grouping for an immutable complete expert directory.
 *
 * The owning graph supplies the exact route rows and persistent storage. The
 * original router IDs and FP32 weights are the input authority; static
 * grouping neither reads nor fabricates an ordinary placement/runtime bank.
 */
#pragma once

#include "CUDAStableExpertRowScatter.cuh"
#include "kernels/common/MoEGroupedDirectory.h"
#include <cooperative_groups.h>
#include <cstdint>

namespace llaminar2::cuda::moe
{
/** @brief Original route order and disjoint grouped publications within one admitted complete directory. */
struct StaticExpertRoutePlanes
{
    const float *ids, *weights;
    int *counts, *offsets;
    int *originalToGrouped, *groupedSlots;
    float *groupedWeights;
    int experts, topK;

    /** @return Exact integer count for the logical expert. */
    __device__ int count(int expert) const { return counts[expert]; }
    /** @return Every route to this expert belongs to the single complete local directory. */
    __device__ bool belongs(int slot, int expert) const { return ids[slot] == static_cast<float>(expert); }
    /** @brief Preserve original slot identity and FP32 weight bits through stable grouping. */
    __device__ void write(int dest, int source) const
    {
        groupedSlots[dest] = source;
        groupedWeights[dest] = weights[source];
    }
};

/**
 * @brief Publish the exact live static groups, using the ordinary stable scatter law.
 * @tparam Threads Exact cooperating CTA width of the parent program.
 * @param a Cold-admitted disjoint route and expert spans.
 * @param rows Exact positive fixed draft rows, not allocation capacity.
 * @param scratch Exclusive CTA scratch, reusable after the final grid join.
 * @param grid The same native cooperative parent throughout the layer.
 * @details Integer counts commute. FP32 weights are only copied; summation
 * belongs to the later original ordered route fold. Empty experts publish an
 * offset but perform no route scan, and capacity tails are untouched.
 */
template<int Threads>
__device__ __forceinline__ void publishStaticExpertGroups(const StaticExpertRoutePlanes &a, unsigned rows,
    device_integer_scan::Scratch<Threads> &scratch, cooperative_groups::grid_group grid)
{
    if (!rows || !a.ids || !a.weights || !a.counts || !a.offsets || !a.originalToGrouped || !a.groupedSlots || !a.groupedWeights ||
        a.experts <= 0 || a.experts > static_cast<int>(moe_grouped_directory::kMaximumExperts) || a.topK <= 0 || a.topK > a.experts ||
        rows > moe_grouped_directory::kMaximumRows / static_cast<unsigned>(a.topK) || blockDim.x != Threads)
        __trap();
    const auto stride = gridDim.x * blockDim.x;
    const auto lane = threadIdx.x & 31u;
    const auto warpFirst = blockIdx.x * blockDim.x + threadIdx.x - lane;
    const auto slots = rows * static_cast<unsigned>(a.topK);
    // Uniform warp trip counts reconverge idle lanes before the parent grid barriers.
    for (auto base = warpFirst; base < static_cast<unsigned>(a.experts); base += stride)
        if (const auto e = base + lane; e < static_cast<unsigned>(a.experts)) a.counts[e] = 0;
    __syncwarp();
    grid.sync();
    for (auto base = warpFirst; base < slots; base += stride)
        if (const auto route = base + lane; route < slots)
        {
            const auto code = a.ids[route];
            // Validate the floating encoding before conversion, including NaN and infinity.
            if (!(code >= 0.f && code < static_cast<float>(a.experts))) __trap();
            const int expert = static_cast<int>(code);
            if (static_cast<float>(expert) != code) __trap();
            atomicAdd(a.counts + expert, 1);
        }
    __syncwarp();
    grid.sync();
    if (blockIdx.x == 0u)
        device_integer_scan::arrayExclusive<Threads>(a.counts, a.offsets, a.experts, scratch);
    grid.sync(); // Compute each prefix once; the remaining CTAs borrow the exact intervals.
    for (auto e = blockIdx.x; e < static_cast<unsigned>(a.experts); e += gridDim.x)
        if (a.counts[e])
        {
            scatterStableExpertRoutePlanes<Threads, false>(a, a.originalToGrouped, static_cast<int>(slots),
                static_cast<int>(slots), static_cast<int>(e), a.offsets[e], scratch, [](int, int) { __trap(); });
            __syncthreads(); // The same scan scratch is reused for this CTA's next active expert.
        }
    grid.sync();
}
} // namespace llaminar2::cuda::moe
