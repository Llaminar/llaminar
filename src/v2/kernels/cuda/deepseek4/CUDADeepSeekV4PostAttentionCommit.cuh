/**
 * @file CUDADeepSeekV4PostAttentionCommit.cuh
 * @brief Device-local canonical preweighted FFN fold and trunk publication.
 *
 * This role consumes complete original FP32 router-slot products only. Do
 * not reinterpret unweighted or fixed-point rows as preweighted FFN output.
 * Preserve the explicit FP32 routed and shared-combined materializations
 * before writing HC columns, including the original reduction and add order.
 */
#pragma once

#include "CUDADeepSeekV4DSparkHCTape.cuh"
#include "CUDADeepSeekV4PrefillRouteFold.cuh"
#include "kernels/common/DeviceOrderedRouteFold.h"
#include "kernels/cuda/ops/CUDAInlineRankSum.cuh"
#include <cooperative_groups.h>

namespace llaminar2::deepseek4::cuda::post_attention
{
    /** @brief Original active route bank and its existing FFN observability roots. */
    struct PreweightedFFNCommit
    {
        const float *canonicalRoutes;  ///< [row, original top-k slot, hidden].
        int topK;
        float *routed;                ///< Original ordered routed-output intermediate.
        const float *shared;          ///< Separate complete shared expert, or no shared contribution.
        float *combined;              ///< Writable authority for the same FP32 bank read by trunk.block.
        HCWriteArgs trunk;            ///< Original HC views, or only hidden width before an explicit distributed sum.
    };

    /** @brief Store original routed and combined FP32 intermediates before publishing their HC column. */
    template<bool CaptureTape = false>
    __device__ __forceinline__ float commitFoldedFFNColumn(const PreweightedFFNCommit &a,
        std::size_t row, std::size_t column, std::size_t i, float routed,
        unsigned rows = 0, DSparkHCTapeView tape = {})
    {
        a.routed[i] = routed;
        const auto combined = a.shared ? __fadd_rn(a.shared[i], routed) : routed;
        a.combined[i] = combined;
        if constexpr (CaptureTape)
            publishDSparkHCTapeColumn(a.trunk, row, static_cast<int>(column), combined, rows, tape);
        else if (a.trunk.output)
            cuda_detail::publishHCColumn(a.trunk, row, static_cast<int>(column), combined);
        return combined;
    }

    /** @return The epoch tag for the 512-column lane of `column`, or zero without an inline sum. */
    __device__ __forceinline__ unsigned openDecodeFFNSum(const PeerPushBinding &sum, std::size_t column)
    { return sum.endpoints ? ::llaminar2::cuda::inline_rank_sum::epochOf(sum, static_cast<unsigned>(column)) : 0u; }

    /** @brief Commit one decode column and push it when the graph declared the following FFN sum inline. */
    __device__ __forceinline__ void commitDecodeFFNColumn(const PreweightedFFNCommit &a, const PeerPushBinding &sum,
        std::size_t column, float routed, unsigned epoch)
    {
        const float combined = commitFoldedFFNColumn(a, 0u, column, column, routed);
        if (sum.endpoints)
            ::llaminar2::cuda::inline_rank_sum::send(sum, static_cast<unsigned>(column), combined, epoch);
    }

    /**
     * @brief Perform the existing serial router-order fold and final HC write in one grid phase.
     * @param a Admitted FP32 preweighted commit with exactly the original live route slots.
     * @param rows Exact active prefix, authenticated by the parent.
     * @param grid Caller has already joined independent GPU/CPU contribution producers.
     */
    __device__ __forceinline__ void commitPreweightedFFN(const PreweightedFFNCommit &a,
        unsigned rows, cooperative_groups::grid_group grid)
    {
        const auto width = static_cast<std::size_t>(a.trunk.hidden);
        for (auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < rows * width; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        {
            const auto row = i / width, column = i % width;
            const auto routed = device_ordered_route_fold::sum(a.canonicalRoutes + row * a.topK * width + column,
                width, a.topK);
            commitFoldedFFNColumn(a, row, column, i, routed);
        }
        grid.sync();
    }

    /** @brief Fold ordinary resident prefill while retaining the two FP32 banks and original HC owner. */
    __device__ __forceinline__ void commitCompactPrefillFFN(const PreweightedFFNCommit &a,
        const int *inverse, const float *compact, unsigned rows, cooperative_groups::grid_group grid)
    {
        prefill_fold::fold(inverse, compact, rows, static_cast<unsigned>(a.trunk.hidden),
            static_cast<unsigned>(a.topK), [&](std::size_t row, std::size_t column, std::size_t offset,
                unsigned live, float4 routed) {
                const auto combined = prefill_fold::publishBanks(a.shared, a.routed, a.combined, offset, live, routed);
                if (a.trunk.output)
                {
                    cuda_detail::publishHCColumn(a.trunk, row, static_cast<int>(column), combined.x);
                    if (live > 1) cuda_detail::publishHCColumn(a.trunk, row, static_cast<int>(column + 1), combined.y);
                    if (live > 2) cuda_detail::publishHCColumn(a.trunk, row, static_cast<int>(column + 2), combined.z);
                    if (live > 3) cuda_detail::publishHCColumn(a.trunk, row, static_cast<int>(column + 3), combined.w);
                }
            });
        grid.sync();
    }

    /**
     * @brief Fold rank-local compact Down rows directly, without writing a redundant canonical bank.
     * @param a Original distinct routed/shared/HC publication targets; canonicalRoutes is null.
     * @param inverse Joined map from each live original route to its locally produced Down row.
     * @param compact Preweighted Down outputs written by the original execution owner.
     * @param rows Exact active prefix, authenticated by the parent.
     * @param grid Original cooperative execution group; no further consumer can see a partial HC write.
     * @param tape The optional authenticated retained HC feature slice; published before the same join.
     */
    template<bool CaptureTape = false>
    __device__ __forceinline__ void commitCompactLocalFFN(const PreweightedFFNCommit &a,
        const int *inverse, const float *compact, unsigned rows, cooperative_groups::grid_group grid,
        DSparkHCTapeView tape = {})
    {
        const auto width = static_cast<std::size_t>(a.trunk.hidden);
        const auto routeCapacity = static_cast<std::size_t>(rows) * a.topK;
        for (auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             i < rows * width; i += static_cast<std::size_t>(gridDim.x) * blockDim.x)
        {
            const auto row = i / width, column = i % width;
            const auto *const route = inverse + row * a.topK;
            float routed = 0.0f;
            // Preserve explicit FP32 RN and router order, including +0 for
            // noncontributing slots. Route inversion does not reorder adds.
            for (int k = 0; k < a.topK; ++k)
            {
                const int slot = route[k];
                if (slot < -1 || (slot >= 0 && static_cast<std::size_t>(slot) >= routeCapacity)) __trap();
                routed = device_fp32_contract::add(routed,
                    slot < 0 ? 0.0f : compact[static_cast<std::size_t>(slot) * width + column]);
            }
            commitFoldedFFNColumn<CaptureTape>(a, row, column, i, routed, rows, tape);
        }
        grid.sync();
    }
} // namespace llaminar2::deepseek4::cuda::post_attention
