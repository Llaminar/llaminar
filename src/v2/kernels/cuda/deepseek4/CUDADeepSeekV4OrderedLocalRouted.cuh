/**
 * @file CUDADeepSeekV4OrderedLocalRouted.cuh
 * @brief Distribute exact short grouped expert stripes without changing the original K order.
 *
 * The caller owns complete local descriptors and a joined inverse route map.
 * Each live routed stripe is visited once; the surrounding cooperative graph
 * supplies ordering across Gate/Up, Down, and the final router-order fold.
 */
#pragma once

#include "CUDADeepSeekV4GroupedPostExperts.cuh"
#include "kernels/cuda/moe/CUDAResidentPackedExpertDecode.cuh"
#include "kernels/deepseek4/DeepSeekV4CompactRoute.h"

namespace llaminar2::deepseek4::cuda::post_attention
{
    /** @brief Original compact route identity and its one prepared expert descriptor slot; no group on a CPU-owned route. */
    struct ExactLocalRoute { int group, expert; };

    /** @brief The original local compact route identity, independent of placement authority. */
    struct CompactLocalRouteMap
    {
        const float *ids;
        const int *slots;
        const int *originalToGrouped;
        int experts, topK;
        bool external = false; ///< CPU experts own some routes. The grouping leaves those at -1.
    };

    /** @return An exact local route from both original grouping directions, or group -1 for an admitted external route. */
    [[nodiscard]] __device__ __forceinline__ ExactLocalRoute
    exactLocalRoute(CompactLocalRouteMap owner, unsigned slot, unsigned live)
    {
        const int group = owner.originalToGrouped[slot];
        const int expertIndex = static_cast<int>(owner.ids[slot]);
        const auto kind = classifyCompactRoute(owner.slots, group, slot, live, expertIndex, owner.experts, owner.external);
        if (kind == CompactRouteOwner::Invalid) __trap();
        return {group, expertIndex};
    }

    /**
     * @brief Publish the ordered DP4A projections for the original live local routes.
     * @param routed Original prepared matrices and disjoint K32/output banks.
     * @param owner Both directions of the exact compact route mapping.
     * @param rows The positive live token count of the retained caller, never padded work.
     * @param scratch One CTA's canonical ascending K-partition scratch.
     * @param grid Orders all Gate/Up publications before any Down role, then the original router-order fold.
     * @note Without route weights the Down rows stay raw: the cohort applies the weights after its shard sum, as serial
     * decode does. Both forms add the same ordered K partitions.
     */
    __device__ __forceinline__ void publishOrderedLocalRouted(const NativeGroupedPostExperts &routed,
        CompactLocalRouteMap owner, unsigned rows, expert::ResidentExpertDecodeScratch &scratch, cooperative_groups::grid_group grid)
    {
        constexpr unsigned stripe = expert::kResidentExpertDecodeColumns;
        static_assert(cuda_detail::kThreads == expert::kResidentExpertDecodeThreads);
        const auto &gate = routed.gateUp;
        const auto &down = routed.down;
        const auto topK = static_cast<unsigned>(owner.topK);
        const auto live = rows * topK;
        const auto gateStripes = static_cast<unsigned>(gate.columns) / stripe;
        const auto downStripes = static_cast<unsigned>(down.columns) / stripe;
        const auto hiddenPackets = static_cast<unsigned>(gate.reduction) / stripe;
        const auto swigluPackets = static_cast<unsigned>(down.reduction) / stripe;
        for (std::size_t job = blockIdx.x; job < static_cast<std::size_t>(live) * gateStripes; job += gridDim.x)
        {
            const auto slot = static_cast<unsigned>(job / gateStripes);
            const auto route = exactLocalRoute(owner, slot, live);
            if (route.group < 0) continue;
            const auto row = static_cast<std::size_t>(slot / topK);
            const auto group = static_cast<std::size_t>(route.group);
            expert::publishResidentPackedExpertDecodeGateUpTile(gate.gate[route.expert], gate.up[route.expert],
                gate.hiddenCodes + row * gate.reduction, gate.hiddenScales + row * hiddenPackets,
                static_cast<int>((job % gateStripes) * stripe), gate.operandLimit,
                gate.swigluCodes + group * gate.columns, gate.swigluScales + group * swigluPackets, scratch);
        }
        grid.sync();
        for (std::size_t job = blockIdx.x; job < static_cast<std::size_t>(live) * downStripes; job += gridDim.x)
        {
            const auto slot = static_cast<unsigned>(job / downStripes);
            const auto route = exactLocalRoute(owner, slot, live);
            if (route.group < 0) continue;
            const auto group = static_cast<std::size_t>(route.group);
            expert::publishResidentPackedExpertDecodeDownTile(down.down[route.expert],
                down.swigluCodes + group * down.reduction, down.swigluScales + group * swigluPackets,
                static_cast<int>((job % downStripes) * stripe), down.weights
                    ? expert::ResidentExpertDecodeDownPublication::PreweightedOrderedGroupedRoute
                    : expert::ResidentExpertDecodeDownPublication::UnweightedPartial,
                down.weights ? down.weights[group] : 0.0f, down.output + group * down.columns, scratch);
        }
        grid.sync();
    }

} // namespace llaminar2::deepseek4::cuda::post_attention
