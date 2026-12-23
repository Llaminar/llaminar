/**
 * @file DeepSeekV4VerifierPreSumLowering.h
 * @brief Contract the first half of a verified layer into one persistent CUDA grid.
 */
#pragma once

#include "execution/local_execution/graph/GraphComposer.h"

#include <optional>

namespace llaminar2::deepseek4
{
    /** @brief The cold stages between the previous layer's FFN and this layer's attention sum, by role. */
    struct VerifierPreSumRegion
    {
        GraphNodeRef ingress; ///< Projections, with the previous FFN attached where that layer ended in a sum.
        GraphNodeRef raw;     ///< Pending raw records.
        std::optional<GraphNodeRef> attentionCompressor, indexerCompressor, selection;
        GraphNodeRef attention;
        GraphNodeRef lowRank, output; ///< The output projection pair. The second one keeps its name.
    };

    /**
     * @brief Replace the region by one stage that records one cooperative launch.
     * @param graph Cold participant graph that contains the whole layer.
     * @param device CUDA participant of every member.
     * @param width Exact rows of this verifier graph.
     * @param region All members, as they were declared.
     * @throws std::invalid_argument If a member has another role, participant or width.
     */
    void lowerVerifierPreSum(ComputeGraph &graph, DeviceId device, int width, const VerifierPreSumRegion &region);
} // namespace llaminar2::deepseek4
