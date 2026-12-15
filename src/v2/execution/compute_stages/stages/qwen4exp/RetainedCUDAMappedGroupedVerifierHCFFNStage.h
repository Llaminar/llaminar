/**
 * @file RetainedCUDAMappedGroupedVerifierHCFFNStage.h
 * @brief Graph lowerer for persistent cooperative CUDA M = 1..16 TieredOverlay
 *        Continuation Grouped Verifier HC+MoE FFN (Region 1 megakernel).
 */
#pragma once

#include <string>

namespace llaminar2
{
    class ComputeGraph;

    /**
     * @brief Contract one TieredOverlay continuation layer's pre-collective
     *        `M = 1..16` Grouped Verifier HC+Router+[DispatchPackBatch]+Shared+LocalRouted
     *        region into a single persistent cooperative CUDA megakernel node.
     *
     * @param graph Participant-local ComputeGraph under cold construction.
     * @param previous_write_node Preceding HC `ResidualWrite` node (attention terminal).
     * @return True when the mapped continuation region was matched and contracted;
     *         false when the layer is not a CUDA TieredOverlay continuation shape.
     */
    bool lowerCUDAMappedGroupedVerifierHCFFN(
        ComputeGraph &graph,
        const std::string &previous_write_node);
} // namespace llaminar2
