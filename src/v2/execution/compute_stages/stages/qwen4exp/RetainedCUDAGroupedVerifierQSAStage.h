/**
 * @file RetainedCUDAGroupedVerifierQSAStage.h
 * @brief Persistent cooperative per-layer CUDA M = 1..16 Grouped Verifier QSA Pre & Post lowerer.
 */
#pragma once

#include <string>

namespace llaminar2
{
    class ComputeGraph;

    /**
     * @brief Lower a participant-local CUDA M = 1..16 Grouped Verifier QSA layer into
     *        persistent cooperative Pre-Attention (absorbing qsa_snapshot_prior when present)
     *        and Post-Attention (selectedAttentionFP16Tiles + fold + gate + Wo) megakernels.
     * @param graph Participant-local compute graph being finalized.
     * @param layerPrefix Layer stage prefix (e.g. "layer3_").
     * @param previousInputBoundary Optional previous layer's HC ResidualWrite node name.
     * @return True if the Pre-Attention HC prefix region was lowered into the megakernel.
     */
    bool lowerRetainedCUDAGroupedVerifierQSA(
        ComputeGraph &graph,
        const std::string &layerPrefix,
        const std::string &previousInputBoundary);
} // namespace llaminar2
