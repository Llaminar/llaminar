/**
 * @file RetainedCUDAPrefillQSAStage.h
 * @brief Persistent cooperative per-layer CUDA QSA Pre-Attention & Post-Attention Prefill lowerer.
 */
#pragma once

#include <string>

namespace llaminar2
{
    class ComputeGraph;

    /**
     * @brief Lower a participant-local CUDA prefill QSA layer into persistent cooperative
     *        Pre-Attention and Post-Attention megakernels via @ref lowerLocalMegakernelRegion.
     * @param graph Participant-local compute graph being finalized.
     * @param layerPrefix Layer stage prefix (e.g. "layer3_").
     * @param previousInputBoundary Optional previous layer's HC ResidualWrite node name.
     * @return True if the Pre-Attention HC prefix region was lowered into the megakernel.
     */
    bool lowerRetainedCUDAPrefillQSA(
        ComputeGraph &graph,
        const std::string &layerPrefix,
        const std::string &previousInputBoundary,
        bool terminalRowOnly = false,
        bool *terminalRowOnlyApplied = nullptr);
} // namespace llaminar2
