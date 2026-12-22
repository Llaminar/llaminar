/**
 * @file RetainedROCmPrefillQSAStage.h
 * @brief Persistent cooperative per-layer ROCm QSA Pre-Attention & Post-Attention Prefill lowerer.
 */
#pragma once

#include <string>

namespace llaminar2
{
    class ComputeGraph;

    /**
     * @brief Lower a participant-local ROCm prefill QSA layer into persistent cooperative
     *        Pre-Attention (`ROCmRetainedPrefillQSAPre`) and Post-Attention
     *        (`ROCmRetainedPrefillQSAPost`) megakernels via @ref lowerLocalMegakernelRegion.
     *
     * @param graph Participant-local compute graph being finalized.
     * @param layerPrefix Layer stage prefix (e.g. "layer3_").
     * @param previousInputBoundary Optional previous layer's HC ResidualWrite node name.
     * @return True if the Pre-Attention HC prefix region was lowered into the megakernel.
     */
    bool lowerRetainedROCmPrefillQSA(
        ComputeGraph &graph,
        const std::string &layerPrefix,
        const std::string &previousInputBoundary,
        bool terminalRowOnly = false,
        bool *terminalRowOnlyApplied = nullptr,
        bool reserveCoresidency = false);

    /**
     * @brief Lower a participant-local ROCm prefill Layer-1 PLE block (key, value,
     *        key_norm, query_norm, gate, conv_norm, convolution) into ONE persistent
     *        cooperative megakernel with live-row trim and exact 16-tuple n-gram dedup.
     *
     * @param graph Participant-local compute graph being finalized.
     * @param plePrefix PLE stage prefix (e.g. "layer1_ple_").
     * @return True if the 7-stage PLE compute region was lowered into the megakernel.
     */
    bool lowerRetainedROCmPrefillPLE(
        ComputeGraph &graph,
        const std::string &plePrefix,
        bool reserveCoresidency = false);
} // namespace llaminar2
