/**
 * @file RetainedROCmGroupedVerifierQSAStage.h
 * @brief Graph lowering pass collapsing a ROCm QSA grouped MTP verifier layer
 *        into persistent Pre-Attention and Post-Attention cooperative megakernels
 *        around the standalone indexer and selectedAttentionFP16Tiles stages.
 */
#pragma once

#include "execution/local_execution/graph/ComputeGraph.h"
#include <string>

namespace llaminar2
{
    bool lowerRetainedROCmGroupedVerifierQSA(
        ComputeGraph &graph,
        const std::string &layerPrefix,
        const std::string &previousInputBoundary);

    /**
     * @brief Lower a Dense Full-Attention layer (e.g. QFN MTP Dense0 predictor)
     *        into persistent ROCm grouped verifier Pre-Attention and Post-Attention
     *        megakernels around KV append and dense attention.
     */
    bool lowerRetainedROCmGroupedVerifierDenseFA(
        ComputeGraph &graph,
        const std::string &layerPrefix,
        const std::string &previousInputBoundary);
} // namespace llaminar2
