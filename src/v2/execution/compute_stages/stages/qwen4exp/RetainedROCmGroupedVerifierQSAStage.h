/**
 * @file RetainedROCmGroupedVerifierQSAStage.h
 * @brief Graph lowering pass collapsing a ROCm QSA grouped MTP verifier layer
 *        into persistent Pre-Attention and Post-Attention cooperative megakernels
 *        around the standalone indexer and selectedAttentionFP16Tiles stages.
 */
#pragma once

#include "execution/local_execution/graph/ComputeGraph.h"
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    class IComputeStage;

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

    /**
     * @brief Batch-publish accepted QSA partial-key tails across all matching
     *        RetainedROCmGroupedVerifierQSAPreStage instances in minimal launches.
     */
    bool tryBatchPublishROCmGroupedVerifierQSAStages(
        const std::vector<IComputeStage *> &stages,
        std::span<const int> device_row_index,
        void *stream,
        std::vector<bool> &handled,
        int &restored_count);
} // namespace llaminar2
