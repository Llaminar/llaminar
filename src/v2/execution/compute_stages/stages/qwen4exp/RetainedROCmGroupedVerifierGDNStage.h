/**
 * @file RetainedROCmGroupedVerifierGDNStage.h
 * @brief Graph lowering pass that collapses a participant-local ROCm GDN grouped
 *        MTP verifier block into ONE persistent cooperative megakernel launch.
 */
#pragma once

#include "execution/local_execution/graph/ComputeGraph.h"
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    class IComputeStage;

    /**
     * @brief Lower a grouped MTP verifier GDN layer (HC prefix + gdn_proj +
     *        short_conv + gdn_recurrence + ssm_out) into one resident ROCm
     *        persistent megakernel while preserving 0-ULP serial-M1 equivalence
     *        and speculative state publication.
     *
     * @param graph Participant-local compute graph being composed.
     * @param gdnProjectionName Node name of the layer's GDNProjectionStage.
     * @param previousInputBoundary Incoming layer boundary node (optional prev ResidualWrite).
     * @return True when the closed local GDN verifier region was lowered.
     */
    bool lowerRetainedROCmGroupedVerifierGDN(
        ComputeGraph &graph,
        const std::string &gdnProjectionName,
        const std::string &previousInputBoundary);

    /**
     * @brief Batch-publish accepted ShortConv1d + GDN recurrence states across all
     *        matching RetainedROCmGroupedVerifierGDNStage instances in minimal launches.
     * @param stages Execution stages participating in speculative state publication.
     * @param device_row_index Device pointer view to the accepted verifier row scalar.
     * @param stream Explicit non-null HIP stream.
     * @param handled Output mask updated to true for stages published by this batch.
     * @param restored_count Output count incremented by the number of stages published.
     * @return False only if a native GPU batch launch failed; true on success or no-op.
     */
    bool tryBatchPublishROCmGroupedVerifierGDNStages(
        const std::vector<IComputeStage *> &stages,
        std::span<const int> device_row_index,
        void *stream,
        std::vector<bool> &handled,
        int &restored_count);
} // namespace llaminar2
