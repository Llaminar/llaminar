/**
 * @file RetainedCUDAGroupedVerifierGDNStage.h
 * @brief Persistent cooperative per-layer CUDA M = 1..16 Grouped Verifier GDN stage & lowerer.
 */
#pragma once

#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    class ComputeGraph;
    class IComputeStage;

    /**
     * @brief Contract a participant-local CUDA M = 1..16 Grouped Verifier GDN region
     *        (HC prefix + GDN projections + ShortConv1d + GDNRecurrence + GatedRMSNorm + ssm_out)
     *        into one persistent cooperative megakernel with exact 0-ULP serial-row equivalence
     *        and full MTP verifier state capture/restoration.
     * @param graph Cold participant-local ComputeGraph under layer composition.
     * @param gdnProjectionName Original GDN projection node name (e.g. `layer0_gdn_proj`).
     * @param previousInputBoundary Previous layer's terminal boundary node name, or empty at Layer 0 / post-PLE.
     * @return True when the region was lowered into the persistent grouped verifier GDN megakernel.
     */
    bool lowerRetainedCUDAGroupedVerifierGDN(
        ComputeGraph &graph,
        const std::string &gdnProjectionName,
        const std::string &previousInputBoundary);

    /**
     * @brief Batch-publish accepted ShortConv1d + compact GDN recurrence states across all
     *        matching RetainedCUDAGroupedVerifierGDNStage instances in ONE capture-safe CUDA launch
     *        per <= 64 matching layers (72 -> 1 launch on 36-layer QFN, 0-ULP bit-exact).
     * @param stages Execution stages participating in speculative state publication.
     * @param device_row_index Device pointer view to the accepted verifier row scalar.
     * @param stream Explicit non-null CUDA stream.
     * @param handled Output mask updated to true for stages published by this batch.
     * @param restored_count Output count incremented by the number of stages published.
     * @return False only if a native GPU batch launch failed; true on success or no-op.
     */
    bool tryBatchPublishCUDAGroupedVerifierGDNStages(
        const std::vector<IComputeStage *> &stages,
        std::span<const int> device_row_index,
        void *stream,
        std::vector<bool> &handled,
        int &restored_count);
} // namespace llaminar2
