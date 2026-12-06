/**
 * @file RetainedCUDAGroupedVerifierGDNStage.h
 * @brief Persistent cooperative per-layer CUDA M = 1..16 Grouped Verifier GDN stage & lowerer.
 */
#pragma once

#include <string>

namespace llaminar2
{
    class ComputeGraph;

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
} // namespace llaminar2
