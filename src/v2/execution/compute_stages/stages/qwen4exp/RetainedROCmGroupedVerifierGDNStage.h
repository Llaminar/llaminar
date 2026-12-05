/**
 * @file RetainedROCmGroupedVerifierGDNStage.h
 * @brief Graph lowering pass that collapses a participant-local ROCm GDN grouped
 *        MTP verifier block into ONE persistent cooperative megakernel launch.
 */
#pragma once

#include "execution/local_execution/graph/ComputeGraph.h"
#include <string>

namespace llaminar2
{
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
} // namespace llaminar2
