/**
 * @file RetainedCUDAPrefillGDNStage.h
 * @brief Persistent cooperative per-layer CUDA Pre-Attention Full GDN Prefill stage & lowerer.
 */
#pragma once

#include <string>

namespace llaminar2
{
    class ComputeGraph;

    /**
     * @brief Contract a participant-local CUDA prefill GDN pre-attention region into one persistent megakernel.
     * @param graph Cold participant-local ComputeGraph under layer composition.
     * @param gdnProjectionName Original GDN projection node name (e.g. `layer1_gdn_proj`).
     * @param previousInputBoundary Previous layer's terminal boundary node name, or empty at Layer 0 / post-PLE.
     * @return True when the region was lowered into a persistent prefill GDN megakernel.
     */
    bool lowerRetainedCUDAPrefillGDN(
        ComputeGraph &graph,
        const std::string &gdnProjectionName,
        const std::string &previousInputBoundary);
} // namespace llaminar2
