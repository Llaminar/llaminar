/**
 * @file RetainedROCmPrefillGDNStage.h
 * @brief Persistent cooperative per-layer ROCm Pre-Attention Full GDN Prefill stage & lowerer.
 *
 * Contracts a complete participant-local ROCm prefill GDN pre-attention region
 * (optional previous HC write, branch norm, HC down/up, residual read, optional
 * HC injection export, GDN QKV/Z/alpha/beta projections, causal ShortConv1d,
 * GDN recurrence, and gated-norm ssm_out projection) into one resident
 * cooperative megakernel node via @ref lowerLocalMegakernelRegion.
 */
#pragma once

#include <string>

namespace llaminar2
{
    class ComputeGraph;

    /**
     * @brief Contract a participant-local ROCm prefill GDN pre-attention region into one persistent megakernel.
     * @param graph Cold participant-local ComputeGraph under layer composition.
     * @param gdnProjectionName Original GDN projection node name (e.g. `layer1_gdn_proj`).
     * @param previousInputBoundary Previous layer's terminal boundary node name, or empty at Layer 0 / post-PLE.
     * @return True when the region was lowered into a persistent prefill GDN megakernel; false when
     *         the region is outside the declared single-request prefill scope (e.g. non-ROCm or verifier).
     */
    bool lowerRetainedROCmPrefillGDN(
        ComputeGraph &graph,
        const std::string &gdnProjectionName,
        const std::string &previousInputBoundary,
        bool reserveCoresidency = false);
} // namespace llaminar2
