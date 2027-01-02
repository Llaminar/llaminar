/**
 * @file DeepSeekV4TopologySupport.h
 * @brief The DeepSeek-V4 dense-topology admission contract and its diagnostics.
 *
 * DeepSeekV4Graph supports both full-depth and pipeline-sliced layer intervals
 * over the hc * H Hyper-Connections residual trunk. DenseCUDADomain checks the
 * rank-local CUDA multi-participant continuation, and DenseCPUDomain checks the
 * multi-rank NODE_LOCAL/GLOBAL CPU continuation; other ExpertOverlay layouts
 * retain a single dense continuation, base-model and shared-expert owner.
 *
 * Routed experts are not dense work: additional ExpertOverlay tiers may have
 * any number of participants (for example a CPU tier over remote hosts or
 * NUMA endpoints).
 *
 * Multi-device MoE requests are canonicalized into a single-domain
 * ExpertOverlay before TP/PP validation, which retires the simple selectors
 * (tp_degree becomes 1). TPPPValidator therefore inspects the canonical domain
 * membership, not only the scalar degrees, and automatic candidate
 * construction never proposes a placement this contract rejects.
 */
#pragma once

namespace llaminar2::deepseek4
{
/** @brief Admission diagnostic for a dense request without the original bound native source/domain. */
inline constexpr const char *kDenseTensorParallelDomainRequired =
    "DeepSeek V4: dense tensor parallelism requires an original model directory and a bound rank-local CUDA or multi-rank CPU continuation";

/** @brief Admission diagnostic for any pipeline split of the main layers. */
inline constexpr const char *kPipelineParallelUnimplemented =
    "DeepSeek V4: pipeline parallelism unimplemented; run every layer on one continuation device "
    "(place routed experts on other devices with --expert-tier)";
} // namespace llaminar2::deepseek4
