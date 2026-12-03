/**
 * @file DeepSeekV4TopologySupport.h
 * @brief The DeepSeek-V4 dense-topology admission contract and its diagnostics.
 *
 * DeepSeekV4Graph builds one participant's complete attention block: all 64
 * query heads, the replicated MQA latent banks, the full lightning indexer and
 * the grouped output projection without any tensor-parallel collective. It
 * has no pipeline-stage graph either (DeepSeekV4GraphConfigBuilder requires the
 * whole layer interval). The model therefore admits exactly one dense owner:
 *
 *  - the continuation, base-model and shared-expert roles of an ExpertOverlay
 *    plan each name a domain with exactly one participant;
 *  - no pipeline stage set (authored --pp-stage, --pp, automatic PP or a
 *    resolved global pipeline) splits the main layers.
 *
 * Routed experts are not dense work: additional ExpertOverlay tiers may have
 * any number of participants (for example a CPU tier over two NUMA endpoints).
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
/** @brief Admission diagnostic for any multi-participant dense (continuation) domain. */
inline constexpr const char *kDenseTensorParallelUnimplemented =
    "DeepSeek V4: dense tensor parallelism unimplemented; the continuation domain must have exactly one "
    "participant (place routed experts on other devices with --expert-tier)";

/** @brief Admission diagnostic for any pipeline split of the main layers. */
inline constexpr const char *kPipelineParallelUnimplemented =
    "DeepSeek V4: pipeline parallelism unimplemented; run every layer on one continuation device "
    "(place routed experts on other devices with --expert-tier)";
} // namespace llaminar2::deepseek4
