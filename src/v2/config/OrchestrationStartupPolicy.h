/**
 * @file OrchestrationStartupPolicy.h
 * @brief Publish explicit configuration into the process startup-policy view.
 *
 * The typed config preserves plan/apply intent; DebugEnv is the existing
 * kernel/capture consumer view. This adapter runs only before runtime admission
 * and keeps direct launches and newly exec'd MPI children equivalent. It does
 * not change live graph identities or introduce another memory authority.
 */
#pragma once

namespace llaminar2
{
    struct OrchestrationConfig;
    struct ModelMemoryProfile;

    /**
     * @brief Seal MTP activation from authored intent and the canonical GGUF directory.
     * @param config Startup configuration; activation is concrete on return.
     * @param model Source-bound metadata with the learned-head tensor inventory.
     * @throws std::invalid_argument for missing required or incomplete learned heads.
     *
     * Explicit disablement remains a first-class configuration on MTP GGUFs.
     * Disabled execution with positive retained capacity still authenticates heads.
     */
    void resolveMTPStartupPolicy(OrchestrationConfig &config, const ModelMemoryProfile &model);
    /**
     * @brief Seal the TP collective precision a model's dense TP contract declares.
     * @param config Startup configuration; `tp_allreduce_precision_override` is concrete on return.
     * @param model Source-bound metadata naming the architecture.
     * @throws std::invalid_argument when an explicit precision conflicts with the contract.
     *
     * A model whose capability record requires FP32 dense collectives
     * (DeepSeek-V4) gets "fp32" on GPU topologies (rejecting conflicting
     * explicit precisions), while CPU-only Global TP topologies default to
     * "fp16" and admit explicit fp16/bf16/fp32. Other models are unchanged.
     */
    void resolveModelCollectiveStartupPolicy(
        OrchestrationConfig &config,
        const ModelMemoryProfile &model,
        bool cpu_only_cluster = false);
    /**
     * @brief Resolve automatic placement choices that a model's graph narrows: experts whole and in place, the n-gram table in RAM, and the
     * prefix cache as slots on the devices.
     * @throws std::invalid_argument when an explicit choice contradicts it.
     */
    void resolveModelPlacementStartupPolicy(OrchestrationConfig &config, const ModelMemoryProfile &model);
    /**
     * @brief Publish explicit prefill and deterministic startup settings once.
     * @param config Fully parsed configuration, before any model admission.
     * @throws std::invalid_argument for invalid explicit prefill capacity.
     * @throws std::runtime_error when the process environment cannot be updated.
     *
     * Omitted settings leave inherited diagnostic policy untouched. Reapplication
     * is idempotent; this must never be called during active model execution.
     */
    void publishOrchestrationStartupPolicy(const OrchestrationConfig &config);
}
