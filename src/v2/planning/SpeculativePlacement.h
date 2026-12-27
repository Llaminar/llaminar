/**
 * @file SpeculativePlacement.h
 * @brief Classify the continuation that would own a DeepSeek-V4 speculative transaction.
 *
 * This only names the shape of an authored placement. Whether a shape is
 * admitted belongs to ModelCapabilities.h, and the topology compiler checks
 * the devices, ranks and shards afterwards.
 */
#pragma once

#include "config/OrchestrationConfig.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"

#include <algorithm>

namespace llaminar2::deepseek4
{
    /** @brief The continuation shapes that a speculative transaction can own. */
    enum class SpeculativePlacement { Unsupported, WholeDevice, LocalCUDATensorParallel, CUDATensorParallelWithCPUExperts };

    /** @return The authored continuation shape, before the topology compiler binds it. */
    [[nodiscard]] inline SpeculativePlacement speculativePlacement(const OrchestrationConfig &config, int worldSize)
    {
        if (config.cpu_global_tp_all_local || !config.device_map.empty() || config.cpu_layers != 0 ||
            config.pp_degree != 1 || config.tp_global_degree != 1)
            return SpeculativePlacement::Unsupported;
        if (const auto &plan = config.moe_routed_expert_plan)
        {
            // One domain owns the dense layers, on CUDA devices of one rank.
            const auto all = [](const auto &domain, DeviceType type) {
                return std::ranges::all_of(domain.participants, [&](const auto &device) { return device.device_type == type; });
            };
            const auto dense = std::ranges::find(plan->domains, plan->continuation_domain, &RoutedExpertDomain::name);
            if (dense == plan->domains.end() || dense->scope != ExecutionDomainScope::RANK_LOCAL ||
                dense->participants.size() < 2 || !all(*dense, DeviceType::CUDA) || plan->routed_tiers.empty() ||
                plan->routed_tiers.front().domain != dense->name || plan->domains.size() != plan->routed_tiers.size())
                return SpeculativePlacement::Unsupported;
            if (plan->domains.size() == 1)
                return worldSize == 1 ? SpeculativePlacement::LocalCUDATensorParallel : SpeculativePlacement::Unsupported;
            // Its other experts may live in one CPU shard per GPU, each owned by its own NUMA rank.
            const auto experts = std::ranges::find(plan->domains, plan->routed_tiers.back().domain, &RoutedExpertDomain::name);
            return plan->domains.size() == 2 && experts != plan->domains.end() && experts != dense &&
                    all(*experts, DeviceType::CPU) && experts->participants.size() == dense->participants.size() &&
                    static_cast<std::size_t>(worldSize) == experts->participants.size() &&
                    dense->routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
                    experts->routed_compute_policy == RoutedExpertComputePolicy::TensorSharded
                ? SpeculativePlacement::CUDATensorParallelWithCPUExperts : SpeculativePlacement::Unsupported;
        }
        if (worldSize != 1 || !config.device_for_this_rank || config.usesNamedDomains() || config.tp_degree != 1 || config.tp_local_degree != 1 ||
            !config.tp_devices.empty())
            return SpeculativePlacement::Unsupported;
        return SpeculativePlacement::WholeDevice;
    }

    /**
     * @return Whether the only domain of the plan holds a fixed shard of every routed expert on each participant, so that no expert can move.
     * @details The authored counterpart of hasStationaryTensorShardTopology(), which needs the owner rank that the topology compiler binds later.
     */
    [[nodiscard]] inline bool shardsEveryExpertOnce(const OrchestrationConfig &config) noexcept
    {
        const auto &plan = config.moe_routed_expert_plan;
        if (!plan || plan->domains.size() != 1 || plan->routed_tiers.size() != 1) return false;
        const auto &domain = plan->domains.front();
        const auto fixed = [](RoutedExpertAssignmentPolicy policy) {
            return resolveRoutedExpertAssignmentPolicy(policy) == RoutedExpertAssignmentPolicy::StaticOwner;
        };
        return domain.participants.size() > 1 && domain.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
            (domain.routed_phase_policy == RoutedExpertPhasePolicy::Unspecified || domain.routed_phase_policy == RoutedExpertPhasePolicy::Uniform) &&
            fixed(domain.routed_decode_assignment_policy) && fixed(domain.routed_prefill_assignment_policy);
    }
} // namespace llaminar2::deepseek4
