/**
 * @file DeepSeekV4MappedShardDomain.h
 * @brief Distinguish the sharded CPU service from the colocated whole-expert ticket.
 *
 * The continuation retains all dense layers, attention and the shared branch.
 * Only complete routed cohorts may move; the CPU service contributes original
 * router slots, never an additional dense participant or a second local sum.
 */
#pragma once

#include "execution/moe/MoEIntermediateShardStaticGraphAdmission.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    /** @brief Non-owning pair of original inventory-bound service domains. */
    struct MappedShardDomain final
    {
        const RoutedExpertDomain &continuation;
        const RoutedExpertDomain &service;

        /**
         * @brief Identify the two sharded tiers without constructing a new placement.
         * @return No witness for other paths, including ordinary colocated CPU experts.
         * @throws std::invalid_argument For inconsistent membership on the mapped path.
         *
         * Source-block and intermediate interval identity are checked separately
         * against the actual weight directory by rank resolution.
         */
        [[nodiscard]] static std::optional<MappedShardDomain> bind(const MoERoutedExpertPlacementPlan &plan)
        {
            if (!hasMappedGPUCPUIntermediateShardTopology(plan)) return std::nullopt;
            const auto &gpu = *std::find_if(plan.domains.begin(), plan.domains.end(),
                [&](const auto &domain) { return domain.name == plan.continuation_domain; });
            if (!gpu.participants.front().toLocalDeviceId().is_cuda()) return std::nullopt;
            const auto &cpu = *std::find_if(plan.domains.begin(), plan.domains.end(),
                [&](const auto &domain) { return domain.name == plan.routed_tiers.back().domain; });
            if (!plan.isTieredOverlay() || plan.domains.size() != 2 ||
                plan.continuation_domain_spec.effectiveDensePolicy() != DenseParallelPolicy::TensorParallel ||
                plan.effectiveBaseModelDomain() != gpu.name || cpu.participants.size() != gpu.participants.size() ||
                cpu.world_ranks.size() != cpu.participants.size())
                throw std::invalid_argument("DeepSeek-V4 mapped shards require aligned CUDA and CPU cohorts with a CUDA dense owner");
            for (std::size_t i = 0; i < cpu.participants.size(); ++i)
            {
                const auto &member = cpu.participants[i];
                if (!member.hasValidNuma() || !member.sameHost(gpu.participants.front()) || cpu.world_ranks[i] < 0 ||
                    std::any_of(cpu.participants.begin(), cpu.participants.begin() + i,
                        [&](const auto &other) { return member.sameNuma(other); }))
                    throw std::invalid_argument("DeepSeek-V4 mapped CPU fragments need distinct observed NUMA endpoints on the continuation host");
            }
            return MappedShardDomain{gpu, cpu};
        }
        static std::optional<MappedShardDomain> bind(const MoERoutedExpertPlacementPlan &&) = delete;
    };
}
