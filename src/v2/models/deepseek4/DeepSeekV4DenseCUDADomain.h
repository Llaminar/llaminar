/**
 * @file DeepSeekV4DenseCUDADomain.h
 * @brief Checked policy for the full-depth DeepSeek-V4 CUDA text continuation.
 *
 * The same rank owns a homogeneous domain, its tensor-sharded routed/shared
 * experts and its dense attention collective. This policy does not discover
 * devices, manufacture ownership, or admit any memory. It consumes the
 * original inventory-bound domain; the caller must retain that binding
 * through plan construction, physical admission and runtime preparation.
 */
#pragma once

#include "DeepSeekV4BufferLayout.h"
#include "DeepSeekV4TensorParallelGeometry.h"
#include "DeepSeekV4MappedShardDomain.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    /** @brief Exactly one main-model continuation with a single native CUDA rank owner. */
    class DenseCUDADomain final
    {
    public:
        /**
         * @brief Check the immutable dense and expert ownership envelope.
         * @param plan Canonical ExpertOverlay policy after original inventory binding.
         * @param model Original DeepSeek-V4 model geometry, not local arena dimensions.
         * @return Borrowed checked domain. The caller retains the original placement owner.
         * @throws std::invalid_argument For foreign roles, incomplete groups, or conflicting expert policy.
         */
        [[nodiscard]] static DenseCUDADomain bind(const MoERoutedExpertPlacementPlan &plan,
            const DeepSeekV4MemoryGeometry &model)
        {
            const auto mapped = MappedShardDomain::bind(plan);
            if (!plan.usesExpertOverlayAuthority() || (!mapped && (plan.domains.size() != 1 || plan.routed_tiers.size() != 1)) ||
                plan.continuation_domain_spec.effectiveDensePolicy() != DenseParallelPolicy::TensorParallel ||
                plan.effectiveBaseModelDomain() != plan.continuation_domain ||
                plan.shared_expert_domain != plan.continuation_domain ||
                plan.routed_tiers.front().domain != plan.continuation_domain)
                throw std::invalid_argument("DeepSeek-V4 dense TP requires one unified full-depth tensor-parallel CUDA continuation and expert tier");

            const auto &domain = mapped ? mapped->continuation : plan.domains.front();
            const auto count = domain.participants.size();
            if (domain.name != plan.continuation_domain || domain.scope != ExecutionDomainScope::RANK_LOCAL ||
                domain.backend != CollectiveBackendType::NCCL || domain.owner_rank < 0 || count < 2 ||
                count > static_cast<std::size_t>(DeepSeekV4TensorParallelGeometry::maximumParticipants(model)))
                throw std::invalid_argument("DeepSeek-V4 dense TP needs rank-local NCCL and nonempty whole-group ownership on each CUDA participant");
            if (!domain.world_ranks.empty() && (domain.world_ranks.size() != count ||
                std::any_of(domain.world_ranks.begin(), domain.world_ranks.end(), [&](int rank) { return rank != domain.owner_rank; })))
                throw std::invalid_argument("DeepSeek-V4 dense TP cannot mix original MPI rank owners");
            if (domain.routed_compute_policy != RoutedExpertComputePolicy::TensorSharded ||
                domain.routed_phase_policy != RoutedExpertPhasePolicy::Uniform ||
                domain.routed_decode_assignment_policy != RoutedExpertAssignmentPolicy::StaticOwner ||
                domain.routed_prefill_assignment_policy != RoutedExpertAssignmentPolicy::StaticOwner)
                throw std::invalid_argument("DeepSeek-V4 dense TP requires one original tensor-sharded routed/shared expert policy for both phases");
            if (!domain.weights.empty() && (domain.weights.size() != count ||
                std::any_of(domain.weights.begin(), domain.weights.end(), [&](float weight) {
                    return !std::isfinite(weight) || weight <= 0.f || weight != domain.weights.front();
                })))
                throw std::invalid_argument("DeepSeek-V4 dense TP uses balanced whole-group intervals, not proportional workshares");

            const auto &first = domain.participants.front();
            for (auto it = domain.participants.begin(); it != domain.participants.end(); ++it)
            {
                const auto device = it->toLocalDeviceId();
                if (!device.is_cuda() || !device.is_valid() || !it->sameHost(first) ||
                    !it->hasValidNuma() || it->numa_node != first.numa_node ||
                    std::any_of(domain.participants.begin(), it, [&](const auto &other) {
                        return other.toLocalDeviceId() == device;
                    }))
                    throw std::invalid_argument("DeepSeek-V4 dense TP needs distinct CUDA members on the original rank's observed NUMA node");
            }
            return DenseCUDADomain(domain, mapped ? &mapped->service : nullptr);
        }

        /** @brief The borrowed binding cannot be built from a temporary placement owner. */
        static DenseCUDADomain bind(const MoERoutedExpertPlacementPlan &&, const DeepSeekV4MemoryGeometry &) = delete;

        /** @return The original, ordered placement owner, not a second topology. */
        [[nodiscard]] const RoutedExpertDomain &domain() const noexcept { return *domain_; }

        /** @return The original mapped F-shard service, absent on a CUDA-only continuation. */
        [[nodiscard]] const RoutedExpertDomain *mappedService() const noexcept { return mapped_; }

    private:
        /** @brief Only a checked placement may construct this borrowed witness. */
        DenseCUDADomain(const RoutedExpertDomain &domain, const RoutedExpertDomain *mapped)
            : domain_(&domain), mapped_(mapped) {}
        const RoutedExpertDomain *domain_;
        const RoutedExpertDomain *mapped_;
    };

    /** @brief Exactly one full-depth DeepSeek-V4 CPU continuation over distinct MPI ranks. */
    class DenseCPUDomain final
    {
    public:
        /**
         * @brief Check the immutable dense and expert ownership envelope for CPU Global/NodeLocal TP.
         * @param plan Canonical ExpertOverlay policy after original inventory binding.
         * @param model Original DeepSeek-V4 model geometry, not local arena dimensions.
         * @return Borrowed checked domain. The caller retains the original placement owner.
         * @throws std::invalid_argument For foreign roles, invalid scope/backend, duplicate ranks, or conflicting policy.
         */
        [[nodiscard]] static DenseCPUDomain bind(const MoERoutedExpertPlacementPlan &plan,
            const DeepSeekV4MemoryGeometry &model)
        {
            if (!plan.usesExpertOverlayAuthority() || plan.domains.size() != 1 || plan.routed_tiers.size() != 1 ||
                plan.continuation_domain_spec.effectiveDensePolicy() != DenseParallelPolicy::TensorParallel ||
                plan.effectiveBaseModelDomain() != plan.continuation_domain ||
                plan.shared_expert_domain != plan.continuation_domain ||
                plan.routed_tiers.front().domain != plan.continuation_domain)
                throw std::invalid_argument("DeepSeek-V4 CPU dense TP requires one unified full-depth tensor-parallel CPU continuation and expert tier");

            const auto &domain = plan.domains.front();
            const auto count = domain.participants.size();
            const bool valid_scope =
                domain.scope == ExecutionDomainScope::NODE_LOCAL ||
                domain.scope == ExecutionDomainScope::GLOBAL;
            const bool valid_backend =
                domain.backend == CollectiveBackendType::AUTO ||
                domain.backend == CollectiveBackendType::MPI ||
                domain.backend == CollectiveBackendType::UPI;
            if (domain.name != plan.continuation_domain || !valid_scope || !valid_backend ||
                count < 2 || count > static_cast<std::size_t>(DeepSeekV4TensorParallelGeometry::maximumParticipants(model)))
                throw std::invalid_argument("DeepSeek-V4 CPU dense TP needs node-local or global MPI/UPI collectives and nonempty whole-group ownership");
            if (domain.world_ranks.size() != count)
                throw std::invalid_argument("DeepSeek-V4 CPU dense TP requires explicit MPI world ranks for every participant");
            for (auto it = domain.world_ranks.begin(); it != domain.world_ranks.end(); ++it)
            {
                if (*it < 0 || std::find(domain.world_ranks.begin(), it, *it) != it)
                    throw std::invalid_argument("DeepSeek-V4 CPU dense TP requires distinct non-negative MPI rank owners");
            }
            if ((domain.routed_compute_policy != RoutedExpertComputePolicy::TensorSharded &&
                 domain.routed_compute_policy != RoutedExpertComputePolicy::Apportioned) ||
                domain.routed_phase_policy != RoutedExpertPhasePolicy::Uniform ||
                domain.routed_decode_assignment_policy != RoutedExpertAssignmentPolicy::StaticOwner ||
                domain.routed_prefill_assignment_policy != RoutedExpertAssignmentPolicy::StaticOwner)
                throw std::invalid_argument("DeepSeek-V4 CPU dense TP requires tensor-sharded or apportioned static-owner routed experts for both phases");
            if (!domain.weights.empty() && (domain.weights.size() != count ||
                std::any_of(domain.weights.begin(), domain.weights.end(), [&](float weight) {
                    return !std::isfinite(weight) || weight <= 0.f || weight != domain.weights.front();
                })))
                throw std::invalid_argument("DeepSeek-V4 CPU dense TP uses balanced whole-group intervals, not proportional workshares");

            for (const auto &member : domain.participants)
            {
                const auto device = member.toLocalDeviceId();
                if (!member.isCPU() || !device.is_cpu() || !device.is_valid())
                    throw std::invalid_argument("DeepSeek-V4 CPU dense TP requires valid CPU endpoints for every participant");
            }
            return DenseCPUDomain(domain);
        }

        static DenseCPUDomain bind(const MoERoutedExpertPlacementPlan &&, const DeepSeekV4MemoryGeometry &) = delete;

        /** @return The original, ordered placement owner, not a second topology. */
        [[nodiscard]] const RoutedExpertDomain &domain() const noexcept { return *domain_; }

    private:
        explicit DenseCPUDomain(const RoutedExpertDomain &domain) : domain_(&domain) {}
        const RoutedExpertDomain *domain_;
    };

    /** @brief Borrowed checked DeepSeek-V4 dense TP domain (either rank-local CUDA or multi-rank CPU). */
    class DenseDomain final
    {
    public:
        /** @brief Bind either a CPU or CUDA dense TP continuation based on the continuation domain's participants. */
        [[nodiscard]] static DenseDomain bind(const MoERoutedExpertPlacementPlan &plan,
            const DeepSeekV4MemoryGeometry &model)
        {
            const auto continuation = std::find_if(plan.domains.begin(), plan.domains.end(),
                [&](const auto &domain) { return domain.name == plan.continuation_domain; });
            if (continuation != plan.domains.end() &&
                !continuation->participants.empty() &&
                std::all_of(continuation->participants.begin(), continuation->participants.end(),
                    [](const auto &member) { return member.isCPU(); }))
            {
                const auto cpu = DenseCPUDomain::bind(plan, model);
                return DenseDomain(cpu.domain(), nullptr, true);
            }
            const auto cuda = DenseCUDADomain::bind(plan, model);
            return DenseDomain(cuda.domain(), cuda.mappedService(), false);
        }

        static DenseDomain bind(const MoERoutedExpertPlacementPlan &&, const DeepSeekV4MemoryGeometry &) = delete;

        [[nodiscard]] const RoutedExpertDomain &domain() const noexcept { return *domain_; }
        [[nodiscard]] const RoutedExpertDomain *mappedService() const noexcept { return mapped_; }
        [[nodiscard]] bool isCPU() const noexcept { return is_cpu_; }
        [[nodiscard]] bool isCUDA() const noexcept { return !is_cpu_; }

    private:
        DenseDomain(const RoutedExpertDomain &domain, const RoutedExpertDomain *mapped, bool is_cpu)
            : domain_(&domain), mapped_(mapped), is_cpu_(is_cpu) {}
        const RoutedExpertDomain *domain_;
        const RoutedExpertDomain *mapped_;
        bool is_cpu_;
    };
}

