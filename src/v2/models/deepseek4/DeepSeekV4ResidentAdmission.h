/*!
 * @file DeepSeekV4ResidentAdmission.h
 * @brief Admission shared by DeepSeek-V4 CUDA resident graph selection and its physical quotes.
 *
 * A serial resident directory is borrowed across layers and forward graph
 * families. A live one-row decode does not imply that the owning family has
 * one request slot or no predictor. Use the retained capacity before planning
 * that directory, and use the forward role separately at materialization.
 */
#pragma once

#include "DeepSeekV4MappedShardDomain.h"
#include "execution/config/RuntimeConfig.h"
#include "execution/local_execution/graph/IGraphBuilder.h"
#include "execution/moe/MoEExpertOwnerMap.h"
#include "execution/moe/MoEExpertTokenRowTransfer.h"
#include "execution/moe/MoEOverlayHostedDispatchArena.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"

#include <algorithm>
#include <string>
#include <string_view>
#include <optional>

namespace llaminar2::deepseek4
{
    /** @brief The only retained request family that can borrow the serial resident programs. */
    class OrdinaryResidentRequest final
    {
        /** @return Whether any declared expert participant is a CPU endpoint (hosted tier intent). */
        static bool planHostsCPUExpertMembers(const MoERoutedExpertPlacementPlan &plan)
        {
            const auto members = MoEExpertOwnerMap::declaredParticipants(
                plan, {.reject_tensor_sharded_domains = false});
            return std::any_of(members.begin(), members.end(), [](const MoEExpertOwnerParticipant &member)
            {
                return member.device.is_cpu() || member.address.isCPU();
            });
        }

        /** @return Precise diagnostic for the not-implemented TP-cohort + hosted-CPU composite. */
        static std::string compositeDiagnostic(std::string_view reason)
        {
            return std::string("DeepSeek-V4 does not admit the requested tensor-parallel GPU cohort with "
                "hosted CPU expert members (") + std::string(reason) +
                "). The supported hosted form is ONE CUDA continuation participant with rank-local CPU "
                "expert members on a single world rank (world_size=1), sparse-token transfer and static "
                "whole-expert assignment. The typed TensorParallelHosted composite is not implemented.";
        }
    public:
        /**
         * @brief Recognize the original single-request native graph capacity.
         * @param request_capacity Retained request slots, not the live batch size.
         * @param mtp Startup predictor settings; request-level disablement does not release retained slots.
         * @return Immutable capacity certificate or no serial resident family for this envelope.
         */
        [[nodiscard]] static std::optional<OrdinaryResidentRequest> from(
            int request_capacity, const MTPRuntimeConfig &mtp)
        {
            if (request_capacity != 1 || retainsMTPGraphCapacity(mtp)) return std::nullopt;
            return OrdinaryResidentRequest{};
        }

        /**
         * @brief Check the execution role before binding counted or position-snapshot rows.
         * @param forward Current immutable model forward declaration.
         * @return Whether this actual forward borrows the admitted ordinary family.
         */
        [[nodiscard]] bool admits(const ForwardInput &forward) const noexcept
        {
            return forward.batch_size == 1 && forward.execution_role == ForwardExecutionRole::MainInference &&
                executableForwardSubmissionIntent(forward.graph_submission_intent);
        }

        /** @brief Authorize only shape declaration, never an executable resident row binding. */
        [[nodiscard]] bool declaresWorkspace(const ForwardInput &forward) const noexcept
        {
            return forward.batch_size == 1 && forward.execution_role == ForwardExecutionRole::MainInference &&
                forward.graph_submission_intent == ForwardGraphSubmissionIntent::WorkspaceDeclaration;
        }

        /**
         * @brief Select the one authorized co-located CPU ticket publisher from its sealed plan.
         * @param plan Canonical frozen ExpertOverlay placement.
         * @param rank Original world rank owning the publisher and all its CPU participants.
         * @param world_size Population of the selected execution communicator, not GPU visibility.
         * @param transfer Authored sparse or dense row transfer mode; dense is a separate path.
         * @return Original topology for admission, recording, and directory materialization.
         * @throws std::invalid_argument If the requested hosted-CPU composite is not implemented, or
         *         the placement authority is inconsistent. A plan naming CPU expert members is never
         *         silently reduced to a GPU-only graph: every membership shape that cannot resolve the
         *         hosted topology is a hard error under the fail-fast rule.
         */
        [[nodiscard]] std::optional<MoEOverlayHostedDispatchTopology> hostedTopology(
            const MoERoutedExpertPlacementPlan &plan, int rank, int world_size, MoEExpertTransferMode transfer) const
        {
            // The serial ticket has no MPI relay and the post program consumes
            // one complete-expert static-assignment ledger, never a TP shard.
            // The CPU-intent scan mirrors forRank's own authority ordering: an
            // unresolved/device-resident authority is never a hosted composite.
            const bool hosted_authority =
                plan.authority_execution == MoEOverlayAuthorityExecutionKind::HostResident;
            const auto continuation = std::find_if(plan.domains.begin(), plan.domains.end(),
                [&](const auto &domain) { return domain.name == plan.continuation_domain; });
            // OrdinaryResidentRequest::hostedTopology() governs the CUDA continuation ->
            // colocated CPU ticket publisher. Pure-CPU continuations execute host-resident
            // routed experts directly (including cross-host MPI CPU tiers) without CUDA tickets.
            if (continuation != plan.domains.end() &&
                !continuation->participants.empty() &&
                std::all_of(continuation->participants.begin(), continuation->participants.end(),
                    [](const auto &member) { return member.isCPU(); }))
            {
                return std::nullopt;
            }
            // Mapped F shards have their own rank-batch packet, placement epoch
            // and canonical return. Never quote a second colocated directory.
            if (hosted_authority)
                if (const auto mapped = MappedShardDomain::bind(plan))
                {
                    if (rank < 0 || rank >= world_size || mapped->continuation.owner_rank < 0 ||
                        mapped->continuation.owner_rank >= world_size || transfer != MoEExpertTransferMode::SparseTokenRows ||
                        std::any_of(mapped->service.world_ranks.begin(), mapped->service.world_ranks.end(),
                            [&](int owner) { return owner >= world_size; }))
                        throw std::invalid_argument("DeepSeek-V4 mapped shards require the original sparse ticket communicator");
                    return std::nullopt;
                }
            if (world_size != 1 || rank != 0 || transfer != MoEExpertTransferMode::SparseTokenRows)
            {
                if (hosted_authority && world_size != 1 && planHostsCPUExpertMembers(plan))
                    throw std::invalid_argument(compositeDiagnostic(
                        "CPU expert members exist on a multi-rank world (world_size=" +
                        std::to_string(world_size) + ")"));
                return std::nullopt;
            }
            const bool hosted_cpu_intent = hosted_authority && planHostsCPUExpertMembers(plan);
            if (continuation == plan.domains.end())
            {
                if (hosted_cpu_intent)
                    throw std::invalid_argument(compositeDiagnostic("missing continuation domain"));
                return std::nullopt;
            }
            if (continuation->participants.size() != 1)
            {
                if (hosted_cpu_intent)
                    throw std::invalid_argument(compositeDiagnostic(
                        "continuation domain has " + std::to_string(continuation->participants.size()) +
                        " GPU participants"));
                return std::nullopt;
            }
            if (continuation->routed_compute_policy == RoutedExpertComputePolicy::TensorSharded ||
                continuation->routed_compute_policy == RoutedExpertComputePolicy::GateUpOwnedDownColumns)
            {
                if (hosted_cpu_intent)
                    throw std::invalid_argument(compositeDiagnostic(
                        std::string("continuation uses tensor-sharded expert ownership (") +
                        routedExpertComputePolicyToString(continuation->routed_compute_policy) + ")"));
                return std::nullopt;
            }
            if (continuation->routed_decode_assignment_policy != RoutedExpertAssignmentPolicy::StaticOwner ||
                continuation->routed_prefill_assignment_policy != RoutedExpertAssignmentPolicy::StaticOwner)
            {
                if (hosted_cpu_intent)
                    throw std::invalid_argument(compositeDiagnostic(
                        "continuation does not use static owner assignment in both phases"));
                return std::nullopt;
            }
            return MoEOverlayHostedDispatchTopology::forRank(plan, rank);
        }

    private:
        OrdinaryResidentRequest() = default;
    };
}
