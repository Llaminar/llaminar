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

#include "execution/config/RuntimeConfig.h"
#include "execution/local_execution/graph/IGraphBuilder.h"
#include "execution/moe/MoEExpertTokenRowTransfer.h"
#include "execution/moe/MoEOverlayHostedDispatchArena.h"
#include "execution/moe/MoERoutedExpertPlacementPlan.h"

#include <algorithm>
#include <optional>

namespace llaminar2::deepseek4
{
    /** @brief The only retained request family that can borrow the serial resident programs. */
    class OrdinaryResidentRequest final
    {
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
         * @throws std::invalid_argument If the placement authority is inconsistent.
         */
        [[nodiscard]] std::optional<MoEOverlayHostedDispatchTopology> hostedTopology(
            const MoERoutedExpertPlacementPlan &plan, int rank, int world_size, MoEExpertTransferMode transfer) const
        {
            // The serial ticket has no MPI relay and the post program consumes
            // one complete-expert static-assignment ledger, never a TP shard.
            if (world_size != 1 || rank != 0 || transfer != MoEExpertTransferMode::SparseTokenRows)
                return std::nullopt;
            const auto continuation = std::find_if(plan.domains.begin(), plan.domains.end(),
                [&](const auto &domain) { return domain.name == plan.continuation_domain; });
            if (continuation == plan.domains.end() || continuation->participants.size() != 1 ||
                continuation->routed_compute_policy == RoutedExpertComputePolicy::TensorSharded ||
                continuation->routed_compute_policy == RoutedExpertComputePolicy::GateUpOwnedDownColumns ||
                continuation->routed_decode_assignment_policy != RoutedExpertAssignmentPolicy::StaticOwner ||
                continuation->routed_prefill_assignment_policy != RoutedExpertAssignmentPolicy::StaticOwner)
                return std::nullopt;
            return MoEOverlayHostedDispatchTopology::forRank(plan, rank);
        }

    private:
        OrdinaryResidentRequest() = default;
    };
}
