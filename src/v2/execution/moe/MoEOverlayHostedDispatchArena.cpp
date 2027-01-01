/**
 * @file MoEOverlayHostedDispatchArena.cpp
 * @brief Prepare one PMA-owned outbound CUDA ticket workspace from the original hosted topology.
 *
 * The cold transfer uploads only original CPU membership. Live rows and
 * current expert placement remain device-owned; the directory is dirtied and
 * republished by each original captured publisher, not reset by the host.
 */
#include "MoEOverlayHostedDispatchArena.h"

#include "MoEExpertOwnerMap.h"
#include "MoEExpertShardCohort.h"
#include "MoEOverlayHostServiceContract.h"
#include "MoERoutedExpertPlacementPlan.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "planning/PhysicalMemoryAuthority.h"
#include "transfer/TransferEngine.h"

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>

namespace llaminar2
{
    std::optional<MoEOverlayHostedDispatchTopology> MoEOverlayHostedDispatchTopology::forRank(
        const MoERoutedExpertPlacementPlan &plan, int rank, ForeignCPUs foreign)
    {
        if (rank < 0 || !plan.enabled || !plan.isTieredOverlay() ||
            plan.authority_execution != MoEOverlayAuthorityExecutionKind::HostResident)
            return std::nullopt;
        const auto declared = MoEExpertOwnerMap::declaredParticipants(
            plan, {.reject_tensor_sharded_domains = false});
        // Pre-quota plans still price the original roster. A complete frozen
        // zero quota retires the same endpoint as the native parent envelope.
        const auto participants = MoEOverlayHostServiceContract::admittedExpertParticipants(plan, declared);
        const auto root_id = std::max(0, plan.continuation_domain_spec.logical_root_participant);
        const auto root = std::find_if(participants.begin(), participants.end(),
            [&](const auto &member) { return member.participant_id == root_id; });
        if (root == participants.end() || !root->device.is_cuda() ||
            !root->world_rank_known || root->world_rank != rank ||
            root->domain_name != plan.continuation_domain)
            return std::nullopt;
        MoEOverlayHostedDispatchTopology topology{root->device, rank, {}, false};
        for (const auto &member : participants)
        {
            // A relay to another rank/device domain may need these same hidden
            // rows. It is not described by a local CPU consumer union.
            if (!member.world_rank_known || member.world_rank != rank)
            {
                if (foreign == ForeignCPUs::MappedLanes && member.world_rank_known && member.device.is_cpu())
                {
                    topology.mapped_ranks = true;
                    continue;
                }
                // A CPU expert member on a foreign world rank can never be
                // served by a rank-local ticket: the multi-rank hosted
                // composite is not implemented and must fail fast instead of
                // silently dropping the CPU tier.
                if (member.device.is_cpu() || member.address.isCPU())
                    throw std::invalid_argument(
                        "DeepSeek-V4 hosted CPU expert members must be rank-local to the CUDA ticket "
                        "publisher; a CPU tier on a foreign world rank is the not-implemented "
                        "multi-rank hosted composite and is not admitted.");
                return std::nullopt;
            }
            if (member.device.is_cpu())
                topology.cpu_members.push_back(member.participant_id);
            else if (!member.device.is_cuda() || member.domain_name != root->domain_name)
                return std::nullopt;
        }
        if (topology.cpu_members.empty()) return std::nullopt;
        return topology;
    }

    std::size_t MoEOverlayHostedDispatchArenaGeometry::directoryOffset() const
    {
        const auto stride = rosterStride();
        if (first_layer < 0 || layer_count <= 0 || first_layer > std::numeric_limits<int>::max() - layer_count ||
            row_capacity <= 0 || !stride || static_cast<std::size_t>(layer_count) >
                std::numeric_limits<std::size_t>::max() / stride)
            throw std::invalid_argument("Hosted dispatch arena has an invalid retained layer/row/member envelope");
        return stride * static_cast<std::size_t>(layer_count);
    }

    std::size_t MoEOverlayHostedDispatchArenaGeometry::rosterOffset(int layer) const
    {
        (void)directoryOffset();
        if (layer < first_layer || layer - first_layer >= layer_count)
            throw std::out_of_range("Hosted dispatch selected a foreign layer roster");
        return rosterStride() * static_cast<std::size_t>(layer - first_layer);
    }

    std::size_t MoEOverlayHostedDispatchArenaGeometry::bytes() const
    {
        const auto offset = directoryOffset();
        const auto directory = MoEOverlayHostedDispatchStorageLayout::forGeometry(0u, row_capacity).directory_bytes;
        if (directory > std::numeric_limits<std::size_t>::max() - offset)
            throw std::overflow_error("Hosted dispatch arena byte count overflows");
        return offset + directory;
    }

    MoEOverlayHostedDispatchArena::MoEOverlayHostedDispatchArena(
        const MoEOverlayHostedDispatchTopology &topology, MoEOverlayHostedDispatchArenaGeometry geometry,
        const MoEExpertOwnerMap &owners, std::uint32_t experts,
        const std::shared_ptr<PhysicalMemoryAuthority> &authority)
        : geometry_(geometry)
    {
        if (isGraphCaptureActive() || !topology.source.is_cuda() || topology.world_rank < 0 || !experts ||
            topology.cpu_members.size() != geometry_.members ||
            !authority || authority->worldRank() != topology.world_rank || !authority->contains(topology.source))
            throw std::invalid_argument("Hosted dispatch storage requires its original admitted CUDA rank outside capture");
        const auto bytes = geometry_.bytes();
        const auto roster_bytes = geometry_.directoryOffset();
        auto staging_lease = authority->claimNewAllocation(DeviceId::cpu(),
            PhysicalMemoryOwner::ExecutionWorkspace, roster_bytes);
        std::vector<MoEOverlaySharedDispatchTarget> roster(roster_bytes / sizeof(MoEOverlaySharedDispatchTarget));
        for (int layer = geometry_.first_layer; layer < geometry_.first_layer + geometry_.layer_count; ++layer)
        {
            auto *const records = roster.data() + geometry_.rosterOffset(layer) / sizeof(*roster.data());
            for (std::size_t i = 0; i < topology.cpu_members.size(); ++i)
            {
                const auto participant = topology.cpu_members[i];
                const auto *const member = owners.participantForId(participant);
                if (!member || !member->device.is_cpu() || !member->world_rank_known ||
                    member->world_rank != topology.world_rank)
                    throw std::logic_error("Hosted dispatch lost an original CPU consumer");
                records[i].participant = participant;
                if (const auto cohort = owners.originalShardCohort(member->tier_idx, layer))
                {
                    const auto declared = cohort->participants();
                    if (!std::any_of(declared.begin(), declared.end(), [&](const auto &source) {
                            return source.participant_id == participant && source.world_rank == topology.world_rank &&
                                   source.address == member->address;
                        }))
                        throw std::logic_error("Hosted dispatch consumer is outside its original shard cohort");
                    records[i].membership = MoEOverlayJointRouteTarget::fromOriginalCohort(experts, participant,
                        layer, member->tier_idx);
                }
            }
            if (!validateMoEOverlaySharedDispatchGroup(experts, layer, {records, geometry_.members}))
                throw std::logic_error("Hosted dispatch has inauthentic original CPU roster geometry");
        }
        lease_ = std::make_unique<PhysicalMemoryAllocationLease>(authority->claimNewAllocation(topology.source,
            PhysicalMemoryOwner::ExecutionWorkspace, bytes));
        auto &transfer = TransferEngine::instance();
        operands_ = transfer.allocateDeviceTransferBuffer(bytes, topology.source);
        // Synchronous *setup* upload uses the canonical transfer stream. By
        // its return the temporary host roster can retire before recording.
        const auto copied = transfer.execute({
            .source = {.host_ptr = roster.data(), .device = DeviceId::cpu(), .size_bytes = roster_bytes},
            .target_device = topology.source,
            .method = TransferMethod::HOST_TO_DEVICE,
            .target_ptr = operands_->mutableDeviceData(),
        });
        if (!copied.success)
            throw std::runtime_error("Hosted dispatch immutable roster upload failed: " + copied.error);
    }

    MoEOverlayHostedDispatchArena::~MoEOverlayHostedDispatchArena() = default;
}
