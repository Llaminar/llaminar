/**
 * @file MoEOverlayDeviceControllerTopology.h
 * @brief Frozen leader/follower topology for an all-GPU ExpertOverlay authority.
 *
 * ExpertOverlay has one logical authority in every multi-participant MoE cell.
 * When every routed-expert participant is a GPU, this type resolves that
 * authority into one continuation-root leader plus device-resident follower
 * groups. Homogeneous rank-local groups retain their native NCCL/RCCL control
 * collective; group roots exchange the small topology-wide policy record over
 * a separately certified node-local mapped fabric. No tier name, accelerator
 * vendor, MPI rank, or socket number has a privileged meaning.
 */

#pragma once

#include "MoEExpertOwnerMap.h"
#include "MoEOverlayDynamicPolicyWorkspace.h"
#include "MoEOverlayRouteTarget.h"
#include "MoEOverlayDeviceControllerFabricABI.h"
#include <optional>

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    /**
     * @brief One native-control group beneath the topology-wide authority.
     *
     * A group is never a second planner. Only @ref leader_participant_id in the
     * enclosing topology computes policy. This root validates or relays the
     * leader's immutable command and every other member follows through the
     * declared intra-group transport.
     */
    struct MoEOverlayDeviceControllerGroup
    {
        int group_id = -1;             ///< Dense stable group ordinal.
        int tier_index = -1;           ///< Placement tier index, not preference.
        int tier_priority = 0;         ///< Opaque integer ordering from the plan.
        int domain_ordinal = -1;       ///< Stable index in `plan.domains`.
        std::string domain_name;        ///< Exact declarative domain identity.
        int root_participant_id = -1;  ///< Device follower root for this group.
        int root_world_rank = -1;      ///< MPI rank owning the group root.
        DeviceId root_device = DeviceId::invalid(); ///< Exact local root device.
        std::vector<int> participant_ids; ///< Sorted global participant ids.
        MoEOverlayDeviceControllerIntraGroupTransport intra_group_transport =
            MoEOverlayDeviceControllerIntraGroupTransport::SingleParticipant;
        MoEOverlayDeviceControllerInterGroupTransport inter_group_transport =
            MoEOverlayDeviceControllerInterGroupTransport::NodeLocalMapped;
        /** Original complete cohort over participant_ids, or absent for whole-owner groups. */
        MoEOverlayRouteTarget cohort_target;

        /** @return Whether immutable topology fields name a usable group. */
        [[nodiscard]] bool valid() const noexcept;

        /** @return Whether this group contains @p participant_id. */
        [[nodiscard]] bool contains(int participant_id) const noexcept;
    };

    /**
     * @brief Complete immutable device-controller topology for one model.
     *
     * The leader is resolved from the continuation domain and its logical root,
     * so moving CUDA/ROCm cards between ranks or reversing which vendor owns
     * continuation changes data only. `topology_fingerprint` authenticates the
     * exact participant/group/priority recipe embedded by retained graphs.
     */
    struct MoEOverlayDeviceControllerTopology
    {
        /** @brief Original immutable source geometry; expert residency is not retained here. */
        struct CohortDeclaration
        {
            int tier_index = -1;
            std::shared_ptr<const MoEExpertShardCohort> cohort;
        };
        int leader_participant_id = -1; ///< Sole policy and epoch-CAS writer.
        int leader_group_id = -1;       ///< Group containing the leader.
        int leader_world_rank = -1;     ///< Rank owning the leader GPU.
        DeviceId leader_device = DeviceId::invalid(); ///< Exact leader GPU.
        std::vector<MoEExpertOwnerParticipant> participants; ///< Canonical owner-map order.
        std::vector<MoEOverlayDeviceControllerGroup> groups; ///< Canonical group order.
        std::vector<CohortDeclaration> source_cohorts; ///< Original tier/layer source families only.
        int first_model_layer = 0; ///< Global layer origin for per-layer frozen quotas.
        /** Immutable per-tier live expert quotas copied from the frozen plan (empty if unresolved). */
        std::vector<std::vector<int>> frozen_tier_live_experts_per_layer;
        std::uint64_t topology_fingerprint = 0u; ///< Non-zero frozen identity.

        /** @return Whether @p tier_index holds positive frozen residency on @p model_layer. */
        [[nodiscard]] bool tierHasFrozenResidencyForLayer(
            int tier_index, int model_layer) const noexcept
        {
            if (tier_index < 0 ||
                static_cast<std::size_t>(tier_index) >=
                    frozen_tier_live_experts_per_layer.size())
            {
                return true;
            }
            const auto &quotas =
                frozen_tier_live_experts_per_layer[static_cast<std::size_t>(
                    tier_index)];
            if (quotas.empty())
                return true;
            if (model_layer < first_model_layer)
                return false;
            const std::size_t offset =
                static_cast<std::size_t>(model_layer - first_model_layer);
            if (offset >= quotas.size())
                return false;
            return quotas[offset] > 0;
        }

        /** @return Whether every topology invariant needed by graph wiring holds. */
        [[nodiscard]] bool valid() const noexcept;

        /** @return Group containing @p participant_id, or null when absent. */
        [[nodiscard]] const MoEOverlayDeviceControllerGroup *groupForParticipant(
            int participant_id) const noexcept;

        /** @param target Original whole/cohort route value.
         * @return Its exact original group; cohort members are never scalar aliases. */
        /**
         * @brief Enumerate one immutable policy vertex per whole target or complete cohort.
         * @return Original target tags with exact extents into existing group rosters.
         * @throws std::invalid_argument For unaddressable counts or incomplete topology.
         */
        [[nodiscard]] std::vector<MoEOverlayDeviceControllerLogicalTargetMetadata> logicalTargets() const;

        [[nodiscard]] const MoEOverlayDeviceControllerGroup *groupForTarget(
            MoEOverlayRouteTarget target) const noexcept;

        /** @param target Original complete cohort target. @param layer Model-global source layer.
         * @return SAME retained source geometry, absent for unknown or whole targets. */
        [[nodiscard]] std::shared_ptr<const MoEExpertShardCohort> cohortForTarget(
            MoEOverlayRouteTarget target, int layer) const noexcept;

        /** @return Whether a mapped inter-group device control fabric is required. */
        [[nodiscard]] bool usesNodeLocalMappedControl() const noexcept;
    };

    /** @brief Cold BOM projection of the actual sole mapped-policy allocation owner. */
    struct MoEOverlayDynamicPolicyWorkspaceDeclaration
    {
        int world_rank = -1;
        DeviceId device = DeviceId::invalid();
        MoEOverlayDynamicPolicyShape shape;
    };

    /**
     * @brief Quote mapped-policy scratch using the same tier grouping and leader rules as runtime.
     * @param plan Original source declaration, before any expert quota or placement search.
     * @param experts Original complete expert axis.
     * @return Sole allocation owner, absent when no mapped policy graph exists.
     * @throws std::invalid_argument For incomplete/foreign participant or geometry metadata.
     * @note This contributes typed BOM input only; physical locality and capacity remain
     *       inventory/PMA admission decisions. No owner rows or live ledger are created.
     */
    [[nodiscard]] std::optional<MoEOverlayDynamicPolicyWorkspaceDeclaration>
    declareMoEOverlayDynamicPolicyWorkspace(
        const MoERoutedExpertPlacementPlan &plan,
        std::uint32_t experts,
        std::uint32_t layers = 1u);

    /** Inputs that bind declarative ranks to physical-node locality. */
    struct MoEOverlayDeviceControllerTopologyOptions
    {
        /**
         * Node id indexed by world rank, copied from `IMPITopology`.
         * Cross-rank locality is never inferred from rank numbers, sockets, or
         * the string `localhost`.
         */
        std::span<const int> world_rank_node_ids;
    };

    /**
     * @brief Resolve one node-local all-GPU leader/follower control topology.
     *
     * The function accepts only a frozen device-resident ExpertOverlay plan and
     * its exact immutable owner-map catalogue. Any CPU participant, missing
     * world-rank identity, cross-node edge, malformed continuation root, or
     * inconsistent participant catalogue is rejected. This is intentional:
     * an unsupported all-GPU fabric must fail setup rather than select host
     * policy as a fallback.
     *
     * @param plan Frozen placement, priority, domain, and continuation policy.
     * @param owner_map Stable global participant catalogue for the first epoch.
     * @param options Physical rank-to-node binding from MPI topology discovery.
     * @return Complete immutable device-controller topology.
     * @throws std::invalid_argument when ownership or topology is malformed.
     * @throws std::logic_error when the requested all-GPU control edge cannot
     *         be represented by the node-local production fabric.
     */
    [[nodiscard]] MoEOverlayDeviceControllerTopology
    resolveMoEOverlayDeviceControllerTopology(
        const MoERoutedExpertPlacementPlan &plan,
        const MoEExpertOwnerMap &owner_map,
        const MoEOverlayDeviceControllerTopologyOptions &options);

    /** @return Stable diagnostic spelling for @p transport. */
    [[nodiscard]] const char *toString(
        MoEOverlayDeviceControllerIntraGroupTransport transport) noexcept;

    /** @return Stable diagnostic spelling for @p transport. */
    [[nodiscard]] const char *toString(
        MoEOverlayDeviceControllerInterGroupTransport transport) noexcept;
} // namespace llaminar2
