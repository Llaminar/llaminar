/**
 * @file MoEOverlayHostedDispatchArena.h
 * @brief Admission and ownership of the CUDA hosted publisher's immutable roster and live directory.
 *
 * One ordinary single-request heterogeneous continuation serializes layers and
 * replays. All its retained variants may borrow one directory after the
 * preceding ticket's publication frontier. Roster records are layer-addressed
 * because original CPU joint cohorts authenticate the model-global layer.
 * No host buffer shadows the current placement or device-selected rows.
 */
#pragma once

#include "backends/DeviceId.h"
#include "execution/moe/MoEOverlayHostedDispatchRows.h"

#include <memory>
#include <optional>
#include <vector>

namespace llaminar2
{
    class DeviceTransferBuffer;
    class MoEExpertOwnerMap;
    class PhysicalMemoryAuthority;
    class PhysicalMemoryAllocationLease;
    struct MoERoutedExpertPlacementPlan;

    /** @brief The original co-located CPU endpoint roster, not expert ownership. */
    struct MoEOverlayHostedDispatchTopology
    {
        DeviceId source = DeviceId::invalid(); ///< Exact CUDA continuation ticket publisher.
        int world_rank = -1;                   ///< Physical process owning every member and mapped ticket.
        std::vector<std::int32_t> cpu_members; ///< Original canonical participant ids, in planner order.
        bool mapped_ranks = false; ///< CPUs of other ranks compute experts too; their rows travel in the mapped activation lanes.

        /** @brief Who serves a CPU participant that belongs to another rank of the same host. */
        enum class ForeignCPUs : std::uint8_t
        {
            Refused,     ///< Nobody: the publisher of this model carries one rank-local ticket only.
            MappedLanes, ///< The model's resident grid also carries the mapped activation lanes.
        };

        /**
         * @brief Project the only rank-local hosted ticket authority from the admitted topology.
         * @param plan Canonical plan with sealed host-resident authority, before any device allocation.
         * @param rank Exact participating world rank, never inferred from device count.
         * @return Topology for one CUDA continuation with local CPU receivers, or no such authority.
         *         A distributed/relayed or higher-level transport belongs to a different contract.
         */
        [[nodiscard]] static std::optional<MoEOverlayHostedDispatchTopology> forRank(
            const MoERoutedExpertPlacementPlan &plan, int rank, ForeignCPUs foreign = ForeignCPUs::Refused);
    };

    /** @brief Shared typed BOM for an ordinary request's serial hosted publication storage. */
    struct MoEOverlayHostedDispatchArenaGeometry
    {
        int first_layer = 0;
        int layer_count = 0;
        int row_capacity = 0;
        std::uint32_t members = 0;

        /** @return Whether both graphs retain exactly the same layer, row and roster extents. */
        bool operator==(const MoEOverlayHostedDispatchArenaGeometry &) const noexcept = default;

        /** @return Minimum immutable roster bytes for one original model layer. */
        [[nodiscard]] constexpr std::size_t rosterStride() const noexcept
        { return MoEOverlayHostedDispatchStorageLayout::forGeometry(members, 1).membership_bytes; }

        /** @return The directory's byte offset following all retained layer rosters. */
        [[nodiscard]] std::size_t directoryOffset() const;

        /** @return Member offset for the authenticated model-global layer, rejecting foreign indices. */
        [[nodiscard]] std::size_t rosterOffset(int layer) const;

        /** @return Exact setup-only device bytes shared by admission and materialization. */
        [[nodiscard]] std::size_t bytes() const;
    };

    /** @brief Graph-lifetime binding to one admitted device roster and exclusive serial directory. */
    class MoEOverlayHostedDispatchArena final
    {
    public:
        /**
         * @brief Materialize immutable roster and scratch once, before native graph recording.
         * @param topology Exact CPU participants from original rank admission.
         * @param geometry Main-layer and retained row envelope used in the admitting BOM.
         * @param owners Original owner map authenticating the per-layer CPU joint cohort.
         * @param experts Original expert count (constant for this model family).
         * @param authority The execution instance's admitted physical-memory authority.
         */
        MoEOverlayHostedDispatchArena(const MoEOverlayHostedDispatchTopology &topology,
            MoEOverlayHostedDispatchArenaGeometry geometry, const MoEExpertOwnerMap &owners,
            std::uint32_t experts, const std::shared_ptr<PhysicalMemoryAuthority> &authority);

        /** @brief Release native bytes before retiring the physical lease. */
        ~MoEOverlayHostedDispatchArena();
        MoEOverlayHostedDispatchArena(const MoEOverlayHostedDispatchArena &) = delete;
        MoEOverlayHostedDispatchArena &operator=(const MoEOverlayHostedDispatchArena &) = delete;

        /** @return The unchanged admitted physical binding. */
        [[nodiscard]] const DeviceTransferBuffer &operands() const noexcept { return *operands_; }
        /** @return Immutable layout retained by every borrowing graph. */
        [[nodiscard]] const MoEOverlayHostedDispatchArenaGeometry &geometry() const noexcept { return geometry_; }

    private:
        MoEOverlayHostedDispatchArenaGeometry geometry_;
        std::unique_ptr<PhysicalMemoryAllocationLease> lease_;
        std::shared_ptr<DeviceTransferBuffer> operands_;
    };
}
