/**
 * @file MoEOptimizationStatus.h
 * @brief Typed, passive lifecycle status for adaptive MoE optimization.
 *
 * Runtime policy remains owned by the host residency authority or by the
 * device-resident controller. This value is a read-only projection of that
 * owner state for correctness gates and diagnostics. It is deliberately
 * independent of PerfStats: disabling instrumentation must never change when
 * certification, movement, or publication is considered complete.
 */

#pragma once

#include "backends/DeviceId.h"
#include "MoEOptimizationMovementEndpoint.h"
#include "DeviceMoERebalanceLoadSpreadProof.h"
#include "MoEOptimizationStages.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>
#include <variant>

namespace llaminar2
{
    /** Exact owner of a live ExpertOverlay optimization lifecycle. */
    enum class MoEOptimizationAuthority : std::uint8_t
    {
        None,   ///< No ExpertOverlay execution authority exists.
        Host,   ///< A host-owned multi-tier or heterogeneous authority is live.
        Device, ///< An all-GPU device authority is live, including mixed vendors.
        Pipeline, ///< Independent stage authorities; identities remain stage-local.
    };

    /** Explicit lifecycle state of adaptive ExpertOverlay movement. */
    enum class MoEOptimizationLifecycleState : std::uint8_t
    {
        NotApplicable,    ///< The model does not use ExpertOverlay.
        MovementDisabled, ///< Movement cannot run under the policy or authenticated no-peer topology.
        LearningEconomy,  ///< Measured economy is not yet active in policy.
        Active,           ///< Measured economy is installed and movement may run.
        Drained,          ///< Admission is closed and terminal evidence is stable.
        Failed,           ///< The owning lifecycle reached a terminal failure.
    };

    /**
     * @brief Exact background activity owned by the live optimization authority.
     *
     * Lifecycle readiness and current work are deliberately separate. An
     * `Active` Dynamic policy can be collecting a new demand window, exchanging
     * an already-frozen proposal, moving bytes, or publishing a new residency.
     * Callers that need an immutable measurement epoch must inspect this typed
     * state rather than guessing from a movement counter or optional telemetry.
     */
    enum class MoEOptimizationActivityState : std::uint8_t
    {
        NotApplicable, ///< No ExpertOverlay optimization authority exists.
        Dormant,       ///< Policy or an authenticated no-peer topology prevents movement.
        LearningEconomy, ///< Measured policy inputs are not yet installed.
        CollectingDemand, ///< No complete demand window or wave is admitted.
        ReconcilingDemand, ///< The owner is checking for queued demand/work.
        PlanningMovement, ///< One frozen demand generation is being optimized.
        AwaitingAuthorityProposal, ///< A follower owns only its passive mailbox.
        ExchangingProposal, ///< A canonical distributed plan is in flight.
        MovingWeights, ///< Preparation, transfer, or retirement is active.
        PublishingResidency, ///< A prepared placement is becoming selectable.
        Draining, ///< New work is closed while admitted work is reaped.
        Failed,   ///< The activity owner failed terminally.
        DeviceOwned, ///< Activity is GPU-resident; terminal receipts do not imply live quiescence.
        StageOwned, ///< Independent stage activities are reported individually.
    };

    /**
     * @brief Monotonic totals published by the actual movement owner.
     *
     * These values describe completed, durable placement changes only. They
     * are operational state projected by the host authority or device
     * controller, not reconstructed from optional telemetry. A caller may
     * subtract two observations to attribute movement to a request interval.
     */
    struct MoEOptimizationMovementTotals
    {
        std::uint64_t transactions = 0u; ///< Physically completed movement waves.
        std::uint64_t commands = 0u; ///< Expert migration commands completed.
        std::uint64_t physical_bytes = 0u; ///< Durable projection payload bytes.
        std::uint64_t promotions = 0u; ///< Moves toward a smaller tier priority.
        std::uint64_t demotions = 0u; ///< Moves toward a larger tier priority.
        std::uint64_t same_priority_moves = 0u; ///< In-tier skew rebalances.
    };

    /** Thermal direction of one completed physical expert movement edge. */
    enum class MoEOptimizationMovementDirection : std::uint8_t
    {
        Promotion,    ///< Destination has a smaller numeric tier priority.
        Demotion,     ///< Destination has a larger numeric tier priority.
        SamePriority, ///< Movement rebalances participants within one priority.
    };

    /**
     * @brief Logical placement objective advanced by one completed move cycle.
     *
     * Physical direction and optimization intent are deliberately independent.
     * A participant rebalance can be folded into the destination of a
     * promotion or demotion, while a same-priority edge can merely close the
     * capacity cycle required by a tier-residency change. Correctness gates
     * must therefore inspect this typed axis instead of inferring intent from
     * endpoint priorities or optional telemetry.
     */
    enum class MoEOptimizationMovementAxis : std::uint8_t
    {
        TierResidency,       ///< Improves expert assignment between priorities.
        ParticipantPlacement, ///< Reduces skew inside an apportioned tier.
        Combined, ///< The enclosing closed cycle advances both objectives.
    };

    /** @return Whether @p axis advances cross-tier residency. */
    [[nodiscard]] constexpr bool advancesTierResidency(
        MoEOptimizationMovementAxis axis) noexcept
    {
        return axis == MoEOptimizationMovementAxis::TierResidency ||
               axis == MoEOptimizationMovementAxis::Combined;
    }

    /** @return Whether @p axis advances within-tier participant placement. */
    [[nodiscard]] constexpr bool advancesParticipantPlacement(
        MoEOptimizationMovementAxis axis) noexcept
    {
        return axis == MoEOptimizationMovementAxis::ParticipantPlacement ||
               axis == MoEOptimizationMovementAxis::Combined;
    }

    /**
     * @brief Typed immutable identity of one durably completed expert move.
     *
     * This record is published by the same host or device authority that owns
     * placement. It is suitable for correctness attribution and CSV export;
     * optional PerfStats rows may mirror it but are never reconstructed into
     * this type.
     */
    struct MoEOptimizationMovementEdge
    {
        MoEOptimizationAuthority authority =
            MoEOptimizationAuthority::None;
        std::uint64_t transaction = 0u;
        std::uint64_t candidate_epoch = 0u;
        int layer = -1;
        int expert = -1;
        std::size_t cycle_index = 0u;
        std::size_t cycle_size = 0u;
        MoEOptimizationMovementDirection direction =
            MoEOptimizationMovementDirection::SamePriority;
        /** Logical objective of this edge's authoritative closed cycle. */
        MoEOptimizationMovementAxis axis =
            MoEOptimizationMovementAxis::TierResidency;
        MoEOptimizationMovementEndpoint source;
        MoEOptimizationMovementEndpoint destination;
        int source_priority = 0;
        int destination_priority = 0;
        std::uint64_t estimated_weight_bytes = 0u;
        std::uint64_t activation_count = 0u;
        bool blocking_inference = false;

        /** @brief Compare the complete authoritative movement identity. */
        bool operator==(const MoEOptimizationMovementEdge &) const = default;

        /** @return Whether every identity required by parity is valid. */
        [[nodiscard]] bool valid() const noexcept
        {
            return (authority == MoEOptimizationAuthority::Host ||
                    authority == MoEOptimizationAuthority::Device) &&
                   transaction > 0u && candidate_epoch > 0u && layer >= 0 &&
                   expert >= 0 && cycle_size > 0u &&
                   source.validForLayer(layer) && destination.validForLayer(layer) && source.target().word() != destination.target().word();
        }
    };

    /** @brief Exact nanosecond equation sealed by a time-based placement policy. */
    struct MoEOptimizationTimeEconomy
    {
        std::uint64_t projected_service_gain_ns = 0u;
        std::uint64_t projected_transfer_and_repack_ns = 0u;
        std::uint64_t projected_inference_interference_ns = 0u;
        std::uint64_t projected_net_benefit_ns = 0u;
        /** True when Track 100 lag-adjusted async pricing governed net benefit. */
        bool async_wall_pricing = false;

        /** @brief Compare the complete authoritative economy identity. */
        bool operator==(const MoEOptimizationTimeEconomy &) const = default;

        /** @return Whether identity and exact net-benefit arithmetic agree. */
        [[nodiscard]] bool valid() const noexcept
        {
            if (projected_service_gain_ns == 0u ||
                projected_net_benefit_ns == 0u)
            {
                return false;
            }
            if (async_wall_pricing)
            {
                return projected_service_gain_ns > projected_inference_interference_ns &&
                       projected_net_benefit_ns ==
                           projected_service_gain_ns - projected_inference_interference_ns;
            }
            if (projected_transfer_and_repack_ns >
                    std::numeric_limits<std::uint64_t>::max() -
                        projected_inference_interference_ns)
            {
                return false;
            }
            const std::uint64_t projected_cost_ns =
                projected_transfer_and_repack_ns +
                projected_inference_interference_ns;
            return projected_service_gain_ns > projected_cost_ns &&
                   projected_net_benefit_ns ==
                       projected_service_gain_ns - projected_cost_ns;
        }
    };

    /**
     * @brief Immutable economic proof for one committed movement transaction.
     *
     * The variant preserves the admitting policy's units. Native homogeneous
     * GPU decisions retain routed-load equations; time-based host/mixed-vendor
     * policies retain their nanosecond estimates. Neither can stand in for the
     * other. Followers may mirror the sealed proof but cannot manufacture it.
     */
    struct MoEOptimizationMovementEconomy
    {
        MoEOptimizationAuthority authority = MoEOptimizationAuthority::None;
        std::uint64_t transaction = 0u;
        std::uint64_t candidate_epoch = 0u;
        std::uint64_t command_count = 0u;
        std::uint64_t cycle_count = 0u;
        std::variant<MoEOptimizationTimeEconomy, DeviceMoERebalanceLoadSpreadProof> proof;

        /** @brief Compare identity and the complete unit-qualified proof. */
        bool operator==(const MoEOptimizationMovementEconomy &) const = default;

        /** @return Whether identity and the actual admitting equation agree. */
        [[nodiscard]] bool valid() const noexcept
        {
            if ((authority != MoEOptimizationAuthority::Host &&
                 authority != MoEOptimizationAuthority::Device) || transaction == 0u ||
                candidate_epoch == 0u || command_count == 0u || cycle_count == 0u)
                return false;
            if (const auto *load = std::get_if<DeviceMoERebalanceLoadSpreadProof>(&proof))
            {
                // Native ownership swaps are two-edge cycles. A host policy
                // cannot acquire a cheaper evidence contract by changing units.
                return authority == MoEOptimizationAuthority::Device && load->valid() &&
                    cycle_count == load->ownership_swap_accepts &&
                    cycle_count <= std::numeric_limits<std::uint64_t>::max() / 2u &&
                    command_count == cycle_count * 2u;
            }
            return std::get<MoEOptimizationTimeEconomy>(proof).valid();
        }
    };

    /**
     * @brief Exclusive cycle counts for the two ExpertOverlay placement axes.
     *
     * `combined` names one closed cycle that advances both objectives. It is
     * deliberately not also counted in either pure-axis bucket, so `total()`
     * is the exact number of classified cycles.
     */
    struct MoEOptimizationCycleAxisCounts
    {
        std::uint64_t tier_residency = 0u;
        std::uint64_t participant_placement = 0u;
        std::uint64_t combined = 0u;

        /** @return The exact number of exclusively classified cycles. */
        [[nodiscard]] constexpr std::uint64_t total() const noexcept
        {
            return tier_residency + participant_placement + combined;
        }

        /** @return Whether the buckets sum to @p expected without overflow. */
        [[nodiscard]] constexpr bool matchesTotal(
            std::uint64_t expected) const noexcept
        {
            if (tier_residency > expected)
                return false;
            expected -= tier_residency;
            if (participant_placement > expected)
                return false;
            expected -= participant_placement;
            return combined == expected;
        }

        /** @brief Compare all exclusive axis buckets. */
        bool operator==(const MoEOptimizationCycleAxisCounts &) const = default;
    };

    /** Exact interpretation of a host-authority migration-cycle capacity. */
    enum class MoEOptimizationCycleCapacityKind : std::uint8_t
    {
        Bounded,   ///< A positive preallocated production transfer-slot BOM.
        Unbounded, ///< Protocol-only planning with no physical slot ceiling.
    };

    /**
     * @brief Typed host-policy proof for one admitted movement wave.
     *
     * Only the heterogeneous host policy authority creates this value.
     * Followers execute the authenticated selected plan and retain its movement
     * edges, but must not manufacture coordinator-owned candidate or rejection
     * accounting. Optional PerfStats records may mirror this proof; correctness
     * callers consume this type directly.
     */
    struct MoEOptimizationHostMovementAdmission
    {
        MoEOptimizationAuthority authority =
            MoEOptimizationAuthority::None;
        std::uint64_t transaction = 0u;
        std::uint64_t candidate_epoch = 0u;
        MoEOptimizationCycleCapacityKind cycle_capacity_kind =
            MoEOptimizationCycleCapacityKind::Bounded;
        std::uint64_t maximum_concurrent_cycles = 0u;

        std::uint64_t candidate_cycles = 0u;
        std::uint64_t policy_eligible_cycles = 0u;
        MoEOptimizationCycleAxisCounts policy_eligible_axes;

        std::uint64_t admitted_candidate_cycles = 0u;
        MoEOptimizationCycleAxisCounts admitted_candidate_axes;

        std::uint64_t admitted_physical_cycles = 0u;
        MoEOptimizationCycleAxisCounts admitted_physical_axes;

        std::uint64_t individual_policy_rejected_cycles = 0u;
        std::uint64_t dependent_payoff_rejected_cycles = 0u;
        std::uint64_t capacity_rejected_cycles = 0u;
        std::uint64_t participant_axis_budget_rejected_cycles = 0u;

        /** Dependency combinations considered outside cycle classification. */
        std::uint64_t dependent_cohort_candidates = 0u;
        /** Candidate dependency combinations rejected by joint economics. */
        std::uint64_t dependent_cohort_payoff_rejections = 0u;

        bool physical_cycle_recomposition = false;
        bool capacity_bounded = false;
        bool policy_bounded = false;

        /** @brief Compare the complete authority-owned admission proof. */
        bool operator==(
            const MoEOptimizationHostMovementAdmission &) const = default;

        /**
         * @return Whether identity, total classification, rejection accounting,
         *         flags, and physical transfer capacity agree exactly.
         */
        [[nodiscard]] bool valid() const noexcept
        {
            const bool valid_capacity =
                (cycle_capacity_kind ==
                     MoEOptimizationCycleCapacityKind::Bounded &&
                 maximum_concurrent_cycles > 0u &&
                 admitted_physical_cycles <= maximum_concurrent_cycles) ||
                (cycle_capacity_kind ==
                     MoEOptimizationCycleCapacityKind::Unbounded &&
                 maximum_concurrent_cycles == 0u);
            if (authority != MoEOptimizationAuthority::Host ||
                transaction == 0u || candidate_epoch != transaction ||
                !valid_capacity || candidate_cycles == 0u ||
                admitted_candidate_cycles == 0u ||
                admitted_physical_cycles == 0u ||
                !policy_eligible_axes.matchesTotal(policy_eligible_cycles) ||
                !admitted_candidate_axes.matchesTotal(
                    admitted_candidate_cycles) ||
                !admitted_physical_axes.matchesTotal(
                    admitted_physical_cycles) ||
                dependent_cohort_payoff_rejections >
                    dependent_cohort_candidates)
            {
                return false;
            }

            /* Subtraction-based checks avoid accepting wrapped counter sums. */
            if (individual_policy_rejected_cycles > candidate_cycles ||
                candidate_cycles - individual_policy_rejected_cycles !=
                    policy_eligible_cycles)
            {
                return false;
            }
            if (admitted_candidate_cycles > policy_eligible_cycles)
                return false;
            std::uint64_t unadmitted =
                policy_eligible_cycles - admitted_candidate_cycles;
            const auto consume_rejection = [&unadmitted](
                                               std::uint64_t rejected) noexcept
            {
                if (rejected > unadmitted)
                    return false;
                unadmitted -= rejected;
                return true;
            };
            if (!consume_rejection(dependent_payoff_rejected_cycles) ||
                !consume_rejection(capacity_rejected_cycles) ||
                !consume_rejection(
                    participant_axis_budget_rejected_cycles) ||
                unadmitted != 0u)
            {
                return false;
            }

            return physical_cycle_recomposition ==
                       (admitted_physical_cycles !=
                        admitted_candidate_cycles) &&
                   capacity_bounded == (capacity_rejected_cycles != 0u) &&
                   policy_bounded ==
                       (individual_policy_rejected_cycles != 0u ||
                        dependent_payoff_rejected_cycles != 0u ||
                        participant_axis_budget_rejected_cycles != 0u);
        }
    };

    /**
     * @brief Immutable controller receipt after physical capacity certification.
     *
     * These are already-authenticated command fields and the completed physical
     * validator's counts. Followers retain the receipt without acquiring the
     * leader's policy authority. Neither direction totals nor estimated bytes
     * substitute for the capacity proof or actual publication extent.
     */
    struct MoEOptimizationControllerMovementReceipt
    {
        std::uint64_t base_epoch = 0;
        std::uint64_t promotions = 0, demotions = 0, same_priority_moves = 0;
        std::uint64_t cross_domain_moves = 0, cross_rank_moves = 0, cross_backend_moves = 0;
        std::uint64_t snapshot_observations = 0;
        std::uint64_t priority_cost_before = 0, priority_cost_after = 0;
        std::uint64_t same_priority_makespan_before = 0, same_priority_makespan_after = 0;
        std::uint64_t accepted_cycles = 0; ///< Admitted policy cycles before physical decomposition.
        std::uint64_t physical_cycles = 0; ///< Closed physical circuits; shared vertices may merge policy cycles.
        std::uint64_t rejected_cycles = 0, phase_tradeoff_candidates = 0;
        std::uint64_t improvement_floor_rejected_cycles = 0, payoff_rejected_cycles = 0;
        std::uint64_t residency_rejected_cycles = 0;
        MoEOptimizationTimeEconomy economy;
        std::uint64_t changed_layers = 0, layer_scan_start = 0, layer_scan_next = 0;
        std::uint64_t edges_checked = 0, participant_coordinates_checked = 0, tier_coordinates_checked = 0;
        std::uint64_t malformed_edges = 0, participant_flow_violations = 0, tier_flow_violations = 0;

        /** @brief Compare all authenticated command and physical validator metadata. */
        bool operator==(const MoEOptimizationControllerMovementReceipt &) const = default;

        /**
         * @param epoch Durable epoch published by this exact completed wave.
         * @param commands Actual number of retired physical migration edges.
         * @return Whether the admitted economy, epoch and physical proof are coherent.
         */
        [[nodiscard]] bool valid(std::uint64_t epoch, std::uint64_t commands) const noexcept
        {
            return base_epoch > 0 && epoch > base_epoch && epoch - base_epoch == 1 &&
                promotions <= commands && demotions <= commands - promotions &&
                same_priority_moves == commands - promotions - demotions &&
                cross_domain_moves <= commands && cross_rank_moves <= commands && cross_backend_moves <= commands &&
                accepted_cycles > 0 && accepted_cycles <= commands &&
                physical_cycles > 0 && physical_cycles <= commands && economy.valid() &&
                edges_checked == commands && participant_coordinates_checked > 0 && tier_coordinates_checked > 0 &&
                malformed_edges == 0 && participant_flow_violations == 0 && tier_flow_violations == 0;
        }
    };

    /**
     * @brief Actual physical work retired by one device-owned movement wave.
     *
     * This belongs to the completed movement ledger, independently of the
     * leader's economic estimates. Distributed followers retain the same
     * authenticated publication without claiming ownership of its policy.
     * Native receipts report useful copied bytes; padded expert descriptors
     * and estimated transfer costs must never supply this value.
     */
    struct MoEOptimizationDeviceMovementPublication
    {
        std::uint64_t transaction = 0u; ///< Completed protocol transaction.
        std::uint64_t candidate_epoch = 0u; ///< Published durable placement epoch.
        std::uint64_t command_count = 0u; ///< Exact completed migration edges.
        std::uint64_t physical_payload_bytes = 0u; ///< Actual retired wave payload.
        /** Present only for the topology-wide time-policy controller. */
        std::optional<MoEOptimizationControllerMovementReceipt> controller;

        /** @brief Compare the entire physical publication, without floating conversion. */
        bool operator==(const MoEOptimizationDeviceMovementPublication &) const = default;

        /** @return Whether a completed, positive-work publication is represented. */
        [[nodiscard]] bool valid() const noexcept
        {
            return transaction != 0u && candidate_epoch != 0u &&
                command_count != 0u && physical_payload_bytes != 0u &&
                (!controller || controller->valid(candidate_epoch, command_count));
        }
    };

    /**
     * @brief Race-safe model-lifetime movement evidence snapshot.
     *
     * Implementations retain complete edges for the runner lifetime. A future
     * bounded implementation must increase `discarded_edges`; correctness
     * campaigns reject such a truncated snapshot rather than silently losing
     * the edge that selected a numerical witness.
     */
    struct MoEOptimizationMovementLedger
    {
        std::vector<MoEOptimizationMovementEdge> edges;
        std::uint64_t discarded_edges = 0u;
        /** Coordinator/device-policy proofs, one per committed movement wave. */
        std::vector<MoEOptimizationMovementEconomy> economy;
        std::uint64_t discarded_economy_records = 0u;
        /** Host-policy admission proofs; distributed followers omit these. */
        std::vector<MoEOptimizationHostMovementAdmission> host_admissions;
        std::uint64_t discarded_host_admission_records = 0u;
        /** Actual device transport receipts, including policy followers. */
        std::vector<MoEOptimizationDeviceMovementPublication> device_publications;
        std::uint64_t discarded_device_publications = 0u;

        /** Independent PP histories; a composed ledger has no unscoped records. */
        MoEOptimizationStages<MoEOptimizationMovementLedger> stages;

        /** @return Whether the complete runner-lifetime ledger is present. */
        [[nodiscard]] bool complete() const noexcept
        {
            if (discarded_edges || discarded_economy_records ||
                discarded_host_admission_records || discarded_device_publications)
                return false;
            if (!stages.empty() && (!edges.empty() || !economy.empty() ||
                !host_admissions.empty() || !device_publications.empty()))
                return false;
            for (const auto &stage : stages.entries())
                if (!stage.value.complete())
                    return false;
            return true;
        }
    };

    /** Input whose next completed window can admit a placement transaction. */
    enum class MoEOptimizationDemandScope : std::uint8_t
    {
        RoutedRows, ///< Host-owned RCU histogram combines real routed rows.
        PrefillCadence, ///< Device scheduler's retired-prefill submission window.
        DecodeCadence, ///< Device scheduler's retired-decode submission window.
    };

    /**
     * @brief Passive headroom before the authority may admit another decision.
     *
     * Host policy projects its RCU histogram bank. Device policy projects the
     * more occupied of its independent prefill/decode submission windows; the
     * scope names which real traffic can close that window. Cadence is not a
     * host copy of GPU histograms and cannot prove routing or profitable moves.
     * This is not a reservation: a caller may use it to admit an immutable
     * measurement cohort only while that caller owns exclusive inference
     * admission. Keeping the capacity beside the count prevents callers from
     * copying a controller window constant or inferring lifecycle state from
     * optional PerfStats counters.
     */
    struct MoEOptimizationDemandWindow
    {
        std::uint64_t generation = 0u; ///< Histogram rotation or cadence consumption.
        std::uint64_t collected_routed_rows = 0u; ///< Occupancy in the named scope.
        std::uint64_t capacity_routed_rows = 0u; ///< Decision threshold.
        MoEOptimizationDemandScope scope =
            MoEOptimizationDemandScope::RoutedRows;
        /** Selected phase's retired rows awaiting next-command delivery. */
        std::uint64_t pending_submission_rows = 0u;

        /** @return Whether the authority published a usable window geometry. */
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return capacity_routed_rows > 0u &&
                   (scope == MoEOptimizationDemandScope::RoutedRows ||
                    scope == MoEOptimizationDemandScope::PrefillCadence ||
                    scope == MoEOptimizationDemandScope::DecodeCadence);
        }

        /**
         * @return Rows that can be added before the window reaches its decision
         *         threshold, or zero when the threshold is already complete.
         */
        [[nodiscard]] constexpr std::uint64_t remainingRoutedRows() const noexcept
        {
            return valid() && collected_routed_rows < capacity_routed_rows
                       ? capacity_routed_rows - collected_routed_rows
                       : 0u;
        }

        /**
         * @brief Test whether one exclusive cohort stays below the next decision.
         * @param routed_rows Exact routed rows the cohort will execute.
         * @return True only when adding every row remains strictly below the
         *         window threshold.
         *
         * Equality is deliberately rejected: the final row would complete the
         * demand window and allow asynchronous proposal/publication while the
         * caller is still validating the cohort's terminal epoch.
         */
        [[nodiscard]] constexpr bool canAdmitExclusiveCohort(
            std::uint64_t routed_rows) const noexcept
        {
            return routed_rows > 0u && routed_rows < remainingRoutedRows();
        }
    };

    /**
     * @brief Last completed device-authored Dynamic placement decision.
     *
     * A completed movement ledger intentionally contains only durable moves.
     * This receipt preserves the equally important no-movement outcome without
     * consulting optional PerfStats. It is copied from the authenticated
     * command header after every completed decision window; it never drives
     * policy or mirrors mutable device state.
     */
    struct MoEOptimizationDecisionReceipt
    {
        std::uint64_t transaction = 0u;
        std::uint64_t candidate_epoch = 0u;
        std::uint64_t snapshot_observations = 0u;
        std::uint32_t command_count = 0u;
        std::uint32_t accepted_cycles = 0u;
        std::uint32_t rejected_cycles = 0u;
        std::uint32_t phase_tradeoff_candidates = 0u;
        std::uint32_t improvement_floor_rejected_cycles = 0u;
        std::uint32_t payoff_rejected_cycles = 0u;
        std::uint32_t residency_rejected_cycles = 0u;
        std::uint64_t priority_cost_before = 0u;
        std::uint64_t priority_cost_after = 0u;
        std::uint64_t same_priority_makespan_before = 0u;
        std::uint64_t same_priority_makespan_after = 0u;
        std::uint64_t projected_service_gain_ns = 0u;
        std::uint64_t projected_transfer_and_repack_ns = 0u;
        std::uint64_t projected_inference_interference_ns = 0u;
        std::uint64_t projected_net_benefit_ns = 0u;
        std::uint32_t layer_scan_start = 0u;
        std::uint32_t layer_scan_next = 0u;
        /** Native request namespace for transaction; zero for non-request-scoped authorities. */
        std::uint64_t source_request_epoch = 0u;
        /** False when the retained native policy proof has no rejection-count observation. */
        bool rejected_cycles_observed = true;

        /** @return Whether the receipt names one completed decision window. */
        [[nodiscard]] constexpr bool valid() const noexcept
        {
            return transaction > 0u && candidate_epoch > 0u &&
                (rejected_cycles_observed || rejected_cycles == 0u);
        }

        /** @return Whether policy deliberately completed without movement. */
        [[nodiscard]] constexpr bool noMovement() const noexcept
        {
            return valid() && command_count == 0u;
        }
    };

    /** Monotonic relationship between two optimization progress snapshots. */
    enum class MoEOptimizationProgressRelation : std::uint8_t
    {
        Regressed, ///< At least one authoritative counter moved backwards.
        Unchanged, ///< No durable, demand, or reconciliation edge advanced.
        Advanced,  ///< At least one authoritative lifecycle edge advanced.
    };

    /**
     * @brief Compact monotonic stamp for a live optimization lifecycle.
     *
     * Long-running placement decisions and asynchronous histogram drains may
     * span more than one wall-clock interval while still completing an
     * independently bounded wave on every interval.  This stamp lets a
     * lifecycle watchdog distinguish that healthy progress from a stalled
     * authority without treating transient activity enum changes as progress.
     * Demand occupancy is ordered lexicographically by RCU generation and row
     * count because rotating a full bank deliberately resets its row count.
     */
    struct MoEOptimizationProgressStamp
    {
        std::uint64_t published_movement_waves = 0u;
        std::uint64_t completed_transactions = 0u;
        std::uint64_t completed_commands = 0u;
        std::uint64_t completed_physical_bytes = 0u;
        std::uint64_t completed_promotions = 0u;
        std::uint64_t completed_demotions = 0u;
        std::uint64_t completed_same_priority_moves = 0u;
        std::uint64_t completed_decision_windows = 0u;
        std::uint64_t demand_generation = 0u;
        std::uint64_t demand_rows = 0u;
        std::uint64_t published_progress_generation = 0u;
        std::uint64_t reconciled_progress_generation = 0u;
        /** Independent authority progress; sums cannot hide one stage regressing. */
        MoEOptimizationStages<MoEOptimizationProgressStamp> stages;

        /**
         * @brief Classify this observation relative to an earlier stamp.
         * @param previous Earlier observation from the same authority lifetime.
         * @return Regressed, unchanged, or advanced monotonic progress.
         */
        [[nodiscard]] MoEOptimizationProgressRelation relationTo(
            const MoEOptimizationProgressStamp &previous) const noexcept
        {
            bool stage_advanced = false;
            const auto current_stages = stages.entries();
            const auto prior_stages = previous.stages.entries();
            if (current_stages.size() != prior_stages.size())
                return MoEOptimizationProgressRelation::Regressed;
            for (std::size_t i = 0; i < current_stages.size(); ++i)
            {
                if (current_stages[i].identity != prior_stages[i].identity)
                    return MoEOptimizationProgressRelation::Regressed;
                const auto relation = current_stages[i].value.relationTo(prior_stages[i].value);
                if (relation == MoEOptimizationProgressRelation::Regressed)
                    return relation;
                stage_advanced |= relation == MoEOptimizationProgressRelation::Advanced;
            }
            const bool scalar_regressed =
                published_movement_waves <
                    previous.published_movement_waves ||
                completed_transactions < previous.completed_transactions ||
                completed_commands < previous.completed_commands ||
                completed_physical_bytes <
                    previous.completed_physical_bytes ||
                completed_promotions < previous.completed_promotions ||
                completed_demotions < previous.completed_demotions ||
                completed_same_priority_moves <
                    previous.completed_same_priority_moves ||
                completed_decision_windows < previous.completed_decision_windows ||
                published_progress_generation <
                    previous.published_progress_generation ||
                reconciled_progress_generation <
                    previous.reconciled_progress_generation;
            const bool demand_regressed =
                demand_generation < previous.demand_generation ||
                (demand_generation == previous.demand_generation &&
                 demand_rows < previous.demand_rows);
            if (scalar_regressed || demand_regressed)
                return MoEOptimizationProgressRelation::Regressed;

            const bool scalar_advanced =
                published_movement_waves >
                    previous.published_movement_waves ||
                completed_transactions > previous.completed_transactions ||
                completed_commands > previous.completed_commands ||
                completed_physical_bytes >
                    previous.completed_physical_bytes ||
                completed_promotions > previous.completed_promotions ||
                completed_demotions > previous.completed_demotions ||
                completed_same_priority_moves >
                    previous.completed_same_priority_moves ||
                completed_decision_windows > previous.completed_decision_windows ||
                published_progress_generation >
                    previous.published_progress_generation ||
                reconciled_progress_generation >
                    previous.reconciled_progress_generation;
            const bool demand_advanced =
                demand_generation > previous.demand_generation ||
                (demand_generation == previous.demand_generation &&
                 demand_rows > previous.demand_rows);
            return stage_advanced || scalar_advanced || demand_advanced
                       ? MoEOptimizationProgressRelation::Advanced
                       : MoEOptimizationProgressRelation::Unchanged;
        }
    };

    /**
     * @brief Immutable observation of the sole MoE optimization authority.
     *
     * `published_movement_waves` is zero at the initial placement and advances
     * once for each durable placement publication on every authority kind. A
     * device authority may publish a new RCU-selectable residency before its
     * asynchronous source retirement completes; callers requiring completed
     * physical work must additionally observe
     * `completed_movement.transactions`. The counter is intentionally
     * normalized rather than exposing host placement epochs (which begin at
     * one) beside device movement counters (which begin at zero). Callers may
     * observe progress but cannot mutate or advance it.
     */
    struct MoEOptimizationStatus
    {
        MoEOptimizationAuthority authority =
            MoEOptimizationAuthority::None;
        MoEOptimizationLifecycleState state =
            MoEOptimizationLifecycleState::NotApplicable;
        MoEOptimizationActivityState activity =
            MoEOptimizationActivityState::NotApplicable;
        std::uint64_t published_movement_waves = 0u;
        /** Cumulative completed physical movement from the owning authority. */
        MoEOptimizationMovementTotals completed_movement;
        /** Passive headroom from the actual histogram/submission owner. */
        MoEOptimizationDemandWindow demand_window;
        /** Number of completed Dynamic policy decisions, including no-ops. */
        std::uint64_t completed_decision_windows = 0u;
        /** Last authenticated policy result, including a zero-move decision. */
        std::optional<MoEOptimizationDecisionReceipt> last_decision;
        /**
         * Latest externally published maintenance-progress generation.
         *
         * Host inference increments this generation before waking its
         * background authority. Device-only authorities leave both progress
         * generations at zero because their captured controller owns the
         * complete decision boundary.
         */
        std::uint64_t published_progress_generation = 0u;
        /**
         * Latest progress generation for which the host authority observed no
         * complete demand window after polling every active source.
         */
        std::uint64_t reconciled_progress_generation = 0u;
        std::string diagnostic;
        /** Sealed stage observations; parent counters are additive summaries only. */
        MoEOptimizationStages<MoEOptimizationStatus> stages;

        /** @return Whether a Dynamic authority may currently publish movement. */
        [[nodiscard]] bool active() const noexcept
        {
            return state == MoEOptimizationLifecycleState::Active;
        }

        /**
         * @return Monotonic lifecycle stamp suitable for a no-progress watchdog.
         *
         * Activity is intentionally absent: `ReconcilingDemand` and
         * `MovingWeights` may alternate while retrying one unchanged edge.
         * Only durable movement, RCU demand, or published reconciliation
         * authority can renew a bounded watchdog.
         */
        [[nodiscard]] MoEOptimizationProgressStamp progressStamp() const
        {
            MoEOptimizationProgressStamp result{
                .published_movement_waves = published_movement_waves,
                .completed_transactions =
                    completed_movement.transactions,
                .completed_commands = completed_movement.commands,
                .completed_physical_bytes =
                    completed_movement.physical_bytes,
                .completed_promotions = completed_movement.promotions,
                .completed_demotions = completed_movement.demotions,
                .completed_same_priority_moves =
                    completed_movement.same_priority_moves,
                .completed_decision_windows = completed_decision_windows,
                .demand_generation = demand_window.generation,
                .demand_rows = demand_window.collected_routed_rows,
                .published_progress_generation =
                    published_progress_generation,
                .reconciled_progress_generation =
                    reconciled_progress_generation,
            };
            if (!stages.empty())
            {
                std::vector<MoEOptimizationStages<MoEOptimizationProgressStamp>::Entry> values;
                values.reserve(stages.entries().size());
                for (const auto &stage : stages.entries())
                    values.push_back({stage.identity, stage.value.progressStamp()});
                result.stages = MoEOptimizationStages<MoEOptimizationProgressStamp>::seal(std::move(values));
            }
            return result;
        }

        /**
         * @return Whether no complete demand window or admitted wave is active.
         *
         * A distributed follower's preposted mailbox is also quiescent: it
         * owns no policy decision or physical transaction until the authority
         * publishes a proposal. A host policy authority additionally requires
         * every inference/event notification visible in this snapshot to have
         * been reconciled. This prevents a stale `CollectingDemand` state from
         * masquerading as a boundary immediately after inference fills a new
         * histogram window.
         */
        [[nodiscard]] bool quiescentBetweenWaves() const noexcept
        {
            if (!stages.empty())
                return active() && std::all_of(stages.entries().begin(), stages.entries().end(), [](const auto &stage)
                {
                    const auto &value = stage.value;
                    return value.state == MoEOptimizationLifecycleState::NotApplicable ||
                        value.state == MoEOptimizationLifecycleState::MovementDisabled ||
                        value.quiescentBetweenWaves();
                });
            return active() &&
                   published_progress_generation ==
                       reconciled_progress_generation &&
                   (activity ==
                        MoEOptimizationActivityState::CollectingDemand ||
                    activity == MoEOptimizationActivityState::
                        AwaitingAuthorityProposal);
        }

        /**
         * @brief Decide whether an exclusive cohort may begin without movement.
         * @param routed_rows Exact routed rows executed by the complete cohort.
         * @return True only at a reconciled between-wave boundary with enough
         *         typed demand-window headroom.
         *
         * This is a passive admission fact, not a lease. The caller must own
         * exclusive request admission from this observation through the cohort;
         * ordinary concurrent servers should never use it as a synchronization
         * primitive.
         */
        [[nodiscard]] bool canBeginExclusiveCohort(
            std::uint64_t routed_rows) const noexcept
        {
            if (!quiescentBetweenWaves())
                return false;
            if (!stages.empty())
                return routed_rows > 0 && std::all_of(stages.entries().begin(), stages.entries().end(), [&](const auto &stage)
                {
                    return !stage.value.active() || stage.value.canBeginExclusiveCohort(routed_rows);
                });
            return demand_window.canAdmitExclusiveCohort(routed_rows);
        }

        /** @return Whether measured Dynamic economy is still being learned. */
        [[nodiscard]] bool learning() const noexcept
        {
            return state ==
                MoEOptimizationLifecycleState::LearningEconomy;
        }

        /** @return Whether admission closed with immutable terminal evidence. */
        [[nodiscard]] bool drained() const noexcept
        {
            return state == MoEOptimizationLifecycleState::Drained;
        }

        /** @return Whether the owning lifecycle has failed terminally. */
        [[nodiscard]] bool failed() const noexcept
        {
            return state == MoEOptimizationLifecycleState::Failed;
        }
    };
} // namespace llaminar2
