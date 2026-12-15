/**
 * @file MoEOverlayDevicePlacementPolicy.h
 * @brief CPU oracle for topology-wide device-owned ExpertOverlay placement.
 *
 * Production CUDA and HIP policy kernels consume mapped device snapshots and
 * must emit the same canonical command sequence as this pointer-free reference.
 * The reference is used by fast unit tests and real-device differential tests;
 * it is never an inference-time host authority.  Policy preserves every
 * logical target's per-layer expert quota, prefers lower integer priorities, and
 * then reduces logical-target makespan within equal-priority tiers.
 */

#pragma once

#include "DeviceMoERebalancePolicyShared.h"
#include "MoEOverlayDeviceControllerFabricABI.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace llaminar2
{
    /** Immutable original target and private index used by the replay oracle. */
    struct MoEOverlayDevicePlacementTarget
    {
        std::uint32_t vertex_index = 0u; ///< Private dense algorithm index, never a participant alias.
        std::int32_t tier_priority = 0;    ///< Lower integer means preferred tier.
        std::int32_t tier_index = -1;      ///< Original routed tier.
        MoEOverlayRouteTarget target;      ///< Original complete target tag.

        /** @return Whether this record occupies its canonical dense index. */
        [[nodiscard]] constexpr bool validAt(std::size_t index) const noexcept
        {
            return vertex_index == index && !target.isAbsent() &&
                (!target.isCohort() || std::int64_t(target.word()) == -std::int64_t(tier_index) - 2);
        }
    };

    /** Complete immutable measured costs and histories for the CPU oracle. */
    struct MoEOverlayDevicePlacementEconomyInput
    {
        std::uint32_t tier_count = 0u;
        std::uint32_t routed_experts_per_token = 0u;
        /** Device transaction/generation used by committed hysteresis. */
        std::uint64_t transaction_generation = 0u;
        /** `[decode,prefill][layer][expert]` cumulative routed demand. */
        std::vector<std::uint64_t> phase_expert_demand;
        /** `[target][layer][decode,prefill,grouped]` ns per activation. */
        std::vector<std::uint64_t> service_costs;
        /** Dense `[source][destination][layer]` directed movement prices. */
        std::vector<MoEOverlayDeviceControllerMigrationCost> migration_costs;
        /** `[layer][expert]` committed movement generation or never sentinel. */
        std::vector<std::uint64_t> last_moved_generation;
        std::uint64_t minimum_residency_generations = 0u;
        std::uint64_t payoff_horizon_tokens = 0u;
        std::uint64_t minimum_net_benefit_ns = 0u;
        /** Historical EWMA weight (0 selects legacy cumulative demand mode). */
        std::uint32_t historical_window_weight = 0u;
        /** Current-window EWMA weight (positive whenever EWMA is active). */
        std::uint32_t current_window_weight = 1u;
        /** Minimum single-window hits to admit a cold expert (<=1 disables). */
        std::uint32_t admission_min_hits =
            moe_rebalance_policy::kDefaultAdmissionMinHits;
        /** Minimum 2-bit saturating seen-window count to admit a cold expert (<=1 disables). */
        std::uint32_t admission_min_seen =
            moe_rebalance_policy::kDefaultAdmissionMinSeen;
        /** Layer wave interval for 2-bit seen-window right-shift decay (0 disables). */
        std::uint32_t admission_decay_wave_period =
            moe_rebalance_policy::kDefaultAdmissionDecayWavePeriod;
        /** Minimum promoted/demoted demand ratio per mille for cross-tier cycles (<=1000 disables). */
        std::uint32_t score_margin_permille =
            moe_rebalance_policy::kDefaultDynamicScoreMarginPerMille;
        /** Per-layer cycle cap during Prefill shadow priming (0 uses layout default). */
        std::uint32_t prefill_prime_max_cycles_per_layer =
            moe_rebalance_policy::kDefaultPrefillPrimeMaxCyclesPerLayer;
        /** Track 100 asynchronous pricing: old-epoch ns per routed token (0 = legacy blocking). */
        std::uint64_t token_period_ns = 0u;
        /** Track 100 extra asynchronous delay outside transfer/repack (ns). */
        std::uint64_t extra_async_delay_ns = 0u;
        /** Track 100 exposed publication fence latency (ns). */
        std::uint64_t publish_fence_ns = 0u;
        /**
         * Optional pre-wave packed 2-bit admission filter `[layer][(E+3)/4]`.
         * Empty means a freshly initialized all-zero filter (wave 1).
         */
        std::vector<std::uint8_t> admission_filter_state;
        /**
         * Optional pre-wave per-layer observed-wave counters `[layer]`.
         * Empty means all-zero counters (wave 1).
         */
        std::vector<std::uint32_t> admission_wave_counters;

        /** @return Whether every measured coordinate matches policy geometry. */
        [[nodiscard]] bool valid(
            std::uint32_t num_layers,
            std::uint32_t num_experts,
            std::uint32_t participant_count) const noexcept;
    };

    /** Complete immutable input to one durable Dynamic policy wave. */
    struct MoEOverlayDevicePlacementPolicyInput
    {
        std::uint32_t num_layers = 0u;
        std::uint32_t num_experts = 0u;
        std::vector<MoEOverlayDevicePlacementTarget> targets;

        /**
         * Logical-target-major, layer-major, expert-major normalized member receipts.
         * Every word is produced by
         * `moe_rebalance_policy::packCollectedState`; exactly one complete logical target
         * must carry the authoritative-owner bit for each layer/expert.
         */
        std::vector<std::uint64_t> collected_state;
        /** Original-root selected-route window, independent of physical ownership. */
        std::vector<std::uint64_t> selected_demand;

        /** Exact complete packed GPU expert bytes for each model layer. */
        std::vector<std::uint64_t> payload_bytes_per_layer;

        std::uint64_t base_epoch = 0u; ///< Durable epoch sampled by the snapshot.
        /** Device-owned first layer for this bounded cyclic policy scan. */
        std::uint32_t layer_start_cursor = 0u;
        std::uint64_t minimum_window_activations = 1u;
        std::uint32_t maximum_cycles_per_wave = 1u;
        std::uint32_t dynamic_imbalance_threshold_per_mille =
            moe_rebalance_policy::
                kDefaultDynamicImbalanceThresholdPerMille;
        std::uint32_t dynamic_minimum_improvement_per_mille =
            moe_rebalance_policy::
                kDefaultDynamicMinImprovementPerMille;
        std::uint32_t dynamic_maximum_cycles_per_layer =
            moe_rebalance_policy::kDefaultDynamicMaxSwapsPerLayer;
        /** Zero means @ref command_capacity, matching the device ABI. */
        std::uint32_t dynamic_maximum_commands_per_wave =
            moe_rebalance_policy::kDefaultDynamicMaxPlanEntriesPerWave;
        std::uint32_t command_capacity = 0u;
        /** Inference phase that triggered this wave (Prefill unlocks priming cap). */
        MoEOverlayDeviceDemandPhase demand_phase =
            MoEOverlayDeviceDemandPhase::Decode;
        /** Required for measured-economy differential certification. */
        std::optional<MoEOverlayDevicePlacementEconomyInput> economy;

        /** @return Whether geometry, storage extents, and epoch are complete. */
        [[nodiscard]] bool valid() const noexcept;
    };

    /** Auditable before/after objective and movement classification. */
    struct MoEOverlayDevicePlacementPolicyEvidence
    {
        std::uint64_t snapshot_observations = 0u;
        std::uint64_t priority_cost_before = 0u;
        std::uint64_t priority_cost_after = 0u;
        std::uint64_t same_priority_makespan_before = 0u;
        std::uint64_t same_priority_makespan_after = 0u;
        std::uint32_t accepted_cycles = 0u;
        std::uint32_t rejected_cycles = 0u;
        std::uint32_t promotions = 0u;
        std::uint32_t demotions = 0u;
        std::uint32_t same_priority_moves = 0u;
        std::uint32_t changed_layers = 0u;
        /** First layer examined by this policy wave. */
        std::uint32_t layer_scan_start = 0u;
        /** Cursor that the sole authority must retain for the next wave. */
        std::uint32_t layer_scan_next = 0u;
        std::uint64_t projected_service_gain_ns = 0u;
        std::uint64_t projected_transfer_and_repack_ns = 0u;
        std::uint64_t projected_inference_interference_ns = 0u;
        std::uint64_t projected_net_benefit_ns = 0u;
        /** Considered cycles trading one measured phase for aggregate gain. */
        std::uint32_t phase_tradeoff_candidates = 0u;
        /** Cycles rejected by the configured relative-improvement floor. */
        std::uint32_t improvement_floor_rejected_cycles = 0u;
        /** Cycles reaching the net-payoff equation but failing it. */
        std::uint32_t payoff_rejected_cycles = 0u;
        std::uint32_t residency_rejected_cycles = 0u;
        /** Authoritative economy flags (e.g. kEconomyFlagAsyncWallPricing). */
        std::uint32_t economy_flags = 0u;

        /** @return Whether the accepted plan improves the lexicographic objective. */
        [[nodiscard]] bool improves() const noexcept;
    };

    /** Canonical command batch and resulting owner map for one candidate epoch. */
    struct MoEOverlayDevicePlacementPolicyPlan
    {
        std::vector<MoEOverlayDeviceMovementCommand> commands;
        /** Layer-major/expert-major private target vertex after accepted cycles. */
        std::vector<std::int32_t> candidate_vertex;
        /** Post-wave packed 2-bit admission filter `[layer][(E+3)/4]`. */
        std::vector<std::uint8_t> next_admission_filter_state;
        /** Post-wave per-layer observed-wave counters `[layer]`. */
        std::vector<std::uint32_t> next_admission_wave_counters;
        MoEOverlayDevicePlacementPolicyEvidence evidence;

        /** @return Whether a non-empty capacity-preserving candidate was found. */
        [[nodiscard]] bool hasMovement() const noexcept
        {
            return !commands.empty() && evidence.accepted_cycles > 0u;
        }
    };

    /**
     * @brief Deterministic CPU specification for the device Dynamic planner.
     *
     * The planner first assigns the hottest experts to target quotas in
     * ascending priority order. Within one priority it greedily minimizes
     * current makespan while preserving every target's exact expert
     * cardinality. The resulting balanced directed move graph is decomposed
     * into complete cycles; only individually improving cycles enter a bounded
     * one-round wave. This makes a partially applied epoch impossible.
     */
    class MoEOverlayDevicePlacementPolicyReference final
    {
    public:
        /**
         * @brief Build one bounded two-axis Dynamic candidate.
         * @param input Authenticated snapshot, topology, epoch, and byte geometry.
         * @return Canonically sorted logical movement commands and evidence.
         * @throws std::invalid_argument for malformed geometry or ownership.
         * @throws std::overflow_error when the candidate epoch cannot advance.
         */
        [[nodiscard]] static MoEOverlayDevicePlacementPolicyPlan planDynamic(
            const MoEOverlayDevicePlacementPolicyInput &input);

        /**
         * @brief Advance CPU-oracle phase demand history identically to the GPU.
         *
         * Applies @ref moeOverlayUpdateDeviceDemandHistoryEwma per layer/expert
         * when the layer has positive priced observations, and returns the
         * priced-phase window delta vector suitable for @ref
         * MoEOverlayDevicePlacementPolicyInput::selected_demand.
         *
         * @param economy Mutable economy input whose `phase_expert_demand` is updated.
         * @param num_layers Exact layer count.
         * @param num_experts Exact expert count.
         * @param phase_window_deltas `[phase][layer][expert]` observed deltas.
         * @param active_source_bits Bitmask of economy-priced phases (default all 3).
         * @return `[layer][expert]` priced window observation deltas.
         */
        [[nodiscard]] static std::vector<std::uint64_t>
        advancePhaseDemandHistory(
            MoEOverlayDevicePlacementEconomyInput &economy,
            std::uint32_t num_layers,
            std::uint32_t num_experts,
            const std::vector<std::uint64_t> &phase_window_deltas,
            std::uint32_t active_source_bits =
                (1u << kMoEOverlayDeviceControllerDemandPhaseCount) - 1u);
    };
} // namespace llaminar2
