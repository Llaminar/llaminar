/**
 * @file MoEOverlayDynamicPolicyWorkspace.h
 * @brief Exact persistent scratch geometry for deterministic device policy.
 *
 * The immutable header and typed arrays share one admitted allocation. Only
 * the authority's serialized maintenance stream uses its mutable tail; decode,
 * prefill and terminal restoration reuse those bytes after their graph edges.
 * Shapes, offsets, generation and byte extent are captured identity. No field
 * count depends on a hardware ceiling or native shared-memory capacity.
 */
#pragma once
#include "DeviceMoERebalancePolicyShared.h"
#include "DeviceMoERuntimeABI.h"
#include "MoEOverlayExtent.h"
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_MOE_POLICY_HD __host__ __device__
#else
#define LLAMINAR_MOE_POLICY_HD
#endif

// One field catalog owns scalar type and logical extent for sizing and views.
// Per-layer fields are replicated across `shape.layers` contiguous slices so
// multi-block preparation runs every layer in parallel with zero cross-block
// contention while sequential wave reduction addresses `forLayer(layer)` directly.
#define LLAMINAR_MOE_POLICY_FIELDS(X) \
 X(shared_header, MoEOverlayDynamicAuthorPreparedHeader, GlobalScalar) \
 X(layer_summaries, MoEOverlayDynamicLayerPrepSummary, Layers) \
 X(participant_state_base, const std::uint64_t *, LayerParticipants) \
 X(expert_counts, std::uint64_t, LayerExperts) \
 X(phase_expert_counts, std::uint64_t, LayerPhaseExperts) \
 X(phase_target_load, std::uint64_t, LayerPhaseTargets) \
 X(target_load, std::uint64_t, LayerTargets) \
 X(service_cost, std::uint64_t, LayerTargetPhases) \
 X(migration_transfer_and_repack_ns, std::uint64_t, LayerTargetPairs) \
 X(migration_inference_interference_ns, std::uint64_t, LayerTargetPairs) \
 X(last_moved, std::uint64_t, LayerExperts) \
 X(minimum_residency_generations, std::uint64_t, LayerScalar) \
 X(payoff_horizon_tokens, std::uint64_t, LayerScalar) \
 X(minimum_net_benefit_ns, std::uint64_t, LayerScalar) \
 X(token_period_ns, std::uint64_t, LayerScalar) \
 X(extra_async_delay_ns, std::uint64_t, LayerScalar) \
 X(publish_fence_ns, std::uint64_t, LayerScalar) \
 X(current_owner, std::int32_t, LayerExperts) \
 X(desired_owner, std::int32_t, LayerExperts) \
 X(candidate_owner, std::int32_t, LayerExperts) \
 X(target_priority, std::int32_t, LayerTargets) \
 X(target_tier, std::int32_t, LayerTargets) \
 X(priorities, std::int32_t, LayerTargets) \
 X(ordered_experts, std::uint32_t, LayerExperts) \
 X(quotas, std::uint32_t, LayerTargets) \
 X(remaining, std::uint32_t, LayerTargets) \
 X(priority_targets, std::uint32_t, LayerTargets) \
 X(cycle, std::uint32_t, LayerTargets) \
 X(best_cycle, std::uint32_t, LayerTargets) \
 X(fallback_cycle, std::uint32_t, LayerTargets) \
 X(dfs_source, std::uint32_t, LayerTargets) \
 X(dfs_next_expert, std::uint32_t, LayerTargets) \
 X(window_delta_sat, std::uint32_t, LayerExperts) \
 X(excluded, std::uint8_t, LayerExperts) \
 X(enumerated, std::uint8_t, LayerExperts) \
 X(admission_eligible, std::uint8_t, LayerExperts) \
 X(visited, std::uint8_t, LayerTargets)

namespace llaminar2
{
    inline constexpr std::uint32_t kMoEOverlayDynamicAuthorMaxCachedTargets = 64u;
    inline constexpr std::uint32_t kMoEOverlayDynamicAuthorMaxCachedMembers = 64u;

    /** @brief Cached logical-target member slice populated once per wave by Kernel 0. */
    struct alignas(8) MoEOverlayDynamicAuthorCachedTarget
    {
        std::uint32_t first_member;
        std::uint32_t member_count;
        std::uint8_t is_cohort;
        std::uint8_t pad[7];
    };

    /**
     * @brief Single-block pre-validated wave header shared by all layer blocks.
     *
     * Populated once per `AuthorDynamicPolicy` wave in VRAM by
     * `authorDynamicPolicyPrepareHeaderKernel<<<1, 256>>>` so all `L` blocks of
     * `authorDynamicPolicyPrepareLayersKernel` read immutable topology/economy
     * metadata from GPU L2 instead of repeating ~260 serialized PCIe loads/block.
     * Must remain trivially default-constructible for GPU `__shared__` storage.
     */
    struct alignas(8) MoEOverlayDynamicAuthorPreparedHeader
    {
        std::uint64_t transaction;
        std::uint64_t base_epoch;
        std::uint64_t candidate_epoch;
        std::uint64_t minimum_observations;
        std::uint64_t minimum_residency_generations;
        std::uint64_t payoff_horizon_tokens;
        std::uint64_t minimum_net_benefit_ns;
        std::uint64_t token_period_ns;
        std::uint64_t extra_async_delay_ns;
        std::uint64_t publish_fence_ns;
        const std::uint64_t *demand_pub_base;
        std::uint32_t demand_publisher_participant_id;
        std::uint32_t participant_count;
        std::uint32_t target_count;
        std::uint32_t layer_count;
        std::uint32_t expert_count;
        std::uint32_t routed_experts_per_token;
        std::uint32_t command_capacity;
        std::uint32_t maximum_cycles;
        std::uint32_t imbalance_threshold_per_mille;
        std::uint32_t minimum_improvement_per_mille;
        std::uint32_t maximum_cycles_per_layer;
        std::uint32_t maximum_commands;
        std::uint32_t active_sources;
        std::uint32_t priority_count;
        std::uint32_t layer_scan_start;
        std::uint32_t economy_ready;
        std::uint32_t targets_cached;
        std::uint32_t historical_window_weight;
        std::uint32_t current_window_weight;
        std::uint32_t admission_min_hits;
        std::uint32_t admission_min_seen;
        std::uint32_t admission_decay_wave_period;
        std::uint32_t score_margin_permille;
        std::uint32_t has_multi_participant_tier;
        std::uint32_t ok;
        std::uint32_t pad0;
        MoEOverlayDynamicAuthorCachedTarget
            targets[kMoEOverlayDynamicAuthorMaxCachedTargets];
        std::uint32_t member_pids[kMoEOverlayDynamicAuthorMaxCachedMembers];
        std::uint32_t
            target_priority_rank[kMoEOverlayDynamicAuthorMaxCachedTargets];
        std::int32_t
            target_priority[kMoEOverlayDynamicAuthorMaxCachedTargets];
        std::int32_t
            target_tier[kMoEOverlayDynamicAuthorMaxCachedTargets];
        std::int32_t priorities[kMoEOverlayDynamicAuthorMaxCachedTargets];
    };

    /**
     * @brief Exact per-layer summary produced by parallel layer preparation.
     *
     * Status codes:
     *   0 = skipped (economy unavailable or observations < minimum_observations)
     *   1 = zero eligible cycles exist at command_count == 0 (counters exact when
     *       `command_count + max_checked_cycle_len <= maximum_commands`)
     *   2 = at least one eligible cycle exists (sequential wave reduction runs
     *       exact cycle selection from the pre-populated VRAM layer slice)
     *   3 = invalid participant ownership snapshot (fatal InvalidSnapshot)
     *   4 = invalid greedy quota assignment (fatal InvalidSnapshot)
     */
    struct alignas(8) MoEOverlayDynamicLayerPrepSummary
    {
        std::uint64_t observations = 0u;
        std::uint64_t priority_cost_before = 0u;
        std::uint64_t same_priority_makespan_before = 0u;
        std::uint64_t rejected_cycles = 0u;
        std::uint64_t residency_rejected_cycles = 0u;
        std::uint64_t phase_tradeoff_candidates = 0u;
        std::uint64_t improvement_floor_rejected_cycles = 0u;
        std::uint64_t payoff_rejected_cycles = 0u;
        std::uint32_t status = 0u;
        std::uint32_t max_checked_cycle_len = 0u;
        std::uint32_t working_load_saturated = 0u;
        std::uint32_t priority_count = 0u;
        /** Track 103 exact per-layer prefix menu for wave-wide MCKP selection. */
        moe_rebalance_policy::MultiLayerKnapsackMenu knapsack_menu{};
    };

    /** @brief Immutable physical-member, logical-target, expert, and layer extents; never aliases. */
    struct MoEOverlayDynamicPolicyShape
    {
        std::uint32_t participants = 0u;
        std::uint32_t targets = 0u;
        std::uint32_t tiers = 0u;
        std::uint32_t experts = 0u;
        std::uint32_t layers = 1u;
        /** @return Whether the source runtime can address all declared coordinates. */
        LLAMINAR_MOE_POLICY_HD constexpr bool valid() const noexcept
        {
            return participants && participants <= INT32_MAX && targets && targets <= participants && tiers && tiers <= targets &&
                experts && experts <= moe_runtime_abi::kMaxExperts && layers && layers <= INT32_MAX;
        }
        LLAMINAR_MOE_POLICY_HD constexpr bool operator==(const MoEOverlayDynamicPolicyShape &) const = default;
    };

    /** @brief Named independently typed arrays in the single admitted workspace. */
    enum class MoEOverlayDynamicPolicyField : std::uint32_t
    {
#define LLAMINAR_MOE_POLICY_ENUM(name, type, extent) name,
        LLAMINAR_MOE_POLICY_FIELDS(LLAMINAR_MOE_POLICY_ENUM)
#undef LLAMINAR_MOE_POLICY_ENUM
        Count,
    };

    /** @brief Immutable allocation header; mutable algorithm state lives only in its tail. */
    struct alignas(8) MoEOverlayDynamicPolicyWorkspaceHeader
    {
        static constexpr std::uint32_t kMagic = 0x57504f4du; // MOPW
        static constexpr std::uint32_t kVersion = 5u;
        static constexpr std::uint32_t kPhases = moe_runtime_abi::kHistogramSourceCount;
        static constexpr std::uint32_t kFields = static_cast<std::uint32_t>(MoEOverlayDynamicPolicyField::Count);
        std::uint32_t magic = kMagic;
        std::uint32_t version = kVersion;
        MoEOverlayDynamicPolicyShape shape;
        std::uint64_t bytes = 0u;
        std::uint64_t generation = 0u;
        std::uint64_t offsets[kFields] = {};

        /** @brief Logical field extents used by the shared catalog. */
        enum class Extent
        {
            GlobalScalar,
            Layers,
            LayerParticipants,
            LayerTargets,
            LayerExperts,
            LayerPhaseExperts,
            LayerPhaseTargets,
            LayerTargetPhases,
            LayerTargetPairs,
            LayerScalar,
        };

        /** @brief Resolve one per-layer stride (or 0 for global fields) without narrowing. */
        LLAMINAR_MOE_POLICY_HD static constexpr std::uint64_t strideFor(
            MoEOverlayDynamicPolicyShape shape, Extent extent) noexcept
        {
            switch (extent)
            {
            case Extent::GlobalScalar: return 0u;
            case Extent::Layers: return 0u;
            case Extent::LayerParticipants: return shape.participants;
            case Extent::LayerTargets: return shape.targets;
            case Extent::LayerExperts: return shape.experts;
            case Extent::LayerPhaseExperts: return std::uint64_t(kPhases) * shape.experts;
            case Extent::LayerPhaseTargets: return std::uint64_t(kPhases) * shape.targets;
            case Extent::LayerTargetPhases: return std::uint64_t(shape.targets) * kPhases;
            case Extent::LayerTargetPairs: return std::uint64_t(shape.targets) * shape.targets;
            case Extent::LayerScalar: return 1u;
            }
            return 0u;
        }

        /** @brief Resolve total logical element count across all admitted layers. */
        LLAMINAR_MOE_POLICY_HD static constexpr std::uint64_t countFor(
            MoEOverlayDynamicPolicyShape shape, Extent extent) noexcept
        {
            if (extent == Extent::GlobalScalar)
                return 1u;
            if (extent == Extent::Layers)
                return shape.layers;
            const std::uint64_t per_layer = strideFor(shape, extent);
            /* Both uint32_t factors fit in 64 bits unconditionally when per_layer <= UINT32_MAX,
             * avoiding software 64-bit division on GPU for every ordinary topology. */
            if (per_layer > 0xffffffffULL && shape.layers != 0u &&
                per_layer > UINT64_MAX / shape.layers)
            {
                return 0u;
            }
            return std::uint64_t(shape.layers) * per_layer;
        }

        /** @brief Resolve exact per-layer element stride (0 for global Layers field). */
        LLAMINAR_MOE_POLICY_HD static constexpr std::uint64_t layerStride(
            MoEOverlayDynamicPolicyShape shape, MoEOverlayDynamicPolicyField field) noexcept
        {
            switch (field)
            {
#define LLAMINAR_MOE_POLICY_STRIDE(name, type, extent) case MoEOverlayDynamicPolicyField::name: return strideFor(shape, Extent::extent);
                LLAMINAR_MOE_POLICY_FIELDS(LLAMINAR_MOE_POLICY_STRIDE)
#undef LLAMINAR_MOE_POLICY_STRIDE
            default: return 0u;
            }
        }

        /** @brief Resolve exact array cardinality from the single field catalog.
         * @param shape Original cardinalities. @param field Named typed array.
         * @return Element count, or zero for a foreign/overflowing field. */
        LLAMINAR_MOE_POLICY_HD static constexpr std::uint64_t count(
            MoEOverlayDynamicPolicyShape shape, MoEOverlayDynamicPolicyField field) noexcept
        {
            switch (field)
            {
#define LLAMINAR_MOE_POLICY_COUNT(name, type, extent) case MoEOverlayDynamicPolicyField::name: return countFor(shape, Extent::extent);
                LLAMINAR_MOE_POLICY_FIELDS(LLAMINAR_MOE_POLICY_COUNT)
#undef LLAMINAR_MOE_POLICY_COUNT
            default: return 0u;
            }
        }

        /** @brief Advance one checked typed field in canonical storage order.
         * @param cursor Current byte frontier. @param shape Admitted cardinalities.
         * @param field Next named field. @param offset Receives its aligned start.
         * @return False before an overflowing product, sum or foreign field. */
        LLAMINAR_MOE_POLICY_HD static constexpr bool append(
            std::uint64_t &cursor, MoEOverlayDynamicPolicyShape shape,
            MoEOverlayDynamicPolicyField field, std::uint64_t &offset) noexcept
        {
            std::uint64_t alignment = 0u, scalar_bytes = 0u;
            switch (field)
            {
#define LLAMINAR_MOE_POLICY_SIZE(name, type, extent) case MoEOverlayDynamicPolicyField::name: alignment = alignof(type); scalar_bytes = sizeof(type); break;
                LLAMINAR_MOE_POLICY_FIELDS(LLAMINAR_MOE_POLICY_SIZE)
#undef LLAMINAR_MOE_POLICY_SIZE
            default: return false;
            }
            if (cursor > UINT64_MAX - (alignment - 1u)) return false;
            offset = (cursor + alignment - 1u) & ~(alignment - 1u);
            const auto elements = count(shape, field);
            if (elements == 0u || elements > (UINT64_MAX - offset) / scalar_bytes) return false;
            cursor = offset + elements * scalar_bytes;
            return true;
        }

        /** @brief Compute the exact BOM including immutable layout header.
         * @param shape Original participant/tier/expert/layer counts.
         * @return Byte extent, or zero for invalid/overflowing geometry. */
        LLAMINAR_MOE_POLICY_HD static constexpr std::uint64_t bytesFor(MoEOverlayDynamicPolicyShape shape) noexcept
        {
            if (!shape.valid()) return 0u;
            std::uint64_t cursor = sizeof(MoEOverlayDynamicPolicyWorkspaceHeader), offset = 0u;
            for (std::uint32_t field = 0u; field < kFields; ++field)
                if (!append(cursor, shape, static_cast<MoEOverlayDynamicPolicyField>(field), offset)) return 0u;
            return cursor;
        }

        /** @brief Create the sole immutable setup header for an admitted allocation.
         * @param shape Original cardinalities. @param generation Positive model-lifetime identity.
         * @return Complete exact layout. @throws std::invalid_argument For invalid/overflowing geometry. */
        static MoEOverlayDynamicPolicyWorkspaceHeader checked(MoEOverlayDynamicPolicyShape shape,
            std::uint64_t generation)
        {
            MoEOverlayDynamicPolicyWorkspaceHeader result;
            result.shape = shape;
            result.bytes = bytesFor(shape);
            result.generation = generation;
            if (!result.bytes || !generation) throw std::invalid_argument("Dynamic policy workspace has invalid or overflowing admitted geometry");
            std::uint64_t cursor = sizeof(result);
            for (std::uint32_t field = 0u; field < kFields; ++field)
                if (!append(cursor, shape, static_cast<MoEOverlayDynamicPolicyField>(field), result.offsets[field]))
                    throw std::invalid_argument("Dynamic policy workspace field extent overflows");
            return result;
        }

        /** @brief Authenticate every header field before exposing any mutable array.
         * @param expected_shape Captured immutable geometry. @param expected_bytes Admitted bytes.
         * @param expected_generation Captured model-lifetime workspace identity.
         * @return True only for the exact canonical layout and generation. */
        LLAMINAR_MOE_POLICY_HD bool validFor(MoEOverlayDynamicPolicyShape expected_shape,
            std::uint64_t expected_bytes, std::uint64_t expected_generation) const noexcept
        {
            if (magic != kMagic || version != kVersion || !shape.valid() ||
                !(shape == expected_shape) || !generation || generation != expected_generation || bytes != expected_bytes)
                return false;
            std::uint64_t cursor = sizeof(*this), offset = 0u;
            for (std::uint32_t field = 0u; field < kFields; ++field)
                if (!append(cursor, shape, static_cast<MoEOverlayDynamicPolicyField>(field), offset) || offsets[field] != offset)
                    return false;
            return cursor == bytes;
        }
    };

    /** @brief Captured exact allocation identity; host validation never reads its device pointer. */
    struct MoEOverlayDynamicPolicyWorkspaceBinding
    {
        void *data = nullptr;
        std::uint64_t bytes = 0u;
        std::uint64_t generation = 0u;
        MoEOverlayDynamicPolicyShape shape;
        /** @return Whether immutable pointer/geometry/generation form one complete binding. */
        LLAMINAR_MOE_POLICY_HD bool valid() const noexcept
        {
            return data && generation && bytes && bytes == MoEOverlayDynamicPolicyWorkspaceHeader::bytesFor(shape);
        }
        /** @return Capture equality of every pointer and policy-layout scalar. */
        bool operator==(const MoEOverlayDynamicPolicyWorkspaceBinding &) const = default;
    };

    /** @brief Zero-storage row-major view retaining the original matrix arithmetic order. */
    template <typename T> struct MoEOverlayDynamicPolicyRows
    {
        T *data;
        std::uint32_t columns;
        /** @param row Original first-axis index. @return Exact contiguous row. */
        LLAMINAR_MOE_POLICY_HD T *operator[](std::uint32_t row) const noexcept
        { return data + std::uint64_t(row) * columns; }
    };

    /** @brief Borrowed typed views into the original persistent scratch, never a second owner. */
    class MoEOverlayDynamicPolicyWorkspaceView
    {
    public:
        /** @param binding Exact captured storage identity; validate before accessing arrays. */
        LLAMINAR_MOE_POLICY_HD explicit MoEOverlayDynamicPolicyWorkspaceView(
            MoEOverlayDynamicPolicyWorkspaceBinding binding,
            std::uint32_t active_layer = 0u) noexcept
            : binding_(binding), active_layer_(active_layer) {}
        /** @return Borrowed view focused on one disjoint layer slice `layer < shape.layers`. */
        LLAMINAR_MOE_POLICY_HD MoEOverlayDynamicPolicyWorkspaceView forLayer(std::uint32_t layer) const noexcept
        { return MoEOverlayDynamicPolicyWorkspaceView(binding_, layer); }
        /** @brief Authenticate device-owned immutable header against captured geometry.
         * @param shape Runtime controller geometry. @return False before any scratch write on mismatch. */
        LLAMINAR_MOE_POLICY_HD bool validFor(MoEOverlayDynamicPolicyShape shape) const noexcept
        {
            return binding_.valid() && binding_.shape == shape &&
                header()->validFor(shape, binding_.bytes, binding_.generation);
        }
#define LLAMINAR_MOE_POLICY_ACCESS(name, type, extent) \
        /** @return Exact typed array from the authenticated original workspace (sliced to active_layer_ for per-layer fields). */ \
        LLAMINAR_MOE_POLICY_HD type *name() const noexcept { return array<type>(MoEOverlayDynamicPolicyField::name); }
        LLAMINAR_MOE_POLICY_FIELDS(LLAMINAR_MOE_POLICY_ACCESS)
#undef LLAMINAR_MOE_POLICY_ACCESS
        /** @return Exact immutable allocation header; no mutable execution state is mirrored. */
        LLAMINAR_MOE_POLICY_HD const MoEOverlayDynamicPolicyWorkspaceHeader *header() const noexcept
        { return static_cast<const MoEOverlayDynamicPolicyWorkspaceHeader *>(binding_.data); }
        /** @brief Resolve one typed mutable field after validFor established its layout.
         * @tparam T Catalog scalar type. @param field Original named array.
         * @return Contained alias, or null for a malformed range. */
        template <typename T>
        LLAMINAR_MOE_POLICY_HD T *array(MoEOverlayDynamicPolicyField field) const noexcept
        {
            const std::uint64_t total = MoEOverlayDynamicPolicyWorkspaceHeader::count(binding_.shape, field);
            T *const base = moeOverlayExtentArray<T>(binding_.data, binding_.bytes,
                header()->offsets[static_cast<std::uint32_t>(field)], total);
            if (!base) return nullptr;
            const std::uint64_t stride = MoEOverlayDynamicPolicyWorkspaceHeader::layerStride(binding_.shape, field);
            if (stride == 0u) return base;
            if (active_layer_ >= binding_.shape.layers) return nullptr;
            return base + std::uint64_t(active_layer_) * stride;
        }
        /**
         * @brief Fast direct slice pointer for already-authenticated views.
         *
         * Callers must establish `validFor()` and `active_layer_ < shape.layers`
         * once before calling this accessor so hot loops avoid repeating extent
         * checks and header loads.
         */
        template <typename T>
        LLAMINAR_MOE_POLICY_HD T *fastArray(MoEOverlayDynamicPolicyField field) const noexcept
        {
            const std::uint64_t offset = header()->offsets[static_cast<std::uint32_t>(field)];
            auto *const base = reinterpret_cast<T *>(static_cast<std::byte *>(binding_.data) + offset);
            const std::uint64_t stride = MoEOverlayDynamicPolicyWorkspaceHeader::layerStride(binding_.shape, field);
            return stride == 0u ? base : base + std::uint64_t(active_layer_) * stride;
        }
        /** @return Phase-major expert rows with the exact admitted expert stride. */
        LLAMINAR_MOE_POLICY_HD MoEOverlayDynamicPolicyRows<std::uint64_t> phaseExpertRows() const noexcept
        { return {phase_expert_counts(), binding_.shape.experts}; }
        /** @return Phase-major logical-target rows, without fixed participant padding. */
        LLAMINAR_MOE_POLICY_HD MoEOverlayDynamicPolicyRows<std::uint64_t> phaseTargetRows() const noexcept
        { return {phase_target_load(), binding_.shape.targets}; }
        /** @return Target-major measured-phase rows. */
        LLAMINAR_MOE_POLICY_HD MoEOverlayDynamicPolicyRows<std::uint64_t> serviceRows() const noexcept
        { return {service_cost(), MoEOverlayDynamicPolicyWorkspaceHeader::kPhases}; }
        /** @return Directed source/destination rows in immutable logical-target order. */
        LLAMINAR_MOE_POLICY_HD MoEOverlayDynamicPolicyRows<std::uint64_t> transferRows() const noexcept
        { return {migration_transfer_and_repack_ns(), binding_.shape.targets}; }
        /** @return Directed interference rows in the same exact order. */
        LLAMINAR_MOE_POLICY_HD MoEOverlayDynamicPolicyRows<std::uint64_t> interferenceRows() const noexcept
        { return {migration_inference_interference_ns(), binding_.shape.targets}; }
    private:
        MoEOverlayDynamicPolicyWorkspaceBinding binding_;
        std::uint32_t active_layer_ = 0u;
    };
    static_assert(sizeof(void *) == sizeof(std::uint64_t));
    static_assert(std::is_trivially_copyable_v<MoEOverlayDynamicPolicyWorkspaceBinding>);
    static_assert(std::is_trivially_copyable_v<MoEOverlayDynamicLayerPrepSummary>);
    static_assert(std::is_trivially_copyable_v<MoEOverlayDynamicAuthorPreparedHeader>);
}
#undef LLAMINAR_MOE_POLICY_FIELDS
#undef LLAMINAR_MOE_POLICY_HD
