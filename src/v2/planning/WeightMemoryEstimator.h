/**
 * @file WeightMemoryEstimator.h
 * @brief Typed weight-residency and prepared-representation BOM inputs.
 *
 * WeightShardGeometry supplies the logical participant shape. This estimator
 * applies the canonical format/representation contracts and contributes counts
 * only; PhysicalMemoryAuthority remains the sole admission and allocation ledger.
 */
#pragma once
#include "memory/CPUStorageRoot.h"
#include "backends/DeviceId.h"
#include "planning/ObservedCUDAArchitecture.h"
#include "config/TensorParallelConfig.h"
#include "config/GDNProjectionArithmeticPolicy.h"
#include "config/MoERouterArithmeticPolicy.h"
#include "config/DeepSeekV4RoutedPrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4SharedArithmetic.h"
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <stdexcept>
#include <vector>

namespace llaminar2
{

    struct ModelMemoryProfile;
    class PreparedWeightPhysicalUses;
    enum class PreparedWeightUseIntent;
    class MoEExpertProjectionOwnership;
    class PlanningTensorIndex;
    /** @brief Complete source/arithmetic inputs consumed by canonical weight quoting. */
    struct PlanningWeightSourcePolicy {
        std::shared_ptr<const PlanningTensorIndex> source_tensor_index;
        GDNProjectionArithmetic gdn_projection_arithmetic;
        MoERouterArithmetic moe_router_arithmetic;
        deepseek4::CountedRoutedArithmetic deepseek_v4_family = deepseek4::kDefaultCountedRoutedArithmetic;
        std::optional<ObservedCUDAArchitecture> observed_cuda;
        /** @return The same shared encoding for physical weight storage and cold staging. */
        deepseek4::SharedArithmetic sharedArithmetic(DeviceId device, const ModelMemoryProfile &profile) const;
        /** @return Whether the loader adds the FP8 planes that only the decode dataflow reads. An observation without the number of SMs counts as yes. */
        bool loadsDecodePlanes(DeviceId device, const ModelMemoryProfile &profile) const;
        /** @return Current original arithmetic selectors, captured once per quote boundary. */
        static PlanningWeightSourcePolicy current();
        bool operator==(const PlanningWeightSourcePolicy &) const = default;
    };

    /**
     * @brief Global weight uses retained beside a participant's layer interval.
     *
     * A layer range alone cannot describe a pipeline endpoint or an MTP-only
     * replica. These are physical weight uses, not execution authority: a
     * terminal MTP stage also needs a token lookup table and therefore uses
     * EmbeddingAndTerminal without becoming the main model's entry stage.
     * Shared global constants remain resident except in LayersOnly, which is
     * the exact predictor-layer contribution used by a separately admitted set.
     */
    enum class WeightComponentScope
    {
        EmbeddingAndTerminal,
        Embedding,
        Terminal,
        Intermediate,
        LayersOnly,
    };

    /**
     * @brief Query the canonical global component scope shared by weight and workspace BOMs.
     * @param scope Exact graph-owned global source uses, independent of retained verifier rows.
     * @return Whether this component set owns an embedding lookup representation.
     * @throws std::invalid_argument For an invalid scope.
     */
    [[nodiscard]] inline bool weightScopeOwnsEmbedding(WeightComponentScope scope)
    {
        switch (scope)
        {
        case WeightComponentScope::EmbeddingAndTerminal:
        case WeightComponentScope::Embedding: return true;
        case WeightComponentScope::Terminal:
        case WeightComponentScope::Intermediate:
        case WeightComponentScope::LayersOnly: return false;
        }
        throw std::invalid_argument("Weight component scope is invalid");
    }

    /**
     * @brief Query whether the declared component set owns terminal model operands.
     * @param scope Exact graph-owned global source uses, shared with weight materialization.
     * @return Whether the terminal transformation and vocabulary projection execute locally.
     * @throws std::invalid_argument For an invalid scope.
     */
    [[nodiscard]] inline bool weightScopeOwnsTerminal(WeightComponentScope scope)
    {
        switch (scope)
        {
        case WeightComponentScope::EmbeddingAndTerminal:
        case WeightComponentScope::Terminal: return true;
        case WeightComponentScope::Embedding:
        case WeightComponentScope::Intermediate:
        case WeightComponentScope::LayersOnly: return false;
        }
        throw std::invalid_argument("Weight component scope is invalid");
    }

    /**
     * @brief Typed device-residency contract used by preflight weight sizing.
     *
     * A conventional graph owns every tensor selected by its PP/TP interval.
     * An ExpertOverlay graph instead owns either the dense/shared model plus a
     * precise subset of routed experts (the continuation participant), or only
     * a precise routed-expert subset (an auxiliary participant).  Encoding that
     * distinction here keeps memory admission aligned with the immutable
     * expert owner map instead of applying an after-the-fact byte discount.
     * An explicit projection contract further resolves those owner counts into
     * movable gate/up residents and fixed down-output shards. It does not alter
     * owner counts or establish a second live placement map.
     */
    class DeviceWeightResidency
    {
    public:
        /** @brief Kind of model-weight authority held by one device. */
        enum class Kind
        {
            FullModel,
            ContinuationWithSelectedRoutedExperts,
            SelectedRoutedExpertsOnly,
        };

        /** @brief Construct the ordinary full-model residency contract. */
        DeviceWeightResidency() = default;

        /**
         * @brief Construct continuation residency with exact routed counts.
         * @param model_expert_count Number of routed experts in every layer.
         * @param selected_by_layer Number resident on this device per layer.
         * @throws std::invalid_argument when counts cannot describe a subset.
         */
        static DeviceWeightResidency continuationWithSelectedRoutedExperts(
            int model_expert_count,
            std::vector<int> selected_by_layer);

        /**
         * @brief Construct expert-only residency with exact routed counts.
         * @param model_expert_count Number of routed experts in every layer.
         * @param selected_by_layer Number resident on this device per layer.
         * @throws std::invalid_argument when counts cannot describe a subset.
         */
        static DeviceWeightResidency selectedRoutedExpertsOnly(
            int model_expert_count,
            std::vector<int> selected_by_layer);

        /**
         * @brief Bind the same immutable projection contract used by weight preparation.
         * @param ownership Exact source/domain geometry, not a byte discount.
         * @return A selected-residency value whose counts name gate/up owners.
         * @throws std::invalid_argument for full-model or mismatched expert inventory.
         *
         * This describes BOM inputs only; it neither grants capacity nor enables
         * a serving mode. Fixed down slices remain resident even at zero owners.
         */
        [[nodiscard]] DeviceWeightResidency withProjectionOwnership(
            const MoEExpertProjectionOwnership &ownership) const;

        /** @return Explicit projection geometry, or null for ordinary whole experts. */
        [[nodiscard]] const MoEExpertProjectionOwnership *projectionOwnership() const noexcept
        { return projection_ownership_.get(); }

        /** @return Residency kind. */
        [[nodiscard]] Kind kind() const noexcept { return kind_; }
        /** @return Whether non-routed dense/shared/global weights are resident. */
        [[nodiscard]] bool includesNonRoutedWeights() const noexcept;
        /** @return Whether routed tensors are filtered through an owner map. */
        [[nodiscard]] bool selectsRoutedExperts() const noexcept;
        /** @return Model-wide routed expert count used as the slice denominator. */
        [[nodiscard]] int modelExpertCount() const noexcept { return model_expert_count_; }
        /**
         * @brief Return the selected owner count for one model layer.
         *
         * With projection ownership attached, this counts gate/up owners, not
         * fixed down slices. Per-projection sizing must use WeightShardGeometry.
         * @throws std::out_of_range when the owner map omits the layer.
         */
        [[nodiscard]] int selectedRoutedExpertsForLayer(int layer) const;
        /** @return Number of layer entries carried by the immutable owner map. */
        [[nodiscard]] size_t layerCount() const noexcept { return selected_by_layer_.size(); }

    private:
        /** @brief Validate and retain a complete immutable expert-residency selection. */
        DeviceWeightResidency(
            Kind kind,
            int model_expert_count,
            std::vector<int> selected_by_layer);

        Kind kind_ = Kind::FullModel;
        int model_expert_count_ = 0;
        std::vector<int> selected_by_layer_;
        std::shared_ptr<const MoEExpertProjectionOwnership> projection_ownership_;
    };

    /** @brief Immutable-at-publication byte totals, never a live allocation ledger. */
    struct WeightEstimate
    {
        size_t native_bytes = 0; // As stored in GGUF
        size_t device_bytes = 0; // After device-specific packing/repacking
        /** Prepared embedding bytes owned by this exact TP view. */
        size_t prepared_embedding_bytes = 0;
        /** LM-head bytes owned by this exact TP view, tied or explicit. */
        size_t lm_head_bytes = 0;
        /** Subset of @ref lm_head_bytes synthesized from a tied embedding. */
        size_t tied_lm_head_bytes = 0;
    };

    /** @brief Metadata-only native/prepared weight sizing for the canonical BOM. */
    class WeightMemoryEstimator
    {
    public:
        /**
         * @brief Estimate prepared weight memory for one physical participant.
         *
         * Tensor-parallel policy is resolved from the model's registered
         * `WeightShardingConfig`; this estimator deliberately owns no tensor-
         * name classifier. Rank-local TP callers pass the exact assignment
         * used by weight loading so GQA replication and uneven ranges are
         * priced from the same typed authority. Uniform cross-rank TP may omit
         * it after topology validation has proved an equal split.
         *
         * @param profile Parsed model geometry and complete tensor inventory.
         * @param device Physical participant receiving the prepared weights.
         * @param shard_index Zero-based participant index in the TP group.
         * @param total_shards Number of participants in the TP group.
         * @param first_layer First included pipeline layer.
         * @param last_layer Last included pipeline layer, or -1 for all.
         * @param residency Exact full/continuation/expert-only residency view.
         * @param tensor_parallel_assignment Exact rank-local TP assignment when
         *        the production topology has one.
         * @param components Global lookup/projection uses actually materialized
         *        by this participant; independent of source aliases and layers.
         * @param native_source_placement Original CPU loader/participant allocation policy; metadata-only calls explicitly default local.
         * @return Native-source and prepared-device byte inventory.
         */
        static WeightEstimate estimate(
            const ModelMemoryProfile &profile,
            DeviceId device,
            int shard_index = 0,
            int total_shards = 1,
            int first_layer = 0,
            int last_layer = -1, // -1 = all layers
            const DeviceWeightResidency &residency = {},
            const std::optional<DeviceShardingAssignment>
                &tensor_parallel_assignment = std::nullopt,
            WeightComponentScope components = WeightComponentScope::EmbeddingAndTerminal,
            CPUStoragePlacement native_source_placement = CPUStoragePlacement::local(),
            PlanningWeightSourcePolicy source_policy = PlanningWeightSourcePolicy::current()
        );

        /**
         * @brief Price creators while retaining exact typed aliases in one model/device scope.
         * @param uses Original-profile/device-bound logical-to-physical compiler.
         * @param intent Primary creator publication or subsequent alias-or-create use.
         * @param profile Same immutable original model inventory bound to uses.
         * @param device Same exact participant bound to uses.
         * @param shard_index This use's local TP coordinate.
         * @param total_shards This use's TP degree (one for a full replica).
         * @param first_layer First included layer.
         * @param last_layer Last included layer, or -1 for all.
         * @param residency Actual full/continuation/expert-only residency.
         * @param tensor_parallel_assignment Actual local TP assignment when present.
         * @param components Exact global component uses.
         * @param native_source_placement Same original CPU placement used by the actual final root allocator.
         * @param source_policy Original immutable source index and both explicit arithmetic selectors.
         * @return Canonical byte inventory of required creators; aliases add no physical bytes.
         */
        static WeightEstimate estimatePhysical(PreparedWeightPhysicalUses &uses, PreparedWeightUseIntent intent,
            const ModelMemoryProfile &profile, DeviceId device, int shard_index, int total_shards,
            int first_layer, int last_layer, const DeviceWeightResidency &residency,
            const std::optional<DeviceShardingAssignment> &tensor_parallel_assignment,
            WeightComponentScope components, CPUStoragePlacement native_source_placement = CPUStoragePlacement::local(),
            PlanningWeightSourcePolicy source_policy = PlanningWeightSourcePolicy::current());

        /// Bytes per weight element for native (GGUF on-disk) format.
        static float getNativeBytesPerWeight(const std::string &quant_type);

        /// Bytes per weight element after CUDA/ROCm repacking (Q8_0 → int8 packed).
        static float getCUDAPackedBytesPerWeight(size_t K);

        /// Bytes per weight element after GPU packing for the tensor's native quantization format.
        static float getGPUPackedBytesPerWeight(const std::string &quant_type, size_t K);

        /// Bytes per weight element after CPU VNNI packing.
        static float getCPUPackedBytesPerWeight(const std::string &quant_type);

    private:
        /** @brief One canonical pricing body shared by logical and physical-use entrypoints. */
        static WeightEstimate estimateImpl(const ModelMemoryProfile &profile, DeviceId device,
            int shard_index, int total_shards, int first_layer, int last_layer,
            const DeviceWeightResidency &residency,
            const std::optional<DeviceShardingAssignment> &tensor_parallel_assignment,
            WeightComponentScope components, PreparedWeightPhysicalUses *uses, PreparedWeightUseIntent intent,
            CPUStoragePlacement native_source_placement,const PlanningWeightSourcePolicy &source_policy);

    };

} // namespace llaminar2
