/**
 * @file WeightIdentity.h
 * @brief Typed identity, derivation, residency, and lifecycle metadata for model weights.
 *
 * Weight roles describe semantic use rather than merely matching tensor names or
 * ranks. Preparation and graph construction use these roles to choose packed
 * GEMM representations, immutable scalar/vector storage, expert residency, and
 * release policy without relying on ambiguous shape heuristics.
 */

#pragma once

#include "../backends/DeviceId.h"
#include "../tensors/CoherenceState.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include <tuple>

namespace llaminar2
{
    struct ModelContextId
    {
        uint64_t value = 0;

        bool operator==(const ModelContextId &other) const { return value == other.value; }
    };

    enum class WeightRole
    {
        Embedding,
        LMHead,
        OutputNorm,
        AttentionQ,
        AttentionK,
        AttentionV,
        AttentionWO,
        FusedQKV,
        GDNProjection,
        /** Alpha/beta projections feeding GDN recurrence and input gating. */
        GDNAlphaBetaProjection,
        GDNSsmParam,
        FFNGate,
        FFNUp,
        FFNDown,
        MoERouter,
        MoEExpertGate,
        MoEExpertUp,
        MoEExpertDown,
        SharedExpertGate,
        /** Input-dependent sigmoid gate vector; immutable FP32, never a GEMM weight. */
        SharedExpertInputGate,
        SharedExpertUp,
        SharedExpertDown,
        Norm,
        Bias,
        Other,
        /** Immutable native rows owned by a lookup store, never an ordinary embedding/GEMM. */
        ImmutableRowTable,
        /** HC read/write/final-mixer low-rank projections at trunk/compute widths. */
        HyperConnectionProjection,
        /** Converter-authenticated final FP32 branch-normalization gains. */
        HyperConnectionNorm,
        /** Sparse indexer Q/K projections, distinct from core attention Q/K. */
        SparseIndexerProjection,
        /** Sparse indexer final FP32 normalization gains. */
        SparseIndexerNorm,
        /** PLE key/value projections after the immutable live-row gather. */
        PerLayerEmbeddingProjection,
        /** PLE key/query/convolution final FP32 normalization gains. */
        PerLayerEmbeddingNorm,
        /** Immutable FP32 dilated depthwise convolution taps. */
        PerLayerEmbeddingConvolution,
        /** Predictor embedding/hidden mixing projection. */
        PredictorProjection,
        /** DeepSeek-V4 immutable FP32 operator tensors (compressor APE, sinks, HC base/scale, routing bias). */
        DeepSeekV4Operator,
        /** DeepSeek-V4 INT32 token-id -> expert hash-routing table; never a GEMM weight. */
        DeepSeekV4HashTable,
        /** DeepSeek-V4 grouped output LoRA (attn_output_a) read in native block format by its own kernel. */
        DeepSeekV4NativeProjection,
    };

    /**
     * @brief DeepSeek-V4 operands that DeepSeek-V4 kernels read in their native GGUF
     *        layout (exact integer tables, grouped projections). They are uploaded
     *        unchanged and never enter prepared-GEMM packing.
     */
    inline bool isDeepSeekV4NativeOperandRole(WeightRole role) noexcept
    {
        return role == WeightRole::DeepSeekV4HashTable || role == WeightRole::DeepSeekV4NativeProjection;
    }

    /**
     * @brief Identify the original HC-up source roles shared by planning and observation.
     * @param role Source-owned semantic role, independent of tensor geometry.
     * @param name Original canonical GGUF tensor name, including any block prefix.
     * @return True only for the existing block/terminal/predictor HC-up names.
     * @note This is a source-role predicate, never a precision or serving selector.
     */
    inline bool isHyperConnectionUpProjection(WeightRole role, std::string_view name) noexcept
    {
        return role == WeightRole::HyperConnectionProjection &&
            (name == "output_hc_up.weight" || name.ends_with(".hc_attn_up.weight") ||
             name.ends_with(".hc_ffn_up.weight") || name.ends_with(".nextn.hc_head_up.weight"));
    }

    /**
     * @brief Identify the 4-row HC write-injection projection roles.
     * @param role Source-owned semantic role, independent of tensor geometry.
     * @param name Original canonical GGUF tensor name, including any block prefix.
     * @return True only for block attention/FFN HC injection weights.
     */
    inline constexpr bool isHyperConnectionInjectionProjection(WeightRole role, std::string_view name) noexcept
    {
        return role == WeightRole::HyperConnectionProjection &&
            (name.ends_with(".hc_attn_inject.weight") || name.ends_with(".hc_ffn_inject.weight"));
    }

    /** @brief Whether a Qwen4 immutable scalar/operator weight must materialize as FP32. */
    inline constexpr bool isImmutableFP32WeightRole(WeightRole role) noexcept
    {
        return role == WeightRole::HyperConnectionNorm ||
               role == WeightRole::DeepSeekV4Operator ||
               role == WeightRole::SparseIndexerNorm ||
               role == WeightRole::PerLayerEmbeddingNorm ||
               role == WeightRole::PerLayerEmbeddingConvolution;
    }

    /** @brief Whether a Qwen4 projection has an explicit prepared-GEMM owner. */
    inline bool isFlashNextProjectionRole(WeightRole role) noexcept
    {
        return role == WeightRole::HyperConnectionProjection ||
               role == WeightRole::SparseIndexerProjection ||
               role == WeightRole::PerLayerEmbeddingProjection ||
               role == WeightRole::PredictorProjection;
    }

    inline bool isRoutedExpertRole(WeightRole role)
    {
        return role == WeightRole::MoEExpertGate ||
               role == WeightRole::MoEExpertUp ||
               role == WeightRole::MoEExpertDown;
    }

    inline bool isSharedExpertRole(WeightRole role)
    {
        return role == WeightRole::SharedExpertGate ||
               role == WeightRole::SharedExpertInputGate ||
               role == WeightRole::SharedExpertUp ||
               role == WeightRole::SharedExpertDown;
    }

    enum class WeightDerivationKind
    {
        Source,
        RowSlice,
        ColumnSlice,
        ExpertSlice,
        DeviceClone,
        TiedAlias,
        FusedSubblockConcat,
        DecodeShard,
        RebalancedExpertReplica,
    };

    enum class WeightHostPolicy
    {
        RequiredForCPUExecution,
        RequiredUntilGraphMaterialized,
        RequiredUntilPreparedOrTransferred,
        ReleasableAfterPreparation,
        Released,
    };

    enum class WeightResidencyCategory
    {
        Unspecified,
        RootNonExpert,
        SharedExpert,
        AcceleratorRoutedExpert,
        CpuFallbackExpert,
        WorkerFallbackExpert,
    };

    struct WeightIdentity
    {
        ModelContextId model_id;
        uint64_t logical_id = 0;
        uint64_t instance_id = 0;
        std::string canonical_name;
        WeightRole role = WeightRole::Other;
        WeightDerivationKind derivation = WeightDerivationKind::Source;
        std::optional<uint64_t> source_instance_id;
        int layer = -1;
        int expert = -1;
        int pp_stage = -1;
        int tp_domain = -1;
        int tp_rank_or_device_index = 0;
        WeightResidencyCategory residency_category = WeightResidencyCategory::Unspecified;
        std::string overlay_domain;
        int overlay_participant_index = -1;
        int overlay_participant_world_rank = -1;

        /**
         * @brief Compare every immutable source/placement fact, not merely logical object identity.
         * @param other Original retained Store/plan record required by a publication boundary.
         * @return True only when model, instance, semantic source and exact participant scope agree.
         */
        bool sameSourceDefinition(const WeightIdentity &other) const
        {
            return std::tie(model_id.value,logical_id,instance_id,canonical_name,role,derivation,source_instance_id,
                layer,expert,pp_stage,tp_domain,tp_rank_or_device_index,residency_category,overlay_domain,
                overlay_participant_index,overlay_participant_world_rank) ==
                std::tie(other.model_id.value,other.logical_id,other.instance_id,other.canonical_name,other.role,
                other.derivation,other.source_instance_id,other.layer,other.expert,other.pp_stage,other.tp_domain,
                other.tp_rank_or_device_index,other.residency_category,other.overlay_domain,
                other.overlay_participant_index,other.overlay_participant_world_rank);
        }

        bool operator==(const WeightIdentity &other) const
        {
            return model_id == other.model_id && instance_id == other.instance_id;
        }
    };

    struct WeightSliceSpec
    {
        size_t source_rows = 0;
        size_t source_cols = 0;
        size_t row_start = 0;
        size_t row_count = 0;
        size_t col_start = 0;
        size_t col_count = 0;
        size_t expert_start = 0;
        size_t expert_count = 0;
        /**
         * Explicit global expert IDs in packed tensor order.
         *
         * Empty means the legacy contiguous interval described by
         * expert_start/expert_count. A non-empty vector is authoritative and
         * permits immutable non-contiguous static ownership without losing the
         * mapping between packed tensor slots and logical router IDs.
         */
        std::vector<int> expert_ids;
        bool inner_is_presliced = false;
        /** @return Exact original geometry/selection equality, including sparse expert order. */
        bool operator==(const WeightSliceSpec &) const = default;
    };

    struct WeightResidency
    {
        DeviceId home_device = DeviceId::cpu();
        std::optional<DeviceId> resident_device;
        TensorCoherenceState coherence = TensorCoherenceState::HOST_ONLY;
        WeightHostPolicy host_policy = WeightHostPolicy::RequiredUntilGraphMaterialized;
        bool raw_host_data_available = true;
        bool raw_device_data_valid = false;
    };

    // =========================================================================
    // Phase 9: Model-level weight lifecycle state machine
    // =========================================================================

    /**
     * @brief Global lifecycle state for all model weights within a context
     *
     * Represents the progression of model weights from loading through to
     * frozen execution state. Transitions are one-directional (monotonically
     * increasing). The state applies to the model context as a whole, not to
     * individual weights (individual per-weight readiness uses WeightPrepState).
     *
     * State transitions:
     *   Planned → SourceLoaded → DerivedMaterialized → DevicePrepared
     *            → GraphMaterialized → Frozen → HostReleased
     *
     * Each state implies all previous states are complete. For example,
     * DevicePrepared means all sources are loaded and all derived tensors
     * (slices, clones, TP shards) are materialized.
     */
    enum class WeightLifecycleState
    {
        /// Weights planned but not yet loaded from source (GGUF)
        Planned = 0,

        /// All source tensors loaded from model file into host memory
        SourceLoaded,

        /// All derived tensors (TP slices, PP layers, expert views, clones) materialized
        DerivedMaterialized,

        /// All GEMM/embedding weights prepared for their target devices
        /// (CPU packed, CUDA/ROCm uploaded, prepared handles created)
        DevicePrepared,

        /// Graph construction complete — all weight bindings resolved and stages
        /// hold frozen references to prepared weights
        GraphMaterialized,

        /// Weight state is frozen — no further mutations, graph replay is safe.
        /// Host data may still be present for CPU execution or future host access.
        Frozen,

        /// Host raw data released — only prepared device state remains.
        /// Cannot create new prepared handles or access raw weight data after this point.
        HostReleased,
    };

    /**
     * @brief Completion gates for weight lifecycle transitions (Phase 9)
     *
     * Each gate is a boolean flag set exactly once when the corresponding
     * lifecycle phase completes. Gates are monotonic — once set, never cleared.
     * They provide deterministic ordering for host release and freeze semantics,
     * replacing ad hoc timing comments and convention-based ordering.
     */
    struct WeightLifecycleGates
    {
        /// All source tensors loaded from GGUF file
        bool materialization_complete = false;

        /// All device-specific preparation done (GEMM packing, embedding prep, GPU upload)
        bool device_preparation_complete = false;

        /// All graph builders have resolved their weight bindings
        bool graph_materialization_complete = false;

        /// Host data release is allowed (all gates above must be true)
        bool host_release_allowed = false;

        /// Current lifecycle state (derived from gates)
        WeightLifecycleState currentState() const
        {
            if (host_release_allowed)
                return WeightLifecycleState::HostReleased;
            if (graph_materialization_complete)
                return WeightLifecycleState::Frozen;
            if (device_preparation_complete)
                return WeightLifecycleState::DevicePrepared;
            if (materialization_complete)
                return WeightLifecycleState::DerivedMaterialized;
            return WeightLifecycleState::Planned;
        }

        /// Check if host release is safe (all prerequisites met)
        bool canReleaseHostData() const
        {
            return materialization_complete &&
                   device_preparation_complete &&
                   graph_materialization_complete;
        }
    };

    const char *toString(WeightLifecycleState state);

    std::string toString(WeightRole role);
    std::string toString(WeightDerivationKind derivation);
    std::string toString(WeightHostPolicy policy);
    std::string toString(WeightResidencyCategory category);

    WeightRole inferWeightRole(const std::string &canonical_name);
    int inferWeightLayer(const std::string &canonical_name);
    int inferWeightExpert(const std::string &canonical_name);
    uint64_t stableWeightLogicalId(const std::string &canonical_name);
    WeightIdentity makeSourceWeightIdentity(
        const std::string &canonical_name,
        ModelContextId model_id = {},
        uint64_t instance_id = 0);
}

namespace std
{
    template <>
    struct hash<llaminar2::ModelContextId>
    {
        size_t operator()(const llaminar2::ModelContextId &id) const noexcept
        {
            return hash<uint64_t>{}(id.value);
        }
    };

    template <>
    struct hash<llaminar2::WeightIdentity>
    {
        size_t operator()(const llaminar2::WeightIdentity &identity) const noexcept
        {
            const size_t model_hash = hash<llaminar2::ModelContextId>{}(identity.model_id);
            const size_t instance_hash = hash<uint64_t>{}(identity.instance_id);
            return model_hash ^ (instance_hash + 0x9e3779b97f4a7c15ULL + (model_hash << 6) + (model_hash >> 2));
        }
    };
}
