/**
 * @file MoERoutedFFNService.h
 * @brief Model-neutral routed MoE FFN, ExpertOverlay, IntermediateShard, rebalance,
 *        runtime-table, prefix-runtime, and mirrored-checkpoint service.
 *
 * Extracted from Qwen35MoEGraph so any MoE architecture (Qwen3.5 MoE, Qwen4Exp,
 * DeepSeek-V4, or future MoE models) can compose ONE shared MoE/Overlay/PMA/
 * rebalance/prefix-state engine alongside `ParticipantGraphCore` without
 * inheriting from Qwen graph classes.
 *
 * Model-specific arithmetic and wiring policies (router declaration, routed /
 * shared SwiGLU activation policy, ungated shared expert allowance, prefill
 * return wire policy, hosted-dispatch topology admission, resident whole-expert
 * eligibility, residual-trunk block read/write pairing, dense-layer fallback,
 * and typed FFN-sum frontier reporting) are supplied via `MoERoutedModelPolicy`.
 */
#pragma once

#include "LayerGraphIdentity.h"
#include "execution/moe/RoutedProjectionWorkspaceOwnership.h"
#include "ParticipantGraphCore.h"
#include "../../execution/compute_stages/stages/HiddenStateRowSelectStage.h"
#include "../../execution/compute_stages/stages/MoERoutingStage.h"
#include "../../execution/moe/DeviceMoEOverlayEpochArena.h"
#include "../../execution/moe/DeviceMoERebalanceController.h"
#include "../../execution/moe/ExpertHistogramSource.h"
#include "../../execution/moe/MoEIntermediateShardArenaGeometry.h"
#include "../../execution/moe/MoEOverlayActivationEpochABI.h"
#include "../../execution/moe/MoEOverlayHostedDispatchArena.h"
#include "../../execution/moe/MoEOverlayReturnLayout.h"
#include "../../execution/moe/MoEProjectionArenaGeometry.h"
#include "../../execution/moe/MoERuntimeTable.h"
#include "../../kernels/common/ExpertSwiGLUActivationPolicy.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace llaminar2
{
    class DeviceMoETransferSlotDirectory;
    class DeviceMoERebalanceTransferState;
    class ILocalTPContext;
    class IMoERuntimeTable;
    class MappedHostTransferArena;
    class MoEOverlayDispatchTicketStorage;
    class MoEOverlaySerialTicketRows;
    class MoELocalExpertSerialBufferArena;
    class MoEExpertOwnerMap;
    class MoEOverlayCollectiveWorkspace;
    class IMoEOverlayRankBatchTransport;
    class Qwen4ExpPredictorResidualBinding;
    struct Qwen4ExpPredictorTrunkTarget;
    struct PrefixFingerprintMaterial;
    struct Qwen35MoEPrefixRuntimeTestPeer;

    /**
     * @brief Semantic workload that may contribute production decode demand.
     */
    enum class MoERuntimeHistogramWorkload : std::uint8_t
    {
        NonDecode,
        SerialDecode,
        GroupedMainVerifier,
    };

    [[nodiscard]] constexpr MoERuntimeHistogramProducerRole
    selectMoERuntimeHistogramProducerRole(
        MoERuntimeHistogramWorkload workload,
        bool host_maintenance_collects) noexcept
    {
        if (!host_maintenance_collects)
            return MoERuntimeHistogramProducerRole::NotProducer;
        switch (workload)
        {
        case MoERuntimeHistogramWorkload::SerialDecode:
        case MoERuntimeHistogramWorkload::GroupedMainVerifier:
            return MoERuntimeHistogramProducerRole::ProductionDecode;
        case MoERuntimeHistogramWorkload::NonDecode:
        default:
            return MoERuntimeHistogramProducerRole::NotProducer;
        }
    }

    /** @brief Frozen continuation descriptor, never live placement/residency state. */
    struct MoERoutedContinuationTopology
    {
        int tier_index = -1;
        const RoutedExpertDomain *domain = nullptr;
        int graph_local_participant = -1;
        bool captured_continuation_device = false;
        bool captured_local_tp = false;
    };

    /**
     * @brief Type-erased, single-use residual-trunk block read/write token.
     *
     * Decouples `MoERoutedFFNService` from model-specific hyper-connection
     * implementations (Qwen4Exp low-rank gated HC vs DeepSeek-V4 Sinkhorn HC).
     */
    struct ResidualBlockReadHandle
    {
        std::string terminal_node;
        std::function<std::string(
            ComputeGraph &graph,
            ActivationBuffers &buffers,
            const std::string &dependency)>
            write_block;

        [[nodiscard]] const std::string &terminal() const noexcept { return terminal_node; }
    };

    /** @brief Producers exported by a mapped participant-local resident post region. */
    enum class MappedPostProducer { LocalFragments, SharedPartial, OrderedReturn, Combine };

    /**
     * @brief Typed model-policy hooks customizing `MoERoutedFFNService`.
     */
    struct MoERoutedModelPolicy
    {
        std::string architecture_name = "moe";

        /// Optional: custom FFN node prefix (defaults to `"layer" + layer_idx + "_"`).
        std::function<std::string(int layer_idx)> ffn_stage_prefix;

        /// Optional: resolve source identity for buildFFNGraph(layer_idx) (e.g., inline MTP vs main).
        std::function<LayerGraphSourceIdentity(int layer_idx)> resolve_layer_source_identity;

        /// Optional: returns true while constructing an inline MTP sidecar graph (used to skip main checkpoints).
        std::function<bool()> is_mtp_graph_context_active;

        /// Optional: callback invoked at start of resetState / resetPrefixCacheRuntimeStateWithoutSnapshot.
        std::function<void(void *execution_stream)> on_reset_state;

        /// Fallback dense-layer FFN builder for architectures with mixed dense/MoE layers.
        std::function<ComputeGraph(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            DeviceId device,
            void *device_state_publication_stream,
            const int32_t *sequence_lengths_device,
            const int32_t *absolute_position_ids_device)>
            build_dense_ffn;

        /// Whether this model declares one complete CUDA-local whole-expert body for the current ordinary graph.
        std::function<bool(DeviceId)> declares_resident_local_whole_experts;

        /// Optional: config/plan-only hosted-dispatch family predicate (before any ForwardInput exists).
        std::function<std::optional<MoEOverlayHostedDispatchTopology>(DeviceId)>
            hosted_dispatch_family_topology;

        /// Optional: forward-scoped hosted-dispatch admission predicate (consumes active ForwardInput).
        std::function<std::optional<MoEOverlayHostedDispatchTopology>(DeviceId)>
            hosted_dispatch_topology_for_forward;

        /// Optional: model-specific router parameter hook (e.g., DeepSeek-V4 sigmoid/sqrt-softplus/image routing).
        std::function<void(MoERoutingStage::Params &route, int layer_idx, const LayerWeights &layer)>
            configure_router;

        /// Optional: per-layer routed expert SwiGLU activation policy.
        std::function<ExpertSwiGLUActivationPolicy(int layer_idx)> routed_swiglu_activation;

        /// Optional: per-layer shared expert SwiGLU activation policy.
        std::function<ExpertSwiGLUActivationPolicy(int layer_idx)> shared_swiglu_activation;

        /**
         * True when one resident grid per layer carries the packets of every layer in order. A layer whose experts all lie on the cards then still
         * sends its CPUs an empty packet, and a card or a CPU may hold no expert of a layer. The graphs of a card run one after another, so
         * their tickets share the memory of the rows.
         */
        bool packets_in_every_layer = false;

        /**
         * True when the grid of the card that serves a layer counts its routes under `--moe-residency-maintenance observe`. The counts stay in
         * the placement table of that card until they are read between requests, and no ticket counts the same routes again.
         */
        bool grid_counts_routes = false;

        /// True when a shared expert branch may execute without `shared_expert_gate_inp` (e.g., DeepSeek-V4).
        bool allow_ungated_shared_expert = false;

        /// True when intermediate-shard static admission permits endpointless compact layers (e.g., DeepSeek-V4).
        bool supports_compact_endpointless_intermediate_shard = false;

        /// Resolve after the TP context is bound, at the same frontier as the model's arena schema.
        std::function<RoutedProjectionWorkspaceOwnership()> projection_ownership;

        /// Models contracting a mapped CUDA post consume these actual producer identities, not reconstructed names.
        std::function<void(int, MappedPostProducer, const std::string &)> on_mapped_post_producer;

        /// Prefill sparse-return wire arithmetic policy.
        MoEOverlayActivationPrefillWirePolicy prefill_return_wire =
            MoEOverlayActivationPrefillWirePolicy::FixedPoint32Adaptive16;

        /// Required when `core.config().usesResidualTrunk()` is true: emits main pre-FFN HC read and returns paired write callback.
        std::function<ResidualBlockReadHandle(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            int layer_idx,
            int rows,
            DeviceId device)>
            add_ffn_residual_block_read;

        /// Optional: emits shared-predictor pre-FFN HC read (only set by Qwen4Exp/Qwen35MoE).
        std::function<ResidualBlockReadHandle(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            int layer_idx,
            int rows,
            DeviceId device,
            const Qwen4ExpPredictorResidualBinding *predictor)>
            add_predictor_ffn_residual_block_read;

        /// Optional: reports the exact FFN-sum node name emitted by intermediate-shard lowering (eliminating hardcoded node spelling).
        std::function<void(int layer_idx, const std::string &ffn_sum_node)> on_ffn_sum_node;
    };

    /**
     * @brief Non-polymorphic model-neutral MoE routed FFN & overlay engine.
     */
    class MoERoutedFFNService
    {
    public:
        enum class MoERuntimeTableRole
        {
            MainDecodeDurablePlacement,
            CurrentBatchLLEPPrefill,
            MTPDepth
        };

        struct MoERuntimeTableIdentity
        {
            MoERuntimeTableRole role = MoERuntimeTableRole::MainDecodeDurablePlacement;
            int mtp_depth = -1;
        };

        using MirroredLayerCheckpoint = IGraphBuilder::MirroredLayerCheckpoint;

        MoERoutedFFNService(ParticipantGraphCore &core, MoERoutedModelPolicy policy);
        ~MoERoutedFFNService() = default;

        MoERoutedFFNService(const MoERoutedFFNService &) = delete;
        MoERoutedFFNService &operator=(const MoERoutedFFNService &) = delete;

        /** @brief Update policy hooks after construction (e.g., once owner members are initialized). */
        void setPolicy(MoERoutedModelPolicy policy) { policy_ = std::move(policy); }
        const MoERoutedModelPolicy &policy() const noexcept { return policy_; }

        // =====================================================================
        // Template, Context & Resolver Lifecycle
        // =====================================================================

        void prepareForwardGraphTemplate(DeviceId device);
        [[nodiscard]] PreparedGraphTemplateStats forwardGraphTemplateStats() const;

        void bindProjectionArena();
        bool hasBoundProjectionArena() const noexcept
        {
            return projection_arena_.has_value() || intermediate_shard_arena_.has_value();
        }
        const MoEProjectionArenaGeometry *projectionArena() const;
        const MoEIntermediateShardArenaGeometry *intermediateShardArena() const;

        /** @brief Populate MoE/Overlay/IntermediateShard buffer formulas into a resolver config. */
        void applyMoEResolverConfig(GraphResolverConfig &config, int seq_len) const;

        // =====================================================================
        // FFN Graph Building
        // =====================================================================

        ComputeGraph buildFFNGraph(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            DeviceId device,
            void *device_state_publication_stream,
            const int32_t *sequence_lengths_device = nullptr,
            const int32_t *absolute_position_ids_device = nullptr);

        ComputeGraph buildFFNGraphForLayer(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            const LayerGraphSourceIdentity &identity,
            int seq_len,
            int batch_size,
            DeviceId device,
            void *device_state_publication_stream,
            const int32_t *sequence_lengths_device,
            const int32_t *absolute_position_ids_device,
            const Qwen4ExpPredictorResidualBinding *predictor = nullptr);

        // =====================================================================
        // Rebalance, Epoch, Prefix Runtime, Reset & Controller Services
        // =====================================================================

        ComputeGraph buildDeviceMoERebalanceMaintenanceGraph(DeviceId device);
        DeviceMoEOverlayEpochExecutionBinding deviceMoEOverlayEpochExecutionBinding(DeviceId device);
        /**
         * @brief Use another service's placement tables, route scratch and epoch ticket.
         * @param owner Service of the serving target; it outlives this one.
         * @details A second builder over the same experts must read the same placement, and its graphs run
         * serially with the owner's. Call before this service builds any graph.
         */
        void borrowPlacementRuntime(MoERoutedFFNService &owner);

        void resetState(void *execution_stream = nullptr);
        void resetPrefixCacheRuntimeStateWithoutSnapshot(void *execution_stream = nullptr);

        void appendPrefixCacheFingerprintMaterial(PrefixFingerprintMaterial &material) const;
        size_t prefixCacheRuntimeStateCapacity() const;
        bool capturePrefixCacheRuntimeState(std::vector<uint8_t> &state, void *stream);
        PrefixCacheRuntimeRestoreResult restorePrefixCacheRuntimeState(
            std::span<const uint8_t> state,
            void *stream);
        bool prefixCacheRuntimeStateRequiresDeviceRehydration() const noexcept
        {
            return prefix_runtime_device_rehydration_pending_;
        }
        void completePrefixCacheRuntimeStateDeviceRehydration();

        DeviceMoECurrentBatchLLEPEvidenceSource deviceMoECurrentBatchLLEPEvidenceSource(DeviceId device) const;
        MoEOverlayDeviceControllerRuntimeBinding deviceMoEOverlayControllerRuntimeBinding(DeviceId device) const;
        bool finalizeMoEOverlayDeviceControllerRuntime(DeviceId device, void *publication_stream);
        void retireBorrowedExecutionStreams(DeviceId device);

        // =====================================================================
        // Hosted Dispatch & PMA Authority Helpers
        // =====================================================================

        [[nodiscard]] std::optional<MoEOverlayHostedDispatchTopology>
        hostedDispatchTopologyForForward(DeviceId device) const;
        [[nodiscard]] std::optional<MoEOverlayHostedDispatchTopology>
        hostedDispatchFamilyTopology(DeviceId device) const;

        DeviceMoEOverlayEpochArena::Config moeOverlayEpochArenaConfig(DeviceId device) const;
        std::shared_ptr<PhysicalMemoryAuthority> moeActivationBatchMemoryAuthority(DeviceId device) const;

        // =====================================================================
        // Mirrored Layer Diagnostic Checkpoints
        // =====================================================================

        std::vector<MirroredLayerCheckpoint> mirroredLayerCheckpoints() const;

        std::string maybeAddEmbeddingDiagnosticCheckpoints(
            ComputeGraph &graph,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device);

        std::string maybeAddFinalNormDiagnosticCheckpoint(
            ComputeGraph &graph,
            const std::string &boundary,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device);

        std::string maybeAddGDNDiagnosticCheckpoint(
            ComputeGraph &graph,
            const std::string &boundary,
            const ITensor *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int layer_idx,
            int total_tokens,
            int feature_dim,
            DeviceId device,
            const int32_t *sequence_lengths_device);

        HiddenStateRowSelectStage::SelectionPolicy mirroredCheckpointSelectionPolicy(
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device) const;

        void configureMirroredCheckpointRowOwnership(
            HiddenStateRowSelectStage::Params &params,
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device) const;

        static bool requiresCapturedSparseReturn(
            const MoERoutedExpertPlacementPlan &plan,
            const MoEExpertOwnerMap &owners,
            int layer,
            MoERebalanceRuntimeMode mode,
            std::optional<std::string_view> completed_return = std::nullopt);

        void registerRuntimeTableHistogramSyncIfNeeded(
            const std::string &key,
            IMoERuntimeTable *table,
            MoERuntimeHistogramProducerRole histogram_producer_role);

    private:
        friend struct Qwen35MoEPrefixRuntimeTestPeer;

        struct RoutedForwardRecipe
        {
            DeviceId source_device;
            DeviceId effective_device;
            std::shared_ptr<const MoEExpertOverlayRuntimePlan> runtime;
            std::shared_ptr<const MoERoutedExpertPlacementPlan> source;
            std::shared_ptr<const MoEExpertOwnerMap> owners;
            MoERoutedContinuationTopology continuation;
            bool reused_original_owners = false;
        };

        enum class GraphSideRebalanceBindingRole
        {
            DecodeMaintenance,
            CurrentBatchLLEPTransfer,
            PrefixRuntimeRehydrationTransfer
        };

        struct GraphSideRebalanceBinding
        {
            std::string transfer_key;
            std::string workspace_name;
            GraphSideRebalanceBindingRole role = GraphSideRebalanceBindingRole::DecodeMaintenance;
            DeviceId device_id = DeviceId::invalid();
            ILocalTPContext *collective_tp_ctx = nullptr;
            IMoERuntimeTable *moe_runtime_table = nullptr;
            int tp_device_idx = -1;
            DeviceMoERebalanceConfig config;
            DeviceMoEExpertDirectoryEntry *local_transfer_slots = nullptr;
            uint32_t local_transfer_slot_count = 0;
            DeviceMoERebalanceTransferMode transfer_mode = DeviceMoERebalanceTransferMode::ResidentOnly;
            uint64_t collective_payload_slot_bytes = 0;
            uint32_t collective_payload_slot_capacity = 0;
            std::shared_ptr<DeviceMoERebalanceTransferState> transfer_state;
            int producer_layer_idx = -1;
            bool state_sideband_enabled = false;
        };

        const RoutedForwardRecipe &prepareRoutedForwardRecipe(DeviceId device);
        const RoutedForwardRecipe &routedForwardRecipe(DeviceId device);
        const RoutedForwardRecipe &routedForwardRecipe(DeviceId device) const;

        ComputeGraph buildIntermediateShardFFNGraphForLayer(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            const LayerGraphSourceIdentity &identity,
            int rows,
            DeviceId device,
            void *stream,
            const int32_t *count,
            const int32_t *positions,
            const Qwen4ExpPredictorResidualBinding *predictor,
            MoEOverlayServicePhaseHint phase);

        ComputeGraph buildCPUIntermediateShardFFNGraphForLayer(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            const LayerGraphSourceIdentity &identity,
            int rows,
            DeviceId device,
            const Qwen4ExpPredictorResidualBinding *predictor,
            MoEOverlayServicePhaseHint phase);

        ComputeGraph buildCPUApportionedGlobalTPFFNGraphForLayer(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            const LayerGraphSourceIdentity &identity,
            int rows,
            DeviceId device,
            const Qwen4ExpPredictorResidualBinding *predictor,
            MoEOverlayServicePhaseHint phase);

        std::string moeRuntimeTableKey(
            DeviceId device,
            const MoERuntimeTableIdentity &identity) const;
        DeviceMoERuntimeTable::Config moeRuntimeTableConfig(
            DeviceId device,
            const MoERuntimeTableIdentity &identity,
            int num_layers_override,
            bool bind_overlay_epoch) const;
        IMoERuntimeTable *moeRuntimeTableForDevice(
            DeviceId device,
            const MoERuntimeTableIdentity &identity,
            int prefill_token_capacity = 0,
            int num_layers_override = -1,
            MoERuntimeHistogramProducerRole histogram_producer_role =
                MoERuntimeHistogramProducerRole::NotProducer,
            bool bind_overlay_epoch = false);

        std::shared_ptr<MoELocalExpertSerialBufferArena>
        localExpertSerialBufferArenaForParticipant(
            DeviceId device,
            int participant,
            size_t required_row_capacity,
            std::optional<DeviceId> cpu_canonical_route_gpu_consumer = std::nullopt);

        std::shared_ptr<MoEOverlayCollectiveWorkspace>
        overlayProtocolWorkspaceForParticipant(
            DeviceId graph_device,
            int participant,
            MoEOverlayReturnLayout return_layout);

        std::shared_ptr<IMoEOverlayRankBatchTransport>
        overlayRankBatchTransportForGroup(
            DeviceId graph_device,
            int tier_index,
            int domain_ordinal,
            int source_world_rank,
            int target_world_rank,
            std::vector<int> participant_ids,
            const MoEExpertOwnerMap &owner_map,
            int source_participant_id);

        const GraphSideRebalanceBinding *findDeviceMoERebalanceMaintenanceBinding(DeviceId device) const;

        std::shared_ptr<MoEOverlayDispatchTicketStorage> dispatchTicketForForward(
            int layer_idx, int rows, DeviceId device,
            const DeviceMoEOverlayEpochTicket *epoch);

        std::shared_ptr<MappedHostTransferArena> mappedOverlayTicketArenaForDevice(DeviceId device);
        /** @return Ticket rows that all graphs of @p device share, or null for a model whose tickets have rows of their own. */
        MoEOverlaySerialTicketRows *serialTicketRowsForDevice(DeviceId device);

        std::shared_ptr<const MoEOverlayHostedDispatchArena> hostedDispatchArenaForContinuation(
            const MoEOverlayHostedDispatchTopology &topology, const MoEExpertOwnerMap &owners);

        struct FFNBuildContext;
        void buildFFNExpertOverlayBranch(FFNBuildContext &ctx);
        void buildFFNSharedAndFinalizeSection(FFNBuildContext &ctx);

        [[nodiscard]] std::string ffnStagePrefix(int layer_idx) const;
        [[noreturn]] void failMissingGpuExpertGemmEngines(
            DeviceId device, int layer_idx, const std::string &reason) const;

        ParticipantGraphCore &core_;
        MoERoutedModelPolicy policy_;

        PreparedGraphTemplate<RoutedForwardRecipe> routed_forward_template_;
        std::uint64_t canonical_owner_map_build_attempts_ = 0;
        std::uint64_t continuation_resolution_attempts_ = 0;
        std::uint64_t original_owner_map_reuses_ = 0;
        std::uint64_t routed_layer_specialization_attempts_ = 0;

        std::optional<MoEProjectionArenaGeometry> projection_arena_;
        std::optional<MoEIntermediateShardArenaGeometry> intermediate_shard_arena_;

        std::shared_ptr<const MoEOverlayHostedDispatchArena> moe_hosted_dispatch_arena_;
        MoERoutedFFNService *placement_runtime_owner_ = nullptr; ///< Set only by borrowPlacementRuntime().
        std::unordered_map<std::string, std::unique_ptr<MoERuntimeTable>> moe_runtime_tables_;
        std::unordered_map<std::string, std::shared_ptr<MappedHostTransferArena>> moe_mapped_ticket_arenas_;
        std::unordered_map<std::string, std::unique_ptr<MoEOverlaySerialTicketRows>> moe_serial_ticket_rows_;
        std::unordered_map<std::string, std::shared_ptr<DeviceMoEOverlayEpochArena>> moe_overlay_epoch_arenas_;
        std::unordered_map<std::string, std::shared_ptr<DeviceMoESerialRouteScratchArena>> moe_serial_route_scratch_arenas_;
        std::unordered_map<std::string, std::shared_ptr<MoELocalExpertSerialBufferArena>> moe_serial_local_expert_buffer_arenas_;
        std::unordered_map<std::string, std::shared_ptr<MoEOverlayCollectiveWorkspace>> moe_serial_overlay_protocol_workspaces_;
        std::unordered_map<std::string, std::shared_ptr<IMoEOverlayRankBatchTransport>> moe_overlay_rank_batch_transports_;
        std::unordered_map<std::string, std::shared_ptr<DeviceMoETransferSlotDirectory>> moe_transfer_slot_directories_;
        std::unordered_map<std::string, std::shared_ptr<DeviceMoERebalanceTransferState>> moe_rebalance_transfer_states_;
        std::unordered_map<std::string, GraphSideRebalanceBinding> moe_graph_rebalance_bindings_;
        std::unordered_set<std::string> moe_runtime_histogram_sync_keys_;
        bool prefix_runtime_device_rehydration_pending_ = false;
        std::unordered_map<std::string, std::unique_ptr<FP32Tensor>> mirrored_layer_checkpoints_;
    };

} // namespace llaminar2
