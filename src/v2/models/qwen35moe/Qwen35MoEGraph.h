/**
 * @file Qwen35MoEGraph.h
 * @brief Qwen 3.5 MoE compute graph builder (hybrid GDN + FA + MoE FFN)
 *
 * Extends Qwen35Graph with Mixture-of-Experts FFN blocks.
 * Attention architecture (GDN + FA hybrid) is identical to dense Qwen3.5.
 */

#pragma once

#include "../qwen35/Qwen35Graph.h"
#include "../../execution/compute_stages/stages/HiddenStateRowSelectStage.h"
#include "../../execution/moe/DeviceMoERebalanceController.h"
#include "../../execution/moe/ExpertHistogramSource.h"
#include "../../execution/moe/DeviceMoEOverlayEpochArena.h"
#include "../../execution/moe/MoERuntimeTable.h"
#include "../../execution/moe/MoEOverlayReturnLayout.h"
#include "../../execution/moe/MoEProjectionArenaGeometry.h"
#include "../../execution/moe/MoEIntermediateShardArenaGeometry.h"
#include "../../execution/moe/MoEOverlayHostedDispatchArena.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <optional>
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
    class MoELocalExpertSerialBufferArena;
    class MoEExpertOwnerMap;
    class MoEOverlayCollectiveWorkspace;
    class MoEOverlayMPIRankBatchTransport;
    struct PrefixFingerprintMaterial;

    /**
     * @brief Semantic workload that may contribute production decode demand.
     *
     * Ordinary prefill and MTP sidecars are deliberately non-producers. A
     * grouped main-model verifier is decode-equivalent work even though its
     * physical row count is greater than one; classifying it as prefill would
     * quarantine every accepted MTP route from Dynamic maintenance.
     */
    enum class MoERuntimeHistogramWorkload : std::uint8_t
    {
        NonDecode,
        SerialDecode,
        GroupedMainVerifier,
    };

    /**
     * @brief Resolve whether one graph workload feeds the host demand window.
     *
     * @param workload Semantic graph workload, independent of physical M.
     * @param host_maintenance_collects Whether host-authoritative Observe or
     *        Dynamic maintenance owns the histogram. Device-resident
     *        maintenance never registers a host drain.
     * @return ProductionDecode for serial decode and accepted grouped-verifier
     *         rows when host collection is active; NotProducer otherwise.
     */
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
    struct QwenRoutedContinuationTopology
    {
        int tier_index = -1;
        const RoutedExpertDomain *domain = nullptr;
        int graph_local_participant = -1;
        bool captured_continuation_device = false;
        bool captured_local_tp = false;
    };

    /**
     * @brief Qwen 3.5 MoE graph builder
     *
     * Inherits hybrid GDN+FA attention from Qwen35Graph.
     * Overrides FFN graph building to use SparseMoeBlock:
     *   Router → top-K experts + shared expert + sigmoid gate
     */
    class Qwen35MoEGraph : public Qwen35Graph
    {
        /**
         * @brief Original immutable routed source used by all layer/family expansions.
         * @details Equal canonical setup maps alias the existing admitted residency
         * metadata owner. If initial preferred placement differs, retain the one
         * canonical map the old graph path required, replacing its former per-stage
         * copies under the same graph metadata lifetime. This is never a live map.
         */
        struct RoutedForwardRecipe
        {
            DeviceId source_device;
            DeviceId effective_device;
            std::shared_ptr<const MoEExpertOverlayRuntimePlan> runtime;
            std::shared_ptr<const MoERoutedExpertPlacementPlan> source;
            std::shared_ptr<const MoEExpertOwnerMap> owners;
            QwenRoutedContinuationTopology continuation;
            bool reused_original_owners = false;
        };
        PreparedGraphTemplate<RoutedForwardRecipe> routed_forward_template_;
        std::uint64_t canonical_owner_map_build_attempts_ = 0;
        std::uint64_t continuation_resolution_attempts_ = 0;
        std::uint64_t original_owner_map_reuses_ = 0;
        std::uint64_t routed_layer_specialization_attempts_ = 0;
        /** @brief Prepare routed metadata independently of later weight/store publication. */
        const RoutedForwardRecipe &prepareRoutedForwardRecipe(DeviceId device);
        /** @brief Borrow the original routed recipe, preparing it once on cold entry. */
        const RoutedForwardRecipe &routedForwardRecipe(DeviceId device);
        /** @brief Const queries may only borrow a previously published routed recipe. */
        const RoutedForwardRecipe &routedForwardRecipe(DeviceId device) const;

        /**
         * @brief Resolve whether the canonical local GPU fold must consume external expert results.
         * @param plan Original admitted routed topology and frozen per-layer quotas.
         * @param owners Actual complete expert ownership used by this captured graph.
         * @param layer Model-global routed layer.
         * @param mode Existing residency policy; mutable zero tiers require frozen zero quotas.
         * @param completed_return Exact root return node, or absent on a non-root graph.
         * @return True only when this layer has an external contribution; no dummy frontier is created.
         * @throws std::logic_error For absent/incompatible ownership or unresolved mutable zero capacity.
         */
        static bool requiresCapturedSparseReturn(const MoERoutedExpertPlacementPlan& plan,
            const MoEExpertOwnerMap& owners, int layer, MoERebalanceRuntimeMode mode,
            std::optional<std::string_view> completed_return = std::nullopt);

        /** Metadata-sealed arena replacement, present only for the explicit projection mode. */
        std::optional<MoEProjectionArenaGeometry> projection_arena_;
        std::optional<MoEIntermediateShardArenaGeometry> intermediate_shard_arena_; ///< Original source-only local-F activation BOM.

        /** @brief Bind source-derived geometry at the existing model-context injection boundary. */
        void bindProjectionArena();
        /** @return The admitted projection layout, or null for whole-expert modes; throws before binding. */
        const MoEProjectionArenaGeometry *projectionArena() const;
        /** @return The original GPU F-shard layout, or null for another physical policy. */
        const MoEIntermediateShardArenaGeometry *intermediateShardArena() const;
        /**
         * @brief Declare the static original homogeneous GPU FFN using reusable local/collective builders.
         * @param layer Actual source-bound model or predictor layer weights.
         * @param buffers Existing admitted per-device activation roles.
         * @param identity Original source layer and immutable workload identity.
         * @param rows Exact physical query rows; the optional count owns the live prefix.
         * @param device Original native participant, preserving its global/cohort coordinates.
         * @param stream Exact cold publication stream.
         * @param count Sole device-owned live prefix, or null for a fully active declaration.
         * @param positions Original absolute positions used by the router contract.
         * @param predictor Existing QFN HC/residual owner for a shared predictor, when present.
         * @param phase Explicit arithmetic/service phase, independent of row count.
         * @return Participant-local norm/routed/shared/sum/residual graph with one FFN sum.
         * @throws std::invalid_argument For unsupported scope/phase, missing original source or foreign arena/TP.
         */
        ComputeGraph buildIntermediateShardFFNGraphForLayer(const LayerWeights &layer, ActivationBuffers &buffers,
            const LayerGraphSourceIdentity &identity, int rows, DeviceId device, void *stream,
            const int32_t *count, const int32_t *positions, const Qwen4ExpPredictorResidualBinding *predictor,
            MoEOverlayServicePhaseHint phase);
        /**
         * @brief Declare the static original homogeneous multi-socket CPU F-shard FFN.
         * @param layer Actual source-bound model or predictor layer weights.
         * @param buffers Existing admitted per-device activation roles.
         * @param identity Original source layer and immutable workload identity.
         * @param rows Exact physical query rows.
         * @param device Original native CPU participant.
         * @param predictor Existing QFN HC/residual owner for a shared predictor, when present.
         * @param phase Explicit arithmetic/service phase, independent of row count.
         * @return Participant-local norm/router/shared/routed/gate/sum/residual graph with one FFN AllReduce.
         * @throws std::invalid_argument For unsupported scope/phase, foreign source/domain, or missing shard triplets.
         * @throws std::logic_error For expired initial construction bank or incomplete expert shard ownership.
         */
        ComputeGraph buildCPUIntermediateShardFFNGraphForLayer(const LayerWeights &layer, ActivationBuffers &buffers,
            const LayerGraphSourceIdentity &identity, int rows, DeviceId device,
            const Qwen4ExpPredictorResidualBinding *predictor, MoEOverlayServicePhaseHint phase);


    public:
        /// Construct with full model context
        Qwen35MoEGraph(std::shared_ptr<ModelContext> model_ctx,
                       std::shared_ptr<IMPIContext> mpi_ctx,
                       const GraphConfig &config);

        /** @brief Construct a declaration; the production factory injects its model context next. */
        Qwen35MoEGraph(const GraphConfig &config,
                       std::shared_ptr<IMPIContext> mpi_ctx = nullptr);

        ~Qwen35MoEGraph() = default;

        // =====================================================================
        // IGraphBuilder overrides
        // =====================================================================

        std::string architectureName() const override { return "qwen35moe"; }

        /** @copydoc QwenGraphBase::prepareForwardGraphTemplate */
        void prepareForwardGraphTemplate(DeviceId device) override;
        /** @copydoc QwenGraphBase::forwardGraphTemplateStats */
        [[nodiscard]] PreparedGraphTemplateStats forwardGraphTemplateStats() const override;


        /**
         * @brief Inject the source context before schema resolution or graph construction.
         * @param model_ctx Model lifetime owning GGUF metadata and prepared weights.
         * @throws std::invalid_argument If projection mode lacks native-domain/source metadata.
         * @throws std::logic_error If a bound projection graph is rebound to another model.
         */
        void setModelContext(std::shared_ptr<IModelContext> model_ctx) override;

        GraphSchema getSchema() const override;

        /// Override FFN graph building for MoE layers
        ComputeGraph buildFFNGraph(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            DeviceId device,
            void *device_state_publication_stream,
            const int32_t *sequence_lengths_device = nullptr,
            const int32_t *absolute_position_ids_device = nullptr) override;

        /**
         * @brief Compose the existing routed body with immutable source/workload and HC destinations.
         * @param identity Exact frozen source and predictor depth, independent of cache ordinal.
         * @param predictor QFN predictor HC/rows/write targets, or nullptr for unchanged main/inline behavior.
         * @return Existing routed graph using one canonical implementation.
         * @throws std::invalid_argument For a mismatched source, participant, count or predictor policy.
         */
        ComputeGraph buildFFNGraphForLayer(
            const LayerWeights &layer, ActivationBuffers &buffers,
            const LayerGraphSourceIdentity &identity, int seq_len, int batch_size,
            DeviceId device, void *device_state_publication_stream,
            const int32_t *sequence_lengths_device, const int32_t *absolute_position_ids_device,
            const Qwen4ExpPredictorResidualBinding *predictor);

        /** @return Whether this model declares one complete CUDA-local expert body for the current ordinary graph. */
        virtual bool declaresResidentLocalWholeExperts(DeviceId) const { return false; }

        ComputeGraph buildDeviceMoERebalanceMaintenanceGraph(
            DeviceId device) override;

        /** @copydoc IGraphBuilder::deviceMoEOverlayEpochExecutionBinding */
        DeviceMoEOverlayEpochExecutionBinding
        deviceMoEOverlayEpochExecutionBinding(DeviceId device) override;

        /**
         * @brief Declare Qwen3.5/3.6 MoE sidecar state ownership.
         *
         * MoE sidecars use MTP-prefixed activations, a depth-scoped router
         * runtime table with request histogram publication disabled, and the
         * shifted MTP KV cache. They therefore preserve main-model state. The
         * target verifier remains authoritative for accepted shifted rows so
         * routed expert state and shifted KV share one commit boundary.
         */
        [[nodiscard]] MTPSidecarStateContract
        mtpSidecarStateContract() const noexcept override
        {
            return {
                .main_state = MTPSidecarMainStatePolicy::Preserved,
                .shifted_row = MTPShiftedRowPublicationPolicy::
                    TargetVerifierAuthoritative,
            };
        }

        /// Override resolver config to register MoE buffer IDs and formulas
        GraphResolverConfig getResolverConfig(int seq_len) const override;

        /// Reset MoE runtime state between independent inference sessions.
        void resetState(void *execution_stream = nullptr) override;

        /**
         * @brief Restore the pre-decode MoE runtime boundary for a prefix hit without a payload.
         *
         * Prefix cache entries may omit the MoE runtime payload when the
         * harvesting runner's temporary execution domain cannot be replayed by
         * the restoring domain.  In that case the cached KV/GDN/MTP tensors are
         * still valid, but any decode-era dynamic placement, transfer slots, or
         * graph-side rebalance scratch owned by this graph builder must not
         * survive into suffix prefill. The implementation restores the
         * immutable model-lifetime placement template at the same stable device
         * addresses used by captured graphs, then clears transient movement
         * publications so suffix prefill and grouped decode observe the same
         * canonical ownership as an uncached request.
         */
        void resetPrefixCacheRuntimeStateWithoutSnapshot(
            void *execution_stream = nullptr) override;

        /// Append active MoE runtime placement state to prefix-cache fingerprints.
        void appendPrefixCacheFingerprintMaterial(PrefixFingerprintMaterial &material) const override;

        /** @copydoc IGraphBuilder::prefixCacheRuntimeStateCapacity */
        size_t prefixCacheRuntimeStateCapacity() const override;
        bool capturePrefixCacheRuntimeState(std::vector<uint8_t> &state, void *stream) override;
        PrefixCacheRuntimeRestoreResult restorePrefixCacheRuntimeState(
            std::span<const uint8_t> state,
            void *stream) override;
        bool prefixCacheRuntimeStateRequiresDeviceRehydration() const override
        {
            return prefix_runtime_device_rehydration_pending_;
        }
        void completePrefixCacheRuntimeStateDeviceRehydration() override;

        /**
         * @brief Return the unique main-graph runtime table carrying LLEP evidence.
         *
         * Prefix-only transport bindings and MTP sidecar runtime tables are not
         * evidence sources. Every selected layer binding must agree on one
         * contiguous table; disagreement is a fatal graph-policy error.
         */
        DeviceMoECurrentBatchLLEPEvidenceSource
        deviceMoECurrentBatchLLEPEvidenceSource(DeviceId device) const override;

        /** @copydoc IGraphBuilder::deviceMoEOverlayControllerRuntimeBinding */
        MoEOverlayDeviceControllerRuntimeBinding
        deviceMoEOverlayControllerRuntimeBinding(
            DeviceId device) const override;

        /** @copydoc IGraphBuilder::finalizeMoEOverlayDeviceControllerRuntime */
        bool finalizeMoEOverlayDeviceControllerRuntime(
            DeviceId device,
            void *publication_stream) override;

        /** @copydoc IGraphBuilder::retireBorrowedExecutionStreams */
        void retireBorrowedExecutionStreams(DeviceId device) override;

        /**
         * @brief Describe device-retained main-graph layer checkpoints.
         *
         * Checkpoints exist only when
         * `LLAMINAR_MTP_MIRROR_LAYER_DIAGNOSTICS=1` was set before graph
         * construction. Each tensor contains one terminal activation row
         * copied by a graph-captured row-select stage. Normal execution never
         * copies checkpoint data to the host; the mirrored-MTP failure path
         * reads these tensors only after participant tokens disagree.
         */
        struct MirroredLayerCheckpoint
        {
            std::string name;       ///< Stable backend-neutral graph boundary name.
            const TensorBase *tensor = nullptr; ///< One-row device checkpoint.
        };

        /**
         * @brief Return all graph variants whose checkpoint tensors were built.
         *
         * The returned descriptors borrow graph-owned tensors and remain valid
         * for this graph builder's lifetime. Results are sorted by name so
         * participant diagnostics compare identical boundaries by index.
         */
        std::vector<MirroredLayerCheckpoint>
        mirroredLayerCheckpoints() const;

    protected:
        /**
         * @brief Admit the same ordinary CUDA host-ticket owner for attention and routed publication.
         * @param device Exact continuation candidate; sibling devices do not borrow its directory.
         * @return Original topology only for a sealed ordinary DeepSeek-V4 forward.
         */
        [[nodiscard]] std::optional<MoEOverlayHostedDispatchTopology> hostedDispatchTopologyForForward(DeviceId device) const;
        /** @brief Config/rank/env-only hosted-family predicate (no forward input; M15 R1). */
        [[nodiscard]] std::optional<MoEOverlayHostedDispatchTopology> hostedDispatchFamilyTopology(DeviceId device) const;

        /**
         * @brief Declare original epoch storage before prepared-weight publication.
         * @param device Exact allocator owned by the admitted model context.
         * @return Existing epoch/bank/slot declaration with the original WeightManager PMA.
         * @throws std::logic_error For absent model admission, an unowned device,
         *         or a bound prepared store carrying a different authority.
         * @note This resolves the same immutable model owner injected by the
         *       runner factory; it allocates nothing and creates no new authority.
         */
        DeviceMoEOverlayEpochArena::Config moeOverlayEpochArenaConfig(DeviceId device) const;

        /**
         * @brief Require the original model-bound prepared store before Batch construction.
         * @param device Exact Batch allocator already owned by the model admission.
         * @return Same shared model/PMA identity carried by the prepared store.
         * @throws std::logic_error For missing prepared binding, missing model admission,
         *         an unowned device or a foreign prepared-store authority.
         * @note Early epoch declaration remains legal before store publication; an
         *       actual Batch must consume the store installed by the runner factory.
         */
        std::shared_ptr<PhysicalMemoryAuthority> moeActivationBatchMemoryAuthority(DeviceId device) const;

        /**
         * @brief Retain every grouped-verifier embedding row on device.
         *
         * This opt-in diagnostic establishes the first data boundary after
         * verifier token publication. It is built only for exact grouped
         * verifier graphs, and every row-copy node is chained before layer zero
         * so a terminal mismatch cannot report stale checkpoint bytes.
         */
        std::string maybeAddEmbeddingDiagnosticCheckpoints(
            ComputeGraph &graph,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device) override;

        /**
         * @brief Retain terminal rows immediately before and after final norm.
         *
         * This override is active only for the opt-in mirrored-layer
         * diagnostic and only for condition-producing main graphs. The
         * returned node is chained into the LM-head dependency, making
         * checkpoint completion an explicit part of graph completion.
         */
        std::string maybeAddFinalNormDiagnosticCheckpoint(
            ComputeGraph &graph,
            const std::string &boundary,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device) override;

        /**
         * @brief Resolve checkpoint row ownership from immutable graph policy.
         *
         * Ordinary multi-row GPU prefill and grouped verification may both have
         * fewer logical rows than their captured physical M and therefore use
         * resident request-length metadata. Scalar and request-condition graphs
         * retain fixed-row ownership. The method throws when a resident-length
         * graph lacks the device owner needed to select its terminal row.
         */
        HiddenStateRowSelectStage::SelectionPolicy
        mirroredCheckpointSelectionPolicy(
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device) const;

        /**
         * @brief Bind row ownership to one checkpoint stage parameter block.
         *
         * Keeping policy and pointer assignment in one helper prevents a graph
         * caller from selecting resident-length mode while forgetting to bind
         * the corresponding device owner, or from attaching mutable request
         * metadata to an exact fixed-row graph.
         */
        void configureMirroredCheckpointRowOwnership(
            HiddenStateRowSelectStage::Params &params,
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device) const;

        /**
         * @brief Retain one GDN intermediate row in the mirrored checkpoint bank.
         *
         * This hook is called by Qwen35Graph only when constructing the GDN
         * subgraph. It uses the same graph-regime identity and resident row
         * ownership contract as the outer MoE layer checkpoints.
         */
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
            const int32_t *sequence_lengths_device) override;

    private:
        /**
         * @brief Role of a graph-side rebalance binding.
         *
         * Decode maintenance bindings are long-lived, domain-wide control lanes
         * used by the async device-resident rebalance maintenance graph.
         * Current-batch LLEP and prefix-runtime rehydration are independent,
         * layer-local transfer transactions: the former chooses this prefill's
         * routed-row placement, while the latter reconstructs placement already
         * selected by a prefix snapshot. All three may exist for the same device,
         * so policy, evidence, and lifecycle selection must be role-based rather
         * than inferred from map order or an auxiliary boolean.
         */
        enum class GraphSideRebalanceBindingRole
        {
            DecodeMaintenance,
            CurrentBatchLLEPTransfer,
            PrefixRuntimeRehydrationTransfer
        };

        /**
         * @brief Ownership role of one persistent MoE runtime metadata table.
         *
         * Durable decode placement may be changed by Dynamic maintenance and
         * restored from prefix state. Current-batch LLEP placement instead
         * exists only to execute one ordinary prefill transaction and must not
         * become visible to a later static-decode graph. MTP sidecars retain a
         * third, depth-scoped metadata lifetime. Encoding those lifetimes in a
         * typed identity prevents graph construction order or an empty string
         * suffix from accidentally aliasing incompatible placement banks.
         */
        enum class MoERuntimeTableRole
        {
            MainDecodeDurablePlacement,
            CurrentBatchLLEPPrefill,
            MTPDepth
        };

        /**
         * @brief Complete logical identity for one graph-owned runtime table.
         *
         * `mtp_depth` is required only for @ref MoERuntimeTableRole::MTPDepth;
         * all other roles reject a non-negative depth. The physical device is
         * supplied separately because it is already an explicit graph policy
         * input at every construction site.
         */
        struct MoERuntimeTableIdentity
        {
            MoERuntimeTableRole role =
                MoERuntimeTableRole::MainDecodeDurablePlacement;
            int mtp_depth = -1;
        };

        struct GraphSideRebalanceBinding
        {
            std::string transfer_key;
            std::string workspace_name;
            GraphSideRebalanceBindingRole role =
                GraphSideRebalanceBindingRole::DecodeMaintenance;
            DeviceId device_id = DeviceId::invalid();
            /**
             * @brief Domain collective context shared with the enclosing graph.
             *
             * Rebalance work is ordered against forward/MTP work through
             * explicit producer and consumer events.  It must therefore reuse
             * the already initialized NCCL/RCCL domain instead of creating a
             * second communicator whose resources would be allocated lazily
             * after model placement.
             */
            ILocalTPContext *collective_tp_ctx = nullptr;
            IMoERuntimeTable *moe_runtime_table = nullptr;
            int tp_device_idx = -1;
            DeviceMoERebalanceConfig config;
            DeviceMoEExpertDirectoryEntry *local_transfer_slots = nullptr;
            uint32_t local_transfer_slot_count = 0;
            DeviceMoERebalanceTransferMode transfer_mode =
                DeviceMoERebalanceTransferMode::ResidentOnly;
            uint64_t collective_payload_slot_bytes = 0;
            uint32_t collective_payload_slot_capacity = 0;
            std::shared_ptr<DeviceMoERebalanceTransferState> transfer_state;
            int producer_layer_idx = -1;
            bool state_sideband_enabled = false;
        };

        /**
         * @brief Name one immutable device, stage interval and runtime role.
         * @param device Exact participant whose graph owns the table.
         * @param identity Durable, transient-prefill or depth-scoped role.
         * @return Stage-bound identity shared by construction and prefix metadata.
         * @throws std::invalid_argument If the role carries an invalid depth.
         */
        std::string moeRuntimeTableKey(
            DeviceId device,
            const MoERuntimeTableIdentity &identity) const;
        /**
         * @brief Resolve compact runtime storage before any device allocation.
         * @param device Exact participant that will own the mirrored table.
         * @param identity Runtime role, including canonical-parent ownership.
         * @param num_layers_override Requested compact row count, or -1 for main rows.
         * @param bind_overlay_epoch Whether the stage's placement manifest owns banks.
         * @return Base table configuration with checked global origin and local count.
         * @throws std::invalid_argument If geometry is invalid or the placement belongs to another stage.
         * @throws std::logic_error If an overlay table has no placement authority.
         */
        DeviceMoERuntimeTable::Config moeRuntimeTableConfig(
            DeviceId device,
            const MoERuntimeTableIdentity &identity,
            int num_layers_override,
            bool bind_overlay_epoch) const;
        /**
         * @brief Construct or reuse a graph-owned runtime with immutable stage geometry.
         * @param device Exact participant that owns all mirrored banks.
         * @param identity Runtime role and optional sidecar depth.
         * @param prefill_token_capacity Live graph's required persistent route capacity.
         * @param num_layers_override Compact row count, or -1 for the main stage.
         * @param histogram_producer_role Whether this graph publishes decode evidence.
         * @param bind_overlay_epoch Whether banks consume the canonical placement ticket.
         * @return Retained table, or null for a non-GPU participant.
         * @throws std::logic_error If a retained resource or placement identity changes.
         */
        IMoERuntimeTable *moeRuntimeTableForDevice(
            DeviceId device,
            const MoERuntimeTableIdentity &identity,
            int prefill_token_capacity = 0,
            int num_layers_override = -1,
            MoERuntimeHistogramProducerRole histogram_producer_role =
                MoERuntimeHistogramProducerRole::NotProducer,
            bool bind_overlay_epoch = false);

        /**
         * @brief Return immutable row-packed tensors for one ordered overlay participant.
         *
         * Transformer layers, prefill buckets, grouped verification, and MTP
         * sidecars may use one arena only because their execution is ordered by
         * the orchestrator's serial graph-family policy.  The participant id is
         * part of the key: two CPU sockets or two GPU owners may execute in
         * parallel and must never alias compact host/device packets.
         *
         * @param device Exact local owner of the expert GEMM work.
         * @param participant Stable overlay participant identity.
         * @param required_row_capacity Compact input rows required by this graph.
         * @param cpu_canonical_route_gpu_consumer Exact continuation GPU when
         *        CPU canonical rows must be graph-visible mapped storage.
         * @return Model-lifetime immutable-address tensor owner.
         * @throws std::logic_error when a later graph asks for capacity outside
         *         the immutable graph-family plan.
         */
        std::shared_ptr<MoELocalExpertSerialBufferArena>
        localExpertSerialBufferArenaForParticipant(
            DeviceId device,
            int participant,
            size_t required_row_capacity,
            std::optional<DeviceId> cpu_canonical_route_gpu_consumer =
                std::nullopt);
        /**
         * @brief Return one serial-family host packet arena for a participant.
         *
         * A rank batch must retain every participant packet concurrently, but
         * transformer layers and graph roles are orchestrator-serialized. One
         * arena per participant therefore gives each endpoint independent
         * storage while avoiding capacity-wide allocation per layer.
         *
         * @param graph_device Continuation graph device used to resolve the
         *        immutable maximum activation-row admission.
         * @param participant Stable global overlay participant id.
         * @return Model-lifetime fixed-capacity host packet workspace.
         */
        std::shared_ptr<MoEOverlayCollectiveWorkspace>
        overlayProtocolWorkspaceForParticipant(
            DeviceId graph_device,
            int participant,
            MoEOverlayReturnLayout return_layout);
        /**
         * @brief Return the shared direct MPI transport for one remote rank group.
         *
         * The group is immutable and sorted. All layers and serial graph roles
         * reuse its fixed wire buffers; the transport's stage-sequence ledger
         * and in-flight guard reject stale or concurrent reuse.
         *
         * @param graph_device Continuation device defining row admission.
         * @param tier_index Integer-priority tier ordinal.
         * @param domain_ordinal Stable routed-domain ordinal.
         * @param source_world_rank Continuation authority rank.
         * @param target_world_rank Remote endpoint-owner rank.
         * @param participant_ids Complete rank-local participant group.
         * @param owner_map Frozen owner map shared with transaction admission.
         * @param source_participant_id Planner-selected continuation participant.
         */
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
        /**
         * @brief Return the device-local decode maintenance binding for async
         * graph-side rebalance.
         *
         * The maintenance graph runs after prefill and during decode, so it must
         * consume the domain-wide decode workspace.  It must never attach to a
         * layer-local prefill LLEP workspace, because that workspace may contain
         * an unrelated in-flight prefill transfer wave and would make decode
         * maintenance report a permanent busy window.
         */
        const GraphSideRebalanceBinding *
        findDeviceMoERebalanceMaintenanceBinding(DeviceId device) const;

    protected:
        void registerRuntimeTableHistogramSyncIfNeeded(
            const std::string &key,
            IMoERuntimeTable *table,
            MoERuntimeHistogramProducerRole histogram_producer_role);

    private:
        /** Device-free archive tests install real tables without admitting GPU work. */
        friend struct Qwen35MoEPrefixRuntimeTestPeer;

        /**
         * @brief Create this exact forward invocation's original dispatch ticket.
         *
         * WorkspaceDeclaration retains only checked geometry; no persistent
         * mapped arena is requested. Executable construction retains the same
         * per-device arena, native binding and original epoch pointer.
         * @param layer_idx Original source layer.
         * @param rows Exact physical forward row capacity.
         * @param device Original GPU publisher.
         * @param epoch Original request epoch pointer borrowed by executable graphs.
         * @return Ticket with the immutable original forward construction purpose.
         * @throws std::invalid_argument For invalid original purpose or geometry.
         */
        std::shared_ptr<MoEOverlayDispatchTicketStorage> dispatchTicketForForward(
            int layer_idx, int rows, DeviceId device,
            const DeviceMoEOverlayEpochTicket *epoch);

        /**
         * @brief Return model-lifetime mapped ticket storage for one GPU.
         *
         * All serialized transformer, prefill, verifier, and MTP graph roles on
         * the endpoint suballocate this same non-relocating arena. The method
         * freezes exact endpoint identity and prevents per-layer native host
         * registration from becoming part of graph construction.
         */
        std::shared_ptr<MappedHostTransferArena>
        mappedOverlayTicketArenaForDevice(DeviceId device);

        /**
         * @brief Retain the original serial hosted publication storage, only for the admitted CUDA root.
         * @param topology Certificate already consumed by forward selection and physical memory planning.
         * @param owners Original topology/CPU cohort source.
         * @return Stable original arena, never the storage of a different transport or rank.
         * @throws std::logic_error When the prepared store has lost the certified physical owner.
         */
        std::shared_ptr<const MoEOverlayHostedDispatchArena> hostedDispatchArenaForContinuation(
            const MoEOverlayHostedDispatchTopology &topology, const MoEExpertOwnerMap &owners);

        /** One serial owner across layers and the ordinary graph family (never shared with MTP). */
        std::shared_ptr<const MoEOverlayHostedDispatchArena> moe_hosted_dispatch_arena_;

        std::unordered_map<std::string, std::unique_ptr<MoERuntimeTable>> moe_runtime_tables_;
        /** One geometrically registered mapped ticket arena per exact GPU. */
        std::unordered_map<
            std::string,
            std::shared_ptr<MappedHostTransferArena>>
            moe_mapped_ticket_arenas_;
        /**
         * @brief One request-epoch RCU arena per serial GPU graph family.
         *
         * Durable main decode, grouped verification, ordinary prefill, every
         * MTP depth, and current-batch LLEP bind their runtime layers to the
         * same request ticket address. The LLEP child first reads the pinned
         * main bank, then may publish a private transient override bank after
         * transfer apply; request reset clears that override. The orchestrator
         * acquires and releases the durable reader around the complete
         * transaction, so maintenance may prepare and publish the peer bank
         * without splitting a speculative chain.
         */
        std::unordered_map<
            std::string,
            std::shared_ptr<DeviceMoEOverlayEpochArena>>
            moe_overlay_epoch_arenas_;
        /**
         * @brief Per-device transient route scratch shared by serial graph roles.
         *
         * Main prefill, grouped verifier, and every MTP sidecar retain separate
         * runtime metadata tables, but the orchestrator orders their execution.
         * Their transient route planners therefore bind one largest-participant
         * arena per device instead of multiplying scratch by layer and depth.
         */
        std::unordered_map<
            std::string,
            std::shared_ptr<DeviceMoESerialRouteScratchArena>>
            moe_serial_route_scratch_arenas_;
        /**
         * @brief One compact sparse-route arena per local device/participant serial family.
         *
         * This is separate from route-planner scratch: it owns host-visible
         * compact hidden/input/output tensors used at heterogeneous manual
         * boundaries.  The owner key excludes layer and graph role only after
         * serial-family ordering has made that reuse safe.
         */
        std::unordered_map<
            std::string,
            std::shared_ptr<MoELocalExpertSerialBufferArena>>
            moe_serial_local_expert_buffer_arenas_;
        /** One fixed host packet family per logical sparse endpoint. */
        std::unordered_map<
            std::string,
            std::shared_ptr<MoEOverlayCollectiveWorkspace>>
            moe_serial_overlay_protocol_workspaces_;
        /** One fixed direct-MPI wire family per tier/domain/rank participant group. */
        std::unordered_map<
            std::string,
            std::shared_ptr<IMoEOverlayRankBatchTransport>>
            moe_overlay_rank_batch_transports_;
        std::unordered_map<std::string, std::shared_ptr<DeviceMoETransferSlotDirectory>> moe_transfer_slot_directories_;
        std::unordered_map<std::string, std::shared_ptr<DeviceMoERebalanceTransferState>> moe_rebalance_transfer_states_;
        std::unordered_map<std::string, GraphSideRebalanceBinding> moe_graph_rebalance_bindings_;
        std::unordered_set<std::string> moe_runtime_histogram_sync_keys_;
        /**
         * @brief One-shot graph regime requested by portable prefix restoration.
         *
         * This is graph-construction policy, not a host mirror of live placement.
         * The actual desired transfers live in each runtime table's persistent
         * device scratch. The flag remains set until a successful dedicated
         * graph executes all layer-local rehydration transactions.
         */
        bool prefix_runtime_device_rehydration_pending_ = false;

        struct FFNBuildContext;
        /** @brief Lower the heterogeneous/tiered ExpertOverlay branch of buildFFNGraphForLayer. */
        void buildFFNExpertOverlayBranch(FFNBuildContext &ctx);
        /** @brief Lower shared-expert FFN, combine, residual, and diagnostics for buildFFNGraphForLayer. */
        void buildFFNSharedAndFinalizeSection(FFNBuildContext &ctx);

        /**
         * @brief Persistent one-row buffers populated by optional graph diagnostics.
         *
         * The key includes graph regime, runtime M, layer, and boundary. Reusing
         * a key across recapture preserves the destination address required by
         * CUDA/HIP graph executables while later launches overwrite the bytes
         * with the newest point-in-time row.
         */
        std::unordered_map<std::string, std::unique_ptr<FP32Tensor>>
            mirrored_layer_checkpoints_;

    };

} // namespace llaminar2
