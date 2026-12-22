/**
 * @file ParticipantGraphCore.h
 * @brief Model-neutral participant graph-builder services (composition over inheritance).
 *
 * ParticipantGraphCore owns the shared participant-local graph construction
 * machinery reused across model families (Qwen, DeepSeek-V4, NemoChonk, etc.):
 * - Frozen forward-graph template lifecycle and source immutability guards
 * - Weight, prepared-weight, and replicated-decode/MTP binding resolution
 * - BufferArena binding and base GraphResolverConfig construction
 * - Construction-only RAII scopes (ForwardInput, DecodeReplicatedDense,
 *   ForwardExecutionPhase, PrefillCollectiveRows, MirroredMTPHead, MTPKVCacheOnly)
 * - Tensor-parallel collective planning & stage builders (TPAllreduce,
 *   DisjointOwnerSlotAllreduce, NativeVocabularyAllGather / GlobalAllGather)
 * - Final-projection policy, LM-head row selection, MTP verifier outcome,
 *   shifted-MTP prefill transaction, terminal hidden/logits publication, and
 *   inference transaction sealing
 * - Parameterized full / partial / unified-PP / schema / embedding / LM-head
 *   forward graph shells driven by typed model hooks (`ParticipantForwardHooks`)
 *
 * Models compose `ParticipantGraphCore` directly (or delegate from a family
 * base) while owning their own schema, config builder, attention/FFN or
 * persistent megakernel trunk, and residual/hyper-connection semantics.
 */
#pragma once

#include "../GraphTypes.h"
#include "../../backends/DeviceId.h"
#include "../../config/TPDomain.h"
#include "../../config/TensorParallelConfig.h"
#include "../../execution/compute_stages/ComputeStages.h"
#include "../../execution/compute_stages/StageValueBindings.h"
#include "../../execution/compute_stages/stages/TPAllreduceStage.h"
#include "../../execution/config/ExecutionPolicy.h"
#include "../../execution/config/RuntimeConfig.h"
#include "../../execution/local_execution/device/DeviceContext.h"
#include "../../execution/local_execution/graph/DeviceGraphExecutor.h"
#include "../../execution/local_execution/graph/GraphResolver.h"
#include "../../execution/local_execution/graph/IGraphBuilder.h"
#include "../../loaders/ModelContext.h"
#include "../../memory/BufferArena.h"
#include "../../tensors/TensorFactory.h"
#include "../../tensors/Tensors.h"
#include "../../utils/MPIContext.h"

#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace llaminar2
{
    class ITensorGemm;

    /** @brief Exact construction shape; early source publication requires an authenticated local root. */
    enum class ParticipantInvocationShape
    {
        FullLocal,
        Partial,
        UnifiedPipeline
    };

    /** @brief Stack-owned graph construction handoff; never retained as live model/request state. */
    class ParticipantModelInvocationPrefix
    {
    public:
        virtual ~ParticipantModelInvocationPrefix() = default;
        /** @return Explicit prefix terminal, or empty when this model has none. */
        virtual std::string terminal() const { return {}; }
        /** @brief Reject a completed graph that left an issued frame unconsumed. */
        virtual void requireConsumed() const {}
    };

    /** @brief Original participant and producer frontiers for a newly merged layer. */
    struct ParticipantLayerComposition
    {
        int layer = 0;                          ///< Absolute model layer that owns both fragments.
        DeviceId device;                        ///< Execution participant chosen for this layer.
        const std::string &input_boundary;      ///< Preceding producer, empty at graph entry.
        const std::string &attention_terminal;  ///< Original attention-to-FFN join.
        const std::string &ffn_terminal;        ///< Original completion of the composed residual branch.
    };

    /** @brief The physical LM-head input and its exact graph producer. */
    struct ParticipantTerminalHeadInput
    {
        TensorBase *rows = nullptr;  ///< Normalized or selected arena-owned rows, never newly allocated here.
        std::string producer;        ///< Last stage that publishes the selected view.
    };

    /**
     * @brief Typed callbacks supplied by a model graph builder to the shared forward shell.
     *
     * Keeps all model-specific topology decisions (custom megakernel trunk,
     * attention/FFN subgraphs, residual trunk expansion, terminal head readout,
     * post-layer/post-graph lowering, diagnostic checkpoints, and explicit
     * verifier LM-head arithmetic) outside the shared participant engine.
     */
    struct ParticipantForwardHooks
    {
        /// Owning IGraphBuilder for shifted-MTP sidecar graph construction and schema queries.
        IGraphBuilder *owner = nullptr;

        /// Optional: custom persistent-megakernel trunk + final norm (replaces per-layer loop).
        std::function<std::optional<std::string>(
            ComputeGraph &graph,
            const ForwardInput &input,
            TensorBase *embed_output,
            const std::string &prev_node,
            int total_tokens,
            DeviceId device)>
            build_custom_trunk_and_final_norm;

        /// Per-layer attention subgraph builder (used when build_custom_trunk_and_final_norm is absent).
        std::function<ComputeGraph(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            IKVCache *kv_cache,
            const int *position_ids,
            DeviceId device,
            const std::vector<int> *sequence_lengths,
            const void *position_ids_device,
            const int32_t *sequence_lengths_device)>
            build_attention;

        /// Per-layer FFN subgraph builder (used when build_custom_trunk_and_final_norm is absent).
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
            build_ffn;

        /// Optional: override compute-width embedding destination (e.g., QFN_EMBEDDING_ROWS).
        std::function<TensorBase *(TensorBase *ordinary_trunk)> embedding_destination;
        /// Optional: override Arena BufferId for embedding output (defaults to HIDDEN_STATE).
        std::function<BufferId()> embedding_buffer_id;

        /// Optional: expand embedding into a wider residual trunk after embedding/allreduce.
        std::function<std::string(
            ComputeGraph &graph,
            TensorBase *embedding,
            TensorBase *trunk,
            const std::string &dependency,
            int rows,
            DeviceId device)>
            add_embedding_trunk_expansion;

        /// Optional: custom final-norm stage (e.g., branch head read); defaults to RMSNorm.
        std::function<std::string(
            ComputeGraph &graph,
            TensorBase *hidden,
            TensorBase *normalized_out,
            const std::string &prev_node,
            int total_tokens,
            DeviceId device,
            BufferId input_buffer_id,
            const int32_t *sequence_lengths_device)>
            add_final_norm;

        /// Optional: custom terminal head input (norm + row select); defaults to standard path.
        std::function<ParticipantTerminalHeadInput(
            ComputeGraph &graph,
            const ForwardInput &input,
            const std::string &upstream,
            DeviceId device)>
            add_terminal_head_input;

        /// Optional: custom standalone LM-head pre-norm stage (defaults to in-place RMSNorm).
        std::function<std::pair<TensorBase *, BufferId>(
            ComputeGraph &graph,
            TensorBase *hidden_states,
            TensorBase *norm_gamma,
            int total_tokens,
            DeviceId device)>
            add_standalone_lm_head_norm;

        /// Optional: trim terminal layer attention->FFN boundary to one live row.
        std::function<std::optional<std::string>(
            ComputeGraph &graph,
            const ForwardInput &input,
            int layer,
            const std::string &attn_last,
            int total_tokens,
            DeviceId device)>
            maybe_trim_terminal_layer_prefill;

        /// Optional: invocation-prefix producer before embedding / layers.
        std::function<std::unique_ptr<ParticipantModelInvocationPrefix>(
            ComputeGraph &graph,
            const ForwardInput &input,
            DeviceId device,
            ParticipantInvocationShape shape)>
            add_model_invocation_prefix;

        /// Optional: per-layer input stage before attention.
        std::function<std::string(
            ComputeGraph &graph,
            const ForwardInput &input,
            int layer,
            DeviceId device,
            const std::string &dependency,
            ParticipantModelInvocationPrefix &prefix)>
            add_model_layer_input;

        /// Optional: per-layer post-composition lowering hook.
        std::function<void(ComputeGraph &graph, const ParticipantLayerComposition &composition)>
            post_layer_composition;

        /// Optional: whole-graph post-composition lowering hook.
        std::function<void(
            ComputeGraph &graph,
            const ForwardInput &input,
            DeviceId device,
            int first_layer,
            int last_layer_exclusive)>
            post_forward_graph_composition;

        /// Optional: diagnostic checkpoint after embedding / embedding_allreduce.
        std::function<std::string(
            ComputeGraph &graph,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device)>
            maybe_add_embedding_diagnostic_checkpoints;

        /// Optional: diagnostic checkpoints around final norm.
        std::function<std::string(
            ComputeGraph &graph,
            const std::string &boundary,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device)>
            maybe_add_final_norm_diagnostic_checkpoint;

        /// Explicit typed override for decode-equivalent grouped verifier LM-head arithmetic.
        bool force_decode_equivalent_verifier_lm_head = false;
    };

    /**
     * @brief Non-polymorphic model-neutral participant graph engine.
     */
    class ParticipantGraphCore
    {
    public:
        /**
         * @brief Immutable views of the original already-prepared layer sources.
         */
        struct ForwardGraphRecipe
        {
            DeviceId device;
            const ModelWeightBindings *primary = nullptr;
            const ModelWeightBindings *replicated_dense = nullptr;
            const ModelWeights *legacy = nullptr;
        };

        using ModelInvocationShape = ParticipantInvocationShape;
        using ModelInvocationPrefix = ParticipantModelInvocationPrefix;
        using LayerComposition = ParticipantLayerComposition;
        using TerminalHeadInput = ParticipantTerminalHeadInput;

        ParticipantGraphCore(std::shared_ptr<ModelContext> model_ctx,
                             std::shared_ptr<IMPIContext> mpi_ctx,
                             const GraphConfig &config);

        ParticipantGraphCore(const GraphConfig &config,
                             std::shared_ptr<IMPIContext> mpi_ctx = nullptr);

        ~ParticipantGraphCore() = default;

        ParticipantGraphCore(const ParticipantGraphCore &) = delete;
        ParticipantGraphCore &operator=(const ParticipantGraphCore &) = delete;

        // =====================================================================
        // Configuration & Lifecycle
        // =====================================================================

        const GraphConfig &config() const { return config_; }
        GraphConfig &mutableConfig() { return config_; }

        void prepareForwardGraphTemplate(DeviceId device);
        [[nodiscard]] PreparedGraphTemplateStats forwardGraphTemplateStats() const;
        void requireUnpreparedForwardSource(const char *operation) const;
        [[nodiscard]] const ForwardGraphRecipe *preparedForwardRecipe() const noexcept;
        void beginForwardGraphSpecialization(DeviceId device);

        void setPipelineConfig(std::shared_ptr<PipelineConfig> pipeline_config)
        {
            requireUnpreparedForwardSource("setPipelineConfig");
            config_.pipeline_config = std::move(pipeline_config);
        }

        void setPPContext(int from_stage, int to_stage, ILocalPPContext *pp_ctx)
        {
            requireUnpreparedForwardSource("setPPContext");
            config_.pp_contexts[{from_stage, to_stage}] = pp_ctx;
        }

        void setTPContext(const std::string &domain_name, ITPContext *tp_ctx)
        {
            requireUnpreparedForwardSource("setTPContext");
            config_.domain_tp_contexts[domain_name] = tp_ctx;
        }

        void setWeights(const ModelWeights &weights)
        {
            requireUnpreparedForwardSource("setWeights");
            weights_ = weights;
        }

        void setWeightBindings(const ModelWeightBindings &bindings)
        {
            requireUnpreparedForwardSource("setWeightBindings");
            weight_bindings_ = bindings;
        }

        void setDecodeReplicatedDenseWeightBindings(const ModelWeightBindings &bindings)
        {
            requireUnpreparedForwardSource("setDecodeReplicatedDenseWeightBindings");
            decode_replicated_dense_weight_bindings_ = bindings;
        }

        void setBuffers(const ModelBuffers &buffers) { buffers_ = buffers; }
        void setArena(BufferArena *arena);

        void setPreparedWeightStore(PreparedWeightStore *store)
        {
            if (prepared_weight_store_ != store)
                requireUnpreparedForwardSource("setPreparedWeightStore");
            prepared_weight_store_ = store;
        }

        void setCPUCurrentBatchLLEPPhysicalExecutor(
            ICPUCurrentBatchLLEPPhysicalExecutor *executor)
        {
            cpu_current_batch_llep_executor_ = executor;
        }

        bool setComputeAllPositionLogits(bool enabled)
        {
            config_.compute_all_position_logits = enabled;
            return true;
        }

        bool setGroupedMTPVerifier(bool enabled)
        {
            config_.grouped_mtp_verifier = enabled;
            return true;
        }

        bool setMTPVerifierOutcomeGraphMode(MTPVerifierOutcomeGraphMode mode)
        {
            config_.mtp_verifier_outcome_graph_mode = mode;
            return true;
        }

        bool setMTPVerifierOutcomeGraphBinding(const MTPVerifierOutcomeGraphBinding &binding)
        {
            config_.mtp_verifier_outcome_graph_binding = binding;
            return true;
        }

        bool setLiveMTPRequestBatchCondition(bool enabled)
        {
            config_.live_mtp_request_batch_condition = enabled;
            return true;
        }

        bool setComputeRowIndexedAllPositionLogits(bool enabled, int row_count)
        {
            const int max_rows = resolveMTPMaxTargetQueryRows(config_.mtp);
            if (enabled && (row_count <= 0 || row_count > max_rows))
                return false;
            if (enabled &&
                !config_.row_indexed_logits_selected_rows.empty() &&
                static_cast<int>(config_.row_indexed_logits_selected_rows.size()) != row_count)
            {
                return false;
            }
            config_.compute_row_indexed_logits = enabled;
            config_.row_indexed_logits_row_count = enabled ? row_count : 0;
            if (!enabled)
                config_.row_indexed_logits_selected_rows.clear();
            return true;
        }

        bool setRowIndexedAllPositionLogitRows(const std::vector<int> &selected_rows)
        {
            if (!selected_rows.empty() &&
                config_.compute_row_indexed_logits &&
                static_cast<int>(selected_rows.size()) != config_.row_indexed_logits_row_count)
            {
                return false;
            }
            config_.row_indexed_logits_selected_rows = selected_rows;
            return true;
        }

        void setModelContext(std::shared_ptr<IModelContext> model_ctx);
        void setTensorFactory(TensorFactory *factory) { tensor_factory_ = factory; }
        void setSnapshotCallback(StageSnapshotCallback callback) { snapshot_callback_ = std::move(callback); }
        const StageSnapshotCallback &getSnapshotCallback() const { return snapshot_callback_; }

        BufferArena *arena() const { return arena_; }
        PreparedWeightStore *preparedWeightStore() const { return prepared_weight_store_; }
        ICPUCurrentBatchLLEPPhysicalExecutor *cpuCurrentBatchLLEPPhysicalExecutor() const
        {
            return cpu_current_batch_llep_executor_;
        }
        const std::shared_ptr<ModelContext> &modelContext() const { return model_ctx_; }
        const std::shared_ptr<IMPIContext> &mpiContext() const { return mpi_ctx_; }
        const ModelWeights &weights() const { return weights_; }
        const ModelWeightBindings &weightBindings() const { return weight_bindings_; }
        const ModelWeightBindings &decodeReplicatedDenseWeightBindings() const
        {
            return decode_replicated_dense_weight_bindings_;
        }
        const ModelBuffers &buffers() const { return buffers_; }
        ModelBuffers &mutableBuffers() { return buffers_; }

        int numLayers() const { return config_.n_layers; }
        int hiddenDim() const { return config_.residualWidth(); }
        bool isInitialized() const
        {
            return weight_bindings_.get_layer_weights != nullptr || weights_.get_layer_weights != nullptr;
        }

        GraphResolverConfig getResolverConfig(int seq_len) const;
        TensorContext buildTensorContext() const;
        static std::vector<int> buildPositionIds(int seq_len, int batch_size, int offset);

        // =====================================================================
        // Construction-Only RAII Scopes
        // =====================================================================

        class ForwardInputConstructionScope final
        {
        public:
            ForwardInputConstructionScope(ParticipantGraphCore &owner, const ForwardInput &input)
                : owner_(owner), previous_(owner.forward_input_construction_),
                  previous_slots_(owner.host_request_kv_slots_),
                  previous_lengths_(owner.host_request_real_lengths_)
            {
                // Compute both snapshots before mutating the owner: an
                // allocation failure must leave an enclosing construction intact.
                std::vector<int> slots, lengths;
                if (input.device.is_cpu() && input.request_kv_slots &&
                    input.request_kv_slots->size() == static_cast<std::size_t>(input.batch_size))
                    slots = *input.request_kv_slots;
                if (input.device.is_cpu() && input.batch_size > 1 && input.sequence_lengths &&
                    input.execution_role == ForwardExecutionRole::MainInference &&
                    input.sequence_lengths->size() == static_cast<std::size_t>(input.batch_size))
                    lengths = *input.sequence_lengths;
                owner_.host_request_kv_slots_ = std::move(slots);
                owner_.host_request_real_lengths_ = std::move(lengths);
                owner_.forward_input_construction_ = &input;
            }
            ~ForwardInputConstructionScope()
            {
                owner_.forward_input_construction_ = previous_;
                owner_.host_request_kv_slots_ = std::move(previous_slots_);
                owner_.host_request_real_lengths_ = std::move(previous_lengths_);
            }
            ForwardInputConstructionScope(const ForwardInputConstructionScope &) = delete;
            ForwardInputConstructionScope &operator=(const ForwardInputConstructionScope &) = delete;

        private:
            ParticipantGraphCore &owner_;
            const ForwardInput *previous_;
            std::vector<int> previous_slots_;
            std::vector<int> previous_lengths_;
        };

        class DecodeReplicatedDenseScope
        {
        public:
            DecodeReplicatedDenseScope(
                ParticipantGraphCore &owner,
                int total_tokens,
                bool force_replicated_dense = false);
            ~DecodeReplicatedDenseScope();

            DecodeReplicatedDenseScope(const DecodeReplicatedDenseScope &) = delete;
            DecodeReplicatedDenseScope &operator=(const DecodeReplicatedDenseScope &) = delete;

        private:
            ParticipantGraphCore &owner_;
            bool previous_;
            bool previous_mtp_dense_;
            bool previous_attention_;
            bool previous_embedding_;
            bool previous_mtp_head_;
        };

        class ForwardExecutionPhaseScope
        {
        public:
            ForwardExecutionPhaseScope(
                ParticipantGraphCore &owner,
                ForwardExecutionPhase phase);
            ~ForwardExecutionPhaseScope();

            ForwardExecutionPhaseScope(const ForwardExecutionPhaseScope &) = delete;
            ForwardExecutionPhaseScope &operator=(const ForwardExecutionPhaseScope &) = delete;

        private:
            ParticipantGraphCore &owner_;
            std::optional<ForwardExecutionPhase> previous_;
        };

        class PrefillCollectiveRowsScope final
        {
        public:
            PrefillCollectiveRowsScope(ParticipantGraphCore &owner, const ForwardInput &input);
            ~PrefillCollectiveRowsScope();
            PrefillCollectiveRowsScope(const PrefillCollectiveRowsScope &) = delete;
            PrefillCollectiveRowsScope &operator=(const PrefillCollectiveRowsScope &) = delete;

        private:
            ParticipantGraphCore &owner_;
            std::optional<DeviceRowRange> previous_;
        };

        class MirroredMTPHeadScope
        {
        public:
            MirroredMTPHeadScope(ParticipantGraphCore &owner, bool active);
            ~MirroredMTPHeadScope();

            MirroredMTPHeadScope(const MirroredMTPHeadScope &) = delete;
            MirroredMTPHeadScope &operator=(const MirroredMTPHeadScope &) = delete;

        private:
            ParticipantGraphCore &owner_;
            bool previous_;
        };

        class MTPKVCacheOnlyScope
        {
        public:
            MTPKVCacheOnlyScope(ParticipantGraphCore &owner, bool active);
            ~MTPKVCacheOnlyScope();

            MTPKVCacheOnlyScope(const MTPKVCacheOnlyScope &) = delete;
            MTPKVCacheOnlyScope &operator=(const MTPKVCacheOnlyScope &) = delete;

        private:
            ParticipantGraphCore &owner_;
            bool previous_;
        };

        // =====================================================================
        // Invocation Row Authority & Weight / Policy Services
        // =====================================================================

        const ForwardInput &modelForwardInput() const;
        const ForwardInput *activeForwardInputConstruction() const noexcept { return forward_input_construction_; }
        const std::optional<ForwardExecutionPhase> &forwardExecutionPhase() const noexcept { return forward_execution_phase_; }
        bool mtpKVCacheOnlyGraphActive() const noexcept { return mtp_kv_cache_only_graph_active_; }
        StageRows modelExtensionRows(int capacity, DeviceId device) const;
        DeviceRowRange singleRequestProjectionQueryRows(int capacity, DeviceId device) const;
        std::optional<DeviceRowRange> projectionVerifierRows(
            DeviceId device, int seq_len, int batch_size, const int32_t *lengths) const;
        std::optional<DeviceRowRange> prefillCollectiveRows(DeviceId device, int rows) const;

        bool hasLayerWeightSource() const;
        bool hasDecodeReplicatedDenseWeightSource() const;
        std::string describeDecodeReplicatedDenseBindingState() const;
        bool useDecodeReplicatedDenseWeights() const;
        bool useReplicatedMTPSidecarDenseWeights() const;
        bool hasDecodeMirroredEmbeddingWeightSource() const;
        bool useDecodeMirroredEmbeddingWeights() const;
        bool hasMirroredMTPHeadWeightSource() const;
        const HyperConnectionWeights<const WeightBinding *> &modelHyperConnectionHeadBindings() const;
        bool mirroredMTPHeadConfigured() const;
        bool mirroredMTPHeadActiveForProjectedRows(int total_tokens) const;
        bool useMirroredMTPHeadWeights() const;
        bool useFullVocabEmbeddingForCurrentGraph() const;
        bool usesVocabParallelEmbeddingForCurrentGraph() const;
        int embeddingVocabOffsetForCurrentGraph(DeviceId device) const;
        bool useReplicatedAttentionStateWeights() const;
        bool forwardPhaseAllowsDecodeTopology() const noexcept;
        bool denseDecodeReplicatedActiveForTokens(int total_tokens) const;
        bool prefixRuntimeRehydrationGraphActive() const noexcept
        {
            return prefix_runtime_rehydration_graph_active_;
        }
        bool denseDecodeMirroredEmbeddingActiveForTokens(int total_tokens) const;
        bool replicatedAttentionStateActiveForTokens(int total_tokens) const;
        bool denseTPAllreduceEnabledForCurrentGraph() const;
        bool attentionTPAllreduceEnabledForCurrentGraph() const;
        bool useColumnParallelLMHeadForGraph(TensorBase *logits_local) const;
        bool needsPhaseSplitPrefillKVCacheHandoff(
            int total_tokens,
            IKVCache *kv_cache,
            DeviceId device) const;

        LayerWeightBindings layerWeightBindingsForGraph(int layer_idx) const;
        LayerWeights layerWeightsForGraph(int layer_idx) const;
        TensorBase *modelEmbeddingTable() const;
        TensorBase *modelFinalNorm() const;
        TensorBase *modelLMHead() const;
        TensorBase *modelLMHeadForGraph(bool column_parallel) const;
        const WeightBinding *modelEmbeddingBinding() const;
        const WeightBinding *modelFinalNormBinding() const;
        const WeightBinding *modelLMHeadBinding() const;
        const WeightBinding *modelLMHeadBindingForGraph(bool column_parallel) const;
        std::optional<PreparedWeightRef> preparedRefForGraphWeight(
            const WeightBinding *binding,
            DeviceId device) const;

        bool hasActiveExpertMask(const std::vector<bool> &expert_mask) const;
        std::string describeMissingExpertGemmEngine(
            int num_experts,
            const std::vector<bool> &expert_mask,
            const std::vector<ITensorGemm *> &gate_gemm,
            const std::vector<ITensorGemm *> &up_gemm,
            const std::vector<ITensorGemm *> &down_gemm) const;
        [[noreturn]] void failMissingGpuExpertGemmEngines(
            DeviceId device,
            int layer_idx,
            const std::string &reason) const;

        // =====================================================================
        // Final Projection & Collective Services
        // =====================================================================

        enum class FinalNormSource
        {
            ModelOutputNorm,
            MTPSidecarNorm,
        };

        enum class FinalHeadPolicy
        {
            PrimaryColumnParallel,
            PrimaryFullVocabulary,
            DecodeReplicatedFullVocabulary,
            MirroredMTPFullVocabulary,
        };

        struct FinalProjectionPolicyRequest
        {
            FinalNormSource norm_source = FinalNormSource::ModelOutputNorm;
            TensorBase *mtp_norm = nullptr;
            TensorBase *full_vocab_output = nullptr;
            TensorBase *column_parallel_output = nullptr;
            int total_tokens = 1;
            bool force_full_vocabulary_head = false;
            bool compute_all_positions = false;
        };

        struct FinalProjectionPolicy
        {
            FinalNormSource norm_source = FinalNormSource::ModelOutputNorm;
            FinalHeadPolicy head_policy = FinalHeadPolicy::PrimaryFullVocabulary;
            TensorBase *norm_gamma = nullptr;
            TensorBase *lm_head_weight = nullptr;
            const WeightBinding *lm_head_binding = nullptr;
            TensorBase *lm_head_output = nullptr;
            int lm_head_vocab_size = 0;
            int serial_equivalent_partition_width = 0;
            bool column_parallel = false;
            MTPTerminalLogitsCollective logits_collective = MTPTerminalLogitsCollective::None;
        };

        FinalProjectionPolicy resolveFinalProjectionPolicy(
            const FinalProjectionPolicyRequest &request) const;
        int serialEquivalentLMHeadPartitionWidth(bool column_parallel) const;
        int serialEquivalentLMHeadPartitionWidth(bool column_parallel, FinalHeadPolicy head_policy) const;
        MTPTerminalLogitsCollective terminalLogitsCollective(bool column_parallel) const;

        struct TerminalLogitsCollectiveRequest
        {
            MTPTerminalLogitsCollective collective = MTPTerminalLogitsCollective::None;
            TensorBase *local_logits = nullptr;
            TensorBase *full_logits = nullptr;
            DeviceRowRange rows = DeviceRowRange::fullyActive(1);
            BufferId input_id = BufferId::LOGITS_LOCAL;
            BufferId output_id = BufferId::LOGITS;
            DeviceId device = DeviceId::cpu();
            std::string stage_name;
            bool compact_shard_argmax = false;
            bool compact_shard_argmax_top2 = false;
        };

        std::string addTerminalLogitsCollectiveToGraph(
            ComputeGraph &graph,
            const std::string &dependency_node,
            const TerminalLogitsCollectiveRequest &request) const;

        TensorBase *graphLMHeadOutput(bool column_parallel) const;

        struct TPAllreducePlan
        {
            TPAllreduceArithmeticPolicy arithmetic_policy =
                TPAllreduceArithmeticPolicy::NativeCollective;
            std::string transport_precision;
        };

        const TPDomain *getDomainForLayer(int layer_idx, bool is_attention) const;
        bool needsTPAllreduce() const;
        [[nodiscard]] TPAllreducePlan resolveTPAllreducePlan(
            const TensorBase *buffer,
            size_t count,
            DeviceId device,
            const std::optional<std::string> &precision_override,
            std::optional<ForwardExecutionPhase> phase_override = std::nullopt) const;

        std::unique_ptr<IComputeStage> createTPAllreduceStage(
            TensorBase *buffer,
            size_t count,
            DeviceId device,
            int layer_idx,
            bool is_attention,
            const std::string &stage_name = "",
            std::optional<BufferId> tensor_buffer_id = std::nullopt,
            std::vector<TPAllreduceSidebandWorkspaceBinding> sideband_workspace_bindings = {},
            std::optional<std::string> precision_override = std::nullopt,
            std::optional<NativeAllreduceRequestRows> request_rows = std::nullopt,
            std::optional<ForwardExecutionPhase> phase_override = std::nullopt) const;

        std::unique_ptr<IComputeStage> createDisjointOwnerSlotAllreduceStage(
            TensorBase *buffer,
            size_t count,
            DeviceId device,
            const std::string &stage_name,
            std::optional<BufferId> tensor_buffer_id = std::nullopt,
            std::vector<TPAllreduceSidebandWorkspaceBinding> sideband_workspace_bindings = {}) const;

        // =====================================================================
        // Terminal Publication & Parameterized Forward Graph Shell
        // =====================================================================

        HiddenStateRowsSelectStage::DeviceRowIndexSource resolveLMHeadDeviceRowIndexSource(
            bool has_request_sequence_lengths) const;

        TensorBase *maybeAddLMHeadRowSelect(
            ComputeGraph &graph,
            const std::string &dependency_node,
            TensorBase *final_norm_output,
            int total_tokens,
            int real_seq_len,
            int bucket_seq_len,
            DeviceId device,
            std::string &dependency_out,
            const int32_t *request_sequence_lengths_device = nullptr,
            int request_row_stride = 0,
            BufferId input_buffer_id = BufferId::NORMALIZED) const;

        std::string addFinalNormToGraph(
            ComputeGraph &graph,
            TensorBase *hidden,
            TensorBase *normalized_out,
            const std::string &prev_node,
            int seq_len,
            DeviceId device,
            BufferId input_buffer_id = BufferId::HIDDEN_STATE,
            const int32_t *sequence_lengths_device = nullptr,
            const ParticipantForwardHooks *hooks = nullptr) const;

        [[nodiscard]] TerminalHeadInput addStandardTerminalHeadInputToGraph(
            ComputeGraph &graph,
            const ForwardInput &input,
            const std::string &upstream,
            DeviceId device,
            const ParticipantForwardHooks *hooks = nullptr) const;

        std::string addMTPVerifierOutcomeToGraph(
            ComputeGraph &graph,
            const std::string &dependency_node,
            TensorBase *logits,
            int verifier_row_count,
            DeviceId device) const;

        void sealInferenceTransactionGraph(
            ComputeGraph &graph,
            const std::string &terminal_node) const;

        std::string maybeAddShiftedMTPPrefillTransaction(
            ComputeGraph &graph,
            const ForwardInput &input,
            const std::string &dependency_node,
            DeviceId device,
            IGraphBuilder *owner) const;

        std::string maybeAddMTPMainTerminalHiddenPublication(
            ComputeGraph &graph,
            const ForwardInput &input,
            const std::string &dependency_node,
            DeviceId device) const;

        TensorBase *canonicalMainLogitsDestination(
            const ForwardInput &input,
            bool column_parallel) const;

        std::string maybeAddMTPMainTerminalLogitsPublication(
            ComputeGraph &graph,
            const ForwardInput &input,
            const std::string &dependency_node,
            DeviceId device,
            bool column_parallel,
            bool all_positions) const;

        ComputeGraph buildForwardGraph(
            const ForwardInput &input,
            ForwardOutput &output,
            const ParticipantForwardHooks &hooks);

        ComputeGraph buildFullForwardGraph(
            const ForwardInput &input,
            ForwardOutput &output,
            const ParticipantForwardHooks &hooks);

        ComputeGraph buildPartialForwardGraph(
            const ForwardInput &input,
            ForwardOutput &output,
            int first_layer,
            int last_layer,
            bool has_embedding,
            bool has_lm_head,
            const ParticipantForwardHooks &hooks);

        ComputeGraph buildUnifiedPipelineGraph(
            const ForwardInput &input,
            ForwardOutput &output,
            const ParticipantForwardHooks &hooks);

        ComputeGraph buildLayerGraph(
            const LayerContext &ctx,
            const ParticipantForwardHooks &hooks);

        ComputeGraph buildForwardGraphFromSchema(
            const ForwardInput &input,
            ForwardOutput &output,
            const ParticipantForwardHooks &hooks);

        ComputeGraph buildEmbeddingGraph(
            const ForwardInput &input,
            TensorBase *output_hidden,
            const ParticipantForwardHooks &hooks);

        ComputeGraph buildTransformerLayersGraph(
            TensorBase *input_hidden,
            IKVCache *kv_cache,
            const int *position_ids,
            const void *position_ids_device,
            DeviceId device);

        ComputeGraph buildLayerPlaceholderGraph(
            int layer_idx,
            TensorBase *input_hidden,
            IKVCache *kv_cache,
            const int *position_ids,
            const void *position_ids_device,
            DeviceId device);

        ComputeGraph buildLMHeadGraph(
            TensorBase *hidden_states,
            TensorBase *output_logits,
            int total_tokens,
            DeviceId device,
            TensorBase *logits_local,
            const ParticipantForwardHooks &hooks);

    protected:
        PreparedGraphTemplate<ForwardGraphRecipe> forward_graph_template_;
        GraphConfig config_;
        std::shared_ptr<ModelContext> model_ctx_;
        std::shared_ptr<IMPIContext> mpi_ctx_;
        TensorFactory *tensor_factory_ = nullptr;
        BufferArena *arena_ = nullptr;
        PreparedWeightStore *prepared_weight_store_ = nullptr;
        ICPUCurrentBatchLLEPPhysicalExecutor *cpu_current_batch_llep_executor_ = nullptr;
        ModelWeights weights_;
        ModelWeightBindings weight_bindings_;
        ModelWeightBindings decode_replicated_dense_weight_bindings_;
        ModelBuffers buffers_;
        StageSnapshotCallback snapshot_callback_;
        bool decode_replicated_dense_graph_active_ = false;
        bool mtp_replicated_dense_graph_active_ = false;
        bool replicated_attention_state_graph_active_ = false;
        bool decode_mirrored_embedding_graph_active_ = false;
        bool mtp_mirrored_lm_head_graph_active_ = false;
        bool mtp_kv_cache_only_graph_active_ = false;
        bool prefix_runtime_rehydration_graph_active_ = false;
        std::optional<ForwardExecutionPhase> forward_execution_phase_;
        const ForwardInput *forward_input_construction_ = nullptr;
        std::optional<DeviceRowRange> prefill_collective_rows_;
        /** @brief Real per-request lengths of the CPU host-token batch being built. */
        std::vector<int> host_request_real_lengths_;
        /** @brief KV sequence of each request row of the CPU serving forward being built. */
        std::vector<int> host_request_kv_slots_;
        /** P2 grouped pooled decode: ALL rows project logits (never last-row-only). */
        bool pooled_group_decode_active_ = false;
    };

} // namespace llaminar2
