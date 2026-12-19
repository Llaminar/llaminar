/**
 * @file QwenGraphBase.h
 * @brief Common base class for all Qwen-family compute graph builders
 * @author David Sanftenberg
 * @date January 2026
 *
 * QwenGraphBase extracts the shared graph-building infrastructure from QwenStandardGraph.
 * All Qwen-family models (Qwen2, Qwen3, Qwen3.5) inherit from this base class
 * rather than from each other, promoting a clean separation of model-specific
 * attention implementations from shared transformer infrastructure.
 *
 * The hierarchy is:
 *   IGraphBuilder (pure interface)
 *   └── QwenGraphBase (shared Qwen infrastructure)
 *       ├── QwenStandardGraph (standard multi-head attention)
 *       └── Qwen35Graph (hybrid GDN + full attention)
 *
 * Shared infrastructure includes:
 * - Full, partial, and unified forward graph construction
 * - Embedding, transformer layers, and LM head graph building
 * - FFN (SwiGLU) graph building
 * - Arena/buffer management and weight resolution
 * - TP allreduce stage creation and domain routing
 * - Schema-based graph resolution support
 *
 * Model-specific (pure virtual):
 * - architectureName() — model identifier string
 * - getSchema() — declarative GraphSchema
 * - buildAttentionGraph() — attention block (QKV→RoPE→attn→Wo vs GDN)
 */

#pragma once

#include "../GraphTypes.h"
#include "../../execution/local_execution/graph/DeviceGraphExecutor.h"
#include "../../execution/compute_stages/ComputeStages.h"
#include "../../execution/compute_stages/stages/PrefillProjectionArithmetic.h"
#include "../../execution/compute_stages/stages/TPAllreduceStage.h"
#include "../../execution/compute_stages/stages/AttentionConsumerBinding.h"
#include "../../execution/compute_stages/stages/qwen4exp/Qwen4ExpPredictorResidualBinding.h"
#include "../../execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "ResidualBlockRead.h"
#include "../../execution/local_execution/device/DeviceContext.h"
#include "../../execution/config/ExecutionPolicy.h"
#include "../../memory/BufferArena.h"
#include "../../execution/local_execution/graph/IGraphBuilder.h"
#include "../../execution/config/RuntimeConfig.h"
#include "../../execution/local_execution/graph/GraphResolver.h"
#include "../../backends/DeviceId.h"
#include "../../tensors/Tensors.h"
#include "../../tensors/TensorFactory.h"
#include "../../kernels/cpu/CPUKVCache.h"
#include "../../kernels/attention/AttentionExecutionPolicy.h"
#include "../../loaders/ModelContext.h"
#include "../../utils/MPIContext.h"
#include "../../config/TensorParallelConfig.h"
#include "../../config/TPDomain.h"
#include <memory>
#include <string>
#include <vector>
#include <functional>
#include <unordered_map>

namespace llaminar2
{

    // Forward declarations
    class ITensorGemm;
    class Qwen2Pipeline;

    /**
     * @brief Common base class for Qwen-family compute graph builders
     *
     * Provides shared graph-building infrastructure for all Qwen-family models.
     * Subclasses implement model-specific attention patterns and schemas.
     */
    class QwenGraphBase : public IGraphBuilder
    {
    public:
        /**
         * @brief Construct with full model context
         *
         * @param model_ctx Model context with GGUF metadata
         * @param mpi_ctx MPI context (nullptr for single-rank)
         * @param config Graph configuration
         */
        QwenGraphBase(std::shared_ptr<ModelContext> model_ctx,
                      std::shared_ptr<IMPIContext> mpi_ctx,
                      const GraphConfig &config);

        /**
         * @brief Construct for layer-level operations only
         *
         * Used when only layer-level graph building is needed,
         * without model-level operations like embedding or LM head.
         *
         * @param config Graph configuration
         * @param mpi_ctx MPI context (nullptr for single-rank)
         */
        QwenGraphBase(const GraphConfig &config,
                      std::shared_ptr<IMPIContext> mpi_ctx = nullptr);

        ~QwenGraphBase() override = default;

        // Non-copyable
        QwenGraphBase(const QwenGraphBase &) = delete;
        QwenGraphBase &operator=(const QwenGraphBase &) = delete;

        // =====================================================================
        // Pure Virtual (model-specific)
        // =====================================================================

        std::string architectureName() const override = 0;
        GraphSchema getSchema() const override = 0;

        /**
         * @brief Build attention block graph (model-specific)
         *
         * Each Qwen variant implements its own attention pattern:
         * - Qwen2/3: Standard QKV → RoPE → attention → Wo
         * - Qwen3.5: Dispatches between GDN and FA per layer
         */
        ComputeGraph buildAttentionGraph(
            const LayerWeights &layer,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            IKVCache *kv_cache,
            const int *position_ids,
            DeviceId device,
            const std::vector<int> *sequence_lengths = nullptr,
            const void *position_ids_device = nullptr,
            const int32_t *sequence_lengths_device = nullptr) override = 0;

        // =====================================================================
        // Configuration
        // =====================================================================

        const GraphConfig &config() const override { return config_; }

        /** @copydoc IGraphBuilder::prepareForwardGraphTemplate */
        void prepareForwardGraphTemplate(DeviceId device) override;
        /** @copydoc IGraphBuilder::forwardGraphTemplateStats */
        [[nodiscard]] PreparedGraphTemplateStats forwardGraphTemplateStats() const override;


        void setPipelineConfig(std::shared_ptr<PipelineConfig> pipeline_config) override
        {
            requireUnpreparedForwardSource("setPipelineConfig");
            config_.pipeline_config = std::move(pipeline_config);
        }

        void setPPContext(int from_stage, int to_stage, ILocalPPContext *pp_ctx) override
        {
            requireUnpreparedForwardSource("setPPContext");
            config_.pp_contexts[{from_stage, to_stage}] = pp_ctx;
        }

        void setTPContext(const std::string &domain_name, ITPContext *tp_ctx) override
        {
            requireUnpreparedForwardSource("setTPContext");
            config_.domain_tp_contexts[domain_name] = tp_ctx;
        }

        void setWeights(const ModelWeights &weights) override
        { requireUnpreparedForwardSource("setWeights"); weights_ = weights; }
        void setWeightBindings(const ModelWeightBindings &bindings) override
        { requireUnpreparedForwardSource("setWeightBindings"); weight_bindings_ = bindings; }
        void setDecodeReplicatedDenseWeightBindings(const ModelWeightBindings &bindings) override
        {
            requireUnpreparedForwardSource("setDecodeReplicatedDenseWeightBindings");
            decode_replicated_dense_weight_bindings_ = bindings;
        }
        void setBuffers(const ModelBuffers &buffers) override { buffers_ = buffers; }

        /**
         * @brief Set the BufferArena for arena-managed buffer resolution
         *
         * Populates buffers_ from the arena, allowing all graph-building
         * methods to use arena-allocated tensors via the existing buffers_ paths.
         */
        void setArena(BufferArena *arena) override;

        void setPreparedWeightStore(PreparedWeightStore *store) override
        {
            if (prepared_weight_store_ != store)
                requireUnpreparedForwardSource("setPreparedWeightStore");
            prepared_weight_store_ = store;
        }

        void setCPUCurrentBatchLLEPPhysicalExecutor(
            ICPUCurrentBatchLLEPPhysicalExecutor *executor) override
        {
            cpu_current_batch_llep_executor_ = executor;
        }

        bool setComputeAllPositionLogits(bool enabled) override
        {
            config_.compute_all_position_logits = enabled;
            return true;
        }

        bool setGroupedMTPVerifier(bool enabled) override
        {
            config_.grouped_mtp_verifier = enabled;
            return true;
        }

        bool setMTPVerifierOutcomeGraphMode(
            MTPVerifierOutcomeGraphMode mode) override
        {
            config_.mtp_verifier_outcome_graph_mode = mode;
            return true;
        }

        bool setMTPVerifierOutcomeGraphBinding(
            const MTPVerifierOutcomeGraphBinding &binding) override
        {
            config_.mtp_verifier_outcome_graph_binding = binding;
            return true;
        }

        bool setLiveMTPRequestBatchCondition(bool enabled) override
        {
            config_.live_mtp_request_batch_condition = enabled;
            return true;
        }

        bool setComputeRowIndexedAllPositionLogits(bool enabled, int row_count) override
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

        /**
         * @brief Install explicit compact verifier source rows for the next graph.
         *
         * Empty keeps the legacy leading-row behavior. A non-empty row plan is
         * accepted before or after row-indexed mode is enabled; when enabled,
         * the size must match the fixed compact LM-head row count so graph
         * capture cannot race against a changing output shape.
         */
        bool setRowIndexedAllPositionLogitRows(const std::vector<int> &selected_rows) override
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

        void setModelContext(std::shared_ptr<IModelContext> model_ctx) override;

        BufferArena *arena() const { return arena_; }
        const ModelBuffers &buffers() const override;

        void setTensorFactory(TensorFactory *factory) { tensor_factory_ = factory; }

        /**
         * @brief Get resolver config for buffer allocation
         *
         * Creates a GraphResolverConfig populated with model dimensions,
         * including tensor-parallel local dimensions. Virtual so models
         * with extra formulas (e.g., GDN) can extend.
         */
        GraphResolverConfig getResolverConfig(int seq_len) const override;

        void setSnapshotCallback(StageSnapshotCallback callback) override
        {
            snapshot_callback_ = std::move(callback);
        }

        const StageSnapshotCallback &getSnapshotCallback() const { return snapshot_callback_; }

        // =====================================================================
        // IGraphBuilder Interface Implementation
        // =====================================================================

        ComputeGraph buildForwardGraph(
            const ForwardInput &input,
            ForwardOutput &output) override;

        ComputeGraph buildLayerGraph(const LayerContext &ctx) override;

        int numLayers() const override { return config_.n_layers; }
        int hiddenDim() const override { return config_.residualWidth(); }

        bool isInitialized() const override
        {
            return weight_bindings_.get_layer_weights != nullptr || weights_.get_layer_weights != nullptr;
        }

        // =====================================================================
        // Model-Level Graph Building
        // =====================================================================

        ComputeGraph buildFullForwardGraph(
            const ForwardInput &input,
            ForwardOutput &output) override;

        ComputeGraph buildPartialForwardGraph(
            const ForwardInput &input,
            ForwardOutput &output,
            int first_layer,
            int last_layer,
            bool has_embedding,
            bool has_lm_head) override;

        ComputeGraph buildUnifiedPipelineGraph(
            const ForwardInput &input,
            ForwardOutput &output) override;

        ComputeGraph buildForwardGraphFromSchema(
            const ForwardInput &input,
            ForwardOutput &output);

        ComputeGraph buildEmbeddingGraph(
            const ForwardInput &input,
            TensorBase *output_hidden);

        ComputeGraph buildTransformerLayersGraph(
            TensorBase *input_hidden,
            IKVCache *kv_cache,
            const int *position_ids,
            const void *position_ids_device,
            DeviceId device);

        ComputeGraph buildLayerGraph(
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
            TensorBase *logits_local = nullptr);

        // =====================================================================
        // Shared Layer-Level Graph Building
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
            const int32_t *absolute_position_ids_device = nullptr) override;

    protected:
        /**
         * @brief Immutable views of the original already-prepared layer sources.
         * @details The enclosing nonmovable builder owns these objects. Existing
         * frozen WeightBindings retain their tensor/prepared roots; this recipe
         * adds no copied layer table or physical payload. Family-specific dense
         * selection and arena pointers remain in the specialization scopes.
         */
        struct ForwardGraphRecipe
        {
            DeviceId device;
            const ModelWeightBindings *primary;
            const ModelWeightBindings *replicated_dense;
            const ModelWeights *legacy;
        };
        /** @brief Close actual source setters while permitting request/buffer scopes. */
        void requireUnpreparedForwardSource(const char *operation) const;
        /** @brief Borrow the original source views for a typed layer specialization. */
        [[nodiscard]] const ForwardGraphRecipe *preparedForwardRecipe() const noexcept;
        /** @brief Emit one actual construction-attempt observation. */
        void beginForwardGraphSpecialization(DeviceId device);
        PreparedGraphTemplate<ForwardGraphRecipe> forward_graph_template_;

        /** @brief Exact construction shape; early source publication requires an authenticated local root. */
        enum class ModelInvocationShape { FullLocal, Partial, UnifiedPipeline };
        /** @brief Stack-owned graph construction handoff; never retained as live model/request state. */
        class ModelInvocationPrefix {
        public:
            virtual ~ModelInvocationPrefix()=default;
            /** @return Explicit prefix terminal, or empty when this model has none. */
            virtual std::string terminal() const { return {}; }
            /** @brief Reject a completed graph that left an issued frame unconsumed. */
            virtual void requireConsumed() const {}
        };
        /** @brief Construct original invocation producers before trunk roots; unsupported requested roles reject here. */
        virtual std::unique_ptr<ModelInvocationPrefix> addModelInvocationPrefix(ComputeGraph&,const ForwardInput&,
            DeviceId,ModelInvocationShape);
        /**
         * @brief Declare a model-specific layer input operation before attention/FFN.
         * @param graph Complete participant-local forward graph being assembled.
         * @param input Exact invocation token, row, position and cache authorities.
         * @param layer Global decoder layer whose input is being prepared.
         * @param device Exact compute participant.
         * @param dependency Previous layer/embedding producer; empty for a PP ingress.
         * @param prefix Lexically owned original invocation handoff; never retained by the model.
         * @return Terminal input producer, or the unchanged dependency without an extension.
         */
        virtual std::string addModelLayerInput(ComputeGraph &graph,const ForwardInput &input,
            int layer,DeviceId device,const std::string &dependency,ModelInvocationPrefix &prefix);

        /** @brief Original participant and producer frontiers for a newly merged layer. */
        struct LayerComposition
        {
            int layer; ///< Absolute model layer that owns both fragments.
            DeviceId device; ///< Execution participant chosen for this layer.
            const std::string &input_boundary; ///< Preceding producer, empty at graph entry.
            const std::string &attention_terminal; ///< Original attention-to-FFN join.
            const std::string &ffn_terminal; ///< Original completion of the composed residual branch.
        };

        /**
         * @brief Apply model-owned lowering after one attention/FFN layer composition.
         * @param graph Participant DAG containing both original fragments.
         * @param composition Layer and producer frontiers used to merge this invocation.
         */
        virtual void postLayerComposition(ComputeGraph &, const LayerComposition &) {}

        /**
         * @brief Apply model-owned whole-graph lowering after all layers and head stages are composed.
         * @param graph Complete cold participant DAG prior to transaction sealing.
         * @param input Immutable invocation declaration for this graph.
         * @param device Participant device owning @p graph.
         * @param first_layer First global transformer layer index included in @p graph.
         * @param last_layer_exclusive Exclusive upper bound of global transformer layer indices.
         */
        virtual void postForwardGraphComposition(
            ComputeGraph &,
            const ForwardInput &,
            DeviceId,
            int /*first_layer*/,
            int /*last_layer_exclusive*/) {}

        /**
         * @brief Retain immutable input bindings only during declarative graph construction.
         *
         * Nested graph builders restore the outer input automatically. Stages
         * copy their exact native pointer/geometry contracts; no runtime stage
         * may retain this temporary ForwardInput or use it as a host shadow.
         */
        class ForwardInputConstructionScope final
        {
        public:
            /** @brief Enter one model-forward graph construction interval. */
            ForwardInputConstructionScope(QwenGraphBase &owner,const ForwardInput &input)
                :owner_(owner),previous_(owner.forward_input_construction_)
            { owner_.forward_input_construction_=&input; }
            /** @brief Restore the exact enclosing construction binding, including on failure. */
            ~ForwardInputConstructionScope(){owner_.forward_input_construction_=previous_;}
            ForwardInputConstructionScope(const ForwardInputConstructionScope &)=delete;
            ForwardInputConstructionScope &operator=(const ForwardInputConstructionScope &)=delete;
        private:
            QwenGraphBase &owner_;
            const ForwardInput *previous_;
        };
        /** @brief Require the active complete invocation while lowering a model extension. */
        const ForwardInput &modelForwardInput() const;
        /**
         * @brief The prompt-embedding bank this forward graph may read, prefill only.
         * @return promptEmbeddingBank() for a Prefill invocation; null for any
         *         decode-phase invocation (serial, grouped verifier, restored bridge).
         * @details Replacement rows exist only for prompt positions admitted by
         * a prefill. A full warm restore stages only a map clear, which reaches
         * the bank at the next prefill admission; a decode graph therefore must
         * never consult the map, or a generated sentinel id could select a
         * stale image row of an earlier, longer request.
         */
        std::optional<PromptEmbeddingBank> promptEmbeddingPrefillReader() const
        {
            // Text graphs never consult the invocation; image graphs already
            // require their scoped ForwardInput for the token rows they read.
            auto bank = promptEmbeddingBank();
            if (!bank || modelForwardInput().execution_phase != ForwardExecutionPhase::Prefill)
                return std::nullopt;
            return bank;
        }
        /** @brief Borrow an invocation's exact live row authority for model-specific primitives. */
        Qwen4ExpStageRows modelExtensionRows(int capacity,DeviceId device) const;
        /**
         * @brief Preserve an authenticated single-request query authority for an explicit counted projection.
         * @param capacity Exact physical token rows in the current complete forward invocation.
         * @param device Exact primitive, count and projection participant.
         * @return The existing original prefill/verifier/CPU host count or proven compact/scalar geometry.
         * @throws std::invalid_argument Before graph insertion for padded/unowned rows, foreign role/device, or independent requests.
         * @details The helper never reads a GPU count or substitutes cumulative KV lengths.
         * It projects modelExtensionRows and the checked chunk/original-request ingress, adding no count owner.
         * WorkspaceDeclaration alone may describe unready physical geometry; its containing graph
         * is permanently non-executable and cannot enter the forward engine or native capture.
         */
        DeviceRowRange singleRequestProjectionQueryRows(int capacity, DeviceId device) const;


        /**
         * @brief Borrow the device count for a grouped single-request verifier.
         * @param device Participant owning the activations and count.
         * @param seq_len Physical rows per request in the retained graph.
         * @param batch_size Number of independently padded requests.
         * @param lengths Stable device request lengths, already in capture identity.
         * @return Counted geometry for one grouped GPU request; otherwise no
         *         borrowed count. Serial transactions publish one committed
         *         row independently of the retained sequence counter.
         *         Independently padded multi-request matrices are not one
         *         contiguous live prefix.
         */
        std::optional<DeviceRowRange> projectionVerifierRows(
            DeviceId device, int seq_len, int batch_size,
            const int32_t *lengths) const;

        /**
         * @brief Optional model-owned persistent megakernel trunk + final norm hook.
         *
         * Models composed exclusively of persistent cooperative megakernels (such as
         * NemoChonk) override this hook to emit all transformer layers plus terminal
         * readout into `buffers_.layer_buffers.normalized`, bypassing the legacy
         * per-op Qwen layer loop while reusing canonical Embedding, LMHead, AllGather,
         * and MTP terminal publication stages.
         */
        virtual std::optional<std::string> buildCustomMegakernelTrunkAndFinalNorm(
            ComputeGraph & /*graph*/,
            const ForwardInput & /*input*/,
            TensorBase * /*embed_output*/,
            const std::string & /*prev_node*/,
            int /*total_tokens*/,
            DeviceId /*device*/)
        {
            return std::nullopt;
        }

        /**
         * @brief Resolve the semantic node prefix for one FFN subgraph.
         *
         * Ordinary transformer layers use their model-layer identity. Model
         * families that reuse the FFN builder inside an independently
         * executable graph, such as a recursive MTP sidecar, override this
         * hook so graph identity, snapshots, and diagnostics all describe the
         * actual execution owner rather than the source weight layer.
         *
         * @param layer_idx Source transformer layer supplying the weights.
         * @return Stable node prefix including its trailing underscore.
         */
        [[nodiscard]] virtual std::string ffnGraphStagePrefix(
            int layer_idx) const;

        // =====================================================================
        // Configuration (protected for subclass access)
        // =====================================================================
        GraphConfig config_;
        std::shared_ptr<ModelContext> model_ctx_;
        std::shared_ptr<IMPIContext> mpi_ctx_;
        TensorFactory *tensor_factory_ = nullptr;
        BufferArena *arena_ = nullptr;
        PreparedWeightStore *prepared_weight_store_ = nullptr;
        ICPUCurrentBatchLLEPPhysicalExecutor *
            cpu_current_batch_llep_executor_ = nullptr;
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
        const ForwardInput *forward_input_construction_=nullptr; ///< Construction-only scoped binding, never live model state.
        /// Borrowed only within a validated main-prefill graph construction scope.
        std::optional<DeviceRowRange> prefill_collective_rows_;

        /**
         * @brief Borrow the exact chunk producer for a main-prefill collective.
         * @param device Participant owning this graph.
         * @param rows Physical query rows expected by the collective.
         * @return Materializer-owned prefix, or no prefix for another graph role.
         * @throws std::logic_error For geometry inconsistent with the bound producer.
         */
        std::optional<DeviceRowRange> prefillCollectiveRows(DeviceId device, int rows) const;

        // =====================================================================
        // Helpers
        // =====================================================================

        TensorContext buildTensorContext() const;
        /**
         * @brief Append graph-integrated shifted MTP KV prefill when declared.
         *
         * The main graph owns this transaction after its terminal logits are
         * complete. One device stage packs shifted hidden/token/position rows
         * and archives request terminals; a bucket-wide depth-zero MTP KV-only
         * subgraph then consumes that payload. The returned node is therefore
         * the terminal of the complete prefill transaction.
         *
         * @param graph Main forward graph receiving the transaction.
         * @param input Typed forward input and immutable shifted-MTP binding.
         * @param dependency_node Existing main-forward terminal node.
         * @param device Participant device for every appended stage.
         * @return New graph terminal, or @p dependency_node when no transaction
         *         was declared.
         * @throws std::runtime_error when a declared GPU transaction is partial.
         */
        std::string maybeAddShiftedMTPPrefillTransaction(
            ComputeGraph &graph,
            const ForwardInput &input,
            const std::string &dependency_node,
            DeviceId device);

        /**
         * @brief Append the typed MTP main-decode terminal-hidden publication.
         *
         * The publication copies the main model's one decoded hidden row per
         * request into the persistent MTP terminal archive inside the same
         * graph that produced the logits.  It is absent from prefill, whose
         * shifted-MTP transaction already owns terminal archival, and from
         * grouped verification, whose accepted-state publisher owns the
         * canonical row transition.
         *
         * @param graph Main-model graph receiving the publication stage.
         * @param input Complete typed forward input.
         * @param dependency_node Existing graph terminal after logits/outcome.
         * @param device Participant executing the graph.
         * @return New terminal node, or dependency_node when no binding exists.
         */
        std::string maybeAddMTPMainTerminalHiddenPublication(
            ComputeGraph &graph,
            const ForwardInput &input,
            const std::string &dependency_node,
            DeviceId device);
        /**
         * @brief Append the canonical raw-logit row to its original main graph.
         * @param graph Original participant-local forward graph.
         * @param input Immutable canonical output binding.
         * @param dependency_node Original LM-head/outcome terminal.
         * @param device Original graph participant.
         * @param column_parallel Actual LM-head ownership mode.
         * @param all_positions Whether the producer wrote a multirow bank.
         * @return Ordered canonical-publication node, or the unchanged terminal.
         */
        std::string maybeAddMTPMainTerminalLogitsPublication(
            ComputeGraph &graph, const ForwardInput &input,
            const std::string &dependency_node, DeviceId device,
            bool column_parallel, bool all_positions);
        /** @return Arena-owned scalar destination for the actual LM-head surface. */
        TensorBase *canonicalMainLogitsDestination(const ForwardInput &input, bool column_parallel) const;
        bool needsTPAllreduce() const;
        bool denseTPAllreduceEnabledForCurrentGraph() const;
        bool hasActiveExpertMask(const std::vector<bool> &expert_mask) const;
        bool hasLayerWeightSource() const;
        /**
         * @brief Return whether replicated dense decode has layer bindings.
         *
         * Stage-owned global bindings are validated at the orchestrator setup
         * boundary and again by modelEmbeddingTable()/modelLMHead() when those
         * stages are actually built.  This predicate gates dense layer execution
         * only, which keeps PP stages that do not own embedding or LM head from
         * requiring globals they will never consume.
         */
        bool hasDecodeReplicatedDenseWeightSource() const;

        /**
         * @brief Render the replicated dense decode binding state for hard failures.
         *
         * @return Compact list of present/missing required replicated decode bindings.
         */
        std::string describeDecodeReplicatedDenseBindingState() const;
        bool useDecodeReplicatedDenseWeights() const;
        /** @return Whether the active MTP graph owns complete dense/shared bindings. */
        bool useReplicatedMTPSidecarDenseWeights() const;
        bool hasDecodeMirroredEmbeddingWeightSource() const;
        bool useDecodeMirroredEmbeddingWeights() const;
        /** @brief Require the model-owned terminal transformation and full replicated vocabulary head. */
        bool hasMirroredMTPHeadWeightSource() const;
        /**
         * @brief Select the complete frozen terminal mixer from the active graph's weight authority.
         * @return Primary or replicated norm/down/up bindings, never a mixture of sources.
         * @throws std::runtime_error When the selected model-owned terminal operands are incomplete.
         */
        const HyperConnectionWeights<const WeightBinding *> &modelHyperConnectionHeadBindings() const;
        /**
         * @brief Return whether MTP owns a full terminal head per TP participant.
         *
         * The result depends only on the typed MTP/head-layout policy. TP scope
         * must not silently reinterpret mirrored ownership as sharded ownership.
         */
        bool mirroredMTPHeadConfigured() const;
        /**
         * @brief Decide whether a terminal projection uses the mirrored MTP head.
         *
         * Mirrored MTP owns one replicated full-vocabulary terminal head per
         * participant at every TP scope. That head is required not only by the speculative
         * verifier and NextN sidecar, but also by the grouped main-model
         * condition forward that samples the first target token of a request
         * batch.  Keeping the decision in one projected-row policy prevents
         * that live condition transaction from silently rebuilding the
         * column-parallel head and reintroducing a tiny logits collective.
         *
         * @param total_tokens Number of activation rows entering the graph.
         *        Ordinary forward graphs project only their terminal row;
         *        all-position and compact row-indexed graphs project their
         *        corresponding declared output geometry.
         * @return true when the graph must bind the replicated full-vocabulary
         *         final norm and LM-head weights.
         */
        bool mirroredMTPHeadActiveForProjectedRows(int total_tokens) const;
        bool useMirroredMTPHeadWeights() const;
        bool useFullVocabEmbeddingForCurrentGraph() const;
        bool usesVocabParallelEmbeddingForCurrentGraph() const;
        int embeddingVocabOffsetForCurrentGraph(DeviceId device) const;
        bool useReplicatedAttentionStateWeights() const;

        /**
         * @brief Whether the active typed forward may use decode-only layout.
         *
         * MTP sidecar builders do not consume ForwardInput and therefore leave
         * the phase unset; their dedicated sidecar scope retains the existing
         * compact-row policy. Every ordinary/main-model forward installs an
         * explicit phase and may select replicated topology only for Decode.
         */
        bool forwardPhaseAllowsDecodeTopology() const noexcept;

        /**
         * @brief Immutable arithmetic decision for one TP reduction node.
         *
         * Policy and transport precision form one numerical contract.  They
         * must be resolved together: a canonical FP32 rank fold transported
         * through a lower-precision collective would no longer be the same
         * arithmetic operation.
         */
        struct TPAllreducePlan
        {
            TPAllreduceArithmeticPolicy arithmetic_policy =
                TPAllreduceArithmeticPolicy::NativeCollective;
            std::string transport_precision;
        };

        /**
         * @brief Resolve the sole arithmetic authority for a TP sum.
         *
         * The typed forward phase, rather than MTP enablement or row-count
         * heuristics, decides whether serial-row byte equivalence is required.
         * Decode on LocalTP GPU domains wider than two participants uses a
         * native allgather followed by an ascending-rank device fold.  Prefill
         * and mathematically unambiguous two-participant sums retain the native
         * throughput collective.
         *
         * @param buffer In-place FP32 tensor being reduced.
         * @param count Exact number of elements participating in the sum.
         * @param device Participant that owns @p buffer.
         * @param precision_override Optional caller-selected native precision.
         * @param phase_override Explicit predictor phase; absent preserves existing main phase.
         * @return Complete immutable policy/precision plan for the stage.
         * @throws std::logic_error when a decode graph requiring canonical
         *         arithmetic has malformed geometry or an unsupported LocalTP
         *         backend.
         */
        [[nodiscard]] TPAllreducePlan resolveTPAllreducePlan(
            const TensorBase *buffer,
            size_t count,
            DeviceId device,
            const std::optional<std::string> &precision_override,
            std::optional<ForwardExecutionPhase> phase_override = std::nullopt) const;

        /**
         * @brief Declarative source for the norm that feeds a final projection.
         *
         * The ordinary model LM head consumes `output_norm.weight`, while MTP
         * sidecars consume their own `mtp.norm.weight` or
         * `nextn.shared_head_norm.weight`.  Keeping this as a typed policy
         * prevents graph code from accidentally pairing a full-vocabulary LM
         * head with the wrong normalizer.
         */
        enum class FinalNormSource
        {
            ModelOutputNorm,
            MTPSidecarNorm,
        };

        /**
         * @brief Declarative LM-head weight/layout selected for a graph.
         */
        enum class FinalHeadPolicy
        {
            PrimaryColumnParallel,
            PrimaryFullVocabulary,
            DecodeReplicatedFullVocabulary,
            MirroredMTPFullVocabulary,
        };

        /**
         * @brief Request object for resolving a graph final-projection policy.
         */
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

        /**
         * @brief Resolved tensors and metadata for a final projection stage.
         *
         * Model-specific graph files should ask for one of these policies and
         * wire the returned tensors into the base graph-building blocks instead
         * of duplicating sharded/replicated LM-head decisions inline.
         */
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
        /**
         * @brief Decide whether the current LM-head stage writes a local vocab shard.
         *
         * Ordinary TP prefill/decode uses the primary column-parallel path only
         * while dense TP allreduce is active for the graph.  Phase-split
         * decode-replicated verifier rows deliberately use the replicated
         * full-vocab LM head so their logits are produced by the same binding
         * and prepared GEMM descriptor as rowwise serial decode.
         *
         * @param logits_local Candidate output tensor for local-vocab logits.
         * @return true when LMHeadStage must bind the primary sharded LM head.
         */
        bool useColumnParallelLMHeadForGraph(TensorBase *logits_local) const;

        /**
         * @brief Resolve the canonical serial arithmetic width for a mirrored head.
         *
         * The largest typed vocabulary assignment defines the regular serial
         * partition. Smaller assignments are legal remainder shards. Mirrored
         * participants all use this same width for generated-policy selection,
         * while still launching the complete physical vocabulary projection.
         *
         * @param column_parallel True when the graph owns only its local shard.
         * @return Zero when no equivalence scope is required, otherwise the
         *         positive canonical serial vocabulary width.
         * @throws std::logic_error When TP accounting is incomplete or disagrees
         *         with the graph's local vocabulary width.
         */
        int serialEquivalentLMHeadPartitionWidth(bool column_parallel) const;
        /** @brief Resolve mirrored-head arithmetic from explicit immutable source policy. */
        int serialEquivalentLMHeadPartitionWidth(bool column_parallel, FinalHeadPolicy head_policy) const;

        /**
         * @brief Resolve the explicit collective completing a column-parallel head.
         *
         * Native local GPU domains gather inside the participant graph. Real
         * multi-rank vocabulary domains retain their explicit MPI collective.
         * A single MPI rank never authorizes the legacy host gather path.
         *
         * @param column_parallel Whether LMHeadStage writes the local-vocab tensor.
         * @return Typed native-local, global, or absent vocabulary collective.
         */
        MTPTerminalLogitsCollective terminalLogitsCollective(bool column_parallel) const;

        /** @brief Declarative terminal collective over admitted participant-local buffers. */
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

        /**
         * @brief Lower one explicit terminal publication into a reusable collective stage.
         * @param graph Participant-local graph owning the explicit dependency.
         * @param dependency_node Terminal projection producer.
         * @param request Complete typed topology, row, buffer and stream-owner declaration.
         * @return The complete-vocabulary producer node, or the original producer when absent.
         * @throws std::invalid_argument For incomplete or unsupported native geometry.
         */
        std::string addTerminalLogitsCollectiveToGraph(ComputeGraph &graph,
            const std::string &dependency_node, const TerminalLogitsCollectiveRequest &request) const;

        /**
         * @brief Resolve the tensor actually produced at the graph boundary.
         *
         * This function keeps terminal-stage wiring and ForwardOutput metadata
         * identical. A non-gathered column-parallel graph publishes LOGITS_LOCAL;
         * a replicated head or completed distributed allgather publishes LOGITS.
         *
         * @param column_parallel Whether LMHeadStage writes LOGITS_LOCAL.
         * @return Exact tensor downstream publication and consumers must use.
         */
        TensorBase *graphLMHeadOutput(bool column_parallel) const;

        bool denseDecodeReplicatedActiveForTokens(int total_tokens) const;
        /**
         * @brief Whether the graph under construction owns prefix rehydration.
         *
         * Derived MoE builders use this immutable build scope to attach a
         * one-shot transfer transaction to every relevant layer. It must never
         * be inferred from mutable host runtime-table contents.
         */
        bool prefixRuntimeRehydrationGraphActive() const noexcept
        {
            return prefix_runtime_rehydration_graph_active_;
        }
        bool denseDecodeMirroredEmbeddingActiveForTokens(int total_tokens) const;
        bool replicatedAttentionStateActiveForTokens(int total_tokens) const;
        bool attentionTPAllreduceEnabledForCurrentGraph() const;
        /**
         * @brief Require the real local-projection/full-cache phase handoff.
         * @param total_tokens Positive actual rows, including one-row Prefill.
         * @param kv_cache Canonical retained main or shifted cache authority.
         * @param device Exact CPU/native-GPU graph participant.
         * @return True only for sharded projections seeding an unsharded cache;
         *         active full replicated projections never gather their rows.
         */
        bool needsPhaseSplitPrefillKVCacheHandoff(
            int total_tokens,
            IKVCache *kv_cache,
            DeviceId device) const;

        class DecodeReplicatedDenseScope
        {
        public:
            /**
             * @brief Select the complete participant-local dense binding view.
             * @param owner Graph builder whose immutable build state is scoped.
             * @param total_tokens Physical row count of the graph being built.
             * @param force_replicated_dense True only for a typed graph family,
             *        such as a replicated MTP predictor, that owns complete
             *        dense/shared bindings independently of ordinary decode.
             */
            DecodeReplicatedDenseScope(
                QwenGraphBase &owner,
                int total_tokens,
                bool force_replicated_dense = false);
            ~DecodeReplicatedDenseScope();

            DecodeReplicatedDenseScope(const DecodeReplicatedDenseScope &) = delete;
            DecodeReplicatedDenseScope &operator=(const DecodeReplicatedDenseScope &) = delete;

        private:
            QwenGraphBase &owner_;
            bool previous_;
            bool previous_mtp_dense_;
            bool previous_attention_;
            bool previous_embedding_;
            bool previous_mtp_head_;
        };

        /**
         * @brief Publish the caller's typed forward phase to nested builders.
         *
         * Qwen graph construction delegates through full-graph, layer,
         * attention, and FFN builders. Those builders historically inferred
         * decode-equivalent policy from M independently, allowing a short
         * prompt to select replicated decode weights. This scope gives every
         * nested policy query one immutable phase for the complete build.
         */
        class ForwardExecutionPhaseScope
        {
        public:
            ForwardExecutionPhaseScope(
                QwenGraphBase &owner,
                ForwardExecutionPhase phase);
            ~ForwardExecutionPhaseScope();

            ForwardExecutionPhaseScope(
                const ForwardExecutionPhaseScope &) = delete;
            ForwardExecutionPhaseScope &operator=(
                const ForwardExecutionPhaseScope &) = delete;

        private:
            QwenGraphBase &owner_;
            std::optional<ForwardExecutionPhase> previous_;
        };

        /** @brief Keep one validated prefill count authority through nested main-layer builders. */
        class PrefillCollectiveRowsScope final
        {
        public:
            /** @brief Validate complete input ownership before exposing the borrowed count. */
            PrefillCollectiveRowsScope(QwenGraphBase &owner, const ForwardInput &input);
            /** @brief Restore the enclosing declaration, including on construction failure. */
            ~PrefillCollectiveRowsScope();
            PrefillCollectiveRowsScope(const PrefillCollectiveRowsScope &) = delete;
            PrefillCollectiveRowsScope &operator=(const PrefillCollectiveRowsScope &) = delete;
        private:
            QwenGraphBase &owner_;
            std::optional<DeviceRowRange> previous_;
        };

        /**
         * @brief Temporarily select replicated full-vocab LM-head bindings for MTP.
         *
         * Dedicated MTP sidecar graphs do not necessarily set
         * compute_all_position_logits, so they cannot rely on
         * DecodeReplicatedDenseScope's verifier-row detection.  This scope lets
         * sidecar builders opt into the mirrored terminal head only for the
         * rows whose logits are consumed by the MTP sampler/verifier.
         */
        class MirroredMTPHeadScope
        {
        public:
            MirroredMTPHeadScope(QwenGraphBase &owner, bool active);
            ~MirroredMTPHeadScope();

            MirroredMTPHeadScope(const MirroredMTPHeadScope &) = delete;
            MirroredMTPHeadScope &operator=(const MirroredMTPHeadScope &) = delete;

        private:
            QwenGraphBase &owner_;
            bool previous_;
        };

        /**
         * @brief Mark construction of an MTP shifted-KV-only sidecar graph.
         *
         * These sidecar graphs run inside the same decode-replicated binding
         * scope as verifier rows so prepared weight references stay aligned,
         * but their Q/K/V projections can still be local TP shards.  The
         * phase-split full-prefill KV handoff must therefore remain eligible
         * even while decode-replicated graph state is active.
         */
        class MTPKVCacheOnlyScope
        {
        public:
            MTPKVCacheOnlyScope(QwenGraphBase &owner, bool active);
            ~MTPKVCacheOnlyScope();

            MTPKVCacheOnlyScope(const MTPKVCacheOnlyScope &) = delete;
            MTPKVCacheOnlyScope &operator=(const MTPKVCacheOnlyScope &) = delete;

        private:
            QwenGraphBase &owner_;
            bool previous_;
        };

        LayerWeightBindings layerWeightBindingsForGraph(int layer_idx) const;
        LayerWeights layerWeightsForGraph(int layer_idx) const;
        TensorBase *modelEmbeddingTable() const;
        TensorBase *modelFinalNorm() const;
        TensorBase *modelLMHead() const;
        /**
         * @brief Resolve the LM-head tensor for a specific output layout.
         *
         * Column-parallel logits use the primary sharded LM-head binding.
         * Full-vocab logits use modelLMHead(), which selects the replicated
         * dense decode view when DecodeReplicatedDenseScope is active.
         */
        TensorBase *modelLMHeadForGraph(bool column_parallel) const;
        const WeightBinding *modelEmbeddingBinding() const;
        const WeightBinding *modelFinalNormBinding() const;
        const WeightBinding *modelLMHeadBinding() const;
        /**
         * @brief Resolve the prepared-weight binding paired with modelLMHeadForGraph().
         *
         * Keeping tensor and PreparedWeightRef selection in one place prevents a
         * verifier graph from pairing a primary sharded tensor with a replicated
         * prepared GEMM descriptor, or vice versa.
         */
        const WeightBinding *modelLMHeadBindingForGraph(bool column_parallel) const;
        std::optional<PreparedWeightRef> preparedRefForGraphWeight(
            const WeightBinding *binding,
            DeviceId device) const;

        std::string describeMissingExpertGemmEngine(
            int num_experts,
            const std::vector<bool> &expert_mask,
            const std::vector<ITensorGemm *> &gate_gemm,
            const std::vector<ITensorGemm *> &up_gemm,
            const std::vector<ITensorGemm *> &down_gemm) const;

        /**
         * @brief Resolve the device owner of compact LM-head source-row indices.
         *
         * Request-batched prefill has no explicit verifier row plan, so one
         * terminal row per request is derived from resident request lengths.
         * Grouped MTP verification installs explicit query-row indices while the
         * same request-length arena remains live; those explicit rows must take
         * precedence or the graph will reinterpret verifier rows as requests.
         *
         * @param has_request_sequence_lengths Whether the active graph has a
         *        device-resident request-length row.
         * @return RequestTerminalLengths for compact prefill, otherwise
         *         WorkspaceBoundDeviceIndices for explicit verifier metadata.
         */
        HiddenStateRowsSelectStage::DeviceRowIndexSource
        resolveLMHeadDeviceRowIndexSource(
            bool has_request_sequence_lengths) const;

        /**
         * @brief Insert bucketed-prefill LM-head row selection when needed.
         *
         * Bucketed prefill graph replay must not bake a real-length-dependent
         * LM-head activation offset into the captured GEMM. When the input is a
         * fixed bucket, this helper adds a row-select stage from final norm into
         * the one-row LM-head scratch buffer and returns that scratch tensor.
         * Non-bucket graphs return final_norm_output unchanged.
         *
         * @param graph Graph receiving the optional row-select node.
         * @param dependency_node Node name that produces final_norm_output.
         * @param final_norm_output Full [seq_len, d_model] final norm output.
         * @param total_tokens Fixed graph token count for the bucket.
         * @param real_seq_len Real token count for initial execution (0 = total_tokens).
         * @param bucket_seq_len Bucket length marker (0 = non-bucket path).
         * @param device Device assigned to the row-select stage.
         * @param dependency_out Receives the node name LM head should depend on.
         * @param request_sequence_lengths_device Optional device-owned request
         *        lengths used to derive one terminal row per padded request.
         * @param request_row_stride Padded source-row stride for each request.
         * @param input_buffer_id BufferId for final_norm_output.
         * @return Tensor that LM head should read.
         */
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

        /** @brief The physical LM-head input and its exact graph producer. */
        struct TerminalHeadInput
        {
            TensorBase *rows;          ///< Normalized or selected arena-owned rows, never newly allocated here.
            std::string producer;      ///< Last stage that publishes the selected view.
        };

        /**
         * @brief Append terminal normalization and select the LM-head row view.
         * @param graph Participant-local graph that owns the terminal stages.
         * @param input Original forward row geometry and optional device-owned lengths.
         * @param upstream Producer of the final activation stream.
         * @param device Participant that owns the head and its arena.
         * @return Bound input rows and the dependency required by their consumer.
         * @details Full, partial, and unified PP forwards use the same policy.
         *          Standalone head graphs already receive normalized rows and do
         *          not enter this builder.
         */
        [[nodiscard]] TerminalHeadInput addTerminalHeadInputToGraph(
            ComputeGraph &graph, const ForwardInput &input, const std::string &upstream, DeviceId device);

        /**
         * @brief Append the typed graph-owned MTP verifier transaction.
         *
         * @param graph Forward graph whose LM-head output is complete.
         * @param dependency_node Exact logits-producing terminal node.
         * @param logits Full-vocabulary verifier logits tensor.
         * @param verifier_row_count Number of compact verifier rows.
         * @param device Participant device.
         * @return New terminal node, or @p dependency_node when the policy is
         *         Disabled.
         * @throws std::runtime_error when an enabled policy is malformed or
         *         cannot be represented by the current topology.
         */
        std::string addMTPVerifierOutcomeToGraph(
            ComputeGraph &graph,
            const std::string &dependency_node,
            TensorBase *logits,
            int verifier_row_count,
            DeviceId device) const;

        /**
         * @brief Seal the terminal unit of one complete inference transaction.
         *
         * Main forward graphs and retained MTP sidecars use the same terminal
         * lifecycle. Ordinary and device-owned graphs only record their logical
         * terminal. A heterogeneous ticket graph additionally names that final
         * captured unit with a cross-participant identity, allowing authority
         * and follower plans to prove the same captured/manual/captured shape.
         * Keeping this transition here prevents individual graph builders from
         * forgetting the terminal contract when they append a new suffix.
         *
         * @param graph Complete participant-local graph being sealed.
         * @param terminal_node Existing node that completes the transaction.
         * @throws std::out_of_range when @p terminal_node is absent.
         */
        void sealInferenceTransactionGraph(
            ComputeGraph &graph,
            const std::string &terminal_node) const;

        [[noreturn]] void failMissingGpuExpertGemmEngines(
            DeviceId device,
            int layer_idx,
            const std::string &reason) const;

        /**
         * @brief Declare a TP sum with graph-owned precision and exact live-row geometry.
         * @param buffer Arena-backed in-place participant tensor.
         * @param count Admitted scalar bank extent, or exact fixed element count.
         * @param device Participant device whose graph owns this stage.
         * @param layer_idx Layer identity for domain selection.
         * @param is_attention Whether the domain belongs to attention.
         * @param stage_name Stable collective identity across participants.
         * @param tensor_buffer_id Optional arena contract identity.
         * @param sideband_workspace_bindings Same-stream control attachments.
         * @param precision_override Explicit graph arithmetic policy when required.
         * @param request_rows Optional independent request prefixes; never one ragged global prefix.
         * @param phase_override Explicit predictor phase; prevents inheriting main prefill count/arithmetic.
         * @return Native or declared cross-rank collective stage, or null for single-device execution.
         * @throws std::invalid_argument When request banks conflict with the native stage contract.
         */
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

        /**
         * @brief Create one FP32 allreduce for disjoint single-owner slots.
         *
         * Unlike an ordinary TP row sum, every live element in this tensor has
         * exactly one physical producer; every other participant contributes
         * positive zero. A native FP32 collective is therefore the complete
         * arithmetic authority and preserves the producer's rounded bytes. It
         * must not be rewritten as the canonical rank-bank gather/fold used for
         * overlapping dense TP rows.
         *
         * @param buffer In-place FP32 slot bank with stable graph lifetime.
         * @param count Exact active prefix of elements to publish.
         * @param device Local participant device.
         * @param stage_name Stable graph/collective identity.
         * @param tensor_buffer_id Arena identity for coherence tracking.
         * @param sideband_workspace_bindings Optional same-collective sidebands.
         * @return Complete native-FP32 LocalTP allreduce stage.
         * @throws std::logic_error when the topology or slot storage violates
         *         the disjoint-owner collective contract.
         */
        std::unique_ptr<IComputeStage>
        createDisjointOwnerSlotAllreduceStage(
            TensorBase *buffer,
            size_t count,
            DeviceId device,
            const std::string &stage_name,
            std::optional<BufferId> tensor_buffer_id = std::nullopt,
            std::vector<TPAllreduceSidebandWorkspaceBinding>
                sideband_workspace_bindings = {}) const;

        // =====================================================================
        // Shared Attention Building Blocks
        // =====================================================================

        /**
         * @brief Resolve one complete attention policy for a graph participant.
         *
         * Every backend receives geometry-selected physical ownership. CPU,
         * CUDA, and ROCm each resolve that declaration through their own typed
         * launch policy; model graphs never pin a backend to a legacy physical
         * schedule. Explicit query/context requests remain isolated kernel
         * tournament controls rather than production graph policy.
         *
         * CPU and native floating GPU caches publish post-RoPE K so attention
         * can consume persistent ring bytes without a conversion shadow.
         * CUDA and ROCm honor the model's @c rope_on_read preference for
         * quantized caches whose established arithmetic transforms after
         * dequantization. A cacheless graph always rotates projected K before
         * attention.
         *
         * @param device Participant that will execute the attention node.
         * @param cache_backed True when the graph publishes and consumes a KV cache.
         * @return Immutable policy shared by every attention-related graph node.
         * @throws std::invalid_argument for an unsupported or invalid device.
         */
        [[nodiscard]] attention::AttentionExecutionPolicy
        resolveAttentionExecutionPolicy(
            DeviceId device,
            bool cache_backed) const;

        /** Resolve TP-aware local head counts. */
        std::pair<int, int> resolveLocalHeadCounts() const;

        /**
         * @brief Build the declared attention input mixer.
         * Ordinary Qwen uses fused residual/RMSNorm. Flash Next retains the
         * original and normalized branches until its paired block write.
         * @param graph Participant-local graph receiving the norm producer.
         * @param prefix Existing authored stage identity prefix.
         * @param buffers Exact hidden, normalized and optional deferred-delta owners.
         * @param norm_gamma Immutable learned normalization gain.
         * @param total_tokens Physical rows of this invocation.
         * @param layer_idx Physical weight source; main PP position only for main workloads.
         * @param device Exact execution participant.
         * @param check_hybrid_q16 If true, skip fusion in HybridQ16 mode
         * @param workload Main decoder may consume the preceding deferred FFN
         * delta; an MTP block consumes its complete FC-projected hidden state.
         * The physical weight source index never establishes a delta producer.
         * @return A single-use branch-write capability for Flash Next, or no
         * capability for ordinary residual addition or a read-only KV probe.
         * @throws std::invalid_argument For an invalid workload tag, before graph mutation.
         */
        std::optional<ResidualBlockRead> addPreAttentionNorm(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            TensorBase *norm_gamma,
            int total_tokens,
            int layer_idx,
            DeviceId device,
            bool check_hybrid_q16 = true,
            GraphLayerWorkload workload = GraphLayerWorkload::MainDecoder);

        /** @brief Semantic block whose read/write weights form one mixer. */
        enum class ResidualBlock { Attention, FeedForward };

        /**
         * @brief Append one Flash Next input mixer using frozen prepared weights.
         * @param graph Participant-local graph receiving the complete flat read chain.
         * @param prefix Caller-owned layer/stage prefix.
         * @param buffers Admitted trunk, compute and projection scratch buffers.
         * @param layer_idx Global source layer, including explicit MTP scope.
         * @param rows Physical query rows; no execution state is read by the host.
         * @param device Exact executing participant.
         * @param block Attention or FFN role selecting a paired weight bundle.
         * @return Capability required to append the corresponding branch write.
         */
        ResidualBlockRead addBranchBlockRead(
            ComputeGraph &graph, const std::string &prefix, ActivationBuffers &buffers,
            int layer_idx, int rows, DeviceId device, ResidualBlock block,
            const Qwen4ExpPredictorResidualBinding *predictor = nullptr);

        /** @brief Read the attention mixer for a KV-only predictor probe without a branch write.
         * @param graph Participant-local graph retaining the read operations.
         * @param prefix Source layer/predictor stage prefix.
         * @param buffers Admitted trunk, read scratch and H-wide output.
         * @param layer_idx Frozen source layer identity.
         * @param rows Physical query rows.
         * @param device Exact execution participant.
         */
        void addBranchAttentionReadOnly(ComputeGraph &graph, const std::string &prefix,
            ActivationBuffers &buffers, int layer_idx, int rows, DeviceId device,
            const Qwen4ExpPredictorResidualBinding *predictor = nullptr);

        /**
         * @brief Publish a completed H-wide block into its retained 4H trunk.
         * @param graph Same graph that produced the read capability.
         * @param read Paired normalized/original state, consumed exactly once.
         * @param buffers Admitted block output and injection scratch.
         * @param dependency Final block/collective producer of ATTN_PROJ.
         * @return Updated-trunk producer consumed by the following block.
         */
        /** @brief DeepSeek-V4 Sinkhorn block read (mix GEMM + split/read/norm stage). */
        DeepSeekV4BlockRead addDeepSeekV4BlockRead(ComputeGraph &graph, const std::string &prefix,
            ActivationBuffers &buffers, int layer_idx, int rows, DeviceId device, ResidualBlock block);
        /** @brief DeepSeek-V4 Sinkhorn trunk write consuming its paired read. */
        std::string addDeepSeekV4BlockWrite(ComputeGraph &graph, DeepSeekV4BlockRead &&read,
            ActivationBuffers &buffers, const std::string &dependency);
        enum class TerminalTrunkRows { ForwardRows, SelectedRow };
        /** @brief DeepSeek-V4 terminal head read (pre mix + output RMSNorm) published as final_norm. */
        std::string addDeepSeekV4HeadRead(ComputeGraph &graph, TensorBase *hidden, TensorBase *normalized_out,
            const std::string &dependency, int rows, DeviceId device, BufferId input_buffer_id,
            TerminalTrunkRows trunk_rows = TerminalTrunkRows::ForwardRows);
        /** @brief Hyper-connection mix projection of the flattened trunk into DSV4_HC_MIXES. */
        std::string addDeepSeekV4MixGEMM(ComputeGraph &graph, const std::string &node, const WeightBinding *fn,
            TensorBase *trunk, BufferId trunk_id, int rows, DeviceId device, std::optional<DeviceRowRange> liveRows,
            PrefillProjectionArithmetic prefill_arithmetic = PrefillProjectionArithmetic::Ordinary);

        std::string addBranchBlockWrite(ComputeGraph &graph,
            ResidualBlockRead &&read,
            ActivationBuffers &buffers, const std::string &dependency,
            const Qwen4ExpPredictorTrunkTarget *predictor_output = nullptr);

        /**
         * @brief Build a terminal read without mutating the wider residual trunk.
         * @param graph Participant-local graph.
         * @param hidden Exact trunk input with caller-provided arena identity.
         * @param normalized_out H-wide output consumed by the vocabulary projection.
         * @param dependency Existing trunk producer, or empty at graph entry.
         * @param rows Physical query rows.
         * @param device Exact executing participant.
         * @param input_buffer_id Identity backing hidden.
         * @return Terminal H-wide read producer named final_norm.
         */
        std::string addBranchHeadRead(ComputeGraph &graph, TensorBase *hidden,
            TensorBase *normalized_out, const std::string &dependency,
            int rows, DeviceId device, BufferId input_buffer_id);

        /**
         * @brief Expand vocabulary-reconstructed H-wide embeddings into the trunk.
         * @param graph Participant-local embedding graph after its optional allreduce.
         * @param embedding H-wide lookup output owned by QFN_EMBEDDING_ROWS.
         * @param trunk Distinct HIDDEN_STATE allocation with residualWidth columns.
         * @param dependency Final lookup/collective producer.
         * @param rows Physical input rows.
         * @param device Exact executing participant.
         * @return Expanded-trunk producer, or the unchanged dependency for ordinary Qwen.
         */
        std::string addEmbeddingTrunkExpansion(ComputeGraph &graph, TensorBase *embedding,
            TensorBase *trunk, const std::string &dependency, int rows, DeviceId device);

        /** @brief Return the admitted compute-width embedding destination.
         * @param ordinary_trunk Ordinary Qwen lookup destination, unchanged when no branch expansion is declared.
         * @return QFN_EMBEDDING_ROWS for a four-branch model; otherwise ordinary_trunk.
         * @throws std::invalid_argument If a declared expansion lacks its admitted intermediate.
         */
        TensorBase *embeddingDestination(TensorBase *ordinary_trunk) const;

        /** @brief Identity of the compute-width vocabulary lookup/allreduce output. */
        BufferId embeddingBufferId() const noexcept
        {
            return config_.usesResidualTrunk() ? BufferId::QFN_EMBEDDING_ROWS : BufferId::HIDDEN_STATE;
        }

        /**
         * Add per-head QK RMSNorm stages if norms are present.
         * @return true if norms were added
         */
        bool addQKNorms(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            const LayerWeights &layer,
            int local_n_heads,
            int local_n_kv_heads,
            int total_tokens,
            DeviceId device,
            const std::string &q_dependency,
            const std::string &k_dependency);

        /**
         * @brief Make a projected K tensor ready for exact KV-cache publication.
         *
         * The helper owns the graph-wide K publication policy: it applies the
         * model's optional per-head K norm and applies K-only RoPE only when the
         * cache stores post-RoPE keys. With RoPE-on-read, projected normalized K
         * remains pre-RoPE and no rotary node is emitted.
         *
         * @param graph Graph receiving the cache-publication transforms.
         * @param prefix Stable node-name prefix.
         * @param buffers Activation buffers containing K and its binding map.
         * @param layer Layer weights containing the optional K norm.
         * @param local_n_kv_heads Number of K heads represented by @p buffers.
         * @param total_tokens Number of physical K rows.
         * @param position_ids Optional host position row for CPU execution.
         * @param position_ids_device Optional device-owned GPU position row.
         * @param device Stage device.
         * @param execution_policy Resolved publication/consumption contract.
         * @param projection_dependency Node that produces K.
         * @return The final node whose completion makes K cache-ready.
         */
        std::string addKeyCachePublicationTransforms(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            const LayerWeights &layer,
            int local_n_kv_heads,
            int total_tokens,
            const int *position_ids,
            const void *position_ids_device,
            DeviceId device,
            const attention::AttentionExecutionPolicy &execution_policy,
            const std::string &projection_dependency);

        /**
         * @brief Add the declarative RoPE stage for Q and, when configured, K.
         *
         * The resolved execution policy is the sole owner of whether K is
         * rotated here or while reading a GPU KV cache. Callers must pass the
         * same policy to append and attention construction, because divergent
         * producer/consumer policies give full and chunked prefill different
         * numerical paths.
         *
         * @return Node name (prefix + "rope").
         */
        std::string addRoPE(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            int local_n_heads,
            int local_n_kv_heads,
            int total_tokens,
            const int *position_ids,
            const void *position_ids_device,
            DeviceId device,
            const attention::AttentionExecutionPolicy &execution_policy);

        /**
         * @brief Add a KV cache append stage.
         *
         * Normal transformer graphs pass a global model layer id and the helper
         * translates it to the PP-stage-local KV cache layer. Sidecar graphs,
         * such as MTP, own a separate cache whose layer ids are already local.
         *
         * @param layer_idx Global model layer id by default, or cache-local id
         *                  when @p layer_idx_is_cache_local is true.
         * @param layer_idx_is_cache_local Treat @p layer_idx as an already-local
         *                                 KV cache layer id.
         * @param request_sequence_lengths_device Device-owned request lengths
         *        consumed by captured GPU append publication.
         * @param execution_policy Resolved publication/consumption contract.
         * @return KV append node name, or rope_dependency when no KV cache is present.
         */
        std::string addKVCacheAppend(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            int layer_idx,
            int seq_len,
            int batch_size,
            IKVCache *kv_cache,
            const int32_t *request_sequence_lengths_device,
            DeviceId device,
            const attention::AttentionExecutionPolicy &execution_policy,
            const std::string &rope_dependency,
            const std::vector<std::string> &cache_source_dependencies = {},
            bool layer_idx_is_cache_local = false,
            int first_seq_idx = 0,
            const Qwen4ExpPredictorProjectionLayout *predictor_layout = nullptr);

        /**
         * @brief Install a model-declared consumer before ordinary dense KV source selection.
         * @param graph Existing participant-local graph after native cache append wiring.
         * @param binding Actual layer weights, prepared inputs, native cache and producer edges.
         * @return Specialized terminal node, or no value for the ordinary dense architecture.
         * @details Flash Next must implement this hook; a missing sparse consumer is fatal.
         */
        virtual std::optional<std::string> addModelAttentionConsumer(
            ComputeGraph &graph, const AttentionConsumerBinding &binding);

        /**
         * @brief Snapshot model-specific cache/request inputs before native append.
         * @param graph Attention subgraph, with prepared projection producers already declared.
         * @param binding Exact core inputs; nativeCacheReady is still empty at this boundary.
         * @return Additional producer that native append must depend on, or empty without an extension.
         * @details This is the only opportunity to consume the pre-append cache frontier.
         */
        virtual std::string addModelAttentionPreparation(
            ComputeGraph &graph,const AttentionConsumerBinding &binding);

        /**
         * @brief Add KV cache append, attention compute, and optional gather stages.
         *
         * @param consumer_weights Actual layer/MTP weights passed unchanged to a specialized reader.
         * @param layer_idx Global model layer id by default, or cache-local id
         *                  when @p layer_idx_is_cache_local is true.
         * @param layer_idx_is_cache_local Treat @p layer_idx as an already-local
         *                                 KV cache layer id.
         * @param request_sequence_lengths_device Device-owned request lengths
         *        consumed by captured GPU append publication.
         * @param execution_policy Resolved publication/consumption contract.
         * @return Terminal attention node name
         */
        /** @brief Resolve an unchanged main layer's existing public cache-index convention.
         * @param source Exact main-model source layer.
         * @param cache Existing native cache whose public API owns its layer map.
         * @return Sealed main identity preserving current source, PP and reader policy.
         */
        FullAttentionLayerIdentity mainAttentionIdentity(int source, const IKVCache *cache) const;

        std::string addKVCacheAndAttention(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            const LayerWeights &consumer_weights,
            const FullAttentionLayerIdentity &identity,
            int seq_len,
            int batch_size,
            int local_n_heads,
            int local_n_kv_heads,
            IKVCache *kv_cache,
            const int *position_ids,
            const void *position_ids_device,
            const int32_t *request_sequence_lengths_device,
            DeviceId device,
            bool has_qkv_proj,
            const attention::AttentionExecutionPolicy &execution_policy,
            const std::string &rope_dependency,
            const std::vector<std::string> &cache_source_dependencies = {},
            const Qwen4ExpPredictorProjectionLayout *predictor_layout = nullptr);

        /**
         * @brief Add the participant-local attention output projection.
         *
         * This transition publishes only the local row-parallel partial.  A
         * caller that requires tensor-parallel reconstruction must pass the
         * returned node through addWoAllreduce().  Keeping the two transitions
         * explicit allows architecture-specific diagnostics to observe the
         * local partial without racing the collective that consumes it.
         *
         * @param graph Participant-local graph being assembled.
         * @param prefix Stable layer node prefix.
         * @param buffers Activation tensors and their arena identities.
         * @param wo_weight Local or replicated output-projection weight.
         * @param wo_binding Prepared-weight binding for @p wo_weight.
         * @param total_tokens Physical activation rows in this graph.
         * @param device Participant that owns the projection.
         * @param dependency Node that publishes @c buffers.attn_output.
         * @param wo_node_suffix Stable suffix for the projection node.
         * @param verifier_rows Immutable physical/live verifier row geometry.
         * @param arithmetic Explicit grouped projection reduction policy.
         * @param activation_precision Frozen native Q8 operand policy; ordinary callers retain SingleQ8.
         * @return Projection node, or @p dependency when no weight exists.
         */
        std::string addWoProjection(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            TensorBase *wo_weight,
            const WeightBinding *wo_binding,
            int total_tokens,
            DeviceId device,
            const std::string &dependency,
            const std::string &wo_node_suffix = "wo_proj",
            std::optional<DeviceRowRange> verifier_rows = std::nullopt,
            Qwen4ExpProjectionArithmetic arithmetic = Qwen4ExpProjectionArithmetic::Ordinary,
            QuantizedActivationOperandPrecision activation_precision = QuantizedActivationOperandPrecision::SingleQ8);

        /**
         * @brief Reconstruct a row-parallel attention projection with TP sum.
         *
         * The collective consumes the already-published local partial from
         * @c buffers.attn_proj.  Replicated weights and non-TP graphs retain
         * @p dependency unchanged, making the returned node the exact published
         * attention-output boundary in every topology.
         *
         * @param graph Participant-local graph being assembled.
         * @param prefix Stable layer node prefix.
         * @param buffers Activation tensors and their arena identities.
         * @param wo_weight Weight whose sharding declares whether reduction is required.
         * @param total_tokens Physical activation rows in this graph.
         * @param layer_idx Global layer index used by precision policy.
         * @param device Participant that owns the collective.
         * @param dependency Local projection or an ordered observation of it.
         * @param allreduce_node_suffix Stable suffix for the collective node.
         * @return Collective node when required, otherwise @p dependency.
         */
        std::string addWoAllreduce(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            TensorBase *wo_weight,
            const WeightBinding *wo_binding,
            int total_tokens,
            int layer_idx,
            DeviceId device,
            const std::string &dependency,
            const std::string &allreduce_node_suffix = "wo_allreduce",
            const Qwen4ExpPredictorProjectionLayout *predictor_layout = nullptr,
            std::optional<DeviceRowRange> predictor_rows = std::nullopt);

        /**
         * @brief Optionally retain exact embedding rows inside the forward DAG.
         *
         * The base implementation is a topology-preserving no-op. A derived
         * architecture may use this hook for opt-in device diagnostics, but it
         * must chain every checkpoint into the returned dependency so graph
         * completion proves that the observation belongs to this invocation.
         *
         * @param graph Forward graph under construction.
         * @param source Complete embedding output matrix.
         * @param source_buffer_id Arena slot that owns @p source.
         * @param dependency Embedding or embedding-collective producer node.
         * @param total_tokens Exact physical row count in @p source.
         * @param device Device that owns source and checkpoint destinations.
         * @return @p dependency or the final diagnostic checkpoint node.
         */
        virtual std::string maybeAddEmbeddingDiagnosticCheckpoints(
            ComputeGraph &graph,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device)
        {
            (void)graph;
            (void)source;
            (void)source_buffer_id;
            (void)total_tokens;
            (void)device;
            return dependency;
        }

        /**
         * @brief Optionally insert a graph-owned checkpoint around final norm.
         *
         * The base implementation is a no-op. Architectures with an opt-in
         * device diagnostic may override it to retain one terminal row before
         * and after final norm. Returning the new terminal dependency keeps the
         * checkpoint in the forward DAG's required ordering chain.
         *
         * @param graph Forward graph under construction.
         * @param boundary Stable semantic boundary name.
         * @param source Tensor whose terminal row should be retained.
         * @param source_buffer_id Arena slot that owns @p source.
         * @param dependency Producer that must complete before the checkpoint.
         * @param total_tokens Number of logical rows in @p source.
         * @param device Device that owns @p source.
         * @param sequence_lengths_device Optional device-owned real row counts.
         *        Padded GPU diagnostics consume this pointer inside their
         *        captured row-copy kernel instead of adopting a host row.
         * @return @p dependency for the no-op base implementation, or the
         *         derived checkpoint node name.
         */
        virtual std::string maybeAddFinalNormDiagnosticCheckpoint(
            ComputeGraph &graph,
            const std::string &boundary,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device,
            const int32_t *sequence_lengths_device)
        {
            (void)graph;
            (void)boundary;
            (void)source;
            (void)source_buffer_id;
            (void)total_tokens;
            (void)device;
            (void)sequence_lengths_device;
            return dependency;
        }

    public:
        static std::vector<int> buildPositionIds(int seq_len, int batch_size, int offset);

        /**
         * @brief Add final RMSNorm and return its ordered terminal node.
         *
         * The returned node may be a derived diagnostic checkpoint chained
         * after `final_norm`; callers must use it as the LM-head dependency so
         * graph completion also owns checkpoint completion.
         *
         * @param sequence_lengths_device Optional stable device owner for real
         *        request row counts. It is forwarded only to diagnostic
         *        checkpoints; RMSNorm itself remains shape-static.
         */
        std::string addFinalNormToGraph(
            ComputeGraph &graph,
            TensorBase *hidden,
            TensorBase *normalized_out,
            const std::string &prev_node,
            int seq_len,
            DeviceId device,
            BufferId input_buffer_id = BufferId::HIDDEN_STATE,
            const int32_t *sequence_lengths_device = nullptr);

        const TPDomain *getDomainForLayer(int layer_idx, bool is_attention) const;
    };

} // namespace llaminar2
