/**
 * @file QwenGraphBase.h
 * @brief Common base class for Qwen-family compute graph builders.
 *
 * QwenGraphBase delegates all model-neutral participant graph machinery
 * (template lifecycle, weight/prepared-weight resolution, arena binding,
 * collectives, terminal publication, and forward graph shells) to
 * `ParticipantGraphCore`, adding Qwen-family attention building blocks,
 * dense SwiGLU FFN, and Qwen4Exp hyper-connection residual helpers.
 */

#pragma once

#include "../common/ParticipantGraphCore.h"
#include "../../execution/compute_stages/stages/PrefillProjectionArithmetic.h"
#include "../../execution/compute_stages/stages/AttentionConsumerBinding.h"
#include "../../execution/compute_stages/stages/qwen4exp/Qwen4ExpPredictorResidualBinding.h"
#include "../../execution/compute_stages/stages/qwen4exp/Qwen4ExpHyperconnectionBuilder.h"
#include "ResidualBlockRead.h"
#include "../../kernels/cpu/CPUKVCache.h"
#include "../../kernels/attention/AttentionExecutionPolicy.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
    class Qwen2Pipeline;

    /**
     * @brief Common base class for Qwen-family compute graph builders.
     */
    class QwenGraphBase : public IGraphBuilder, protected ParticipantGraphCore
    {
    public:
        QwenGraphBase(std::shared_ptr<ModelContext> model_ctx,
                      std::shared_ptr<IMPIContext> mpi_ctx,
                      const GraphConfig &config);

        QwenGraphBase(const GraphConfig &config,
                      std::shared_ptr<IMPIContext> mpi_ctx = nullptr);

        ~QwenGraphBase() override = default;

        QwenGraphBase(const QwenGraphBase &) = delete;
        QwenGraphBase &operator=(const QwenGraphBase &) = delete;

        // =====================================================================
        // Pure Virtual (Qwen-variant specific)
        // =====================================================================

        std::string architectureName() const override = 0;
        GraphSchema getSchema() const override = 0;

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
        // IGraphBuilder Forwarding to ParticipantGraphCore
        // =====================================================================

        const GraphConfig &config() const override { return ParticipantGraphCore::config(); }
        void prepareForwardGraphTemplate(DeviceId device) override { ParticipantGraphCore::prepareForwardGraphTemplate(device); }
        [[nodiscard]] PreparedGraphTemplateStats forwardGraphTemplateStats() const override { return ParticipantGraphCore::forwardGraphTemplateStats(); }

        void setPipelineConfig(std::shared_ptr<PipelineConfig> pipeline_config) override { ParticipantGraphCore::setPipelineConfig(std::move(pipeline_config)); }
        void setPPContext(int from_stage, int to_stage, ILocalPPContext *pp_ctx) override { ParticipantGraphCore::setPPContext(from_stage, to_stage, pp_ctx); }
        void setTPContext(const std::string &domain_name, ITPContext *tp_ctx) override { ParticipantGraphCore::setTPContext(domain_name, tp_ctx); }
        void setWeights(const ModelWeights &weights) override { ParticipantGraphCore::setWeights(weights); }
        void setWeightBindings(const ModelWeightBindings &bindings) override { ParticipantGraphCore::setWeightBindings(bindings); }
        void setDecodeReplicatedDenseWeightBindings(const ModelWeightBindings &bindings) override { ParticipantGraphCore::setDecodeReplicatedDenseWeightBindings(bindings); }
        void setBuffers(const ModelBuffers &buffers) override { ParticipantGraphCore::setBuffers(buffers); }
        void setArena(BufferArena *arena) override { ParticipantGraphCore::setArena(arena); }
        void setPreparedWeightStore(PreparedWeightStore *store) override { ParticipantGraphCore::setPreparedWeightStore(store); }
        void setCPUCurrentBatchLLEPPhysicalExecutor(ICPUCurrentBatchLLEPPhysicalExecutor *executor) override { ParticipantGraphCore::setCPUCurrentBatchLLEPPhysicalExecutor(executor); }

        bool setComputeAllPositionLogits(bool enabled) override { return ParticipantGraphCore::setComputeAllPositionLogits(enabled); }
        bool servesVerifierRowList() const override { return true; }
        bool setGroupedMTPVerifier(bool enabled) override { return ParticipantGraphCore::setGroupedMTPVerifier(enabled); }
        bool setMTPVerifierOutcomeGraphMode(MTPVerifierOutcomeGraphMode mode) override { return ParticipantGraphCore::setMTPVerifierOutcomeGraphMode(mode); }
        bool setMTPVerifierOutcomeGraphBinding(const MTPVerifierOutcomeGraphBinding &binding) override { return ParticipantGraphCore::setMTPVerifierOutcomeGraphBinding(binding); }
        bool setLiveMTPRequestBatchCondition(bool enabled) override { return ParticipantGraphCore::setLiveMTPRequestBatchCondition(enabled); }
        bool setComputeRowIndexedAllPositionLogits(bool enabled, int row_count) override { return ParticipantGraphCore::setComputeRowIndexedAllPositionLogits(enabled, row_count); }
        bool setRowIndexedAllPositionLogitRows(const std::vector<int> &selected_rows) override { return ParticipantGraphCore::setRowIndexedAllPositionLogitRows(selected_rows); }
        void setModelContext(std::shared_ptr<IModelContext> model_ctx) override { ParticipantGraphCore::setModelContext(std::move(model_ctx)); }

        using ParticipantGraphCore::arena;
        using ParticipantGraphCore::setTensorFactory;
        using ParticipantGraphCore::getSnapshotCallback;
        using ParticipantGraphCore::buildPositionIds;
        using ParticipantGraphCore::getDomainForLayer;

        const ModelBuffers &buffers() const override { return ParticipantGraphCore::buffers(); }
        GraphResolverConfig getResolverConfig(int seq_len) const override { return ParticipantGraphCore::getResolverConfig(seq_len); }
        void setSnapshotCallback(StageSnapshotCallback callback) override { ParticipantGraphCore::setSnapshotCallback(std::move(callback)); }

        ComputeGraph buildForwardGraph(const ForwardInput &input, ForwardOutput &output) override;
        ComputeGraph buildLayerGraph(const LayerContext &ctx) override;
        int numLayers() const override { return ParticipantGraphCore::numLayers(); }
        int hiddenDim() const override { return ParticipantGraphCore::hiddenDim(); }
        bool isInitialized() const override { return ParticipantGraphCore::isInitialized(); }

        ComputeGraph buildFullForwardGraph(const ForwardInput &input, ForwardOutput &output) override;
        ComputeGraph buildPartialForwardGraph(
            const ForwardInput &input,
            ForwardOutput &output,
            int first_layer,
            int last_layer,
            bool has_embedding,
            bool has_lm_head) override;
        ComputeGraph buildUnifiedPipelineGraph(const ForwardInput &input, ForwardOutput &output) override;

        ComputeGraph buildForwardGraphFromSchema(const ForwardInput &input, ForwardOutput &output);
        ComputeGraph buildEmbeddingGraph(const ForwardInput &input, TensorBase *output_hidden);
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

        std::string addFinalNormToGraph(
            ComputeGraph &graph,
            TensorBase *hidden,
            TensorBase *normalized_out,
            const std::string &prev_node,
            int seq_len,
            DeviceId device,
            BufferId input_buffer_id = BufferId::HIDDEN_STATE,
            const int32_t *sequence_lengths_device = nullptr);

    protected:
        // Re-export shared ParticipantGraphCore types & scopes for Qwen subclasses & tests.
        using ParticipantGraphCore::ForwardGraphRecipe;
        using ParticipantGraphCore::ModelInvocationShape;
        using ParticipantGraphCore::ModelInvocationPrefix;
        using ParticipantGraphCore::LayerComposition;
        using ParticipantGraphCore::TerminalHeadInput;
        using ParticipantGraphCore::ForwardInputConstructionScope;
        using ParticipantGraphCore::DecodeReplicatedDenseScope;
        using ParticipantGraphCore::ForwardExecutionPhaseScope;
        using ParticipantGraphCore::PrefillCollectiveRowsScope;
        using ParticipantGraphCore::MirroredMTPHeadScope;
        using ParticipantGraphCore::MTPKVCacheOnlyScope;
        using ParticipantGraphCore::TPAllreducePlan;
        using ParticipantGraphCore::FinalNormSource;
        using ParticipantGraphCore::FinalHeadPolicy;
        using ParticipantGraphCore::FinalProjectionPolicyRequest;
        using ParticipantGraphCore::FinalProjectionPolicy;
        using ParticipantGraphCore::TerminalLogitsCollectiveRequest;

        /** @brief Build hooks binding this QwenGraphBase subclass into ParticipantGraphCore's forward shell. */
        ParticipantForwardHooks makeQwenForwardHooks();

        virtual std::unique_ptr<ModelInvocationPrefix> addModelInvocationPrefix(
            ComputeGraph &, const ForwardInput &, DeviceId, ModelInvocationShape);
        virtual std::string addModelLayerInput(
            ComputeGraph &graph, const ForwardInput &input,
            int layer, DeviceId device, const std::string &dependency, ModelInvocationPrefix &prefix);
        virtual void postLayerComposition(ComputeGraph &, const LayerComposition &) {}
        virtual void postForwardGraphComposition(
            ComputeGraph &, const ForwardInput &, DeviceId, int /*first_layer*/, int /*last_layer_exclusive*/) {}

        std::optional<PromptEmbeddingBank> promptEmbeddingPrefillReader() const
        {
            auto bank = promptEmbeddingBank();
            if (!bank || modelForwardInput().execution_phase != ForwardExecutionPhase::Prefill)
                return std::nullopt;
            return bank;
        }

        [[nodiscard]] virtual std::string ffnGraphStagePrefix(int layer_idx) const;

        [[nodiscard]] TerminalHeadInput addTerminalHeadInputToGraph(
            ComputeGraph &graph, const ForwardInput &input, const std::string &upstream, DeviceId device);

        std::string maybeAddShiftedMTPPrefillTransaction(
            ComputeGraph &graph, const ForwardInput &input,
            const std::string &dependency_node, DeviceId device)
        {
            return ParticipantGraphCore::maybeAddShiftedMTPPrefillTransaction(
                graph, input, dependency_node, device, this);
        }

        [[noreturn]] void failMissingGpuExpertGemmEngines(
            DeviceId device, int layer_idx, const std::string &reason) const;

        // =====================================================================
        // Shared Qwen Attention & Residual Building Blocks
        // =====================================================================

        [[nodiscard]] attention::AttentionExecutionPolicy resolveAttentionExecutionPolicy(
            DeviceId device, bool cache_backed) const;
        std::pair<int, int> resolveLocalHeadCounts() const;

        std::optional<ResidualBlockRead> addPreAttentionNorm(
            ComputeGraph &graph,
            const std::string &prefix,
            ActivationBuffers &buffers,
            TensorBase *norm_gamma,
            int total_tokens,
            int layer_idx,
            DeviceId device,
            bool check_hybrid_q16 = true,
            GraphLayerWorkload workload = GraphLayerWorkload::MainDecoder,
            const TensorBase *q8_reader = nullptr); ///< Weights of the next projection, if it can take INT8 rows.

        enum class ResidualBlock { Attention, FeedForward };

        ResidualBlockRead addBranchBlockRead(
            ComputeGraph &graph, const std::string &prefix, ActivationBuffers &buffers,
            int layer_idx, int rows, DeviceId device, ResidualBlock block,
            const Qwen4ExpPredictorResidualBinding *predictor = nullptr);

        void addBranchAttentionReadOnly(
            ComputeGraph &graph, const std::string &prefix,
            ActivationBuffers &buffers, int layer_idx, int rows, DeviceId device,
            const Qwen4ExpPredictorResidualBinding *predictor = nullptr);

        std::string addBranchBlockWrite(
            ComputeGraph &graph, ResidualBlockRead &&read,
            ActivationBuffers &buffers, const std::string &dependency,
            const Qwen4ExpPredictorTrunkTarget *predictor_output = nullptr);

        std::string addBranchHeadRead(
            ComputeGraph &graph, TensorBase *hidden, TensorBase *normalized_out,
            const std::string &dependency, int rows, DeviceId device, BufferId input_buffer_id);

        std::string addEmbeddingTrunkExpansion(
            ComputeGraph &graph, TensorBase *embedding, TensorBase *trunk,
            const std::string &dependency, int rows, DeviceId device);

        TensorBase *embeddingDestination(TensorBase *ordinary_trunk) const;
        BufferId embeddingBufferId() const noexcept
        {
            return config_.usesResidualTrunk() ? BufferId::QFN_EMBEDDING_ROWS : BufferId::HIDDEN_STATE;
        }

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
         * @brief Page-pool layer ordinal of a graph attention layer.
         *
         * A pool frame holds the attention layers one participant owns, in
         * model order. Recurrent (GDN) layers own no pages, so for a hybrid
         * model the ordinal counts only the full-attention layers before
         * @p stage_layer. A dense model's ordinal is its stage layer.
         * @param stage_layer Model layer of the pooled stage (global on the
         *        single-participant pooled route).
         * @throws std::invalid_argument when @p stage_layer is not a
         *         full-attention layer of this graph.
         */
        int pooledKVLayer(int stage_layer) const;
        /**
         * @brief Page-pool layer ordinal of @p stage_layer for the pooled members of this forward.
         *
         * Main-history members use pooledKVLayer(). The MTP-shifted history
         * holds only the predictor's attention layers, addressed by their
         * cache-local ordinal, which is @p stage_layer for a predictor stage.
         * @throws std::invalid_argument for a layer outside the members' pool.
         */
        int pooledKVLayerFor(const PooledKVBlockForward &member, int stage_layer) const;
        /** @return Whether this graph construction binds a pooled (paged) KV owner. */
        bool constructsPooledKV() const noexcept;
        /** @throws std::invalid_argument if @p body is not the only KV owner of a GPU graph with its exact rows. */
        void requirePagedBody(const IPagedBodyRecorder &body, const IKVCache *kv_cache, int seq_len, int batch_size,
                              const int32_t *sequence_lengths_device, DeviceId device) const;

        virtual std::optional<std::string> addModelAttentionConsumer(
            ComputeGraph &graph, const AttentionConsumerBinding &binding);
        virtual std::string addModelAttentionPreparation(
            ComputeGraph &graph, const AttentionConsumerBinding &binding);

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

        virtual std::string maybeAddEmbeddingDiagnosticCheckpoints(
            ComputeGraph &graph,
            TensorBase *source,
            BufferId source_buffer_id,
            const std::string &dependency,
            int total_tokens,
            DeviceId device)
        {
            (void)graph; (void)source; (void)source_buffer_id; (void)total_tokens; (void)device;
            return dependency;
        }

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
            (void)graph; (void)boundary; (void)source; (void)source_buffer_id;
            (void)total_tokens; (void)device; (void)sequence_lengths_device;
            return dependency;
        }

    private:
        std::optional<std::string> maybeTrimQwen4ExpTerminalLayerPrefill(
            ComputeGraph &graph,
            const ForwardInput &input,
            int layer,
            const std::string &attn_last,
            int total_tokens,
            DeviceId device);
    };

} // namespace llaminar2
