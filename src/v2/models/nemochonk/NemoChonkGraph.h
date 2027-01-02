/**
 * @file NemoChonkGraph.h
 * @brief Persistent cooperative per-layer megakernel graph builder for NemoChonk.
 *
 * Implements `IGraphBuilder` directly by composing model-neutral
 * `ParticipantGraphCore` (zero Qwen inheritance or headers). Wires the entire
 * 40-layer NemoChonk trunk (32 GDP + 8 NoPE Sparse MQA+DSA, 4 DenseFFN +
 * 28 Latent Shortcut MoE + 8 mixer-only layers, 3-stream constant Wide Residual)
 * and blk.40 MTP sidecar using ONLY persistent cooperative megakernels +
 * canonical PeerPush AllReduces.
 */
#pragma once

#include "NemoChonkBufferId.h"
#include "../common/ParticipantGraphCore.h"
#include "../../execution/local_execution/graph/IGraphBuilder.h"

#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace llaminar2
{
    class NemoChonkStageResidency;

    class NemoChonkGraph final : public IGraphBuilder
    {
    public:
        explicit NemoChonkGraph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi = nullptr);
        ~NemoChonkGraph() override = default;

        NemoChonkGraph(const NemoChonkGraph &) = delete;
        NemoChonkGraph &operator=(const NemoChonkGraph &) = delete;

        std::string architectureName() const override { return "nemochonk"; }
        GraphSchema getSchema() const override;
        GraphResolverConfig getResolverConfig(int seq_len) const override;
        const GraphConfig &config() const override { return core_.config(); }
        int numLayers() const override { return core_.numLayers(); }
        int hiddenDim() const override { return core_.hiddenDim(); }
        bool isInitialized() const override { return core_.isInitialized(); }

        void prepareForwardGraphTemplate(DeviceId device) override { core_.prepareForwardGraphTemplate(device); }
        [[nodiscard]] PreparedGraphTemplateStats forwardGraphTemplateStats() const override { return core_.forwardGraphTemplateStats(); }

        void setPipelineConfig(std::shared_ptr<PipelineConfig> pipeline_config) override { core_.setPipelineConfig(std::move(pipeline_config)); }
        void setPPContext(int from_stage, int to_stage, ILocalPPContext *pp_ctx) override { core_.setPPContext(from_stage, to_stage, pp_ctx); }
        void setTPContext(const std::string &domain_name, ITPContext *tp_ctx) override { core_.setTPContext(domain_name, tp_ctx); }
        void setWeights(const ModelWeights &weights) override { core_.setWeights(weights); }
        void setWeightBindings(const ModelWeightBindings &bindings) override { core_.setWeightBindings(bindings); }
        void setDecodeReplicatedDenseWeightBindings(const ModelWeightBindings &bindings) override { core_.setDecodeReplicatedDenseWeightBindings(bindings); }
        void setBuffers(const ModelBuffers &buffers) override { core_.setBuffers(buffers); }
        void setArena(BufferArena *arena) override { core_.setArena(arena); }
        void setPreparedWeightStore(PreparedWeightStore *store) override { core_.setPreparedWeightStore(store); }
        void setCPUCurrentBatchLLEPPhysicalExecutor(ICPUCurrentBatchLLEPPhysicalExecutor *executor) override { core_.setCPUCurrentBatchLLEPPhysicalExecutor(executor); }
        void setModelContext(std::shared_ptr<IModelContext> model_ctx) override { core_.setModelContext(std::move(model_ctx)); }
        void setSnapshotCallback(StageSnapshotCallback callback) override { core_.setSnapshotCallback(std::move(callback)); }
        const ModelBuffers &buffers() const override { return core_.buffers(); }

        bool setComputeAllPositionLogits(bool enabled) override { return core_.setComputeAllPositionLogits(enabled); }
        bool setGroupedMTPVerifier(bool enabled) override { return core_.setGroupedMTPVerifier(enabled); }
        bool setMTPVerifierOutcomeGraphMode(MTPVerifierOutcomeGraphMode mode) override { return core_.setMTPVerifierOutcomeGraphMode(mode); }
        bool setMTPVerifierOutcomeGraphBinding(const MTPVerifierOutcomeGraphBinding &binding) override { return core_.setMTPVerifierOutcomeGraphBinding(binding); }
        bool setLiveMTPRequestBatchCondition(bool enabled) override { return core_.setLiveMTPRequestBatchCondition(enabled); }
        bool setComputeRowIndexedAllPositionLogits(bool enabled, int row_count) override { return core_.setComputeRowIndexedAllPositionLogits(enabled, row_count); }
        bool setRowIndexedAllPositionLogitRows(const std::vector<int> &selected_rows) override { return core_.setRowIndexedAllPositionLogitRows(selected_rows); }

        void initializeCacheAuxiliaryState(IKVCache &cache, void *publicationStream) override;

        ComputeGraph buildForwardGraph(const ForwardInput &input, ForwardOutput &output) override;
        ComputeGraph buildFullForwardGraph(const ForwardInput &input, ForwardOutput &output) override;
        ComputeGraph buildPartialForwardGraph(
            const ForwardInput &input,
            ForwardOutput &output,
            int first_layer,
            int last_layer,
            bool has_embedding,
            bool has_lm_head) override;
        ComputeGraph buildUnifiedPipelineGraph(const ForwardInput &input, ForwardOutput &output) override;
        ComputeGraph buildLayerGraph(const LayerContext &ctx) override;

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
            const int32_t *sequence_lengths_device = nullptr) override;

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

        ComputeGraph buildMTPGraph(
            int depth,
            const MTPDepthWeightBindings &weights,
            const MTPForwardInput &input,
            MTPForwardOutput &output) override;

        [[nodiscard]] MTPSidecarStateContract mtpSidecarStateContract() const noexcept override
        {
            return {
                .main_state = MTPSidecarMainStatePolicy::Preserved,
                .shifted_row = MTPShiftedRowPublicationPolicy::TargetVerifierAuthoritative,
            };
        }

        uint32_t modelPrivateBufferCount() const noexcept override { return nemochonk::kModelBufferCount; }
        std::span<const char *const> modelPrivateBufferNames() const noexcept override { return nemochonk::kModelBufferNames; }
        std::vector<BufferId> resetZeroExtensionBufferIds() const override
        {
            return {
                nemochonk::NEMOCHONK_GDP_CONV_STATE,
                nemochonk::NEMOCHONK_GDP_RECURRENCE_STATE,
                nemochonk::NEMOCHONK_MQA_K_CACHE,
                nemochonk::NEMOCHONK_MQA_V_CACHE,
                nemochonk::NEMOCHONK_IDX_K_CACHE,
            };
        }

        bool validateCoreActivationRoots(
            const std::function<bool(BufferId)> &has_root) const override;
        bool validateMTPSidecarBuffers(
            bool kv_cache_only,
            const std::function<bool(BufferId)> &has_root) const override;
        bool usesFragmentedMTPSidecarDiagnosticBuffers() const noexcept override
        {
            return false;
        }

    private:
        ParticipantForwardHooks makeForwardHooks();

        std::optional<std::string> buildMegakernelTrunkAndFinalNorm(
            ComputeGraph &graph,
            const ForwardInput &input,
            TensorBase *embed_output,
            const std::string &prev_node,
            int total_tokens,
            DeviceId device);

        PreparedWeightRef findPreparedRef(const std::string &name, DeviceId device) const;
        NemoChonkStageResidency &stageResidency(DeviceId device);

        ParticipantGraphCore core_;
        std::shared_ptr<NemoChonkStageResidency> stage_residency_;
    };

} // namespace llaminar2
