/**
 * @file DeepSeekV41Graph.h
 * @brief Participant-local DeepSeek-V4.1 graph over the shared engine services.
 *
 * Every layer is one attention stage followed by the shared routed-expert FFN, whose stream hooks add the turn to the FFN
 * and the FFN write. Single-pass hyper-connections make the read weights cross stages and layers; compressed KV, index
 * keys, shortlist and candidate blocks cross layers. All of them are arena roots with one writer.
 */
#pragma once

#include "../common/MoERoutedFFNService.h"
#include "../common/ParticipantGraphCore.h"
#include "../../execution/local_execution/graph/IGraphBuilder.h"
#include "../../kernels/deepseek41/DeepSeekV41PreAttention.h"

#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
class DeepSeekV41EngramLookup;

/** @brief Standalone graph builder of the deepseek41 GGUF architecture for one CPU participant. */
class DeepSeekV41Graph final : public IGraphBuilder
{
public:
    /** @throws std::invalid_argument without an authenticated directory or for any participant but one CPU. */
    explicit DeepSeekV41Graph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi = nullptr);
    ~DeepSeekV41Graph() override;

    std::string architectureName() const override { return "deepseek41"; }
    GraphSchema getSchema() const override;
    GraphResolverConfig getResolverConfig(int seq_len) const override;
    bool validateCoreActivationRoots(const std::function<bool(BufferId)> &has_root) const override;
    const GraphConfig &config() const override { return core_.config(); }
    int numLayers() const override { return core_.numLayers(); }
    int hiddenDim() const override { return core_.hiddenDim(); }
    bool isInitialized() const override { return core_.isInitialized(); }

    void prepareForwardGraphTemplate(DeviceId device) override { moe_.prepareForwardGraphTemplate(device); }
    [[nodiscard]] PreparedGraphTemplateStats forwardGraphTemplateStats() const override { return moe_.forwardGraphTemplateStats(); }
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
    void setModelContext(std::shared_ptr<IModelContext> model_ctx) override;
    void setSnapshotCallback(StageSnapshotCallback callback) override { core_.setSnapshotCallback(std::move(callback)); }
    const ModelBuffers &buffers() const override { return core_.buffers(); }
    bool setComputeAllPositionLogits(bool enabled) override { return core_.setComputeAllPositionLogits(enabled); }
    bool setComputeRowIndexedAllPositionLogits(bool enabled, int row_count) override { return core_.setComputeRowIndexedAllPositionLogits(enabled, row_count); }
    bool setRowIndexedAllPositionLogitRows(const std::vector<int> &selected_rows) override { return core_.setRowIndexedAllPositionLogitRows(selected_rows); }

    int relevantPromptRowsAfter(int rows) const override;
    void initializeCacheAuxiliaryState(IKVCache &cache, void *publicationStream) override;

    ComputeGraph buildForwardGraph(const ForwardInput &input, ForwardOutput &output) override;
    ComputeGraph buildFullForwardGraph(const ForwardInput &input, ForwardOutput &output) override;
    /** @throws std::invalid_argument always: a shortlist and the KV behind it cannot leave the participant. */
    ComputeGraph buildPartialForwardGraph(const ForwardInput &input, ForwardOutput &output, int first_layer, int last_layer, bool has_embedding,
                                          bool has_lm_head) override;
    /** @throws std::invalid_argument always. */
    ComputeGraph buildUnifiedPipelineGraph(const ForwardInput &input, ForwardOutput &output) override;
    ComputeGraph buildLayerGraph(const LayerContext &ctx) override;
    ComputeGraph buildAttentionGraph(const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx, int seq_len, int batch_size, IKVCache *kv_cache,
                                     const int *position_ids, DeviceId device, const std::vector<int> *sequence_lengths = nullptr,
                                     const void *position_ids_device = nullptr, const int32_t *sequence_lengths_device = nullptr) override;
    ComputeGraph buildFFNGraph(const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx, int seq_len, int batch_size, DeviceId device,
                               void *device_state_publication_stream, const int32_t *sequence_lengths_device = nullptr,
                               const int32_t *absolute_position_ids_device = nullptr) override;

    /** @name Shared routed-expert service
     * @{ */
    ComputeGraph buildDeviceMoERebalanceMaintenanceGraph(DeviceId device) override { return moe_.buildDeviceMoERebalanceMaintenanceGraph(device); }
    void resetState(void *execution_stream = nullptr) override { moe_.resetState(execution_stream); }
    void resetPrefixCacheRuntimeStateWithoutSnapshot(void *execution_stream = nullptr) override { moe_.resetPrefixCacheRuntimeStateWithoutSnapshot(execution_stream); }
    std::vector<MirroredLayerCheckpoint> mirroredLayerCheckpoints() const override { return moe_.mirroredLayerCheckpoints(); }
    /** @} */

private:
    MoERoutedModelPolicy makeMoEPolicy();
    ParticipantForwardHooks makeForwardHooks();
    /**
     * @brief Rows of the current chunk that a layer reads and computes.
     * @details Logits for every position need every row. Otherwise the head reads the last prompt row, and layers behind the
     * last KV source compute the suffix that this row depends on.
     */
    deepseek41::LayerRows rowsOf(int layer, int chunk) const;
    /** @return Trailing rows of the current chunk that a layer reads; the layer count names the vocabulary head. */
    int inputRows(int layer, int chunk) const;
    std::shared_ptr<const DeepSeekV41EngramLookup> engramLookup();

    ParticipantGraphCore core_;
    MoERoutedFFNService moe_;
    std::shared_ptr<const DeepSeekV41EngramLookup> engram_; ///< Made for the first Engram layer, after the table is materialized.
};
} // namespace llaminar2
