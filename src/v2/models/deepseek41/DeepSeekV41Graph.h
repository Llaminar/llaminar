/**
 * @file DeepSeekV41Graph.h
 * @brief Participant-local DeepSeek-V4.1 graph over the shared engine services.
 *
 * Every layer is one attention stage followed by the shared routed-expert FFN, whose stream hooks add the turn to the FFN
 * and the FFN write. Single-pass hyper-connections make the read weights cross stages and layers; compressed KV, index
 * keys, shortlist and candidate blocks cross layers. All of them are arena roots with one writer.
 */
#pragma once

#include "DeepSeekV41BufferLayout.h"
#include "../../execution/compute_stages/stages/deepseek41/DeepSeekV41GridStage.h"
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
class DeepSeekV41ChunkGraph;
class PhysicalMemoryAuthority;
namespace qwen4exp { class ImmutableLookupExecutionBoundary; }

/** @brief Standalone graph builder of the deepseek41 GGUF architecture for one participant, a CPU or a CUDA card. */
class DeepSeekV41Graph final : public IGraphBuilder
{
public:
    /** @throws std::invalid_argument without an authenticated directory or for any participant but one CPU or one CUDA card. */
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

    /** @name Bindings that the shared GPU generation installs for every model
     * @{ */
    bool setGroupedMTPVerifier(bool enabled) override { return core_.setGroupedMTPVerifier(enabled); }
    bool setMTPVerifierOutcomeGraphMode(MTPVerifierOutcomeGraphMode mode) override { return core_.setMTPVerifierOutcomeGraphMode(mode); }
    bool setMTPVerifierOutcomeGraphBinding(const MTPVerifierOutcomeGraphBinding &binding) override { return core_.setMTPVerifierOutcomeGraphBinding(binding); }
    bool setLiveMTPRequestBatchCondition(bool enabled) override { return core_.setLiveMTPRequestBatchCondition(enabled); }
    /** @} */

    int relevantPromptRowsAfter(int rows) const override;
    void initializeCacheAuxiliaryState(IKVCache &cache, void *publicationStream) override;
    /** @brief Lookup lane of the card's n-gram rows; empty on the CPU, whose stages read the table themselves. */
    std::shared_ptr<IRetainedGraphStorageBoundary> retainedStorageBoundary(DeviceId device) override;
    void bindStorageMemoryAuthority(std::shared_ptr<PhysicalMemoryAuthority> authority) override;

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
    DeviceMoEOverlayEpochExecutionBinding deviceMoEOverlayEpochExecutionBinding(DeviceId device) override { return moe_.deviceMoEOverlayEpochExecutionBinding(device); }
    MoEOverlayDeviceControllerRuntimeBinding deviceMoEOverlayControllerRuntimeBinding(DeviceId device) const override { return moe_.deviceMoEOverlayControllerRuntimeBinding(device); }
    bool finalizeMoEOverlayDeviceControllerRuntime(DeviceId device, void *publication_stream) override { return moe_.finalizeMoEOverlayDeviceControllerRuntime(device, publication_stream); }
    void retireBorrowedExecutionStreams(DeviceId device) override { moe_.retireBorrowedExecutionStreams(device); }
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
    DeepSeekV41ArenaProgram arenaProgram() const;
    /** @return The dense layers that this card computes beside others; empty for a participant that computes them alone. */
    std::optional<DeepSeekV41DenseShare> denseShare() const;
    /** @return Conversations whose state this participant keeps beside the live one. */
    int prefixSlots() const;
    std::unique_ptr<DeepSeekV41GridStage> gridStage(DeviceId device, DeepSeekV41GridStage::Operation operation) const;
    /** @return Whether the graph under construction only declares memory; its tickets are not bound and it never runs. */
    bool declaresWorkspaceOnly() const;
    /** @return The CPUs of this rank that compute experts for @p device, or nothing. */
    std::optional<MoEOverlayHostedDispatchTopology> hostedExperts(DeviceId device) const;
    /** @return Whether CPUs hold experts beside the cards. */
    bool hasCPUExperts() const;
    /** @return Whether this card exchanges the rows of CPU experts for all cards. */
    bool servesExperts() const;
    /** @return Whether the grids of this card count the routes for the whole model. All cards choose the same routes, so the one that serves the experts does. */
    bool countsRoutes() const;
    /** @brief Give the grid of a card that serves no CPU the capture units of the card that does. */
    static void followTickets(const ComputeGraph &declared, ComputeGraph &graph, const std::string &grid);
    /** @return Whether the declared FFN of a card sends rows to a CPU. */
    static bool servesCPUs(const ComputeGraph &declared);
    /** @brief Put the post grid in place of every GPU stage of a declared FFN. The CPUs serve their packets beside the grid. */
    ComputeGraph contractServedLayer(ComputeGraph declared, DeepSeekV41GridStage::PostAttention post, DeviceId device);
    /** @brief Device words of the prompt chunk that @p input describes; null for a decode step. */
    std::shared_ptr<DeepSeekV41ChunkGraph> chunkGraph(const ForwardInput &input) const;
    /** @brief Add the request of the n-gram rows before the first layer and their arrival before the first layer that reads them. */
    std::string addEngramExchange(ComputeGraph &graph, const ForwardInput &input, int layer, DeviceId device, const std::string &dependency);

    ParticipantGraphCore core_;
    MoERoutedFFNService moe_;
    std::shared_ptr<const DeepSeekV41EngramLookup> engram_; ///< Made for the first Engram layer, after the table is materialized.
    std::shared_ptr<DeepSeekV41ChunkGraph> chunk_; ///< GPU prompt chunk whose graph is being built; its stages keep it.
    std::shared_ptr<MoEOverlayActivationGridLanes> lanes_; ///< Lanes of the graph under construction to the CPUs of other ranks.
    std::unique_ptr<IComputeStage> frontier_; ///< Advances the request behind the last layer; held from its attention to its FFN.
    std::shared_ptr<PhysicalMemoryAuthority> memory_;
    std::shared_ptr<qwen4exp::ImmutableLookupExecutionBoundary> lookup_; ///< Made once, before the first graph of the card.
};
} // namespace llaminar2
