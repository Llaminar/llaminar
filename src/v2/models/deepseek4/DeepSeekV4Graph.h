/**
 * @file DeepSeekV4Graph.h
 * @brief Participant-local DeepSeek-V4 graph builder directly over neutral engine services.
 *
 * Implements `IGraphBuilder` directly by composing model-neutral
 * `ParticipantGraphCore`, `MoERoutedFFNService`, and DeepSeek-V4's own
 * `DeepSeekV4Hyperconnection` (zero Qwen inheritance or headers).
 *
 * Every main layer is:
 *   Sinkhorn HC read -> compressed sparse MQA attention -> HC write ->
 *   Sinkhorn HC read -> sqrt-softplus MoE (+ shared expert) -> HC write
 * with the residual trunk (hc x d) carried in HIDDEN_STATE. Attention state
 * lives in model-owned banks; the canonical cache carries no KV payload and
 * owns only the request frontier, positions, and reset lifecycle.
 */
#pragma once

#include "../common/MoERoutedFFNService.h"
#include "../common/ParticipantGraphCore.h"
#include "DeepSeekV4BufferLayout.h"
#include "../../execution/compute_stages/StageValueBindings.h"
#include "../../execution/local_execution/graph/IGraphBuilder.h"
#include "../../kernels/deepseek4/DeepSeekV4Kernels.h"
#include "../../kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "memory/GraphArenaStorageLayout.h"

#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>

namespace llaminar2
{
class FrozenModelWeightSet;
class DeviceGraphOrchestrator;
struct PagedBodyBinding;
namespace deepseek4 { struct PreAttentionSeats; struct DSparkPrefillHCTapeBinding; struct DeepSeekV4VerifierAttentionLayerEdges; class DeepSeekV4DrafterManifest; class DeepSeekV4PreparedDrafter; class DSparkCPUExactTargetFamily; class VerifierUndoRegistry; }
struct DeepSeekV4AttentionShard;

/** @brief DeepSeek-V4 (deepseek4 GGUF) standalone graph builder. */
class DeepSeekV4Graph final : public IGraphBuilder
{
public:
    explicit DeepSeekV4Graph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi = nullptr);
    ~DeepSeekV4Graph() override = default;

    DeepSeekV4Graph(const DeepSeekV4Graph &) = delete;
    DeepSeekV4Graph &operator=(const DeepSeekV4Graph &) = delete;

    /**
     * @brief Declare the arena roots of the grouped CUDA verifier.
     * @param model Target geometry.
     * @param pending Workspace of the retained widths.
     * @param localHeads Attention heads this participant owns; all heads for a whole target.
     * @param members Participants of the target. With several, each projects its own vocabulary shard into a bank of its own and gathers the others.
     */
    [[nodiscard]] static std::vector<GraphArenaStorageEntry> declareCUDAExactVerifierActivations(
        const DeepSeekV4Config &model, const deepseek4::DeepSeekV4VerifierWorkspace &pending, int localHeads, int members = 1);

    [[nodiscard]] std::unique_ptr<DeepSeekV4Graph> makeCUDAExactVerifier(
        BufferArena &arena, std::shared_ptr<const deepseek4::DeepSeekV4VerifierWorkspace> pending);

    [[nodiscard]] std::vector<ComputeGraph> buildCUDAExactVerifierFamily(IKVCache &cache, void *stream);
    [[nodiscard]] ComputeGraph buildCUDAAcceptedBankLeaf(const IKVCache &cache) const;
    void enqueueCUDAAcceptedFrontier(IKVCache &cache, void *stream) const;

    // =========================================================================
    // IGraphBuilder Interface
    // =========================================================================

    std::string architectureName() const override { return "deepseek4"; }
    GraphSchema getSchema() const override;
    bool validateCoreActivationRoots(const std::function<bool(BufferId)> &has_root) const override;
    GraphResolverConfig getResolverConfig(int seq_len) const override;
    const GraphConfig &config() const override { return core_.config(); }
    /** @brief The dense grid inventory spans prefill and initial generation admission. */
    sampling_math::DeviceGenerationForwardFailurePolicy deviceGenerationForwardFailurePolicy() const override;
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
    void setArena(BufferArena *arena) override;
    BufferArena *arena() const { return core_.arena(); }
    void setPreparedWeightStore(PreparedWeightStore *store) override { core_.setPreparedWeightStore(store); }
    void setCPUCurrentBatchLLEPPhysicalExecutor(ICPUCurrentBatchLLEPPhysicalExecutor *executor) override { core_.setCPUCurrentBatchLLEPPhysicalExecutor(executor); }
    void setModelContext(std::shared_ptr<IModelContext> model_ctx) override;
    void setSnapshotCallback(StageSnapshotCallback callback) override { core_.setSnapshotCallback(std::move(callback)); }
    const ModelBuffers &buffers() const override { return core_.buffers(); }

    bool setComputeAllPositionLogits(bool enabled) override { return core_.setComputeAllPositionLogits(enabled); }
    bool setGroupedMTPVerifier(bool enabled) override { return core_.setGroupedMTPVerifier(enabled); }
    bool setMTPVerifierOutcomeGraphMode(MTPVerifierOutcomeGraphMode mode) override { return core_.setMTPVerifierOutcomeGraphMode(mode); }
    bool setMTPVerifierOutcomeGraphBinding(const MTPVerifierOutcomeGraphBinding &binding) override { return core_.setMTPVerifierOutcomeGraphBinding(binding); }
    bool setLiveMTPRequestBatchCondition(bool enabled) override { return core_.setLiveMTPRequestBatchCondition(enabled); }
    bool setComputeRowIndexedAllPositionLogits(bool enabled, int row_count) override { return core_.setComputeRowIndexedAllPositionLogits(enabled, row_count); }
    bool setRowIndexedAllPositionLogitRows(const std::vector<int> &selected_rows) override { return core_.setRowIndexedAllPositionLogitRows(selected_rows); }

    void sealCPUTargetCapture(std::shared_ptr<const deepseek4::DeepSeekV4DrafterManifest> manifest);
    void sealCPUPairedPrefill(std::shared_ptr<const deepseek4::DeepSeekV4PreparedDrafter> sidecar);
    [[nodiscard]] static GraphArenaStorageEntry declareCUDAPrefillHCTape(
        const deepseek4::DeepSeekV4DrafterManifest &manifest, DeviceId device);
    void sealCUDAPrefillHCTape(std::shared_ptr<const deepseek4::DeepSeekV4PreparedDrafter> sidecar);
    void sealCUDAPairedPrefill(std::shared_ptr<const deepseek4::DeepSeekV4PreparedDrafter> sidecar,
        const FrozenModelWeightSet *target = nullptr);

    ComputeGraph buildForwardGraph(const ForwardInput &input, ForwardOutput &output) override;
    /**
     * @brief Build one body of a serving session. Its recorder names the state of the requests (PagedBodyBinding::model).
     *
     * A piece of one prompt is an ordinary prefill chunk that uses the state of its seat.
     * For one token of each request, a second builder of makeCUDAExactVerifier() takes over. The rows are those of the grouped verifier, but each
     * belongs to another request: they use the state of their seats, and none is ever rejected.
     * @throws std::invalid_argument for another body, or without the memory for it (deepseek_v4_serving_rows).
     */
    ComputeGraph buildCUDAServingBody(const ForwardInput &input, ForwardOutput &output);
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

    void initializeCacheAuxiliaryState(IKVCache &cache, void *publicationStream) override;
    void appendPrefixCacheFingerprintMaterial(PrefixFingerprintMaterial &material) const override;

    // =========================================================================
    // Shared MoE Service Forwarding
    // =========================================================================

    ComputeGraph buildDeviceMoERebalanceMaintenanceGraph(DeviceId device) override { return moe_.buildDeviceMoERebalanceMaintenanceGraph(device); }
    DeviceMoEOverlayEpochExecutionBinding deviceMoEOverlayEpochExecutionBinding(DeviceId device) override { return moe_.deviceMoEOverlayEpochExecutionBinding(device); }
    void resetState(void *execution_stream = nullptr) override { moe_.resetState(execution_stream); }
    void resetPrefixCacheRuntimeStateWithoutSnapshot(void *execution_stream = nullptr) override { moe_.resetPrefixCacheRuntimeStateWithoutSnapshot(execution_stream); }
    size_t prefixCacheRuntimeStateCapacity() const override { return moe_.prefixCacheRuntimeStateCapacity(); }
    bool capturePrefixCacheRuntimeState(std::vector<uint8_t> &state, void *stream) override { return moe_.capturePrefixCacheRuntimeState(state, stream); }
    PrefixCacheRuntimeRestoreResult restorePrefixCacheRuntimeState(std::span<const uint8_t> state, void *stream) override { return moe_.restorePrefixCacheRuntimeState(state, stream); }
    bool prefixCacheRuntimeStateRequiresDeviceRehydration() const override { return moe_.prefixCacheRuntimeStateRequiresDeviceRehydration(); }
    void completePrefixCacheRuntimeStateDeviceRehydration() override { moe_.completePrefixCacheRuntimeStateDeviceRehydration(); }
    DeviceMoECurrentBatchLLEPEvidenceSource deviceMoECurrentBatchLLEPEvidenceSource(DeviceId device) const override { return moe_.deviceMoECurrentBatchLLEPEvidenceSource(device); }
    MoEOverlayDeviceControllerRuntimeBinding deviceMoEOverlayControllerRuntimeBinding(DeviceId device) const override { return moe_.deviceMoEOverlayControllerRuntimeBinding(device); }
    bool finalizeMoEOverlayDeviceControllerRuntime(DeviceId device, void *publication_stream) override { return moe_.finalizeMoEOverlayDeviceControllerRuntime(device, publication_stream); }
    void retireBorrowedExecutionStreams(DeviceId device) override { moe_.retireBorrowedExecutionStreams(device); }
    std::vector<MirroredLayerCheckpoint> mirroredLayerCheckpoints() const override { return moe_.mirroredLayerCheckpoints(); }

    std::optional<PromptEmbeddingBank> promptEmbeddingBank() const override;

    /** @return Verifier undo registry populated by serving decode bodies with width > 1, if any. */
    [[nodiscard]] std::shared_ptr<const deepseek4::VerifierUndoRegistry> servingVerifierUndo() const noexcept
    {
        return serving_rows_builder_ ? serving_rows_builder_->verifier_undo_ : verifier_undo_;
    }

private:
    /** @brief Give the stages of one layer the state of the requests that a CPU serving step computes. */
    void bindServingState(ComputeGraph &graph, int layer, const std::string &prefix) const;
    /**
     * @brief Typed per-layer graph producer frontiers populated during construction.
     *
     * Eliminates all string-guessing of Qwen/MoE internal node names (`q_norm_rope`,
     * `wo_a`, `wo_b`, `wo_b_sum`, `local_ffn/ffn_sum`, `attention`/`raw_store`)
     * in post-layer lowering and terminal trunk borrow.
     */
    struct LayerFrontiers
    {
        std::string q_norm_rope_node;
        std::string shortlist_node;
        std::string attention_node;
        std::string raw_store_node;
        std::string wo_a_node;
        std::string wo_b_node;
        std::string projection_sum_node;
        std::string ffn_sum_node;
        std::string ffn_prefix;
        std::string local_fragments_node;
        std::string shared_partial_node;
        std::string ordered_return_node;
        std::string combine_node;
        TensorBase *terminal_row = nullptr; ///< Set when everything behind this prefill attention keeps only the row that the head reads.
        [[nodiscard]] const std::int32_t *terminalCount() const { return static_cast<const std::int32_t *>(terminal_row->gpu_data_ptr()); }
        std::shared_ptr<const deepseek4::DeepSeekV4VerifierAttentionLayerEdges> verifier; ///< Members of the verifier's first-half grid.
        std::size_t verifier_participant_layer = 0; ///< Index of the layer in the verifier's banks.
    };

    ParticipantForwardHooks makeForwardHooks();
    MoERoutedModelPolicy makeMoEPolicy();
    void attachAuxiliaryState(IKVCache &cache, void *publicationStream) const;
    void postLayerComposition(ComputeGraph &graph, const ParticipantLayerComposition &composition);
    [[nodiscard]] bool declaresResidentLocalWholeExperts(DeviceId device) const;
    [[nodiscard]] std::optional<MoEOverlayHostedDispatchTopology> hostedDispatchFamilyTopology(DeviceId device) const;
    [[nodiscard]] std::optional<MoEOverlayHostedDispatchTopology> hostedDispatchTopologyForForward(DeviceId device) const;
    [[nodiscard]] deepseek4::CountedRoutedArithmetic countedRoutedArithmetic() const;
    /**
     * @return For a CUDA verifier builder in the arithmetic family whose ordinary decode runs the dataflow programs: the storage of the
     *         committed index keys. Its rows then run as ordinary decode rows on the committed attention state, and the accepted-bank leaf
     *         restores what uncommitted rows replaced. Absent: the rows read tentative banks, and the leaf publishes the accepted prefix.
     */
    [[nodiscard]] std::optional<deepseek4::IndexerStorage> verifierDecodeRows() const;
    [[nodiscard]] std::vector<deepseek4::DeepSeekV4PrefillFacts> deepSeekV4PrefillArithmeticRosterFacts() const;
    [[nodiscard]] bool declaresResidentLocalWholeExpertsFamily(DeviceId device) const;
    [[nodiscard]] std::optional<deepseek4::PostAttentionBoundary> postAttentionBoundaryFamily(DeviceId device) const;
    [[nodiscard]] DeepSeekV4AttentionShard attentionShard(DeviceId device) const;
    [[nodiscard]] bool hasDenseAttentionTP() const;
    DeepSeekV4StateLayout stateLayout() const;
    deepseek4::ImageSentinelIds imageSentinelIds() const;
    std::optional<IntInput> imageTokens(int rows, DeviceId device) const;
    /** @return Whether this forward's head reads one row of the last layer and nothing else needs the others. */
    [[nodiscard]] bool headReadsOneRow(int layer, DeviceId device) const;
    const std::int32_t *cudaAcceptedCounts() const;
    void requireOriginalCUDAPrefillTapeInput(const ForwardInput &input) const;
    void appendCUDAPairedPrefill(ComputeGraph &graph, const ForwardInput &input) const;
    void retireCPUPairedPrefill() noexcept;

    friend class deepseek4::DSparkCPUExactTargetFamily;
    friend class DeviceGraphOrchestrator;

    struct UnpairedDefinitionStarted {};
    struct CPUPairedDefinitionRetired {};
    using CaptureManifest = std::shared_ptr<const deepseek4::DeepSeekV4DrafterManifest>;

    ParticipantGraphCore core_;
    MoERoutedFFNService moe_;
    std::unordered_map<int, LayerFrontiers> layer_frontiers_; ///< Construction-only typed producer handles per layer.
    std::variant<std::monostate, UnpairedDefinitionStarted, CaptureManifest, CPUPairedDefinitionRetired> cpu_capture_;
    std::shared_ptr<const deepseek4::DeepSeekV4PreparedDrafter> cpu_prefill_sidecar_;
    /** @brief Whether the forwards must publish HC means; NextN reads the final residual in place instead. */
    [[nodiscard]] bool capturesCUDATape() const noexcept;
    /**
     * @brief Bind the DSpark observation of one layer.
     * @param layer Global target layer.
     * @param rows Live prefix of a counted prefill, or nullptr for fixed verifier rows.
     * @return nullopt if no tape is captured or the layer is not a tap.
     */
    [[nodiscard]] std::optional<deepseek4::DSparkPrefillHCTapeBinding> layerTape(int layer, const DeviceRowRange *rows = nullptr) const;
    std::shared_ptr<const deepseek4::DeepSeekV4PreparedDrafter> cuda_prefill_tape_; ///< The sealed CUDA drafter of either method.
    /** @return The state that a layer uses in serving_body_. */
    deepseek4::PreAttentionSeats servingSeats(int layer) const;
    std::unique_ptr<DeepSeekV4Graph> serving_rows_builder_; ///< Of the decode bodies of a serving session; made for the first one.
    const PagedBodyBinding *serving_body_ = nullptr; ///< While a body of a serving session is built: the state of its requests.
    std::shared_ptr<deepseek4::VerifierUndoRegistry> verifier_undo_; ///< Committed state that the layers of a decode-rows verifier report.
    const FrozenModelWeightSet *cuda_prefill_target_ = nullptr; ///< Owner of the embedding NextN joins; outlives this graph.
    enum class CUDAPrefillPublication { TapeOnly, JoinedContext };
    CUDAPrefillPublication cuda_prefill_publication_ = CUDAPrefillPublication::TapeOnly;
};
} // namespace llaminar2
