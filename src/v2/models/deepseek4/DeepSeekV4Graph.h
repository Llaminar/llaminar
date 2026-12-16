/**
 * @file DeepSeekV4Graph.h
 * @brief Participant-local DeepSeek-V4 graph over shared MoE stages and DeepSeek-V4 primitives.
 *
 * Every main layer is
 *   Sinkhorn HC read -> compressed sparse MQA attention -> HC write ->
 *   Sinkhorn HC read -> sqrt-softplus MoE (+ shared expert) -> HC write
 * with the residual trunk (hc x d) carried in HIDDEN_STATE. Embedding expansion,
 * the block read/write pairing and the terminal head read reuse the
 * QwenGraphBase residual-trunk hooks introduced for Qwen4Exp. Projections use
 * ordinary prepared GEMM stages; DeepSeek-V4 arithmetic and position-indexed
 * state banks use DeepSeekV4PrimitiveStage. Attention state lives in
 * model-owned banks; the canonical cache carries no KV payload and owns only the
 * request frontier, positions and reset lifecycle, as for every other model.
 *
 * Scope: one request per graph. The continuation is one CPU or CUDA
 * participant (routed experts may live on ExpertOverlay tiers) or a rank-local
 * CUDA tensor-parallel domain; see DeepSeekV4TopologySupport.h. Model-owned
 * banks are archived through DeepSeekV4AuxiliaryState. A DSpark sidecar runs
 * on one CPU continuation or a dedicated CUDA verifier pair but is not
 * admitted (issue #94); learned MTP and pipeline parallelism are not
 * admitted.
 */
#pragma once

#include "../qwen35moe/Qwen35MoEGraph.h"
#include "DeepSeekV4BufferLayout.h"
#include "../../execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "../../kernels/deepseek4/DeepSeekV4Kernels.h"
#include "../../kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "../../kernels/deepseek4/DeepSeekV4PrefillSparseRecipe.h"
#include "memory/GraphArenaStorageLayout.h"

#include <array>
#include <optional>
#include <string_view>
#include <variant>
#include <vector>

namespace llaminar2
{
class DeviceGraphOrchestrator;
namespace deepseek4 { class DeepSeekV4DSparkManifest; class DeepSeekV4DSparkPreparedSidecar; class DSparkCPUExactTargetFamily; }
struct DeepSeekV4AttentionShard;

/** @brief DeepSeek-V4 (deepseek4 GGUF) graph builder. */
class DeepSeekV4Graph final : public Qwen35MoEGraph
{
public:
    /** @brief Construct a declaration; the production factory injects its model context next. */
    explicit DeepSeekV4Graph(const GraphConfig &config, std::shared_ptr<IMPIContext> mpi = nullptr);

    /**
     * @brief Declare exact CUDA verifier activation roots for PMA admission.
     * @param model Original target geometry.
     * @param pending Participant-local pending layout and maximum retained width.
     * @return Physical root declarations shared by planning and materialization.
     */
    [[nodiscard]] static std::vector<GraphArenaStorageEntry> declareCUDAExactVerifierActivations(
        const DeepSeekV4Config &model, const deepseek4::DeepSeekV4VerifierWorkspace &pending);

    /**
     * @brief Derive an exact CUDA verifier from this prepared ordinary target.
     * @param arena Admitted verifier view borrowing the original cache roots.
     * @param pending Exact verifier workspace layout for the original device.
     * @return Builder retaining the original model and prepared weight bindings.
     */
    [[nodiscard]] std::unique_ptr<DeepSeekV4Graph> makeCUDAExactVerifier(
        BufferArena &arena, std::shared_ptr<const deepseek4::DeepSeekV4VerifierWorkspace> pending) const;

    /**
     * @brief Build every exact width of this admitted CUDA verifier.
     * @param cache Original target cache retained by the caller.
     * @param stream Exact native stream for all leaves.
     * @return Graphs indexed by width minus one, borrowing this builder's arena.
     */
    [[nodiscard]] std::vector<ComputeGraph> buildCUDAExactVerifierFamily(IKVCache &cache, void *stream);

    /**
     * @brief Build the CUDA accepted-bank transaction leaf without advancing the cache.
     * @param cache Original cache owning both committed banks and the device frontier.
     * @return Cold graph borrowing the verifier's dedicated device count root and pending banks.
     */
    [[nodiscard]] ComputeGraph buildCUDAAcceptedBankLeaf(const IKVCache &cache) const;

    /**
     * @brief Enqueue the original cache frontier update in its retained native fragment.
     * @param cache Original target cache.
     * @param stream Explicit stream ordered after accepted target and draft state.
     */
    void enqueueCUDAAcceptedFrontier(IKVCache &cache, void *stream) const;

    std::string architectureName() const override { return "deepseek4"; }
    GraphSchema getSchema() const override;
    GraphResolverConfig getResolverConfig(int seq_len) const override;
    void setArena(BufferArena *arena) override;
    /**
     * @brief Seal the original target builder's CPU HC tape before its first forward definition.
     * @param manifest Exact active pair owned by this model's source loader.
     * @details The original arena is already admitted and materialized. This
     * only records the tape producer; it does not select or enable a runner policy.
     */
    void sealCPUTargetCapture(std::shared_ptr<const deepseek4::DeepSeekV4DSparkManifest> manifest);
    /**
     * @brief Seal the ordinary CPU prefill's original draft-context publication before any forward is built.
     * @param sidecar Exact prepared draft source on this original admitted target participant and arena.
     * @details This binds the manifested tape plus FC/KV and ring actors. The request owner still owns placement,
     * prefill geometry, and frontier publication. It cannot be applied to a tentative verifier builder.
     */
    void sealCPUPairedPrefill(std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> sidecar);
    /**
     * @brief Quote and register the same dedicated CUDA target HC root.
     * @param manifest Original checkpoint capture width and committed window.
     * @param device Exact CUDA participant owning this graph.
     * @return Physical arena declaration for the caller's cold plan.
     */
    [[nodiscard]] static GraphArenaStorageEntry declareCUDAPrefillHCTape(
        const deepseek4::DeepSeekV4DSparkManifest &manifest, DeviceId device);
    /**
     * @brief Attach the original prepared pair and admitted HC root to counted CUDA prefill only.
     * @param sidecar Source-authenticated native owner on the original target participant.
     * @details Must precede forward construction. No allocation, draft KV, or generation authority is installed here.
     */
    void sealCUDAPrefillHCTape(std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> sidecar);
    /**
     * @brief Seal the counted prefill's original tape → FC/KV → frontier transaction.
     * @param sidecar Native paired source and immutable prepared operands on the admitted CUDA endpoint.
     * @details The canonical arena already owns the fully accounted tape and packed ring.
     */
    void sealCUDAPairedPrefill(std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> sidecar);
    /**
     * @brief Build the requested forward only after validating the exact verifier leaf contract.
     * @param input Original forward scope, including the borrowed committed cache for verification.
     * @param output Existing forward publication destination.
     * @return Participant-local ordinary or explicitly requested tentative graph.
     */
    ComputeGraph buildForwardGraph(const ForwardInput &input, ForwardOutput &output) override;
    /**
     * @brief Validate the frontier-only cache and publish the carried state banks.
     * @details The raw window ring and FP32 compressor state are read by a
     * graph before it overwrites them (they carry the previous chunk's rows),
     * so they are graph-external inputs that must be device-valid before the
     * first transaction. They are zeroed and published once here, before any
     * capture; their bytes are never read for positions this request has not
     * written, so request reset needs no further publication. The pools are
     * always produced in-graph before their readers.
     */
    void initializeCacheAuxiliaryState(IKVCache &cache, void *publicationStream) override;
    /**
     * @brief Add the sealed dense-TP prompt-image publication to prefix fingerprints.
     * @details Under dense TP, image-span attention and vision routing on
     * sentinel ids exist only when rank admission sealed rooted publication
     * from `--mmproj`, so archives of the two arithmetic contracts must not
     * mix. The field is appended only for that sealed policy: text TP and the
     * singleton (whose policy follows the checkpoint) keep their previously
     * published fingerprint bytes.
     */
    void appendPrefixCacheFingerprintMaterial(PrefixFingerprintMaterial &material) const override;

private:
    /**
     * @brief Attach the prefix-archive owner of this graph's attention banks to its canonical cache.
     * @param cache Frontier-only cache of model_state layers.
     * @param publicationStream Exact stream that materialized the banks; null for CPU.
     */
    void attachAuxiliaryState(IKVCache &cache, void *publicationStream) const;

public:

    /** @brief DeepSeek-V4 compressed sparse attention block (one participant). */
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

private:
    /** @copydoc Qwen35MoEGraph::buildFFNGraph */
    ComputeGraph buildFFNGraph(const LayerWeights &layer, ActivationBuffers &buffers, int layer_idx, int seq_len,
        int batch_size, DeviceId device, void *device_state_publication_stream, const std::int32_t *sequence_lengths_device,
        const std::int32_t *absolute_position_ids_device) override;

    /** @copydoc QwenGraphBase::postLayerComposition */
    void postLayerComposition(ComputeGraph &graph, const LayerComposition &composition) override;
    /** @copydoc Qwen35MoEGraph::declaresResidentLocalWholeExperts */
    bool declaresResidentLocalWholeExperts(DeviceId device) const override;
    /** @brief Resolve GPU grouped eligibility from shared model and TP facts. */
    [[nodiscard]] deepseek4::CountedRoutedArithmetic countedRoutedArithmetic() const;
    /** @brief Ordered prefill-arithmetic roster facts (empty when not CUDA). */
    [[nodiscard]] std::vector<deepseek4::DeepSeekV4PrefillFacts> deepSeekV4PrefillArithmeticRosterFacts() const;
    /** @brief Config-only resident family predicate (no forward input). */
    [[nodiscard]] bool declaresResidentLocalWholeExpertsFamily(DeviceId device) const;
    /**
     * @brief ONE family -> PostAttentionBoundary mapping.
     * @return Dense TP -> LocalIntermediateShard; hosted family -> ColocatedCPU;
     * resident family -> DeviceOnly; otherwise std::nullopt (base-FFN family).
     * @throws std::logic_error if two family predicates hold.
     */
    [[nodiscard]] std::optional<deepseek4::PostAttentionBoundary> postAttentionBoundaryFamily(DeviceId device) const;
    /** @return Whole-group attention geometry from the same participant assignment as the arena and prepared source. */
    [[nodiscard]] DeepSeekV4AttentionShard attentionShard(DeviceId device) const;
    /** @return Whether this graph retains a declared multi-participant dense attention domain. */
    [[nodiscard]] bool hasDenseAttentionTP() const;
    /** @brief State-bank geometry derived from the admitted raw-ring allocation. */
    DeepSeekV4StateLayout stateLayout() const;
    /** @return The vision image bank and position map of a vision checkpoint. */
    std::optional<PromptEmbeddingBank> promptEmbeddingBank() const override;
    /** @return Vision sentinel ids of a vision checkpoint, or the disabled set for text-only. */
    deepseek4::ImageSentinelIds imageSentinelIds() const;
    /** @return Vision: this forward's execution-device token row; nullopt for text-only checkpoints. */
    std::optional<Qwen4ExpIntInput> imageTokens(int rows, DeviceId device) const;
    friend class deepseek4::DSparkCPUExactTargetFamily; ///< Borrow exactly this target's original prepared owners.
    /** @return Resident executed/accepted words from the admitted CUDA count root. */
    const std::int32_t *cudaAcceptedCounts() const;
    friend class DeviceGraphOrchestrator; ///< Retires all program and workspace borrowers before the arena.
    /** @brief Authenticate original request, chunk, and cache pointer lineage without reading device counts. */
    void requireOriginalCUDAPrefillTapeInput(const ForwardInput &input) const;
    /** @brief Join the paired ring writes before the sole original cache-frontier publisher. */
    void appendCUDAPairedPrefill(ComputeGraph &graph, const ForwardInput &input) const;
    /** @brief Withdraw the paired definition after all its executable borrowers retire. */
    void retireCPUPairedPrefill() noexcept;
    struct UnpairedDefinitionStarted {}; ///< Cold binding is closed after the original unpaired forward starts.
    struct CPUPairedDefinitionRetired {}; ///< The original CPU pair cannot bind a replacement arena or execute again.
    using CaptureManifest = std::shared_ptr<const deepseek4::DeepSeekV4DSparkManifest>;
    std::variant<std::monostate, UnpairedDefinitionStarted, CaptureManifest, CPUPairedDefinitionRetired> cpu_capture_;
    std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> cpu_prefill_sidecar_; ///< Only an admitted ordinary target binds the joined prefill.
    std::shared_ptr<const deepseek4::DeepSeekV4DSparkPreparedSidecar> cuda_prefill_tape_; ///< Immutable original pair owns the tape geometry.
    enum class CUDAPrefillPublication { TapeOnly, JoinedContext };
    CUDAPrefillPublication cuda_prefill_publication_ = CUDAPrefillPublication::TapeOnly;
    const std::vector<deepseek4::CountedSparseRecipe> counted_sparse_layer_recipes_; ///< One roster for every prefix extension and retained family member.
};
} // namespace llaminar2
