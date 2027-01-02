/**
 * @file DeepSeekV4PrimitiveStage.h
 * @brief Declarative backend-neutral DeepSeek-V4 stages with mandatory arena bindings.
 *
 * One closed operation variant per DeepSeek-V4 primitive. The binding
 * vocabulary (typed arena views, borrowed execution-owner INT32 inputs,
 * immutable FP32 model weights and row extents) comes from the model-neutral
 * StageValueBindings contract so every architecture composes through the same
 * graph contracts. Projections and ordinary norms stay in their existing
 * prepared GEMM/RMSNorm stages; this stage owns only model-specific arithmetic
 * and position-indexed state banks (raw window ring, compressor rings and
 * compressed pools, stored as packed records in INT32 arena words whose layout
 * is owned by DeepSeekV4KVFormat.h). All views and policies are sealed at construction;
 * execute verifies prepared storage and submits on the exact executor stream.
 */
#pragma once
#include "../../IComputeStage.h"
#include "../../StageParamsBase.h"
#include "../../StageValueBindings.h"
#include "../../../local_execution/graph/PreparedStorageSeal.h"
#include "../../../../kernels/deepseek4/DeepSeekV4Kernels.h"
#include "../../../../kernels/cpu/deepseek4/CPUDeepSeekV4GroupedFast.h"
#include "../../../../kernels/IKVCache.h"

#include <memory>
#include <optional>
#include "execution/moe/ICUDANativeArrivalCaptureStage.h"

#include <variant>
#include <vector>

namespace llaminar2
{
class PooledKVBlockForward;

/** @brief Immutable model weight in any native format (Q8_0/BF16/FP32/INT32 payload). */
struct DeepSeekV4NativeWeightBinding
{
    const TensorBase *tensor; ///< Frozen model-owned tensor; its native type selects decoding.
    /** @brief Bind the exact native model tensor without taking ownership. */
    explicit DeepSeekV4NativeWeightBinding(const TensorBase &source) : tensor(&source) {}
};

/** @brief One semantic DeepSeek-V4 operation selected declaratively by its variant. */
class DeepSeekV4PrimitiveStage final : public IComputeStage, public ICUDANativeArrivalCaptureStage
{
public:
    /** @brief Hyper-connection read: Sinkhorn split, mixed read and optional output RMSNorm. */
    struct HCRead
    {
        int hc, hidden;
        bool head;                                  ///< Terminal head (pre only).
        float normEps, hcEps, outputEps;
        int sinkhornIters;
        FloatBinding trunk;                 ///< [M, hc*H].
        FloatBinding mixes;                 ///< [M, mixWidth] GEMM output.
        ImmutableWeightBinding scale;       ///< [3] or [1].
        ImmutableWeightBinding base;        ///< [mixWidth].
        std::optional<ImmutableWeightBinding> gain; ///< [H] output norm gain.
        std::optional<FloatBinding> mixed;  ///< Optional [M, H] pre-norm read (diagnostic).
        FloatBinding output;                ///< [M, H].
        std::optional<FloatBinding> post;   ///< [M, hc] (block sites).
        std::optional<FloatBinding> comb;   ///< [M, hc*hc] (block sites).
    };
    /** @brief Hyper-connection write; output may alias the trunk exactly. */
    struct HCWrite
    {
        int hc, hidden;
        FloatBinding block, post, comb, trunk, output;
    };
    /** @brief Optional participant-local publication of prompt image embeddings. */
    struct HCImageEmbedding
    {
        int bankRows, mapRows;
        deepseek4::ImageSentinelIds ids;
        IntInput tokens, positions;
        FloatBinding bank; ///< [bankRows, hidden] admitted live input.
        IntBinding map;    ///< [mapRows] bank row + 1 (0 = vocabulary lookup).
    };
    /** @brief Expand the selected vocabulary or prompt-image row into the trunk. */
    struct HCExpand
    {
        int hc, hidden;
        FloatBinding input, output;
        std::optional<HCImageEmbedding> image;
    };
    /** @brief In-place per-head RMS (optional gain), partial RoPE and optional QAT rounding. */
    struct HeadNormRope
    {
        int heads, headDim;
        bool normalize;
        float eps;
        std::optional<ImmutableWeightBinding> gain;
        deepseek4::RopePolicy rope;
        bool inverse;
        deepseek4::ActivationQuant quant;           ///< Official QAT post-operation.
        std::optional<IntInput> positions;  ///< Required when rope.ropeDim > 0.
        FloatBinding data;                  ///< [M, heads*headDim], in place.
    };
    /** @brief Carry the chunk's last stateRows() projections (score + ape) into the FP32 state. */
    struct CompressorStore
    {
        deepseek4::CompressorGeometry geometry;
        IntInput positions;
        FloatBinding kv, score;             ///< Chunk scratch [M, projectionWidth].
        ImmutableWeightBinding ape;         ///< [ratio, projectionWidth] FP32.
        FloatBinding stateKV, stateScore;   ///< Persistent [stateRows, projectionWidth].
    };
    /** @brief Which stage is responsible for replacing the original FP32 carry. */
    enum class CompressorCarry : std::uint8_t { SeparatePublication, CommitOriginalDecodeRow };
    /** @brief Pool completed blocks (chunk scratch + carried state) into the packed pool. */
    struct CompressorPool
    {
        deepseek4::CompressorGeometry geometry;
        IntInput positions;
        FloatBinding kv, score;             ///< Chunk scratch [M, projectionWidth] (score without ape).
        ImmutableWeightBinding ape;         ///< [ratio, projectionWidth] FP32.
        FloatBinding stateKV, stateScore;   ///< Persistent [stateRows, projectionWidth].
        ImmutableWeightBinding gain;
        float eps;
        deepseek4::RopePolicy rope;
        IntBinding pool;                    ///< Persistent packed [poolRows, entryWords] INT32 words.
        CompressorCarry carry = CompressorCarry::SeparatePublication; ///< Exact original row ownership.
        bool poolInPages = false;           ///< The arena only has a root without rows of a request; they lie in the pages of a session.
    };
    /** @brief Pack the chunk's last @c window kv rows into the persistent window ring. */
    struct RawStore
    {
        deepseek4::PackedKVEntryFormat format;
        int window;
        IntInput positions;
        FloatBinding kv;                    ///< [M, headDim] QAT kv.
        IntBinding ring;                    ///< Persistent packed [window, entryWords].
    };
    /** @brief Lightning-indexer scoring and top-k selection over packed MXFP4 keys. */
    struct IndexerTopK
    {
        int heads;
        deepseek4::PackedIndexerKeyFormat format;
        int ratio, topK, poolRows, scoreRows;
        float weightScale;
        IntInput positions;
        FloatBinding query, weights;
        IntBinding pool;                    ///< Packed [poolRows, entryWords].
        FloatBinding scores; ///< [scoreRows, poolRows] bounded scratch.
        IntBinding selected;                ///< [M, topK].
        int admittedContext = 0;                  ///< Exact context bound, not rounded pool capacity.
        bool poolInPages = false;           ///< As in CompressorPool.
    };
    /** @brief Sparse sink attention with output de-rotation over chunk kv and packed records. */
    struct SparseAttention
    {
        int heads;
        deepseek4::PackedKVEntryFormat format;
        int window, ratio, topK, poolRows;
        deepseek4::CompressedAccess access;
        float scale;
        deepseek4::RopePolicy rope;
        IntInput positions;
        FloatBinding query, chunkKV;        ///< [M, heads*headDim], [M, headDim].
        IntBinding rawRing;                 ///< Packed [window, entryWords].
        std::optional<IntBinding> pool;     ///< Packed [poolRows, entryWords].
        std::optional<IntBinding> selected;
        ImmutableWeightBinding sinks;
        FloatBinding output;
        /// Presence selects the fixed one-row CUDA split program and names its admitted output scratch.
        std::optional<FloatBinding> splitDecodePartial;
        std::optional<IntInput> tokens;     ///< Vision: chunk token ids (image spans widen the window).
        deepseek4::ImageSentinelIds imageIds{};
        bool poolInPages = false;           ///< As in CompressorPool.
        deepseek4::DeepSeekV4AttentionArithmetic arithmetic = deepseek4::DeepSeekV4AttentionArithmetic::FixedFP32;
    };
    /**
     * @brief Publish the forward's real rows to the canonical cache sequence frontier (GPU).
     * @details DeepSeek-V4 attention state lives in model-owned banks, so the
     * cache holds no attention layers and no append advances its frontier.
     * The terminal layer advances it exactly once per forward on the exact
     * stream (IKVCache::advanceRecurrentSequenceState) by the stage's own row
     * extent: the device live-row count when bound (padded prefill, including
     * zero live rows), else every admitted row. This is the same row authority
     * every DeepSeek-V4 bank kernel consumes, so the frontier and the banks
     * cannot disagree.
     */
    struct AdvanceSequenceFrontier
    {
        IKVCache *cache;                            ///< Canonical main cache (model_state layers only).
        int layer;                                  ///< Global terminal layer of this graph.
        IntInput positions;                 ///< Ordering anchor on the row positions.
    };
    /** @brief Grouped low-rank output projection (wo_a). */
    struct GroupedProjection
    {
        int groups, rank, groupWidth;
        DeepSeekV4NativeWeightBinding weight;       ///< [G*R, groupWidth] Q8_0/BF16/FP32.
        FloatBinding input, output;
    };
    /** @brief sqrt(softplus) score routing or token-id hash routing. */
    struct Route
    {
        int experts, topK;
        float routeScale;
        FloatBinding logits;
        std::optional<ImmutableWeightBinding> bias;      ///< Score routing.
        std::optional<DeepSeekV4NativeWeightBinding> hashTable;  ///< INT32 [vocab, topK].
        std::optional<IntInput> tokens;                  ///< Hash routing token ids.
        IntBinding ids;
        FloatBinding weights;
    };
    /** @brief Closed operation set; absent operands cannot be represented. */
    using Operation = std::variant<HCRead, HCWrite, HCExpand, HeadNormRope, CompressorStore, CompressorPool,
                                   RawStore, IndexerTopK, SparseAttention, GroupedProjection, Route,
                                   AdvanceSequenceFrontier>;
    /** @brief Immutable graph configuration. */
    struct Params
    {
        STAGE_PARAMS_COMMON_FIELDS;
        StageRows rows; ///< Admitted geometry and optional count subview.
        Operation operation;    ///< Fully typed semantic operation.
        enum class HCWork { Original, NativeCounted };
        HCWork hcWork = HCWork::Original; ///< Standalone counted CUDA HC at a native graph frontier.
    };
    static_assert(StageParamsRequired<Params>);

    /** @brief What a request keeps for one compressor of a layer. */
    struct ServingCompressor
    {
        int section = -1;                      ///< Page section of its records; none if the layer lacks it.
        float *kv = nullptr, *score = nullptr; ///< Carried rows.
    };
    /** @brief What a request keeps for one layer. */
    struct ServingState
    {
        PooledKVBlockForward *seat = nullptr;
        float *ring = nullptr; ///< Packed raw window.
        ServingCompressor main, indexer;
    };
    /**
     * @brief Use the state of the requests of a CPU serving step instead of the arena's banks.
     * @param requests In row order; every request has the same number of rows.
     */
    void bindServing(std::vector<ServingState> requests);

    /**
     * @brief Validate and seal one operation and construct its backend bundle.
     * @throws std::invalid_argument On type, geometry, capacity, alignment or alias violations.
     */
    explicit DeepSeekV4PrimitiveStage(Params params);
    /** @brief Submit the selected arithmetic on already-prepared storage. */
    bool execute(IDeviceContext *context) override;
    /** @brief Semantic operation tag. */
    ComputeStageType type() const override;
    /** @brief Specific DeepSeek-V4 operation label. */
    const char *stageTypeName() const override;
    /**
     * @brief Position-indexed state banks are legitimately all-zero before their
     *        first completed block (e.g. a short prompt on a ratio-128 layer), and
     *        the indexer selection is an integer row; only arithmetic outputs are
     *        subject to the uninitialized-zero diagnostic.
     */
    bool allowsZeroOutput() const override;
    /** @brief Arithmetic at the admitted row bound. */
    std::size_t estimatedFlops() const override;
    /** @brief Bound operand bytes, excluding spare capacity. */
    std::size_t estimatedMemoryBytes() const override;
    /** @brief Support for the constructed backend only. */
    bool supportsBackend(ComputeBackendType backend) const override;
    /** @brief Bound views for diagnostics, without reading device counts. */
    StageDumpInfo buildDumpInfoImpl() const override;
    /** @return Native selector slots contributed by this standalone HC definition. */
    std::size_t cudaLiveArrivalSites() const noexcept override
    { return params_.hcWork == Params::HCWork::NativeCounted ? 1u : 0u; }
    /** @return A device-selected HC stage never submits work for admitted padding. */
    bool supportsPaddedPrefillRealLengthContract() const override
    { return params_.hcWork == Params::HCWork::NativeCounted; }
    /** @brief No owned scratch. */
    StageBufferRequirements getBufferRequirements() const override { return {}; }
    /** @brief Complete read/write arena contracts and immutable weights. */
    StageBufferContract bufferContract() const override;
    /**
     * @brief Immutable capture-variant fingerprint of all sealed operands, weights and policy scalars.
     * @details Authenticates every GGUF-derived scalar (including @c sinkhornIters, @c hcEps,
     *          @c normEps, @c outputEps, RoPE/YaRN parameters, QAT mode, and geometry) plus exact
     *          operand/weight roots without reading any live device value.
     */
    std::uint64_t graphCaptureVariantSignature() const override;
    /** @brief Sealed configuration. */
    const Params &getParams() const noexcept { return params_; }
    /** @brief Opt CPU primitive stages (non-paged) into the enclosing retained OpenMP team. */
    CPURetainedTeamMode cpuRetainedTeamMode() const noexcept override;
    /** @brief Preallocate Q8 grouped-projection scratch on Thread 0 before team entry. */
    void prepareForRetainedTeam(IDeviceContext *context) override;

private:
    enum class Access { Input, Output };
    enum class AliasPolicy { Disjoint, ExactOutputAliasAllowed };
    struct Operand
    {
        TensorBase *tensor;
        BufferId buffer;
        TensorType dtype;
        std::size_t byteOffset, rows, columns;
        Access access;
        const char *name;
        AliasPolicy alias;
        std::size_t bytes() const noexcept { return rows * columns * 4; }
    };
    struct WeightOperand
    {
        const TensorBase *tensor;
        const char *name;
    };
    template <TensorType Type> void add(ArenaBinding<Type> binding, std::size_t rows, std::size_t columns,
                                        Access access, const char *name, AliasPolicy alias = AliasPolicy::Disjoint);
    void addIntInput(const IntInput &binding, std::size_t count, const char *name);
    const std::int32_t *intInput(const IntInput &binding) const;
    void addFP32Weight(ImmutableWeightBinding binding, std::size_t elements, const char *name);
    void addNativeWeight(DeepSeekV4NativeWeightBinding binding, const char *name);
    const void *weightPointer(const TensorBase *tensor) const;
    void validateAliases() const;
    template <typename T, TensorType Type> T *pointer(ArenaBinding<Type> binding, Access access) const;
    deepseek4::RowExtent rowExtent() const;

    std::vector<ServingState> serving_;
    Params params_;
    std::vector<Operand> operands_;
    std::vector<WeightOperand> weights_;
    std::vector<NativeIntInput> native_inputs_;
    std::unique_ptr<deepseek4::IDeepSeekV4Kernels> kernels_;
    std::unique_ptr<deepseek4::cpu_grouped_fast::Scratch> grouped_scratch_;
};
} // namespace llaminar2
