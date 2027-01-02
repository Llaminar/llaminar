/**
 * @file DeepSeekV4DSparkCUDAMarkovStage.cpp
 * @brief Own the exact device views used by one retained Markov proposal.
 *
 * Descriptor inspection and workspace acquisition are cold operations. The
 * original prepared sidecar owns every weight byte until graph retirement.
 */
#include "DeepSeekV4DSparkCUDAMarkovStage.h"
#include "DeepSeekV4BufferId.h"
#include "DeepSeekV4PreparedDrafter.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4InlineSum.h"
#include "kernels/common/ServingStepRules.h"
#include <algorithm>
#include <stdexcept>
#ifdef HAVE_CUDA
#include "backends/NativeContextPreparation.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceBufferLease.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/common/FloatingPointVerifierLaunch.h"
#include "kernels/common/PreparedEmbeddingWeights.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "kernels/cuda/deepseek4/CUDADSparkGreedyMarkov.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DraftHead.h"
#include "memory/BufferArena.h"
#include "tensors/TensorKernels.h"
#include "transfer/TransferEngine.h"
#endif

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using G = DrafterGlobalWeight;
/** @brief Reject foreign original operands before launch. */
void verify(bool ok, const char *why)
{
    if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA Markov: ") + why);
}
#ifdef HAVE_CUDA
constexpr std::array ids{B::MTP_CONDITION_TOKEN, deepseek4::DSPARK_HEAD_RAW, deepseek4::DSPARK_LOGITS,
    deepseek4::DSPARK_MARKOV_W1, deepseek4::DSPARK_MARKOV_BIAS, deepseek4::DSPARK_CONF_INPUT, deepseek4::DSPARK_CONFIDENCE,
    deepseek4::DSPARK_SUPPORT, deepseek4::DSPARK_PROPOSALS, deepseek4::DSPARK_PROBABILITY};
using Roots = std::array<std::shared_ptr<TensorBase>, ids.size()>;
constexpr auto kCode = GemmWorkspaceBuffers::QUANT_A;
constexpr auto kScale = GemmWorkspaceBuffers::SCALES_A_BLOCKWISE;
constexpr char kValues[] = "dspark_markov_partial_values";
constexpr char kIds[] = "dspark_markov_partial_ids";
constexpr char kHeadPlane[] = "dspark_shared_head_eight_bit_columns";
constexpr char kBiasPlane[] = "dspark_shared_bias_eight_bit_columns";

/** @return First column of participant @p rank of a shared vocabulary. */
constexpr int firstColumnOf(int vocab, int rank, int participants) noexcept { return static_cast<int>(static_cast<std::int64_t>(vocab) * rank / participants); }
/** @return Columns of the largest own share of the vocabulary. */
constexpr int mostColumns(int vocab, int participants) noexcept
{
    int most = 0;
    for (int rank = 0; rank < participants; ++rank) most = std::max(most, firstColumnOf(vocab, rank + 1, participants) - firstColumnOf(vocab, rank, participants));
    return most;
}
/** @return Whether the files allow an eight-bit copy of the bias columns. Other shapes and formats read their original weights in every row. */
bool copiesBias(const DeepSeekV4DrafterManifest &m)
{
    return m.markovRank() == CUDADSparkGreedyMarkovProgram::kHeldBiasRank && ggufToTensorType(m.global(G::MarkovOutput).tensor.type) == TensorType::BF16;
}
/** @return Bytes of the eight-bit copy of the largest own share of the head, or none when the files of this pair do not allow a shared vocabulary. */
std::size_t headPlaneBytes(const DeepSeekV4DrafterManifest &m, int participants)
{
    const int vocab = m.block().vocab;
    if (participants < 2 || ggufToTensorType(m.global(G::TargetOutput).tensor.type) != TensorType::BF16 ||
        ggufToTensorType(m.global(G::MarkovOutput).tensor.type) == TensorType::Q8_0 || !CUDADraftHeadPlane::admits(m.hidden()) || m.blockSize() > CUDADraftHeadPlane::kMaxRows)
        return 0;
    return CUDADraftHeadPlane::bytes(mostColumns(vocab, participants), m.hidden());
}

/** @brief What the stage needs to compute its own columns of the vocabulary head. */
struct SharedHead
{
    std::shared_ptr<TensorBase> input; ///< [rows, hidden] normalized head input.
    const ITensorGemm &matrix;
    InlineSum sum;
    ContiguousFloatingPointWeightDescriptor weights{};
    PeerPushBinding peer{};
    CUDADraftHeadPlane bias{};  ///< Eight-bit copy of the own bias columns, where the device can hold them.
    CUDADraftHeadPlane plane{}; ///< Eight-bit copy of the own columns. A draft may be approximate: the target verifies it with the exact head.
};

/** @brief Exact-stream greedy graph stage borrowing original immutable sidecar weights. */
class MarkovStage final : public IComputeStage, public IWorkspaceConsumer
{
public:
    /** @brief Pin the participant-local tensor roots and optional packed W1 handle. */
    MarkovStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, Roots roots,
        std::shared_ptr<const PreparedEmbeddingWeights> lookup, const int stride, const int proposals, std::optional<SharedHead> head,
        std::optional<DSparkCUDAMarkovStage::ServingEndpoints> serving)
        : IComputeStage(owner->device()), owner_(std::move(owner)), roots_(std::move(roots)), lookup_(std::move(lookup)), stride_(stride), proposals_(proposals),
          requests_(serving ? serving->requests : 1), head_(std::move(head)),
          serving_(serving), storage_(device(), addresses()), partials_(dsparkMarkovPartials(owner_->manifest().block().vocab) * static_cast<std::size_t>(requests_)),
          codesCount_(owner_->global(G::MarkovOutput).tensor->native_type() == TensorType::Q8_0 ? owner_->manifest().markovRank() : 0) {}

    /** @return Bounded serial argmax partitions and optional native K32 pack. */
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    {
        return DSparkCUDAMarkovStage::quoteWorkspace(owner_->manifest(), head_ ? head_->sum.participants() : 1, requests_);
    }
    /** @brief Reject replacement of the sealed serial workspace. */
    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        verify((!program_ || workspace == workspace_) && (!workspace || workspace->device() == device()), "foreign serial scratch");
        workspace_ = workspace;
    }
    /** @return Whether scratch has an original workspace owner. */
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    /** @return The original workspace owner. */
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
    /** @return Cold preparation is only for retained capture. */
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    /** @return The real recorder can seal the stage before capturing it. */
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    /** @return Whether cold preparation authenticated the complete launch image. */
    bool isGraphCapturable() const override { return program_.has_value(); }
    /** @brief Resolve exact prepared matrices, dimensions and live scratch before recording. */
    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
    /** @brief Record one cooperative recurrence without host-observed state. */
    bool execute(IDeviceContext *ctx) override
    {
        verify(ctx && ctx->deviceId() == device() && program_ && isGraphCaptureActive(), "requires retained CUDA recording");
        const auto exec = gpuExecution();
        validate(exec.nativeStream());
        if (roots_[0]) exec.requirePreparedInput(roots_[0].get());
        exec.requirePreparedInput(roots_[1].get());
        exec.requirePreparedInput(head_ ? head_->input.get() : roots_[2].get());
        exec.requirePreparedInput(owner_->global(G::Confidence).tensor);
        if (!lookup_) exec.requirePreparedInput(owner_->global(G::MarkovInput).tensor);
        for (unsigned i = 2; i < roots_.size(); ++i) exec.requirePreparedOutput(roots_[i].get());
        if (head_) recordHead();
        program_->record(stream_, generation_);
        for (unsigned i = 2; i < roots_.size(); ++i) exec.publish(roots_[i].get());
        return true;
    }
    /** @return Only this exact native backend is admitted. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    /** @return Draft graph's terminal preparation role. */
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    /** @return Stable native graph role. */
    std::string name() const override { return head_ ? "dspark_cuda_shared_head_markov" : "dspark_cuda_greedy_markov"; }
    /** @return Complete read/write roles at the proposal edge. */
    StageBufferContract bufferContract() const override
    {
        auto out = StageBufferContract::build();
        if (!serving_) out.addInput(ids[0], "INT32");
        out.addInput(ids[1], "FP32").addInput(head_ ? deepseek4::DSPARK_NORMALIZED : ids[2], "FP32");
        for (unsigned i = 2; i < ids.size(); ++i) out.addOutput(ids[i], i == 7 || i == 8 ? "INT32" : "FP32");
        out.addWeight(owner_->global(G::Confidence).tensor);
        if (!lookup_) out.addWeight(owner_->global(G::MarkovInput).tensor);
        return out;
    }
    /** @return Frozen source and complete address identity, never device values. */
    std::uint64_t graphCaptureVariantSignature() const override
    {
        storage_.validateIfSealed();
        if (program_) validate(stream_);
        std::uint64_t h = 1469598103934665603ULL;
        const auto fold = [&](std::uint64_t x) { h = (h ^ x) * 1099511628211ULL; };
        fold(reinterpret_cast<std::uintptr_t>(owner_.get())); fold(stride_); fold(proposals_); fold(requests_); fold(generation_);
        fold(reinterpret_cast<std::uintptr_t>(lookup_.get()));
        for (auto *t : addresses()) { fold(reinterpret_cast<std::uintptr_t>(t)); fold(reinterpret_cast<std::uintptr_t>(t->gpu_data_ptr())); }
        if (serving_) { fold(reinterpret_cast<std::uintptr_t>(serving_->anchor)); fold(reinterpret_cast<std::uintptr_t>(serving_->proposals)); }
        if (head_) { fold(reinterpret_cast<std::uintptr_t>(head_->weights.data)); fold(reinterpret_cast<std::uintptr_t>(head_->peer.endpoints)); }
        for (const auto &l : leases_) fold(reinterpret_cast<std::uintptr_t>(l->data()));
        return h ? h : 1;
    }
protected:
    /** @return Diagnostics never copy device state here. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
private:
    /** @return Canonical roots retained by the existing storage seal. */
    std::vector<TensorBase *> addresses() const
    {
        std::vector<TensorBase *> out;
        for (const auto &t : roots_) if (t) out.push_back(t.get());
        if (head_) out.push_back(head_->input.get());
        out.push_back(owner_->global(G::Confidence).tensor);
        if (!lookup_) out.push_back(owner_->global(G::MarkovInput).tensor);
        return out;
    }
    /** @brief Check the exact cold capture stream and generation. */
    void validate(void *stream) const
    {
        storage_.validate();
        verify(stream_ && stream_ == stream && workspace_ && workspace_->id() == generation_, "lost sealed CUDA timeline");
        if (!head_) return;
        ContiguousFloatingPointWeightDescriptor now{};
        verify(head_->matrix.exportContiguousFloatingPointWeights(now) && now.data == head_->weights.data, "lost its prepared vocabulary head");
        head_->sum.verify(device(), head_->peer);
    }
    /** @brief Project all rows on the own columns, densely, from their eight-bit copy. */
    void recordHead() const
    {
        const int sm = cudaHardwareMetadata().at(device().ordinal).sm_count;
        if (requests_ > 1)
            head_->plane.recordBatch(static_cast<const float *>(head_->input->gpu_data_ptr()), requests_, proposals_,
                owner_->manifest().blockSize(), static_cast<float *>(roots_[2]->gpu_data_ptr()), sm, stream_);
        else
            head_->plane.record(static_cast<const float *>(head_->input->gpu_data_ptr()), proposals_,
                static_cast<float *>(roots_[2]->gpu_data_ptr()), sm, stream_);
    }
    /** @return Typed scratch retained until the stage retires. */
    template<class T> std::span<T> bank(const char *id, std::size_t n)
    {
        auto lease = workspace_->retainBuffer(id, 0, n*sizeof(T));
        auto *p = static_cast<T *>(lease->data());
        leases_.push_back(std::move(lease));
        return {p, n};
    }
    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const Roots roots_;
    const std::shared_ptr<const PreparedEmbeddingWeights> lookup_;
    const int stride_;
    const int proposals_; ///< Rows of the block that somebody can verify.
    const int requests_;  ///< Concurrent serving requests drafted together (1..8).
    std::optional<SharedHead> head_; ///< Set when the participants share the vocabulary.
    const std::optional<DSparkCUDAMarkovStage::ServingEndpoints> serving_;
    PreparedStorage storage_;
    const std::size_t partials_, codesCount_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::vector<std::shared_ptr<const WorkspaceBufferLease>> leases_;
    std::optional<CUDADSparkGreedyMarkovProgram> program_;
    void *stream_ = nullptr;
    std::uint64_t generation_ = 0;
};
bool MarkovStage::prepareGraphLaunch(IDeviceContext *ctx, void *stream)
{
    verify(ctx && ctx->deviceId() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2u &&
        !isGraphCaptureActive(), "requires exact cold CUDA lane");
    if (program_) { validate(stream); return true; }
    verify(workspace_ && workspace_->isAllocated() && workspace_->id(), "missing serial Markov scratch");
    storage_.seal();
    const auto &m = owner_->manifest();
    const int vocab = m.block().vocab, rank = m.markovRank();
    const auto &w1 = *owner_->global(G::MarkovInput).tensor;
    const auto &w2 = *owner_->global(G::MarkovOutput).tensor;
    const auto &confidence = *owner_->global(G::Confidence).tensor;
    auto &engine = owner_->globalGemm(G::MarkovOutput);
    const auto pointer = [&](int i) { return roots_[i]->gpu_data_ptr(); };
    const auto f = [&](int i) { return static_cast<float *>(pointer(i)); };
    const auto format = [](TensorType t) -> WeightFormat {
        if (t == TensorType::FP32) return WeightFormat::FP32;
        if (t == TensorType::BF16) return WeightFormat::BF16;
        verify(t == TensorType::Q8_0, "unsupported original confidence format");
        return WeightFormat::Q8_0;
    };
    const auto weights = [&]() -> ::llaminar2::cuda::DecodeProjectionWeights {
        if (codesCount_)
        {
            DeviceNativeQuantisedMatrixDesc d{};
            verify(engine.inspectPreparedNativeQuantisedMatrixDesc(d) && d.valid() && d.n == vocab &&
                d.k == rank && d.codebook_id == 19u && d.arithmeticPolicyCodebookId() == 19u, "lost original Q8_0 W2");
            return ::llaminar2::cuda::NativeDecodeProjection{d};
        }
        ContiguousFloatingPointWeightDescriptor d{};
        verify(engine.exportContiguousFloatingPointWeights(d) && d.valid() && d.n == vocab && d.k == rank &&
            d.type == w2.native_type() && (d.type == TensorType::FP32 || d.type == TensorType::BF16),
            "lost original floating W2");
        using W = ::llaminar2::cuda::FloatingDecodeProjection;
        return W{d.type == TensorType::FP32 ? W::Encoding::FP32 : W::Encoding::BF16, d.data, d.n, d.k};
    }();
    const auto codes = codesCount_ ? bank<std::int8_t>(kCode, codesCount_) : std::span<std::int8_t>{};
    const auto scales = codesCount_ ? bank<float>(kScale, codesCount_/32u) : std::span<float>{};
    CUDADraftHeadPlane l2Bias{};
    if (head_)
    {
        verify(head_->matrix.exportContiguousFloatingPointWeights(head_->weights) && head_->weights.valid() && head_->weights.type == TensorType::BF16 &&
            head_->weights.n == vocab && head_->weights.k == m.hidden(), "lost the original vocabulary head");
        head_->peer = head_->sum.bind(device());
        const int members = head_->peer.layout.participants, half = head_->peer.rank;
        const int first = firstColumnOf(vocab, half, members), columns = firstColumnOf(vocab, half + 1, members) - first;
        head_->plane = CUDADraftHeadPlane::encode(static_cast<const std::uint16_t *>(head_->weights.data), first, columns, m.hidden(),
            bank<std::byte>(kHeadPlane, CUDADraftHeadPlane::bytes(columns, m.hidden())), stream);
        const auto blocks = static_cast<unsigned>(cudaHardwareMetadata().at(device().ordinal).sm_count) * CUDADSparkGreedyMarkovProgram::kResidentBlocks;
        if (const auto *w = std::get_if<::llaminar2::cuda::FloatingDecodeProjection>(&weights);
            copiesBias(m) && w && w->encoding == ::llaminar2::cuda::FloatingDecodeProjection::Encoding::BF16 && CUDADSparkGreedyMarkovProgram::admitsHeldBias(columns, rank, blocks))
            head_->bias = CUDADraftHeadPlane::encode(static_cast<const std::uint16_t *>(w->weights), first, columns, rank,
                bank<std::byte>(kBiasPlane, CUDADraftHeadPlane::bytes(columns, rank)), stream);
    }
    else if (const auto *w = std::get_if<::llaminar2::cuda::FloatingDecodeProjection>(&weights);
             copiesBias(m) && vocab >= 32768 && w && w->encoding == ::llaminar2::cuda::FloatingDecodeProjection::Encoding::BF16)
    {
        l2Bias = CUDADraftHeadPlane::encode(static_cast<const std::uint16_t *>(w->weights), 0, vocab, rank,
            bank<std::byte>(kBiasPlane, CUDADraftHeadPlane::bytes(vocab, rank)), stream);
    }
    generation_ = workspace_->id();
    program_.emplace(CUDADSparkGreedyMarkovProgram::prepare(device(), {
        .rows = {vocab, m.hidden(), rank, f(1), f(3), f(4), f(2), f(5), confidence.gpu_data_ptr(),
                 format(confidence.native_type()), f(6)},
        .blockRows = proposals_, .requests = requests_, .blockStride = m.blockSize(), .vocab = vocab, .anchor = serving_ ? serving_->anchor : static_cast<const std::int32_t *>(pointer(0)),
        .inputWeights = lookup_ ? lookup_->device_data : w1.gpu_data_ptr(), .inputFormat = w1.native_type(),
        .packedInput = lookup_ ? lookup_->layout : NativeEmbeddingLayout{}, .biasWeights = weights,
        .codes = codes, .scales = scales, .partialIds = bank<std::int32_t>(kIds, partials_),
        .partialValues = bank<float>(kValues, partials_), .supportStride = stride_,
        .support = static_cast<std::int32_t *>(pointer(7)), .probability = f(9),
        .proposal = serving_ ? serving_->proposals : static_cast<std::int32_t *>(pointer(8)), .firstColumn = head_ ? head_->plane.first : 0, .columns = head_ ? head_->plane.columns : 0,
        .peer = head_ ? head_->peer : PeerPushBinding{}, .bias = head_ ? head_->bias : l2Bias}, generation_));
    stream_ = stream;
    return true;
}
#endif
} // namespace

int DSparkCUDAMarkovStage::logitsColumns(const DeepSeekV4DrafterManifest &m, int participants)
{
#ifdef HAVE_CUDA
    return headPlaneBytes(m, participants) ? mostColumns(m.block().vocab, participants) : m.block().vocab;
#else
    (void)participants;
    return m.block().vocab;
#endif
}

std::array<GraphArenaStorageEntry, 10> DSparkCUDAMarkovStage::declareActivations(
    const DeepSeekV4DrafterManifest &m, DeviceId device, int stride, int maxRequests, int vocabParticipants, int maxProposals)
{
    verify(device.is_valid() && device.is_cuda() && stride > 0 && stride <= m.block().vocab && maxRequests > 0, "invalid root geometry");
    const auto root = [&](B id, int rows, int cols, BufferTensorType type = BufferTensorType::FP32) -> GraphArenaStorageEntry {
        return {id, {.name = std::string(deepseek4::bufferIdName(id)), .role = BufferRole::SCRATCH,
            .shape = {static_cast<std::size_t>(rows), static_cast<std::size_t>(cols)}, .tensor_type = type, .device = device}};
    };
    const int rows = m.blockSize() * maxRequests, h = m.hidden(), vocab = m.block().vocab, rank = m.markovRank();
    const int logitsRows = (maxProposals > 0 && maxProposals < m.blockSize() ? maxProposals : m.blockSize()) * maxRequests;
    const int logitsCols = logitsColumns(m, vocabParticipants);
    const auto integer = BufferTensorType::INT32;
    return {root(deepseek4::DSPARK_HEAD_MIX, rows, m.block().hc), root(deepseek4::DSPARK_HEAD_RAW, rows, h),
        root(deepseek4::DSPARK_LOGITS, logitsRows, logitsCols), root(deepseek4::DSPARK_MARKOV_W1, 1, rank), root(deepseek4::DSPARK_MARKOV_BIAS, 1, vocab),
        root(deepseek4::DSPARK_CONF_INPUT, 1, h+rank), root(deepseek4::DSPARK_CONFIDENCE, rows, 1),
        root(deepseek4::DSPARK_SUPPORT, rows, stride, integer), root(deepseek4::DSPARK_PROPOSALS, rows, 1, integer),
        root(deepseek4::DSPARK_PROBABILITY, rows, stride)};
}

WorkspaceRequirements DSparkCUDAMarkovStage::quoteWorkspace(const DeepSeekV4DrafterManifest &m, int participants, int maxRequests)
{
#ifdef HAVE_CUDA
    verify(maxRequests > 0, "invalid request count");
    WorkspaceRequirements out;
    const auto partials = dsparkMarkovPartials(m.block().vocab) * static_cast<std::size_t>(maxRequests);
    out.buffers.emplace_back(kValues, partials * sizeof(float));
    out.buffers.emplace_back(kIds, partials * sizeof(std::int32_t));
    const auto keep = [&](const char *name, std::size_t bytes) {
        out.buffers.emplace_back(name, bytes, 256u, true, WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
    };
    if (const auto bytes = headPlaneBytes(m, participants))
    {
        keep(kHeadPlane, bytes);
        if (copiesBias(m)) keep(kBiasPlane, CUDADraftHeadPlane::bytes(mostColumns(m.block().vocab, participants), m.markovRank()));
    }
    else if (copiesBias(m) && m.block().vocab >= 32768)
    {
        keep(kBiasPlane, CUDADraftHeadPlane::bytes(m.block().vocab, m.markovRank()));
    }
    if (ggufToTensorType(m.global(G::MarkovOutput).tensor.type) == TensorType::Q8_0)
    {
        const auto rank = m.markovRank();
        verify(rank % 32 == 0, "Q8_0 W2 requires complete native K32 packets");
        out.buffers.emplace_back(kCode, rank);
        out.buffers.emplace_back(kScale, rank / 32u * sizeof(float));
    }
    return out;
#else
    (void)m; (void)participants;
    throw std::invalid_argument("DeepSeek-V4 Markov requires native CUDA");
#endif
}

struct DSparkCUDAMarkovStage::Shared
{
    const ITensorGemm &head;
    const InlineSum &sum;
};

bool DSparkCUDAMarkovStage::sharesVocabulary(const DeepSeekV4PreparedDrafter &owner, const ITensorGemm &head)
{
#ifdef HAVE_CUDA
    const auto &m = owner.manifest();
    ContiguousFloatingPointWeightDescriptor d{};
    return owner.halves() && owner.halves()->hasDensePlanes() && headPlaneBytes(m, 2) && owner.global(G::MarkovOutput).tensor->native_type() != TensorType::Q8_0 &&
           head.exportContiguousFloatingPointWeights(d) && d.valid() && d.type == TensorType::BF16 && d.n == m.block().vocab && d.k == m.hidden();
#else
    (void)owner; (void)head;
    return false;
#endif
}

std::unique_ptr<IComputeStage> DSparkCUDAMarkovStage::makeGreedy(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, const int proposals,
    std::optional<ServingEndpoints> serving)
{
    return make(std::move(owner), arena, proposals, nullptr, serving);
}

std::unique_ptr<IComputeStage> DSparkCUDAMarkovStage::makeSharedGreedy(
    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, const int proposals, const ITensorGemm &head, const InlineSum &sum,
    std::optional<ServingEndpoints> serving)
{
    verify(owner && sharesVocabulary(*owner, head), "the participants cannot share this vocabulary head");
    const Shared shared{head, sum};
    return make(std::move(owner), arena, proposals, &shared, serving);
}

std::unique_ptr<IComputeStage> DSparkCUDAMarkovStage::make(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, const int proposals, const Shared *shared,
    std::optional<ServingEndpoints> serving)
{
#ifdef HAVE_CUDA
    verify(owner && owner->device().is_cuda() && arena.isAllocated(), "missing original materialized CUDA pair");
    verify(!serving || (serving->anchor && serving->proposals && serving->anchor != serving->proposals), "serving Markov endpoints require distinct anchor and proposals");
    const auto native = owner->target_->nativeContextPreparation();
    verify(native && arena.usesPhysicalMemoryAuthority(*native->memory()), "foreign PMA");
    const auto &m = owner->manifest();
    verify(proposals > 0 && proposals <= m.blockSize(), "invalid number of proposals");
    const auto stride = arena.getCols(deepseek4::DSPARK_SUPPORT);
    verify(stride > 0 && stride <= static_cast<std::size_t>(m.block().vocab), "invalid compact stride");
    const int requests = serving ? serving->requests : 1;
    verify(requests > 0 && requests <= std::max(1, static_cast<int>(serving_step::kMaxBodyRows / static_cast<std::uint32_t>(m.blockSize()))),
        "invalid serving request count");
    const int vocabParticipants = (serving && shared) ? shared->sum.participants() : 1;
    const auto declared = declareActivations(m, owner->device(), static_cast<int>(stride), requests, vocabParticipants,
        (serving && shared) ? proposals : m.blockSize());
    Roots roots;
    for (unsigned i = 0; i < roots.size(); ++i)
    {
        if (i == 0 && serving) continue;
        auto t = arena.getSharedTensor(ids[i]);
        const auto integer = i == 0 || i == 7 || i == 8;
        const bool shapeOk = i == 0 ? t->size_bytes() == sizeof(std::int32_t)
            : (serving ? (t->shape().size() == 2 && t->shape()[0] >= declared[i].descriptor.shape[0] && t->shape()[1] == declared[i].descriptor.shape[1])
                       : (t->shape() == declared[i].descriptor.shape));
        verify(t && t->native_type() == (integer ? TensorType::INT32 : TensorType::FP32) && shapeOk,
            "missing exact canonical Markov activation");
        TransferEngine::instance().requireGPUActivationRoot(*t, *native->memory(), owner->device());
        for (unsigned j = 0; j < i; ++j) verify(!roots[j] || t->gpu_data_ptr() != roots[j]->gpu_data_ptr(), "aliased Markov root");
        roots[i] = std::move(t);
    }
    const auto &w1 = owner->global(G::MarkovInput);
    std::shared_ptr<const PreparedEmbeddingWeights> lookup;
    if (w1.tensor->native_type() == TensorType::Q8_0)
    {
        const auto store = owner->manager_->preparedWeightStore();
        verify(static_cast<bool>(store), "missing original prepared lookup store");
        const auto ref = store->preparedRefForBinding(w1.binding_id, owner->device(), PreparedWeightKind::PreparedEmbedding);
        const auto *handle = ref ? store->embeddingHandle(*ref) : nullptr;
        const auto vocab = static_cast<std::size_t>(m.block().vocab);
        verify(handle && handle->tensor == w1.tensor && handle->device_id == owner->device() && handle->weights &&
            handle->weights->device_id == owner->device() && handle->weights->device_data &&
            handle->weights->vocab_offset == 0 && handle->weights->vocab_size == vocab &&
            handle->weights->total_vocab == vocab && handle->weights->d_model == m.markovRank(), "foreign packed W1 lookup");
        lookup = handle->weights;
    }
    std::optional<SharedHead> head;
    if (shared)
    {
        auto input = arena.getSharedTensor(deepseek4::DSPARK_NORMALIZED);
        verify(input && input->native_type() == TensorType::FP32 &&
            input->size_bytes() >= static_cast<std::size_t>(requests) * m.blockSize() * m.hidden() * sizeof(float),
            "missing the normalized head input");
        TransferEngine::instance().requireGPUActivationRoot(*input, *native->memory(), owner->device());
        head.emplace(SharedHead{.input = std::move(input), .matrix = shared->head, .sum = shared->sum});
    }
    return std::make_unique<MarkovStage>(std::move(owner), std::move(roots), std::move(lookup), static_cast<int>(stride), proposals, std::move(head), serving);
#else
    (void)owner; (void)arena; (void)proposals; (void)shared; (void)serving;
    throw std::invalid_argument("DeepSeek-V4 Markov requires native CUDA");
#endif
}
} // namespace llaminar2::deepseek4
