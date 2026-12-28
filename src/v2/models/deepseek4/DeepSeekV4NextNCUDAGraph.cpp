/**
 * @file DeepSeekV4NextNCUDAGraph.cpp
 * @brief Compose the CUDA NextN append and proposal steps from prepared operands and the target's own stages.
 */
#include "DeepSeekV4NextNCUDAGraph.h"

#include "DeepSeekV4DrafterManifest.h"
#include "DeepSeekV4DSparkCUDABlockAttention.h"
#include "DeepSeekV4DSparkCUDADraftPost.h"
#include "DeepSeekV4DSparkCUDAQKVWave.h"
#include "DeepSeekV4NextNCPUGraph.h"
#include "DeepSeekV4PreparedDrafter.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "kernels/cuda/ops/CUDANextNInput.h"
#include "kernels/common/ServingStepRules.h"
#include "memory/BufferArena.h"
#ifdef HAVE_CUDA
#include "backends/BackendManager.h"
#include "backends/NativeContextPreparation.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceBufferLease.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "execution/moe/ICUDANativeArrivalCaptureStage.h"
#include "kernels/IKVCache.h"
#include "kernels/common/PreparedEmbeddingWeights.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DSparkCommittedSuffix.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4NextNContext.h"
#include "kernels/cuda/deepseek4/CUDANextNSplitProposal.h"
#include "kernels/cuda/deepseek4/CUDANextNStepEntry.h"
#include "kernels/cuda/gemm/CUDAFloatingPointGemmWorkspaceContract.h"
#include "kernels/cuda/gemm/CUDAQuantisedGemmWorkspaceContract.h"
#include "models/deepseek4/DeepSeekV4CUDACommittedProjection.h"
#include "tensors/TensorKernels.h"
#include "transfer/TransferEngine.h"
#endif

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using G = DrafterGlobalWeight;
using S = DrafterStageWeight;
using Ops = DeepSeekV4PrimitiveStage;

/** @brief Report a cold geometry or ownership error. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 NextN CUDA graph: ") + why);
}

/** @brief One device-only arena declaration. */
GraphArenaStorageEntry entry(B id, DeviceId device, std::size_t rows, std::size_t columns, BufferTensorType type, BufferRole role)
{
    return {id, {.name = std::string(bufferIdName(id)), .role = role, .shape = {rows, columns}, .tensor_type = type, .device = device}};
}

/** @brief Word layout of NEXTN_ROW_TOKENS on CUDA: tokens, residual indices, then the two counts. */
struct RowWords
{
    int window;
    [[nodiscard]] std::size_t words() const noexcept { return 2u * static_cast<std::size_t>(window) + 2u; }
};

/** Best token of every block of the split head, behind the other words of a proposal. */
constexpr std::size_t kSplitHeadBlocks = 1024;
/** @return Float words of one proposal: winner, one argmax partial, the ordered partial masses, then the blocks of the split head. */
std::size_t proposalScratch(int vocab)
{
    return 2u + static_cast<std::size_t>(CUDANextNProposal{.vocab = vocab}.partialCount()) + kSplitHeadBlocks;
}

#ifdef HAVE_CUDA
using Root = std::shared_ptr<TensorBase>;
constexpr auto kQuant = GemmWorkspaceBuffers::QUANT_A;
constexpr auto kScales = GemmWorkspaceBuffers::SCALES_A_BLOCKWISE;
constexpr auto kPartials = GemmWorkspaceBuffers::CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS;
constexpr char kLatent[] = "nextn.context.kv_rows";
constexpr char kHeadPlane[] = "nextn.split_head.eight_bit_columns";
constexpr char kJointPlane[] = "nextn.step_entry.eight_bit_joint", kJointExchange[] = "nextn.step_entry.rounded_rows";

/** @brief Physical scratch of one counted append; the same quote serves admission and capture. */
struct ContextFootprint
{
    int window, streams;
    CommittedProjectionScratch scratch; ///< Extents only.
    std::size_t latentBytes;
    CommittedProjectionQuote joint, kv;

    [[nodiscard]] WorkspaceRequirements requirements() const
    {
        WorkspaceRequirements out;
        for (const auto &[name, bytes] : {std::pair<const char *, std::size_t>{kQuant, scratch.quantBytes}, {kScales, scratch.scaleBytes},
                 {kPartials, scratch.partialBytes}, {kLatent, latentBytes}})
            if (bytes) out.buffers.emplace_back(name, bytes);
        return out;
    }
    /** @return Device-resized nodes: join, mixer, read, KV projection and publication, carry, and what the formats of both matrices add. */
    [[nodiscard]] std::size_t sites() const noexcept { return 6u + joint.packSites() + joint.rowSites() + kv.packSites(); }
};

/** @brief Derive the append's scratch from source formats and the observed device. */
ContextFootprint quoteContext(const DeepSeekV4DrafterManifest &m, DeviceId device)
{
    require(device.is_cuda() && device.is_valid() && m.method() == DrafterMethod::LearnedNextN, "append needs a CUDA NextN drafter");
    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    require(hardware.sm_major >= 8 && hardware.sm_count > 0, "append requires tensor cores");
    const int window = m.window(), streams = window * m.block().hc, hidden = m.hidden(), dim = m.kvFormat().headDim;
    ContextFootprint f{window, streams, {}, static_cast<std::size_t>(window) * dim * sizeof(float),
        CommittedProjectionQuote::of(m.global(G::JointProjection).tensor, hidden, 2 * hidden, streams, hardware.sm_count),
        CommittedProjectionQuote::of(m.stage(0, S::KV).tensor, dim, hidden, window, hardware.sm_count)};
    f.scratch.include(f.joint);
    f.scratch.include(f.kv);
    return f;
}

/** @brief The target's embedding in its original representation. */
struct EmbeddingImage
{
    TensorBase *tensor;
    std::shared_ptr<const PreparedEmbeddingWeights> packed; ///< Null for a floating table.
};

EmbeddingImage targetEmbedding(const DeepSeekV4PreparedDrafter &owner, const FrozenModelWeightSet &target)
{
    const auto &m = owner.manifest();
    const auto &binding = borrowedTargetTable(m, target, G::TargetEmbedding, owner.device());
    if (!m.global(G::TargetEmbedding).tensor.isQuantized())
    {
        require(binding.tensor->current_device() == owner.device() && binding.tensor->gpu_data_ptr(), "target embedding is not resident");
        return {binding.tensor, nullptr};
    }
    auto &store = owner.targetStore();
    const auto ref = store.preparedRefForBinding(binding.binding_id, owner.device(), PreparedWeightKind::PreparedEmbedding);
    const auto *handle = ref ? store.embeddingHandle(*ref) : nullptr;
    require(handle && handle->tensor == binding.tensor && handle->device_id == owner.device() && handle->weights &&
        handle->weights->device_data && handle->weights->vocab_offset == 0 &&
        handle->weights->vocab_size == static_cast<std::size_t>(m.block().vocab) &&
        handle->weights->d_model == m.hidden(), "target embedding has no whole prepared vocabulary");
    return {binding.tensor, handle->weights};
}

/** @return Raw encoding accepted by the grouped projection kernels. */
WeightFormat weightFormat(const TensorBase &t)
{
    switch (t.native_type())
    {
    case TensorType::FP32: return WeightFormat::FP32;
    case TensorType::BF16: return WeightFormat::BF16;
    case TensorType::Q8_0: return WeightFormat::Q8_0;
    default: throw std::invalid_argument("DeepSeek-V4 NextN CUDA graph: unsupported mixer encoding");
    }
}

/** @brief Arena access that accepts only accounted roots with the declared geometry. */
class Arena
{
public:
    Arena(const DeepSeekV4PreparedDrafter &owner, BufferArena &arena, std::shared_ptr<PhysicalMemoryAuthority> memory)
        : device_(owner.device()), arena_(arena), memory_(std::move(memory))
    {
        require(device_.is_cuda() && arena.isAllocated() && memory_ && arena.usesPhysicalMemoryAuthority(*memory_),
            "roots belong to another device or memory authority");
    }
    /** @return A device-resident canonical root of the requested element type. */
    Root root(B id, TensorType type) const
    {
        auto t = arena_.getSharedTensor(id);
        const char *problem = !t ? "is not registered" : t->is_view() || t->transferStorageOwner() != t.get() ? "borrows its storage"
            : t->native_type() != type ? "has another element type" : !t->gpu_data_ptr() ? "has no device storage" : nullptr;
        if (problem) throw std::invalid_argument(std::string("DeepSeek-V4 NextN CUDA graph: ") + bufferIdName(id) + " " + problem);
        return t;
    }
    /** @return A root this program declared, with its exact admitted shape and claim. */
    Root declared(const GraphArenaStorageEntry &e) const
    {
        auto t = root(e.id, e.descriptor.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32);
        require(t->shape() == e.descriptor.shape, "root differs from its admitted declaration");
        TransferEngine::instance().requireGPUActivationRoot(*t, *memory_, device_);
        return t;
    }
    Root f(B id) const { return root(id, TensorType::FP32); }
    Root i(B id) const { return root(id, TensorType::INT32); }

private:
    DeviceId device_;
    BufferArena &arena_;
    std::shared_ptr<PhysicalMemoryAuthority> memory_;
};

template <class T> T *cells(const TensorBase &t) { return static_cast<T *>(const_cast<TensorBase &>(t).gpu_data_ptr()); }

/** @brief Operands sealed by address before capture. */
struct Sealed
{
    std::vector<Root> inputs, outputs;
    std::vector<TensorBase *> weights; ///< Raw device-resident immutable operands.
    StageBufferContract contract;
    std::vector<std::uint64_t> identity; ///< Captured scalars and borrowed addresses.
};

/** @brief Capture-only stage: seal every address once, then record a fixed kernel sequence. */
class RecordedStage : public IComputeStage
{
public:
    RecordedStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, std::string name, Sealed operands,
        std::function<void(void *)> record)
        : IComputeStage(owner->device()), owner_(std::move(owner)), name_(std::move(name)), o_(std::move(operands)),
          record_(std::move(record)), storage_(device(), addresses()) {}

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        require(ctx && ctx->deviceId() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2u && !isGraphCaptureActive() &&
            (!stream_ || stream_ == stream), "capture lost its stream or participant");
        storage_.seal();
        stream_ = stream;
        prepare();
        return true;
    }
    bool execute(IDeviceContext *ctx) override
    {
        require(ctx && ctx->deviceId() == device() && stream_ && isGraphCaptureActive(), "stage records only inside its captured graph");
        const auto exec = gpuExecution();
        require(exec.nativeStream() == stream_, "stage lost its recording stream");
        storage_.validate();
        for (const auto &t : o_.inputs) exec.requirePreparedInput(t.get());
        for (auto *w : o_.weights) exec.requirePreparedInput(w);
        for (const auto &t : o_.outputs) exec.requirePreparedOutput(t.get());
        record_(stream_);
        for (const auto &t : o_.outputs) exec.publish(t.get());
        return true;
    }
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    std::string name() const override { return name_; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool isGraphCapturable() const override { return stream_ != nullptr; }
    StageBufferContract bufferContract() const override
    {
        auto out = o_.contract;
        for (auto *w : o_.weights) out.addWeight(w);
        return out;
    }
    std::uint64_t graphCaptureVariantSignature() const override
    {
        storage_.validateIfSealed();
        std::uint64_t h = 1469598103934665603ULL;
        const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
        mix(reinterpret_cast<std::uintptr_t>(owner_.get()));
        for (auto v : o_.identity) mix(v);
        for (auto *t : addresses()) { mix(reinterpret_cast<std::uintptr_t>(t)); mix(reinterpret_cast<std::uintptr_t>(t->gpu_data_ptr())); }
        return h ? h : 1;
    }

protected:
    /** @return The stream of this capture, known before prepare() runs. */
    void *stream() const { return stream_; }
    /** @brief Extra cold sealing of a derived stage. */
    virtual void prepare() {}
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;

private:
    std::vector<TensorBase *> addresses() const
    {
        std::vector<TensorBase *> out;
        for (const auto *group : {&o_.inputs, &o_.outputs})
            for (const auto &t : *group) out.push_back(t.get());
        out.insert(out.end(), o_.weights.begin(), o_.weights.end());
        return out;
    }
    const std::string name_;
    const Sealed o_;
    const std::function<void(void *)> record_;
    PreparedStorage storage_;
    void *stream_ = nullptr;
};

/** @brief The counted append: a recorded stage that also owns two projections and their serial scratch. */
class ContextStage final : public RecordedStage, public IWorkspaceConsumer, public ICUDANativeArrivalCaptureStage
{
public:
    /** @brief Scratch and prepared projections resolved before capture. */
    struct Native
    {
        std::shared_ptr<const WorkspaceBufferLease> quant, scales, partials, latent;
        std::optional<CommittedProjection> joint, kv;
        CommittedProjectionScratch scratch;
    };
    ContextStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, Sealed operands, ContextFootprint footprint,
        std::shared_ptr<Native> native, std::function<void(void *)> record)
        : RecordedStage(std::move(owner), "nextn_cuda_committed_context", std::move(operands), std::move(record)),
          footprint_(footprint), native_(std::move(native)) {}

    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override { return footprint_.requirements(); }
    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        require(!native_->joint || workspace_ == workspace, "append cannot replace its captured workspace");
        require(!workspace || workspace->device() == device(), "append workspace belongs to another device");
        workspace_ = workspace;
    }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    std::size_t cudaLiveArrivalSites() const noexcept override { return footprint_.sites(); }
    bool allowsZeroOutput() const override { return true; }
    bool supportsPaddedPrefillRealLengthContract() const override { return true; }
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }

protected:
    void prepare() override
    {
        if (native_->joint) return;
        require(workspace_ && workspace_->id() && workspace_->isAllocated(), "append has no materialized workspace");
        auto &s = native_->scratch = footprint_.scratch;
        if (s.quantBytes) s.quant = static_cast<std::int8_t *>((native_->quant = workspace_->retainBuffer(kQuant, 0, s.quantBytes))->data());
        if (s.scaleBytes) s.scales = static_cast<float *>((native_->scales = workspace_->retainBuffer(kScales, 0, s.scaleBytes))->data());
        if (s.partialBytes) s.partials = static_cast<float *>((native_->partials = workspace_->retainBuffer(kPartials, 0, s.partialBytes))->data());
        native_->latent = workspace_->retainBuffer(kLatent, 0, footprint_.latentBytes);
        native_->kv.emplace(CommittedProjection::resolve(footprint_.kv, owner_->stageGemm(0, S::KV)));
        native_->joint.emplace(CommittedProjection::resolve(footprint_.joint, owner_->globalGemm(G::JointProjection)));
    }

private:
    const ContextFootprint footprint_;
    const std::shared_ptr<Native> native_;
    DeviceWorkspaceManager *workspace_ = nullptr;
};

/**
 * @brief The kernels mark buffers for prefill or for compact decode, and the workspace family keeps only those that fit the role of a graph. A
 * proposal is neither: it projects one or four rows in a graph that also has prefill-only stages. So its stages keep every buffer they ask for.
 */
WorkspaceRequirements forAnyPhase(WorkspaceRequirements requirements)
{
    for (auto &buffer : requirements.buffers) buffer.regime = WorkspaceExecutionRegime::Any;
    return requirements;
}

/** @brief Prepared projection with an explicit row count, independent of the parent's phase hints. */
class ProjectionStage final : public GEMMStage
{
public:
    ProjectionStage(Params p, std::shared_ptr<const DeepSeekV4PreparedDrafter> owner) : GEMMStage(std::move(p)), owner_(std::move(owner)) {}
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    {
        const auto &p = getParams();
        return forAnyPhase(GEMMStage::getWorkspaceRequirements(p.m, p.n, p.k));
    }
private:
    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_; ///< Outlives the prepared handle.
};

/** @brief Fill the operands shared by a committed and a proposed join. */
CUDANextNJoin joinOperands(const DeepSeekV4PreparedDrafter &owner, const EmbeddingImage &embedding, CUDANextNRows rows, int capacity,
    bool counted, const float *leading, const float *residuals, float *output)
{
    const auto &m = owner.manifest();
    CUDANextNJoin join{.rows = rows, .capacity = capacity, .counted = counted, .hidden = m.hidden(), .hc = m.block().hc,
        .vocab = m.block().vocab, .normEps = m.normEps(),
        .embeddingSource = embedding.packed ? embedding.packed->device_data : embedding.tensor->gpu_data_ptr(),
        .sourceType = embedding.tensor->native_type(), .packedLayout = {}, .tables = {}, .leading = leading, .residuals = residuals,
        .embeddingGain = cells<const float>(*owner.global(G::EmbeddingNorm).tensor),
        .hiddenGain = cells<const float>(*owner.global(G::HiddenNorm).tensor), .output = output};
    if (embedding.packed)
    {
        join.packedLayout = embedding.packed->layout;
        join.tables = embedding.packed->iq_tables;
    }
    return join;
}

/** @return Row-list views inside the packed root. */
CUDANextNRows rowViews(const TensorBase &words, std::int32_t *positions, int window)
{
    auto *w = cells<std::int32_t>(words);
    return {.counts = w + 2 * static_cast<std::size_t>(window), .tokens = w, .positions = positions, .residuals = w + window};
}
#endif
} // namespace

#ifdef HAVE_CUDA
/** @brief A recorded stage with eight-bit copies of its matrices in the workspace. All steps share them; every step writes them before the capture, always with the same bytes. */
class CopiedWeightStage : public RecordedStage, public IWorkspaceConsumer
{
public:
    using RecordedStage::RecordedStage;
    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        require(leases_.empty() || workspace_ == workspace, "eight-bit stage cannot replace its captured workspace");
        require(!workspace || workspace->device() == device(), "eight-bit stage workspace belongs to another device");
        workspace_ = workspace;
    }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
    bool hasWorkspace() const override { return workspace_ != nullptr; }

protected:
    /** @return One quoted buffer, kept until the stage retires. */
    std::span<std::byte> retain(const char *name, std::size_t bytes)
    {
        require(workspace_ && workspace_->id() && workspace_->isAllocated(), "eight-bit stage has no materialized workspace");
        leases_.push_back(workspace_->retainBuffer(name, 0, bytes));
        return {static_cast<std::byte *>(leases_.back()->data()), bytes};
    }

private:
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::vector<std::shared_ptr<const WorkspaceBufferLease>> leases_;
};

/** @brief Token, normalized rows and joint projection of one step of a split drafter, see CUDANextNStepEntry.h. */
class StepEntryStage final : public CopiedWeightStage
{
    using Native = std::optional<CUDANextNStepEntryProgram>;

public:
    /** @param joint Prepared joint matrix. @p owner keeps its store alive. */
    StepEntryStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, Sealed operands, const ITensorGemm &joint, const void *weights, CUDANextNStepEntryBinding binding, int participants)
        : StepEntryStage(std::move(owner), std::move(operands), joint, weights, binding, participants, std::make_shared<Native>()) {}
    std::uint64_t graphCaptureVariantSignature() const override
    {
        return ((RecordedStage::graphCaptureVariantSignature() ^ reinterpret_cast<std::uintptr_t>(binding_.joint.codes)) * 1099511628211ULL) | 1u;
    }
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override { return NextNCUDAGraph::quoteStepEntryWorkspace(owner_->manifest(), participants_); }

protected:
    void prepare() override
    {
        ContiguousFloatingPointWeightDescriptor now{};
        require(joint_.exportContiguousFloatingPointWeights(now) && now.data == weights_, "step entry lost its prepared matrix");
        if (*native_) return;
        binding_.joint = CUDADraftHeadPlane::encode(static_cast<const std::uint16_t *>(weights_), 0, now.n, now.k, retain(kJointPlane, CUDADraftHeadPlane::bytes(now.n, now.k)), stream());
        binding_.exchange = retain(kJointExchange, CUDANextNStepEntryProgram::exchangeBytes());
        native_->emplace(CUDANextNStepEntryProgram::prepare(device(), binding_, kGeneration));
    }

private:
    static constexpr std::uint64_t kGeneration = 1; ///< The operands never move: PreparedStorageSeal checks their addresses.
    StepEntryStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, Sealed operands, const ITensorGemm &joint, const void *weights, CUDANextNStepEntryBinding binding, int participants,
        std::shared_ptr<Native> native)
        : CopiedWeightStage(std::move(owner), "nextn_cuda_step_entry", std::move(operands), [native](void *stream) { (*native)->record(stream, kGeneration); }),
          joint_(joint), weights_(weights), binding_(binding), participants_(participants), native_(std::move(native)) {}
    const ITensorGemm &joint_;
    const void *const weights_; ///< The BF16 matrix that the copy was made from.
    CUDANextNStepEntryBinding binding_;
    const int participants_;
    const std::shared_ptr<Native> native_;
};

/**
 * @brief Head and proposal of one step of a split drafter. Every participant projects its own token ranges, see CUDANextNSplitProposal.h. */
class SplitProposalStage final : public CopiedWeightStage
{
    struct Native
    {
        std::optional<CUDANextNSplitProposalProgram> program;
    };

public:
    /** @param head Prepared vocabulary matrix of the target. @p owner keeps its store alive. */
    SplitProposalStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, Sealed operands, const ITensorGemm &head, const void *weights, CUDANextNSplitProposalBinding binding,
        InlineSum sum)
        : SplitProposalStage(std::move(owner), std::move(operands), head, weights, binding, std::move(sum), std::make_shared<Native>()) {}

    std::uint64_t graphCaptureVariantSignature() const override
    {
        auto h = RecordedStage::graphCaptureVariantSignature();
        for (const auto address : {reinterpret_cast<std::uintptr_t>(binding_.peer.endpoints), reinterpret_cast<std::uintptr_t>(binding_.head.codes)}) h = (h ^ address) * 1099511628211ULL;
        return h | 1u;
    }
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    {
        return NextNCUDAGraph::quoteSplitHeadWorkspace(owner_->manifest(), sum_.participants());
    }

protected:
    void prepare() override
    {
        ContiguousFloatingPointWeightDescriptor now{};
        require(head_.exportContiguousFloatingPointWeights(now) && now.data == weights_, "split head lost its prepared matrix");
        if (native_->program) return sum_.verify(device(), binding_.peer);
        binding_.peer = sum_.bind(device());
        const auto [first, columns] = CUDANextNSplitProposalProgram::ownColumns(now.n, binding_.peer.rank, binding_.peer.layout.participants);
        binding_.head = CUDADraftHeadPlane::encode(static_cast<const std::uint16_t *>(weights_), first, columns, now.k,
            retain(kHeadPlane, CUDADraftHeadPlane::bytes(columns, now.k)), stream());
        native_->program.emplace(CUDANextNSplitProposalProgram::prepare(device(), binding_, kGeneration));
    }

private:
    static constexpr std::uint64_t kGeneration = 1; ///< The operands never move: PreparedStorageSeal checks their addresses.
    SplitProposalStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, Sealed operands, const ITensorGemm &head, const void *weights, CUDANextNSplitProposalBinding binding,
        InlineSum sum, std::shared_ptr<Native> native)
        : CopiedWeightStage(std::move(owner), "nextn_cuda_split_proposal", std::move(operands), [native](void *stream) { native->program->record(stream, kGeneration); }),
          head_(head), weights_(weights), binding_(binding), sum_(std::move(sum)), native_(std::move(native)) {}
    const ITensorGemm &head_;
    const void *const weights_; ///< The BF16 matrix that the copy was made from.
    CUDANextNSplitProposalBinding binding_;
    const InlineSum sum_;
    const std::shared_ptr<Native> native_;
};
#endif

std::vector<GraphArenaStorageEntry> NextNCUDAGraph::declareActivations(const DeepSeekV4DrafterManifest &m, DeviceId device, int proposals)
{
    require(device.is_cuda() && device.is_valid() && m.method() == DrafterMethod::LearnedNextN && proposals > 0 &&
        proposals <= m.proposalLimit() && proposals < m.window(), "proposal capacity is outside the drafter's contract");
    using T = BufferTensorType;
    using R = BufferRole;
    const auto &g = m.block();
    const std::size_t window = m.window(), hidden = m.hidden(), steps = proposals, vocab = g.vocab;
    const auto record = static_cast<std::size_t>(m.kvFormat().entryBytes());
    require(record % sizeof(std::int32_t) == 0, "packed record is not word-aligned");
    std::vector<GraphArenaStorageEntry> out;
    const auto include = [&](const auto &part) { out.insert(out.end(), part.begin(), part.end()); };
    include(DSparkCUDAQKVWave::declareActivations(m, device));
    include(DSparkCUDABlockAttention::declareActivations(m, device));
    include(DSparkCUDADraftPost::declareActivations(m, device));
    include(std::array{entry(B::DSPARK_POSITIONS, device, 1, 1, T::INT32, R::OUTPUT),
        entry(B::DSPARK_TRUNK, device, 1, g.hcWidth, T::FP32, R::OUTPUT),
        entry(B::DSPARK_HEAD_MIX, device, 1, g.hc, T::FP32, R::SCRATCH),
        entry(B::DSPARK_HEAD_RAW, device, 1, hidden, T::FP32, R::SCRATCH),
        entry(B::DSPARK_LOGITS, device, 1, vocab, T::FP32, R::SCRATCH),
        entry(B::DSPARK_TOPK_IDS, device, 1, 2 + kSplitHeadBlocks, T::INT32, R::SCRATCH),
        entry(B::DSPARK_TOPK_VALS, device, 1, proposalScratch(g.vocab), T::FP32, R::SCRATCH),
        entry(B::DSPARK_CONFIDENCE, device, steps, 1, T::FP32, R::OUTPUT),
        entry(B::DSPARK_SUPPORT, device, steps, 1, T::INT32, R::OUTPUT),
        entry(B::DSPARK_PROPOSALS, device, steps, 1, T::INT32, R::OUTPUT),
        entry(B::DSPARK_PROBABILITY, device, steps, 1, T::FP32, R::OUTPUT),
        entry(B::NEXTN_ROW_TOKENS, device, 1, RowWords{m.window()}.words(), T::INT32, R::SCRATCH),
        entry(B::NEXTN_ROW_POSITIONS, device, window, 1, T::INT32, R::SCRATCH),
        entry(B::NEXTN_JOINT, device, window * g.hc, 2 * hidden, T::FP32, R::SCRATCH),
        entry(B::NEXTN_CONTEXT_TRUNK, device, window, g.hcWidth, T::FP32, R::SCRATCH),
        entry(B::NEXTN_CONTEXT_MIX, device, window, g.hc, T::FP32, R::SCRATCH),
        entry(B::NEXTN_CONTEXT_NORM, device, window, hidden, T::FP32, R::SCRATCH),
        entry(B::NEXTN_PENDING_RAW, device, window, record / sizeof(std::int32_t), T::INT32, R::SCRATCH)});
    return out;
}

WorkspaceRequirements NextNCUDAGraph::quoteJointWorkspace(const DeepSeekV4DrafterManifest &m, DeviceId device)
{
#ifdef HAVE_CUDA
    const int rows = m.block().hc, hidden = m.hidden();
    if (ggufToTensorType(m.global(G::JointProjection).tensor.type) != TensorType::Q8_0)
        return cuda::floating_gemm_workspace::projectionRequirements(rows, hidden);
    constexpr auto q8 = kNativeQuantisedQ8ExecutionCodebook;
    return forAnyPhase(cuda::quantized_gemm_workspace::projectionRequirements(rows, hidden, 2 * hidden,
        cuda::NativeQuantisedWorkspaceHardware::checked(device.ordinal, cudaHardwareMetadata().at(device.ordinal).sm_count),
        cuda::quantized_gemm_workspace::NativeCodebooks{q8, q8}, /*allow_concurrent_prefill=*/false));
#else
    (void)m; (void)device;
    throw std::invalid_argument("DeepSeek-V4 NextN CUDA graph needs a CUDA build");
#endif
}

WorkspaceRequirements NextNCUDAGraph::quoteSplitHeadWorkspace(const DeepSeekV4DrafterManifest &m, int participants)
{
    WorkspaceRequirements out;
#ifdef HAVE_CUDA
    const int vocab = m.block().vocab, width = m.hidden();
    if (participants < 2 || ggufToTensorType(m.global(G::TargetOutput).tensor.type) != TensorType::BF16 || !CUDANextNSplitProposalProgram::admits(vocab, width, participants))
        return out;
    int most = 0;
    for (int rank = 0; rank < participants; ++rank) most = std::max(most, CUDANextNSplitProposalProgram::ownColumns(vocab, rank, participants).second);
    out.buffers.emplace_back(kHeadPlane, CUDADraftHeadPlane::bytes(most, width), 256u, true, WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
#else
    (void)m; (void)participants;
#endif
    return out;
}

WorkspaceRequirements NextNCUDAGraph::quoteStepEntryWorkspace(const DeepSeekV4DrafterManifest &m, int participants)
{
    WorkspaceRequirements out;
#ifdef HAVE_CUDA
    if (participants < 2 || ggufToTensorType(m.global(G::JointProjection).tensor.type) != TensorType::BF16 ||
        !CUDANextNStepEntryProgram::admits(m.hidden(), m.block().hc, ggufToTensorType(m.global(G::TargetEmbedding).tensor.type)))
        return out;
    const auto keep = [&](const char *name, std::size_t bytes) {
        out.buffers.emplace_back(name, bytes, 256u, true, WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
    };
    keep(kJointPlane, CUDADraftHeadPlane::bytes(m.hidden(), 2 * m.hidden()));
    keep(kJointExchange, CUDANextNStepEntryProgram::exchangeBytes());
#else
    (void)m; (void)participants;
#endif
    return out;
}

WorkspaceRequirements NextNCUDAGraph::quoteContextWorkspace(const DeepSeekV4DrafterManifest &m, DeviceId device)
{
#ifdef HAVE_CUDA
    return quoteContext(m, device).requirements();
#else
    (void)m; (void)device;
    throw std::invalid_argument("DeepSeek-V4 NextN CUDA graph needs a CUDA build");
#endif
}

std::unique_ptr<IComputeStage> NextNCUDAGraph::makeContextStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, int capacity, Source source)
{
#ifdef HAVE_CUDA
    require(owner && capacity > 0, "append needs its prepared drafter and a positive capacity");
    const auto &m = owner->manifest();
    const auto &g = m.block();
    const auto device = owner->device();
    const auto footprint = quoteContext(m, device);
    const auto native = owner->target_->nativeContextPreparation();
    require(native != nullptr, "target has no CUDA memory owner");
    const Arena roots(*owner, arena, native->memory());
    const bool verifier = source == Source::AcceptedVerifier;
    require(!verifier || capacity <= m.window(), "accepted rows exceed the context window");
    const auto countId = verifier ? B::DSPARK_VERIFY_ACCEPTED_COUNTS : B::PREFILL_CHUNK_GEOMETRY;
    const auto tokenId = verifier ? B::MTP_VERIFIER_INPUT_TOKENS : B::PREFILL_CHUNK_TOKEN_IDS;
    const auto positionId = verifier ? B::MTP_VERIFIER_POSITION_IDS : B::PREFILL_CHUNK_POSITION_IDS;
    const auto count = roots.i(countId), tokens = roots.i(tokenId), positions = roots.i(positionId);
    const auto trunk = roots.f(B::HIDDEN_STATE), ring = roots.i(B::DSPARK_RING);
    const auto layout = m.contextLayout();
    require(tokens->size_bytes() >= capacity * sizeof(std::int32_t) && positions->size_bytes() >= capacity * sizeof(std::int32_t) &&
        trunk->size_bytes() >= static_cast<std::size_t>(capacity) * g.hcWidth * sizeof(float) &&
        ring->size_bytes() == layout.ringBytes(), "append source does not cover its admitted rows");
    const auto words = roots.i(B::NEXTN_ROW_TOKENS), rowPositions = roots.i(B::NEXTN_ROW_POSITIONS);
    const auto joint = roots.f(B::NEXTN_JOINT), input = roots.f(B::NEXTN_CONTEXT_TRUNK), mix = roots.f(B::NEXTN_CONTEXT_MIX),
        norm = roots.f(B::NEXTN_CONTEXT_NORM);
    const auto embedding = targetEmbedding(*owner, target);
    const auto raw = [&](S role) -> TensorBase & { return *owner->stage(0, role).tensor; };
    auto &mixer = raw(S::HCAttnFn), &scale = raw(S::HCAttnScale), &base = raw(S::HCAttnBase), &gain = raw(S::AttentionNorm),
         &kvGain = raw(S::KVNorm);

    Sealed sealed{.inputs = {count, tokens, positions, trunk, ring}, .outputs = {words, rowPositions, joint, input, mix, norm, ring},
        .weights = {&mixer, &scale, &base, &gain, &kvGain, owner->global(G::EmbeddingNorm).tensor, owner->global(G::HiddenNorm).tensor},
        .contract = StageBufferContract::build().addInput(countId, "INT32").addInput(tokenId, "INT32").addInput(positionId, "INT32")
            .addInput(B::HIDDEN_STATE, "FP32").addInOut(B::DSPARK_RING, "INT32").addOutput(B::NEXTN_ROW_TOKENS, "INT32")
            .addOutput(B::NEXTN_ROW_POSITIONS, "INT32").addOutput(B::NEXTN_JOINT, "FP32").addOutput(B::NEXTN_CONTEXT_TRUNK, "FP32")
            .addOutput(B::NEXTN_CONTEXT_MIX, "FP32").addOutput(B::NEXTN_CONTEXT_NORM, "FP32"),
        .identity = {static_cast<std::uint64_t>(capacity), static_cast<std::uint64_t>(source), footprint.sites(),
            reinterpret_cast<std::uintptr_t>(embedding.tensor), reinterpret_cast<std::uintptr_t>(embedding.packed.get())}};
    if (!embedding.packed) sealed.weights.push_back(embedding.tensor);

    auto *const ringBytes = cells<std::uint8_t>(*ring);
    auto *const carry = reinterpret_cast<float *>(ringBytes + layout.carryOffset());
    const auto rows = rowViews(*words, cells<std::int32_t>(*rowPositions), m.window());
    const auto *const liveRows = cells<const std::int32_t>(*count) + (verifier ? 1 : 0);
    const CUDANextNCommittedSource committed{.count = liveRows, .tokens = cells<const std::int32_t>(*tokens),
        .positions = cells<const std::int32_t>(*positions), .capacity = capacity, .window = m.window(),
        .contextLimit = m.contextLimit(), .vocab = g.vocab};
    const auto join = joinOperands(*owner, embedding, rows, m.window(), true, carry, cells<const float>(*trunk), cells<float>(*joint));
    const RowExtent extent{m.window(), rows.counts};
    const GroupedProjectionArgs mixing{.extent = extent, .groups = 1, .rank = g.hc, .groupWidth = g.hcWidth,
        .format = weightFormat(mixer), .weight = mixer.gpu_data_ptr(), .input = cells<const float>(*input), .output = cells<float>(*mix)};
    const HCReadArgs read{.extent = extent, .hc = g.hc, .hidden = m.hidden(), .head = true, .normEps = m.normEps(), .hcEps = g.hcEps,
        .sinkhornIters = g.sinkhornIterations, .trunk = cells<const float>(*input), .mixes = cells<const float>(*mix),
        .scale = cells<const float>(scale), .base = cells<const float>(base), .gain = cells<const float>(gain),
        .outputEps = m.normEps(), .output = cells<float>(*norm)};
    const std::span<const float> kvGains{cells<const float>(kvGain), static_cast<std::size_t>(m.kvFormat().headDim)};
    const std::span<std::uint8_t> records{ringBytes, layout.stageBytes()};
    auto scratch = std::make_shared<ContextStage::Native>();
    auto record = [=, format = m.kvFormat(), rope = m.rope(), eps = m.normEps(), hidden = m.hidden(), window = m.window(),
                   contextLimit = m.contextLimit(), width = static_cast<std::size_t>(g.hcWidth), hc = g.hc, ordinal = device.ordinal,
                   jointInput = cells<const float>(*joint), jointOutput = cells<float>(*input), kvInput = cells<const float>(*norm)](void *stream) {
        const auto &n = *scratch;
        recordCUDANextNCommittedRows(committed, rows, hc, stream);
        // Without a Q8_0 matrix everything below is one chain with one control launch: all its counts are final now.
        CUDACountedLaunches launches;
        auto *const chain = n.joint->quantized() || n.kv->quantized() ? nullptr : &launches;
        recordCUDANextNJoin(join, stream, chain);
        // The join puts one embedding in front of all residual streams of a row.
        const CommittedProjectionRows streams{rows.counts + 1, footprint.streams, footprint.streams, hc == kDSparkForkedRows && hidden % 2048 == 0 ? hidden : 0};
        const CommittedProjectionRows keys{rows.counts, window, window};
        if (n.joint->quantized()) n.joint->recordPack(streams, jointInput, n.scratch, ordinal, stream);
        n.joint->recordRows(streams, jointInput, n.scratch, jointOutput, ordinal, stream, chain);
        recordCUDADeepSeekV4NextNContextRead(mixing, read, stream, chain);
        if (n.kv->quantized()) n.kv->recordPack(keys, kvInput, n.scratch, ordinal, stream);
        const auto tiles = n.kv->recordTiles(keys, kvInput, n.scratch, static_cast<float *>(n.latent->data()), ordinal, stream, chain);
        const DSparkCommittedSuffixKVArgs publication{{rows.counts, rows.positions, window, window, contextLimit}, format, rope, eps, kvGains,
            {tiles.data, static_cast<std::size_t>(window) * n.kv->columns() * tiles.planes}, tiles.planes, records};
        recordCUDADeepSeekV4DSparkCommittedSuffixKV(std::span{&publication, 1u}, stream, chain);
        // The join above consumed the previous carry; only now may it be replaced.
        recordCUDANextNCarry(liveRows, capacity, join.residuals, carry, width, stream, chain);
        if (chain) chain->record(stream);
    };
    return std::make_unique<ContextStage>(std::move(owner), std::move(sealed), footprint, std::move(scratch), std::move(record));
#else
    (void)owner; (void)target; (void)arena; (void)capacity; (void)source;
    throw std::invalid_argument("DeepSeek-V4 NextN CUDA graph needs a CUDA build");
#endif
}

std::unique_ptr<IComputeStage> NextNCUDAGraph::makeServingPieceStage(
    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, const FrozenModelWeightSet &target, BufferArena &arena,
    int capacity, const std::int32_t *count, const std::int32_t *tokens, const std::int32_t *positions,
    const std::uint32_t *seat, std::uint32_t seatCount, std::uint8_t *rings)
{
#ifdef HAVE_CUDA
    require(owner && capacity > 0 && count && tokens && positions && seat && seatCount > 0 && rings,
        "serving piece append needs arena, count, tokens, positions, seat and rings");
    const auto &m = owner->manifest();
    const auto &g = m.block();
    const auto device = owner->device();
    const auto footprint = quoteContext(m, device);
    const auto native = owner->target_->nativeContextPreparation();
    require(native != nullptr, "target has no CUDA memory owner");
    const Arena roots(*owner, arena, native->memory());
    const auto trunk = roots.f(B::HIDDEN_STATE), ring = roots.i(B::DSPARK_RING);
    const auto layout = m.contextLayout();
    require(trunk->size_bytes() >= static_cast<std::size_t>(capacity) * g.hcWidth * sizeof(float) &&
        ring->size_bytes() == layout.ringBytes(), "serving piece source does not cover its admitted rows");
    const auto words = roots.i(B::NEXTN_ROW_TOKENS), rowPositions = roots.i(B::NEXTN_ROW_POSITIONS);
    const auto joint = roots.f(B::NEXTN_JOINT), input = roots.f(B::NEXTN_CONTEXT_TRUNK), mix = roots.f(B::NEXTN_CONTEXT_MIX),
        norm = roots.f(B::NEXTN_CONTEXT_NORM);
    const auto embedding = targetEmbedding(*owner, target);
    const auto raw = [&](S role) -> TensorBase & { return *owner->stage(0, role).tensor; };
    auto &mixer = raw(S::HCAttnFn), &scale = raw(S::HCAttnScale), &base = raw(S::HCAttnBase), &gain = raw(S::AttentionNorm),
         &kvGain = raw(S::KVNorm);

    Sealed sealed{.inputs = {trunk, ring}, .outputs = {words, rowPositions, joint, input, mix, norm, ring},
        .weights = {&mixer, &scale, &base, &gain, &kvGain, owner->global(G::EmbeddingNorm).tensor, owner->global(G::HiddenNorm).tensor},
        .contract = StageBufferContract::build()
            .addInput(B::HIDDEN_STATE, "FP32").addInOut(B::DSPARK_RING, "INT32").addOutput(B::NEXTN_ROW_TOKENS, "INT32")
            .addOutput(B::NEXTN_ROW_POSITIONS, "INT32").addOutput(B::NEXTN_JOINT, "FP32").addOutput(B::NEXTN_CONTEXT_TRUNK, "FP32")
            .addOutput(B::NEXTN_CONTEXT_MIX, "FP32").addOutput(B::NEXTN_CONTEXT_NORM, "FP32"),
        .identity = {static_cast<std::uint64_t>(capacity), footprint.sites(),
            reinterpret_cast<std::uintptr_t>(count), reinterpret_cast<std::uintptr_t>(tokens),
            reinterpret_cast<std::uintptr_t>(positions), reinterpret_cast<std::uintptr_t>(seat),
            static_cast<std::uint64_t>(seatCount), reinterpret_cast<std::uintptr_t>(rings),
            reinterpret_cast<std::uintptr_t>(embedding.tensor), reinterpret_cast<std::uintptr_t>(embedding.packed.get())}};
    if (!embedding.packed) sealed.weights.push_back(embedding.tensor);

    auto *const ringBytesPtr = cells<std::uint8_t>(*ring);
    auto *const carry = reinterpret_cast<float *>(ringBytesPtr + layout.carryOffset());
    const auto rows = rowViews(*words, cells<std::int32_t>(*rowPositions), m.window());
    const CUDANextNCommittedSource committed{.count = count, .tokens = tokens, .positions = positions,
        .capacity = capacity, .window = m.window(), .contextLimit = m.contextLimit(), .vocab = g.vocab};
    const auto join = joinOperands(*owner, embedding, rows, m.window(), true, carry, cells<const float>(*trunk), cells<float>(*joint));
    const RowExtent extent{m.window(), rows.counts};
    const GroupedProjectionArgs mixing{.extent = extent, .groups = 1, .rank = g.hc, .groupWidth = g.hcWidth,
        .format = weightFormat(mixer), .weight = mixer.gpu_data_ptr(), .input = cells<const float>(*input), .output = cells<float>(*mix)};
    const HCReadArgs read{.extent = extent, .hc = g.hc, .hidden = m.hidden(), .head = true, .normEps = m.normEps(), .hcEps = g.hcEps,
        .sinkhornIters = g.sinkhornIterations, .trunk = cells<const float>(*input), .mixes = cells<const float>(*mix),
        .scale = cells<const float>(scale), .base = cells<const float>(base), .gain = cells<const float>(gain),
        .outputEps = m.normEps(), .output = cells<float>(*norm)};
    const std::span<const float> kvGains{cells<const float>(kvGain), static_cast<std::size_t>(m.kvFormat().headDim)};
    const std::span<std::uint8_t> records{ringBytesPtr, layout.stageBytes()};
    const auto ringBytes = layout.ringBytes();
    auto scratch = std::make_shared<ContextStage::Native>();
    auto record = [=, format = m.kvFormat(), rope = m.rope(), eps = m.normEps(), hidden = m.hidden(), window = m.window(),
                   contextLimit = m.contextLimit(), width = static_cast<std::size_t>(g.hcWidth), hc = g.hc, ordinal = device.ordinal,
                   jointInput = cells<const float>(*joint), jointOutput = cells<float>(*input), kvInput = cells<const float>(*norm)](void *stream) {
        const auto &n = *scratch;
        recordCUDANextNSeatRingCopy(rings, seat, ringBytes, ringBytesPtr, nullptr, 0, stream);
        recordCUDANextNCommittedRows(committed, rows, hc, stream);
        CUDACountedLaunches launches;
        auto *const chain = n.joint->quantized() || n.kv->quantized() ? nullptr : &launches;
        recordCUDANextNJoin(join, stream, chain);
        const CommittedProjectionRows streams{rows.counts + 1, footprint.streams, footprint.streams, hc == kDSparkForkedRows && hidden % 2048 == 0 ? hidden : 0};
        const CommittedProjectionRows keys{rows.counts, window, window};
        if (n.joint->quantized()) n.joint->recordPack(streams, jointInput, n.scratch, ordinal, stream);
        n.joint->recordRows(streams, jointInput, n.scratch, jointOutput, ordinal, stream, chain);
        recordCUDADeepSeekV4NextNContextRead(mixing, read, stream, chain);
        if (n.kv->quantized()) n.kv->recordPack(keys, kvInput, n.scratch, ordinal, stream);
        const auto tiles = n.kv->recordTiles(keys, kvInput, n.scratch, static_cast<float *>(n.latent->data()), ordinal, stream, chain);
        const DSparkCommittedSuffixKVArgs publication{{rows.counts, rows.positions, window, window, contextLimit}, format, rope, eps, kvGains,
            {tiles.data, static_cast<std::size_t>(window) * n.kv->columns() * tiles.planes}, tiles.planes, records};
        recordCUDADeepSeekV4DSparkCommittedSuffixKV(std::span{&publication, 1u}, stream, chain);
        recordCUDANextNCarry(count, capacity, join.residuals, carry, width, stream, chain);
        if (chain) chain->record(stream);
        recordCUDANextNSeatRingStore(ringBytesPtr, ringBytes, rings, seat, stream);
    };
    return std::make_unique<ContextStage>(std::move(owner), std::move(sealed), footprint, std::move(scratch), std::move(record));
#else
    (void)owner; (void)target; (void)arena; (void)capacity; (void)count; (void)tokens; (void)positions; (void)seat; (void)seatCount; (void)rings;
    throw std::invalid_argument("DeepSeek-V4 NextN CUDA graph needs a CUDA build");
#endif
}

std::unique_ptr<IComputeStage> NextNCUDAGraph::makeServingDecodeStage(
    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, const FrozenModelWeightSet &target, BufferArena &arena,
    int maxRows, int width, const serving_step::Window *window, const std::int32_t *windowTokens,
    std::uint32_t seatCount, std::uint8_t *rings)
{
#ifdef HAVE_CUDA
    require(owner && maxRows > 0 && width > 0 && width <= maxRows && maxRows % width == 0 &&
        window && windowTokens && seatCount > 0 && rings,
        "serving decode append needs arena, window, tokens, seats and rings");
    const auto &m = owner->manifest();
    const auto &g = m.block();
    const auto device = owner->device();
    auto footprint = quoteContext(m, device);
    const auto maxRequests = static_cast<std::uint32_t>(maxRows / width);
    const auto hcWidth = static_cast<std::size_t>(g.hcWidth);
    const auto native = owner->target_->nativeContextPreparation();
    require(native != nullptr, "target has no CUDA memory owner");
    const Arena roots(*owner, arena, native->memory());
    const auto trunk = roots.f(B::HIDDEN_STATE), ring = roots.i(B::DSPARK_RING);
    const auto layout = m.contextLayout();
    require(trunk->size_bytes() >= static_cast<std::size_t>(maxRows) * hcWidth * sizeof(float) &&
        ring->size_bytes() == layout.ringBytes(), "serving decode source does not cover its admitted rows");
    const auto words = roots.i(B::NEXTN_ROW_TOKENS), rowPositions = roots.i(B::NEXTN_ROW_POSITIONS);
    const auto joint = roots.f(B::NEXTN_JOINT), input = roots.f(B::NEXTN_CONTEXT_TRUNK), mix = roots.f(B::NEXTN_CONTEXT_MIX),
        norm = roots.f(B::NEXTN_CONTEXT_NORM);
    const auto embedding = targetEmbedding(*owner, target);
    const auto raw = [&](S role) -> TensorBase & { return *owner->stage(0, role).tensor; };
    auto &mixer = raw(S::HCAttnFn), &scale = raw(S::HCAttnScale), &base = raw(S::HCAttnBase), &gain = raw(S::AttentionNorm),
         &kvGain = raw(S::KVNorm);

    // Slice metadata + accepted residuals live in the stage's own device workspace (zero new arena roots).
    struct SliceStage final : public IComputeStage, public IWorkspaceConsumer
    {
        std::shared_ptr<ContextStage> inner;
        std::shared_ptr<const WorkspaceBufferLease> sliceCount, sliceTokens, slicePositions, sliceSeat, sliceResiduals;
        WorkspaceRequirements sliceReqs;
        DeviceWorkspaceManager *ws = nullptr;
        std::size_t tokensBytes = 0, positionsBytes = 0, residualsBytes = 0;
        SliceStage(std::shared_ptr<ContextStage> s, int w, std::size_t hcW)
            : IComputeStage(s->device()), inner(std::move(s)),
              tokensBytes(static_cast<std::size_t>(w) * sizeof(std::int32_t)),
              positionsBytes(static_cast<std::size_t>(w) * sizeof(std::int32_t)),
              residualsBytes(static_cast<std::size_t>(w) * hcW * sizeof(float))
        {
            sliceReqs = inner->getWorkspaceRequirements(0, 0, 0);
            sliceReqs.buffers.emplace_back("nextn.serving.slice.count", sizeof(std::int32_t), 256u, true, WorkspaceExecutionRegime::Any);
            sliceReqs.buffers.emplace_back("nextn.serving.slice.tokens", tokensBytes, 256u, true, WorkspaceExecutionRegime::Any);
            sliceReqs.buffers.emplace_back("nextn.serving.slice.positions", positionsBytes, 256u, true, WorkspaceExecutionRegime::Any);
            sliceReqs.buffers.emplace_back("nextn.serving.slice.seat", sizeof(std::uint32_t), 256u, true, WorkspaceExecutionRegime::Any);
            sliceReqs.buffers.emplace_back("nextn.serving.slice.residuals", residualsBytes, 256u, true, WorkspaceExecutionRegime::Any);
        }
        WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override { return sliceReqs; }
        void bindWorkspace(DeviceWorkspaceManager *workspace) override { ws = workspace; inner->bindWorkspace(workspace); }
        DeviceWorkspaceManager *getWorkspace() const override { return ws; }
        bool hasWorkspace() const override { return ws != nullptr; }
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            if (!sliceCount && ws && ws->isAllocated())
            {
                sliceCount = ws->retainBuffer("nextn.serving.slice.count", 0, sizeof(std::int32_t));
                sliceTokens = ws->retainBuffer("nextn.serving.slice.tokens", 0, tokensBytes);
                slicePositions = ws->retainBuffer("nextn.serving.slice.positions", 0, positionsBytes);
                sliceSeat = ws->retainBuffer("nextn.serving.slice.seat", 0, sizeof(std::uint32_t));
                sliceResiduals = ws->retainBuffer("nextn.serving.slice.residuals", 0, residualsBytes);
            }
            return inner->prepareGraphLaunch(ctx, stream);
        }
        bool execute(IDeviceContext *ctx) override
        {
            inner->setGPUStream(requireGPUStream());
            return inner->execute(ctx);
        }
        bool supportsBackend(ComputeBackendType b) const override { return inner->supportsBackend(b); }
        ComputeStageType type() const override { return inner->type(); }
        std::string name() const override { return "nextn_cuda_serving_decode_context"; }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return inner->graphLaunchPreparationPolicy(); }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return inner->supportsGraphCaptureAfterLaunchPreparation(); }
        bool isGraphCapturable() const override { return inner->isGraphCapturable(); }
        bool allowsZeroOutput() const override { return true; }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
        StageBufferContract bufferContract() const override { return inner->bufferContract(); }
        std::uint64_t graphCaptureVariantSignature() const override { return inner->graphCaptureVariantSignature(); }
        std::size_t cudaLiveArrivalSites() const noexcept { return inner->cudaLiveArrivalSites(); }
        StageDumpInfo buildDumpInfoImpl() const override { return inner->getDumpInfo(); }
    };

    Sealed sealed{.inputs = {trunk, ring}, .outputs = {words, rowPositions, joint, input, mix, norm, ring},
        .weights = {&mixer, &scale, &base, &gain, &kvGain, owner->global(G::EmbeddingNorm).tensor, owner->global(G::HiddenNorm).tensor},
        .contract = StageBufferContract::build()
            .addInput(B::HIDDEN_STATE, "FP32").addInOut(B::DSPARK_RING, "INT32").addOutput(B::NEXTN_ROW_TOKENS, "INT32")
            .addOutput(B::NEXTN_ROW_POSITIONS, "INT32").addOutput(B::NEXTN_JOINT, "FP32").addOutput(B::NEXTN_CONTEXT_TRUNK, "FP32")
            .addOutput(B::NEXTN_CONTEXT_MIX, "FP32").addOutput(B::NEXTN_CONTEXT_NORM, "FP32"),
        .identity = {static_cast<std::uint64_t>(maxRows), static_cast<std::uint64_t>(width), footprint.sites(),
            reinterpret_cast<std::uintptr_t>(window), reinterpret_cast<std::uintptr_t>(windowTokens),
            static_cast<std::uint64_t>(seatCount), reinterpret_cast<std::uintptr_t>(rings),
            reinterpret_cast<std::uintptr_t>(embedding.tensor), reinterpret_cast<std::uintptr_t>(embedding.packed.get())}};
    if (!embedding.packed) sealed.weights.push_back(embedding.tensor);

    auto *const ringBytesPtr = cells<std::uint8_t>(*ring);
    auto *const carry = reinterpret_cast<float *>(ringBytesPtr + layout.carryOffset());
    const auto rows = rowViews(*words, cells<std::int32_t>(*rowPositions), m.window());
    const auto ringBytes = layout.ringBytes();
    const std::span<const float> kvGains{cells<const float>(kvGain), static_cast<std::size_t>(m.kvFormat().headDim)};
    const std::span<std::uint8_t> records{ringBytesPtr, layout.stageBytes()};
    auto scratch = std::make_shared<ContextStage::Native>();
    struct SliceHolder { CUDANextNServingSlice slice; };
    auto holder = std::make_shared<SliceHolder>();
    auto record = [=, format = m.kvFormat(), rope = m.rope(), eps = m.normEps(), hidden = m.hidden(), win = m.window(),
                   contextLimit = m.contextLimit(), hc = g.hc, ordinal = device.ordinal,
                   hcEps = g.hcEps, sinkhornIters = g.sinkhornIterations, vocab = g.vocab,
                   trunkPtr = cells<const float>(*trunk),
                   jointInput = cells<const float>(*joint), jointOutput = cells<float>(*input),
                   mixPtr = cells<float>(*mix), kvInput = cells<float>(*norm),
                   mixerFmt = weightFormat(mixer), mixerPtr = mixer.gpu_data_ptr(),
                   scalePtr = cells<const float>(scale), basePtr = cells<const float>(base), gainPtr = cells<const float>(gain),
                   join = joinOperands(*owner, embedding, rows, m.window(), true, carry, nullptr, cells<float>(*joint))](void *stream) {
        const auto &n = *scratch;
        const auto &sl = holder->slice;
        const CUDANextNCommittedSource committed{.count = sl.count, .tokens = sl.tokens, .positions = sl.positions,
            .capacity = width, .window = win, .contextLimit = contextLimit, .vocab = vocab};
        auto joinCall = join;
        joinCall.residuals = sl.residuals;
        const RowExtent extent{win, rows.counts};
        const GroupedProjectionArgs mixing{.extent = extent, .groups = 1, .rank = hc, .groupWidth = static_cast<int>(hcWidth),
            .format = mixerFmt, .weight = mixerPtr, .input = jointOutput, .output = mixPtr};
        const HCReadArgs read{.extent = extent, .hc = hc, .hidden = hidden, .head = true, .normEps = eps, .hcEps = hcEps,
            .sinkhornIters = sinkhornIters, .trunk = jointOutput, .mixes = mixPtr,
            .scale = scalePtr, .base = basePtr, .gain = gainPtr,
            .outputEps = eps, .output = kvInput};
        for (std::uint32_t req = 0; req < maxRequests; ++req)
        {
            recordCUDANextNServingSlice(&window->settled, window->settle_row, window->settle_seat, &window->settle_width,
                window->position, windowTokens, trunkPtr, req, width, maxRows, hcWidth, sl, stream);
            recordCUDANextNSeatRingCopy(rings, sl.seat, ringBytes, ringBytesPtr, nullptr, 0, stream, sl.count);
            recordCUDANextNCommittedRows(committed, rows, hc, stream);
            CUDACountedLaunches launches;
            auto *const chain = n.joint->quantized() || n.kv->quantized() ? nullptr : &launches;
            recordCUDANextNJoin(joinCall, stream, chain);
            const CommittedProjectionRows streams{rows.counts + 1, footprint.streams, footprint.streams, hc == kDSparkForkedRows && hidden % 2048 == 0 ? hidden : 0};
            const CommittedProjectionRows keys{rows.counts, win, win};
            if (n.joint->quantized()) n.joint->recordPack(streams, jointInput, n.scratch, ordinal, stream);
            n.joint->recordRows(streams, jointInput, n.scratch, jointOutput, ordinal, stream, chain);
            recordCUDADeepSeekV4NextNContextRead(mixing, read, stream, chain);
            if (n.kv->quantized()) n.kv->recordPack(keys, kvInput, n.scratch, ordinal, stream);
            const auto tiles = n.kv->recordTiles(keys, kvInput, n.scratch, static_cast<float *>(n.latent->data()), ordinal, stream, chain);
            const DSparkCommittedSuffixKVArgs publication{{rows.counts, rows.positions, win, win, contextLimit}, format, rope, eps, kvGains,
                {tiles.data, static_cast<std::size_t>(win) * n.kv->columns() * tiles.planes}, tiles.planes, records};
            recordCUDADeepSeekV4DSparkCommittedSuffixKV(std::span{&publication, 1u}, stream, chain);
            recordCUDANextNCarry(sl.count, width, joinCall.residuals, carry, hcWidth, stream, chain);
            if (chain) chain->record(stream);
            recordCUDANextNSeatRingStore(ringBytesPtr, ringBytes, rings, sl.seat, stream, sl.count);
        }
    };
    auto inner = std::make_shared<ContextStage>(std::move(owner), std::move(sealed), footprint, std::move(scratch), std::move(record));
    struct BoundSliceStage final : public IComputeStage, public IWorkspaceConsumer
    {
        std::unique_ptr<SliceStage> impl;
        std::shared_ptr<SliceHolder> holder;
        BoundSliceStage(std::unique_ptr<SliceStage> s, std::shared_ptr<SliceHolder> h) : IComputeStage(s->device()), impl(std::move(s)), holder(std::move(h)) {}
        WorkspaceRequirements getWorkspaceRequirements(int a, int b, int c) const override { return impl->getWorkspaceRequirements(a, b, c); }
        void bindWorkspace(DeviceWorkspaceManager *w) override { impl->bindWorkspace(w); }
        DeviceWorkspaceManager *getWorkspace() const override { return impl->getWorkspace(); }
        bool hasWorkspace() const override { return impl->hasWorkspace(); }
        bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
        {
            const bool ok = impl->prepareGraphLaunch(ctx, stream);
            if (ok)
            {
                holder->slice = {
                    .count = static_cast<std::int32_t *>(impl->sliceCount->data()),
                    .tokens = static_cast<std::int32_t *>(impl->sliceTokens->data()),
                    .positions = static_cast<std::int32_t *>(impl->slicePositions->data()),
                    .seat = static_cast<std::uint32_t *>(impl->sliceSeat->data()),
                    .residuals = static_cast<float *>(impl->sliceResiduals->data()),
                };
            }
            return ok;
        }
        bool execute(IDeviceContext *ctx) override
        {
            impl->setGPUStream(requireGPUStream());
            return impl->execute(ctx);
        }
        bool supportsBackend(ComputeBackendType b) const override { return impl->supportsBackend(b); }
        ComputeStageType type() const override { return impl->type(); }
        std::string name() const override { return impl->name(); }
        GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return impl->graphLaunchPreparationPolicy(); }
        bool supportsGraphCaptureAfterLaunchPreparation() const override { return impl->supportsGraphCaptureAfterLaunchPreparation(); }
        bool isGraphCapturable() const override { return impl->isGraphCapturable(); }
        bool allowsZeroOutput() const override { return true; }
        bool supportsPaddedPrefillRealLengthContract() const override { return true; }
        bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
        StageBufferContract bufferContract() const override { return impl->bufferContract(); }
        std::uint64_t graphCaptureVariantSignature() const override { return impl->graphCaptureVariantSignature(); }
        StageDumpInfo buildDumpInfoImpl() const override { return impl->getDumpInfo(); }
    };
    return std::make_unique<BoundSliceStage>(std::make_unique<SliceStage>(std::move(inner), width, hcWidth), std::move(holder));
#else
    (void)owner; (void)target; (void)arena; (void)maxRows; (void)width; (void)window; (void)windowTokens; (void)seatCount; (void)rings;
    throw std::invalid_argument("DeepSeek-V4 NextN CUDA graph needs a CUDA build");
#endif
}

ComputeGraph NextNCUDAGraph::buildProposals(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache &cache, int proposals, DraftTensorParallel split)
{
    return buildProposalsImpl(std::move(owner), target, arena, &cache, proposals, split, nullptr);
}

ComputeGraph NextNCUDAGraph::buildServingGreedy(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, int proposals, DraftTensorParallel split,
    const ServingDraftBinding &serving)
{
    return buildProposalsImpl(std::move(owner), target, arena, nullptr, proposals, split, &serving);
}

ComputeGraph NextNCUDAGraph::buildProposalsImpl(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache *cache, int proposals, DraftTensorParallel split,
    const ServingDraftBinding *serving)
{
#ifdef HAVE_CUDA
    require(owner && (serving
        ? (serving->frontier && serving->anchor && serving->seat && serving->proposals && serving->rings && serving->seatCount > 0)
        : (cache && cache->deviceSequenceCachedTokenCountPtr())),
        "proposals need their drafter and the device frontier");
    const auto &m = owner->manifest();
    const auto &g = m.block();
    const auto device = owner->device();
    const auto native = owner->target_->nativeContextPreparation();
    require(native != nullptr, "target has no CUDA memory owner");
    const Arena roots(*owner, arena, native->memory());
    for (const auto &e : declareActivations(m, device, proposals)) (void)roots.declared(e);
    const auto embedding = targetEmbedding(*owner, target);
    const auto &head = borrowedTargetTable(m, target, G::TargetOutput, device);
    auto *const sampler = getBackendFor(device);
    require(sampler != nullptr, "device has no backend");
    const auto ring = roots.i(B::DSPARK_RING), pending = roots.i(B::NEXTN_PENDING_RAW), anchor = roots.i(B::MTP_CONDITION_TOKEN);
    const auto words = roots.i(B::NEXTN_ROW_TOKENS), position = roots.i(B::DSPARK_POSITIONS), chosen = roots.i(B::DSPARK_PROPOSALS);
    const auto joint = roots.f(B::NEXTN_JOINT), trunk = roots.f(B::DSPARK_TRUNK), logits = roots.f(B::DSPARK_LOGITS);
    const auto topIds = roots.i(B::DSPARK_TOPK_IDS), support = roots.i(B::DSPARK_SUPPORT);
    const auto topValues = roots.f(B::DSPARK_TOPK_VALS), mass = roots.f(B::DSPARK_PROBABILITY), confidence = roots.f(B::DSPARK_CONFIDENCE);
    const auto f = [&](B id) { return FloatBinding(*arena.getSharedTensor(id), id); };
    const auto gain = [&](TensorBase *t) { return ImmutableWeightBinding(*t); };
    const auto global = [&](G role) { return owner->global(role).tensor; };
    const auto rows = rowViews(*words, cells<std::int32_t>(*position), m.window());
    const auto *const carry = reinterpret_cast<const float *>(cells<std::uint8_t>(*ring) + m.contextLayout().carryOffset());
    const std::vector<TensorBase *> joinGains{global(G::EmbeddingNorm), global(G::HiddenNorm)};
    const auto *const frontierPtr = serving ? serving->frontier : cache->deviceSequenceCachedTokenCountPtr();
    const auto *const anchorPtr = serving ? serving->anchor : cells<const std::int32_t>(*anchor);
    auto *const proposalsPtr = serving ? serving->proposals : cells<std::int32_t>(*chosen);
    const std::vector<std::uint64_t> source{reinterpret_cast<std::uintptr_t>(embedding.tensor),
        reinterpret_cast<std::uintptr_t>(embedding.packed.get()),
        reinterpret_cast<std::uintptr_t>(cache),
        reinterpret_cast<std::uintptr_t>(frontierPtr),
        reinterpret_cast<std::uintptr_t>(anchorPtr),
        reinterpret_cast<std::uintptr_t>(proposalsPtr),
        serving ? reinterpret_cast<std::uintptr_t>(serving->seat) : 0u,
        serving ? reinterpret_cast<std::uintptr_t>(serving->rings) : 0u};

    ComputeGraph graph;
    std::string previous;
    const auto append = [&](const std::string &name, std::unique_ptr<IComputeStage> stage) {
        graph.addNode(name, std::move(stage), device);
        if (!previous.empty()) graph.addDependency(name, previous);
        previous = name;
    };
    const auto primitive = [&](const std::string &name, Ops::Operation op) {
        append(name, std::make_unique<Ops>(Ops::Params{.device_id = device, .rows = {1, std::nullopt}, .operation = std::move(op)}));
    };
    const auto project = [&](const std::string &name, const WeightBinding &w, PreparedWeightStore &store, B from, B to, int m_) {
        require(w.prepared && w.prepared->device == device && w.prepared->binding_id == w.binding_id && store.gemmKernel(*w.prepared),
            "projection has no prepared matrix");
        append(name, std::make_unique<ProjectionStage>(GEMMStage::Params{.device_id = device, .A = f(from).tensor, .B = w.tensor,
            .C = f(to).tensor, .m = m_, .n = static_cast<int>(w.tensor->shape()[0]), .k = static_cast<int>(w.tensor->shape()[1]),
            .a_buffer_id = from, .c_buffer_id = to, .prepared_ref = w.prepared, .prepared_store = &store,
            .dense_output_root = m_ > 1}, owner));
    };
    if (serving)
    {
        append("nextn.ring", std::make_unique<RecordedStage>(owner, "nextn_cuda_serving_private_ring",
            Sealed{.inputs = {}, .outputs = {ring, pending}, .weights = {},
                .contract = StageBufferContract::build().addOutput(B::DSPARK_RING, "INT32").addOutput(B::NEXTN_PENDING_RAW, "INT32"),
                .identity = {reinterpret_cast<std::uintptr_t>(serving->rings), reinterpret_cast<std::uintptr_t>(serving->seat), serving->seatCount}},
            [rings = serving->rings, seat = serving->seat, ringBytes = m.contextLayout().ringBytes(),
             ringOut = ring->gpu_data_ptr(), pendingOut = pending->gpu_data_ptr(), stageBytes = pending->size_bytes()](void *stream) {
                recordCUDANextNSeatRingCopy(rings, seat, ringBytes, ringOut, pendingOut, stageBytes, stream);
            }));
    }
    else
    {
        append("nextn.ring", std::make_unique<RecordedStage>(owner, "nextn_cuda_private_ring",
            Sealed{.inputs = {ring}, .outputs = {pending}, .weights = {},
                .contract = StageBufferContract::build().addInput(B::DSPARK_RING, "INT32").addOutput(B::NEXTN_PENDING_RAW, "INT32"), .identity = {}},
            [from = ring->gpu_data_ptr(), to = pending->gpu_data_ptr(), bytes = pending->size_bytes()](void *stream) {
                recordCUDANextNRingCopy(from, to, bytes, stream);
            }));
    }
    const auto format = m.kvFormat();
    const auto positions = [&] { return IntInput(IntBinding(*position, B::DSPARK_POSITIONS)); };
    const auto pendingRing = [&] { return IntBinding(*pending, B::NEXTN_PENDING_RAW); };
    const bool halves = owner->halves() && owner->halves()->hasDensePlanes();
    require(!halves || split.communicator, "a split drafter needs the communicator of its participants");
    static_assert(kSplitHeadBlocks == CUDANextNSplitProposalProgram::kMaxBlocks);
    ContiguousFloatingPointWeightDescriptor headWeights{};
    require(head.prepared.has_value(), "target head has no prepared matrix");
    auto *const headKernel = owner->targetStore().gemmKernel(*head.prepared);
    // Every other head format keeps the whole projection on each card.
    const bool splitHead = halves && headKernel && headKernel->exportContiguousFloatingPointWeights(headWeights) && headWeights.valid() &&
        headWeights.type == TensorType::BF16 && headWeights.n == g.vocab && headWeights.k == m.hidden() &&
        !quoteSplitHeadWorkspace(m, split.communicator->degree()).buffers.empty();
    const auto &jointBinding = owner->global(G::JointProjection);
    require(jointBinding.prepared.has_value(), "joint projection has no prepared matrix");
    ContiguousFloatingPointWeightDescriptor jointWeights{};
    auto *const jointKernel = owner->store().gemmKernel(*jointBinding.prepared);
    const bool stepEntry = halves && !embedding.packed && jointKernel && jointKernel->exportContiguousFloatingPointWeights(jointWeights) && jointWeights.valid() &&
        jointWeights.type == TensorType::BF16 && jointWeights.n == m.hidden() && jointWeights.k == 2 * m.hidden() &&
        !quoteStepEntryWorkspace(m, split.communicator->degree()).buffers.empty();
    for (int step = 0; step < proposals; ++step)
    {
        const auto prefix = "nextn.step" + std::to_string(step);
        Sealed input{.inputs = {anchor, ring}, .outputs = {words, position, stepEntry ? trunk : joint}, .weights = joinGains,
            .contract = StageBufferContract::build().addInput(B::MTP_CONDITION_TOKEN, "INT32").addInput(B::DSPARK_RING, "INT32")
                .addOutput(B::NEXTN_ROW_TOKENS, "INT32").addOutput(B::DSPARK_POSITIONS, "INT32"),
            .identity = source};
        if (!stepEntry) input.contract.addOutput(B::NEXTN_JOINT, "FP32");
        else if (step) input.contract.addInOut(B::DSPARK_TRUNK, "FP32");
        else input.contract.addOutput(B::DSPARK_TRUNK, "FP32");
        input.identity.push_back(static_cast<std::uint64_t>(step));
        if (!embedding.packed) input.weights.push_back(embedding.tensor);
        if (step)
        {
            input.inputs.insert(input.inputs.end(), {chosen, trunk});
            input.contract.addInput(B::DSPARK_PROPOSALS, "INT32");
            if (!stepEntry) input.contract.addInput(B::DSPARK_TRUNK, "FP32");
        }
        const CUDANextNStepSource row{.frontier = frontierPtr, .anchor = anchorPtr,
            .proposals = proposalsPtr, .step = step, .contextLimit = m.contextLimit(), .vocab = g.vocab};
        const auto join = joinOperands(*owner, embedding, rows, 1, false, carry, cells<const float>(*trunk), cells<float>(*joint));
        if (stepEntry)
        {
            input.identity.push_back(reinterpret_cast<std::uintptr_t>(jointWeights.data));
            append(prefix + ".entry", std::make_unique<StepEntryStage>(owner, std::move(input), *jointKernel, jointWeights.data,
                CUDANextNStepEntryBinding{.source = row, .join = join, .joint = {}, .exchange = {}, .output = cells<float>(*trunk)}, split.communicator->degree()));
        }
        else
        {
            append(prefix + ".input", std::make_unique<RecordedStage>(owner, "nextn_cuda_step_input", std::move(input),
                [row, rows, join](void *stream) {
                    recordCUDANextNStepRow(row, rows, join.hc, stream);
                    recordCUDANextNJoin(join, stream);
                }));
            project(prefix + ".joint_projection", jointBinding, owner->store(), B::NEXTN_JOINT, B::DSPARK_TRUNK, g.hc);
        }
        if (halves)
        {
            // The first grid stores the key of this row in the private ring, so the next step finds it there.
            append(prefix + ".layer", DSparkCUDADraftLayer::makeStage(owner, arena, 0, InlineSum::between(*split.communicator, split.participant)));
            for (auto &[name, stage] : DSparkCUDADraftLayer::makeCompletion(owner, arena, split, prefix)) append(name, std::move(stage));
        }
        else
        {
            append(prefix + ".qkv", DSparkCUDAQKVWave::makeStage(owner, arena, 0));
            primitive(prefix + ".attention", Ops::SparseAttention{.heads = g.heads, .format = format, .window = m.window(), .ratio = 0,
                .topK = 0, .poolRows = 0, .access = CompressedAccess::None, .scale = 1.f / std::sqrt(static_cast<float>(format.headDim)),
                .rope = m.rope(), .positions = positions(), .query = f(B::DSPARK_QUERY), .chunkKV = f(B::DSPARK_KV), .rawRing = pendingRing(),
                .pool = std::nullopt, .selected = std::nullopt, .sinks = gain(owner->stage(0, S::AttentionSinks).tensor),
                .output = f(B::DSPARK_ATTN), .splitDecodePartial = std::nullopt, .tokens = std::nullopt});
            // After its own attention the row becomes context of the next step only.
            if (step + 1 < proposals)
                primitive(prefix + ".key", Ops::RawStore{.format = format, .window = m.window(), .positions = positions(),
                    .kv = f(B::DSPARK_KV), .ring = pendingRing()});
            append(prefix + ".post", DSparkCUDADraftPost::makeStage(owner, arena, 0));
            primitive(prefix + ".head_mix", Ops::GroupedProjection{1, g.hc, g.hcWidth, DeepSeekV4NativeWeightBinding(*global(G::HCHeadFn)),
                f(B::DSPARK_TRUNK), f(B::DSPARK_HEAD_MIX)});
            primitive(prefix + ".head_norm", Ops::HCRead{.hc = g.hc, .hidden = m.hidden(), .head = true, .normEps = m.normEps(),
                .hcEps = g.hcEps, .outputEps = m.normEps(), .sinkhornIters = g.sinkhornIterations, .trunk = f(B::DSPARK_TRUNK),
                .mixes = f(B::DSPARK_HEAD_MIX), .scale = gain(global(G::HCHeadScale)), .base = gain(global(G::HCHeadBase)),
                .gain = gain(global(G::OutputNorm)), .mixed = f(B::DSPARK_HEAD_RAW), .output = f(B::DSPARK_NORMALIZED),
                .post = std::nullopt, .comb = std::nullopt});
        }
        auto *const ids = cells<std::int32_t>(*topIds);
        auto *const values = cells<float>(*topValues);
        const CUDANextNProposal proposal{.step = step, .vocab = g.vocab, .supportStride = 1, .logits = cells<const float>(*logits),
            .winner = ids, .winnerLogit = values, .partials = values + 2, .support = cells<std::int32_t>(*support),
            .proposals = proposalsPtr, .probability = cells<float>(*mass), .confidence = cells<float>(*confidence)};
        if (splitHead)
        {
            const auto normalized = roots.f(B::DSPARK_NORMALIZED);
            append(prefix + ".publish", std::make_unique<SplitProposalStage>(owner,
                Sealed{.inputs = {normalized}, .outputs = {logits, topIds, topValues, support, chosen, mass, confidence}, .weights = {}, // The prepared matrix owns the device bytes; the raw head has none.
                    .contract = StageBufferContract::build().addInput(B::DSPARK_NORMALIZED, "FP32").addOutput(B::DSPARK_LOGITS, "FP32")
                        .addOutput(B::DSPARK_TOPK_IDS, "INT32").addOutput(B::DSPARK_TOPK_VALS, "FP32").addInOut(B::DSPARK_SUPPORT, "INT32")
                        .addInOut(B::DSPARK_PROPOSALS, "INT32").addInOut(B::DSPARK_PROBABILITY, "FP32").addInOut(B::DSPARK_CONFIDENCE, "FP32"),
                    .identity = {static_cast<std::uint64_t>(step), reinterpret_cast<std::uintptr_t>(headWeights.data)}}, *headKernel,
                headWeights.data, CUDANextNSplitProposalBinding{.proposal = proposal, .hidden = cells<const float>(*normalized), .head = {}, .logits = cells<float>(*logits), .winner = ids,
                    .winnerLogit = values, .blockValues = values + 2 + proposal.partialCount(), .blockIds = ids + 2, .peer = {}},
                InlineSum::between(*split.communicator, split.participant)));
            continue;
        }
        project(prefix + ".target_lm", head, owner->targetStore(), B::DSPARK_NORMALIZED, B::DSPARK_LOGITS, 1);
        append(prefix + ".publish", std::make_unique<RecordedStage>(owner, "nextn_cuda_proposal",
            Sealed{.inputs = {logits}, .outputs = {topIds, topValues, support, chosen, mass, confidence}, .weights = {},
                .contract = StageBufferContract::build().addInput(B::DSPARK_LOGITS, "FP32").addOutput(B::DSPARK_TOPK_IDS, "INT32")
                    .addOutput(B::DSPARK_TOPK_VALS, "FP32").addInOut(B::DSPARK_SUPPORT, "INT32").addInOut(B::DSPARK_PROPOSALS, "INT32")
                    .addInOut(B::DSPARK_PROBABILITY, "FP32").addInOut(B::DSPARK_CONFIDENCE, "FP32"),
                .identity = {static_cast<std::uint64_t>(step)}},
            [proposal, ids, values, sampler, ordinal = device.ordinal](void *stream) {
                if (!sampler->enqueueArgmaxF32BatchedRowsDevice(proposal.logits, 1, proposal.vocab, ordinal, stream, values, ids,
                        values + 1, ids + 1, 1))
                    throw std::runtime_error("DeepSeek-V4 NextN proposal argmax was not recorded");
                recordCUDANextNProposal(proposal, stream);
            }));
    }
    graph.setTerminalNode(previous);
    return graph;
#else
    (void)owner; (void)target; (void)arena; (void)cache; (void)proposals; (void)split; (void)serving;
    throw std::invalid_argument("DeepSeek-V4 NextN CUDA graph needs a CUDA build");
#endif
}
} // namespace llaminar2::deepseek4
