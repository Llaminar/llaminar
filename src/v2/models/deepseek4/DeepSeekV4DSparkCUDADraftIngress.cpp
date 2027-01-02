/**
 * @file DeepSeekV4DSparkCUDADraftIngress.cpp
 * @brief Bind original prepared target vocabulary and controller operands to native CUDA block ingress.
 *
 * Preparation authenticates one immutable CUDA image. Replay reads only the
 * current anchor and cache position from their existing device owners. Output
 * roots and the source representation cannot be exchanged after recording.
 */
#include "DeepSeekV4DSparkCUDADraftIngress.h"
#include "DeepSeekV4BufferId.h"

#include "DeepSeekV4DrafterManifest.h"
#include "DeepSeekV4PreparedDrafter.h"
#include "execution/compute_stages/IComputeStage.h"
#ifdef HAVE_CUDA
#include "DeepSeekV4AuxiliaryState.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "kernels/IKVCache.h"
#include "kernels/common/PreparedEmbeddingWeights.h"
#include "kernels/cuda/ops/CUDADSparkDraftInput.h"
#include "memory/BufferArena.h"
#include "transfer/TransferEngine.h"
#endif
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;

/** @brief Keep invalid cold ownership separate from runtime kernel failures. */
void verify(bool accepted, const char *reason)
{
    if (!accepted) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA draft ingress: ") + reason);
}

#ifdef HAVE_CUDA
/** @brief The four graph outputs and one scalar condition root own their physical claims. */
using Roots = std::array<std::shared_ptr<TensorBase>, 5>;

/** @brief Borrow an embedding through exactly its original prepared or floating representation. */
struct TargetEmbedding
{
    std::shared_ptr<TensorBase> tensor;
    std::shared_ptr<PreparedWeightStore> store;
    std::optional<PreparedWeightRef> ref;
};

/** @brief Resolve representation by original tensor type, never by availability of a substitute. */
TargetEmbedding resolveEmbedding(const DeepSeekV4DrafterManifest &m, DeviceId device,
    const FrozenModelWeightSet &frozen, std::shared_ptr<PreparedWeightStore> store)
{
    frozen.validateForGraph();
    const auto &source = m.global(DrafterGlobalWeight::TargetEmbedding).tensor;
    const auto *binding = frozen.optionalLayerForDevice(-1, source.name, device);
    verify(store && (frozen.physicalMemoryOwner() == PhysicalMemoryOwner::PrimaryModelWeights ||
            frozen.physicalMemoryOwner() == PhysicalMemoryOwner::AdditionalModelWeights) &&
        frozen.strategy().model_id == store->modelId() && binding && binding->tensor && binding->tensor_owner &&
        binding->tensor_owner.get() == binding->tensor && binding->identity.model_id == store->modelId() && binding->immutable &&
        binding->identity.role == WeightRole::Embedding && binding->tensor->shape() == source.dimensions &&
        binding->tensor->native_type() == ggufToTensorType(source.type), "expected the original frozen target embedding");
    std::optional<PreparedWeightRef> ref;
    if (source.isQuantized())
    {
        ref = store->preparedRefForBinding(binding->binding_id, device, PreparedWeightKind::PreparedEmbedding);
        verify(ref.has_value(), "original packed source lacks its prepared vocabulary handle");
    }
    else
    {
        const auto format = binding->tensor->native_type();
        verify(format == TensorType::FP32 || format == TensorType::FP16 || format == TensorType::BF16,
            "original floating vocabulary has no native input representation");
    }
    return {binding->tensor_owner, std::move(store), ref};
}

/** @brief First participant-local stage of the retained native proposal graph. */
class DraftIngress final : public IComputeStage
{
public:
    /** @brief Pin all owners while executable definitions borrow their raw native addresses. */
    DraftIngress(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, TargetEmbedding source,
        Roots roots, const IKVCache *cache, std::optional<DSparkCUDADraftIngress::ServingSource> serving)
        : IComputeStage(owner->device()), owner_(std::move(owner)), source_(std::move(source)),
          roots_(std::move(roots)), cache_(cache), serving_(serving), storage_(device(), rootAddresses()), bound_(image()) {}

    /** @brief Validate the sealed physical image before native recording; no transfers take place here. */
    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        verify(ctx && ctx->deviceId() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2u &&
            !isGraphCaptureActive() && (!stream_ || stream_ == stream), "capture lost its original CUDA stream or worker");
        storage_.seal();
        validateImage();
        stream_ = stream;
        return true;
    }
    /** @brief Submit the existing one-kernel publication inside its parent or retained child. */
    bool execute(IDeviceContext *ctx) override
    {
        verify(ctx && ctx->deviceId() == device() && stream_ && isGraphCaptureActive(), "draft ingress needs retained native recording");
        const auto exec = gpuExecution();
        verify(exec.nativeStream() == stream_, "draft ingress lost its exact recording stream");
        validateImage();
        if (roots_.back()) exec.requirePreparedInput(roots_.back().get());
        if (!source_.ref) exec.requirePreparedInput(source_.tensor.get());
        for (auto i = 0u; i < roots_.size() - 1; ++i) exec.requirePreparedOutput(roots_[i].get());
        runCUDADSparkDraftInput(bound_, stream_);
        return true;
    }
    /** @return Only this participant's native backend can record the bound ingress. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    /** @return Exact original MTP preparation family. */
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    /** @return Stable native graph label for the joined four-output publication. */
    std::string name() const override { return "dspark_cuda_native_embedding_trunk"; }
    /** @return Preparation is cold; replay never visits this host stage. */
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    /** @return The capture authority can prepare the already-admitted address image. */
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    /** @return Whether the origin stream and physical address image are sealed. */
    bool isGraphCapturable() const override { return stream_ != nullptr; }
    /** @return Anchor and exact embedding source precede positions, IDs, embeddings and trunk. */
    StageBufferContract bufferContract() const override
    {
        auto out = StageBufferContract::build();
        if (!serving_) out.addInput(B::MTP_CONDITION_TOKEN, "INT32");
        out.addOutput(deepseek4::DSPARK_POSITIONS, "INT32").addOutput(deepseek4::DSPARK_BLOCK_IDS, "INT32")
            .addOutput(deepseek4::DSPARK_EMBEDDING, "FP32").addOutput(deepseek4::DSPARK_TRUNK, "FP32");
        if (source_.ref) out.addPreparedWeight(source_.tensor.get(), source_.store.get(), *source_.ref);
        else out.addWeight(source_.tensor.get());
        return out;
    }
    /** @return Complete immutable data/source identity; dynamic request words are not observed. */
    std::uint64_t graphCaptureVariantSignature() const override
    {
        storage_.validateIfSealed();
        validateImage();
        std::uint64_t v = 1469598103934665603ULL;
        const auto mix = [&](std::uint64_t word) { v = (v ^ word) * 1099511628211ULL; };
        const auto ptr = [&](const void *p) { mix(reinterpret_cast<std::uintptr_t>(p)); };
        const auto &b = bound_.inputs;
        const auto &t = bound_.tables;
        ptr(owner_.get()); ptr(cache_); ptr(source_.tensor.get()); ptr(source_.store.get());
        ptr(b.committedFrontier); ptr(b.anchor); ptr(bound_.embeddingSource);
        ptr(b.positions); ptr(b.tokens); ptr(bound_.embedding); ptr(bound_.trunk);
        ptr(t.iq3s); ptr(t.iq3xxs); ptr(t.iq2s); ptr(t.iq2xs); ptr(t.iq2xxs); ptr(t.iq1s);
        mix(device().ordinal); mix(b.blockRows); mix(b.requests); mix(b.contextLimit); mix(b.vocab); mix(b.noiseToken);
        mix(bound_.hidden); mix(bound_.hc); mix(static_cast<std::uint64_t>(bound_.sourceType));
        mix(bound_.packedLayout.row_stride_bytes); mix(bound_.packedLayout.byte_size);
        if (source_.ref) mix(source_.ref->binding_id);
        return v ? v : 1;
    }

protected:
    /** @return No diagnostic allocation or live control readback is needed to describe this stage. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }

private:
    /** @return Addresses of the arena roots and the original directly borrowed floating table, when applicable. */
    std::vector<TensorBase *> rootAddresses() const
    {
        std::vector<TensorBase *> roots;
        for (const auto &t : roots_) if (t) roots.push_back(t.get());
        if (!source_.ref) roots.push_back(source_.tensor.get());
        return roots;
    }
    /** @brief Resolve the exact native embedding encoding and original device-control pointers. */
    CUDADSparkDraftInput image() const
    {
        const auto &m = owner_->manifest();
        const auto type = source_.tensor->native_type();
        CUDADSparkDraftInput args{.inputs = {.blockRows = m.blockSize(), .requests = serving_ ? serving_->requests : 1, .contextLimit = m.contextLimit(),
                .vocab = m.block().vocab, .noiseToken = m.noiseToken(),
                .committedFrontier = serving_ ? serving_->frontier : cache_->deviceSequenceCachedTokenCountPtr(),
                .anchor = serving_ ? serving_->anchor : static_cast<const std::int32_t *>(roots_[4]->gpu_data_ptr()),
                .positions = static_cast<std::int32_t *>(roots_[0]->gpu_data_ptr()),
                .tokens = static_cast<std::int32_t *>(roots_[1]->gpu_data_ptr())},
            .hidden = m.hidden(), .hc = m.block().hc, .sourceType = type,
            .embedding = static_cast<float *>(roots_[2]->gpu_data_ptr()), .trunk = static_cast<float *>(roots_[3]->gpu_data_ptr())};
        verify(args.inputs.committedFrontier && args.inputs.committedFrontier != args.inputs.anchor,
            "expected the original cache frontier distinct from the controller anchor");
        if (source_.ref)
        {
            const auto *h = source_.store->embeddingHandle(*source_.ref);
            verify(h && h->tensor == source_.tensor.get() && h->device_id == device() && h->weights,
                "expected the original target's prepared vocabulary handle");
            const auto &w = *h->weights;
            const auto vocab = static_cast<std::size_t>(m.block().vocab);
            verify(w.device_id == device() && w.device_data && w.vocab_offset == 0 && w.vocab_size == vocab &&
                w.total_vocab == vocab && w.d_model == m.hidden() && w.layout == NativeEmbeddingLayout::forSource(type, vocab, m.hidden()),
                "draft ingress needs the original whole native vocabulary and source layout");
            args.embeddingSource = w.device_data;
            args.packedLayout = w.layout;
            args.tables = w.iq_tables;
        }
        else
        {
            verify(source_.tensor->current_device() == device() && source_.tensor->gpu_data_ptr(),
                "floating vocabulary is not already resident in the original CUDA context");
            args.embeddingSource = source_.tensor->gpu_data_ptr();
        }
        return args;
    }
    /** @brief Detect source, control, or output replacement before another definition can be recorded. */
    void validateImage() const
    {
        if (storage_.isSealed()) storage_.validate();
        const auto current = image();
        const auto &a = current.tables, &b = bound_.tables;
        verify(current.embeddingSource == bound_.embeddingSource && current.sourceType == bound_.sourceType &&
            current.packedLayout == bound_.packedLayout && a.iq3s == b.iq3s && a.iq3xxs == b.iq3xxs &&
            a.iq2s == b.iq2s && a.iq2xs == b.iq2xs && a.iq2xxs == b.iq2xxs && a.iq1s == b.iq1s &&
            current.inputs.committedFrontier == bound_.inputs.committedFrontier && current.inputs.anchor == bound_.inputs.anchor &&
            current.inputs.positions == bound_.inputs.positions && current.inputs.tokens == bound_.inputs.tokens &&
            current.embedding == bound_.embedding && current.trunk == bound_.trunk, "recorded source or device root changed");
    }

    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const TargetEmbedding source_;
    const Roots roots_;
    const IKVCache *const cache_;
    const std::optional<DSparkCUDADraftIngress::ServingSource> serving_;
    PreparedStorage storage_;
    const CUDADSparkDraftInput bound_;
    void *stream_ = nullptr;
};
#endif
} // namespace

std::array<GraphArenaStorageEntry, 4> DSparkCUDADraftIngress::declareOutputs(const DeepSeekV4DrafterManifest &m, DeviceId device, int maxRequests)
{
    verify(device.is_cuda() && device.is_valid() && maxRequests > 0, "output roots require an admitted CUDA participant");
    const auto rows = static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(maxRequests);
    const auto root = [&](B id, std::size_t cols, BufferTensorType type) -> GraphArenaStorageEntry {
        return {id, {.name = std::string(deepseek4::bufferIdName(id)), .role = BufferRole::OUTPUT, .shape = {rows, cols},
            .tensor_type = type, .device = device}};
    };
    return {root(deepseek4::DSPARK_POSITIONS, 1, BufferTensorType::INT32), root(deepseek4::DSPARK_BLOCK_IDS, 1, BufferTensorType::INT32),
        root(deepseek4::DSPARK_EMBEDDING, m.hidden(), BufferTensorType::FP32), root(deepseek4::DSPARK_TRUNK, m.block().hcWidth, BufferTensorType::FP32)};
}

std::unique_ptr<IComputeStage> DSparkCUDADraftIngress::makeStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache &cache)
{
#ifdef HAVE_CUDA
    verify(owner && owner->device().is_cuda() && arena.isAllocated(), "expected the original admitted CUDA pair and arena");
    const auto device = owner->device();
    const auto native = owner->target_->nativeContextPreparation();
    const auto *banks = dynamic_cast<const DeepSeekV4AuxiliaryState *>(cache.auxiliaryState());
    verify(native && arena.usesPhysicalMemoryAuthority(*native->memory()) && banks && banks->device() == device &&
        cache.first_layer_index() == 0 && cache.deviceSequenceCachedTokenCountPtr(), "expected original target cache and arena authority");
    Roots roots;
    const auto declared = declareOutputs(owner->manifest(), device);
    for (std::size_t i = 0; i < roots.size(); ++i)
    {
        const auto id = i == declared.size() ? B::MTP_CONDITION_TOKEN : declared[i].id;
        auto t = arena.getSharedTensor(id);
        verify(t && t->transferStorageOwner() == t.get() && !t->is_view(), "expected one stable canonical root per output or anchor");
        if (i == declared.size())
            verify(t->native_type() == TensorType::INT32 && t->size_bytes() == sizeof(std::int32_t), "expected exactly one device anchor word");
        else
        {
            const auto &d = declared[i].descriptor;
            verify(t->shape() == d.shape && t->size_bytes() == d.sizeBytes() && t->native_type() ==
                (d.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32), "original draft output geometry changed");
        }
        TransferEngine::instance().requireGPUActivationRoot(*t, *native->memory(), device);
        for (std::size_t j = 0; j < i; ++j)
            verify(roots[j]->gpu_data_ptr() != t->gpu_data_ptr(), "aliased draft publication");
        roots[i] = std::move(t);
    }
    return std::make_unique<DraftIngress>(owner, resolveEmbedding(owner->manifest(), device, target, owner->target_store_),
        std::move(roots), &cache, std::nullopt);
#else
    (void)owner; (void)target; (void)arena; (void)cache;
    throw std::invalid_argument("DeepSeek-V4 draft ingress requires the native CUDA backend");
#endif
}

std::unique_ptr<IComputeStage> DSparkCUDADraftIngress::makeServingStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, ServingSource source)
{
#ifdef HAVE_CUDA
    verify(owner && owner->device().is_cuda() && arena.isAllocated() && source.frontier && source.anchor && source.frontier != source.anchor && source.requests > 0,
        "expected the original admitted CUDA pair, arena and serving window controls");
    const auto device = owner->device();
    const auto native = owner->target_->nativeContextPreparation();
    verify(native && arena.usesPhysicalMemoryAuthority(*native->memory()), "expected original target arena authority");
    Roots roots;
    const auto declared = declareOutputs(owner->manifest(), device, source.requests);
    for (std::size_t i = 0; i < declared.size(); ++i)
    {
        auto t = arena.getSharedTensor(declared[i].id);
        verify(t && t->transferStorageOwner() == t.get() && !t->is_view(), "expected one stable canonical root per output");
        const auto &d = declared[i].descriptor;
        verify(t->shape().size() == d.shape.size() && t->shape()[0] >= d.shape[0] && t->shape()[1] == d.shape[1] &&
            t->size_bytes() >= d.sizeBytes() && t->native_type() ==
            (d.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32), "original draft output geometry changed");
        TransferEngine::instance().requireGPUActivationRoot(*t, *native->memory(), device);
        for (std::size_t j = 0; j < i; ++j)
            verify(roots[j]->gpu_data_ptr() != t->gpu_data_ptr(), "aliased draft publication");
        roots[i] = std::move(t);
    }
    return std::make_unique<DraftIngress>(owner, resolveEmbedding(owner->manifest(), device, target, owner->target_store_),
        std::move(roots), nullptr, source);
#else
    (void)owner; (void)target; (void)arena; (void)source;
    throw std::invalid_argument("DeepSeek-V4 draft ingress requires the native CUDA backend");
#endif
}
} // namespace llaminar2::deepseek4
