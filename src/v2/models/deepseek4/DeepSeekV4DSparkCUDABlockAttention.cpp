/**
 * @file DeepSeekV4DSparkCUDABlockAttention.cpp
 * @brief Connect original packed-context storage and one native draft attention invocation.
 */
#include "DeepSeekV4DSparkCUDABlockAttention.h"
#include "DeepSeekV4BufferId.h"

#include "DeepSeekV4DSparkCUDADraftIngress.h"
#include "DeepSeekV4DSparkCUDACommittedContext.h"
#include "DeepSeekV4DrafterManifest.h"
#include "DeepSeekV4PreparedDrafter.h"
#include "execution/compute_stages/IComputeStage.h"
#include "kernels/common/ServingStepRules.h"
#ifdef HAVE_CUDA
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "kernels/deepseek4/DeepSeekV4PagedEntries.h"
#include "memory/BufferArena.h"
#include "transfer/TransferEngine.h"
#endif
#include <algorithm>
#include <bit>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;

/** @brief Report a cold operand or recording identity violation. */
void verify(bool ok, const char *why)
{
    if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA draft block attention: ") + why);
}

#ifdef HAVE_CUDA
/** @brief Own the exact physical operands borrowed by one retained draft attention definition. */
class DraftBlockAttention final : public IComputeStage
{
public:
    /** @brief Pin the prepared sidecar and the admitted roots before any CUDA recording. */
    DraftBlockAttention(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, std::size_t layer,
        std::shared_ptr<TensorBase> query, std::shared_ptr<TensorBase> kv, std::shared_ptr<TensorBase> output,
        std::shared_ptr<TensorBase> positions, std::shared_ptr<TensorBase> ring, std::optional<PreAttentionSeats> seats, int requests)
        : IComputeStage(owner->device()), owner_(std::move(owner)), query_(std::move(query)), kv_(std::move(kv)),
          output_(std::move(output)), positions_(std::move(positions)), ring_(std::move(ring)), seats_(seats),
          requests_(requests),
          sink_(*owner_->stage(layer, DrafterStageWeight::AttentionSinks).tensor),
          ringOffset_(layer * owner_->manifest().contextLayout().stageBytes()),
          scale_(1.f / std::sqrt(static_cast<float>(owner_->manifest().kvFormat().headDim))),
          storage_(device(), roots())
    {
        verify(sink_.native_type() == TensorType::FP32 && sink_.size_bytes() ==
            static_cast<std::size_t>(owner_->manifest().block().heads) * sizeof(float), "expected the original FP32 sink row");
    }

    /** @brief Authenticate capture ownership without moving data or observing request state. */
    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        verify(ctx && ctx->deviceId() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2u &&
            !isGraphCaptureActive() && (!stream_ || stream_ == stream), "capture lost its original stream or participant");
        storage_.seal();
        stream_ = stream;
        return true;
    }

    /** @brief Record one tensor-core launch; no CPU decode scratch or new context copy. */
    bool execute(IDeviceContext *ctx) override
    {
        verify(ctx && ctx->deviceId() == device() && stream_ && isGraphCaptureActive(), "attention must record in its retained program");
        const auto ex = gpuExecution();
        verify(ex.nativeStream() == stream_, "attention lost its exact recording stream");
        storage_.validate();
        for (auto *t : {query_.get(), kv_.get(), positions_.get(), &sink_}) ex.requirePreparedInput(t);
        if (ring_) ex.requirePreparedInput(ring_.get());
        ex.requirePreparedOutput(output_.get());
        // Positions originate in the single ingress node. Row zero supplies
        // the committed frontier; the kernel visits only its live ring slots.
        const auto &m = owner_->manifest();
        runCUDADeepSeekV4DSparkBlockAttention({.blockRows = m.blockSize(), .heads = m.block().heads, .format = m.kvFormat(),
            .window = m.window(), .scale = scale_, .rope = m.rope(),
            .positions = static_cast<const std::int32_t *>(positions_->gpu_data_ptr()),
            .query = static_cast<const float *>(query_->gpu_data_ptr()), .blockKV = static_cast<const float *>(kv_->gpu_data_ptr()),
            .ring = seats_ ? seats_->ring : static_cast<const std::uint8_t *>(ring_->gpu_data_ptr()) + ringOffset_,
            .sinks = static_cast<const float *>(sink_.gpu_data_ptr()), .output = static_cast<float *>(output_->gpu_data_ptr()),
            .seat = seats_ ? seats_->seat : nullptr, .requests = requests_}, stream_);
        return true;
    }
    /** @return This leaf never executes on a different backend. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    /** @return Model-owned native attention stage classification. */
    ComputeStageType type() const override { return ComputeStageType::MODEL_ATTENTION; }
    /** @return Specific DeepSeek-V4 sparse attention stage label. */
    const char *stageTypeName() const override { return "DEEPSEEK_V4_SPARSE_ATTENTION"; }
    /** @return Distinct noncausal draft attention graph label. */
    std::string name() const override { return "dspark_cuda_block_attention"; }
    /** @return Only cold setup resolves its physical operands. */
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    /** @return A complete original arena and sink can be sealed by the recorder. */
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    /** @return The native stream and address seal have been installed. */
    bool isGraphCapturable() const override { return stream_ != nullptr; }
    /** @return Positions, projected rows and committed context all precede the disjoint result. */
    StageBufferContract bufferContract() const override
    {
        auto out = StageBufferContract::build().addInput(deepseek4::DSPARK_QUERY, "FP32").addInput(deepseek4::DSPARK_KV, "FP32")
            .addInput(deepseek4::DSPARK_POSITIONS, "INT32").addWeight(&sink_).addOutput(deepseek4::DSPARK_ATTN, "FP32");
        if (!seats_) out.addInput(deepseek4::DSPARK_RING, "INT32"); // The rings of the seats belong to the serving session.
        return out;
    }
    /** @return Capture identity of the prepared manifest, precise layer interval and original physical roots. */
    std::uint64_t graphCaptureVariantSignature() const override
    {
        storage_.validateIfSealed();
        std::uint64_t h = 1469598103934665603ULL;
        const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
        mix(reinterpret_cast<std::uintptr_t>(owner_.get()));
        mix(ringOffset_);
        mix(static_cast<std::uint64_t>(requests_));
        if (seats_) seats_->identify(mix);
        mix(std::bit_cast<std::uint32_t>(scale_));
        for (const auto *t : roots())
        {
            mix(reinterpret_cast<std::uintptr_t>(t));
            mix(reinterpret_cast<std::uintptr_t>(t->gpu_data_ptr()));
        }
        return h ? h : 1;
    }

protected:
    /** @return No diagnostic allocation or live tensor readback. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }

private:
    /** @return Stable storage declarations including the raw immutable sink. */
    std::vector<TensorBase *> roots() const
    {
        std::vector<TensorBase *> all{query_.get(), kv_.get(), output_.get(), positions_.get(), &sink_};
        if (ring_) all.push_back(ring_.get());
        return all;
    }

    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const std::shared_ptr<TensorBase> query_, kv_, output_, positions_, ring_; ///< The ring is absent with seats.
    const std::optional<PreAttentionSeats> seats_;
    const int requests_;
    TensorBase &sink_;
    const std::size_t ringOffset_;
    const float scale_;
    PreparedStorage storage_;
    void *stream_ = nullptr;
};
#endif
} // namespace

std::array<GraphArenaStorageEntry, 3> DSparkCUDABlockAttention::declareActivations(const DeepSeekV4DrafterManifest &m, DeviceId device, int maxRequests, int shardDivisor)
{
    verify(device.is_cuda() && device.is_valid() && maxRequests > 0 && shardDivisor > 0, "activation declaration requires an admitted CUDA participant");
    const auto rows = static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(maxRequests);
    const auto root = [&](B id, int width) -> GraphArenaStorageEntry {
        return {id, {.name = std::string(deepseek4::bufferIdName(id)), .role = BufferRole::SCRATCH,
            .shape = {rows, static_cast<std::size_t>(width)}, .tensor_type = BufferTensorType::FP32, .device = device}};
    };
    const int queryCols = m.block().queryWidth / shardDivisor;
    return {root(deepseek4::DSPARK_QUERY, queryCols), root(deepseek4::DSPARK_KV, m.kvFormat().headDim),
        root(deepseek4::DSPARK_ATTN, queryCols)};
}

std::unique_ptr<IComputeStage> DSparkCUDABlockAttention::makeStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    BufferArena &arena, std::size_t layer, const PreAttentionSeats *seats, int requests)
{
#ifdef HAVE_CUDA
    verify(owner && owner->device().is_cuda() && arena.isAllocated() && layer < owner->manifest().stages() &&
        requests > 0 && requests <= std::max(1, static_cast<int>(serving_step::kMaxBodyRows / static_cast<std::uint32_t>(owner->manifest().blockSize()))),
        "expected the admitted sidecar, arena, request count and manifested stage ordinal");
    verify(!seats || (seats->seat && seats->ring), "a serving seat needs its seat word and ring");
    const auto device = owner->device();
    const auto &m = owner->manifest();
    const auto native = owner->target_->nativeContextPreparation();
    verify(native && arena.usesPhysicalMemoryAuthority(*native->memory()), "arena is not owned by the original pair's PMA");
    const auto &sinks = owner->stage(layer, DrafterStageWeight::AttentionSinks);
    verify(sinks.tensor && sinks.immutable && sinks.tensor->current_device() == device && sinks.tensor->gpu_data_ptr(),
        "expected the declared immutable resident sink of this draft layer");
    std::vector<const void *> addresses{sinks.tensor->gpu_data_ptr()};
    const auto root = [&](const GraphArenaStorageEntry &entry) {
        auto t = arena.getSharedTensor(entry.id);
        const auto &d = entry.descriptor;
        const bool shapeOk = t && !t->is_view() && t->transferStorageOwner() == t.get() &&
            t->shape().size() == d.shape.size() && t->shape()[0] >= d.shape[0] && t->shape()[1] == d.shape[1] &&
            t->size_bytes() >= d.sizeBytes() &&
            t->native_type() == (d.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32);
        verify(shapeOk, "lost an exact canonical activation or ring root");
        TransferEngine::instance().requireGPUActivationRoot(*t, *native->memory(), device);
        verify(std::find(addresses.begin(), addresses.end(), t->gpu_data_ptr()) == addresses.end(), "attention operands alias");
        addresses.push_back(t->gpu_data_ptr());
        return t;
    };
    const auto operands = declareActivations(m, device, requests);
    const auto positions = DSparkCUDADraftIngress::declareOutputs(m, device, requests).front();
    auto q = root(operands[0]), kv = root(operands[1]), out = root(operands[2]);
    auto pos = root(positions);
    std::shared_ptr<TensorBase> ring;
    verify(seats != nullptr, "DeepSeek-V4 draft block attention requires paged per-seat rings");
    return std::make_unique<DraftBlockAttention>(std::move(owner), layer, std::move(q), std::move(kv), std::move(out),
        std::move(pos), std::move(ring), std::optional(*seats), requests);
#else
    (void)owner; (void)arena; (void)layer; (void)seats; (void)requests;
    throw std::invalid_argument("DeepSeek-V4 draft block attention requires the native CUDA backend");
#endif
}
} // namespace llaminar2::deepseek4
