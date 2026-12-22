/**
 * @file DeepSeekV4DSparkCUDACommittedContext.cpp
 * @brief Bind original counted CUDA FC/KV and compact draft-ring publication to admitted owners.
 *
 * FC packs the surviving tape suffix once. All KV matrices share the normalized
 * FC input and its packed A; each contraction is joined into the original
 * packed ring before its partial workspace is reused. No stage changes the
 * target's sequence frontier, and no host code observes the live extent.
 */
#include "DeepSeekV4DSparkCUDACommittedContext.h"

#include "DeepSeekV4DrafterContextLayout.h"
#include "DeepSeekV4DrafterManifest.h"
#ifdef HAVE_CUDA
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceBufferLease.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/moe/ICUDANativeArrivalCaptureStage.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "tensors/TensorKernels.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DSparkCommittedSuffix.h"
#include "kernels/cuda/gemm/CUDADSparkCommittedQ8Projection.h"
#include "memory/BufferArena.h"
#include "transfer/TransferEngine.h"
#endif
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
/** @brief Keep invalid cold geometry and identity errors separate from execution failures. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA committed context: ") + why);
}

/** @brief Canonical allocation and archive geometry for the sidecar's packed rings. */
DeepSeekV4DrafterContextLayout ringLayout(const DeepSeekV4DrafterManifest &m)
{
    return m.contextLayout();
}

#ifdef HAVE_CUDA
namespace backend = ::llaminar2::cuda;
using G = DrafterGlobalWeight;
using S = DrafterStageWeight;
using B = BufferId;
constexpr auto kQuant = GemmWorkspaceBuffers::QUANT_A;
constexpr auto kScales = GemmWorkspaceBuffers::SCALES_A_BLOCKWISE;
constexpr auto kPartials = GemmWorkspaceBuffers::CUDA_NATIVE_QUANTISED_PREFILL_CANONICAL_KPART_PARTIALS;
constexpr char kFC[] = "dspark.context.fc_rows";
constexpr char kKV[] = "dspark.context.kv_rows";

/** @brief Immutable cold geometry shared by planner and native stage. */
struct Footprint
{
    int pitch, processors;
    std::size_t quantBytes, scaleBytes, partialBytes, fcBytes, kvBytes, sites;
    std::vector<backend::DSparkCommittedQ8Geometry> contractions;

    /** @return Standard serial Q8 scratch plus disjoint transient FC/KV rows. */
    WorkspaceRequirements requirements() const
    {
        WorkspaceRequirements out;
        for (const auto &[name, extent] : {std::pair<const char *,std::size_t>{kQuant, quantBytes},
                 {kScales, scaleBytes}, {kPartials, partialBytes}, {kFC, fcBytes}, {kKV, kvBytes}})
            if (extent) out.buffers.emplace_back(name, extent);
        return out;
    }
};

/** @brief Validate original formats and calculate actual maximum simultaneously live planes. */
Footprint quote(const DeepSeekV4DrafterManifest &m, DeviceId device, int bucketRows)
{
    require(device.is_cuda() && device.is_valid() && bucketRows > 0 && bucketRows <= m.contextLimit(),
        "requires its exact original CUDA bucket and participant");
    const auto &hardware = cudaHardwareMetadata().at(device.ordinal);
    require(hardware.sm_major >= 8 && hardware.sm_count > 0, "requires the admitted tensor-core implementation");
    const auto pitch = std::min(m.window(), bucketRows), dim = m.kvFormat().headDim;
    constexpr auto max = std::numeric_limits<std::size_t>::max();
    require(m.captureWidth() > 0 && m.hidden() > 0 && dim > 0 &&
        static_cast<std::size_t>(pitch) <= max / sizeof(float) /
            static_cast<std::size_t>(std::max({m.captureWidth(), m.hidden(), dim})), "projection footprint overflow");
    const auto packed = static_cast<std::size_t>(pitch) * std::max(m.captureWidth(), m.hidden());
    Footprint f{pitch, hardware.sm_count, packed, packed / 32u * sizeof(float), 0,
        static_cast<std::size_t>(pitch) * m.hidden() * sizeof(float), static_cast<std::size_t>(pitch) * dim * sizeof(float), 3u, {}};
    const auto add = [&](const GGUFTensorInfo &source, int n, int k, bool fc) {
        require(ggufToTensorType(source.type) == TensorType::Q8_0 && source.dimensions.size() == 2 &&
            source.dimensions[0] == static_cast<std::size_t>(n) && source.dimensions[1] == static_cast<std::size_t>(k),
            "counted context needs the exact original native Q8_0 projection; no conversion is admitted");
        const auto schedule = backend::DSparkCommittedQ8Schedule::quote(n, k, pitch, hardware.sm_count);
        require(schedule.partialElements <= max / sizeof(float), "ordered plane workspace overflow");
        f.partialBytes = std::max(f.partialBytes, schedule.partialElements * sizeof(float));
        f.sites += fc ? schedule.contractionSites() : 2u; // KV contracts, then folds/norms/packs in one work node.
        f.contractions.push_back(schedule);
    };
    add(m.global(G::MainProjection).tensor, m.hidden(), m.captureWidth(), true);
    for (std::size_t layer = 0; layer < m.stages(); ++layer)
        add(m.stage(layer, S::KV).tensor, dim, m.hidden(), false);
    return f;
}

/** @brief All external roots resolve their original identities through the admitted arena. */
struct Operands
{
    TensorBase *capture, *count, *positions, *ring;
    B countId, positionsId;
    std::size_t countWord;
};

/** @brief One original immutable GEMM encoding and its bound FP32 gain. */
struct Projection
{
    ITensorGemm *engine;
    DeviceNativeQuantisedMatrixDesc matrix;
    backend::DSparkCommittedQ8Schedule schedule;
    TensorBase *gain;
};

/** @brief Deferred FC/KV graph stage; the parent owns one original sequenced frontier. */
class CountedContext final : public IComputeStage, public IWorkspaceConsumer, public ICUDANativeArrivalCaptureStage
{
public:
    /** @brief Pin matching cold quote, prepared weight encodings and original device roles. */
    CountedContext(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, Operands operands, int bucketRows)
        : IComputeStage(owner->device()), owner_(std::move(owner)), operands_(operands), bucket_(bucketRows),
          footprint_(quote(owner_->manifest(), device(), bucket_)), layout_(ringLayout(owner_->manifest())),
          projections_(resolveProjections()), storage_(device(), roots()) {}

    /** @return The serial workspace consumed by the exact arithmetic, with no second owner. */
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override { return footprint_.requirements(); }
    /** @brief A retained stage never rebinds its physical workspace across requests. */
    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        require(!stream_ || workspace_ == workspace, "attempted to rebind a retained context workspace");
        require(!workspace || workspace->device() == device(), "workspace belongs to another device");
        workspace_ = workspace;
    }
    /** @return Original workspace preparation owner. */
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
    /** @return Whether serial workspace materialization has attached. */
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    /** @return A reset changes request data, not this captured pointer image. */
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    /** @brief Seal physical storage, stream and exactly the necessary serial workspace spans. */
    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        require(ctx && ctx->deviceId() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2u &&
            workspace_ && workspace_->id() && workspace_->isAllocated(), "capture lacks its original CUDA workspace and stream");
        if (stream_) { requireSeal(stream); return true; }
        storage_.seal();
        a_ = workspace_->retainBuffer(kQuant, 0, footprint_.quantBytes);
        scales_ = workspace_->retainBuffer(kScales, 0, footprint_.scaleBytes);
        fc_ = workspace_->retainBuffer(kFC, 0, footprint_.fcBytes);
        kv_ = workspace_->retainBuffer(kKV, 0, footprint_.kvBytes);
        if (footprint_.partialBytes) partials_ = workspace_->retainBuffer(kPartials, 0, footprint_.partialBytes);
        generation_ = workspace_->id();
        stream_ = stream;
        requireSeal(stream);
        return true;
    }
    /** @brief Record original work behind the device count and publish exactly the existing ring. */
    bool execute(IDeviceContext *ctx) override
    {
        require(ctx && ctx->deviceId() == device() && isGraphCaptureActive(), "context records only inside its original bounded graph");
        const auto exec = gpuExecution();
        const auto stream = exec.nativeStream();
        requireSeal(stream);
        for (auto *root : {operands_.capture, operands_.count, operands_.positions, operands_.ring}) exec.requirePreparedInput(root);
        for (const auto &p : projections_) exec.requirePreparedInput(p.gain);
        exec.requirePreparedOutput(operands_.ring);
        const auto &m = owner_->manifest();
        const auto *count = static_cast<const std::int32_t *>(operands_.count->gpu_data_ptr()) + operands_.countWord;
        const backend::DSparkCommittedQ8Rows rows(count, bucket_, footprint_.pitch);
        const DSparkCommittedSuffixSource source{count, static_cast<const std::int32_t *>(operands_.positions->gpu_data_ptr()),
            bucket_, m.window(), m.contextLimit()};
        auto *quant = static_cast<std::int8_t *>(a_->data());
        auto *scales = static_cast<float *>(scales_->data());
        auto *projected = static_cast<float *>(fc_->data());
        auto *latent = static_cast<float *>(kv_->data());
        const auto cells = [&](int width) { return static_cast<std::size_t>(footprint_.pitch) * width; };
        const auto pack = [&](const float *values, int k) {
            backend::recordDSparkCommittedQ8Activation(rows, {values, quant, scales, cells(k), footprint_.quantBytes,
                footprint_.scaleBytes / sizeof(float), k}, device().ordinal, stream);
        };
        const auto contraction = [&](const Projection &p, float *output) {
            return backend::DSparkCommittedQ8Contraction{p.matrix, quant, scales, output,
                partials_ ? static_cast<float *>(partials_->data()) : nullptr, footprint_.quantBytes,
                footprint_.scaleBytes / sizeof(float), cells(p.matrix.n), footprint_.partialBytes / sizeof(float)};
        };
        const auto gain = [](const Projection &p) {
            return std::span<const float>{static_cast<const float *>(p.gain->gpu_data_ptr()), static_cast<std::size_t>(p.matrix.n)};
        };
        const auto &fc = projections_.front();
        pack(static_cast<const float *>(operands_.capture->gpu_data_ptr()), fc.matrix.k);
        backend::recordDSparkCommittedQ8Contraction(rows, fc.schedule, contraction(fc, projected), device().ordinal, stream);
        recordCUDADeepSeekV4DSparkCommittedFCNorm(source, gain(fc), {projected, cells(fc.matrix.n)}, m.normEps(), stream);
        pack(projected, m.hidden());
        auto *ring = static_cast<std::uint8_t *>(operands_.ring->gpu_data_ptr());
        for (std::size_t l = 0; l < m.stages(); ++l)
        {
            const auto &p = projections_[l + 1u];
            const auto tiles = backend::recordDSparkCommittedQ8Tiles(rows, p.schedule, contraction(p, latent), device().ordinal, stream);
            recordCUDADeepSeekV4DSparkCommittedSuffixKV({source, m.kvFormat(), m.rope(), m.normEps(), gain(p),
                {tiles.data, cells(p.matrix.n) * tiles.planes}, tiles.planes, {ring + l * layout_.stageBytes(), layout_.stageBytes()}}, stream);
        }
        exec.publish(operands_.ring);
        return true;
    }
    /** @return Exact count of native device-mutated work definitions. */
    std::size_t cudaLiveArrivalSites() const noexcept override { return footprint_.sites; }
    /** @return Counted empty replay requires no compute output. */
    bool allowsZeroOutput() const override { return true; }
    /** @return Padded capacity is never submitted as live FC/KV work. */
    bool supportsPaddedPrefillRealLengthContract() const override { return true; }
    /** @return Storage is bound by the exact original capture before any live work. */
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    /** @return A sealed root/workspace/stream image can record. */
    bool isGraphCapturable() const override { return stream_ != nullptr; }
    /** @return Cold prefill preflight precedes the capture that seals the stream and workspace. */
    bool supportsLazyPrefillGraphCapturePreflight() const override { return true; }
    /** @return Only this participant's CUDA timeline may record the stage. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    /** @return This is context preparation, never a frontier/public response stage. */
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    /** @return Stable native graph label. */
    std::string name() const override { return "dspark_cuda_counted_committed_context"; }
    /** @return Count, positions and tape are original inputs; untouched ring slots stay live across calls. */
    StageBufferContract bufferContract() const override
    {
        auto out = StageBufferContract::build().addInput(B::DSPARK_CONTEXT_CAPTURE, "FP32")
            .addInput(operands_.countId, "INT32").addInput(operands_.positionsId, "INT32")
            .addInOut(B::DSPARK_RING, "INT32");
        for (const auto &p : projections_) out.addWeight(p.gain);
        return out;
    }
    /** @return Declaration distinguishes original sidecar, all roots, and shape without observing live metadata. */
    std::uint64_t graphCaptureVariantSignature() const override
    {
        storage_.validateIfSealed();
        if (stream_) requireSeal(stream_);
        auto h = 1469598103934665603ULL;
        const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
        mix(reinterpret_cast<std::uintptr_t>(owner_.get()));
        mix(bucket_); mix(footprint_.pitch); mix(footprint_.sites); mix(operands_.countWord);
        mix(static_cast<std::uint64_t>(operands_.countId)); mix(static_cast<std::uint64_t>(operands_.positionsId));
        for (auto *root : roots()) mix(reinterpret_cast<std::uintptr_t>(root));
        for (const auto &p : projections_) { mix(reinterpret_cast<std::uintptr_t>(p.engine)); mix(p.schedule.partitions()); }
        return h ? h : 1;
    }
protected:
    /** @return Scratch is transient; this stage has no diagnostic allocation or readback. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }

private:
    /** @return All actual storage owners in stable physical order, including immutable gain operands. */
    std::vector<TensorBase *> roots() const
    {
        std::vector roots{operands_.capture, operands_.count, operands_.positions, operands_.ring};
        for (const auto &p : projections_) roots.push_back(p.gain);
        return roots;
    }
    /** @brief Validate loaded representation and cold quote against the original prepared pair. */
    std::vector<Projection> resolveProjections() const
    {
        const auto &m = owner_->manifest();
        std::vector<Projection> out;
        out.reserve(1u + m.stages());
        const auto add = [&](const WeightBinding &w, ITensorGemm &kernel, const WeightBinding &g, int n, int k) {
            DeviceNativeQuantisedMatrixDesc matrix{};
            require(w.tensor && w.tensor->native_type() == TensorType::Q8_0 && w.prepared && w.prepared->device == device() &&
                kernel.inspectPreparedNativeQuantisedMatrixDesc(matrix) && matrix.n == n && matrix.k == k &&
                g.tensor && g.tensor->native_type() == TensorType::FP32 && g.tensor->size_bytes() == static_cast<std::size_t>(n) * sizeof(float),
                "loaded FC/KV lost its original native weight or immutable gain");
            const auto schedule = backend::DSparkCommittedQ8Schedule::resolve(matrix, footprint_.pitch, footprint_.processors);
            require(schedule.geometry() == footprint_.contractions.at(out.size()), "loaded native schedule disagrees with cold quote");
            out.push_back({&kernel, matrix, schedule, g.tensor});
        };
        add(owner_->global(G::MainProjection), owner_->globalGemm(G::MainProjection), owner_->global(G::MainNorm), m.hidden(), m.captureWidth());
        for (std::size_t l = 0; l < m.stages(); ++l)
            add(owner_->stage(l, S::KV), owner_->stageGemm(l, S::KV), owner_->stage(l, S::KVNorm), m.kvFormat().headDim, m.hidden());
        return out;
    }
    /** @brief Refuse stale storage or workspaces before recording any CUDA definition. */
    void requireSeal(void *stream) const
    {
        require(stream_ && stream_ == stream && workspace_ && workspace_->id() == generation_, "lost its original stream/workspace generation");
        for (const auto &[name, lease] : {std::pair{kQuant, a_}, {kScales, scales_}, {kFC, fc_}, {kKV, kv_}, {kPartials, partials_}})
            if (lease) require(lease->data() == workspace_->getBuffer(name), "serial workspace address changed after capture seal");
        storage_.validate();
        for (const auto &p : projections_)
        {
            DeviceNativeQuantisedMatrixDesc current{};
            require(p.engine->inspectPreparedNativeQuantisedMatrixDesc(current) && p.schedule.matches(current),
                "original prepared matrix changed after capture seal");
        }
    }

    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const Operands operands_;
    const int bucket_;
    const Footprint footprint_;
    const DeepSeekV4DrafterContextLayout layout_;
    const std::vector<Projection> projections_;
    PreparedStorage storage_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    void *stream_ = nullptr;
    std::uint64_t generation_ = 0;
    std::shared_ptr<const WorkspaceBufferLease> a_, scales_, fc_, kv_, partials_;
};
#endif
} // namespace

GraphArenaStorageEntry DSparkCUDACommittedContext::declareRing(const DeepSeekV4DrafterManifest &m, DeviceId device)
{
    const auto bytes = ringLayout(m).ringBytes();
    require(device.is_cuda() && device.is_valid() && bytes % sizeof(std::int32_t) == 0, "invalid CUDA ring extent");
    constexpr auto id = BufferId::DSPARK_RING;
    return {id, {.name = std::string(bufferIdName(id)), .role = BufferRole::INOUT, .shape = {1u, bytes / sizeof(std::int32_t)},
        .tensor_type = BufferTensorType::INT32, .device = device}};
}

WorkspaceRequirements DSparkCUDACommittedContext::quoteWorkspace(const DeepSeekV4DrafterManifest &m, DeviceId device, int bucketRows)
{
#ifdef HAVE_CUDA
    return quote(m, device, bucketRows).requirements();
#else
    (void)m; (void)device; (void)bucketRows;
    throw std::invalid_argument("DeepSeek-V4 CUDA committed context requires the native CUDA backend");
#endif
}

std::unique_ptr<IComputeStage> DSparkCUDACommittedContext::makeStage(
    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int bucketRows)
{
    return bindStage(std::move(owner), arena, bucketRows, Source::CountedPrefill);
}

std::unique_ptr<IComputeStage> DSparkCUDACommittedContext::makeAcceptedStage(
    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int maxRows)
{
    return bindStage(std::move(owner), arena, maxRows, Source::AcceptedVerifier);
}

std::unique_ptr<IComputeStage> DSparkCUDACommittedContext::bindStage(
    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int bucketRows, Source source)
{
#ifdef HAVE_CUDA
    require(owner && arena.isAllocated(), "context requires its materialized paired arena and sidecar");
    const auto device = owner->device();
    const auto &m = owner->manifest();
    const auto root = [&](B id, TensorType type, std::size_t bytes) {
        auto *t = dynamic_cast<TensorBase *>(arena.getTensor(id));
        const char *problem = !t ? "is not registered" : t->native_type() != type ? "has another element type"
            : t->transferStorageOwner() != t || t->is_view() ? "borrows its storage" : !t->gpu_data_ptr() ? "has no device storage"
            : t->current_device() != device ? "is not current on this device" : t->size_bytes() < bytes ? "is too small" : nullptr;
        if (problem) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA committed context: ") + bufferIdName(id) + " " + problem);
        return t;
    };
    const auto ring = declareRing(m, device);
    require(bucketRows > 0 && bucketRows <= m.contextLimit(), "invalid counted bucket");
    const bool verifier = source == Source::AcceptedVerifier;
    require(!verifier || bucketRows <= m.window(), "accepted verifier tape must retain every offered row");
    const auto count = verifier ? B::DSPARK_VERIFY_ACCEPTED_COUNTS : B::PREFILL_CHUNK_GEOMETRY;
    const auto positions = verifier ? B::MTP_VERIFIER_POSITION_IDS : B::PREFILL_CHUNK_POSITION_IDS;
    Operands operands{
        root(B::DSPARK_CONTEXT_CAPTURE, TensorType::FP32, static_cast<std::size_t>(m.window()) * m.captureWidth() * sizeof(float)),
        root(count, TensorType::INT32, 2u * sizeof(std::int32_t)),
        root(positions, TensorType::INT32, static_cast<std::size_t>(bucketRows) * sizeof(std::int32_t)),
        root(B::DSPARK_RING, TensorType::INT32, ring.descriptor.sizeBytes()),
        count, positions, verifier ? 1u : 0u};
    require(operands.count != operands.positions && operands.count->size_bytes() == 2u * sizeof(std::int32_t) &&
        operands.capture->shape() == std::vector<std::size_t>{static_cast<std::size_t>(m.window()), static_cast<std::size_t>(m.captureWidth())} &&
        operands.ring->shape() == ring.descriptor.shape && operands.ring != operands.positions, "inconsistent suffix/ring root geometry");
    const auto native = owner->target_->nativeContextPreparation();
    require(native && arena.usesPhysicalMemoryAuthority(*native->memory()), "paired tape/ring must share the original arena PMA");
    for (auto *t : {operands.capture, operands.ring}) TransferEngine::instance().requireGPUActivationRoot(*t, *native->memory(), device);
    return std::make_unique<CountedContext>(std::move(owner), operands, bucketRows);
#else
    (void)owner; (void)arena; (void)bucketRows; (void)source;
    throw std::invalid_argument("DeepSeek-V4 CUDA committed context requires the native CUDA backend");
#endif
}
} // namespace llaminar2::deepseek4
