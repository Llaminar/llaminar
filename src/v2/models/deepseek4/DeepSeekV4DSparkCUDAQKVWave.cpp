/**
 * @file DeepSeekV4DSparkCUDAQKVWave.cpp
 * @brief Bind original immutable draft matrices and serial PMA operands to the resident CUDA Q/KV program.
 */
#include "DeepSeekV4DSparkCUDAQKVWave.h"
#include "DeepSeekV4BufferId.h"

#include "DeepSeekV4DSparkCUDABlockAttention.h"
#include "DeepSeekV4DSparkCUDADraftIngress.h"
#include "DeepSeekV4DrafterManifest.h"
#include "DeepSeekV4PreparedDrafter.h"
#include "execution/compute_stages/IComputeStage.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/common/ServingStepRules.h"
#ifdef HAVE_CUDA
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceBufferLease.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngress.h"
#include "memory/BufferArena.h"
#include "tensors/TensorKernels.h"
#include "transfer/TransferEngine.h"
#endif
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using S = DrafterStageWeight;
constexpr auto kCodes = GemmWorkspaceBuffers::QUANT_A;
constexpr auto kScales = GemmWorkspaceBuffers::SCALES_A_BLOCKWISE;

/** @brief Report a cold source, geometry or address mismatch without substituting a path. */
void verify(bool ok, const char *why)
{
    if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA draft Q/KV: ") + why);
}

/** @brief Resolve reusable workspace from model-owned formats, independently of physical addresses. */
std::size_t packCells(const DeepSeekV4DrafterManifest &m, std::size_t layer, int requests = 1)
{
    verify(requests > 0 && requests <= std::max(1, static_cast<int>(serving_step::kMaxBodyRows / static_cast<std::uint32_t>(m.blockSize()))),
        "invalid draft Q/KV request count");
    int maxWidth = 0;
    for (const auto &[role, width] : {std::pair{S::QueryA, m.hidden()}, {S::KV, m.hidden()}, {S::QueryB, m.block().queryRank}})
    {
        const auto format = ggufToTensorType(m.stage(layer, role).tensor.type);
        if (format == TensorType::Q8_0)
        {
            verify(width > 0 && width % 32 == 0, "original Q8_0 source requires K32 activation blocks");
            maxWidth = std::max(maxWidth, width);
        }
        else verify(format == TensorType::FP32 || format == TensorType::BF16, "unsupported original draft matrix format");
    }
    const int rows = m.blockSize() * requests;
    verify(!maxWidth || rows <= std::numeric_limits<int>::max() / maxWidth,
        "K32 bank exceeds native indexing");
    return static_cast<std::size_t>(rows) * maxWidth;
}

#ifdef HAVE_CUDA
using Root = std::shared_ptr<TensorBase>;

/** @brief Named physical outputs of the fixed program and the two existing ingress roots. */
struct Activations
{
    Root trunk, positions, mixes, post, comb, normalized, queryRank, query, kv;
};

/** @brief Original attention ingress weights; projection handles remain owned by the sidecar. */
struct Weights
{
    TensorBase &mix, &scale, &base, &norm, &queryNorm, &kvNorm;
};

/** @brief Borrow the original native encoding without selecting another quantization or doing a copy. */
cuda::DecodeProjectionOutput project(const DeepSeekV4PreparedDrafter &draft, std::size_t layer, S role,
    float *output, int n, int k)
{
    const auto &w = draft.stage(layer, role);
    auto &engine = draft.stageGemm(layer, role);
    verify(w.tensor && w.immutable && w.prepared && w.prepared->device == draft.device(), "missing original prepared projection");
    const auto format = w.tensor->native_type();
    if (format == TensorType::Q8_0)
    {
        DeviceNativeQuantisedMatrixDesc d{};
        verify(engine.inspectPreparedNativeQuantisedMatrixDesc(d) && d.valid() && d.n == n && d.k == k &&
            d.codebook_id == 19u && d.arithmeticPolicyCodebookId() == 19u, "original Q8_0 prepared matrix changed codebook or geometry");
        return {::llaminar2::cuda::NativeDecodeProjection{d}, output, n};
    }
    ContiguousFloatingPointWeightDescriptor d{};
    verify(engine.exportContiguousFloatingPointWeights(d) && d.valid() && d.type == format && d.n == n && d.k == k,
        "original floating prepared matrix changed representation or geometry");
    using F = ::llaminar2::cuda::FloatingDecodeProjection;
    return {F{format == TensorType::FP32 ? F::Encoding::FP32 : F::Encoding::BF16, d.data, d.n, d.k}, output, n};
}

/** @brief Immutable execution owner for one original fixed draft Q/KV wave. */
class DraftQKVWave final : public IComputeStage, public IWorkspaceConsumer
{
public:
    /** @brief Pin the prepared sidecar and the exact physical activation roots. */
    DraftQKVWave(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, std::size_t layer, Activations a, Weights w, int requests)
        : IComputeStage(owner->device()), owner_(std::move(owner)), layer_(layer), requests_(requests), a_(std::move(a)), w_(w),
          cells_(packCells(owner_->manifest(), layer, requests)), storage_(device(), roots()) {}

    /** @return Quote of the live serial Q8 pack envelope, not a second reservation. */
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    { return DSparkCUDAQKVWave::quoteWorkspace(owner_->manifest(), layer_, requests_); }
    /** @brief Keep the original workspace once any native address has been recorded. */
    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        verify(!stream_ || workspace_ == workspace, "cannot replace a sealed workspace");
        verify(!workspace || workspace->device() == device(), "workspace belongs to another device");
        workspace_ = workspace;
    }
    /** @return Whether cold preparation selected the serial workspace owner. */
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    /** @return Enclosing graph's serial workspace. */
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
    /** @return Only cold capture inspects the native owner and physical addresses. */
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    /** @return The recorder may first seal the complete immutable program. */
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    /** @return A complete native image was admitted. */
    bool isGraphCapturable() const override { return program_.has_value(); }

    /** @brief Seal the canonical Q/KV views, original weights, and existing serial pack bank. */
    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        verify(ctx && ctx->deviceId() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2u &&
            !isGraphCaptureActive() && (!stream_ || stream_ == stream), "capture lost its original CUDA lane");
        if (program_) { validateSeal(stream); return true; }
        verify(workspace_ && workspace_->id() && (!cells_ || workspace_->isAllocated()), "missing the original serial Q/KV workspace");
        storage_.seal();
        if (cells_)
        {
            codes_ = workspace_->retainBuffer(kCodes, 0, cells_);
            scales_ = workspace_->retainBuffer(kScales, 0, cells_ / 32u * sizeof(float));
        }
        const auto &m = owner_->manifest();
        const auto &g = m.block();
        const auto &o = a_;
        const auto fp = [](const Root &r) { return static_cast<float *>(r->gpu_data_ptr()); };
        const auto raw = [](const TensorBase &r) { return static_cast<const float *>(r.gpu_data_ptr()); };
        const auto *pos = static_cast<const std::int32_t *>(o.positions->gpu_data_ptr());
        const RowExtent shape{m.blockSize() * requests_, nullptr};
        const auto dim = m.kvFormat().headDim;
        const auto format = w_.mix.native_type();
        const auto mixer = GroupedProjectionArgs{shape, 1, g.hcMix, g.hcWidth,
            format == TensorType::FP32 ? WeightFormat::FP32 : format == TensorType::BF16 ? WeightFormat::BF16 : WeightFormat::Q8_0,
            w_.mix.gpu_data_ptr(), fp(o.trunk), fp(o.mixes)};
        cuda::DecodeIngressBinding inv{
            .mixes = {.output = fp(o.mixes), .columns = g.hcMix},
            .read = {.extent = shape, .hc = g.hc, .hidden = m.hidden(), .normEps = m.normEps(), .hcEps = g.hcEps,
                .sinkhornIters = g.sinkhornIterations, .trunk = fp(o.trunk), .mixes = fp(o.mixes),
                .scale = raw(w_.scale), .base = raw(w_.base), .gain = raw(w_.norm), .outputEps = m.normEps(),
                .output = fp(o.normalized), .post = fp(o.post), .comb = fp(o.comb)},
            .queryA = project(*owner_, layer_, S::QueryA, fp(o.queryRank), g.queryRank, m.hidden()),
            .queryBottleneck = {shape, 1, g.queryRank, true, m.normEps(), raw(w_.queryNorm), {.ropeDim = 0},
                false, ActivationQuant::None, nullptr, fp(o.queryRank)},
            .queryB = project(*owner_, layer_, S::QueryB, fp(o.query), g.queryWidth, g.queryRank),
            .queryFinish = {shape, g.heads, dim, true, m.normEps(), nullptr, m.rope(),
                false, ActivationQuant::None, pos, fp(o.query)},
            .rawKV = project(*owner_, layer_, S::KV, fp(o.kv), dim, m.hidden()),
            .rawFinish = {shape, 1, dim, true, m.normEps(), raw(w_.kvNorm), m.rope(),
                false, ActivationQuant::FP8NopeBF16Rope, pos, fp(o.kv)}};
        if (cells_)
        {
            inv.codes = {static_cast<std::int8_t *>(codes_->data()), cells_};
            inv.scales = {static_cast<float *>(scales_->data()), cells_ / 32u};
        }
        generation_ = workspace_->id();
        program_.emplace(cuda::PrefillIngressProgram::prepareDraft(device(), inv, mixer, generation_));
        stream_ = stream;
        return true;
    }

    /** @brief Record one exact cooperative node after the existing trunk/position writers. */
    bool execute(IDeviceContext *ctx) override
    {
        verify(ctx && ctx->deviceId() == device() && program_ && isGraphCaptureActive(), "Q/KV wave requires retained native recording");
        const auto exec = gpuExecution();
        validateSeal(exec.nativeStream());
        for (auto *input : {a_.trunk.get(), a_.positions.get(), &w_.mix, &w_.scale, &w_.base, &w_.norm, &w_.queryNorm, &w_.kvNorm})
            exec.requirePreparedInput(input);
        const std::array outputs{a_.mixes, a_.post, a_.comb, a_.normalized, a_.queryRank, a_.query, a_.kv};
        for (const auto &out : outputs) exec.requirePreparedOutput(out.get());
        program_->record(stream_, generation_);
        for (const auto &out : outputs) exec.publish(out.get());
        return true;
    }
    /** @return Exact CUDA backend; never substitutes serial projection. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    /** @return Model-owned fixed proposal preparation. */
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    /** @return Stable native graph label. */
    std::string name() const override { return "dspark_cuda_draft_qkv_wave"; }
    /** @return Explicit read and publication boundaries of the fused program. */
    StageBufferContract bufferContract() const override
    {
        auto out = StageBufferContract::build().addInput(deepseek4::DSPARK_TRUNK, "FP32").addInput(deepseek4::DSPARK_POSITIONS, "INT32");
        for (auto id : {deepseek4::DSPARK_HC_MIX, deepseek4::DSPARK_HC_POST, deepseek4::DSPARK_HC_COMB, deepseek4::DSPARK_NORMALIZED, deepseek4::DSPARK_QUERY_RANK,
                 deepseek4::DSPARK_QUERY, deepseek4::DSPARK_KV}) out.addOutput(id, "FP32");
        for (auto *g : {&w_.mix, &w_.scale, &w_.base, &w_.norm, &w_.queryNorm, &w_.kvNorm}) out.addWeight(g);
        return out;
    }
    /** @return Frozen source, layer and operand identity; no observed device values. */
    std::uint64_t graphCaptureVariantSignature() const override
    {
        storage_.validateIfSealed();
        if (program_) validateSeal(stream_);
        auto h = 1469598103934665603ULL;
        const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
        mix(reinterpret_cast<std::uintptr_t>(owner_.get())); mix(layer_); mix(static_cast<std::uint64_t>(requests_)); mix(cells_);
        for (auto *t : roots()) { mix(reinterpret_cast<std::uintptr_t>(t)); mix(reinterpret_cast<std::uintptr_t>(t->gpu_data_ptr())); }
        return h ? h : 1;
    }
protected:
    /** @return No diagnostic allocation or device readback. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
private:
    /** @return Exact original arena/raw-weight roots sealed by this stage. */
    std::array<TensorBase *, 15> roots() const
    {
        return {a_.trunk.get(), a_.positions.get(), a_.mixes.get(), a_.post.get(), a_.comb.get(), a_.normalized.get(),
            a_.queryRank.get(), a_.query.get(), a_.kv.get(), &w_.mix, &w_.scale, &w_.base, &w_.norm, &w_.queryNorm, &w_.kvNorm};
    }
    /** @brief Reject stream, device or workspace image replacement after native admission. */
    void validateSeal(void *stream) const
    {
        storage_.validate();
        verify(stream_ && stream == stream_ && workspace_ && workspace_->id() == generation_ &&
            (!cells_ || (codes_->data() == workspace_->getBuffer(kCodes) && scales_->data() == workspace_->getBuffer(kScales))),
            "lost the original stream and serial workspace image");
    }
    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const std::size_t layer_;
    const int requests_;
    const Activations a_;
    const Weights w_;
    const std::size_t cells_;
    PreparedStorage storage_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::shared_ptr<const WorkspaceBufferLease> codes_, scales_;
    std::optional<cuda::PrefillIngressProgram> program_;
    void *stream_ = nullptr;
    std::uint64_t generation_ = 0;
};
#endif
} // namespace

std::array<GraphArenaStorageEntry, 5> DSparkCUDAQKVWave::declareActivations(const DeepSeekV4DrafterManifest &m, DeviceId device, int maxRequests)
{
    verify(device.is_cuda() && device.is_valid() && maxRequests > 0, "activation declaration needs an admitted CUDA participant");
    const auto &g = m.block();
    const auto shape = [&](B id, int cols) -> GraphArenaStorageEntry {
        return {id, {.name = std::string(deepseek4::bufferIdName(id)), .role = BufferRole::SCRATCH,
            .shape = {static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(maxRequests), static_cast<std::size_t>(cols)},
            .tensor_type = BufferTensorType::FP32, .device = device}};
    };
    return {shape(deepseek4::DSPARK_HC_MIX, g.hcMix), shape(deepseek4::DSPARK_HC_POST, g.hc), shape(deepseek4::DSPARK_HC_COMB, g.hc * g.hc),
        shape(deepseek4::DSPARK_NORMALIZED, m.hidden()), shape(deepseek4::DSPARK_QUERY_RANK, g.queryRank)};
}

WorkspaceRequirements DSparkCUDAQKVWave::quoteWorkspace(const DeepSeekV4DrafterManifest &m, std::size_t layer, int maxRequests)
{
    verify(layer < m.stages(), "draft ordinal is outside its original manifest");
    const auto cells = packCells(m, layer, maxRequests);
    WorkspaceRequirements req;
    if (cells)
    {
        req.buffers.emplace_back(kCodes, cells);
        req.buffers.emplace_back(kScales, cells / 32u * sizeof(float));
    }
    return req;
}

std::unique_ptr<IComputeStage> DSparkCUDAQKVWave::makeStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    BufferArena &arena, std::size_t layer, int requests)
{
#ifdef HAVE_CUDA
    verify(owner && owner->device().is_cuda() && arena.isAllocated() && layer < owner->manifest().stages() && requests > 0 &&
        requests <= std::max(1, static_cast<int>(serving_step::kMaxBodyRows / static_cast<std::uint32_t>(owner->manifest().blockSize()))),
        "requires its exact prepared CUDA layer, request count and materialized arena");
    const auto device = owner->device();
    const auto &m = owner->manifest();
    const auto native = owner->target_->nativeContextPreparation();
    verify(native && arena.usesPhysicalMemoryAuthority(*native->memory()), "arena is not under the original pair's PMA");
    std::vector<const void *> addresses;
    const auto root = [&](const GraphArenaStorageEntry &entry) {
        auto t = arena.getSharedTensor(entry.id);
        const auto &d = entry.descriptor;
        const bool shapeOk = t && !t->is_view() && t->transferStorageOwner() == t.get() &&
            t->shape().size() == d.shape.size() && t->shape()[0] >= d.shape[0] && t->shape()[1] == d.shape[1] &&
            t->size_bytes() >= d.sizeBytes() &&
            t->native_type() == (d.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32);
        verify(shapeOk, "missing canonical activation with exact geometry");
        TransferEngine::instance().requireGPUActivationRoot(*t, *native->memory(), device);
        verify(std::find(addresses.begin(), addresses.end(), t->gpu_data_ptr()) == addresses.end(), "draft Q/KV activation aliases another root");
        addresses.push_back(t->gpu_data_ptr());
        return t;
    };
    const auto raw = [&](S role, int cols) -> TensorBase & {
        const auto &w = owner->stage(layer, role);
        verify(w.tensor && w.immutable && w.tensor->gpu_data_ptr() && w.tensor->current_device() == device &&
            (cols == 0 || (w.tensor->native_type() == TensorType::FP32 && w.tensor->size_bytes() == static_cast<std::size_t>(cols) * sizeof(float))),
            "expected the original immutable CUDA mixer or gain");
        return *w.tensor;
    };
    const auto inputs = DSparkCUDADraftIngress::declareOutputs(m, device, requests);
    const auto prepared = declareActivations(m, device, requests);
    const auto results = DSparkCUDABlockAttention::declareActivations(m, device, requests);
    auto &mix = raw(S::HCAttnFn, 0);
    const auto t = mix.native_type();
    verify(t == TensorType::FP32 || t == TensorType::BF16 || t == TensorType::Q8_0, "unsupported original HC mixer encoding");
    return std::make_unique<DraftQKVWave>(owner, layer,
        Activations{root(inputs[3]), root(inputs[0]), root(prepared[0]), root(prepared[1]), root(prepared[2]), root(prepared[3]),
            root(prepared[4]), root(results[0]), root(results[1])},
        Weights{mix, raw(S::HCAttnScale, 3), raw(S::HCAttnBase, m.block().hcMix), raw(S::AttentionNorm, m.hidden()),
            raw(S::QueryANorm, m.block().queryRank), raw(S::KVNorm, m.kvFormat().headDim)}, requests);
#else
    (void)owner; (void)arena; (void)layer; (void)requests;
    throw std::invalid_argument("DeepSeek-V4 draft Q/KV requires the native CUDA backend");
#endif
}
} // namespace llaminar2::deepseek4
