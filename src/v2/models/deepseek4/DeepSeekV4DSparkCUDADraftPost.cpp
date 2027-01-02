/**
 * @file DeepSeekV4DSparkCUDADraftPost.cpp
 * @brief Retain the original draft post-attention sources and one serial GPU workspace.
 *
 * Expert descriptor tables are immutable per layer. All other post scratch
 * is reused only after the ordered layer node has published its final trunk.
 */
#include "DeepSeekV4DSparkCUDADraftPost.h"
#include "DeepSeekV4BufferId.h"
#include "DeepSeekV4DrafterHalfLoad.h"
#include "DeepSeekV4DrafterManifest.h"
#include "DeepSeekV4PreparedDrafter.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4InlineSum.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/common/ServingStepRules.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#ifdef HAVE_CUDA
#include "backends/NativeContextPreparation.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceBufferLease.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillPostAttention.h"
#include "kernels/cuda/gemm/CUDAMoEGroupedPrefillKernels.h"
#include "kernels/cuda/moe/CUDAMoEBatchInvariantPolicy.h"
#include "memory/BufferArena.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "tensors/TensorKernels.h"
#include "transfer/TransferEngine.h"
#endif

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using S = DrafterStageWeight;
constexpr auto kDenseCodes = GemmWorkspaceBuffers::QUANT_A;
constexpr auto kDenseScales = GemmWorkspaceBuffers::SCALES_A_BLOCKWISE;

/** @brief Fail closed if cold preparation cannot preserve the original source or lifetime. */
void require(bool condition, const char *why)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA draft post: ") + why);
}

#ifdef HAVE_CUDA
using Policy = CUDAMoEBatchInvariantPolicy;
using Root = std::shared_ptr<TensorBase>;
namespace moe = ::llaminar2::cuda::moe;
constexpr std::array kDenseRoles{S::AttentionOutputB, S::SharedGate, S::SharedUp, S::SharedDown};
constexpr std::array kRawRoles{S::AttentionOutputA, S::HCFFNFn, S::HCFFNScale, S::HCFFNBase, S::FFNNorm, S::Router, S::RouterBias};
constexpr std::array kActivations{deepseek4::DSPARK_TRUNK, deepseek4::DSPARK_ATTN, deepseek4::DSPARK_HC_MIX, deepseek4::DSPARK_HC_POST,
    deepseek4::DSPARK_HC_COMB, deepseek4::DSPARK_NORMALIZED, deepseek4::DSPARK_OUT_RANK, deepseek4::DSPARK_OUT, deepseek4::DSPARK_ROUTE_IDS,
    deepseek4::DSPARK_ROUTE_WEIGHTS, deepseek4::DSPARK_ROUTED, deepseek4::DSPARK_SHARED, deepseek4::DSPARK_COMBINED, deepseek4::DSPARK_SHARED_GATE, deepseek4::DSPARK_SHARED_UP};

/** @brief Exact typed serial workspaces; byte counts also own cold allocation admission. */
struct Scratch
{
    std::size_t rows, hidden, experts, slots, ffn, dense, directory;
    /** @return Name of the immutable layer-private Gate/Up/Down descriptor triplet. */
    static std::string descriptors(std::size_t layer) { return "dspark_post_expert_triplets_" + std::to_string(layer); }
    /** @brief Declare each bank once. Only immutable metadata differs per layer. */
    WorkspaceRequirements quote(std::size_t layer) const
    {
        WorkspaceRequirements out;
        auto &b = out.buffers;
        if (dense)
        {
            b.emplace_back(kDenseCodes, dense);
            b.emplace_back(kDenseScales, dense / 32u * sizeof(float));
        }
        b.emplace_back("dspark_post_logits", rows * experts * sizeof(float));
        b.emplace_back("dspark_post_expert_ints", (2u * experts + 2u * slots) * sizeof(int));
        b.emplace_back("dspark_post_grouped_weights", slots * sizeof(float));
        b.emplace_back("dspark_post_hidden_codes", rows * hidden);
        b.emplace_back("dspark_post_hidden_scales", rows * hidden / 32u * sizeof(float));
        b.emplace_back("dspark_post_swiglu_codes", slots * ffn);
        b.emplace_back("dspark_post_swiglu_scales", slots * ffn / 32u * sizeof(float));
        b.emplace_back("dspark_post_down", slots * hidden * sizeof(float));
        b.emplace_back("dspark_post_directory", directory * sizeof(std::uint32_t));
        // All retained layer nodes can address their tables after every cold publication.
        b.emplace_back(descriptors(layer), 3u * experts * sizeof(DeviceNativeQuantisedMatrixDesc), 256u, true,
            WorkspaceExecutionRegime::Any, WorkspaceContentLifetime::SerialGraphFamily);
        return out;
    }
};

/** @return Serial numerical scratch plus the ordinary IMMA directory geometry. */
Scratch scratchFor(const DeepSeekV4DrafterManifest &m, std::size_t layer, bool splitExperts = false, int requests = 1)
{
    require(layer < m.stages() && requests > 0 &&
        requests <= std::max(1, static_cast<int>(serving_step::kMaxBodyRows / static_cast<std::uint32_t>(m.blockSize()))),
        "foreign draft layer or request count");
    const auto &g = m.block();
    const std::array reductions{g.outputWidth, m.hidden(), m.hidden(), g.sharedWidth};
    int dense = 0;
    for (std::size_t i = 0; i < reductions.size(); ++i)
    {
        const auto format = ggufToTensorType(m.stage(layer, kDenseRoles[i]).tensor.type);
        if (format == TensorType::Q8_0)
        {
            require(reductions[i] % 32 == 0, "packed dense bank must be aligned to K32");
            dense = std::max(dense, reductions[i]);
        }
        else require(format == TensorType::FP32 || format == TensorType::BF16, "unsupported original dense format");
    }
    const auto rows = static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(requests);
    const auto experts = static_cast<std::size_t>(g.experts);
    const auto slots = rows * g.selectedExperts;
    const auto ffn = static_cast<std::size_t>(splitExperts ? g.expertWidth / int(DrafterHalfLayout::kParticipants) : g.expertWidth);
    return {rows, static_cast<std::size_t>(m.hidden()), experts, slots, ffn,
        rows * dense, moe::GroupedImmaDirectoryStorage::forGeometry(slots, experts).words()};
}

/** @return Cold original projection descriptor, preserving its on-device representation. */
cuda::DecodeProjectionOutput denseProjection(const DeepSeekV4PreparedDrafter &draft, std::size_t layer,
    S role, float *output, int n, int k)
{
    const auto &source = draft.stage(layer, role);
    auto &engine = draft.stageGemm(layer, role);
    const auto format = source.tensor->native_type();
    if (format == TensorType::Q8_0)
    {
        DeviceNativeQuantisedMatrixDesc d{};
        require(engine.inspectPreparedNativeQuantisedMatrixDesc(d) && d.valid() && d.n == n && d.k == k &&
            d.codebook_id == 19u && d.arithmeticPolicyCodebookId() == 19u, "Q8_0 dense descriptor changed");
        return {cuda::NativeDecodeProjection{d}, output, n};
    }
    ContiguousFloatingPointWeightDescriptor d{};
    require(engine.exportContiguousFloatingPointWeights(d) && d.valid() && d.type == format && d.n == n && d.k == k,
        "original floating dense descriptor changed");
    using F = cuda::FloatingDecodeProjection;
    return {F{format == TensorType::FP32 ? F::Encoding::FP32 : F::Encoding::BF16, d.data, d.n, d.k}, output, n};
}

/** @brief One fixed post node retaining PMA activation, descriptor and serial scratch leases. */
class DraftPost final : public IComputeStage, public IWorkspaceConsumer
{
public:
    /** @brief Pin the prepared sidecar and exact materialized graph roots. */
    DraftPost(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, std::size_t layer,
        std::array<Root, kActivations.size()> a, std::array<TensorBase *, kRawRoles.size()> w,
        std::optional<InlineSum> routedSum, int requests)
        : IComputeStage(owner->device()), owner_(std::move(owner)), layer_(layer), requests_(requests), a_(std::move(a)), w_(w),
          splitExperts_(owner_->halves() && !owner_->halves()->hasDensePlanes()), routedSum_(std::move(routedSum)),
          scratch_(scratchFor(owner_->manifest(), layer, splitExperts_, requests)), storage_(device(), roots())
    {
        require(!splitExperts_ || routedSum_.has_value(), "split MXFP4 experts require a peer sum endpoint");
    }

    /** @return Layer-private metadata and the shared live workspace contract. */
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override { return scratch_.quote(layer_); }
    /** @brief Bind only the original local serial workspace, never replace a captured lease. */
    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        require(!program_ || workspace == workspace_, "cannot replace sealed workspace");
        require(!workspace || workspace->device() == device(), "foreign workspace device");
        workspace_ = workspace;
    }
    /** @return Whether a serial workspace is bound. */
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    /** @return The original workspace owner. */
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
    /** @return Metadata may only be published outside capture. */
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    /** @return The full native image is sealed during cold launch preparation. */
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    /** @return Whether the cold native image is available. */
    bool isGraphCapturable() const override { return program_.has_value(); }

    /** @brief Upload only immutable expert address metadata and seal the exact retained launch. */
    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override;
    /** @brief Record one ordered post node, sharing no live state with the placement runtime. */
    bool execute(IDeviceContext *ctx) override
    {
        require(ctx && ctx->deviceId() == device() && program_ && isGraphCaptureActive(), "requires retained CUDA recording");
        const auto exec = gpuExecution();
        validate(exec.nativeStream());
        for (auto *w : w_) exec.requirePreparedInput(w);
        for (auto i : {0u, 1u, 3u, 4u}) exec.requirePreparedInput(a_[i].get());
        for (std::size_t i = 0; i < a_.size(); ++i) if (i != 1) exec.requirePreparedOutput(a_[i].get());
        program_->record(stream_, generation_);
        for (std::size_t i = 0; i < a_.size(); ++i) if (i != 1) exec.publish(a_[i].get());
        return true;
    }
    /** @return Only the exact CUDA backend has this resident implementation. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    /** @return Model-owned fixed proposal preparation. */
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    /** @return Stable native graph label. */
    std::string name() const override { return "dspark_cuda_draft_post"; }
    /** @return Original graph dependencies and post publications, including the in-place HC trunk. */
    StageBufferContract bufferContract() const override
    {
        auto out = StageBufferContract::build();
        for (auto i : {0u, 1u, 3u, 4u}) out.addInput(kActivations[i], "FP32");
        for (std::size_t i = 0; i < a_.size(); ++i) if (i != 1) out.addOutput(kActivations[i], "FP32");
        for (auto *w : w_) out.addWeight(w);
        return out;
    }
    /** @return Frozen pair, layer, addresses and retained resource identity. */
    std::uint64_t graphCaptureVariantSignature() const override
    {
        storage_.validateIfSealed();
        if (program_) validate(stream_);
        auto hash = 1469598103934665603ULL;
        const auto fold = [&](std::uint64_t x) { hash = (hash ^ x) * 1099511628211ULL; };
        fold(reinterpret_cast<std::uintptr_t>(owner_.get())); fold(layer_); fold(static_cast<std::uint64_t>(requests_)); fold(generation_);
        for (auto *t : roots()) { fold(reinterpret_cast<std::uintptr_t>(t)); fold(reinterpret_cast<std::uintptr_t>(t->gpu_data_ptr())); }
        for (const auto &l : leases_) fold(reinterpret_cast<std::uintptr_t>(l->data()));
        if (program_) fold(program_->captureIdentity());
        return hash ? hash : 1;
    }
protected:
    /** @return No diagnostic allocation or device readback. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
private:
    /** @return Exact materialized activation and original immutable weight roots. */
    auto roots() const -> std::array<TensorBase *, kActivations.size() + kRawRoles.size()>
    {
        std::array<TensorBase *, kActivations.size() + kRawRoles.size()> result{};
        for (std::size_t i = 0; i < a_.size(); ++i) result[i] = a_[i].get();
        std::copy(w_.begin(), w_.end(), result.begin() + a_.size());
        return result;
    }
    /** @brief Reject replaced streams or workspace generations before any recording. */
    void validate(void *stream) const
    {
        storage_.validate();
        require(stream_ && stream == stream_ && workspace_ && workspace_->id() == generation_, "lost sealed stream or workspace");
    }
    /** @return Typed retained scratch without allocating during recording. */
    template<class T> std::span<T> bank(const std::string &key, std::size_t n)
    {
        auto region = workspace_->retainBuffer(key, 0, n * sizeof(T));
        auto *data = static_cast<T *>(region->data());
        leases_.push_back(std::move(region));
        return {data, n};
    }
    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const std::size_t layer_;
    const int requests_;
    const std::array<Root, kActivations.size()> a_;
    const std::array<TensorBase *, kRawRoles.size()> w_;
    const bool splitExperts_;
    const std::optional<InlineSum> routedSum_;
    const Scratch scratch_;
    PreparedStorage storage_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::vector<std::shared_ptr<const WorkspaceBufferLease>> leases_;
    std::optional<cuda::PackedDraftPostAttentionProgram> program_;
    void *stream_ = nullptr;
    std::uint64_t generation_ = 0;
};
bool DraftPost::prepareGraphLaunch(IDeviceContext *ctx, void *stream)
{
    require(ctx && ctx->deviceId() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2u &&
        !isGraphCaptureActive(), "requires exact cold CUDA lane");
    if (program_) { validate(stream); return true; }
    require(workspace_ && workspace_->isAllocated() && workspace_->id(), "missing serial post workspace");
    storage_.seal();
    const auto &m = owner_->manifest();
    const auto &g = m.block();
    const auto &policy = m.stagePolicy(layer_);
    const auto &s = scratch_;
    const int rows = m.blockSize() * requests_, h = m.hidden();
    const auto f = [&](unsigned i) { return static_cast<float *>(a_[i]->gpu_data_ptr()); };
    const auto r = [&](unsigned i) { return static_cast<const float *>(w_[i]->gpu_data_ptr()); };
    const auto ints = bank<int>("dspark_post_expert_ints", 2u*s.experts + 2u*s.slots);
    const auto metadata = Scratch::descriptors(layer_);
    const auto desc = bank<DeviceNativeQuantisedMatrixDesc>(metadata, 3u*s.experts);
    const PersistentWorkspacePublicationKey key{.word0 = workspace_->id(),
        .word1 = reinterpret_cast<std::uintptr_t>(owner_.get()), .word2 = layer_, .word3 = s.experts};
    const auto published = workspace_->getOrCreatePersistentPublication(metadata, key, 1, [&](std::size_t slot) -> std::shared_ptr<void> {
        require(slot == 0, "immutable expert descriptor slot changed");
        std::vector<DeviceNativeQuantisedMatrixDesc> entries;
        entries.reserve(desc.size());
        if (splitExperts_)
            for (std::size_t role = 0; role < kDrafterExpertMatrices; ++role)
                for (std::size_t e = 0; e < s.experts; ++e)
                    entries.push_back(owner_->halves()->expert(layer_, role, static_cast<int>(e)));
        else
        {
            const auto tables = owner_->inspectCUDAExpertDirectory(layer_);
            for (const auto &table : tables) entries.insert(entries.end(), table.begin(), table.end());
        }
        bool allMXFP4 = !entries.empty();
        constexpr auto kMXFP4 = ::llaminar2::native_quantised_formats::MXFP4.codebook_id;
        for (const auto &entry : entries)
        {
            if (!entry.valid() || entry.codebook_id != kMXFP4 || entry.arithmeticPolicyCodebookId() != kMXFP4)
            {
                allMXFP4 = false;
                break;
            }
        }
        TransferEngine::instance().initializeWorkspaceMetadata(*leases_.back(), std::as_bytes(std::span{entries}), stream);
        return std::make_shared<PublishedDSparkExpertDirectory>(PublishedDSparkExpertDirectory{desc.data(), allMXFP4});
    });
    const auto pubDir = published ? std::static_pointer_cast<const PublishedDSparkExpertDirectory>(published.publication) : nullptr;
    require(pubDir && pubDir->ptr == desc.data(),
        "workspace already publishes a foreign expert directory");
    const auto codes = s.dense ? bank<std::int8_t>(kDenseCodes, s.dense) : std::span<std::int8_t>{};
    const auto scales = s.dense ? bank<float>(kDenseScales, s.dense / 32u) : std::span<float>{};
    const auto wo = denseProjection(*owner_, layer_, S::AttentionOutputB, f(7), h, g.outputWidth);
    const RowExtent shape{rows, nullptr};
    const auto act = [&](unsigned i, std::size_t n) { return std::span<float>(f(i), n); };
    const auto router = [&]() -> decltype(cuda::DraftScoredRouterBinding::gate) {
        if (w_[5]->native_type() == TensorType::FP32) return std::span{r(5), s.hidden*s.experts};
        return std::span{static_cast<const std::uint16_t *>(w_[5]->gpu_data_ptr()), s.hidden*s.experts};
    }();
    const auto loFormat = w_[0]->native_type() == TensorType::FP32 ? WeightFormat::FP32 :
        w_[0]->native_type() == TensorType::BF16 ? WeightFormat::BF16 : WeightFormat::Q8_0;
    const auto hiddenCells = s.rows * s.hidden;
    const cuda::PackedDraftPostAttentionBinding b{
        .rows = rows,
        .attention = {{shape, g.outputGroups, g.outputRank, g.queryWidth/g.outputGroups, loFormat, w_[0]->gpu_data_ptr(), f(1), f(6)},
            wo.weights, f(7), {shape, g.hc, h, f(7), f(3), f(4), f(0), f(0)}, codes, scales},
        .ffnMix = {shape, 1, g.hcMix, g.hcWidth, WeightFormat::FP32, r(1), f(0), f(2)},
        .ffnRead = {.extent = shape, .hc = g.hc, .hidden = h, .normEps = m.normEps(), .hcEps = g.hcEps,
            .sinkhornIters = g.sinkhornIterations, .trunk = f(0), .mixes = f(2), .scale = r(2),
            .base = r(3), .gain = r(4), .outputEps = m.normEps(), .output = f(5), .post = f(3), .comb = f(4)},
        .router = {router, g.experts, g.selectedExperts, r(6), g.routeScale, bank<float>("dspark_post_logits", s.rows*s.experts),
            act(8, s.slots), act(9, s.slots)},
        .routed = {ints.first(s.experts), ints.subspan(s.experts, s.experts), ints.subspan(2*s.experts, s.slots),
            ints.last(s.slots), bank<float>("dspark_post_grouped_weights", s.slots),
            desc.first(s.experts), desc.subspan(s.experts, s.experts), desc.last(s.experts),
            {static_cast<int>(s.ffn), Policy::gate_up_k_partitions, Policy::down_k_partitions, policy.routed,
                bank<std::uint32_t>("dspark_post_directory", s.directory),
                bank<std::int8_t>("dspark_post_swiglu_codes", s.slots*s.ffn),
                bank<float>("dspark_post_swiglu_scales", s.slots*s.ffn/32u), bank<float>("dspark_post_down", s.slots*s.hidden),
                {}, {}, {}, {}, {}}, act(10, hiddenCells)},
        .shared = {denseProjection(*owner_, layer_, S::SharedGate, f(13), g.sharedWidth, h),
            denseProjection(*owner_, layer_, S::SharedUp, f(14), g.sharedWidth, h),
            denseProjection(*owner_, layer_, S::SharedDown, f(11), h, g.sharedWidth), policy.shared, codes, scales},
        .expertHiddenCodes = bank<std::int8_t>("dspark_post_hidden_codes", hiddenCells),
        .expertHiddenScales = bank<float>("dspark_post_hidden_scales", hiddenCells/32u),
        .combined = act(12, hiddenCells), .terminal = {shape, g.hc, h, f(12), f(3), f(4), f(0), f(0)},
        .routedSum = splitExperts_ ? routedSum_->bind(device()) : PeerPushBinding{},
        .uniformRoutedMXFP4 = pubDir->uniformMXFP4};
    generation_ = workspace_->id();
    program_.emplace(cuda::PackedDraftPostAttentionProgram::prepare(device(), b, generation_));
    stream_ = stream;
    return true;
}
#endif
} // namespace

std::array<GraphArenaStorageEntry, 9> DSparkCUDADraftPost::declareActivations(const DeepSeekV4DrafterManifest &m, DeviceId device, int maxRequests, int shardDivisor)
{
    require(device.is_cuda() && device.is_valid() && maxRequests > 0 && shardDivisor > 0, "activation declaration needs an admitted CUDA participant");
    const auto &g = m.block();
    const auto root = [&](B id, int width, std::size_t rowOverride = 0u) -> GraphArenaStorageEntry {
        const auto rows = rowOverride ? rowOverride : static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(maxRequests);
        return {id, {.name = std::string(deepseek4::bufferIdName(id)), .role = BufferRole::SCRATCH,
            .shape = {rows, static_cast<std::size_t>(width)},
            .tensor_type = BufferTensorType::FP32, .device = device}};
    };
    const int sharedCols = shardDivisor > 1 ? 1 : g.sharedWidth;
    const std::size_t sharedRows = shardDivisor > 1 ? 1u : 0u;
    return {root(deepseek4::DSPARK_OUT_RANK, g.outputWidth / shardDivisor), root(deepseek4::DSPARK_OUT, m.hidden()),
        root(deepseek4::DSPARK_ROUTE_IDS, g.selectedExperts), root(deepseek4::DSPARK_ROUTE_WEIGHTS, g.selectedExperts),
        root(deepseek4::DSPARK_ROUTED, m.hidden()), root(deepseek4::DSPARK_SHARED, m.hidden()), root(deepseek4::DSPARK_COMBINED, m.hidden()),
        root(deepseek4::DSPARK_SHARED_GATE, sharedCols, sharedRows), root(deepseek4::DSPARK_SHARED_UP, sharedCols, sharedRows)};
}

WorkspaceRequirements DSparkCUDADraftPost::quoteWorkspace(const DeepSeekV4DrafterManifest &m, std::size_t layer, bool splitExperts, int maxRequests)
{
#ifdef HAVE_CUDA
    return scratchFor(m, layer, splitExperts, maxRequests).quote(layer);
#else
    (void)m; (void)layer; (void)splitExperts; (void)maxRequests;
    throw std::invalid_argument("DeepSeek-V4 draft post requires native CUDA");
#endif
}

std::unique_ptr<IComputeStage> DSparkCUDADraftPost::makeStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    BufferArena &arena, std::size_t layer, std::optional<InlineSum> routedSum, int requests)
{
#ifdef HAVE_CUDA
    require(owner && owner->device().is_cuda() && arena.isAllocated() && layer < owner->manifest().stages() && requests > 0 &&
        requests <= std::max(1, static_cast<int>(serving_step::kMaxBodyRows / static_cast<std::uint32_t>(owner->manifest().blockSize()))),
        "requires original prepared layer, request count and allocated arena");
    const auto native = owner->target_->nativeContextPreparation();
    require(native && arena.usesPhysicalMemoryAuthority(*native->memory()), "foreign PMA");
    const auto &m = owner->manifest();
    const auto &g = m.block();
    const std::array widths{g.hcWidth, g.queryWidth, g.hcMix, g.hc, g.hc*g.hc, m.hidden(), g.outputWidth,
        m.hidden(), g.selectedExperts, g.selectedExperts, m.hidden(), m.hidden(), m.hidden(), g.sharedWidth, g.sharedWidth};
    const auto expectedRows = static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(requests);
    std::array<Root, kActivations.size()> a;
    std::array<TensorBase *, kRawRoles.size()> w;
    std::vector<const void *> addresses;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        auto t = arena.getSharedTensor(kActivations[i]);
        require(t && !t->is_view() && t->transferStorageOwner() == t.get() && t->native_type() == TensorType::FP32 &&
            t->shape().size() == 2u && t->shape()[0] >= expectedRows && t->shape()[1] == static_cast<std::size_t>(widths[i]),
            "missing exact FP32 activation root");
        TransferEngine::instance().requireGPUActivationRoot(*t, *native->memory(), owner->device());
        require(std::find(addresses.begin(), addresses.end(), t->gpu_data_ptr()) == addresses.end(), "activation roots alias");
        addresses.push_back(t->gpu_data_ptr());
        a[i] = std::move(t);
    }
    for (std::size_t i = 0; i < w.size(); ++i)
    {
        const auto &b = owner->stage(layer, kRawRoles[i]);
        require(b.tensor && b.immutable && b.tensor->gpu_data_ptr() && b.tensor->current_device() == owner->device(),
            "missing original raw post weight");
        w[i] = b.tensor;
    }
    const auto low = w[0]->native_type(), router = w[5]->native_type();
    require(low == TensorType::FP32 || low == TensorType::BF16 || low == TensorType::Q8_0, "unsupported original wo_a format");
    require(router == TensorType::FP32 || router == TensorType::BF16, "unsupported original router format");
    for (auto i : {1u, 2u, 3u, 4u, 6u})
        require(w[i]->native_type() == TensorType::FP32, "original mixer, bias and gain must be FP32");
    return std::make_unique<DraftPost>(std::move(owner), layer, std::move(a), w, std::move(routedSum), requests);
#else
    (void)owner; (void)arena; (void)layer; (void)routedSum; (void)requests;
    throw std::invalid_argument("DeepSeek-V4 draft post requires native CUDA");
#endif
}
} // namespace llaminar2::deepseek4
