/** @file DeepSeekV4DSparkCUDADraftLayer.cpp @brief See DeepSeekV4DSparkCUDADraftLayer.h. */
#include "DeepSeekV4DSparkCUDADraftLayer.h"
#include "DeepSeekV4BufferId.h"

#include "DeepSeekV4DSparkCUDACommittedContext.h"
#include "DeepSeekV4DrafterManifest.h"
#include "DeepSeekV4PreparedDrafter.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/compute_stages/stages/TPAllreduceStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "interfaces/IWorkspaceConsumer.h"
#include "kernels/common/ServingStepRules.h"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
#include "memory/BufferArena.h"
#ifdef HAVE_CUDA
#include "backends/BackendManager.h"
#include "backends/NativeContextPreparation.h"
#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "execution/local_execution/device/WorkspaceBufferLease.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "execution/local_execution/graph/PreparedStorageSeal.h"
#include "execution/moe/MoERuntimeTable.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DraftExit.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4NativeAttention.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PackedDecodePostAttention.h"
#include "tensors/TensorKernels.h"
#include "transfer/TransferEngine.h"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using S = DrafterStageWeight;
using P = DrafterHalfPlane;
constexpr std::size_t kHalves = DrafterHalfLayout::kParticipants;

void require(bool ok, const char *why)
{
    if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA draft layer: ") + why);
}

/** @brief Extents of one participant. */
struct Shape
{
    std::size_t rows, heads, dim, hidden, groups, experts, routes;
    explicit Shape(const DeepSeekV4DrafterManifest &m, int requests = 1)
        : rows(static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(requests)),
          heads(m.block().heads / kHalves), dim(m.kvFormat().headDim), hidden(m.hidden()),
          groups(m.block().outputGroups / kHalves), experts(m.block().experts), routes(m.block().selectedExperts) {}
    [[nodiscard]] std::size_t partial() const { return deepSeekV4SparseAttentionPartialElements(heads, dim); }
};

constexpr const char *kPreBanks = "dspark_layer_pre_banks", *kPreInputs = "dspark_layer_pre_banks_inputs", *kPreScratch = "dspark_layer_pre_inputs_scratch", *kPostBanks = "dspark_layer_post_banks", *kPartial = "dspark_layer_partial",
                     *kPostScratch = "dspark_layer_post_scratch", *kLogits = "dspark_layer_logits", *kPostGroupedScratch = "dspark_layer_post_grouped_scratch";
std::string expertsOf(std::size_t layer) { return "dspark_layer_experts_" + std::to_string(layer); }
std::string preWideOf(std::size_t layer, int requests) { return "dspark_layer_pre_wide_" + std::to_string(layer) + "_" + std::to_string(requests); }
std::string postWideOf(std::size_t layer, int requests) { return "dspark_layer_post_wide_" + std::to_string(layer) + "_" + std::to_string(requests); }
enum class LayerPhase { Both, Pre, Post };

#ifdef HAVE_CUDA
using Root = std::shared_ptr<TensorBase>;
constexpr RowExtent kOneRow{1, nullptr};
/** Activations in the order of DraftLayer::a_. The first two are inputs, the trunk is also written. */
constexpr std::array kRoots{deepseek4::DSPARK_TRUNK, deepseek4::DSPARK_POSITIONS, deepseek4::DSPARK_HC_MIX, deepseek4::DSPARK_HC_POST, deepseek4::DSPARK_HC_COMB, deepseek4::DSPARK_NORMALIZED,
    deepseek4::DSPARK_QUERY_RANK, deepseek4::DSPARK_QUERY, deepseek4::DSPARK_KV, deepseek4::DSPARK_ATTN, deepseek4::DSPARK_OUT_RANK, deepseek4::DSPARK_OUT, deepseek4::DSPARK_ROUTE_IDS,
    deepseek4::DSPARK_ROUTE_WEIGHTS, deepseek4::DSPARK_ROUTED, deepseek4::DSPARK_SHARED, deepseek4::DSPARK_COMBINED};
enum Index : std::size_t { Trunk, Positions, Mix, Post, Comb, Normalized, QueryRank, Query, KV, Attention, OutRank, Out, RouteIds, RouteWeights, Routed, Shared, Combined };
constexpr std::array kRaw{S::HCAttnFn, S::HCAttnScale, S::HCAttnBase, S::AttentionNorm, S::QueryANorm, S::KVNorm, S::AttentionSinks,
    S::HCFFNFn, S::HCFFNScale, S::HCFFNBase, S::FFNNorm, S::Router, S::RouterBias, S::AttentionOutputA};
/** @return Format of a weight that the drafter keeps as a plain tensor. The other matrices are prepared projections. */
constexpr TensorType rawFormat(S role) { return role == S::Router || role == S::AttentionOutputA ? TensorType::BF16 : TensorType::FP32; }

class DraftLayer final : public IComputeStage, public IWorkspaceConsumer
{
public:
    DraftLayer(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, std::size_t layer, std::array<Root, kRoots.size()> a, Root ring,
        std::optional<InlineSum> sum, std::optional<PreAttentionSeats> seats, LayerPhase phase = LayerPhase::Both, int requests = 1)
        : IComputeStage(owner->device()), owner_(std::move(owner)), layer_(layer), a_(std::move(a)), ring_(std::move(ring)), seats_(seats),
          sumSource_(std::move(sum)), phase_(phase), requests_(requests), storage_(device(), roots()) {}

    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override { return DSparkCUDADraftLayer::quoteWorkspace(owner_->manifest(), layer_, requests_); }
    void bindWorkspace(DeviceWorkspaceManager *workspace) override
    {
        require(!stream_ || workspace_ == workspace, "cannot replace a sealed workspace");
        require(!workspace || workspace->device() == device(), "workspace belongs to another device");
        workspace_ = workspace;
    }
    bool hasWorkspace() const override { return workspace_ != nullptr; }
    DeviceWorkspaceManager *getWorkspace() const override { return workspace_; }
    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool isGraphCapturable() const override { return phase_ == LayerPhase::Pre ? pre_.has_value() : post_.has_value(); }
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    std::string name() const override { return recurrent() ? "nextn_cuda_draft_layer" : (phase_ == LayerPhase::Pre ? "dspark_cuda_draft_pre" : phase_ == LayerPhase::Post ? "dspark_cuda_draft_post" : "dspark_cuda_draft_layer"); }

    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        require(ctx && ctx->deviceId() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2u && !isGraphCaptureActive() &&
            (!stream_ || stream_ == stream), "capture lost its original CUDA lane");
        if (isGraphCapturable()) { validate(stream); return true; }
        require(workspace_ && workspace_->isAllocated() && workspace_->id(), "missing the serial workspace");
        storage_.seal();
        generation_ = workspace_->id();
        const Shape s(owner_->manifest(), requests_);
        if (sumSource_)
        {
            sum_ = sumSource_->bind(device());
            require(sum_.layout.participants == int(kHalves) && sum_.rank == int(owner_->halves()->half()) && std::size_t(sum_.channels) >= s.rows,
                "the communicator does not join the two halves of this drafter with one channel per row");
        }
        if (phase_ != LayerPhase::Post) preparePre(s, stream);
        if (phase_ != LayerPhase::Pre) preparePost(s, stream);
        stream_ = stream;
        return true;
    }

    bool execute(IDeviceContext *ctx) override
    {
        require(ctx && ctx->deviceId() == device() && isGraphCapturable() && isGraphCaptureActive(), "requires retained CUDA recording");
        const auto exec = gpuExecution();
        validate(exec.nativeStream());
        if (phase_ != LayerPhase::Post)
        {
            for (auto *input : {a_[Trunk].get(), a_[Positions].get()}) exec.requirePreparedInput(input);
            if (ring_) exec.requirePreparedInput(ring_.get());
            if (layer_)
                for (auto i : {Post, Comb, Combined}) exec.requirePreparedInput(a_[i].get());
        }
        else
        {
            for (auto i : {Trunk, Post, Comb, Out}) exec.requirePreparedInput(a_[i].get());
        }
        const auto isOutput = [&](std::size_t i) -> bool {
            if (phase_ == LayerPhase::Pre) return i == Trunk || (i >= Mix && i <= Out);
            if (phase_ == LayerPhase::Post) return i == Trunk || i == Mix || i == Post || i == Comb || i == Normalized || i >= RouteIds;
            return i != Positions;
        };
        for (const auto role : kRaw) exec.requirePreparedInput(raw(role));
        for (std::size_t i = 0; i < a_.size(); ++i)
            if (isOutput(i)) exec.requirePreparedOutput(a_[i].get());
        if (phase_ != LayerPhase::Post)
        {
            if (recurrent())
            {
                exec.requirePreparedOutput(ring_.get());
                step_->record(stream_, generation_);
                exec.publish(ring_.get());
            }
            else pre_->record(stream_, generation_);
        }
        if (phase_ != LayerPhase::Pre) post_->record(stream_, generation_);
        for (std::size_t i = 0; i < a_.size(); ++i)
            if (isOutput(i)) exec.publish(a_[i].get());
        return true;
    }

    StageBufferContract bufferContract() const override
    {
        if (phase_ == LayerPhase::Pre)
        {
            auto out = StageBufferContract::build().addInOut(deepseek4::DSPARK_TRUNK, "FP32").addInput(deepseek4::DSPARK_POSITIONS, "INT32");
            if (layer_)
                for (auto i : {Post, Comb, Combined}) out.addInput(kRoots[i], "FP32");
            for (auto i : {Mix, Post, Comb, Normalized, QueryRank, Query, KV, Attention, OutRank, Out}) out.addOutput(kRoots[i], "FP32");
            for (const auto role : kRaw) out.addWeight(raw(role));
            return out;
        }
        if (phase_ == LayerPhase::Post)
        {
            auto out = StageBufferContract::build().addInOut(deepseek4::DSPARK_TRUNK, "FP32").addInput(deepseek4::DSPARK_OUT, "FP32")
                .addInOut(deepseek4::DSPARK_HC_POST, "FP32").addInOut(deepseek4::DSPARK_HC_COMB, "FP32");
            for (auto i : {Mix, Normalized, RouteIds, RouteWeights, Routed, Shared, Combined}) out.addOutput(kRoots[i], "FP32");
            for (const auto role : kRaw) out.addWeight(raw(role));
            return out;
        }
        auto out = StageBufferContract::build().addInput(deepseek4::DSPARK_TRUNK, "FP32").addInput(deepseek4::DSPARK_POSITIONS, "INT32");
        if (recurrent()) out.addInOut(deepseek4::NEXTN_PENDING_RAW, "INT32");
        else if (!seats_) out.addInput(deepseek4::DSPARK_RING, "INT32");
        if (layer_) // The FFN partial of the previous layer and the coefficients of its update.
            for (auto i : {Post, Comb, Combined}) out.addInput(kRoots[i], "FP32");
        for (std::size_t i = 0; i < a_.size(); ++i)
            if (i != Positions) out.addOutput(kRoots[i], "FP32");
        for (const auto role : kRaw) out.addWeight(raw(role));
        return out;
    }

    std::uint64_t graphCaptureVariantSignature() const override
    {
        storage_.validateIfSealed();
        if (isGraphCapturable()) validate(stream_);
        std::uint64_t h = 1469598103934665603ULL;
        const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
        mix(reinterpret_cast<std::uintptr_t>(owner_.get()));
        mix(layer_);
        mix(static_cast<std::uint64_t>(phase_));
        mix(static_cast<std::uint64_t>(requests_));
        mix(generation_);
        mix(reinterpret_cast<std::uintptr_t>(sum_.endpoints));
        if (seats_) seats_->identify(mix);
        for (auto *t : roots()) { mix(reinterpret_cast<std::uintptr_t>(t)); mix(reinterpret_cast<std::uintptr_t>(t->gpu_data_ptr())); }
        for (const auto &l : leases_) mix(reinterpret_cast<std::uintptr_t>(l->data()));
        return h ? h : 1;
    }

protected:
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }

private:
    /** @return Whether the layer is a NextN step, which decodes one row and stores its key. */
    bool recurrent() const { return owner_->manifest().method() == DrafterMethod::LearnedNextN; }
    TensorBase *raw(S role) const { return owner_->stage(layer_, role).tensor; }
    const float *gain(S role) const { return static_cast<const float *>(raw(role)->gpu_data_ptr()); }
    /** @return Row @p r of an activation with @p width values per row. */
    float *at(Index i, std::size_t r, std::size_t width) const { return static_cast<float *>(a_[i]->gpu_data_ptr()) + r * width; }

    std::vector<TensorBase *> roots() const
    {
        std::vector<TensorBase *> all;
        all.reserve(kRoots.size() + 1 + kRaw.size());
        for (const auto &r : a_) all.push_back(r.get());
        if (ring_) all.push_back(ring_.get());
        for (const auto role : kRaw) all.push_back(raw(role));
        return all;
    }
    void validate(void *stream) const
    {
        storage_.validate();
        require(stream_ && stream == stream_ && workspace_ && workspace_->id() == generation_, "lost the original stream or workspace");
        if (sumSource_) sumSource_->verify(device(), sum_);
    }
    template <class T> std::span<T> bank(const std::string &name, std::size_t count)
    {
        auto region = workspace_->retainBuffer(name, 0, count * sizeof(T));
        auto *const data = static_cast<T *>(region->data());
        leases_.push_back(std::move(region));
        return {data, count};
    }
    /** @brief Clear the banks of all rows. Every layer does it before the first launch; afterwards their launch numbers must survive. */
    template <class T> T *clearedBanks(const char *name, std::size_t rows, void *stream)
    {
        const auto banks = bank<T>(name, rows);
        auto *const backend = getBackendFor(device());
        require(backend && backend->memset(banks.data(), 0, banks.size_bytes(), device().ordinal, stream), "could not clear the dataflow banks");
        return banks.data();
    }
    /** @return A prepared BF16 matrix of the file, @p firstRow rows in. */
    cuda::FloatingDecodeProjection matrix(S role, std::size_t firstRow, int n, int k) const
    {
        const auto *tensor = raw(role);
        require(tensor->native_type() == TensorType::BF16, "expected a BF16 matrix");
        ContiguousFloatingPointWeightDescriptor d{};
        require(owner_->stageGemm(layer_, role).exportContiguousFloatingPointWeights(d) && d.valid(), "a prepared matrix lost its storage");
        return {cuda::FloatingDecodeProjection::Encoding::BF16, static_cast<const std::uint16_t *>(d.data) + firstRow * std::size_t(d.k), n, k};
    }
    /** @brief Hyper-connection read in front of the attention or of the FFN. */
    HCReadArgs readOf(std::size_t r, S scale, S base, S norm) const
    {
        const auto &m = owner_->manifest();
        const auto &g = m.block();
        const std::size_t hc = g.hc;
        return {.extent = kOneRow, .hc = g.hc, .hidden = m.hidden(), .normEps = m.normEps(), .hcEps = g.hcEps, .sinkhornIters = g.sinkhornIterations,
            .trunk = at(Trunk, r, g.hcWidth), .mixes = at(Mix, r, g.hcMix), .scale = gain(scale), .base = gain(base), .gain = gain(norm),
            .outputEps = m.normEps(), .output = at(Normalized, r, m.hidden()), .post = at(Post, r, hc), .comb = at(Comb, r, hc * hc)};
    }
    /** @brief Update of the residual streams of row @p r in place. */
    HCWriteArgs writeOf(std::size_t r, Index block) const
    {
        const auto &m = owner_->manifest();
        const std::size_t hc = m.block().hc;
        auto *const trunk = at(Trunk, r, m.block().hcWidth);
        return {kOneRow, m.block().hc, m.hidden(), at(block, r, m.hidden()), at(Post, r, hc), at(Comb, r, hc * hc), trunk, trunk};
    }

    void preparePre(const Shape &s, void *stream)
    {
        const auto &m = owner_->manifest();
        const auto &g = m.block();
        const auto &halves = *owner_->halves();
        const std::size_t half = halves.half(), queryWidth = s.heads * s.dim, lowWidth = s.groups * g.outputRank;
        const int groupWidth = g.queryWidth / g.outputGroups;
        const decode_flow::PreAttentionWeights exact{halves.matrix(layer_, P::QueryA), halves.matrix(layer_, P::KV), halves.matrix(layer_, P::QueryB), {},
            halves.matrix(layer_, P::OutputA), halves.matrix(layer_, P::OutputB)};
        auto *const banks = clearedBanks<decode_flow::PreAttentionBank>(kPreBanks, s.rows, stream);
        const auto partial = bank<float>(kPartial, s.rows * s.partial());
        auto *const ring = seats_ ? seats_->ring : static_cast<std::uint8_t *>(ring_->gpu_data_ptr()) + layer_ * m.contextLayout().stageBytes();
        const auto *const sinks = gain(S::AttentionSinks) + half * s.heads;
        using F = cuda::FloatingDecodeProjection;
        std::vector<cuda::NativeAttentionProgram> rows;
        rows.reserve(s.rows);
        for (std::size_t r = 0; r < s.rows; ++r)
        {
            const auto *const position = static_cast<const std::int32_t *>(a_[Positions]->gpu_data_ptr()) + r;
            auto *const rank = at(QueryRank, r, g.queryRank), *const query = at(Query, r, queryWidth), *const key = at(KV, r, s.dim);
            cuda::DecodeIngressBinding first{
                .mixes = {F{F::Encoding::FP32, gain(S::HCAttnFn), g.hcMix, g.hcWidth}, at(Mix, r, g.hcMix), g.hcMix},
                .read = readOf(r, S::HCAttnScale, S::HCAttnBase, S::AttentionNorm),
                .queryA = {matrix(S::QueryA, 0u, g.queryRank, m.hidden()), rank, g.queryRank},
                .queryBottleneck = {kOneRow, 1, g.queryRank, true, m.normEps(), gain(S::QueryANorm), {.ropeDim = 0}, false, ActivationQuant::None, nullptr, rank},
                .queryB = {matrix(S::QueryB, half * queryWidth, int(queryWidth), g.queryRank), query, int(queryWidth)},
                .queryFinish = {kOneRow, int(s.heads), int(s.dim), true, m.normEps(), nullptr, m.rope(), false, ActivationQuant::None, position, query},
                .rawKV = {matrix(S::KV, 0u, int(s.dim), m.hidden()), key, int(s.dim)},
                .rawFinish = {kOneRow, 1, int(s.dim), true, m.normEps(), gain(S::KVNorm), m.rope(), false, ActivationQuant::FP8NopeBF16Rope, position, key}};
            if (layer_) first.priorFFN = cuda::IngressFFN{.write = writeOf(r, Combined), .sum = sumSource_ ? sum_.channel(r) : PeerPushBinding{}};
            auto *const attention = at(Attention, r, queryWidth);
            cuda::NativeAttentionBinding native{DeviceRowRange::fullyActive(1),
                SparseAttentionArgs{.extent = kOneRow, .heads = int(s.heads), .format = m.kvFormat(), .window = m.window(), .ratio = 0, .topK = 0,
                    .access = CompressedAccess::None, .scale = 1.f / std::sqrt(static_cast<float>(s.dim)), .rope = m.rope(), .positions = position,
                    .query = query, .chunkKV = key, .rawRing = ring, .pool = nullptr, .selected = nullptr, .sinks = sinks, .output = attention,
                    .partial = partial.data() + r * s.partial(), .keyChunks = kDeepSeekV4SparseAttentionChunks},
                RawStoreArgs{kOneRow, m.kvFormat(), m.window(), position, key, ring}, std::nullopt, cuda::NativeAttentionPhase::FixedDecodeProjectionOwnsRaw};
            native.flow = banks + r;
            native.exact = exact;
            // The half of Wo-B is a cut by columns, so the file has no contiguous matrix for it. The dataflow multiplies exact.outputB; this
            // descriptor only names the source for the overlap checks.
            auto wide = matrix(S::AttentionOutputB, 0u, m.hidden(), int(lowWidth));
            const cuda::AttentionOutputPartialBinding last{
                .lowRank = {kOneRow, int(s.groups), g.outputRank, groupWidth, WeightFormat::BF16,
                    static_cast<const std::uint16_t *>(raw(S::AttentionOutputA)->gpu_data_ptr()) + half * lowWidth * std::size_t(groupWidth), attention, at(OutRank, r, lowWidth)},
                .outputWeights = wide, .partial = {at(Out, r, m.hidden()), s.hidden}, .columns = m.hidden(), .codes = {}, .scales = {}, .raw = native.raw,
                .sum = sumSource_ ? sum_.channel(r) : PeerPushBinding{}};
            rows.push_back(cuda::NativeAttentionProgram::preparePreSum(device(), first, native, last, generation_, NativeCoResidencyReservation::none(),
                DecodeAttentionLayout::HopperFlow));
        }
        if (recurrent()) step_.emplace(std::move(rows.front()));
        else if (requests_ > 1)
        {
            const auto wideTable = bank<std::byte>(preWideOf(layer_, requests_), s.rows * cuda::NativeAttentionRowsGrid::kWideTableRowBytes);
            const decode_flow::PreAttentionRowMemory memory{clearedBanks<decode_flow::PreAttentionRowArrivals>(kPreInputs, s.rows, stream),
                bank<decode_flow::PreAttentionRowScratch>(kPreScratch, s.rows).data()};
            pre_.emplace(cuda::NativeAttentionRowsGrid::prepare(device(), rows, memory,
                generation_, NativeCoResidencyReservation::none(), cuda::PreAttentionRowsKind::DraftSeats, seats_ ? &*seats_ : nullptr,
                static_cast<unsigned>(m.blockSize()), wideTable.data(), wideTable.size_bytes(), stream));
        }
        else
        {
            const decode_flow::PreAttentionRowMemory memory{clearedBanks<decode_flow::PreAttentionRowArrivals>(kPreInputs, s.rows, stream),
                bank<decode_flow::PreAttentionRowScratch>(kPreScratch, s.rows).data()};
            pre_.emplace(cuda::NativeAttentionRowsGrid::prepare(device(), rows, memory, generation_, NativeCoResidencyReservation::none(), cuda::PreAttentionRowsKind::DraftBlock, seats_ ? &*seats_ : nullptr));
        }
    }

    /** @return The device table of this participant's part of the experts of this layer, uploaded once per workspace. */
    const DeviceMoEExpertDescriptor *expertTable(const Shape &s, void *stream)
    {
        const auto name = expertsOf(layer_);
        const auto table = bank<DeviceMoEExpertDescriptor>(name, s.experts);
        const auto lease = leases_.back();
        const PersistentWorkspacePublicationKey key{.word0 = workspace_->id(), .word1 = reinterpret_cast<std::uintptr_t>(owner_.get()), .word2 = layer_, .word3 = s.experts};
        const auto published = workspace_->getOrCreatePersistentPublication(name, key, 1, [&](std::size_t slot) -> std::shared_ptr<void> {
            require(slot == 0, "the expert table has one slot");
            std::array<std::vector<DeviceNativeQuantisedMatrixDesc>, kDrafterExpertMatrices> directory;
            for (std::size_t role = 0; role < directory.size(); ++role)
                for (std::size_t e = 0; e < s.experts; ++e) directory[role].push_back(owner_->halves()->expert(layer_, role, int(e)));
            for (std::size_t role = 0; role < directory.size(); ++role)
                for (std::size_t e = 0; e < s.experts; ++e)
                    if (const auto &d = directory[role][e]; !cuda::postAttentionFlowTakes(d))
                        throw std::invalid_argument("DeepSeek-V4 CUDA draft layer " + std::to_string(layer_) + ": matrix " + std::to_string(role) + " of expert " +
                            std::to_string(e) + " does not fit the dataflow (codebook " + std::to_string(d.codebook_id) + ", layout " + std::to_string(d.metadata_layout) +
                            ", payload mod 16 = " + std::to_string(reinterpret_cast<std::uintptr_t>(d.payload) % 16u) + ", exponents mod 16 = " +
                            std::to_string(reinterpret_cast<std::uintptr_t>(d.scales) % 16u) + ")");
            const auto &[gate, up, down] = directory;
            std::vector<DeviceMoEExpertDescriptor> entries(s.experts);
            for (std::size_t e = 0; e < s.experts; ++e)
                entries[e] = {.gate = gate[e], .up = up[e], .down = down[e], .logical_expert_id = int(e), .owner_participant = 0, .local_slot = int(e)};
            TransferEngine::instance().initializeWorkspaceMetadata(*lease, std::as_bytes(std::span{entries}), stream);
            return std::make_shared<const void *>(table.data());
        });
        require(static_cast<bool>(published) && *std::static_pointer_cast<const void *>(published.publication) == table.data(), "the workspace has a foreign expert table");
        return table.data();
    }

    void preparePost(const Shape &s, void *stream)
    {
        const auto &m = owner_->manifest();
        const auto &g = m.block();
        const auto &policy = m.stagePolicy(layer_);
        const auto &halves = *owner_->halves();
        const int middle = g.sharedWidth / int(kHalves), expertMiddle = g.expertWidth / int(kHalves);
        const cuda::StaticExperts experts{expertTable(s, stream)};
        auto *const banks = clearedBanks<decode_flow::PostAttentionBank>(kPostBanks, s.rows, stream);
        const auto scratch = bank<std::byte>(kPostScratch, s.rows * decode_flow::kPostRowScratchBytes);
        const auto logits = bank<float>(kLogits, s.rows * s.experts);
        using F = cuda::FloatingDecodeProjection;
        std::vector<cuda::PackedDecodePostAttentionBinding> rows;
        rows.reserve(s.rows);
        for (std::size_t r = 0; r < s.rows; ++r)
        {
            auto *const bytes = reinterpret_cast<std::int8_t *>(scratch.data() + r * decode_flow::kPostRowScratchBytes);
            auto *const words = reinterpret_cast<float *>(bytes + decode_flow::kPostRowHidden + decode_flow::kPostRowMiddle);
            const std::span hiddenScales{words, decode_flow::kPostRowHidden / 32u}, middleScales{words + hiddenScales.size(), decode_flow::kPostRowMiddle / 32u};
            const std::span gate{middleScales.data() + middleScales.size(), decode_flow::kPostRowShared}, up{gate.data() + gate.size(), decode_flow::kPostRowShared};
            const auto row = [&](Index i, std::size_t width) { return std::span<float>{at(i, r, width), width}; };
            rows.push_back({
                .attention = cuda::ReducedAttentionHCBinding{writeOf(r, Out), {}, {}, sumSource_ ? sum_.channel(r) : PeerPushBinding{}},
                .ffnMix = {F{F::Encoding::FP32, gain(S::HCFFNFn), g.hcMix, g.hcWidth}, at(Mix, r, g.hcMix), g.hcMix},
                .ffnRead = readOf(r, S::HCFFNScale, S::HCFFNBase, S::FFNNorm),
                .router = {.gate = std::span{static_cast<const std::uint16_t *>(raw(S::Router)->gpu_data_ptr()), s.experts * s.hidden}, .experts = g.experts,
                    .topK = g.selectedExperts, .selectionBias = gain(S::RouterBias), .routeScale = g.routeScale, .logits = logits.subspan(r * s.experts, s.experts),
                    .ids = row(RouteIds, s.routes), .weights = row(RouteWeights, s.routes)},
                .runtime = nullptr, .localOwnership = RoutedExpertRowExecutionPolicy::FullyReplicatedLocal, .demand = cuda::DecodeDemandPublication::None,
                .hiddenCodes = {bytes, decode_flow::kPostRowHidden}, .hiddenScales = hiddenScales,
                .routedScratch = cuda::PackedDecodeExpertWorkspace{{bytes + decode_flow::kPostRowHidden, decode_flow::kPostRowMiddle}, middleScales, expertMiddle, policy.routed},
                .shared = cuda::FloatingDecodeSharedExpertBinding{{nullptr, middle, m.hidden()}, {nullptr, middle, m.hidden()}, {nullptr, m.hidden(), middle},
                    DeviceMoEWeightFormat::BF16, policy.shared, gate, up, row(Shared, s.hidden), halves.shared(layer_)},
                .routed = row(Routed, s.hidden), .combined = row(Combined, s.hidden), .terminal = HCWriteArgs{.hidden = m.hidden()},
                .boundary = cuda::DeviceOnlyPostAttention{cuda::NativePrefillLocalOwnership::CompleteReplica}, .flow = banks + r,
                .ffnSum = (sumSource_ && (layer_ + 1u < m.stages() ||
                    (CUDADraftExit::admits(m.hidden(), g.hc) && owner_->global(DrafterGlobalWeight::HCHeadFn).tensor->native_type() == TensorType::FP32)))
                    ? sum_.channel(r) : PeerPushBinding{}, .staticExperts = experts});
        }
        if (requests_ > 1)
        {
            const auto widePost = bank<std::byte>(postWideOf(layer_, requests_), s.rows * 2048u);
            const auto groupedScratch = bank<std::byte>(kPostGroupedScratch,
                cuda::PackedDecodePostAttentionRowsProgram::groupedScratchBytes(static_cast<unsigned>(s.rows)));
            post_.emplace(cuda::PackedDecodePostAttentionRowsProgram::prepare(device(), rows, generation_, NativeCoResidencyReservation::none(),
                widePost.data(), widePost.size_bytes(), stream, groupedScratch.data(), groupedScratch.size_bytes()));
        }
        else post_.emplace(cuda::PackedDecodePostAttentionRowsProgram::prepare(device(), rows, generation_));
    }

    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const std::size_t layer_;
    const std::array<Root, kRoots.size()> a_;
    const Root ring_;
    const std::optional<PreAttentionSeats> seats_;
    const std::optional<InlineSum> sumSource_;
    const LayerPhase phase_;
    const int requests_;
    PeerPushBinding sum_{};
    PreparedStorage storage_;
    DeviceWorkspaceManager *workspace_ = nullptr;
    std::vector<std::shared_ptr<const WorkspaceBufferLease>> leases_;
    std::optional<cuda::NativeAttentionRowsGrid> pre_;  ///< DSpark.
    std::optional<cuda::NativeAttentionProgram> step_;  ///< NextN.
    std::optional<cuda::PackedDecodePostAttentionRowsProgram> post_;
    void *stream_ = nullptr;
    std::uint64_t generation_ = 0;
};

/** @brief Stream update, head mix and head norm behind the last sum of a split drafter, see CUDADeepSeekV4DraftExit.h. */
class DraftExitStage final : public IComputeStage
{
    using G = DrafterGlobalWeight;
    static constexpr std::array kIn{deepseek4::DSPARK_COMBINED, deepseek4::DSPARK_HC_POST, deepseek4::DSPARK_HC_COMB};
    static constexpr std::array kOut{deepseek4::DSPARK_TRUNK, deepseek4::DSPARK_HEAD_RAW, deepseek4::DSPARK_NORMALIZED}; ///< The trunk is also read.
    static constexpr std::array kWeights{G::HCHeadFn, G::HCHeadScale, G::HCHeadBase, G::OutputNorm};
    using Roots = std::array<TensorBase *, kIn.size() + kOut.size() + kWeights.size()>;

public:
    DraftExitStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, int requests = 1, std::optional<InlineSum> sum = std::nullopt)
        : IComputeStage(owner->device()), owner_(std::move(owner)), requests_(requests), sumSource_(std::move(sum)), activations_(bindActivations(arena)), storage_(device(), roots()) {}

    GraphLaunchPreparationPolicy graphLaunchPreparationPolicy() const override { return GraphLaunchPreparationPolicy::CaptureOnly; }
    bool supportsGraphCaptureAfterLaunchPreparation() const override { return true; }
    bool isGraphCapturable() const override { return stream_ != nullptr; }
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::GPU_CUDA; }
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    std::string name() const override { return "deepseek4_cuda_draft_exit"; }
    bool prepareGraphLaunch(IDeviceContext *ctx, void *stream) override
    {
        require(ctx && ctx->deviceId() == device() && reinterpret_cast<std::uintptr_t>(stream) > 2u && !isGraphCaptureActive() && (!stream_ || stream_ == stream),
            "exit lost its original CUDA lane");
        if (stream_)
        {
            storage_.validate();
            if (sumSource_) sumSource_->verify(device(), sum_);
            return true;
        }
        storage_.seal();
        if (sumSource_)
        {
            sum_ = sumSource_->bind(device());
            const std::size_t rows = static_cast<std::size_t>(owner_->manifest().blockSize()) * static_cast<std::size_t>(requests_);
            require(sum_.layout.participants == int(kHalves) && sum_.rank == int(owner_->halves()->half()) && std::size_t(sum_.channels) >= rows,
                "exit inline sum does not cover all draft rows");
        }
        stream_ = stream;
        return true;
    }
    bool execute(IDeviceContext *ctx) override
    {
        require(ctx && ctx->deviceId() == device() && stream_ && isGraphCaptureActive(), "exit requires retained CUDA recording");
        const auto exec = gpuExecution();
        require(exec.nativeStream() == stream_, "exit lost its original CUDA lane");
        storage_.validate();
        if (sumSource_) sumSource_->verify(device(), sum_);
        const auto all = roots();
        const auto values = [&](std::size_t i) { return static_cast<float *>(all[i]->gpu_data_ptr()); };
        for (std::size_t i = 0; i <= kIn.size(); ++i) exec.requirePreparedInput(all[i]);
        for (std::size_t i = kIn.size() + kOut.size(); i < all.size(); ++i) exec.requirePreparedInput(all[i]);
        for (std::size_t i = kIn.size(); i < kIn.size() + kOut.size(); ++i) exec.requirePreparedOutput(all[i]);
        const auto &m = owner_->manifest();
        recordCUDADraftExit({.rows = m.blockSize() * requests_, .block = values(0), .post = values(1), .comb = values(2), .trunk = values(3), .mixer = values(6), .scale = values(7),
            .base = values(8), .gain = values(9), .normEps = m.normEps(), .hcEps = m.block().hcEps, .outputEps = m.normEps(), .raw = values(4), .normalized = values(5),
            .sum = sumSource_ ? sum_ : PeerPushBinding{}}, stream_);
        for (std::size_t i = kIn.size(); i < kIn.size() + kOut.size(); ++i) exec.publish(all[i]);
        return true;
    }
    StageBufferContract bufferContract() const override
    {
        auto out = StageBufferContract::build().addInOut(kOut[0], "FP32").addOutput(kOut[1], "FP32").addOutput(kOut[2], "FP32");
        for (const auto id : kIn) out.addInput(id, "FP32");
        for (const auto role : kWeights) out.addWeight(owner_->global(role).tensor);
        return out;
    }
    std::uint64_t graphCaptureVariantSignature() const override
    {
        storage_.validateIfSealed();
        if (stream_ && sumSource_) sumSource_->verify(device(), sum_);
        std::uint64_t h = 1469598103934665603ULL;
        const auto mix = [&](std::uint64_t v) { h = (h ^ v) * 1099511628211ULL; };
        mix(reinterpret_cast<std::uintptr_t>(owner_.get()));
        mix(static_cast<std::uint64_t>(requests_));
        mix(reinterpret_cast<std::uintptr_t>(sum_.endpoints));
        for (auto *t : roots()) { mix(reinterpret_cast<std::uintptr_t>(t)); mix(reinterpret_cast<std::uintptr_t>(t->gpu_data_ptr())); }
        return h ? h : 1;
    }

protected:
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }

private:
    std::array<Root, kIn.size() + kOut.size()> bindActivations(BufferArena &arena) const
    {
        const auto &m = owner_->manifest();
        const auto rows = static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(requests_), hidden = static_cast<std::size_t>(m.hidden()), hc = static_cast<std::size_t>(m.block().hc);
        const std::array<std::size_t, kIn.size() + kOut.size()> cells{rows * hidden, rows * hc, rows * hc * hc, rows * hc * hidden, rows * hidden, rows * hidden};
        std::array<Root, kIn.size() + kOut.size()> out;
        for (std::size_t i = 0; i < out.size(); ++i)
        {
            out[i] = arena.getSharedTensor(i < kIn.size() ? kIn[i] : kOut[i - kIn.size()]);
            require(out[i] && !out[i]->is_view() && out[i]->gpu_data_ptr() && out[i]->current_device() == device() && out[i]->native_type() == TensorType::FP32 &&
                out[i]->size_bytes() >= cells[i] * sizeof(float), "exit is missing an activation root");
        }
        return out;
    }
    Roots roots() const
    {
        Roots all{};
        auto to = std::transform(activations_.begin(), activations_.end(), all.begin(), [](const Root &r) { return r.get(); });
        std::transform(kWeights.begin(), kWeights.end(), to, [&](G role) { return owner_->global(role).tensor; });
        return all;
    }
    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const int requests_;
    const std::optional<InlineSum> sumSource_;
    PeerPushBinding sum_{};
    const std::array<Root, kIn.size() + kOut.size()> activations_;
    PreparedStorage storage_;
    void *stream_ = nullptr;
};
#endif
} // namespace

bool DSparkCUDADraftLayer::admits(const DeepSeekV4DrafterManifest &m)
{
    const auto &g = m.block();
    if (!hasDrafterHalves(m) || m.blockSize() < 1 || (m.method() == DrafterMethod::LearnedNextN && (m.blockSize() != 1 || m.stages() != 1)) || unsigned(m.blockSize()) > decode_flow::PreAttentionRowsSchedule::kMaxRows || g.heads != 64 || g.hc != 4 ||
        g.outputGroups != 8 || g.experts != int(decode_flow::PostAttentionBank::kExperts) || g.selectedExperts != int(decode_flow::PostAttentionBank::kRoutes) ||
        g.expertWidth != 2048 || m.window() != 128) return false;
    for (std::size_t layer = 0; layer < m.stages(); ++layer)
    {
        const auto type = [&](S role) { return ggufToTensorType(m.stage(layer, role).tensor.type); };
        if (type(S::HCAttnFn) != TensorType::FP32 || type(S::HCFFNFn) != TensorType::FP32 || type(S::Router) != TensorType::BF16) return false;
    }
    return true;
}

WorkspaceRequirements DSparkCUDADraftLayer::quoteWorkspace(const DeepSeekV4DrafterManifest &m, std::size_t layer, int maxRequests)
{
#ifdef HAVE_CUDA
    require(layer < m.stages() && maxRequests > 0, "foreign draft layer");
    const Shape s(m, maxRequests);
    WorkspaceRequirements out;
    const auto add = [&](const std::string &name, std::size_t bytes, WorkspaceContentLifetime lifetime) {
        out.buffers.emplace_back(name, bytes, 256u, true, WorkspaceExecutionRegime::Any, lifetime);
    };
    using L = WorkspaceContentLifetime;
    // Banks carry the number of their last launch, so no other graph may write there. The layers run one after the other and share them.
    add(kPreBanks, s.rows * sizeof(decode_flow::PreAttentionBank), L::SerialGraphFamily);
    if (m.method() != DrafterMethod::LearnedNextN)
    {
        add(kPreInputs, s.rows * sizeof(decode_flow::PreAttentionRowArrivals), L::SerialGraphFamily);
        add(kPreScratch, s.rows * sizeof(decode_flow::PreAttentionRowScratch), L::ParticipantExecution);
    }
    add(kPostBanks, s.rows * sizeof(decode_flow::PostAttentionBank), L::SerialGraphFamily);
    add(expertsOf(layer), s.experts * sizeof(DeviceMoEExpertDescriptor), L::SerialGraphFamily);
    add(kPartial, s.rows * s.partial() * sizeof(float), L::ParticipantExecution);
    add(kPostScratch, s.rows * decode_flow::kPostRowScratchBytes, L::ParticipantExecution);
    add(kLogits, s.rows * s.experts * sizeof(float), L::ParticipantExecution);
    if (maxRequests > 1)
    {
        for (int req = 2; req <= maxRequests; ++req)
        {
            const std::size_t reqRows = static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(req);
            add(preWideOf(layer, req), reqRows * cuda::NativeAttentionRowsGrid::kWideTableRowBytes, L::SerialGraphFamily);
            add(postWideOf(layer, req), reqRows * 2048u, L::SerialGraphFamily);
        }
        add(kPostGroupedScratch, cuda::PackedDecodePostAttentionRowsProgram::groupedScratchBytes(static_cast<unsigned>(s.rows)), L::ParticipantExecution);
    }
    return out;
#else
    (void)m; (void)layer;
    throw std::invalid_argument("DeepSeek-V4 CUDA draft layer needs a CUDA build");
#endif
}

std::unique_ptr<IComputeStage> DSparkCUDADraftLayer::makeStage(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, std::size_t layer, InlineSum sum, std::optional<PreAttentionSeats> seats)
{
#ifdef HAVE_CUDA
    require(owner && owner->device().is_cuda() && owner->halves() && arena.isAllocated() && layer < owner->manifest().stages() && admits(owner->manifest()),
        "requires a prepared drafter with FP8 halves");
    const bool nextn = owner->manifest().method() == DrafterMethod::LearnedNextN;
    require(!seats || (!nextn && seats->seat && seats->ring), "seat-indexed draft layer requires a DSpark block with seat word and ring");
    const auto device = owner->device();
    std::vector<const void *> addresses;
    const auto root = [&](B id) {
        auto t = arena.getSharedTensor(id);
        require(t && !t->is_view() && t->gpu_data_ptr() && t->current_device() == device, "missing activation root");
        require(std::find(addresses.begin(), addresses.end(), t->gpu_data_ptr()) == addresses.end(), "activation roots alias");
        addresses.push_back(t->gpu_data_ptr());
        return t;
    };
    std::array<Root, kRoots.size()> a;
    std::transform(kRoots.begin(), kRoots.end(), a.begin(), root);
    Root ring;
    if (!seats) ring = root(nextn ? deepseek4::NEXTN_PENDING_RAW : deepseek4::DSPARK_RING);
    for (const auto role : kRaw)
    {
        const auto &w = owner->stage(layer, role);
        require(w.tensor && w.immutable && w.tensor->gpu_data_ptr() && w.tensor->current_device() == device &&
            w.tensor->native_type() == rawFormat(role), "missing original immutable weight");
    }
    return std::make_unique<DraftLayer>(std::move(owner), layer, std::move(a), std::move(ring), std::move(sum), seats);
#else
    (void)owner; (void)arena; (void)layer; (void)sum; (void)seats;
    throw std::invalid_argument("DeepSeek-V4 CUDA draft layer needs a CUDA build");
#endif
}

std::vector<std::pair<std::string, std::unique_ptr<IComputeStage>>> DSparkCUDADraftLayer::makeBatchedStages(
    std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, BufferArena &arena, std::size_t layer,
    DraftTensorParallel split, PreAttentionSeats seats, int requests, const std::string &prefix)
{
#ifdef HAVE_CUDA
    require(owner && owner->device().is_cuda() && owner->halves() && arena.isAllocated() && layer < owner->manifest().stages() &&
        admits(owner->manifest()) && split.communicator && seats.seat && seats.ring && requests > 1 &&
        requests <= std::max(1, static_cast<int>(serving_step::kMaxBodyRows / static_cast<std::uint32_t>(owner->manifest().blockSize()))),
        "batched draft layer requires prepared halves, communicator, serving seats and admitted request count");
    const auto device = owner->device();
    const auto &m = owner->manifest();
    std::vector<const void *> addresses;
    const auto root = [&](B id) {
        auto t = arena.getSharedTensor(id);
        require(t && !t->is_view() && t->gpu_data_ptr() && t->current_device() == device, "missing activation root");
        require(std::find(addresses.begin(), addresses.end(), t->gpu_data_ptr()) == addresses.end(), "activation roots alias");
        addresses.push_back(t->gpu_data_ptr());
        return t;
    };
    std::array<Root, kRoots.size()> a;
    std::transform(kRoots.begin(), kRoots.end(), a.begin(), root);
    for (const auto role : kRaw)
    {
        const auto &w = owner->stage(layer, role);
        require(w.tensor && w.immutable && w.tensor->gpu_data_ptr() && w.tensor->current_device() == device &&
            w.tensor->native_type() == rawFormat(role), "missing original immutable weight");
    }
    const std::size_t totalRows = static_cast<std::size_t>(m.blockSize()) * static_cast<std::size_t>(requests);
    const std::size_t count = totalRows * static_cast<std::size_t>(m.hidden());
    std::vector<std::pair<std::string, std::unique_ptr<IComputeStage>>> out;
    if (split.communicator->hasRankOrderedPeerPush() && totalRows <= split.communicator->inlinePeerPushChannels())
    {
        out.emplace_back(prefix, std::make_unique<DraftLayer>(owner, layer, std::move(a), Root{},
            InlineSum::between(*split.communicator, split.participant), seats, LayerPhase::Both, requests));
        return out;
    }
    out.emplace_back(prefix + ".pre", std::make_unique<DraftLayer>(owner, layer, a, Root{}, std::nullopt, seats, LayerPhase::Pre, requests));
    {
        TPAllreduceStage::Params sum;
        sum.device_id = device;
        sum.tp_ctx = split.communicator;
        sum.tensor = a[Out].get();
        sum.count = count;
        sum.stage_name = prefix + ".attn_sum";
        sum.precision = "fp32";
        sum.arithmetic_policy = TPAllreduceArithmeticPolicy::CanonicalRankOrder;
        sum.tensor_buffer_id = deepseek4::DSPARK_OUT;
        sum.sideband_device_index = split.participant;
        out.emplace_back(sum.stage_name, std::make_unique<TPAllreduceStage>(sum));
    }
    out.emplace_back(prefix + ".post", std::make_unique<DraftLayer>(owner, layer, a, Root{}, std::nullopt, seats, LayerPhase::Post, requests));
    if (layer + 1u < m.stages())
    {
        TPAllreduceStage::Params sum;
        sum.device_id = device;
        sum.tp_ctx = split.communicator;
        sum.tensor = a[Combined].get();
        sum.count = count;
        sum.stage_name = prefix + ".ffn_sum";
        sum.precision = "fp32";
        sum.arithmetic_policy = TPAllreduceArithmeticPolicy::CanonicalRankOrder;
        sum.tensor_buffer_id = deepseek4::DSPARK_COMBINED;
        sum.sideband_device_index = split.participant;
        out.emplace_back(sum.stage_name, std::make_unique<TPAllreduceStage>(sum));
    }
    return out;
#else
    (void)owner; (void)arena; (void)layer; (void)split; (void)seats; (void)requests; (void)prefix;
    throw std::invalid_argument("DeepSeek-V4 CUDA draft layer needs a CUDA build");
#endif
}

std::vector<std::pair<std::string, std::unique_ptr<IComputeStage>>> DSparkCUDADraftLayer::makeCompletion(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    BufferArena &arena, DraftTensorParallel split, const std::string &prefix, int requests)
{
    require(owner && split.communicator && requests > 0, "a split drafter needs the communicator of its participants");
    const auto &m = owner->manifest();
    const auto &g = m.block();
    const auto device = owner->device();
    const int rows = m.blockSize() * requests, hc = g.hc, hidden = m.hidden();
    const auto f = [&](B id) { return FloatBinding(*arena.getSharedTensor(id), id); };
    const auto combined = f(deepseek4::DSPARK_COMBINED), trunk = f(deepseek4::DSPARK_TRUNK);
    std::vector<std::pair<std::string, std::unique_ptr<IComputeStage>>> out;
#ifdef HAVE_CUDA
    const bool exitAdmitted = CUDADraftExit::admits(hidden, hc) && owner->global(DrafterGlobalWeight::HCHeadFn).tensor->native_type() == TensorType::FP32;
    const bool inlineExitSum = exitAdmitted && split.communicator->hasRankOrderedPeerPush() &&
        static_cast<std::size_t>(rows) <= split.communicator->inlinePeerPushChannels();
    if (inlineExitSum)
    {
        out.emplace_back(prefix + ".exit", std::make_unique<DraftExitStage>(
            std::move(owner), arena, requests, InlineSum::between(*split.communicator, split.participant)));
        return out;
    }
#endif
    TPAllreduceStage::Params sum;
    sum.device_id = device;
    sum.tp_ctx = split.communicator;
    sum.tensor = combined.tensor;
    sum.count = static_cast<std::size_t>(rows) * hidden;
    sum.stage_name = prefix + ".ffn_sum";
    sum.precision = "fp32";
    sum.arithmetic_policy = TPAllreduceArithmeticPolicy::CanonicalRankOrder;
    sum.tensor_buffer_id = deepseek4::DSPARK_COMBINED;
    sum.sideband_device_index = split.participant;
    out.emplace_back(sum.stage_name, std::make_unique<TPAllreduceStage>(sum));
#ifdef HAVE_CUDA
    if (exitAdmitted)
    {
        out.emplace_back(prefix + ".exit", std::make_unique<DraftExitStage>(std::move(owner), arena, requests));
        return out;
    }
#endif
    using Ops = DeepSeekV4PrimitiveStage;
    using G = DrafterGlobalWeight;
    const auto w = [&](G role) { return ImmutableWeightBinding(*owner->global(role).tensor); };
    const auto primitive = [&](const char *name, Ops::Operation op) {
        out.emplace_back(prefix + name, std::make_unique<Ops>(Ops::Params{.device_id = device, .rows = {rows, std::nullopt}, .operation = std::move(op)}));
    };
    primitive(".streams", Ops::HCWrite{hc, hidden, combined, f(deepseek4::DSPARK_HC_POST), f(deepseek4::DSPARK_HC_COMB), trunk, trunk});
    primitive(".head_mix", Ops::GroupedProjection{1, hc, g.hcWidth, DeepSeekV4NativeWeightBinding(*owner->global(G::HCHeadFn).tensor), trunk, f(deepseek4::DSPARK_HEAD_MIX)});
    primitive(".head_norm", Ops::HCRead{.hc = hc, .hidden = hidden, .head = true, .normEps = m.normEps(), .hcEps = g.hcEps, .outputEps = m.normEps(),
        .sinkhornIters = g.sinkhornIterations, .trunk = trunk, .mixes = f(deepseek4::DSPARK_HEAD_MIX), .scale = w(G::HCHeadScale), .base = w(G::HCHeadBase),
        .gain = w(G::OutputNorm), .mixed = f(deepseek4::DSPARK_HEAD_RAW), .output = f(deepseek4::DSPARK_NORMALIZED), .post = std::nullopt, .comb = std::nullopt});
    return out;
}
} // namespace llaminar2::deepseek4
