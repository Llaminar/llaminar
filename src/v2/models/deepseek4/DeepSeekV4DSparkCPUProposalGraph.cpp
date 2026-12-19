/**
 * @file DeepSeekV4DSparkCPUProposalGraph.cpp
 * @brief Compose CPU draft ingress and ordered Markov publication over the original native graph.
 *
 * Each row's actual sampled token is the next W1 predecessor. Shared Markov
 * and support scratch retire before that lookup can start.
 */
#include "DeepSeekV4DSparkCPUProposalGraph.h"

#include "DeepSeekV4DSparkCPUExactProjectionStage.h"
#include "execution/compute_stages/stages/EmbeddingStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "kernels/common/SamplingMath.h"
#include "kernels/cpu/sampling/CPUSamplerPrimitives.h"
#include "kernels/deepseek4/DeepSeekV4DSparkVerification.h"
#include "memory/BufferArena.h"
#include "tensors/Tensors.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using G = DSparkGlobalWeight;
using Ops = DeepSeekV4PrimitiveStage;
using Sidecar = DeepSeekV4DSparkPreparedSidecar;

/** @brief Report a broken proposal contract without selecting another execution law. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 DSpark CPU proposal: ") + why);
}

/** @brief Authenticate the same immutable law for cold workspace and graph lowering. */
void checkPolicy(const DeepSeekV4DSparkManifest &m, DSparkDraftHeadPolicy p)
{
    require(p.topK > 0 && p.topK <= m.block().vocab && p.topK <= sampling_math::kMaxTopK &&
        (p.selection == DSparkDraftSelection::Greedy ? p.topK == 1 && p.topP == 1.f && p.temperature == 0.f :
            p.selection == DSparkDraftSelection::Stochastic && std::isfinite(p.temperature) && p.temperature > 0.f &&
            p.topP > 0.f && p.topP <= 1.f), "invalid fixed sampling policy");
}

/** @brief Bind only original admitted arena roots on this CPU. */
TensorBase &root(const BufferArena &arena, BufferId id, DeviceId device)
{
    auto *t = dynamic_cast<TensorBase *>(arena.getTensor(id));
    require(t && t->home_device() == device && t->raw_data() && !t->is_view() && t->transferStorageOwner() == t,
        "missing original CPU arena root");
    return *t;
}

/** @brief Publish the fixed block of one sampled anchor followed by noise, not padding. */
class DraftIngress final : public IComputeStage
{
public:
    /** @brief Pin the target vocabulary roots and read frontier/anchor only at execution. */
    DraftIngress(std::shared_ptr<const Sidecar> owner, DSparkCPUProposalControl control, const BufferArena &arena,
        std::shared_ptr<TensorBase> embedding, std::shared_ptr<TensorBase> head)
        : IComputeStage(owner->device()), owner_(std::move(owner)), control_(control),
          ids_(root(arena, B::DSPARK_BLOCK_IDS, device())), positions_(root(arena, B::DSPARK_POSITIONS, device())),
          vocabulary_{std::move(embedding), std::move(head)} {}

    /** @brief Materialize only the exact live draft rows on the original CPU participant. */
    bool execute(IDeviceContext *ctx) override
    {
        if (!ensureContext(ctx, "DSpark draft ingress")) return false;
        const auto &m = owner_->manifest();
        const int frontier = *control_.position, anchor = *control_.anchor, rows = m.blockSize();
        require(frontier > 0 && frontier <= m.contextLimit() - rows && anchor >= 0 && anchor < m.block().vocab,
            "invalid original anchor or committed position");
        auto *ids = static_cast<std::int32_t *>(ids_.raw_mutable_data());
        auto *positions = static_cast<std::int32_t *>(positions_.raw_mutable_data());
        for (int r = 0; r < rows; ++r)
        {
            ids[r] = r ? m.noiseToken() : anchor;
            positions[r] = frontier + r;
        }
        return true;
    }
    /** @return Native draft preparation stage category. */
    ComputeStageType type() const override { return ComputeStageType::MTP_VERIFIER_PREPARATION; }
    /** @return Named ingress edge into the original embedding stage. */
    std::string name() const override { return "dspark_block_inputs"; }
    /** @return Only the owner CPU can consume these host controls. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::CPU; }
    /** @return Arena roots changed by this ingress. */
    StageBufferContract bufferContract() const override
    { return StageBufferContract::build().addOutput(B::DSPARK_BLOCK_IDS, "INT32").addOutput(B::DSPARK_POSITIONS, "INT32"); }
protected:
    /** @return No observations of live host control cells. */
    StageDumpInfo buildDumpInfoImpl() const override { return {}; }
private:
    std::shared_ptr<const Sidecar> owner_;
    DSparkCPUProposalControl control_;
    TensorBase &ids_, &positions_;
    std::array<std::shared_ptr<TensorBase>, 2> vocabulary_; ///< Original target leases, not new tensor payloads.
};

/** @brief Declare the exact arena read edge for a token cell borrowed by the native embedding. */
class DraftEmbeddingStage final : public EmbeddingStage
{
public:
    /** @brief Bind original table/row parameters and the producing arena root, if any. */
    DraftEmbeddingStage(Params p, std::optional<BufferId> tokenRoot) : EmbeddingStage(std::move(p)), tokenRoot_(tokenRoot) {}
    /** @return Include the ingress or previous proposal publication in the arena contract. */
    StageBufferContract bufferContract() const override
    {
        auto c = EmbeddingStage::bufferContract();
        if (tokenRoot_) c.addInput(*tokenRoot_, "INT32");
        return c;
    }
private:
    std::optional<BufferId> tokenRoot_; ///< The first Markov lookup instead borrows the external request anchor.
};

/** @return One of the manifest-supported native confidence matrix formats. */
WeightFormat confidenceFormat(TensorType type)
{
    switch (type)
    {
    case TensorType::FP32: return WeightFormat::FP32;
    case TensorType::BF16: return WeightFormat::BF16;
    case TensorType::Q8_0: return WeightFormat::Q8_0;
    default: throw std::invalid_argument("DeepSeek-V4 DSpark confidence has unsupported source format");
    }
}

/** @brief Join the residual head, exact W2 bias, confidence projection and one native proposal draw. */
class DraftPublication final : public IComputeStage
{
public:
    /** @brief Bind one immutable row and its preallocated proposal/compact scratch. */
    DraftPublication(std::shared_ptr<const Sidecar> owner, const BufferArena &arena, DSparkCPUProposalControl control,
        DSparkDraftHeadPolicy policy, int row, int supportStride)
        : IComputeStage(owner->device()), owner_(std::move(owner)), control_(control), policy_(policy), row_(row),
          supportStride_(supportStride),
          preNorm_(f(arena, B::DSPARK_HEAD_RAW)), logits_(f(arena, B::DSPARK_LOGITS)), embedding_(f(arena, B::DSPARK_MARKOV_W1)),
          bias_(f(arena, B::DSPARK_MARKOV_BIAS)), confidenceInput_(f(arena, B::DSPARK_CONF_INPUT)),
          confidence_(f(arena, B::DSPARK_CONFIDENCE)), values_(f(arena, B::DSPARK_TOPK_VALS)), probs_(f(arena, B::DSPARK_PROBABILITY)),
          topIds_(i(arena, B::DSPARK_TOPK_IDS)), support_(i(arena, B::DSPARK_SUPPORT)), proposals_(i(arena, B::DSPARK_PROPOSALS)),
          confidenceWeight_(*owner_->global(G::Confidence).tensor), type_(confidenceFormat(confidenceWeight_.native_type())),
          projection_(createCPUDeepSeekV4Kernels())
    { require(confidenceWeight_.raw_data(), "missing CPU confidence matrix"); }

    /** @brief Publish q and raw confidence, then the realized predecessor; no workspace allocation. */
    bool execute(IDeviceContext *ctx) override
    {
        if (!ensureContext(ctx, "DSpark draft publication")) return false;
        const auto &m = owner_->manifest();
        const int hidden = m.hidden(), rank = m.markovRank(), vocab = m.block().vocab, k = policy_.topK;
        auto *logits = logits_ + static_cast<std::size_t>(row_) * vocab;
        for (int t = 0; t < vocab; ++t) logits[t] += bias_[t];
        std::copy_n(preNorm_ + static_cast<std::size_t>(row_) * hidden, hidden, confidenceInput_);
        std::copy_n(embedding_, rank, confidenceInput_ + hidden);
        projection_->groupedProjection({.extent = {.rows = 1}, .groups = 1, .rank = 1, .groupWidth = hidden + rank,
            .format = type_, .weight = confidenceWeight_.raw_data(), .input = confidenceInput_, .output = confidence_ + row_}, nullptr);
        // The two cold laws share backing but not their live support.
        // Greedy publishes just slot zero at the same physical row pitch.
        auto *ids = support_ + static_cast<std::size_t>(row_) * supportStride_;
        auto *probs = probs_ + static_cast<std::size_t>(row_) * supportStride_;
        const int count = cpu_sampling::select_topk(logits, vocab, k, values_, topIds_);
        require(count > 0 && std::isfinite(values_[0]), "proposal produced no finite support");
        if (policy_.selection == DSparkDraftSelection::Greedy)
        {
            *ids = topIds_[0]; *probs = 1.f; proposals_[row_] = topIds_[0];
            return true;
        }
        std::fill_n(ids, k, -1);
        std::fill_n(probs, k, 0.f);
        require(sampling_math::build_topk_topp_distribution_from_sorted(values_, topIds_, count,
            policy_.topP, policy_.temperature, ids, probs, values_ + k) > 0, "proposal distribution is empty");
        const auto draw = sampling_math::mtp_spec_threshold_from_seed(*control_.seed ^ kDSparkMarkovRNGDomain,
            *control_.position + row_, 0);
        const auto token = sampleDSparkProbabilityRow(DSparkProbabilityRow::compact(ids, probs, k, vocab), draw);
        require(token >= 0, "proposal published an invalid predecessor");
        proposals_[row_] = token;
        return true;
    }
    /** @return Native draft sampling event family. */
    ComputeStageType type() const override { return ComputeStageType::MTP_DRAFT_TOKEN_PUBLICATION; }
    /** @return Ordered confidence and proposal publication node. */
    std::string name() const override { return "dspark_markov_confidence_and_draw"; }
    /** @return Only the original CPU is admitted. */
    bool supportsBackend(ComputeBackendType b) const override { return b == ComputeBackendType::CPU; }
    /** @return Exact touched arena roles, with row extents supplied by the immutable stage index. */
    StageBufferContract bufferContract() const override
    {
        auto c = StageBufferContract::build().addInput(B::DSPARK_HEAD_RAW, "FP32").addInput(B::DSPARK_MARKOV_BIAS, "FP32")
            .addInput(B::DSPARK_MARKOV_W1, "FP32").addPreallocatedInOut(B::DSPARK_LOGITS, "FP32")
            .addOutput(B::DSPARK_CONF_INPUT, "FP32").addOutput(B::DSPARK_CONFIDENCE, "FP32")
            .addOutput(B::DSPARK_TOPK_VALS, "FP32").addOutput(B::DSPARK_TOPK_IDS, "INT32")
            .addOutput(B::DSPARK_SUPPORT, "INT32").addOutput(B::DSPARK_PROBABILITY, "FP32").addOutput(B::DSPARK_PROPOSALS, "INT32");
        c.addWeight(&confidenceWeight_);
        return c;
    }
protected:
    /** @return The static proposal row and support width; no live sampler state. */
    StageDumpInfo buildDumpInfoImpl() const override
    {
        StageDumpInfo result;
        result.addScalarInt("block_row", row_);
        result.addScalarInt("support_slots", policy_.topK);
        return result;
    }
private:
    /** @return Exact previously validated FP32 root address. */
    float *f(const BufferArena &arena, B id) const { return static_cast<float *>(root(arena, id, device()).raw_mutable_data()); }
    /** @return Exact previously validated INT32 root address. */
    std::int32_t *i(const BufferArena &arena, B id) const
    { return static_cast<std::int32_t *>(root(arena, id, device()).raw_mutable_data()); }
    std::shared_ptr<const Sidecar> owner_;
    DSparkCPUProposalControl control_;
    DSparkDraftHeadPolicy policy_;
    int row_, supportStride_;
    float *preNorm_, *logits_, *embedding_, *bias_, *confidenceInput_, *confidence_, *values_, *probs_;
    std::int32_t *topIds_, *support_, *proposals_;
    TensorBase &confidenceWeight_;
    WeightFormat type_;
    std::unique_ptr<IDeepSeekV4Kernels> projection_; ///< Cold native CPU primitive bundle.
};
} // namespace

std::array<GraphArenaStorageEntry, 13> makeDSparkCPUProposalWorkspace(
    const DeepSeekV4DSparkManifest &m, DeviceId device, int supportCapacity)
{
    require(device.is_cpu() && device.is_valid(), "workspace requires its original CPU participant");
    require(supportCapacity > 0 && supportCapacity <= m.block().vocab && supportCapacity <= sampling_math::kMaxTopK,
        "workspace compact support is outside its admitted vocabulary");
    const auto make = [&](B id, int rows, int width, BufferTensorType type, BufferRole role) -> GraphArenaStorageEntry {
        return {id, {.name = bufferIdName(id), .role = role, .shape = {static_cast<std::size_t>(rows), static_cast<std::size_t>(width)},
            .tensor_type = type, .device = device}};
    };
    const int rows = m.blockSize(), hidden = m.hidden(), vocab = m.block().vocab, rank = m.markovRank(), k = supportCapacity;
    using T = BufferTensorType;
    using R = BufferRole;
    return {make(B::DSPARK_BLOCK_IDS, rows, 1, T::INT32, R::SCRATCH), make(B::DSPARK_EMBEDDING, rows, hidden, T::FP32, R::SCRATCH),
        make(B::DSPARK_HEAD_RAW, rows, hidden, T::FP32, R::SCRATCH), make(B::DSPARK_LOGITS, rows, vocab, T::FP32, R::SCRATCH),
        make(B::DSPARK_MARKOV_W1, 1, rank, T::FP32, R::SCRATCH), make(B::DSPARK_MARKOV_BIAS, 1, vocab, T::FP32, R::SCRATCH),
        make(B::DSPARK_CONF_INPUT, 1, hidden + rank, T::FP32, R::SCRATCH), make(B::DSPARK_TOPK_VALS, 1, 2 * k, T::FP32, R::SCRATCH),
        make(B::DSPARK_TOPK_IDS, 1, k, T::INT32, R::SCRATCH), make(B::DSPARK_CONFIDENCE, rows, 1, T::FP32, R::OUTPUT),
        make(B::DSPARK_SUPPORT, rows, k, T::INT32, R::OUTPUT), make(B::DSPARK_PROPOSALS, rows, 1, T::INT32, R::OUTPUT),
        make(B::DSPARK_PROBABILITY, rows, k, T::FP32, R::OUTPUT)};
}

ComputeGraph DSparkCPUProposalGraph::build(std::shared_ptr<const Sidecar> owner, const FrozenModelWeightSet &target,
    DSparkCPUProposalControl control, DSparkDraftHeadPolicy policy, const BufferArena &arena)
{
    require(owner && control.position && control.anchor && (policy.selection == DSparkDraftSelection::Greedy || control.seed) &&
        arena.isAllocated(), "missing original owner, host controller or materialized arena");
    const auto device = owner->device();
    const auto &m = owner->manifest();
    const auto &g = m.block();
    auto &targetStore = *owner->target_store_;
    auto &draftStore = *owner->manager_->preparedWeightStore();
    checkPolicy(m, policy);
    target.validateForGraph();
    require(target.physicalMemoryOwner() == PhysicalMemoryOwner::PrimaryModelWeights &&
        target.strategy().model_id == targetStore.modelId() && targetStore.modelId() != draftStore.modelId(),
        "target vocabulary must belong to this pair's original prepared store");
    const auto original = [&](G role, WeightRole purpose) -> const WeightBinding & {
        const auto &source = m.global(role).tensor;
        const auto *binding = target.optionalLayerForDevice(-1, source.name, device);
        require(binding && binding->tensor && binding->tensor_owner && binding->tensor == binding->tensor_owner.get() &&
            binding->immutable && binding->identity.model_id == targetStore.modelId() && binding->identity.role == purpose &&
            binding->tensor->shape() == source.dimensions && binding->tensor->native_type() == ggufToTensorType(source.type),
            "unprepared or mismatched original target vocabulary tensor");
        return *binding;
    };
    const auto &embedding = original(G::TargetEmbedding, WeightRole::Embedding);
    const auto &head = original(G::TargetOutput, WeightRole::LMHead);
    const auto &w1 = owner->global(G::MarkovInput), &w2 = owner->global(G::MarkovOutput);
    require(embedding.tensor->raw_data() && w1.tensor->raw_data(), "native CPU lookup roots must be resident");
    const auto supportStride = arena.getCols(B::DSPARK_SUPPORT);
    require(supportStride > 0 && supportStride <= static_cast<std::size_t>(sampling_math::kMaxTopK) &&
        (policy.selection == DSparkDraftSelection::Greedy || supportStride == static_cast<std::size_t>(policy.topK)),
        "authored stochastic q must own the complete admitted compact row stride");
    for (const auto &[id, spec] : makeDSparkCPUProposalWorkspace(m, device, static_cast<int>(supportStride)))
    {
        const auto &t = root(arena, id, device);
        const auto type = spec.tensor_type == BufferTensorType::FP32 ? TensorType::FP32 : TensorType::INT32;
        require(t.shape() == spec.shape && t.native_type() == type && t.size_bytes() == spec.sizeBytes(),
            "original CPU proposal workspace extent changed after admission");
    }
    const auto f = [&](B id) { return Qwen4ExpFloatBinding(root(arena, id, device), id); };
    const auto ids = [&](B id) { return static_cast<const std::int32_t *>(root(arena, id, device).raw_data()); };
    const auto embed = f(B::DSPARK_EMBEDDING), trunk = f(B::DSPARK_TRUNK);
    const auto mixes = f(B::DSPARK_HC_MIX), mixed = f(B::DSPARK_HEAD_RAW), norm = f(B::DSPARK_NORMALIZED);
    const auto logits = f(B::DSPARK_LOGITS), w1row = f(B::DSPARK_MARKOV_W1), bias = f(B::DSPARK_MARKOV_BIAS);
    const int rows = m.blockSize(), hidden = m.hidden(), rank = m.markovRank();
    ComputeGraph graph;
    const auto add = [&](std::string name, std::unique_ptr<IComputeStage> stage, const std::string &predecessor = {}) {
        graph.addNode(name, std::move(stage), device);
        if (!predecessor.empty()) graph.addDependency(name, predecessor);
        return name;
    };
    const auto prim = [&](const char *name, Ops::Operation op, const std::string &predecessor) {
        return add(name, std::make_unique<Ops>(Ops::Params{
            .device_id = device, .rows = {rows, std::nullopt}, .operation = std::move(op)}), predecessor);
    };
    const auto projection = [&](std::string name, const WeightBinding &w, PreparedWeightStore &store,
        int count, int k, Qwen4ExpFloatBinding from, Qwen4ExpFloatBinding into, const std::string &predecessor) {
        require(w.prepared && w.prepared->binding_id == w.binding_id && w.prepared->device == device && store.gemmKernel(*w.prepared),
            "native LM/Markov projection requires its original prepared handle");
        return add(std::move(name), std::make_unique<DSparkCPUExactProjectionStage>(GEMMStage::Params{
            .device_id = device, .A = from.tensor, .B = w.tensor, .C = into.tensor, .m = count, .n = g.vocab, .k = k,
            .a_buffer_id = from.buffer, .c_buffer_id = into.buffer, .prepared_ref = w.prepared, .prepared_store = &store}, owner), predecessor);
    };
    const auto lookup = [&](std::string name, const WeightBinding &table, const std::int32_t *tokens, int count, int width,
        Qwen4ExpFloatBinding dest, std::optional<B> tokenRoot, const std::string &predecessor) {
        return add(std::move(name), std::make_unique<DraftEmbeddingStage>(EmbeddingStage::Params{
            .device_id = device, .embed_table = table.tensor, .token_ids = tokens, .output = dest.tensor, .num_tokens = count,
            .d_model = width, .vocab_size = g.vocab, .local_vocab_size = g.vocab, .output_buffer_id = dest.buffer}, tokenRoot), predecessor);
    };
    const auto bootstrap = add("dspark.bootstrap", std::make_unique<DraftIngress>(owner, control, arena, embedding.tensor_owner, head.tensor_owner));
    const auto embedded = lookup("dspark.embedding", embedding, ids(B::DSPARK_BLOCK_IDS), rows, hidden, embed, B::DSPARK_BLOCK_IDS, bootstrap);
    const auto expanded = prim("dspark.expand", Ops::HCExpand{g.hc, hidden, embed, trunk}, embedded);
    const auto last = DSparkCPUDraftFFNGraph::appendBlocks(graph, expanded, owner, arena);
    const auto gain = [&](G role) { return Qwen4ExpImmutableWeightBinding(*owner->global(role).tensor); };
    const auto mix = prim("dspark.head.mix", Ops::GroupedProjection{1, g.hc, g.hcWidth,
        DeepSeekV4NativeWeightBinding(*owner->global(G::HCHeadFn).tensor), trunk, mixes}, last);
    const auto normalized = prim("dspark.head.norm", Ops::HCRead{.hc = g.hc, .hidden = hidden, .head = true,
        .normEps = m.normEps(), .hcEps = g.hcEps, .outputEps = m.normEps(), .sinkhornIters = g.sinkhornIterations,
        .trunk = trunk, .mixes = mixes, .scale = gain(G::HCHeadScale), .base = gain(G::HCHeadBase), .gain = gain(G::OutputNorm),
        .mixed = mixed, .output = norm, .post = std::nullopt, .comb = std::nullopt}, mix);
    auto edge = projection("dspark.head.target_lm", head, targetStore, rows, hidden, norm, logits, normalized);
    const auto *proposals = ids(B::DSPARK_PROPOSALS);
    for (int row = 0; row < rows; ++row)
    {
        const auto label = "dspark.head.row" + std::to_string(row);
        const auto w1Ready = lookup(label + ".markov_lookup", w1, row ? proposals + row - 1 : control.anchor, 1, rank,
            w1row, row ? std::optional(B::DSPARK_PROPOSALS) : std::nullopt, edge);
        const auto w2Ready = projection(label + ".markov_bias", w2, draftStore, 1, rank, w1row, bias, w1Ready);
        edge = add(label + ".publish", std::make_unique<DraftPublication>(owner, arena, control, policy, row, static_cast<int>(supportStride)), w2Ready);
    }
    graph.setTerminalNode(edge);
    return graph;
}
} // namespace llaminar2::deepseek4
