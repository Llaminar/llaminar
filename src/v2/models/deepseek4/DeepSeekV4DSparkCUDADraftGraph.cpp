/**
 * @file DeepSeekV4DSparkCUDADraftGraph.cpp
 * @brief Compose exact ingress, per-layer waves and the original vocabulary head.
 *
 * Dependency edges serialize reuse of the attention and FFN roots. No stage
 * advances the committed frontier or observes the draft proposal on the host.
 */
#include "DeepSeekV4DSparkCUDADraftGraph.h"
#include "DeepSeekV4DSparkCUDABlockAttention.h"
#include "DeepSeekV4DSparkCUDADraftIngress.h"
#include "DeepSeekV4DSparkCUDADraftLayer.h"
#include "DeepSeekV4DSparkCUDADraftPost.h"
#include "DeepSeekV4DSparkCUDAMarkovStage.h"
#include "DeepSeekV4DSparkCUDAQKVWave.h"
#include "DeepSeekV4PreparedDrafter.h"
#include "backends/NativeContextPreparation.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "memory/BufferArena.h"
#include "transfer/TransferEngine.h"
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
using B = BufferId;
using G = DrafterGlobalWeight;
using Ops = DeepSeekV4PrimitiveStage;

/** @brief Reject foreign operands before creating any retained stage. */
void verify(bool ok, const char *why)
{
    if (!ok) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA draft graph: ") + why);
}

/** @brief Retain the exact fixed native vocabulary GEMM and its original packed handle. */
class DraftVocabularyStage final : public GEMMStage
{
public:
    /** @brief Pin the prepared sidecar and the target tensor owning the bound vocabulary reference. */
    DraftVocabularyStage(Params p, std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        std::shared_ptr<TensorBase> originalHead)
        : GEMMStage(std::move(p)), owner_(std::move(owner)), head_(std::move(originalHead)) {}
    /** @return Scratch for the exact physical draft bound, regardless of parent phase hints. */
    WorkspaceRequirements getWorkspaceRequirements(int, int, int) const override
    {
        const auto &p = getParams();
        return GEMMStage::getWorkspaceRequirements(p.m, p.n, p.k);
    }
private:
    const std::shared_ptr<const DeepSeekV4PreparedDrafter> owner_;
    const std::shared_ptr<TensorBase> head_;
};
} // namespace

std::vector<GraphArenaStorageEntry> DSparkCUDADraftGraph::declareActivations(
    const DeepSeekV4DrafterManifest &m, DeviceId device, int supportStride, int maxRequests, int vocabParticipants, int maxProposals)
{
    verify(device.is_valid() && device.is_cuda() && maxRequests > 0, "requires an admitted CUDA participant");
    std::vector<GraphArenaStorageEntry> entries;
    const auto include = [&](const auto &part) { entries.insert(entries.end(), part.begin(), part.end()); };
    include(DSparkCUDADraftIngress::declareOutputs(m, device, maxRequests));
    include(DSparkCUDAQKVWave::declareActivations(m, device, maxRequests));
    include(DSparkCUDABlockAttention::declareActivations(m, device, maxRequests, vocabParticipants));
    include(DSparkCUDADraftPost::declareActivations(m, device, maxRequests, vocabParticipants));
    include(DSparkCUDAMarkovStage::declareActivations(m, device, supportStride, maxRequests, vocabParticipants, maxProposals));
    return entries;
}

ComputeGraph DSparkCUDADraftGraph::buildGreedyGraph(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache *cache, const int proposals, DraftTensorParallel split,
    const DSparkCUDADraftGraph::ServingDraftBinding *serving)
{
    verify(owner && owner->device().is_cuda() && arena.isAllocated(), "missing materialized original CUDA pair");
    verify((cache != nullptr) != (serving != nullptr), "draft graph requires either IKVCache or ServingDraftBinding");
    const auto device = owner->device();
    const auto native = owner->target_->nativeContextPreparation();
    verify(native && arena.usesPhysicalMemoryAuthority(*native->memory()), "foreign PMA");
    const auto &m = owner->manifest();
    const auto &g = m.block();
    if (serving)
        verify(serving->frontier && serving->anchor && serving->seat && serving->proposals && serving->rings.size() == m.stages(),
            "serving draft binding requires frontier, anchor, seat, proposals and one ring per stage");
    const int requests = serving ? serving->requests : 1;
    verify(requests > 0 && requests <= 8, "invalid draft request count");
    const bool halves = owner->halves() && owner->halves()->hasDensePlanes();
    const bool splitExperts = owner->halves() && !owner->halves()->hasDensePlanes();
    const auto stride = arena.getCols(B::DSPARK_SUPPORT);
    verify(stride > 0 && stride <= static_cast<std::size_t>(g.vocab), "invalid support stride");
    const int vocabParticipants = (serving && halves) ? 2 : 1;
    for (const auto &[id, desc] : DSparkCUDADraftGraph::declareActivations(m, device, static_cast<int>(stride), requests, vocabParticipants, serving ? proposals : 0))
    {
        const auto t = arena.getSharedTensor(id);
        const bool shapeOk = serving
            ? (t && t->shape().size() == desc.shape.size() && t->shape()[0] >= desc.shape[0] && t->shape()[1] == desc.shape[1] && t->size_bytes() >= desc.sizeBytes())
            : (t && t->shape() == desc.shape && t->size_bytes() == desc.sizeBytes());
        verify(shapeOk &&
            t->native_type() == (desc.tensor_type == BufferTensorType::INT32 ? TensorType::INT32 : TensorType::FP32),
            "graph activation does not match the admitted declaration");
        TransferEngine::instance().requireGPUActivationRoot(*t, *native->memory(), device);
    }
    auto &store = *owner->target_store_;
    target.validateForGraph();
    const auto &source = m.global(G::TargetOutput).tensor;
    const auto *head = target.optionalLayerForDevice(-1, source.name, device);
    // A tensor-parallel member lends its additional whole copy; the shape check below refuses a shard.
    verify((target.physicalMemoryOwner() == PhysicalMemoryOwner::PrimaryModelWeights ||
            target.physicalMemoryOwner() == PhysicalMemoryOwner::AdditionalModelWeights) &&
        target.strategy().model_id == store.modelId() && head && head->tensor && head->tensor_owner &&
        head->tensor == head->tensor_owner.get() && head->immutable && head->identity.model_id == store.modelId() &&
        head->identity.role == WeightRole::LMHead && head->tensor->shape() == source.dimensions &&
        head->tensor->native_type() == ggufToTensorType(source.type) && head->prepared &&
        head->prepared->binding_id == head->binding_id && head->prepared->device == device && store.gemmKernel(*head->prepared),
        "missing original prepared target vocabulary projection");

    ComputeGraph graph;
    std::string previous;
    const auto append = [&](const std::string &name, std::unique_ptr<IComputeStage> stage) {
        graph.addNode(name, std::move(stage), device);
        if (!previous.empty()) graph.addDependency(name, previous);
        previous = name;
    };
    if (serving)
        append("dspark.draft.ingress", DSparkCUDADraftIngress::makeServingStage(owner, target, arena, {serving->frontier, serving->anchor, requests}));
    else
        append("dspark.draft.ingress", DSparkCUDADraftIngress::makeStage(owner, target, arena, *cache));
    verify(!(halves || splitExperts) || split.communicator, "a split drafter needs the communicator of its participants");
    verify(requests == 1 || halves || !splitExperts, "batched serving drafting requires split FP8 halves or single-device drafter");
    for (std::size_t layer = 0; layer < m.stages(); ++layer)
    {
        const auto prefix = "dspark.draft." + std::to_string(layer);
        std::optional<PreAttentionSeats> seats;
        if (serving) seats.emplace(PreAttentionSeats{.seat = serving->seat, .ring = serving->rings[layer]});
        if (halves)
        {
            if (requests > 1)
            {
                for (auto &[name, stage] : DSparkCUDADraftLayer::makeBatchedStages(owner, arena, layer, split, *seats, requests, prefix))
                    append(name, std::move(stage));
            }
            else
                append(prefix, DSparkCUDADraftLayer::makeStage(owner, arena, layer, InlineSum::between(*split.communicator, split.participant), seats));
            continue;
        }
        append(prefix + ".qkv", DSparkCUDAQKVWave::makeStage(owner, arena, layer, requests));
        append(prefix + ".attention", DSparkCUDABlockAttention::makeStage(owner, arena, layer, seats ? &*seats : nullptr, requests));
        append(prefix + ".post", DSparkCUDADraftPost::makeStage(owner, arena, layer,
            splitExperts ? std::optional<InlineSum>{InlineSum::between(*split.communicator, split.participant)} : std::nullopt, requests));
    }
    const auto f = [&](B id) { return FloatBinding(*arena.getSharedTensor(id), id); };
    const auto w = [&](G role) -> TensorBase & { return *owner->global(role).tensor; };
    const auto gain = [&](G role) { return ImmutableWeightBinding(w(role)); };
    const int rows = m.blockSize() * requests, hidden = m.hidden();
    const auto trunk = f(B::DSPARK_TRUNK);
    if (halves)
        for (auto &[name, stage] : DSparkCUDADraftLayer::makeCompletion(owner, arena, split, "dspark.draft", requests)) append(name, std::move(stage));
    const auto norm = f(B::DSPARK_NORMALIZED);
    if (!halves) // makeCompletion() has the head read of a split drafter.
    {
        // The head uses only HC logits. Give it the exact whole-width view of the
        // first M*HC cells, separate from the per-layer, wider mixer publication.
        const auto mixes = f(B::DSPARK_HEAD_MIX);
        append("dspark.head.mix", std::make_unique<Ops>(Ops::Params{
            .device_id = device, .rows = {rows, std::nullopt},
            .operation = Ops::GroupedProjection{1, g.hc, g.hcWidth, DeepSeekV4NativeWeightBinding(w(G::HCHeadFn)), trunk, mixes}}));
        append("dspark.head.norm", std::make_unique<Ops>(Ops::Params{
            .device_id = device, .rows = {rows, std::nullopt},
            .operation = Ops::HCRead{.hc = g.hc, .hidden = hidden, .head = true, .normEps = m.normEps(), .hcEps = g.hcEps,
                .outputEps = m.normEps(), .sinkhornIters = g.sinkhornIterations, .trunk = trunk, .mixes = mixes,
                .scale = gain(G::HCHeadScale), .base = gain(G::HCHeadBase), .gain = gain(G::OutputNorm),
                .mixed = f(B::DSPARK_HEAD_RAW), .output = norm, .post = std::nullopt, .comb = std::nullopt}}));
    }
    std::optional<DSparkCUDAMarkovStage::ServingEndpoints> endpoints;
    if (serving) endpoints.emplace(DSparkCUDAMarkovStage::ServingEndpoints{serving->anchor, serving->proposals, requests});
    if (auto *const matrix = store.gemmKernel(*head->prepared); halves && DSparkCUDAMarkovStage::sharesVocabulary(*owner, *matrix))
    {
        append("dspark.head.markov", DSparkCUDAMarkovStage::makeSharedGreedy(owner, arena, proposals, *matrix, InlineSum::between(*split.communicator, split.participant), endpoints));
        graph.setTerminalNode(previous);
        return graph;
    }
    append("dspark.head.target_lm", std::make_unique<DraftVocabularyStage>(GEMMStage::Params{
        .device_id = device, .A = norm.tensor, .B = head->tensor, .C = f(B::DSPARK_LOGITS).tensor,
        .m = requests > 1 ? rows : proposals, .n = g.vocab, .k = hidden, .a_buffer_id = B::DSPARK_NORMALIZED, .c_buffer_id = B::DSPARK_LOGITS,
        .prefill_projection_arithmetic = PrefillProjectionArithmetic::MInvariantDecodeOperands,
        .prepared_ref = head->prepared, .prepared_store = &store}, owner, head->tensor_owner));
    append("dspark.head.markov", DSparkCUDAMarkovStage::makeGreedy(owner, arena, proposals, endpoints));
    graph.setTerminalNode(previous);
    return graph;
}

ComputeGraph DSparkCUDADraftGraph::buildGreedy(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, const IKVCache &cache, const int proposals, DraftTensorParallel split)
{
    return buildGreedyGraph(std::move(owner), target, arena, &cache, proposals, split, nullptr);
}

ComputeGraph DSparkCUDADraftGraph::buildServingGreedy(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, BufferArena &arena, const int proposals, DraftTensorParallel split, const ServingDraftBinding &serving)
{
    return buildGreedyGraph(std::move(owner), target, arena, nullptr, proposals, split, &serving);
}
} // namespace llaminar2::deepseek4
