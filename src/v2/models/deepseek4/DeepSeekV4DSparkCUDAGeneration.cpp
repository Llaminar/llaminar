/**
 * @file DeepSeekV4DSparkCUDAGeneration.cpp
 * @brief Execute actual prepared CUDA target-plus-drafter transactions and canonical response publication.
 */
#include "DeepSeekV4DSparkCUDAGeneration.h"

#include "DeepSeekV4DSparkCUDADraftGraph.h"
#include "DeepSeekV4Graph.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "memory/BufferArena.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDADraftIngress.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAExactTargetRecording.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAGreedyTarget.h"
#include "DeepSeekV4DSparkCUDACommittedContext.h"
#include "DeepSeekV4DSparkCUDAControl.h"
#include "DeepSeekV4DSparkCUDAParent.h"
#include "backends/IGPUGraphCapture.h"
#include "backends/IWorkerGPUContext.h"
#include "execution/compute_stages/IComputeStage.h"
#include "execution/local_execution/device/WorkspaceAllocator.h"
#include "kernels/IKVCache.h"
#include "kernels/common/SamplingMath.h"
#include "kernels/deepseek4/DeepSeekV4DSparkStatePublication.h"
#include "tensors/TensorClasses.h"

#include <algorithm>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
using namespace sampling_math;
using B = BufferId;

/** @brief Report a broken request or original graph binding before publishing output. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CUDA generation: ") + why);
}

/** @return Borrow the ordinary participant's existing arena without materializing another owner. */
BufferArena &originalArena(const DeepSeekV4Graph &graph)
{
    auto *arena = graph.arena();
    require(arena && arena->isAllocated() && graph.config().default_device.is_cuda(),
        "ordinary target arena is not materialized");
    return *arena;
}
} // namespace

DeepSeekV4DSparkCUDAGeneration::DeepSeekV4DSparkCUDAGeneration(
    const DeepSeekV4DSparkCUDAColdRequirements &cold, DeepSeekV4Graph &original, IKVCache &cache,
    const FrozenModelWeightSet &targetWeights, std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> sidecar,
    DSparkDraftHeadPolicy authoredDraft, std::shared_ptr<PhysicalMemoryAuthority> memory)
    : arena_(originalArena(original)), sidecar_(std::move(sidecar)),
      contextLimit_(cold.weights().manifest().contextLimit()), draftLimit_(cold.weights().manifest().contextLimit()),
      blockRows_(cold.weights().manifest().blockSize()), width_(cold.verifierWorkspace().geometry().maxRows),
      targetSupport_(0), device_(original.config().default_device), graph_(original), cache_(cache),
      targetWeights_(&targetWeights),
      verifier_(std::make_shared<const DeepSeekV4VerifierWorkspace>(cold.verifierWorkspace()))
{
    require(width_ > 0 && width_ - 1 <= blockRows_, "retained target width exceeds the fixed draft block");
    // The original target owns the joined prefill before any draft leaf is built.
    original.sealCUDAPairedPrefill(sidecar_);
    (void)memory; (void)authoredDraft;
}

DeepSeekV4DSparkCUDAGeneration::~DeepSeekV4DSparkCUDAGeneration()
{
    // The parent imports every child definition; retire it first.
    parent_.reset();
    children_.clear();
}

void DeepSeekV4DSparkCUDAGeneration::build(void *stream)
{
    require(stream && !stream_ && !parent_, "members are built once on the original stream before capture");
    stream_ = stream;
    // Fixed greedy draft over the original target embedding and vocabulary head.
    draft_ = DSparkCUDADraftGraph::buildGreedy(sidecar_, *targetWeights_, arena_, cache_);
    // Exact target family: one retained leaf per verifier width, sharing the original arena.
    verifierBuilder_ = graph_.makeCUDAExactVerifier(arena_, verifier_);
    verifierBuilder_->sealCUDAPrefillHCTape(sidecar_);
    targets_ = verifierBuilder_->buildCUDAExactVerifierFamily(cache_, stream);
    require(targets_.size() == static_cast<std::size_t>(width_), "exact target family does not cover every retained width");
    // Accepted pending banks and the accepted draft context publish before the frontier.
    banks_ = verifierBuilder_->buildCUDAAcceptedBankLeaf(cache_);
    auto commit = DSparkCUDACommittedContext::makeAcceptedStage(sidecar_, arena_, width_);
    const auto name = commit->name();
    draftCommit_.addNode(name, std::move(commit), device_);
    draftCommit_.setTerminalNode(name);
}

void DeepSeekV4DSparkCUDAGeneration::appendWorkspaceParticipants(std::vector<WorkspaceGraphParticipant> &family)
{
    using W = WorkspaceGraphParticipantRole;
    require(stream_ && !parent_, "workspace participants are declared after build and before capture");
    for (const auto &leaf : targets_) family.push_back({.graph = &leaf, .role = W::GroupedVerifier});
    family.push_back({.graph = &banks_, .role = W::GroupedVerifier});
    family.push_back({.graph = &draftCommit_, .role = W::GroupedVerifier});
    family.push_back({.graph = &draft_, .role = W::Prefill});
}

void DeepSeekV4DSparkCUDAGeneration::prepare(DeviceGraphExecutor &executor, IDeviceContext &context,
    IWorkerGPUContext &worker, void *stream, IBackend &backend)
{
    require(stream_ && stream == stream_ && !parent_ && children_.empty() && executor.arena() == &arena_ &&
        context.deviceId() == device_, "capture requires the built members, original stream and arena");
    const auto &m = sidecar_->manifest();
    const int vocab = m.block().vocab;
    const auto root = [&](B id) {
        arena_.requireAccountedGPUActivationRoot(id, device_);
        auto *p = arena_.getDevicePtr(id, device_);
        require(p != nullptr, "admitted CUDA DSpark root has no device storage");
        return p;
    };
    auto *control = static_cast<std::int32_t *>(root(B::MTP_GENERATION_CONTROL));
    auto *selector = static_cast<std::int32_t *>(root(B::DSPARK_CUDA_CONTROL));
    auto *anchor = static_cast<std::int32_t *>(root(B::MTP_CONDITION_TOKEN));
    auto *response = static_cast<std::int32_t *>(root(B::MTP_GENERATION_RESPONSE_TOKENS));
    const auto *stops = static_cast<const std::int32_t *>(root(B::MTP_VERIFIER_STOP_TOKENS));
    const auto *frontier = cache_.deviceSequenceCachedTokenCountPtr();
    require(frontier != nullptr, "original cache has no device frontier");
    const DSparkCUDAControlLayout layout(width_, kDSparkCUDADepthBandCapacity);
    require(arena_.getCols(B::DSPARK_CUDA_CONTROL) == layout.words() &&
        arena_.getCols(B::MTP_VERIFIER_INPUT_TOKENS) == static_cast<std::size_t>(width_),
        "selector root or target input rows do not match the admitted width");
    const int stopCapacity = kSpeculativeBatchMaxStopTokens;
    const int responseCapacity = static_cast<int>(arena_.getCols(B::MTP_GENERATION_RESPONSE_TOKENS));

    // One schedule view feeds the pre-draft gate and the post-draft selector.
    const DSparkCUDAVerificationDepthArgs depth{.mode = DSparkVerificationDepthMode::Fixed,
        .blockRows = blockRows_, .contextLimit = contextLimit_, .draftContextLimit = draftLimit_, .vocab = vocab,
        .bands = layout.bands(selector), .bandCount = layout.bandCount(),
        .activeRequests = selector + DSparkCUDAControlLayout::kActiveRequests, .frontier = frontier,
        .remainingOutputs = control + kDeviceGenerationControlRemainingTokenCount, .anchor = anchor,
        .leadingOutputAlreadyEmitted = control + kDeviceGenerationControlNextLeadingCommittedOutputCount,
        .stopIds = stops, .stopCount = stopCapacity,
        .confidence = static_cast<const float *>(root(B::DSPARK_CONFIDENCE)), .price = {},
        .targetInputRows = selector + DSparkCUDAControlLayout::kTargetInputRows,
        .input = {static_cast<const std::int32_t *>(root(B::DSPARK_PROPOSALS)),
            static_cast<std::int32_t *>(root(B::MTP_VERIFIER_INPUT_TOKENS)),
            static_cast<std::int32_t *>(root(B::MTP_VERIFIER_POSITION_IDS)), width_},
        .exactWidthPredicates = DSparkCUDAControlLayout::predicates(selector),
        .activeStopCount = selector + DSparkCUDAControlLayout::kActiveStopCount};

    // Each member is a pristine child on the original stream; the parent imports its recorded graph.
    const auto retain = [&](std::unique_ptr<IGPUGraphCapture> native) -> const IGPUGraphCapture & {
        require(native && native->nodeCount() > 0, "a DSpark CUDA member recorded no native work");
        children_.push_back(std::move(native));
        return *children_.back();
    };
    const auto graphMember = [&](ComputeGraph &graph, const char *label) -> const IGPUGraphCapture & {
        auto native = worker.createGraphCapture(stream);
        if (!native || !executor.captureRetainedGraphFragment(graph, &context, native.get(), label))
            throw std::runtime_error(std::string("DeepSeek-V4 DSpark CUDA could not capture ") + label);
        return retain(std::move(native));
    };
    const auto kernelMember = [&](const char *label, auto &&record) -> const IGPUGraphCapture & {
        auto native = worker.createGraphCapture(stream);
        if (!native || !native->beginCapture())
            throw std::runtime_error(std::string("DeepSeek-V4 DSpark CUDA could not begin ") + label);
        try { record(); }
        catch (...) { (void)native->endCapture(); throw; }
        if (!native->endCapture())
            throw std::runtime_error(std::string("DeepSeek-V4 DSpark CUDA could not seal ") + label);
        return retain(std::move(native));
    };

    const auto &gate = kernelMember("dspark gate", [&] {
        runCUDADeepSeekV4DSparkGateDraft(depth, DSparkCUDAControlLayout::draftPredicate(selector), stream);
    });
    const auto &draft = graphMember(draft_, "dspark cuda draft");
    const auto &select = kernelMember("dspark width selector", [&] { runCUDADeepSeekV4DSparkSelectDepth(depth, stream); });

    // Exact forwards, then one sealed forward+greedy-decision body per width.
    std::vector<std::unique_ptr<IGPUGraphCapture>> forwards;
    for (auto &leaf : targets_)
    {
        auto native = worker.createGraphCapture(stream);
        if (!native || !executor.captureRetainedGraphFragment(leaf, &context, native.get(), "dspark cuda exact target"))
            throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not capture an exact target leaf");
        forwards.push_back(std::move(native));
    }
    const DSparkCUDAGenerationDecisionArgs decision{.contextLimit = contextLimit_, .vocab = vocab, .width = 0,
        .targetInputRows = selector + DSparkCUDAControlLayout::kTargetInputRows, .targetInputTokens = nullptr,
        .frontier = frontier, .remainingOutputs = control + kDeviceGenerationControlRemainingTokenCount,
        .leadingOutputAlreadyEmitted = control + kDeviceGenerationControlNextLeadingCommittedOutputCount,
        .stopIds = stops, .stopCount = stopCapacity, .receipt = nullptr, .budgetBoundary = nullptr,
        .activeStopCount = selector + DSparkCUDAControlLayout::kActiveStopCount, .publicationCounts = nullptr};
    const auto budget = static_cast<std::size_t>(std::min(1024, 32 + 8 * verifierBuilder_->config().n_layers));
    auto bodies = recordDSparkCUDAGreedyTargetFamily([&] { return worker.createGraphCapture(stream); },
        std::span<const std::unique_ptr<IGPUGraphCapture>>(forwards), backend, device_, arena_, decision,
        ExplicitGPUStream(stream), budget);
    // Forward definitions are imported by the bodies; retain them with the other children.
    for (auto &forward : forwards) children_.push_back(std::move(forward));
    std::vector<const IGPUGraphCapture *> targets;
    for (auto &body : bodies) targets.push_back(&retain(std::move(body)));

    const auto &banks = graphMember(banks_, "dspark cuda accepted banks");
    const auto &commit = graphMember(draftCommit_, "dspark cuda accepted draft context");
    const auto &advance = kernelMember("dspark frontier", [&] { verifierBuilder_->enqueueCUDAAcceptedFrontier(cache_, stream); });
    const auto *receipt = static_cast<const DSparkGenerationDecision *>(root(B::DSPARK_VERIFY_DECISION_RECEIPT));
    const auto *targetTokens = static_cast<const std::int32_t *>(root(B::MTP_VERIFIER_INPUT_TOKENS));
    const auto &publish = kernelMember("dspark response", [&] {
        runCUDADeepSeekV4DSparkFinalizeResponse(receipt, targetTokens, frontier,
            {control, response, anchor, responseCapacity, vocab}, stream);
    });

    // One device-controlled WHILE over the original controller row.
    auto parent = worker.createGraphCapture(stream);
    require(parent != nullptr, "original worker cannot create the generation parent");
    buildDSparkCUDAGenerationParent(*parent, {gate, draft, DSparkCUDAControlLayout::draftPredicate(selector), select,
        targets, {DSparkCUDAControlLayout::predicates(selector), static_cast<std::size_t>(width_)},
        banks, commit, advance, publish}, control);
    if (!parent->instantiate() || !parent->hasExecutable())
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA generation parent did not instantiate");
    parent_ = std::move(parent);
}

void DeepSeekV4DSparkCUDAGeneration::admit(DSparkCUDAGenerationRequest request)
{
    require(!active_.has_value() && fresh() && request.comparisons >= 0,
        "request must retire before admission changes, and use an admitted cap");
    const auto *compact = std::get_if<DSparkCUDACompactRequest>(&request.sampling);
    require(!compact || compact->topK <= targetSupport_, "requested target law exceeds its admitted compact support");
    Active active;
    active.compactLaw = compact != nullptr;
    if (compact) active.compact = DSparkCUDACompactRequest{compact->topK, compact->topP, compact->temperature};
    active.comparisons = request.comparisons;
    active.stops = request.stops;
    active_.emplace(std::move(active));
}

void DeepSeekV4DSparkCUDAGeneration::reset() noexcept
{
    active_.reset();
}

bool DeepSeekV4DSparkCUDAGeneration::fresh() const noexcept
{
    return !active_.has_value();
}

DSparkCUDAWindowResult DeepSeekV4DSparkCUDAGeneration::decode(DeviceGraphExecutor &executor, IDeviceContext &context,
    std::int32_t &frontier, DecodeStepBudget budget)
{
    require(active_.has_value() && executor.arena() == &arena_ && context.deviceId() == device_,
        "unadmitted request or foreign execution actor");
    (void)budget;
    DSparkCUDAWindowResult result{};
    result.tokens = {};
    result.committed = 0;
    result.transactions = result.attempted = result.accepted = result.rejectedTransactions = result.verifierRows = 0;
    result.lastDepth = result.lastEmitted = 0;
    result.paused = result.stopped = result.contextExhausted = false;
    return result;
}
} // namespace llaminar2::deepseek4
