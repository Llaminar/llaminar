/**
 * @file DeepSeekV4DSparkCUDAGeneration.cpp
 * @brief Execute actual prepared CUDA target-plus-drafter transactions and canonical response publication.
 */
#include "DeepSeekV4DSparkCUDAGeneration.h"

#include "DeepSeekV4DSparkCUDADraftGraph.h"
#include "DeepSeekV4Graph.h"
#include "DeepSeekV4NextNCUDAGraph.h"
#include "execution/local_execution/graph/ComputeGraph.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "memory/BufferArena.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDADraftIngress.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDAExactTargetRecording.h"
#include "models/deepseek4/DeepSeekV4DSparkCUDACompactTarget.h"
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
#include "utils/Logger.h"

#include <algorithm>
#include <cmath>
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
    const FrozenModelWeightSet &targetWeights, std::shared_ptr<const DeepSeekV4PreparedDrafter> sidecar,
    DSparkDraftHeadPolicy authoredDraft, std::shared_ptr<PhysicalMemoryAuthority> memory)
    : arena_(originalArena(original)), sidecar_(std::move(sidecar)),
      contextLimit_(cold.contextLimit()), draftLimit_(cold.weights().manifest().contextLimit()),
      blockRows_(cold.weights().manifest().method() == DrafterMethod::DSparkBlock
          ? cold.weights().manifest().blockSize() : std::max(1, cold.verifierWorkspace().geometry().maxRows - 1)), width_(cold.verifierWorkspace().geometry().maxRows),
      depth_(cold.depthMode()), device_(original.config().default_device), graph_(original), cache_(cache),
      targetWeights_(&targetWeights),
      verifier_(std::make_shared<const DeepSeekV4VerifierWorkspace>(cold.verifierWorkspace()))
{
    require(width_ > 0 && width_ - 1 <= blockRows_, "retained target width exceeds the fixed draft block");
    // The original target owns the joined prefill before any draft leaf is built.
    original.sealCUDAPairedPrefill(sidecar_, targetWeights_);
    (void)memory; (void)authoredDraft;
}

DeepSeekV4DSparkCUDAGeneration::~DeepSeekV4DSparkCUDAGeneration()
{
    // Parents import every child definition; retire them first.
    other_.reset();
    greedy_.reset();
    if (ticketEvent_) backend_->destroyEvent(ticketEvent_, device_.ordinal);
}

void DeepSeekV4DSparkCUDAGeneration::build(void *stream, const std::function<void(ComputeGraph &)> &enclose)
{
    require(stream && !stream_ && !greedy_, "members are built once on the original stream before capture");
    stream_ = stream;
    // One captured graph proposes all rows from committed state, over the target's own vocabulary tables.
    const bool nextn = sidecar_->manifest().method() == DrafterMethod::LearnedNextN;
    const DraftTensorParallel split{dynamic_cast<ILocalTPContext *>(graph_.config().tp_ctx), graph_.config().tp_device_idx};
    draft_ = nextn ? NextNCUDAGraph::buildProposals(sidecar_, *targetWeights_, arena_, cache_, blockRows_, split)
                   : DSparkCUDADraftGraph::buildGreedy(sidecar_, *targetWeights_, arena_, cache_, std::max(1, width_ - 1), split);
    // Exact target family: one retained leaf per verifier width, sharing the original arena.
    // The original target already sealed its paired HC tape; the verifier borrows it.
    verifierBuilder_ = graph_.makeCUDAExactVerifier(arena_, verifier_);
    targets_ = verifierBuilder_->buildCUDAExactVerifierFamily(cache_, stream);
    require(targets_.size() == static_cast<std::size_t>(width_), "exact target family does not cover every retained width");
    if (enclose) for (auto &leaf : targets_) enclose(leaf);
    ticketed_ = requiresHeterogeneousTicketSegmentation(targets_.front().nativeCaptureEnvelope());
    require(std::ranges::all_of(targets_, [&](const ComputeGraph &leaf) {
        return requiresHeterogeneousTicketSegmentation(leaf.nativeCaptureEnvelope()) == ticketed_;
    }), "exact target widths disagree about their CPU expert service");
    // Accepted pending banks and the accepted draft context publish before the frontier.
    banks_ = verifierBuilder_->buildCUDAAcceptedBankLeaf(cache_);
    auto commit = nextn ? NextNCUDAGraph::makeContextStage(sidecar_, *targetWeights_, arena_, width_, NextNCUDAGraph::Source::AcceptedVerifier)
                        : DSparkCUDACommittedContext::makeAcceptedStage(sidecar_, arena_, width_);
    const auto name = commit->name();
    draftCommit_.addNode(name, std::move(commit), device_);
    draftCommit_.setTerminalNode(name);
    // The ordinary prefill appends the counted committed-context stage outside
    // workspace declaration; declare its widest (window-bounded) footprint here.
    // A captured prefill is at most one activation chunk wide, which can be shorter than the request context.
    const auto chunkRows = static_cast<int>(std::min<std::size_t>(contextLimit_, arena_.getCols(BufferId::PREFILL_CHUNK_POSITION_IDS)));
    auto counted = nextn ? NextNCUDAGraph::makeContextStage(sidecar_, *targetWeights_, arena_, 1, NextNCUDAGraph::Source::CountedPrefill)
                         : DSparkCUDACommittedContext::makeStage(sidecar_, arena_, chunkRows);
    const auto countedName = counted->name();
    prefillContext_.addNode(countedName, std::move(counted), device_);
    prefillContext_.setTerminalNode(countedName);
}

void DeepSeekV4DSparkCUDAGeneration::appendWorkspaceParticipants(std::vector<WorkspaceGraphParticipant> &family)
{
    using W = WorkspaceGraphParticipantRole;
    require(stream_ && !greedy_, "workspace participants are declared after build and before capture");
    for (const auto &leaf : targets_) family.push_back({.graph = &leaf, .role = W::GroupedVerifier});
    family.push_back({.graph = &banks_, .role = W::GroupedVerifier});
    family.push_back({.graph = &draftCommit_, .role = W::GroupedVerifier});
    family.push_back({.graph = &draft_, .role = W::Prefill});
    family.push_back({.graph = &prefillContext_, .role = W::Prefill});
}

void DeepSeekV4DSparkCUDAGeneration::prepare(DeviceGraphExecutor &executor, IDeviceContext &context,
    IWorkerGPUContext &worker, void *stream, IBackend &backend, ISpeculativeTargetHost *host)
{
#ifndef HAVE_CUDA
    // The device-controlled members are CUDA kernels; a build without CUDA
    // has no such participant to admit, so reaching this is a planning defect.
    (void)executor; (void)context; (void)worker; (void)stream; (void)backend; (void)host;
    throw std::logic_error("DeepSeek-V4 DSpark CUDA generation requires a CUDA-enabled build");
#else
    require(stream_ && stream == stream_ && !greedy_ && children_.empty() && executor.arena() == &arena_ &&
        context.deviceId() == device_, "capture requires the built members, original stream and arena");
    const auto &m = sidecar_->manifest();
    const int vocab = m.block().vocab;
    const auto root = [&](B id) {
        arena_.requireAccountedGPUActivationRoot(id, device_);
        auto *p = arena_.getDevicePtr(id, device_);
        require(p != nullptr, "admitted CUDA DSpark root has no device storage");
        return p;
    };
    // The controller row and response ledger are the ordinary runner's persistent
    // request state (stable device storage, not paired activation leases).
    const auto ordinary = [&](B id) {
        require(arena_.allocateDeviceStorage(id, device_), "ordinary request-state root has no device storage");
        auto *p = arena_.getDevicePtr(id, device_);
        require(p != nullptr, "ordinary request-state root has no device address");
        return p;
    };
    auto *control = static_cast<std::int32_t *>(ordinary(B::MTP_GENERATION_CONTROL));
    auto *selector = static_cast<std::int32_t *>(root(B::DSPARK_CUDA_CONTROL));
    auto *anchor = static_cast<std::int32_t *>(root(B::MTP_CONDITION_TOKEN));
    auto *response = static_cast<std::int32_t *>(ordinary(B::MTP_GENERATION_RESPONSE_TOKENS));
    const auto *stops = static_cast<const std::int32_t *>(root(B::MTP_VERIFIER_STOP_TOKENS));
    const auto *frontier = cache_.deviceSequenceCachedTokenCountPtr();
    require(frontier != nullptr, "original cache has no device frontier");
    const DSparkCUDAControlLayout layout(width_, kDSparkCUDADepthBandCapacity);
    require(arena_.getCols(B::DSPARK_CUDA_CONTROL) == layout.words() &&
        arena_.getCols(B::MTP_VERIFIER_INPUT_TOKENS) == static_cast<std::size_t>(width_),
        "selector root or target input rows do not match the admitted width");
    const int stopCapacity = kSpeculativeBatchMaxStopTokens;
    const int responseCapacity = static_cast<int>(arena_.getCols(B::MTP_GENERATION_RESPONSE_TOKENS));
    backend_ = &backend;
    controlDevice_ = control;
    selectorDevice_ = selector;
    anchorDevice_ = anchor;
    responseDevice_ = response;
    stopsDevice_ = const_cast<std::int32_t *>(stops);
    seedDevice_ = static_cast<std::uint64_t *>(ordinary(B::SAMPLING_REQUEST_SEEDS));
    require(arena_.getCols(B::MTP_GENERATED_TOKEN_COUNTS) == static_cast<std::size_t>(vocab), "token history does not cover the vocabulary");
    history_ = {static_cast<std::int32_t *>(ordinary(B::MTP_GENERATED_TOKEN_COUNTS)),
        static_cast<MTPGreedyPenaltyPolicy *>(ordinary(B::MTP_GREEDY_PENALTY_POLICY))};
    require(reinterpret_cast<std::uintptr_t>(selector) % alignof(std::uint64_t) == 0 &&
        reinterpret_cast<std::uintptr_t>(seedDevice_) % alignof(std::uint64_t) == 0, "price or seed root is misaligned");
    responseCapacity_ = responseCapacity;
    vocab_ = vocab;
    selectorStaging_.assign(layout.words(), 0);
    observed_.response.assign(static_cast<std::size_t>(responseCapacity), 0);

    // One schedule view feeds the pre-draft gate and the post-draft selector.
    const DSparkCUDAVerificationDepthArgs depth{.mode = depth_,
        .blockRows = blockRows_, .contextLimit = contextLimit_, .draftContextLimit = draftLimit_, .vocab = vocab,
        .bands = layout.bands(selector), .bandCount = layout.bandCount(),
        .activeRequests = selector + DSparkCUDAControlLayout::kActiveRequests, .frontier = frontier,
        .remainingOutputs = control + kDeviceGenerationControlRemainingTokenCount, .anchor = anchor,
        .leadingOutputAlreadyEmitted = control + kDeviceGenerationControlNextLeadingCommittedOutputCount,
        .stopIds = stops, .stopCount = stopCapacity,
        .confidence = static_cast<const float *>(root(B::DSPARK_CONFIDENCE)),
        .price = depth_ == DSparkVerificationDepthMode::ConfidenceCost
            ? DSparkVerificationPrice{layout.prices(selector), width_} : DSparkVerificationPrice{},
        .targetInputRows = selector + DSparkCUDAControlLayout::kTargetInputRows,
        .input = {static_cast<const std::int32_t *>(root(B::DSPARK_PROPOSALS)),
            static_cast<std::int32_t *>(root(B::MTP_VERIFIER_INPUT_TOKENS)),
            static_cast<std::int32_t *>(root(B::MTP_VERIFIER_POSITION_IDS)), width_},
        .exactWidthPredicates = DSparkCUDAControlLayout::predicates(selector),
        .activeStopCount = selector + DSparkCUDAControlLayout::kActiveStopCount,
        .requestComplete = ticketed_ ? control + kDeviceGenerationControlRequestComplete : nullptr};

    // Each member is a pristine child on the original stream; the parent imports its recorded graph.
    const auto retain = [&](std::unique_ptr<IGPUGraphCapture> native) -> const IGPUGraphCapture & {
        require(native && native->nodeCount() > 0, "a DSpark CUDA member recorded no native work");
        children_.push_back(std::move(native));
        return *children_.back();
    };
    host_ = host;
    require(!ticketed_ || host_, "a target with CPU experts requires its runner");
    // A graph with sums of the tensor-parallel domain is recorded by all members together.
    using Domain = std::function<bool(const std::string &, void *)>;
    const auto together = [this] {
        return host_ ? Domain([this](const std::string &edge, void *exact) { return host_->rendezvous(edge, exact); }) : Domain{};
    };
    const auto graphMember = [&](ComputeGraph &graph, const char *label, const Domain &domain = {}) -> const IGPUGraphCapture & {
        auto native = worker.createGraphCapture(stream);
        if (!native || !executor.captureRetainedGraphFragment(graph, &context, native.get(), label, domain))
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

    gateMember_ = &kernelMember("dspark gate", [&] {
        runCUDADeepSeekV4DSparkGateDraft(depth, DSparkCUDAControlLayout::draftPredicate(selector), stream);
    });
    draftMember_ = &graphMember(draft_, "dspark cuda draft", sidecar_->halves() ? together() : Domain{});
    selectMember_ = &kernelMember("dspark width selector", [&] { runCUDADeepSeekV4DSparkSelectDepth(depth, stream); });

    // Exact forwards; each sampling law seals its own decision suffix onto them.
    if (ticketed_)
    {
        // The CPU service cuts each forward, so the runner retains it as a serviced parent instead of a loop child.
        for (std::size_t i = 0; i < targets_.size(); ++i) host_->materialize(static_cast<int>(i) + 1, targets_[i], stream);
        ticketEvent_ = backend.createEvent(device_.ordinal);
        require(ticketEvent_ != nullptr, "could not create its ticket event");
    }
    else for (auto &leaf : targets_)
    {
        const auto name = "dspark_exact_target_w" + std::to_string(forwards_.size() + 1);
        auto native = worker.createGraphCapture(stream);
        if (!native || !executor.captureRetainedGraphFragment(leaf, &context, native.get(), name.c_str(), together()))
            throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not capture an exact target leaf");
        forwards_.push_back(std::move(native));
    }

    banksMember_ = &graphMember(banks_, "dspark cuda accepted banks");
    commitMember_ = &graphMember(draftCommit_, "dspark cuda accepted draft context");
    advanceMember_ = &kernelMember("dspark frontier", [&] { verifierBuilder_->enqueueCUDAAcceptedFrontier(cache_, stream); });
    const auto *receipt = static_cast<const DSparkGenerationDecision *>(root(B::DSPARK_VERIFY_DECISION_RECEIPT));
    const auto *targetTokens = static_cast<const std::int32_t *>(root(B::MTP_VERIFIER_INPUT_TOKENS));
    const auto *boundary = DSparkCUDAControlLayout::budgetBoundary(selectorDevice_);
    const int outputs = width_;
    publishMember_ = &kernelMember("dspark response", [&] {
        runCUDADeepSeekV4DSparkFinalizeResponse(receipt, targetTokens, frontier,
            {control, response, anchor, responseCapacity, vocab, boundary, outputs}, stream, history_);
        if (host_) runCUDADeepSeekV4DSparkStopOnAbort(host_->abortWord(), control + kDeviceGenerationControlOk, stream);
    });

    greedy_ = record(DSparkCUDAGreedyRequest{}, worker);
#endif
}

std::unique_ptr<DeepSeekV4DSparkCUDAGeneration::Program> DeepSeekV4DSparkCUDAGeneration::record(
    const DSparkCUDALaw &law, IWorkerGPUContext &worker)
{
#ifndef HAVE_CUDA
    (void)law; (void)worker;
    throw std::logic_error("DeepSeek-V4 DSpark CUDA generation requires a CUDA-enabled build");
#else
    const auto root = [&](B id) {
        arena_.requireAccountedGPUActivationRoot(id, device_);
        return arena_.getDevicePtr(id, device_);
    };
    const auto *compact = std::get_if<DSparkCUDACompactRequest>(&law);
    const auto penalties = std::visit([](const auto &request) { return request.penalties; }, law) ? history_ : DSparkPenaltyHistory{};
    const DSparkCUDAControlLayout layout(width_, kDSparkCUDADepthBandCapacity);
    const auto *frontier = cache_.deviceSequenceCachedTokenCountPtr();
    const ExplicitGPUStream stream(stream_);
    auto program = std::make_unique<Program>();
    program->law = law;

    // One sealed forward, sampling law and decision per exact width.
    const DSparkCUDAGenerationDecisionArgs decision{.contextLimit = contextLimit_, .vocab = vocab_, .width = 0,
        .targetInputRows = selectorDevice_ + DSparkCUDAControlLayout::kTargetInputRows, .targetInputTokens = nullptr,
        .frontier = frontier, .remainingOutputs = controlDevice_ + kDeviceGenerationControlRemainingTokenCount,
        .leadingOutputAlreadyEmitted = controlDevice_ + kDeviceGenerationControlNextLeadingCommittedOutputCount,
        .stopIds = stopsDevice_, .stopCount = kSpeculativeBatchMaxStopTokens, .receipt = nullptr,
        .budgetBoundary = DSparkCUDAControlLayout::budgetBoundary(selectorDevice_),
        .activeStopCount = selectorDevice_ + DSparkCUDAControlLayout::kActiveStopCount, .publicationCounts = nullptr};
    // Two grids per layer and their edges take at most 8 nodes. Decode rows launch the first grid once per row until it has a
    // program for several rows (DeepSeekV4VerifierPreSumLowering.cpp), so every row after the first adds one node to a layer.
    const auto &verifier = verifierBuilder_->config().deepseek_v4_verifier;
    require(verifier != nullptr, "exact target family lost its verifier workspace");
    const int layerNodes = 8 + (verifier->geometry().decodeRows ? width_ - 1 : 0);
    const auto budget = static_cast<std::size_t>(std::min(1024, 32 + layerNodes * verifierBuilder_->config().n_layers));
    const auto decide = [&](const DSparkCUDAGenerationDecisionArgs &bound) {
        if (compact)
            recordDSparkCUDAArenaCompactTargetDecision(*backend_, device_, arena_,
                {compact->topK, compact->topP, compact->temperature},
                {seedDevice_, layout.comparisons(selectorDevice_), penalties}, bound, stream);
        else recordDSparkCUDAArenaGreedyTargetDecision(*backend_, device_, arena_, bound, stream, penalties);
    };
    if (ticketed_)
        for (int width = 1; width <= width_; ++width)
        {
            auto bound = decision;
            bound.width = width;
            auto body = worker.createGraphCapture(stream_);
            require(body && body->beginCapture(), "could not begin a target decision capture");
            try { decide(bound); }
            catch (...) { (void)body->endCapture(); throw; }
            require(body->endCapture(), "could not seal a target decision capture");
            program->bodies.push_back(std::move(body));
        }
    else program->bodies = recordDSparkCUDATargetFamily([&] { return worker.createGraphCapture(stream_); },
        std::span<const std::unique_ptr<IGPUGraphCapture>>(forwards_), decision, budget, decide);

    // The first condition of a fresh request comes from the ordinary prefill's terminal
    // row. It is a separate executable: it runs once per request, before the parent.
    require(arena_.allocateDeviceStorage(B::LOGITS, device_), "ordinary prefill has no logits storage");
    const auto *logits = static_cast<const float *>(arena_.getDevicePtr(B::LOGITS, device_));
    require(logits &&
        arena_.getRows(B::LOGITS) * arena_.getCols(B::LOGITS) == static_cast<std::size_t>(vocab_),
        "ordinary prefill did not bind one native vocabulary row");
    auto first = worker.createGraphCapture(stream_);
    require(first && first->beginCapture(), "could not begin the first-condition capture");
    bool recorded = false;
    try
    {
        if (compact && !compact->topK)
            recorded = backend_->enqueueSampleFullVocabularyF32Device({.logits = logits, .vocab = vocab_, .temperature = compact->temperature,
                .topP = compact->topP, .seed = seedDevice_, .position = frontier, .penaltyCounts = penalties.counts, .penaltyPolicy = penalties.policy,
                .token = anchorDevice_}, device_.ordinal, stream_);
        else if (compact)
        {
            const auto view = dsparkCUDACompactTargetView(arena_, device_, logits);
            const bool built = penalties.bound()
                ? backend_->enqueueBuildTopKTopPDistributionsF32WithHistoryDevice(logits, 1, vocab_, vocab_, compact->topK,
                      compact->topP, compact->temperature, device_.ordinal, stream_, view.ids, compact->topK, view.mass,
                      view.partialValues, view.partialIds, view.partialCapacity,
                      GenerationPenaltyHistory::committed(penalties.counts, penalties.policy))
                : backend_->enqueueBuildTopKTopPDistributionsF32Device(logits, 1, vocab_, vocab_, compact->topK,
                      compact->topP, compact->temperature, device_.ordinal, stream_, view.ids, compact->topK, view.mass,
                      view.partialValues, view.partialIds, view.partialCapacity);
            recorded = built &&
                backend_->enqueueSampleDistributionF32Device(view.ids, view.mass, compact->topK, 0.f, device_.ordinal, stream_,
                    anchorDevice_, nullptr, 0, frontier, 0, seedDevice_);
        }
        else
        {
            const auto rows = arena_.getCols(B::DSPARK_VERIFY_GREEDY_IDS);
            auto *ids = static_cast<std::int32_t *>(root(B::DSPARK_VERIFY_GREEDY_IDS));
            auto *scores = static_cast<float *>(root(B::DSPARK_VERIFY_GREEDY_VALUES));
            recorded = penalties.bound()
                ? backend_->enqueueArgmaxF32RowsWithHistoryDevice(logits, 1, vocab_,
                      GenerationPenaltyHistory::committed(penalties.counts, penalties.policy), device_.ordinal, stream_,
                      scores, anchorDevice_, scores + rows, ids + rows, static_cast<int>(rows))
                : backend_->enqueueArgmaxF32BatchedRowsDevice(logits, 1, vocab_, device_.ordinal, stream_,
                      scores, anchorDevice_, scores + rows, ids + rows, static_cast<int>(rows));
        }
    }
    catch (...) { (void)first->endCapture(); throw; }
    if (!first->endCapture() || !recorded || !first->instantiate())
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not record its first condition");
    program->first = std::move(first);

    if (ticketed_)
    {
        using Fragment = DeviceControlledLoopFragment;
        const std::array proposal{Fragment{"dspark.gate_draft", gateMember_},
            Fragment{"dspark.propose", draftMember_, DeviceControlledLoopFragmentExecution::IfDeviceWordNonZero,
                DSparkCUDAControlLayout::draftPredicate(selectorDevice_)},
            Fragment{"dspark.select_width", selectMember_}};
        const auto transaction = [&](std::span<const Fragment> steps) {
            auto owner = worker.createGraphCapture(stream_);
            if (!owner || !owner->supportsDeviceControlledTransaction() || !owner->buildDeviceControlledTransaction(steps) ||
                !owner->instantiate())
                throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not compose a ticketed transaction");
            return owner;
        };
        program->propose = transaction(proposal);
        for (const auto &body : program->bodies)
        {
            std::vector<Fragment> steps{{"dspark.target_decide", body.get()}, {"dspark.accepted_banks", banksMember_},
                {"dspark.accepted_draft_context", commitMember_}, {"dspark.advance_frontier", advanceMember_},
                {"dspark.publish_response", publishMember_}};
            steps.insert(steps.end(), proposal.begin(), proposal.end());
            program->commits.push_back(transaction(steps));
        }
        return program;
    }

    // One device-controlled WHILE over the original controller row.
    std::vector<const IGPUGraphCapture *> targets;
    for (const auto &body : program->bodies) targets.push_back(body.get());
    std::string widths;
    for (const auto &body : program->bodies) widths += (widths.empty() ? "" : "/") + std::to_string(body->computeNodeCount());
    LOG_INFO("[DeepSeekV4Speculation] captured compute nodes on " << device_.to_string() << ": draft " << draftMember_->computeNodeCount()
        << ", target widths " << widths << ", banks " << banksMember_->computeNodeCount() << ", drafter context "
        << commitMember_->computeNodeCount());
    auto parent = worker.createGraphCapture(stream_);
    require(parent != nullptr, "original worker cannot create the generation parent");
    buildDSparkCUDAGenerationParent(*parent, {*gateMember_, *draftMember_, DSparkCUDAControlLayout::draftPredicate(selectorDevice_),
        *selectMember_, targets, {DSparkCUDAControlLayout::predicates(selectorDevice_), static_cast<std::size_t>(width_)},
        *banksMember_, *commitMember_, *advanceMember_, *publishMember_}, controlDevice_);
    if (!parent->instantiate() || !parent->hasExecutable())
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA generation parent did not instantiate");
    program->parent = std::move(parent);
    return program;
#endif
}

void DeepSeekV4DSparkCUDAGeneration::admit(DSparkCUDAGenerationRequest request, IWorkerGPUContext &worker)
{
    require(greedy_ && !active_.has_value(), "request must retire before admission changes");
    require(request.comparisons >= 0 && request.comparisons < width_ && request.comparisons <= blockRows_,
        "comparison cap exceeds the admitted retained target width");
    require(request.stops.size() <= static_cast<std::size_t>(kSpeculativeBatchMaxStopTokens) &&
        std::ranges::all_of(request.stops, [&](int t) { return t >= 0 && t < vocab_; }),
        "stop IDs exceed the admitted stop root or vocabulary");
    require(depth_ == DSparkVerificationDepthMode::Fixed ||
        (request.price.transactionNanoseconds && request.price.entries >= width_), "adaptive depth needs a price for every retained width");
    const Program *program = greedy_.get();
    if (const auto *compact = std::get_if<DSparkCUDACompactRequest>(&request.sampling))
    {
        require(compact->topK >= 0 && compact->topK <= std::min(vocab_, kMaxTopK) && compact->topP > 0.f && compact->topP <= 1.f &&
            std::isfinite(compact->temperature) && compact->temperature > 0.f && request.seed != 0,
            "sampled requests need no top-k or one within the device sampler's support, and a nonzero seed");
    }
    if (request.sampling != DSparkCUDALaw(DSparkCUDAGreedyRequest{}))
    {
        if (!other_ || other_->law != request.sampling)
        {
            other_.reset(); // Retire the previous law before its successor claims native graph storage.
            other_ = record(request.sampling, worker);
        }
        program = other_.get();
    }
    active_.emplace(Active{request.comparisons, request.seed, request.stops, request.price, program});
}

void DeepSeekV4DSparkCUDAGeneration::reset() noexcept
{
    // Device words are fully republished by the next admission; only host request data retires here.
    active_.reset();
    observed_.control.fill(0);
    observed_.anchor = -1;
}

bool DeepSeekV4DSparkCUDAGeneration::fresh() const noexcept
{
    return !active_.has_value() || !active_->started;
}

DSparkResponsePublication DeepSeekV4DSparkCUDAGeneration::observedView() noexcept
{
    return {observed_.control.data(), observed_.response.data(), &observed_.anchor, responseCapacity_, vocab_};
}

void DeepSeekV4DSparkCUDAGeneration::publishFreshWindow(int budget, DSparkBudgetBoundary boundary)
{
    const auto &request = *active_;
    // Controller: healthy, budgeted, nothing emitted, no carried output.
    controlStaging_.fill(0);
    controlStaging_[kDeviceGenerationControlOk] = 1;
    controlStaging_[kDeviceGenerationControlRemainingTokenCount] = budget;
    // Selector: one live request, its stop extent and a one-band schedule at its cap.
    std::fill(selectorStaging_.begin(), selectorStaging_.end(), 0);
    const DSparkCUDAControlLayout layout(width_, kDSparkCUDADepthBandCapacity);
    selectorStaging_[DSparkCUDAControlLayout::kActiveRequests] = 1;
    selectorStaging_[DSparkCUDAControlLayout::kActiveStopCount] = static_cast<std::int32_t>(request.stops.size());
    selectorStaging_[DSparkCUDAControlLayout::kBudgetBoundary] = static_cast<std::int32_t>(boundary);
    *layout.bands(selectorStaging_.data()) = DSparkDepthBand{1, 1, request.comparisons};
    if (depth_ == DSparkVerificationDepthMode::ConfidenceCost)
        std::copy_n(request.price.transactionNanoseconds, width_, layout.prices(selectorStaging_.data()));
    seedStaging_ = request.seed;
    stopStaging_.fill(-1);
    std::ranges::copy(request.stops, stopStaging_.begin());
    const int ordinal = device_.ordinal;
    if (!backend_->hostToDeviceOnStream(controlDevice_, controlStaging_.data(), sizeof(controlStaging_), ordinal, stream_) ||
        !backend_->hostToDeviceOnStream(selectorDevice_, selectorStaging_.data(),
            selectorStaging_.size() * sizeof(std::int32_t), ordinal, stream_) ||
        !backend_->hostToDeviceOnStream(stopsDevice_, stopStaging_.data(), sizeof(stopStaging_), ordinal, stream_) ||
        !backend_->hostToDeviceOnStream(seedDevice_, &seedStaging_, sizeof(seedStaging_), ordinal, stream_))
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not publish its request admission");
    // Order the first condition after the ordinary prefill's logits producer, and every round after the admission of the token history.
    if (!arena_.prepareForRead(B::LOGITS, device_, stream_) || !arena_.prepareForRead(B::MTP_GENERATED_TOKEN_COUNTS, device_, stream_) ||
        !arena_.prepareForRead(B::MTP_GREEDY_PENALTY_POLICY, device_, stream_) || !request.program->first->launch())
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not publish its first condition");
}

void DeepSeekV4DSparkCUDAGeneration::publishResumedWindow(int budget, DSparkBudgetBoundary boundary)
{
    // The observation authenticates the pause; the device row is only rearmed.
    require(resumeDSparkPublicationWindow(observedView(), budget), "step cannot follow a terminal or unretired publication");
    // Words [Remaining, ModelStopped, RequestComplete] are contiguous and now authenticated.
    static_assert(kDeviceGenerationControlModelStopped == kDeviceGenerationControlRemainingTokenCount + 1 &&
        kDeviceGenerationControlRequestComplete == kDeviceGenerationControlRemainingTokenCount + 2);
    std::copy_n(observed_.control.data() + kDeviceGenerationControlRemainingTokenCount, 3,
        controlStaging_.data() + kDeviceGenerationControlRemainingTokenCount);
    if (!backend_->hostToDeviceOnStream(controlDevice_ + kDeviceGenerationControlRemainingTokenCount,
            controlStaging_.data() + kDeviceGenerationControlRemainingTokenCount, 3 * sizeof(std::int32_t),
            device_.ordinal, stream_))
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not rearm its paused window");
    selectorStaging_[DSparkCUDAControlLayout::kBudgetBoundary] = static_cast<std::int32_t>(boundary);
    if (!backend_->hostToDeviceOnStream(selectorDevice_ + DSparkCUDAControlLayout::kBudgetBoundary,
            selectorStaging_.data() + DSparkCUDAControlLayout::kBudgetBoundary, sizeof(std::int32_t), device_.ordinal, stream_))
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not publish its window boundary");
}

SpeculativeTicket DeepSeekV4DSparkCUDAGeneration::observeTicket()
{
    // The fixed controller row and the selected width; the event ends this one small copy.
    std::int32_t width = -1;
    const int ordinal = device_.ordinal;
    if (!backend_->deviceToHostOnStream(observed_.control.data(), controlDevice_, sizeof(observed_.control), ordinal, stream_) ||
        !backend_->deviceToHostOnStream(&width, selectorDevice_ + DSparkCUDAControlLayout::kTargetInputRows, sizeof(width), ordinal, stream_) ||
        !backend_->recordEvent(ticketEvent_, ordinal, stream_) || !backend_->waitForEvent(ticketEvent_, ordinal))
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not observe its transaction ticket");
    const auto &c = observed_.control;
    return {.healthy = c[kDeviceGenerationControlOk] == 1, .complete = c[kDeviceGenerationControlRequestComplete] != 0,
        .transactions = c[kDeviceGenerationControlTransactionCount],
        .committedRows = c[kDeviceGenerationControlPublishedStateCommitCount], .width = width};
}

void DeepSeekV4DSparkCUDAGeneration::runTicketedWindow(int transactions, int committedRows)
{
    const auto &program = *active_->program;
    SpeculativeTicketCursor tickets(width_, transactions, committedRows);
    if (!program.propose->launchOnStream(stream_))
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not launch its first proposal");
    while (const int width = tickets.accept(observeTicket()))
        host_->launch(width, tickets, [&](void *stream) {
            return stream == stream_ && program.commits.at(static_cast<std::size_t>(width) - 1)->launchOnStream(stream);
        });
    host_->finishWindow(tickets);
}

void DeepSeekV4DSparkCUDAGeneration::observeTerminal(int first)
{
    // The only host boundary: the fixed controller row and anchor, then the new response interval.
    const int ordinal = device_.ordinal;
    if (!backend_->deviceToHostOnStream(observed_.control.data(), controlDevice_, sizeof(observed_.control), ordinal, stream_) ||
        !backend_->deviceToHostOnStream(&observed_.anchor, anchorDevice_, sizeof(std::int32_t), ordinal, stream_) ||
        !backend_->synchronizeStream(stream_, ordinal))
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not observe its terminal controller");
    const int last = observed_.control[kDeviceGenerationControlResponseTokenCount];
    if (observed_.control[kDeviceGenerationControlOk] != 1 || observed_.control[kDeviceGenerationControlRequestComplete] != 1 ||
        last < first || last > responseCapacity_)
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA did not retire an authenticated window (error " +
            std::to_string(observed_.control[kDeviceGenerationControlErrorCode]) + ")");
    if (last > first &&
        (!backend_->deviceToHostOnStream(observed_.response.data() + first, responseDevice_ + first,
             static_cast<std::size_t>(last - first) * sizeof(std::int32_t), ordinal, stream_) ||
         !backend_->synchronizeStream(stream_, ordinal)))
        throw std::runtime_error("DeepSeek-V4 DSpark CUDA could not observe its response interval");
}

DSparkCUDAWindowResult DeepSeekV4DSparkCUDAGeneration::decode(DeviceGraphExecutor &executor, IDeviceContext &context,
    std::int32_t &frontier, DecodeStepBudget budget)
{
    require(active_.has_value() && active_->program && executor.arena() == &arena_ && context.deviceId() == device_,
        "unadmitted request or foreign execution actor");
    const auto &c = observed_.control;
    const bool starting = !active_->started;
    const int first = starting ? 0 : c[kDeviceGenerationControlResponseTokenCount];
    const int initialFrontier = frontier;
    require(initialFrontier > 0 && initialFrontier < contextLimit_ && first >= 0 && first < responseCapacity_,
        "step exceeds original prefill frontier or response capacity");
    // The end of the admitted response root is terminal even for a publication window.
    const int responseRoom = responseCapacity_ - first;
    if (budget.tokens() >= responseRoom) budget = DecodeStepBudget::hardLimit(responseRoom);
    const auto before = starting ? decltype(observed_.control){} : observed_.control;
    const auto boundary = budget.boundary() == DecodeStepBudgetBoundary::PublicationWindow
        ? DSparkBudgetBoundary::PublicationWindow : DSparkBudgetBoundary::Terminal;
    if (starting) publishFreshWindow(budget.tokens(), boundary);
    else publishResumedWindow(budget.tokens(), boundary);
    active_->started = true;
    if (ticketed_)
        runTicketedWindow(before[kDeviceGenerationControlTransactionCount], before[kDeviceGenerationControlPublishedStateCommitCount]);
    // Otherwise one launch; the device controller iterates until pause or terminal.
    else if (!active_->program->parent->launch()) throw std::runtime_error("DeepSeek-V4 DSpark CUDA generation parent launch failed");
    observeTerminal(first);
    const auto delta = [&](int index) { return c[index] - before[index]; };
    // The device cache owns the frontier; its committed rows are the controller's state count.
    frontier = initialFrontier + delta(kDeviceGenerationControlPublishedStateCommitCount);
    const int last = c[kDeviceGenerationControlResponseTokenCount];
    DSparkCUDAWindowResult result{};
    result.tokens = {observed_.response.data() + first, static_cast<std::size_t>(last - first)};
    result.committed = frontier - initialFrontier;
    result.transactions = delta(kDeviceGenerationControlTransactionCount);
    result.attempted = delta(kDeviceGenerationControlAttemptedDraftTokenCount);
    result.accepted = delta(kDeviceGenerationControlAcceptedSpeculativeTokenCount);
    result.rejectedTransactions = delta(kDeviceGenerationControlRejectedTransactionCount);
    result.verifierRows = delta(kDeviceGenerationControlVerifierTokenCount);
    result.lastDepth = c[kDeviceGenerationControlLastTransactionDraftDepth];
    result.lastEmitted = c[kDeviceGenerationControlLastTransactionEmittedTokenCount];
    result.paused = dsparkPublicationWindowCanContinue(observedView());
    result.stopped = c[kDeviceGenerationControlModelStopped] != 0;
    result.contextExhausted = frontier == contextLimit_;
    return result;
}
} // namespace llaminar2::deepseek4
