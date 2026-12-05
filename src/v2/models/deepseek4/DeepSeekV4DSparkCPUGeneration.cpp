/**
 * @file DeepSeekV4DSparkCPUGeneration.cpp
 * @brief Execute actual prepared CPU target-plus-drafter transactions and canonical response publication.
 */
#include "DeepSeekV4DSparkCPUGeneration.h"

#include "DeepSeekV4Graph.h"
#include "execution/local_execution/device/WorkspaceAllocator.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "memory/BufferArena.h"
#include "tensors/TensorClasses.h"

#include <algorithm>
#include <climits>

namespace llaminar2::deepseek4
{
namespace
{
using namespace sampling_math;
using B = BufferId;
constexpr auto origin = DSparkWindowOrigin::MayStartWithAuthoredForce;

/** @brief Report a broken request or original graph binding before publishing output. */
void require(bool valid, const char *why)
{
    if (!valid) throw std::invalid_argument(std::string("DeepSeek-V4 CPU generation: ") + why);
}

/** @return Borrow the ordinary participant's existing arena without materializing another owner. */
BufferArena &originalArena(const DeepSeekV4Graph &graph)
{
    auto *arena = graph.arena();
    require(arena && arena->isAllocated() && graph.config().default_device.is_cpu(), "ordinary target arena is not materialized");
    return *arena;
}

/** @return Ordinary prefill logits from the original arena, not the grouped verifier publication. */
std::span<const float> bindPrefillLogits(const BufferArena &arena, DeviceId device, int vocab)
{
    const auto *logits = dynamic_cast<const FP32Tensor *>(arena.getTensor(B::LOGITS));
    require(logits && logits->home_device() == device && logits->transferStorageOwner() == logits &&
        logits->typed_data() && vocab > 0 && logits->numel() == static_cast<std::size_t>(vocab),
        "ordinary prefill did not bind one native vocabulary row");
    return {logits->typed_data(), logits->numel()};
}

/** @brief Seal the target's joined prefill before creating its tentative alternatives. */
DeepSeekV4Graph &sealPrefill(DeepSeekV4Graph &original, const std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> &sidecar)
{
    original.sealCPUPairedPrefill(sidecar);
    return original;
}

/** @return Immutable original manifest of the prepared sidecar. */
const DeepSeekV4DSparkManifest &manifest(const std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> &source)
{
    require(static_cast<bool>(source), "original prepared sidecar is missing");
    return source->manifest();
}

/** @brief Invoke one prepared CPU graph; an execution failure is fatal, not an ordinary decode fallback. */
void execute(ComputeGraph &graph, DeviceGraphExecutor &executor, IDeviceContext &context)
{
    if (!executor.execute(graph, &context)) throw std::runtime_error("DeepSeek-V4 DSpark native CPU graph failed");
}
} // namespace

DSparkCPUGeneration::DSparkCPUGeneration(const DSparkCPUCanonicalStorage &storage, DeepSeekV4Graph &original, IKVCache &cache,
    const FrozenModelWeightSet &targetWeights, std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> sidecar,
    DSparkDraftHeadPolicy authoredDraft, std::shared_ptr<PhysicalMemoryAuthority> memory)
    : arena_(originalArena(original)), contextLimit_(storage.contextLimit()), draftLimit_(manifest(sidecar).contextLimit()),
      blockRows_(manifest(sidecar).blockSize()), width_(storage.target().pending()->geometry().maxRows), targetSupport_(storage.targetSupport()),
      device_(original.config().default_device), prefillLogits_(bindPrefillLogits(arena_, device_, manifest(sidecar).block().vocab)),
      binding_(storage.bind(arena_, std::move(memory))), view_(binding_.operands()),
      target_(sealPrefill(original, sidecar), cache, storage.target()),
      state_(target_, {.owner = device_, .originalFrontier = &view_.transaction.before,
          .executedRows = &view_.transaction.evaluated, .acceptedRows = &view_.transaction.accepted}, sidecar),
      greedyDraft_(DSparkCPUProposalGraph::build(sidecar, targetWeights,
          {&view_.transaction.before, view_.response.anchor, nullptr}, DSparkDraftHeadPolicy::greedy(), arena_)),
      compactDraft_(DSparkCPUProposalGraph::build(sidecar, targetWeights,
          {&view_.transaction.before, view_.response.anchor, &view_.transaction.seed}, authoredDraft, arena_))
{
    require(authoredDraft.selection == DSparkDraftSelection::Stochastic && authoredDraft.topK == storage.proposalSupport(),
        "paired native generation needs the exact authored compact draft law alongside greedy");
    reset();
}

void DSparkCPUGeneration::appendWorkspaceParticipants(std::vector<WorkspaceGraphParticipant> &family)
{
    using W = WorkspaceGraphParticipantRole;
    for (const auto &leaf : target_.leaves()) family.push_back({.graph = &leaf, .role = W::GroupedVerifier});
    family.push_back({.graph = &greedyDraft_, .role = W::Prefill});
    family.push_back({.graph = &compactDraft_, .role = W::Prefill});
    state_.appendWorkspaceParticipants(family);
}

void DSparkCPUGeneration::admit(DSparkCPUGenerationRequest request)
{
    require(!active_ && fresh() && request.comparisons >= 0 && request.comparisons < width_ &&
        request.comparisons <= blockRows_ && request.stops.size() <= static_cast<std::size_t>(INT_MAX) &&
        std::ranges::all_of(request.stops, [&](int t) { return t >= 0 && t < view_.response.vocab; }),
        "request must retire before admission changes, and use an admitted cap and stop vocabulary");
    using Law = std::variant<DSparkCPUGreedyTarget, DSparkCPUCompactTarget>;
    const auto *compact = std::get_if<DSparkCPUCompactRequest>(&request.sampling);
    require(!compact || compact->topK <= targetSupport_, "requested target law exceeds its admitted compact support");
    const Law operands = compact ? Law(DSparkCPUCompactTarget{.topK = compact->topK, .topP = compact->topP,
        .temperature = compact->temperature, .seed = &view_.transaction.seed, .draft = view_.draft, .ids = view_.targetIds,
        .mass = view_.targetMass, .scratch = view_.targetScratch, .comparisons = view_.comparisons})
        : Law(DSparkCPUGreedyTarget{view_.targetIds, view_.targetScratch});
    active_.emplace(Active{DSparkCPUTargetSampler(view_.response.vocab, width_, operands),
        compact ? DSparkDraftSelection::Stochastic : DSparkDraftSelection::Greedy, request.comparisons, request.stops});
    view_.transaction.seed = request.seed;
}

void DSparkCPUGeneration::reset() noexcept
{
    active_.reset();
    std::fill_n(view_.response.control, kDeviceGenerationControlCount, 0);
    *view_.response.anchor = -1;
    view_.transaction = {};
}

bool DSparkCPUGeneration::fresh() const noexcept
{
    const auto *c = view_.response.control;
    return *view_.response.anchor == -1 && c[kDeviceGenerationControlOk] == 0 &&
        c[kDeviceGenerationControlRequestComplete] == 0 && c[kDeviceGenerationControlErrorCode] == 0 &&
        c[kDeviceGenerationControlRemainingTokenCount] == 0 && c[kDeviceGenerationControlResponseTokenCount] == 0 &&
        c[kDeviceGenerationControlTransactionCount] == 0;
}

void DSparkCPUGeneration::requireOriginalExecution(const DeviceGraphExecutor &executor, const IDeviceContext &context) const
{
    require(active_ && executor.arena() == &arena_ && context.deviceId() == device_, "unadmitted request or foreign execution actor");
}

void DSparkCPUGeneration::computeTarget(DeviceGraphExecutor &executor, IDeviceContext &context,
    DSparkVerificationDepth depth, int before, int anchor)
{
    if (!publishDSparkTargetInputRows(depth, before, anchor, contextLimit_, view_.response.vocab, view_.targetInput))
        throw std::runtime_error("DeepSeek-V4 DSpark exact CPU target input publication failed");
    arena_.markWritten(B::MTP_VERIFIER_INPUT_TOKENS, device_, nullptr);
    arena_.markWritten(B::MTP_VERIFIER_POSITION_IDS, device_, nullptr);
    view_.transaction.evaluated = depth.targetInputRows();
    execute(target_.leaf(view_.transaction.evaluated), executor, context);
}

void DSparkCPUGeneration::publishFreshStop(int token)
{
    auto *c = view_.response.control;
    const int first = c[kDeviceGenerationControlResponseTokenCount];
    require(first >= 0 && first < view_.response.responseCapacity && c[kDeviceGenerationControlRemainingTokenCount] > 0 &&
        c[kDeviceGenerationControlNextLeadingCommittedOutputCount] == 0, "fresh stop has no exact output position");
    view_.response.response[first] = token;
    c[kDeviceGenerationControlResponseTokenCount] = first + 1;
    --c[kDeviceGenerationControlRemainingTokenCount];
    c[kDeviceGenerationControlModelStopped] = 1;
    c[kDeviceGenerationControlRequestComplete] = 1;
    c[kDeviceGenerationControlLastTransactionDraftDepth] = 0;
    c[kDeviceGenerationControlLastTransactionEmittedTokenCount] = 1;
    *view_.response.anchor = -1;
}

DSparkCPUWindowResult DSparkCPUGeneration::decode(DeviceGraphExecutor &executor, IDeviceContext &context,
    std::int32_t &frontier, DecodeStepBudget budget)
{
    requireOriginalExecution(executor, context);
    auto *c = view_.response.control;
    const int initialFrontier = frontier, first = c[kDeviceGenerationControlResponseTokenCount];
    require(initialFrontier > 0 && initialFrontier < contextLimit_ && first >= 0 &&
        first < view_.response.responseCapacity, "step exceeds original prefill frontier or response capacity");
    // A public caller may request more output than can fit in the admitted
    // response root. Its end is terminal even for a publication window. The
    // verifier separately limits live work by the original context frontier.
    const int responseRoom = view_.response.responseCapacity - first;
    if (budget.tokens() >= responseRoom) budget = DecodeStepBudget::hardLimit(responseRoom);
    const auto &request = *active_;
    if (fresh())
    {
        const int chosen = request.sampler.first(prefillLogits_, frontier);
        require(chosen >= 0 && chosen < view_.response.vocab, "ordinary prefill failed to sample its first condition");
        *view_.response.anchor = chosen;
        c[kDeviceGenerationControlOk] = 1;
        c[kDeviceGenerationControlRemainingTokenCount] = budget.tokens();
    }
    else require(resumeDSparkPublicationWindow(view_.response, budget.tokens(), origin), "step cannot follow a terminal or unretired publication");
    const auto snapshot = [&] {
        return std::array{c[kDeviceGenerationControlTransactionCount], c[kDeviceGenerationControlAttemptedDraftTokenCount],
            c[kDeviceGenerationControlAcceptedSpeculativeTokenCount], c[kDeviceGenerationControlRejectedTransactionCount],
            c[kDeviceGenerationControlVerifierTokenCount]};
    };
    const auto originalWork = snapshot();
    while (c[kDeviceGenerationControlOk] == 1 && c[kDeviceGenerationControlRequestComplete] == 0)
    {
        const int before = frontier, anchor = *view_.response.anchor;
        const int carried = c[kDeviceGenerationControlNextLeadingCommittedOutputCount];
        require(before >= 0 && before < contextLimit_ && anchor >= 0 && anchor < view_.response.vocab && (carried == 0 || carried == 1),
            "invalid original sequence frontier or condition");
        const auto visibility = carried ? DSparkAnchorVisibility::AlreadyEmitted : DSparkAnchorVisibility::PendingOutput;
        const auto boundary = budget.boundary() == DecodeStepBudgetBoundary::PublicationWindow
            ? DSparkBudgetBoundary::PublicationWindow : DSparkBudgetBoundary::Terminal;
        auto bounds = DSparkPublicationBounds{anchor, visibility, c[kDeviceGenerationControlRemainingTokenCount],
            contextLimit_ - before, view_.response.vocab, 0, request.stops.data(), static_cast<int>(request.stops.size()), boundary};
        if (dsparkIsStop(bounds, anchor)) { publishFreshStop(anchor); break; }
        const DSparkVerificationDepthInput live{blockRows_, request.comparisons, contextLimit_ - before,
            bounds.remainingOutputs, visibility, false, draftLimit_ - before};
        const auto depth = chooseDSparkVerificationDepth(DSparkVerificationDepthMode::Fixed, live, nullptr, {});
        require(depth.valid(), "fixed comparison depth is not admitted for this exact request");
        view_.transaction.before = before;
        if (depth.proposals > 0)
            execute(request.draft == DSparkDraftSelection::Greedy ? greedyDraft_ : compactDraft_, executor, context);
        computeTarget(executor, context, depth, before, anchor);
        bounds.proposals = depth.proposals;
        const int evaluated = view_.transaction.evaluated;
        const auto decision = request.sampler.decide(view_.logits.first(static_cast<std::size_t>(evaluated) * bounds.vocab),
            bounds, {view_.targetInput.tokens, evaluated, before});
        if (!decision.valid()) throw std::runtime_error("DeepSeek-V4 DSpark CPU target decision is invalid");
        view_.transaction.accepted = decision.prefix().targetRowsToCommit;
        state_.publish(executor, context);
        frontier = before + view_.transaction.accepted;
        if (!finalizeDSparkResponse(decision, view_.targetInput.tokens, frontier, view_.response))
            throw std::runtime_error("DeepSeek-V4 DSpark CPU canonical response publication failed");
    }
    const int last = c[kDeviceGenerationControlResponseTokenCount];
    if (c[kDeviceGenerationControlOk] != 1 || c[kDeviceGenerationControlRequestComplete] != 1 || last < first || frontier < initialFrontier)
        throw std::runtime_error("DeepSeek-V4 DSpark CPU did not retire an authenticated window");
    const auto work = snapshot();
    return {{view_.response.response + first, static_cast<std::size_t>(last - first)}, frontier - initialFrontier,
        work[0] - originalWork[0], work[1] - originalWork[1], work[2] - originalWork[2],
        work[3] - originalWork[3], work[4] - originalWork[4],
        c[kDeviceGenerationControlLastTransactionDraftDepth], c[kDeviceGenerationControlLastTransactionEmittedTokenCount],
        dsparkPublicationWindowCanContinue(view_.response, origin), c[kDeviceGenerationControlModelStopped] != 0, frontier == contextLimit_};
}

DSparkCPUForcedOutput DSparkCPUGeneration::force(DeviceGraphExecutor &executor, IDeviceContext &context,
    std::int32_t &frontier, std::int32_t token)
{
    requireOriginalExecution(executor, context);
    if (token < 0 || token >= view_.response.vocab || frontier <= 0 || frontier >= contextLimit_)
        return DSparkCPUForcedOutput::Rejected;
    const bool newRequest = fresh();
    if (!newRequest && !dsparkPublicationWindowCanContinue(view_.response, origin))
        return DSparkCPUForcedOutput::Rejected;
    auto *c = view_.response.control;
    const int first = c[kDeviceGenerationControlResponseTokenCount];
    const int carry = newRequest ? 0 : c[kDeviceGenerationControlNextLeadingCommittedOutputCount];
    const bool stopped = std::ranges::find(active_->stops, token) != active_->stops.end();
    if (first < 0 || first >= view_.response.responseCapacity || contextLimit_ - frontier < carry + (stopped ? 0 : 1) ||
        !dsparkCountCanAdvance(c[kDeviceGenerationControlPublishedStateCommitCount], carry))
        return DSparkCPUForcedOutput::Rejected;
    if (carry != 0)
    {
        view_.transaction.before = frontier;
        computeTarget(executor, context, {0}, frontier, *view_.response.anchor);
        view_.transaction.accepted = 1;
        state_.publish(executor, context);
        ++frontier;
        ++c[kDeviceGenerationControlPublishedStateCommitCount];
    }
    c[kDeviceGenerationControlOk] = 1;
    c[kDeviceGenerationControlRequestComplete] = 1;
    view_.response.response[first] = token;
    c[kDeviceGenerationControlResponseTokenCount] = first + 1;
    c[kDeviceGenerationControlModelStopped] = stopped ? 1 : 0;
    c[kDeviceGenerationControlNextLeadingCommittedOutputCount] = stopped ? 0 : 1;
    *view_.response.anchor = stopped ? -1 : token;
    return stopped ? DSparkCPUForcedOutput::Stopped : DSparkCPUForcedOutput::PendingInput;
}
} // namespace llaminar2::deepseek4
