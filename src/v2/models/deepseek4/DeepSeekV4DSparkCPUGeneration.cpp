/**
 * @file DeepSeekV4DSparkCPUGeneration.cpp
 * @brief Execute actual prepared CPU target-plus-drafter transactions and canonical response publication.
 */
#include "DeepSeekV4DSparkCPUGeneration.h"

#include "DeepSeekV4Graph.h"
#include "DeepSeekV4NextNCPUGraph.h"
#include "execution/local_execution/device/WorkspaceAllocator.h"
#include "execution/local_execution/graph/DeviceGraphExecutor.h"
#include "execution/moe/CpuRoutedExpertStorageCache.h"
#include "memory/BufferArena.h"
#include "tensors/TensorClasses.h"
#include "utils/Logger.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>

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
DeepSeekV4Graph &sealPrefill(DeepSeekV4Graph &original, const std::shared_ptr<const DeepSeekV4PreparedDrafter> &sidecar)
{
    original.sealCPUPairedPrefill(sidecar);
    return original;
}

/** @return Immutable original manifest of the prepared sidecar. */
const DeepSeekV4DrafterManifest &manifest(const std::shared_ptr<const DeepSeekV4PreparedDrafter> &source)
{
    require(static_cast<bool>(source), "original prepared sidecar is missing");
    return source->manifest();
}

/** @return The retained draft graph family of this pair's method under one immutable proposal law. */
std::vector<ComputeGraph> buildDraftFamily(const std::shared_ptr<const DeepSeekV4PreparedDrafter> &sidecar,
    const FrozenModelWeightSet &target, DSparkCPUTransactionWords &words, const std::int32_t *anchor,
    DSparkCPUCausalStoppingControl *stopping, DSparkDraftHeadPolicy policy, const BufferArena &arena)
{
    const auto *seed = policy.selection == DSparkDraftSelection::Greedy ? nullptr : &words.seed;
    std::vector<ComputeGraph> family;
    if (manifest(sidecar).method() == DrafterMethod::LearnedNextN)
    {
        family.push_back(buildNextNCPUStepGraph(sidecar, target, {&words.before, anchor, seed, &words.step}, policy, arena));
        return family;
    }
    const int rows = manifest(sidecar).blockSize();
    family.reserve(static_cast<std::size_t>(rows));
    for (int cap = 1; cap <= rows; ++cap)
        family.push_back(DSparkCPUProposalGraph::build(
            sidecar, target, {&words.before, anchor, seed, stopping}, policy, arena, cap));
    return family;
}

/** @brief Invoke one prepared CPU graph; an execution failure is fatal, not an ordinary decode fallback. */
void execute(ComputeGraph &graph, DeviceGraphExecutor &executor, IDeviceContext &context)
{
    if (!executor.execute(graph, &context)) throw std::runtime_error("DeepSeek-V4 DSpark native CPU graph failed");
}
} // namespace

DSparkCPUGeneration::DSparkCPUGeneration(const DSparkCPUCanonicalStorage &storage, DeepSeekV4Graph &original, IKVCache &cache,
    const FrozenModelWeightSet &targetWeights, std::shared_ptr<const DeepSeekV4PreparedDrafter> sidecar,
    DSparkDraftHeadPolicy authoredDraft, std::shared_ptr<PhysicalMemoryAuthority> memory)
    : arena_(originalArena(original)), contextLimit_(storage.contextLimit()), draftLimit_(manifest(sidecar).contextLimit()),
      blockRows_(manifest(sidecar).method() == DrafterMethod::DSparkBlock ? manifest(sidecar).blockSize()
          : std::max(1, storage.target().pending()->geometry().maxRows - 1)), width_(storage.target().pending()->geometry().maxRows), targetSupport_(storage.targetSupport()), method_(manifest(sidecar).method()),
      device_(original.config().default_device), prefillLogits_(bindPrefillLogits(arena_, device_, manifest(sidecar).block().vocab)),
      binding_(storage.bind(arena_, std::move(memory))), view_(binding_.operands()),
      target_(sealPrefill(original, sidecar), cache, storage.target()),
      state_(target_, {.owner = device_, .originalFrontier = &view_.transaction.before,
          .executedRows = &view_.transaction.evaluated, .acceptedRows = &view_.transaction.accepted}, sidecar),
      greedyDraftByCap_(buildDraftFamily(sidecar, targetWeights, view_.transaction, view_.response.anchor, &stoppingControl_, DSparkDraftHeadPolicy::greedy(), arena_)),
      compactDraftByCap_(buildDraftFamily(sidecar, targetWeights, view_.transaction, view_.response.anchor, &stoppingControl_, authoredDraft, arena_)),
      storageCache_(original.config().moe.cpu_expert_storage_cache)
{
    require(authoredDraft.selection == DSparkDraftSelection::Stochastic && authoredDraft.topK == storage.proposalSupport(),
        "paired native generation needs the exact authored compact draft law alongside greedy");
    reset();
}

void DSparkCPUGeneration::appendWorkspaceParticipants(std::vector<WorkspaceGraphParticipant> &family)
{
    using W = WorkspaceGraphParticipantRole;
    for (const auto &leaf : target_.leaves()) family.push_back({.graph = &leaf, .role = W::GroupedVerifier});
    for (const auto &g : greedyDraftByCap_) family.push_back({.graph = &g, .role = W::Prefill});
    for (const auto &g : compactDraftByCap_) family.push_back({.graph = &g, .role = W::Prefill});
    state_.appendWorkspaceParticipants(family);
}

void DSparkCPUGeneration::admit(DSparkCPUGenerationRequest request)
{
    require(!active_ && fresh() && request.comparisons >= 0 && request.comparisons < width_ &&
        request.comparisons <= blockRows_ && request.stops.size() <= static_cast<std::size_t>(INT_MAX) &&
        (request.depth == DSparkVerificationDepthMode::Fixed ||
            (request.price.transactionNanoseconds && request.price.entries > request.comparisons)) &&
        std::ranges::all_of(request.stops, [&](int t) { return t >= 0 && t < view_.response.vocab; }),
        "request must retire before admission changes, and use an admitted cap and stop vocabulary");
    using Law = std::variant<DSparkCPUGreedyTarget, DSparkCPUCompactTarget, DSparkCPUSamplerTarget>;
    const auto *general = std::get_if<DSparkCPUSamplerRequest>(&request.sampling);
    const auto *compact = std::get_if<DSparkCPUCompactRequest>(&request.sampling);
    require(!compact || compact->topK <= targetSupport_, "requested target law exceeds its admitted compact support");
    const Law operands = general ? Law(DSparkCPUSamplerTarget{.law = general->law, .history = general->history,
        .seed = &view_.transaction.seed, .draft = view_.draft, .comparisons = view_.comparisons}) : compact ? Law(DSparkCPUCompactTarget{.topK = compact->topK, .topP = compact->topP,
        .temperature = compact->temperature, .seed = &view_.transaction.seed, .draft = view_.draft, .ids = view_.targetIds,
        .mass = view_.targetMass, .scratch = view_.targetScratch, .comparisons = view_.comparisons})
        : Law(DSparkCPUGreedyTarget{view_.targetIds, view_.targetScratch});
    active_.emplace(Active{DSparkCPUTargetSampler(view_.response.vocab, width_, operands),
        compact || (general && !general->law.is_greedy()) ? DSparkDraftSelection::Stochastic : DSparkDraftSelection::Greedy, request.comparisons, request.stops,
        request.depth, request.price, request.calibrateRuntimePrice});
    view_.transaction.seed = request.seed;
}

void DSparkCPUGeneration::reset() noexcept
{
    active_.reset();
    std::fill_n(view_.response.control, kDeviceGenerationControlCount, 0);
    *view_.response.anchor = -1;
    view_.transaction = {};
    stoppingControl_ = {};
    lastDraftActiveCap_ = 0;
    if (storageCache_)
        storageCache_->clearDraftHorizon();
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

DSparkVerificationPrice DSparkCPUGeneration::activePrice(const Active &request) const noexcept
{
    if (request.calibrateRuntimePrice && priceCalibrator_.calibrated())
        return priceCalibrator_.price();
    return request.price;
}

void DSparkCPUGeneration::recordCalibrationSample(int probedK, std::uint64_t draftNs, std::uint64_t targetNs)
{
    using Phase = RuntimePriceCalibrator::Phase;
    if (priceCalibrator_.phase == Phase::ProbeLow)
    {
        priceCalibrator_.kLow = probedK;
        priceCalibrator_.draftLowNs = draftNs;
        priceCalibrator_.targetLowNs = targetNs;
        priceCalibrator_.phase = Phase::ProbeHigh;
        return;
    }
    if (priceCalibrator_.phase != Phase::ProbeHigh)
        return;

    priceCalibrator_.kHigh = probedK;
    priceCalibrator_.draftHighNs = draftNs;
    priceCalibrator_.targetHighNs = targetNs;

    const int dk = std::max(1, priceCalibrator_.kHigh - priceCalibrator_.kLow);
    if (method_ == DrafterMethod::DSparkBlock)
    {
        // Track 113 K-aware pricing: terminal-layer trimming and causal head/Markov early stopping make
        // draft cost increase gently with K (with k=0 skipping target_lm + markov_w2 when !storageCache_).
        const double dLow = static_cast<double>(priceCalibrator_.draftLowNs);
        const double dHigh = static_cast<double>(priceCalibrator_.draftHighNs);
        const double dSlope = (dHigh > dLow) ? ((dHigh - dLow) / static_cast<double>(dk)) : 0.0;
        const double tHigh = static_cast<double>(priceCalibrator_.targetHighNs);
        const double tLow = static_cast<double>(priceCalibrator_.targetLowNs);
        const double tSlope = (tHigh > tLow) ? ((tHigh - tLow) / static_cast<double>(dk)) : 0.0;
        const double tZero = std::max(0.5 * tLow, tLow - tSlope * static_cast<double>(priceCalibrator_.kLow));
        for (int k = 0; k < RuntimePriceCalibrator::kEntries; ++k)
        {
            const double dEst = (k == 0 && !storageCache_)
                ? (0.78 * std::min(dLow, dHigh))
                : std::max(std::min(dLow, dHigh), dLow + dSlope * static_cast<double>(k - priceCalibrator_.kLow));
            const double total = dEst + tZero + tSlope * static_cast<double>(k);
            priceCalibrator_.table[static_cast<std::size_t>(k)] =
                std::max<std::uint64_t>(1u, static_cast<std::uint64_t>(total));
        }
    }
    else
    {
        // Recurrent NextN drafter runs K draft steps + target verification of K+1 rows.
        const double totHigh = static_cast<double>(priceCalibrator_.draftHighNs + priceCalibrator_.targetHighNs);
        const double totLow = static_cast<double>(priceCalibrator_.draftLowNs + priceCalibrator_.targetLowNs);
        const double slope = (totHigh > totLow) ? ((totHigh - totLow) / static_cast<double>(dk)) : 0.0;
        const double tZero = std::max(0.5 * totLow, totLow - slope * static_cast<double>(priceCalibrator_.kLow));
        for (int k = 0; k < RuntimePriceCalibrator::kEntries; ++k)
        {
            const double total = tZero + slope * static_cast<double>(k);
            priceCalibrator_.table[static_cast<std::size_t>(k)] =
                std::max<std::uint64_t>(1u, static_cast<std::uint64_t>(total));
        }
    }
    // Enforce non-decreasing monotonicity against clock jitter.
    for (int k = 1; k < RuntimePriceCalibrator::kEntries; ++k)
    {
        const auto prev = priceCalibrator_.table[static_cast<std::size_t>(k - 1)];
        auto &cur = priceCalibrator_.table[static_cast<std::size_t>(k)];
        if (cur < prev) cur = prev;
    }

    priceCalibrator_.phase = Phase::Calibrated;
    LOG_INFO("[DSparkPrice] Calibrated portable runtime CPU transaction curve (ms): "
             << "kHigh=" << priceCalibrator_.kHigh
             << "(draft=" << (static_cast<double>(priceCalibrator_.draftHighNs) / 1e6)
             << ",target=" << (static_cast<double>(priceCalibrator_.targetHighNs) / 1e6) << ") "
             << "kLow=" << priceCalibrator_.kLow
             << "(draft=" << (static_cast<double>(priceCalibrator_.draftLowNs) / 1e6)
             << ",target=" << (static_cast<double>(priceCalibrator_.targetLowNs) / 1e6) << ") "
             << "curve[0..5]=["
             << (static_cast<double>(priceCalibrator_.table[0]) / 1e6) << ", "
             << (static_cast<double>(priceCalibrator_.table[1]) / 1e6) << ", "
             << (static_cast<double>(priceCalibrator_.table[2]) / 1e6) << ", "
             << (static_cast<double>(priceCalibrator_.table[3]) / 1e6) << ", "
             << (static_cast<double>(priceCalibrator_.table[4]) / 1e6) << ", "
             << (static_cast<double>(priceCalibrator_.table[5]) / 1e6) << "]");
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

DSparkVerificationDepth DSparkCPUGeneration::propose(DeviceGraphExecutor &executor, IDeviceContext &context,
    DSparkVerificationDepthInput live, int capacity, int forcedDepth)
{
    const auto &request = *active_;
    auto &draftByCap = request.draft == DSparkDraftSelection::Greedy ? greedyDraftByCap_ : compactDraftByCap_;
    const auto price = activePrice(request);
    const auto choose = [&](int available) {
        live.scheduledCap = available;
        return chooseDSparkVerificationDepth(request.depth, live, view_.confidence, price);
    };
    if (method_ == DrafterMethod::DSparkBlock)
    {
        if (forcedDepth == 0)
        {
            lastDraftActiveCap_ = 0;
            return {0};
        }
        const int trimmedCap = (forcedDepth > 0)
            ? std::min(forcedDepth, capacity)
            : dsparkMaxFeasibleDepth(request.depth, capacity, price);
        const int activeCap = std::clamp(trimmedCap, 1, blockRows_);
        lastDraftActiveCap_ = activeCap;
        // Enable exact causal ConfidenceCost early stopping before target_lm (j=0) and each markov_w2 hop (j>0).
        // When SSD H-OPT storageCache_ is active, preserve full activeCap horizon lookahead for prefetching.
        stoppingControl_.enabled =
            (forcedDepth < 0 && request.depth == DSparkVerificationDepthMode::ConfidenceCost && !storageCache_);
        stoppingControl_.liveCapacity = capacity;
        stoppingControl_.price = price;
        stoppingControl_.chosenDepth = -1;
        execute(draftByCap[static_cast<std::size_t>(activeCap - 1)], executor, context);
        if (forcedDepth >= 0)
            return {std::min(forcedDepth, capacity)};
        if (stoppingControl_.enabled)
        {
            if (stoppingControl_.chosenDepth >= 0)
                return {stoppingControl_.chosenDepth};
            if (stoppingControl_.chosenDepth == -2)
                return {};
        }
        return choose(capacity);
    }
    auto &draft = draftByCap.front();
    const int limit = forcedDepth >= 0 ? std::min(forcedDepth, capacity) : capacity;
    DSparkVerificationDepth chosen;
    for (int step = 0; step < limit; ++step)
    {
        view_.transaction.step = step;
        execute(draft, executor, context);
        if (forcedDepth >= 0)
        {
            chosen = {step + 1};
            continue;
        }
        chosen = choose(step + 1);
        if (chosen.proposals <= step) break; // Invalid, or this proposal does not pay for its row.
    }
    return forcedDepth == 0 ? DSparkVerificationDepth{0} : chosen;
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

bool DSparkCPUGeneration::publishLeading(std::int32_t token)
{
    auto *c = view_.response.control;
    const int first = c[kDeviceGenerationControlResponseTokenCount];
    const bool stopped = std::ranges::find(active_->stops, token) != active_->stops.end();
    c[kDeviceGenerationControlOk] = 1;
    c[kDeviceGenerationControlRequestComplete] = 1;
    view_.response.response[first] = token;
    active_->sampler.recordOutputs({&token, 1});
    c[kDeviceGenerationControlResponseTokenCount] = first + 1;
    c[kDeviceGenerationControlModelStopped] = stopped ? 1 : 0;
    c[kDeviceGenerationControlNextLeadingCommittedOutputCount] = stopped ? 0 : 1;
    *view_.response.anchor = stopped ? -1 : token;
    return stopped;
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
        const bool stopped = publishLeading(chosen);
        const bool last = budget.boundary() == DecodeStepBudgetBoundary::RequestHardLimit && budget.tokens() == 1;
        if (last)
        {
            // Nothing may follow a request's own limit.
            *view_.response.anchor = -1;
            c[kDeviceGenerationControlNextLeadingCommittedOutputCount] = 0;
        }
        return {.tokens = {view_.response.response + first, 1}, .committed = 0, .transactions = 0, .attempted = 0, .accepted = 0,
            .rejectedTransactions = 0, .verifierRows = 0, .lastDepth = 0, .lastEmitted = 0,
            .paused = !stopped && !last, .stopped = stopped, .contextExhausted = false};
    }
    // The smallest window that never cuts a transaction short.
    if (const int whole = request.comparisons + 1; budget.tokens() > whole) budget = DecodeStepBudget::window(whole);
    require(resumeDSparkPublicationWindow(view_.response, budget.tokens(), origin), "step cannot follow a terminal or unretired publication");
    const auto snapshot = [&] {
        return std::array{c[kDeviceGenerationControlTransactionCount], c[kDeviceGenerationControlAttemptedDraftTokenCount],
            c[kDeviceGenerationControlAcceptedSpeculativeTokenCount], c[kDeviceGenerationControlRejectedTransactionCount],
            c[kDeviceGenerationControlVerifierTokenCount]};
    };
    const auto originalWork = snapshot();
    int recorded = first;
    const auto boundary = budget.boundary() == DecodeStepBudgetBoundary::PublicationWindow
        ? DSparkBudgetBoundary::PublicationWindow : DSparkBudgetBoundary::Terminal;
    auto publication = view_.response;
    publication.boundary = &boundary;
    publication.transactionOutputs = request.comparisons + 1;
    while (c[kDeviceGenerationControlOk] == 1 && c[kDeviceGenerationControlRequestComplete] == 0)
    {
        const int before = frontier, anchor = *view_.response.anchor;
        const int carried = c[kDeviceGenerationControlNextLeadingCommittedOutputCount];
        require(before >= 0 && before < contextLimit_ && anchor >= 0 && anchor < view_.response.vocab && (carried == 0 || carried == 1),
            "invalid original sequence frontier or condition");
        const auto visibility = carried ? DSparkAnchorVisibility::AlreadyEmitted : DSparkAnchorVisibility::PendingOutput;
        auto bounds = DSparkPublicationBounds{anchor, visibility, c[kDeviceGenerationControlRemainingTokenCount],
            contextLimit_ - before, view_.response.vocab, 0, request.stops.data(), static_cast<int>(request.stops.size()), boundary};
        if (dsparkIsStop(bounds, anchor)) { publishFreshStop(anchor); break; }
        const DSparkVerificationDepthInput live{blockRows_, request.comparisons, contextLimit_ - before,
            bounds.remainingOutputs, visibility, false, draftLimit_ - before};
        const int capacity = dsparkComparisonCapacity(live);
        require(capacity >= 0, "comparison cap is not admitted for this exact request");
        view_.transaction.before = before;

        // Portable once-per-loaded-model runtime price calibration:
        // tx 0..1 warm post-prefill state (including SSD MoE hot-core warmup),
        // tx 2 probes K_lo=1, tx 3 probes K_hi=capacity, then freezes forever.
        // Probed depths depend solely on transaction ordinal (never proposal values), preserving exact sampling.
        using CalPhase = RuntimePriceCalibrator::Phase;
        int forcedDepth = -1;
        bool timingProbe = false;
        const bool canCalibrate =
            request.calibrateRuntimePrice &&
            request.depth == DSparkVerificationDepthMode::ConfidenceCost &&
            !priceCalibrator_.calibrated() &&
            capacity >= 2;
        if (canCalibrate)
        {
            if (priceCalibrator_.phase == CalPhase::Warmup1)
            {
                priceCalibrator_.phase = CalPhase::Warmup2;
            }
            else if (priceCalibrator_.phase == CalPhase::Warmup2)
            {
                priceCalibrator_.phase = CalPhase::ProbeLow;
            }
            else if (priceCalibrator_.phase == CalPhase::ProbeLow)
            {
                forcedDepth = 1;
                timingProbe = true;
            }
            else if (priceCalibrator_.phase == CalPhase::ProbeHigh)
            {
                forcedDepth = capacity;
                timingProbe = true;
            }
        }

        const auto tDraft0 = timingProbe ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        // The draft runs only if at least one proposal could be used.
        const auto depth = capacity > 0 ? propose(executor, context, live, capacity, forcedDepth)
            : chooseDSparkVerificationDepth(request.depth, live, nullptr, activePrice(request));
        if (!depth.valid()) throw std::runtime_error("DeepSeek-V4 drafter published an invalid confidence");
        if (storageCache_)
        {
            const int availableDrafts =
                (capacity > 0)
                    ? (method_ == DrafterMethod::DSparkBlock
                           ? std::min(blockRows_, lastDraftActiveCap_)
                           : depth.proposals)
                    : 0;
            std::array<std::int32_t, 32> horizonTokens{};
            std::array<float, 32> horizonConfs{};
            std::size_t hCount = 0;
            horizonTokens[hCount] = anchor;
            horizonConfs[hCount] = 1.0f;
            ++hCount;
            const int clampedDrafts = std::min(availableDrafts, static_cast<int>(horizonTokens.size()) - 1);
            if (view_.targetInput.proposals && clampedDrafts > 0)
            {
                for (int d = 0; d < clampedDrafts; ++d)
                {
                    const std::int32_t tok = view_.targetInput.proposals[d];
                    if (tok < 0 || tok >= view_.response.vocab)
                        break;
                    float conf = 1.0f;
                    if (view_.confidence && std::isfinite(view_.confidence[d]))
                    {
                        const double c = static_cast<double>(view_.confidence[d]);
                        const double e = std::exp(-std::fabs(c));
                        conf = static_cast<float>(c < 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e));
                    }
                    horizonTokens[hCount] = tok;
                    horizonConfs[hCount] = conf;
                    ++hCount;
                }
            }
            storageCache_->publishDraftHorizon(
                ++horizonStep_,
                depth.proposals,
                std::span<const std::int32_t>(horizonTokens.data(), hCount),
                std::span<const float>(horizonConfs.data(), hCount));
        }
        const auto tTarget0 = timingProbe ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        computeTarget(executor, context, depth, before, anchor);
        bounds.proposals = depth.proposals;
        const int evaluated = view_.transaction.evaluated;
        const auto decision = request.sampler.decide(view_.logits.first(static_cast<std::size_t>(evaluated) * bounds.vocab),
            bounds, {view_.targetInput.tokens, evaluated, before});
        if (!decision.valid()) throw std::runtime_error("DeepSeek-V4 DSpark CPU target decision is invalid");
        view_.transaction.accepted = decision.prefix().targetRowsToCommit;
        state_.publish(executor, context);
        if (timingProbe)
        {
            const auto tEnd = std::chrono::steady_clock::now();
            const auto draftNs = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(tTarget0 - tDraft0).count());
            const auto targetNs = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(tEnd - tTarget0).count());
            recordCalibrationSample(depth.proposals, draftNs, targetNs);
        }
        frontier = before + view_.transaction.accepted;
        if (!finalizeDSparkResponse(decision, view_.targetInput.tokens, frontier, publication))
            throw std::runtime_error("DeepSeek-V4 DSpark CPU canonical response publication failed");
        const int emitted = c[kDeviceGenerationControlResponseTokenCount];
        request.sampler.recordOutputs({view_.response.response + recorded, static_cast<std::size_t>(emitted - recorded)});
        recorded = emitted;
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
    if (storageCache_)
        storageCache_->clearDraftHorizon();
    if (carry != 0)
    {
        view_.transaction.before = frontier;
        if (storageCache_ && view_.response.anchor)
        {
            const std::int32_t anchorTok = *view_.response.anchor;
            storageCache_->setActiveStepTokens(
                std::span<const std::int32_t>(&anchorTok, 1), CpuRoutedExpertAccessPhase::Decode);
        }
        computeTarget(executor, context, {0}, frontier, *view_.response.anchor);
        view_.transaction.accepted = 1;
        state_.publish(executor, context);
        ++frontier;
        ++c[kDeviceGenerationControlPublishedStateCommitCount];
    }
    return publishLeading(token) ? DSparkCPUForcedOutput::Stopped : DSparkCPUForcedOutput::PendingInput;
}
} // namespace llaminar2::deepseek4
