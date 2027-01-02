/**
 * @file DeepSeekV4DSparkCUDACompactTarget.h
 * @brief Record one exact-width target leaf with an immutable admitted compact sampling policy.
 */
#pragma once
#include "DeepSeekV4BufferId.h"
#include "kernels/deepseek4/DeepSeekV4DSparkFullVerifier.h"
#include "backends/ExplicitGPUStream.h"
#include "backends/GenerationPenaltyHistory.h"
#include "backends/IBackend.h"
#include "kernels/deepseek4/DeepSeekV4DSparkCompactVerifier.h"
#include "kernels/deepseek4/DeepSeekV4DSparkGenerationDecision.h"
#include "memory/BufferArena.h"
#include <cmath>
#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief Scratch and disjoint output views of the ordinary compact target law. */
struct DSparkCUDACompactTargetView
{
    const float *logits;
    std::int32_t *ids;
    float *mass;
    std::int32_t *partialIds;
    float *partialValues;
    int partialCapacity;
};

/** @brief Fixed policy of this retained definition, not a mutable request law. */
struct DSparkCUDACompactTargetPolicy { int topK; float topP, temperature; }; ///< topK 0: the complete vocabulary.

/**
 * @brief Record target p, genuine p/q comparisons and the native decision on one exact stream.
 * @param backend Original CUDA sampler authority.
 * @param device Exact owning participant.
 * @param view Admitted vocabulary logits, compact output and reduction storage.
 * @param policy Immutable compact law for this graph identity.
 * @param draft Independent native q; unused at width one.
 * @param seed Resident original request seed.
 * @param comparisons Transient comparison output; unused at width one.
 * @param decision Original coordinates and transient receipt/count outputs.
 * @param stream Explicit original producer-consumer stream.
 * @param penalties Token history of the request; unbound for a law without penalties.
 */
inline void recordDSparkCUDACompactTargetDecision(IBackend &backend, DeviceId device, DSparkCUDACompactTargetView view,
    DSparkCUDACompactTargetPolicy policy, DSparkCompactTable draft, const std::uint64_t *seed,
    DSparkVerificationRow *comparisons, const DSparkCUDAGenerationDecisionArgs &decision, ExplicitGPUStream stream, DSparkPenaltyHistory penalties = {})
{
    if (!device.is_cuda() || decision.width <= 0 || !decision.targetInputTokens || !decision.frontier || !seed ||
        !view.logits || !view.ids || !view.mass || !view.partialIds || !view.partialValues || view.partialCapacity <= 0 ||
        policy.topK < 0 || policy.topK > decision.vocab || policy.topK > sampling_math::kMaxTopK ||
        !(policy.topP > 0 && policy.topP <= 1) || !(policy.temperature > 0) || !std::isfinite(policy.temperature) ||
        (decision.width > 1 && (!comparisons || !draft.ids || !draft.probability || draft.width <= 0)))
        throw std::invalid_argument("DeepSeek-V4 compact target decision requires admitted native CUDA p and q operands");
    if (!policy.topK)
    {
        if (draft.width > 1) throw std::invalid_argument("DeepSeek-V4 verification without top-k needs a drafter that proposes its best token");
        runCUDADeepSeekV4DSparkFullVerifier({.logits = view.logits, .width = decision.width, .vocab = decision.vocab, .temperature = policy.temperature,
            .topP = policy.topP, .input = decision.targetInputTokens, .seed = seed, .frontier = decision.frontier, .decisions = comparisons,
            .next = view.ids, .mass = view.mass, .penalties = penalties}, stream.get());
        runCUDADeepSeekV4DSparkDecide(decision, {comparisons}, {view.ids, view.mass, seed, 1, 1, decision.width}, stream.get());
        return;
    }
    const bool recorded = penalties.bound()
        ? backend.enqueueBuildTopKTopPDistributionsF32WithHistoryDevice(view.logits, decision.width, decision.vocab, decision.vocab,
              policy.topK, policy.topP, policy.temperature, device.ordinal, stream.get(), view.ids, policy.topK, view.mass,
              view.partialValues, view.partialIds, view.partialCapacity,
              GenerationPenaltyHistory::speculative(penalties.counts, penalties.policy, decision.targetInputTokens, decision.targetInputRows))
        : backend.enqueueBuildTopKTopPDistributionsF32Device(view.logits, decision.width, decision.vocab, decision.vocab,
              policy.topK, policy.topP, policy.temperature, device.ordinal, stream.get(), view.ids, policy.topK, view.mass,
              view.partialValues, view.partialIds, view.partialCapacity);
    if (!recorded)
        throw std::runtime_error("DeepSeek-V4 compact target distribution recording failed");
    if (decision.width > 1)
        runCUDADeepSeekV4DSparkCompactVerifier({decision.width - 1, decision.vocab, {view.ids, view.mass, policy.topK},
            draft, decision.targetInputTokens + 1, comparisons}, {seed, decision.frontier}, stream.get());
    runCUDADeepSeekV4DSparkDecide(decision, {comparisons},
        {view.ids, view.mass, seed, policy.topK, policy.topK, decision.width}, stream.get());
}

/** @brief Seed and comparison views that are not dedicated arena roots. */
struct DSparkCUDACompactRequestView
{
    const std::uint64_t *seed;         ///< Resident request seed, published at admission.
    DSparkVerificationRow *comparisons; ///< One row per possible comparison; null for an anchor-only family.
    DSparkPenaltyHistory penalties{};   ///< Token history, if the law has penalties.
};

/**
 * @brief Bind the compact target scratch of the original arena.
 * @param arena Materialized verifier arena.
 * @param device Exact CUDA participant.
 * @param logits Producer rows: the verifier's, or the ordinary prefill's terminal row.
 */
[[nodiscard]] inline DSparkCUDACompactTargetView dsparkCUDACompactTargetView(const BufferArena &arena, DeviceId device,
    const float *logits)
{
    using B = BufferId;
    const auto root = [&](B id) {
        arena.requireAccountedGPUActivationRoot(id, device);
        return arena.getDevicePtr(id, device);
    };
    if (arena.getCols(B::STOCHASTIC_TARGET_TOKEN_IDS) < static_cast<std::size_t>(sampling_math::kMaxTopK) ||
        arena.getCols(B::STOCHASTIC_TOPK_PARTIAL_VALS) != arena.getCols(B::STOCHASTIC_TOPK_PARTIAL_IDXS))
        throw std::invalid_argument("DeepSeek-V4 compact target arena does not cover the sampler support");
    return {logits, static_cast<std::int32_t *>(root(B::STOCHASTIC_TARGET_TOKEN_IDS)),
        static_cast<float *>(root(B::STOCHASTIC_TARGET_PROBS)), static_cast<std::int32_t *>(root(B::STOCHASTIC_TOPK_PARTIAL_IDXS)),
        static_cast<float *>(root(B::STOCHASTIC_TOPK_PARTIAL_VALS)), static_cast<int>(arena.getCols(B::STOCHASTIC_TOPK_PARTIAL_VALS))};
}

/** @brief Bind one exact-width compact decision to the original arena; see the greedy counterpart. */
inline void recordDSparkCUDAArenaCompactTargetDecision(IBackend &backend, DeviceId device, const BufferArena &arena,
    DSparkCUDACompactTargetPolicy policy, DSparkCUDACompactRequestView request, DSparkCUDAGenerationDecisionArgs decision,
    ExplicitGPUStream stream)
{
    using B = BufferId;
    const auto rows = arena.getRows(B::ALL_POSITION_LOGITS);
    if (!device.is_cuda() || decision.width <= 0 || rows < static_cast<std::size_t>(decision.width) ||
        arena.getCols(B::ALL_POSITION_LOGITS) != static_cast<std::size_t>(decision.vocab) ||
        arena.getRows(B::STOCHASTIC_TARGET_TOKEN_IDS) < rows || decision.targetInputTokens || decision.receipt ||
        decision.publicationCounts)
        throw std::invalid_argument("DeepSeek-V4 compact verifier arena does not cover the exact target shape");
    const auto root = [&](B id) {
        arena.requireAccountedGPUActivationRoot(id, device);
        return arena.getDevicePtr(id, device);
    };
    decision.targetInputTokens = static_cast<const std::int32_t *>(root(B::MTP_VERIFIER_INPUT_TOKENS));
    decision.receipt = static_cast<DSparkGenerationDecision *>(root(deepseek4::DSPARK_VERIFY_DECISION_RECEIPT));
    decision.publicationCounts = static_cast<std::int32_t *>(root(deepseek4::DSPARK_VERIFY_ACCEPTED_COUNTS));
    // Both CUDA drafters propose their argmax, so q is a point mass in support slot zero.
    const DSparkCompactTable draft{.ids = static_cast<const std::int32_t *>(root(deepseek4::DSPARK_SUPPORT)),
        .probability = static_cast<const float *>(root(deepseek4::DSPARK_PROBABILITY)), .width = 1,
        .rowStride = static_cast<int>(arena.getCols(deepseek4::DSPARK_SUPPORT))};
    recordDSparkCUDACompactTargetDecision(backend, device,
        dsparkCUDACompactTargetView(arena, device, static_cast<const float *>(root(B::ALL_POSITION_LOGITS))),
        policy, draft, request.seed, request.comparisons, decision, stream, request.penalties);
}
} // namespace llaminar2::deepseek4
