/**
 * @file DeepSeekV4DSparkCUDAGreedyTarget.h
 * @brief Record the ordinary greedy law and its exact-width DSpark decision on one CUDA stream.
 */
#pragma once

#include "DeepSeekV4BufferId.h"
#include "backends/ExplicitGPUStream.h"
#include "backends/GenerationPenaltyHistory.h"
#include "backends/IBackend.h"
#include "kernels/deepseek4/DeepSeekV4DSparkGenerationDecision.h"
#include "kernels/deepseek4/DeepSeekV4DSparkPenalties.h"
#include "memory/BufferArena.h"
#include <stdexcept>

namespace llaminar2::deepseek4
{
/** @brief Borrowed native logits, row winners, and bounded reduction scratch. */
struct DSparkCUDAGreedyTargetView
{
    const float *logits;
    std::int32_t *ids;
    float *scores;
    std::int32_t *partialIds;
    float *partialScores;
    int partialCapacity;
};

/**
 * @brief Append an exact-width greedy decision after the target logits producer.
 * @param backend Original participant backend.
 * @param device Exact CUDA participant owning this view.
 * @param view Stable pointers admitted before capture; logits are contiguous over the vocabulary.
 * @param decision Original coordinates and transient outputs for this width.
 * @param stream Explicit original stream ordering logits, greedy reduction and decision.
 * @param penalties Token history of the request; unbound for the plain argmax.
 */
inline void recordDSparkCUDAGreedyTargetDecision(IBackend &backend, DeviceId device, DSparkCUDAGreedyTargetView view,
    const DSparkCUDAGenerationDecisionArgs &decision, ExplicitGPUStream stream, DSparkPenaltyHistory penalties = {})
{
    if (!device.is_cuda() || decision.width <= 0 || decision.vocab <= 0 || !decision.targetInputTokens ||
        !view.logits || !view.ids || !view.scores || !view.partialIds || !view.partialScores || view.partialCapacity < decision.width)
        throw std::invalid_argument("DeepSeek-V4 greedy target decision requires admitted exact CUDA operands");
    const bool recorded = penalties.bound()
        ? backend.enqueueArgmaxF32RowsWithHistoryDevice(view.logits, decision.width, decision.vocab,
              GenerationPenaltyHistory::speculative(penalties.counts, penalties.policy, decision.targetInputTokens, decision.targetInputRows),
              device.ordinal, stream.get(), view.scores, view.ids, view.partialScores, view.partialIds, view.partialCapacity)
        : backend.enqueueArgmaxF32BatchedRowsDevice(view.logits, decision.width, decision.vocab, device.ordinal,
              stream.get(), view.scores, view.ids, view.partialScores, view.partialIds, view.partialCapacity);
    if (!recorded)
        throw std::runtime_error("DeepSeek-V4 greedy target argmax recording failed");
    runCUDADeepSeekV4DSparkDecide(decision, {view.ids, decision.targetInputTokens + 1},
        {view.ids, decision.width}, stream.get());
}
/**
 * @brief Bind an exact retained greedy leaf to the original arena's accounted sampling roots.
 * @param backend Original participant backend.
 * @param device Exact CUDA participant.
 * @param arena Materialized verifier arena, retained across all launches.
 * @param decision Request controls for this width; target tokens and decision outputs are set here.
 * @param stream Explicit original producer-consumer timeline.
 */
inline void recordDSparkCUDAArenaGreedyTargetDecision(IBackend &backend, DeviceId device, const BufferArena &arena,
    DSparkCUDAGenerationDecisionArgs decision, ExplicitGPUStream stream, DSparkPenaltyHistory penalties = {})
{
    using B = BufferId;
    if (!device.is_cuda() || decision.width <= 0 || decision.vocab <= 0 || decision.targetInputTokens ||
        decision.receipt || decision.publicationCounts)
        throw std::invalid_argument("DeepSeek-V4 greedy target requires unbound verifier arena outputs");
    const auto rows = arena.getCols(deepseek4::DSPARK_VERIFY_GREEDY_IDS);
    if (rows < static_cast<std::size_t>(decision.width) || arena.getCols(deepseek4::DSPARK_VERIFY_GREEDY_VALUES) != rows ||
        arena.getRows(deepseek4::DSPARK_VERIFY_GREEDY_IDS) != 2 || arena.getRows(deepseek4::DSPARK_VERIFY_GREEDY_VALUES) != 2 ||
        arena.getRows(B::ALL_POSITION_LOGITS) != rows || arena.getCols(B::MTP_VERIFIER_INPUT_TOKENS) != rows ||
        arena.getCols(B::ALL_POSITION_LOGITS) != static_cast<std::size_t>(decision.vocab))
        throw std::invalid_argument("DeepSeek-V4 greedy verifier arena does not cover the exact target shape");
    const auto root = [&](B id) {
        arena.requireAccountedGPUActivationRoot(id, device);
        return arena.getDevicePtr(id, device);
    };
    auto *ids = static_cast<std::int32_t *>(root(deepseek4::DSPARK_VERIFY_GREEDY_IDS));
    auto *scores = static_cast<float *>(root(deepseek4::DSPARK_VERIFY_GREEDY_VALUES));
    decision.targetInputTokens = static_cast<const std::int32_t *>(root(B::MTP_VERIFIER_INPUT_TOKENS));
    decision.receipt = static_cast<DSparkGenerationDecision *>(root(deepseek4::DSPARK_VERIFY_DECISION_RECEIPT));
    decision.publicationCounts = static_cast<std::int32_t *>(root(deepseek4::DSPARK_VERIFY_ACCEPTED_COUNTS));
    recordDSparkCUDAGreedyTargetDecision(backend, device,
        {static_cast<const float *>(root(B::ALL_POSITION_LOGITS)), ids, scores, ids + rows, scores + rows, decision.width},
        decision, stream, penalties);
}
} // namespace llaminar2::deepseek4
