/**
 * @file DeepSeekV4DSparkCUDAGreedyTarget.h
 * @brief Record the ordinary greedy law and its exact-width DSpark decision on one CUDA stream.
 */
#pragma once

#include "backends/ExplicitGPUStream.h"
#include "backends/IBackend.h"
#include "kernels/deepseek4/DeepSeekV4DSparkGenerationDecision.h"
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
 */
inline void recordDSparkCUDAGreedyTargetDecision(IBackend &backend, DeviceId device, DSparkCUDAGreedyTargetView view,
    const DSparkCUDAGenerationDecisionArgs &decision, ExplicitGPUStream stream)
{
    if (!device.is_cuda() || decision.width <= 0 || decision.vocab <= 0 || !decision.targetInputTokens ||
        !view.logits || !view.ids || !view.scores || !view.partialIds || !view.partialScores || view.partialCapacity < decision.width)
        throw std::invalid_argument("DeepSeek-V4 greedy target decision requires admitted exact CUDA operands");
    if (!backend.enqueueArgmaxF32BatchedRowsDevice(view.logits, decision.width, decision.vocab, device.ordinal,
            stream.get(), view.scores, view.ids, view.partialScores, view.partialIds, view.partialCapacity))
        throw std::runtime_error("DeepSeek-V4 greedy target argmax recording failed");
    runCUDADeepSeekV4DSparkDecide(decision, {view.ids, decision.targetInputTokens + 1},
        {view.ids, decision.width}, stream.get());
}
} // namespace llaminar2::deepseek4
