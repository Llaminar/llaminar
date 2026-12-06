/**
 * @file DeepSeekV4DSparkCUDAExactTargetRecording.h
 * @brief Compose target forward and its sampling/decision suffix without an executable boundary.
 */
#pragma once

#include "backends/IGPUGraphCapture.h"
#include "DeepSeekV4DSparkCUDAGreedyTarget.h"
#include <array>
#include <stdexcept>

namespace llaminar2::deepseek4
{
/**
 * @brief Seal the fixed-width logits producer and its consumer into one native conditional body.
 * @param owner Original pristine CUDA capture that will own the composed definition.
 * @param forward Exact-width target graph recorded on the original timeline.
 * @param decide Matching sampling and acceptance decision fragment consuming its logits.
 * @param computeBudget Existing model-specific native compute node limit.
 * @details A rejected composition is not executable. The caller retains the original arena and
 * prepared-weight owners across every replay of the generation parent importing this body.
 */
inline void sealDSparkCUDAExactTargetBody(IGPUGraphCapture &owner, const IGPUGraphCapture &forward,
    const IGPUGraphCapture &decide, std::size_t computeBudget)
{
    const std::array steps{
        GPUOrderedTimelineStep{.name = "dspark.target_forward", .capture = &forward},
        GPUOrderedTimelineStep{.name = "dspark.target_decide", .capture = &decide}};
    if (!computeBudget || !owner.buildOrderedTimelineTransaction(steps))
        throw std::runtime_error("DeepSeek-V4 failed to record an exact CUDA target body");
    if (owner.nodeCount() > computeBudget)
        throw std::runtime_error("DeepSeek-V4 exact CUDA target body exceeds its native graph budget");
}
/**
 * @brief Record the greedy suffix and seal its ordered edge after the exact forward definition.
 * @param owner Pristine original CUDA owner for the composed body.
 * @param forward Already recorded exact-width target definition.
 * @param backend Original sampler backend.
 * @param device Owning CUDA participant.
 * @param arena Materialized native verifier roots.
 * @param decision Width and resident request controls; arena outputs must be unbound.
 * @param stream Explicit original launch stream.
 * @param computeBudget Existing model-specific native compute node limit.
 */
inline void recordDSparkCUDAGreedyTargetBody(IGPUGraphCapture &owner, const IGPUGraphCapture &forward,
    IBackend &backend, DeviceId device, const BufferArena &arena, DSparkCUDAGenerationDecisionArgs decision,
    ExplicitGPUStream stream, std::size_t computeBudget)
{
    auto suffix = owner.createOrderedTimelineFragment();
    if (!suffix || !suffix->beginCapture())
        throw std::runtime_error("DeepSeek-V4 failed to begin greedy target suffix capture");
    try
    {
        recordDSparkCUDAArenaGreedyTargetDecision(backend, device, arena, decision, stream);
    }
    catch (...)
    {
        (void)suffix->endCapture();
        throw;
    }
    if (!suffix->endCapture())
        throw std::runtime_error("DeepSeek-V4 failed to seal greedy target suffix capture");
    sealDSparkCUDAExactTargetBody(owner, forward, *suffix, computeBudget);
}
} // namespace llaminar2::deepseek4
