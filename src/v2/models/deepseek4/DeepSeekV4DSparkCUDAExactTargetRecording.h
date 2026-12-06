/**
 * @file DeepSeekV4DSparkCUDAExactTargetRecording.h
 * @brief Compose target forward and its sampling/decision suffix without an executable boundary.
 */
#pragma once

#include "backends/IGPUGraphCapture.h"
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
} // namespace llaminar2::deepseek4
