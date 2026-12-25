/**
 * @file DeepSeekV4DSparkCUDAExactTargetRecording.h
 * @brief Compose target forward and its sampling/decision suffix without an executable boundary.
 */
#pragma once

#include "backends/IGPUGraphCapture.h"
#include "kernels/deepseek4/DeepSeekV4DSparkGenerationDecision.h"
#include <array>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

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
    if (owner.computeNodeCount() > computeBudget) // The kernels inside the child graphs, not the two children.
        throw std::runtime_error("DeepSeek-V4 exact CUDA target body exceeds its native graph budget");
}
/**
 * @brief Record one decision suffix and seal its ordered edge after the exact forward definition.
 * @param owner Pristine original CUDA owner for the composed body.
 * @param forward Already recorded exact-width target definition.
 * @param decision Width and resident request controls; arena outputs must be unbound.
 * @param computeBudget Existing model-specific native compute node limit.
 * @param decide Records the sampling law and decision of this width on the original stream.
 */
template <class Decide>
void recordDSparkCUDATargetBody(IGPUGraphCapture &owner, const IGPUGraphCapture &forward,
    const DSparkCUDAGenerationDecisionArgs &decision, std::size_t computeBudget, Decide &&decide)
{
    auto suffix = owner.createOrderedTimelineFragment();
    if (!suffix || !suffix->beginCapture())
        throw std::runtime_error("DeepSeek-V4 failed to begin target decision capture");
    try
    {
        decide(decision);
    }
    catch (...)
    {
        (void)suffix->endCapture();
        throw;
    }
    if (!suffix->endCapture())
        throw std::runtime_error("DeepSeek-V4 failed to seal target decision capture");
    sealDSparkCUDAExactTargetBody(owner, forward, *suffix, computeBudget);
}
/**
 * @brief Record one decision body per exact forward width, in ascending order.
 * @param createOwner Cold factory for pristine captures on the original stream.
 * @param forwards Exact contiguous forward definitions, indexed by width minus one.
 * @param decision Common device controls; width is supplied by each definition.
 * @param computeBudget Unchanged per-body compute ceiling.
 * @param decide Records one width's sampling law and decision on the original stream.
 * @return Uninstantiated definitions to import into the native generation parent.
 */
template <class OwnerFactory, class Decide>
[[nodiscard]] auto recordDSparkCUDATargetFamily(OwnerFactory createOwner,
    std::span<const std::unique_ptr<IGPUGraphCapture>> forwards, DSparkCUDAGenerationDecisionArgs decision,
    std::size_t computeBudget, Decide decide)
{
    if (forwards.empty() || decision.width != 0 || decision.contextLimit <= 0 ||
        forwards.size() > static_cast<std::size_t>(decision.contextLimit))
        throw std::invalid_argument("DeepSeek-V4 target family requires admitted contiguous widths");
    std::vector<std::unique_ptr<IGPUGraphCapture>> result;
    result.reserve(forwards.size());
    for (const auto &forward : forwards)
    {
        auto owner = createOwner();
        if (!owner || !forward)
            throw std::invalid_argument("DeepSeek-V4 target family lost an exact native definition");
        ++decision.width;
        recordDSparkCUDATargetBody(*owner, *forward, decision, computeBudget, decide);
        result.push_back(std::move(owner));
    }
    return result;
}
} // namespace llaminar2::deepseek4
