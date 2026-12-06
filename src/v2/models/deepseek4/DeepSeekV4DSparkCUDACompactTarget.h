/**
 * @file DeepSeekV4DSparkCUDACompactTarget.h
 * @brief Record one exact-width target leaf with an immutable admitted compact sampling policy.
 */
#pragma once
#include "backends/ExplicitGPUStream.h"
#include "backends/IBackend.h"
#include "kernels/deepseek4/DeepSeekV4DSparkCompactVerifier.h"
#include "kernels/deepseek4/DeepSeekV4DSparkGenerationDecision.h"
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
struct DSparkCUDACompactTargetPolicy { int topK; float topP, temperature; };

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
 */
inline void recordDSparkCUDACompactTargetDecision(IBackend &backend, DeviceId device, DSparkCUDACompactTargetView view,
    DSparkCUDACompactTargetPolicy policy, DSparkCompactTable draft, const std::uint64_t *seed,
    DSparkVerificationRow *comparisons, const DSparkCUDAGenerationDecisionArgs &decision, ExplicitGPUStream stream)
{
    if (!device.is_cuda() || decision.width <= 0 || !decision.targetInputTokens || !decision.frontier || !seed ||
        !view.logits || !view.ids || !view.mass || !view.partialIds || !view.partialValues || view.partialCapacity <= 0 ||
        policy.topK <= 0 || policy.topK > decision.vocab || policy.topK > sampling_math::kMaxTopK ||
        !(policy.topP > 0 && policy.topP <= 1) || !(policy.temperature > 0) || !std::isfinite(policy.temperature) ||
        (decision.width > 1 && (!comparisons || !draft.ids || !draft.probability || draft.width <= 0)))
        throw std::invalid_argument("DeepSeek-V4 compact target decision requires admitted native CUDA p and q operands");
    if (!backend.enqueueBuildTopKTopPDistributionsF32Device(view.logits, decision.width, decision.vocab, decision.vocab,
            policy.topK, policy.topP, policy.temperature, device.ordinal, stream.get(), view.ids, policy.topK, view.mass,
            view.partialValues, view.partialIds, view.partialCapacity))
        throw std::runtime_error("DeepSeek-V4 compact target distribution recording failed");
    if (decision.width > 1)
        runCUDADeepSeekV4DSparkCompactVerifier({decision.width - 1, decision.vocab, {view.ids, view.mass, policy.topK},
            draft, decision.targetInputTokens + 1, comparisons}, {seed, decision.frontier}, stream.get());
    runCUDADeepSeekV4DSparkDecide(decision, {comparisons},
        {view.ids, view.mass, seed, policy.topK, policy.topK, decision.width}, stream.get());
}
} // namespace llaminar2::deepseek4
