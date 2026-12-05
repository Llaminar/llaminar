/**
 * @file DeepSeekV4DSparkWeightPlan.h
 * @brief Translate an authenticated DSpark sidecar to ordinary weight requirements.
 *
 * The draft plan is realized by a WeightManager bound to the sidecar's loader.
 * The target already owns the native/prepared embedding and LM head backing.
 */
#pragma once

#include "DeepSeekV4DSparkManifest.h"
#include "loaders/WeightPlan.h"

namespace llaminar2::deepseek4
{
/**
 * @brief Declare all and only the draft-owned operands of one placed DSpark participant.
 * @param manifest Authenticated pair and original tensor geometry.
 * @param draftModel Distinct nonzero context ID of the sidecar's loader and prepared store.
 * @param device Exact admitted CPU or CUDA participant retaining the complete draft.
 * @return Immutable-source plan with the AdditionalModelWeights physical owner.
 * @throws std::invalid_argument For unsupported device or context identity.
 * @note This declares requirements; it neither admits nor allocates memory.
 */
[[nodiscard]] WeightPlan makeDSparkWeightPlan(
    const DeepSeekV4DSparkManifest &manifest, ModelContextId draftModel, DeviceId device);
} // namespace llaminar2::deepseek4
