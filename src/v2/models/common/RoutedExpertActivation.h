/**
 * @file RoutedExpertActivation.h
 * @brief Routed-expert SwiGLU policy of a model for runners that hold only its file, such as the ExpertOverlay participants of other ranks.
 */
#pragma once

#include "kernels/common/ExpertSwiGLUActivationPolicy.h"

namespace llaminar2
{
struct GGUFModel;

/**
 * @return The operand limit of the routed experts of @p layer, the same that the model's own graph uses; ordinary SwiGLU for an architecture without one.
 * @throws std::invalid_argument when the metadata of the model is invalid.
 */
ExpertSwiGLUActivationPolicy routedExpertSwiGLU(const GGUFModel &model, int layer);
} // namespace llaminar2
