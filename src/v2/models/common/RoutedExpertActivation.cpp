/** @file RoutedExpertActivation.cpp @brief Routed-expert SwiGLU policy by architecture. */
#include "models/common/RoutedExpertActivation.h"

#include "loaders/ModelLoader.h"
#include "models/GraphConfigBuilderRegistry.h"

namespace llaminar2
{
ExpertSwiGLUActivationPolicy routedExpertSwiGLU(const GGUFModel &model, int layer)
{
    const auto registered = GraphConfigBuilderRegistry::create(model.architecture);
    return registered ? registered->routedExpertSwiGLU(model, layer) : ExpertSwiGLUActivationPolicy{};
}
} // namespace llaminar2
