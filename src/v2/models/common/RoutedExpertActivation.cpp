/** @file RoutedExpertActivation.cpp @brief Routed-expert SwiGLU policy by architecture. */
#include "models/common/RoutedExpertActivation.h"

#include "loaders/ModelLoader.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "models/deepseek41/DeepSeekV41Config.h"

namespace llaminar2
{
ExpertSwiGLUActivationPolicy routedExpertSwiGLU(const GGUFModel &model, int layer)
{
    if (model.architecture == "deepseek41") return DeepSeekV41Config(model).layer(layer).routedSwiGLU;
    return deepSeekV4RoutedSwiGLU(model, layer);
}
} // namespace llaminar2
