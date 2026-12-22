/**
 * @file GraphConfigBuilderRegistry.cpp
 * @brief Implementation of model-neutral IGraphConfigBuilder dispatch.
 */
#include "GraphConfigBuilderRegistry.h"
#include "ModelRegistrations.h"

#include <algorithm>
#include <cctype>
#include <mutex>
#include <unordered_map>

namespace llaminar2
{
namespace
{
std::string normalizeArch(std::string arch)
{
    std::transform(arch.begin(), arch.end(), arch.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return arch;
}

struct RegistryState
{
    std::mutex mutex;
    std::unordered_map<std::string, GraphConfigBuilderRegistry::FactoryFn> factories;
};

RegistryState &registryState()
{
    static RegistryState state;
    return state;
}
} // namespace

void GraphConfigBuilderRegistry::registerFactory(const std::string &architecture, FactoryFn factory)
{
    auto &state = registryState();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.factories[normalizeArch(architecture)] = std::move(factory);
}

std::unique_ptr<IGraphConfigBuilder> GraphConfigBuilderRegistry::create(const std::string &architecture)
{
    registerBuiltinModels();
    const std::string key = normalizeArch(architecture);
    auto &state = registryState();
    std::lock_guard<std::mutex> lock(state.mutex);
    const auto it = state.factories.find(key);
    if (it == state.factories.end() || !it->second)
        return nullptr;
    return it->second();
}

bool GraphConfigBuilderRegistry::isSupported(const std::string &architecture)
{
    registerBuiltinModels();
    const std::string key = normalizeArch(architecture);
    auto &state = registryState();
    std::lock_guard<std::mutex> lock(state.mutex);
    return state.factories.find(key) != state.factories.end();
}

std::unique_ptr<IGraphConfigBuilder> createGraphConfigBuilder(const std::string &model_type)
{
    return GraphConfigBuilderRegistry::create(model_type);
}

} // namespace llaminar2
