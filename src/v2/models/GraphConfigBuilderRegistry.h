/**
 * @file GraphConfigBuilderRegistry.h
 * @brief Model-agnostic registry for architecture-specific IGraphConfigBuilder factories.
 *
 * Mirrors GraphBuilderRegistry and SchemaFactoryRegistry so architecture dispatch
 * lives solely in ModelRegistrations.cpp rather than inside any model family's
 * implementation files.
 */
#pragma once

#include "IGraphConfigBuilder.h"

#include <functional>
#include <memory>
#include <string>

namespace llaminar2
{
/**
 * @brief Registry mapping architecture identifiers to IGraphConfigBuilder factories.
 */
class GraphConfigBuilderRegistry
{
public:
    using FactoryFn = std::function<std::unique_ptr<IGraphConfigBuilder>()>;

    /**
     * @brief Register a config-builder factory for an architecture identifier (case-insensitive).
     */
    static void registerFactory(const std::string &architecture, FactoryFn factory);

    /**
     * @brief Create an IGraphConfigBuilder for the given architecture, or nullptr if unsupported.
     */
    static std::unique_ptr<IGraphConfigBuilder> create(const std::string &architecture);

    /**
     * @brief Check whether a config-builder factory is registered for an architecture.
     */
    static bool isSupported(const std::string &architecture);
};

} // namespace llaminar2
