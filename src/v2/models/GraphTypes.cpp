/**
 * @file GraphTypes.cpp
 * @brief Model-neutral GraphConfig geometry/topology queries and weight-binding loader registry.
 */
#include "GraphTypes.h"
#include "ModelRegistrations.h"
#include "../config/PipelineConfig.h"

#include <mutex>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        struct LoaderRegistryState
        {
            std::mutex mutex;
            std::vector<std::pair<std::string, std::shared_ptr<const IModelWeightBindingLoader>>> loaders;
        };

        LoaderRegistryState &loaderRegistry()
        {
            static LoaderRegistryState state;
            return state;
        }

        std::shared_ptr<const IModelWeightBindingLoader> findLoaderForArchitecture(std::string_view architecture)
        {
            auto &reg = loaderRegistry();
            std::lock_guard<std::mutex> lock(reg.mutex);
            for (const auto &[arch, loader] : reg.loaders)
            {
                if (arch == architecture)
                    return loader;
            }
            return nullptr;
        }

        std::vector<std::pair<std::string, std::shared_ptr<const IModelWeightBindingLoader>>> snapshotLoaders()
        {
            auto &reg = loaderRegistry();
            std::lock_guard<std::mutex> lock(reg.mutex);
            return reg.loaders;
        }
    } // namespace

    void ModelWeightBindingLoaderRegistry::registerLoader(
        std::string architecture,
        std::shared_ptr<const IModelWeightBindingLoader> loader)
    {
        if (architecture.empty() || !loader)
            throw std::invalid_argument("ModelWeightBindingLoaderRegistry requires non-empty architecture and loader");
        auto &reg = loaderRegistry();
        std::lock_guard<std::mutex> lock(reg.mutex);
        for (auto &[arch, existing] : reg.loaders)
        {
            if (arch == architecture)
            {
                existing = std::move(loader);
                return;
            }
        }
        reg.loaders.emplace_back(std::move(architecture), std::move(loader));
    }

    std::shared_ptr<const IModelWeightBundleBindings> ModelWeightBindingLoaderRegistry::loadModelWeights(
        const FrozenModelWeightSet &weight_set,
        std::string_view architecture)
    {
        registerBuiltinModels();
        if (!architecture.empty())
        {
            const auto loader = findLoaderForArchitecture(architecture);
            return loader ? loader->tryLoadModelWeights(weight_set) : nullptr;
        }
        std::shared_ptr<const IModelWeightBundleBindings> matched;
        std::string matched_arch;
        for (const auto &[arch, loader] : snapshotLoaders())
        {
            if (auto loaded = loader->tryLoadModelWeights(weight_set))
            {
                if (matched)
                    throw std::logic_error(
                        "ModelWeightBindingLoaderRegistry: ambiguous model-weight match between '" +
                        matched_arch + "' and '" + arch + "' (supply an explicit architecture)");
                matched = std::move(loaded);
                matched_arch = arch;
            }
        }
        return matched;
    }

    std::shared_ptr<const IModelWeightBundleBindings> ModelWeightBindingLoaderRegistry::loadNextNDepthWeights(
        const WeightBindingLookup &get,
        std::string_view architecture)
    {
        registerBuiltinModels();
        if (!architecture.empty())
        {
            const auto loader = findLoaderForArchitecture(architecture);
            return loader ? loader->tryLoadNextNDepthWeights(get) : nullptr;
        }
        std::shared_ptr<const IModelWeightBundleBindings> matched;
        std::string matched_arch;
        for (const auto &[arch, loader] : snapshotLoaders())
        {
            if (auto loaded = loader->tryLoadNextNDepthWeights(get))
            {
                if (matched)
                    throw std::logic_error(
                        "ModelWeightBindingLoaderRegistry: ambiguous NextN-depth weight match between '" +
                        matched_arch + "' and '" + arch + "' (supply an explicit architecture)");
                matched = std::move(loaded);
                matched_arch = arch;
            }
        }
        return matched;
    }

    std::shared_ptr<const IModelLayerWeightBindings> ModelWeightBindingLoaderRegistry::loadLayerWeights(
        const WeightBindingLookup &get,
        std::string_view architecture)
    {
        registerBuiltinModels();
        if (!architecture.empty())
        {
            const auto loader = findLoaderForArchitecture(architecture);
            return loader ? loader->tryLoadLayerWeights(get, /*architecture_explicit=*/true) : nullptr;
        }
        std::shared_ptr<const IModelLayerWeightBindings> matched;
        std::string matched_arch;
        for (const auto &[arch, loader] : snapshotLoaders())
        {
            if (auto loaded = loader->tryLoadLayerWeights(get, /*architecture_explicit=*/false))
            {
                if (matched)
                    throw std::logic_error(
                        "ModelWeightBindingLoaderRegistry: ambiguous layer-weight match between '" +
                        matched_arch + "' and '" + arch + "' (supply an explicit architecture)");
                matched = std::move(loaded);
                matched_arch = arch;
            }
        }
        return matched;
    }

    int GraphConfig::residualWidth() const
    {
        return model_extension ? model_extension->residualWidth(d_model) : d_model;
    }

    int GraphConfig::terminalHeadWidth() const
    {
        return model_extension ? model_extension->terminalHeadWidth(d_model) : d_model;
    }

    bool GraphConfig::requiresEagerWorkspaceFamilyManifest() const noexcept
    {
        const bool phase_split_dense_graphs =
            dense_tp_enabled &&
            (dense_tp_decode_replicated ||
             dense_tp_decode_mirrored_embedding);
        const bool tiered_overlay_graphs =
            moe.routed_expert_plan &&
            moe.routed_expert_plan->usesExpertOverlayAuthority();
        return retainsMTPGraphCapacity(mtp) || phase_split_dense_graphs ||
               tiered_overlay_graphs ||
               (ordinary_terminal_projection.hasExplicitRows() &&
                lm_head_column_parallel &&
                mtp.terminal_head_policy == MTPTerminalHeadPolicy::VocabularySharded &&
                hasNativeLocalVocabularyGather());
    }

    bool GraphConfig::hasUnifiedPP() const
    {
        return pipeline_config != nullptr && pipeline_config->hasPP();
    }

    DeviceId GraphConfig::getDeviceForLayer(int layer_idx) const
    {
        if (pipeline_config)
            return pipeline_config->getDeviceForLayer(layer_idx);
        return default_device;
    }

    std::optional<SparseServingState> GraphConfig::sparseServingState() const
    {
        return model_extension ? model_extension->sparseServingState() : std::nullopt;
    }

    std::optional<ModelServingState> GraphConfig::servingState() const
    {
        return model_extension ? model_extension->servingState() : std::nullopt;
    }
} // namespace llaminar2
