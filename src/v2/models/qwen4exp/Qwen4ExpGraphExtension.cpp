/**
 * @file Qwen4ExpGraphExtension.cpp
 * @brief Out-of-line Qwen4Exp GraphConfig extension queries and weight-binding loader.
 */
#include "Qwen4ExpGraphExtension.h"
#include "Qwen4ExpConfig.h"
#include "Qwen4ExpMemoryGeometry.h"

#include <stdexcept>

namespace llaminar2::qwen4exp
{
    namespace
    {
        template <typename Handle>
        bool hasAnyHC(const HyperConnectionWeights<Handle> &hc) noexcept
        {
            return hc.norm != nullptr || hc.down != nullptr || hc.up != nullptr || hc.inject != nullptr;
        }

        template <typename Handle>
        bool hasAnyLayerWeights(const Qwen4ExpLayerWeights<Handle> &w) noexcept
        {
            return hasAnyHC(w.attention) || hasAnyHC(w.ffn) ||
                   w.indexer.query != nullptr || w.indexer.key != nullptr ||
                   w.indexer.query_norm != nullptr || w.indexer.key_norm != nullptr ||
                   w.ple.key != nullptr || w.ple.value != nullptr ||
                   w.ple.key_norm != nullptr || w.ple.query_norm != nullptr ||
                   w.ple.convolution_norm != nullptr || w.ple.convolution != nullptr;
        }

        class Qwen4ExpWeightBindingLoader final : public IModelWeightBindingLoader
        {
        public:
            std::shared_ptr<const IModelWeightBundleBindings> tryLoadModelWeights(
                const FrozenModelWeightSet &weight_set) const override
            {
                auto hc = loadHyperConnectionWeights(
                    [&weight_set](const std::string &name) { return optionalGlobalBinding(weight_set, name); },
                    "output_hc_");
                if (!hasAnyHC(hc))
                    return nullptr;
                auto bundle = std::make_shared<Qwen4ExpHeadWeightBindingsBundle>();
                bundle->hyper_connection_head = std::move(hc);
                return bundle;
            }

            std::shared_ptr<const IModelWeightBundleBindings> tryLoadNextNDepthWeights(
                const WeightBindingLookup &get) const override
            {
                auto hc = loadHyperConnectionWeights(get, "nextn.hc_head_");
                if (!hasAnyHC(hc))
                    return nullptr;
                auto bundle = std::make_shared<Qwen4ExpHeadWeightBindingsBundle>();
                bundle->hyper_connection_head = std::move(hc);
                return bundle;
            }

            std::shared_ptr<const IModelLayerWeightBindings> tryLoadLayerWeights(
                const WeightBindingLookup &get,
                bool /*architecture_explicit*/ = false) const override
            {
                auto loaded = loadQwen4ExpLayerWeights(get);
                if (!hasAnyLayerWeights(loaded))
                    return nullptr;
                auto bundle = std::make_shared<Qwen4ExpLayerWeightBindingsBundle>();
                bundle->bindings = std::move(loaded);
                return bundle;
            }
        };
    } // namespace

    int Qwen4ExpGraphExtension::residualWidth(int d_model) const
    {
        if (!config)
            return d_model;
        if (d_model != static_cast<int>(config->activations().compute))
            throw std::invalid_argument("Flash Next graph compute width disagrees with its immutable metadata");
        return static_cast<int>(config->activations().trunk);
    }

    int Qwen4ExpGraphExtension::terminalHeadWidth(int d_model) const
    {
        if (!config)
            return d_model;
        (void)residualWidth(d_model);
        return static_cast<int>(config->activations().terminal_head);
    }

    std::optional<SparseServingState> Qwen4ExpGraphExtension::sparseServingState() const
    {
        if (!config)
            return std::nullopt;
        return Qwen4ExpMemoryGeometry::fromConfig(*config).servingState(static_cast<int>(config->mainLayers()));
    }

    std::shared_ptr<const IModelWeightBindingLoader> makeWeightBindingLoader()
    {
        return std::make_shared<Qwen4ExpWeightBindingLoader>();
    }
} // namespace llaminar2::qwen4exp
