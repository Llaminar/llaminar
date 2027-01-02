/**
 * @file DeepSeekV4GraphExtension.cpp
 * @brief Out-of-line DeepSeek-V4 GraphConfig extension queries and weight-binding loader.
 */
#include "DeepSeekV4GraphExtension.h"
#include "DeepSeekV4BufferLayout.h"
#include "DeepSeekV4Config.h"

#include <stdexcept>

namespace llaminar2::deepseek4
{
    namespace
    {
        template <typename Handle>
        bool hasAnyHC(const DeepSeekV4HyperConnectionWeights<Handle> &hc) noexcept
        {
            return hc.fn != nullptr || hc.base != nullptr || hc.scale != nullptr;
        }

        template <typename Handle>
        bool hasAnyCompressor(const DeepSeekV4CompressorWeights<Handle> &c) noexcept
        {
            return c.kv != nullptr || c.gate != nullptr || c.ape != nullptr || c.norm != nullptr;
        }

        template <typename Handle>
        bool hasDistinctiveLayerWeights(const DeepSeekV4LayerWeights<Handle> &w) noexcept
        {
            // Exclude shared exp_probs_b.bias (router_bias), which is also a standard
            // NemoChonk MoE/MTP tensor, when probing without explicit architecture context.
            return hasAnyHC(w.hc_attn) || hasAnyHC(w.hc_ffn) ||
                   w.q_a != nullptr || w.q_a_norm != nullptr || w.q_b != nullptr ||
                   w.kv != nullptr || w.kv_norm != nullptr ||
                   w.output_a != nullptr || w.output_b != nullptr || w.sinks != nullptr ||
                   hasAnyCompressor(w.compressor) || hasAnyCompressor(w.indexer_compressor) ||
                   w.indexer_q_b != nullptr || w.indexer_proj != nullptr ||
                   w.router_bias_vl != nullptr || w.hash_table != nullptr;
        }

        template <typename Handle>
        bool hasAnyLayerWeights(const DeepSeekV4LayerWeights<Handle> &w) noexcept
        {
            return hasDistinctiveLayerWeights(w) || w.router_bias != nullptr;
        }

        class DeepSeekV4WeightBindingLoader final : public IModelWeightBindingLoader
        {
        public:
            std::shared_ptr<const IModelWeightBundleBindings> tryLoadModelWeights(
                const FrozenModelWeightSet &weight_set) const override
            {
                DeepSeekV4HyperConnectionWeights<const WeightBinding *> hc{
                    optionalGlobalBinding(weight_set, "output_hc_fn.weight"),
                    optionalGlobalBinding(weight_set, "output_hc_base.weight"),
                    optionalGlobalBinding(weight_set, "output_hc_scale.weight"),
                };
                if (!hasAnyHC(hc))
                    return nullptr;
                auto bundle = std::make_shared<DeepSeekV4HeadWeightBindingsBundle>();
                bundle->deepseek_v4_head = std::move(hc);
                return bundle;
            }

            std::shared_ptr<const IModelLayerWeightBindings> tryLoadLayerWeights(
                const WeightBindingLookup &get,
                bool architecture_explicit = false) const override
            {
                auto loaded = loadDeepSeekV4LayerWeights(get);
                const bool matched = architecture_explicit
                                         ? hasAnyLayerWeights(loaded)
                                         : hasDistinctiveLayerWeights(loaded);
                if (!matched)
                    return nullptr;
                auto bundle = std::make_shared<DeepSeekV4LayerWeightBindingsBundle>();
                bundle->bindings = std::move(loaded);
                return bundle;
            }
        };
    } // namespace

    int DeepSeekV4GraphExtension::residualWidth(int d_model) const
    {
        if (!config)
            return d_model;
        if (d_model != config->hidden())
            throw std::invalid_argument("DeepSeek-V4 graph compute width disagrees with its immutable metadata");
        return config->residualWidth();
    }

    std::optional<ModelServingState> DeepSeekV4GraphExtension::servingState() const
    {
        if (!config)
            return std::nullopt;
        return DeepSeekV4MemoryGeometry::fromConfig(*config).servingState();
    }

    std::shared_ptr<const IModelWeightBindingLoader> makeWeightBindingLoader()
    {
        return std::make_shared<DeepSeekV4WeightBindingLoader>();
    }
} // namespace llaminar2::deepseek4
