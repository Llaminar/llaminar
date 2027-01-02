/**
 * @file DeepSeekV4GraphExtension.h
 * @brief DeepSeek-V4 model-owned GraphConfig extension and weight bundle adapters.
 */
#pragma once

#include "../GraphTypes.h"
#include "DeepSeekV4Weights.h"
#include "../../config/DeepSeekV4RoutedPrefillArithmetic.h"
#include "../../execution/compute_stages/stages/PrefillProjectionArithmetic.h"

#include <memory>
#include <utility>

namespace llaminar2
{
    class DeepSeekV4Config;

    namespace deepseek4
    {
        class DeepSeekV4VerifierWorkspace;
        class DeepSeekV4ServingRows;

        struct DeepSeekV4GraphExtension final : IModelGraphExtension
        {
            std::shared_ptr<const DeepSeekV4Config> config;
            std::shared_ptr<const DeepSeekV4VerifierWorkspace> verifier;
            std::shared_ptr<const DeepSeekV4ServingRows> serving_rows;
            PrefillProjectionArithmetic head_mix_arithmetic = PrefillProjectionArithmetic::Ordinary;
            CountedRoutedArithmetic routed_prefill_arithmetic = kDefaultCountedRoutedArithmetic;

            [[nodiscard]] const char *architectureName() const noexcept override { return "deepseek4"; }
            [[nodiscard]] int residualWidth(int d_model) const override;
            [[nodiscard]] bool usesResidualTrunk() const noexcept override { return config != nullptr; }
            [[nodiscard]] std::optional<ModelServingState> servingState() const override;
            [[nodiscard]] bool hasActiveModelVerifierWorkspace() const noexcept override { return verifier != nullptr; }
        };

        [[nodiscard]] inline const DeepSeekV4GraphExtension *graphExtension(const GraphConfig &cfg) noexcept
        {
            return cfg.modelExtensionAs<DeepSeekV4GraphExtension>();
        }

        [[nodiscard]] inline const DeepSeekV4GraphExtension &graphExtensionOrDefault(const GraphConfig &cfg) noexcept
        {
            static const DeepSeekV4GraphExtension kDefault{};
            const auto *ext = graphExtension(cfg);
            return ext ? *ext : kDefault;
        }

        [[nodiscard]] inline const std::shared_ptr<const DeepSeekV4Config> &config(const GraphConfig &cfg) noexcept
        {
            static const std::shared_ptr<const DeepSeekV4Config> kNull{};
            const auto *ext = graphExtension(cfg);
            return ext ? ext->config : kNull;
        }

        template <typename Fn>
        inline void updateGraphExtension(GraphConfig &cfg, Fn &&fn)
        {
            cfg.updateModelExtension<DeepSeekV4GraphExtension>(std::forward<Fn>(fn));
        }

        // ── Weight Bundles ───────────────────────────────────────────────────

        struct DeepSeekV4LayerWeightsBundle final : IModelLayerWeights
        {
            DeepSeekV4LayerWeights<TensorBase *> weights;
        };

        struct DeepSeekV4LayerWeightBindingsBundle final : IModelLayerWeightBindings
        {
            DeepSeekV4LayerWeights<const WeightBinding *> bindings;

            [[nodiscard]] std::shared_ptr<const IModelLayerWeights> toLegacy() const override
            {
                auto out = std::make_shared<DeepSeekV4LayerWeightsBundle>();
                out->weights = mapDeepSeekV4LayerWeights(bindings, legacyTensor);
                return out;
            }
        };

        struct DeepSeekV4HeadWeightsBundle final : IModelWeightBundle
        {
            DeepSeekV4HyperConnectionWeights<TensorBase *> deepseek_v4_head;
        };

        struct DeepSeekV4HeadWeightBindingsBundle final : IModelWeightBundleBindings
        {
            DeepSeekV4HyperConnectionWeights<const WeightBinding *> deepseek_v4_head;

            [[nodiscard]] std::shared_ptr<const IModelWeightBundle> toLegacy() const override
            {
                auto out = std::make_shared<DeepSeekV4HeadWeightsBundle>();
                out->deepseek_v4_head = {
                    legacyTensor(deepseek_v4_head.fn),
                    legacyTensor(deepseek_v4_head.base),
                    legacyTensor(deepseek_v4_head.scale),
                };
                return out;
            }
        };

        [[nodiscard]] inline const DeepSeekV4LayerWeights<TensorBase *> &layerWeights(
            const LayerWeights &layer) noexcept
        {
            static const DeepSeekV4LayerWeights<TensorBase *> kEmpty{};
            if (const auto *b = dynamic_cast<const DeepSeekV4LayerWeightsBundle *>(layer.model_weights.get()))
                return b->weights;
            return kEmpty;
        }

        [[nodiscard]] inline const DeepSeekV4LayerWeights<const WeightBinding *> &layerWeightBindings(
            const LayerWeightBindings &layer) noexcept
        {
            static const DeepSeekV4LayerWeights<const WeightBinding *> kEmpty{};
            if (const auto *b = dynamic_cast<const DeepSeekV4LayerWeightBindingsBundle *>(layer.model_weights.get()))
                return b->bindings;
            return kEmpty;
        }

        [[nodiscard]] inline const DeepSeekV4HyperConnectionWeights<TensorBase *> &headWeights(
            const ModelWeights &model) noexcept
        {
            static const DeepSeekV4HyperConnectionWeights<TensorBase *> kEmpty{};
            if (const auto *b = dynamic_cast<const DeepSeekV4HeadWeightsBundle *>(model.model_weights.get()))
                return b->deepseek_v4_head;
            return kEmpty;
        }

        [[nodiscard]] inline const DeepSeekV4HyperConnectionWeights<const WeightBinding *> &headWeightBindings(
            const ModelWeightBindings &model) noexcept
        {
            static const DeepSeekV4HyperConnectionWeights<const WeightBinding *> kEmpty{};
            if (const auto *b = dynamic_cast<const DeepSeekV4HeadWeightBindingsBundle *>(model.model_weights.get()))
                return b->deepseek_v4_head;
            return kEmpty;
        }

        inline void setLayerWeights(LayerWeights &layer, DeepSeekV4LayerWeights<TensorBase *> weights)
        {
            auto bundle = std::make_shared<DeepSeekV4LayerWeightsBundle>();
            bundle->weights = std::move(weights);
            layer.model_weights = std::move(bundle);
        }

        inline void setLayerWeightBindings(LayerWeightBindings &layer,
                                           DeepSeekV4LayerWeights<const WeightBinding *> bindings)
        {
            auto bundle = std::make_shared<DeepSeekV4LayerWeightBindingsBundle>();
            bundle->bindings = std::move(bindings);
            layer.model_weights = std::move(bundle);
        }

        inline void setHeadWeights(ModelWeights &model, DeepSeekV4HyperConnectionWeights<TensorBase *> head)
        {
            auto bundle = std::make_shared<DeepSeekV4HeadWeightsBundle>();
            bundle->deepseek_v4_head = std::move(head);
            model.model_weights = std::move(bundle);
        }

        inline void setHeadWeightBindings(ModelWeightBindings &model,
                                          DeepSeekV4HyperConnectionWeights<const WeightBinding *> head)
        {
            auto bundle = std::make_shared<DeepSeekV4HeadWeightBindingsBundle>();
            bundle->deepseek_v4_head = std::move(head);
            model.model_weights = std::move(bundle);
        }

        [[nodiscard]] std::shared_ptr<const IModelWeightBindingLoader> makeWeightBindingLoader();
    } // namespace deepseek4
} // namespace llaminar2
