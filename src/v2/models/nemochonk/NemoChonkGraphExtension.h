/**
 * @file NemoChonkGraphExtension.h
 * @brief NemoChonk model-owned GraphConfig extension and weight bundle adapters.
 */
#pragma once

#include "../GraphTypes.h"
#include "NemoChonkWeights.h"

#include <memory>
#include <utility>

namespace llaminar2
{
    class NemoChonkConfig;

    namespace nemochonk
    {
        struct NemoChonkGraphExtension final : IModelGraphExtension
        {
            std::shared_ptr<const NemoChonkConfig> config;

            [[nodiscard]] const char *architectureName() const noexcept override { return "nemochonk"; }
            [[nodiscard]] int residualWidth(int d_model) const override;
            [[nodiscard]] int terminalHeadWidth(int d_model) const override;
            [[nodiscard]] std::optional<ModelServingState> servingState() const override;
        };

        [[nodiscard]] inline const NemoChonkGraphExtension *graphExtension(const GraphConfig &cfg) noexcept
        {
            return cfg.modelExtensionAs<NemoChonkGraphExtension>();
        }

        [[nodiscard]] inline const std::shared_ptr<const NemoChonkConfig> &config(const GraphConfig &cfg) noexcept
        {
            static const std::shared_ptr<const NemoChonkConfig> kNull{};
            const auto *ext = graphExtension(cfg);
            return ext ? ext->config : kNull;
        }

        template <typename Fn>
        inline void updateGraphExtension(GraphConfig &cfg, Fn &&fn)
        {
            cfg.updateModelExtension<NemoChonkGraphExtension>(std::forward<Fn>(fn));
        }

        // ── Weight Bundles ───────────────────────────────────────────────────

        struct NemoChonkLayerWeightsBundle final : IModelLayerWeights
        {
            NemoChonkLayerWeights weights;
        };

        struct NemoChonkHeadWeightsBundle final : IModelWeightBundle
        {
            TensorBase *hc_head_read = nullptr;
        };

        [[nodiscard]] inline const NemoChonkLayerWeights &layerWeights(const LayerWeights &layer) noexcept
        {
            static const NemoChonkLayerWeights kEmpty{};
            if (const auto *b = dynamic_cast<const NemoChonkLayerWeightsBundle *>(layer.model_weights.get()))
                return b->weights;
            return kEmpty;
        }

        [[nodiscard]] inline TensorBase *hcHeadRead(const ModelWeights &model) noexcept
        {
            if (const auto *b = dynamic_cast<const NemoChonkHeadWeightsBundle *>(model.model_weights.get()))
                return b->hc_head_read;
            return nullptr;
        }

        [[nodiscard]] inline TensorBase *hcHeadRead(const MTPDepthWeights &depth) noexcept
        {
            if (const auto *b = dynamic_cast<const NemoChonkHeadWeightsBundle *>(depth.model_weights.get()))
                return b->hc_head_read;
            return nullptr;
        }

        inline void setLayerWeights(LayerWeights &layer, NemoChonkLayerWeights weights)
        {
            auto bundle = std::make_shared<NemoChonkLayerWeightsBundle>();
            bundle->weights = std::move(weights);
            layer.model_weights = std::move(bundle);
        }

        inline void setHcHeadRead(ModelWeights &model, TensorBase *hc_head_read)
        {
            auto bundle = std::make_shared<NemoChonkHeadWeightsBundle>();
            bundle->hc_head_read = hc_head_read;
            model.model_weights = std::move(bundle);
        }

        inline void setHcHeadRead(MTPDepthWeights &depth, TensorBase *hc_head_read)
        {
            auto bundle = std::make_shared<NemoChonkHeadWeightsBundle>();
            bundle->hc_head_read = hc_head_read;
            depth.model_weights = std::move(bundle);
        }
    } // namespace nemochonk
} // namespace llaminar2
