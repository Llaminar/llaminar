/**
 * @file Qwen4ExpGraphExtension.h
 * @brief Qwen4Exp (Flash Next) model-owned GraphConfig extension and weight bundle adapters.
 */
#pragma once

#include "../GraphTypes.h"
#include "Qwen4ExpWeights.h"
#include "../../kernels/common/QuantizedActivationOperandPrecision.h"
#include "../../kernels/qwen4exp/QwenSparseAttentionArithmetic.h"

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

namespace llaminar2
{
    class Qwen4ExpConfig;
    class Qwen4ExpReplicatedPLECohort;

    namespace qwen4exp
    {
        struct Qwen4ExpGraphExtension final : IModelGraphExtension
        {
            std::shared_ptr<const Qwen4ExpConfig> config;
            QwenSparseAttentionArithmetic attention_arithmetic =
                QwenSparseAttentionArithmetic::FixedFP32;
            QwenSparseAttentionPhaseSchedule attention_phase_schedule =
                QwenSparseAttentionPhaseSchedule::Uniform;

            QuantizedActivationOperandPrecision hc_up_activation = kDefaultQwen4ExpHCUpActivation;
            bool resident_ffn_candidate = false;
            bool hidden_q8_reuse_candidate = false;
            bool hc_down_publish_candidate = false;
            bool hc_down_lookahead_candidate = false;
            bool hc_norm_q8_candidate = false;
            bool hc_short_k_read_candidate = false;
            bool gate_up_completion_candidate = false;
            bool down_completion_candidate = false;
            QuantizedActivationOperandPrecision gdn_output_activation =
                QuantizedActivationOperandPrecision::SingleQ8;
            QuantizedActivationOperandPrecision fa_output_activation =
                QuantizedActivationOperandPrecision::SingleQ8;
            QuantizedActivationOperandPrecision gdn_qkv_activation =
                QuantizedActivationOperandPrecision::SingleQ8;

            std::shared_ptr<const Qwen4ExpReplicatedPLECohort> replicated_ple_cohort;

            [[nodiscard]] const char *architectureName() const noexcept override { return "qwen4exp"; }
            [[nodiscard]] int residualWidth(int d_model) const override;
            [[nodiscard]] int terminalHeadWidth(int d_model) const override;
            [[nodiscard]] bool usesResidualTrunk() const noexcept override { return config != nullptr; }
            [[nodiscard]] std::optional<SparseServingState> sparseServingState() const override;
            [[nodiscard]] MTPShiftedCacheOrigin mtpShiftedCacheOrigin() const noexcept override
            {
                return config ? MTPShiftedCacheOrigin::VisibleZeroHiddenTokenZero
                              : MTPShiftedCacheOrigin::SuccessorPairsOnly;
            }
        };

        [[nodiscard]] inline const Qwen4ExpGraphExtension *graphExtension(const GraphConfig &cfg) noexcept
        {
            return cfg.modelExtensionAs<Qwen4ExpGraphExtension>();
        }

        [[nodiscard]] inline const Qwen4ExpGraphExtension &graphExtensionOrDefault(const GraphConfig &cfg) noexcept
        {
            static const Qwen4ExpGraphExtension kDefault{};
            const auto *ext = graphExtension(cfg);
            return ext ? *ext : kDefault;
        }

        [[nodiscard]] inline const std::shared_ptr<const Qwen4ExpConfig> &config(const GraphConfig &cfg) noexcept
        {
            static const std::shared_ptr<const Qwen4ExpConfig> kNull{};
            const auto *ext = graphExtension(cfg);
            return ext ? ext->config : kNull;
        }

        template <typename Fn>
        inline void updateGraphExtension(GraphConfig &cfg, Fn &&fn)
        {
            cfg.updateModelExtension<Qwen4ExpGraphExtension>(std::forward<Fn>(fn));
        }

        inline void bindAdmittedQwenSparseAttentionProgram(
            GraphConfig &cfg,
            const std::shared_ptr<const std::vector<QwenSparseAttentionParticipantProgram>> &participants)
        {
            if (!config(cfg))
                throw std::invalid_argument(
                    "QSA admission binding requires registered Flash Next metadata");
            if (cfg.pp_layer_offset < 0 || cfg.n_layers <= 0 ||
                static_cast<size_t>(cfg.pp_layer_offset) > cfg.layer_types.size() ||
                static_cast<size_t>(cfg.n_layers) >
                    cfg.layer_types.size() - static_cast<size_t>(cfg.pp_layer_offset))
                throw std::invalid_argument("QSA factory has an invalid declared layer interval");
            const auto first = cfg.layer_types.begin() + cfg.pp_layer_offset;
            if (std::none_of(first,
                             first + cfg.n_layers,
                             [](const auto &kind) { return kind == "full_attention"; }))
                return;
            const auto program = admittedQwenSparseAttentionPolicy(
                participants, cfg.default_device, cfg.pp_layer_offset, cfg.pp_layer_offset + cfg.n_layers - 1);
            if (program.arithmetic != QwenSparseAttentionArithmetic::FixedFP32 &&
                (resolveKVCacheStoragePrecision(cfg.kv_cache_precision, cfg.default_device.is_cpu()) !=
                     ActivationPrecision::FP16 ||
                 cfg.head_dim != 256 || cfg.partial_rotary_factor != 0.25f))
                throw std::invalid_argument(
                    "QSA graph geometry disagrees with its admitted FP16 program");
            if (program.schedule == QwenSparseAttentionPhaseSchedule::Prefill8Decode33 &&
                cfg.max_request_count != 1)
                throw std::invalid_argument(
                    "QSA graph requests disagree with its admitted split program");
            updateGraphExtension(cfg, [&](Qwen4ExpGraphExtension &ext) {
                ext.attention_arithmetic = program.arithmetic;
                ext.attention_phase_schedule = program.schedule;
            });
        }

        // ── Weight Bundles ───────────────────────────────────────────────────

        struct Qwen4ExpLayerWeightsBundle final : IModelLayerWeights
        {
            Qwen4ExpLayerWeights<TensorBase *> weights;
        };

        struct Qwen4ExpLayerWeightBindingsBundle final : IModelLayerWeightBindings
        {
            Qwen4ExpLayerWeights<const WeightBinding *> bindings;

            [[nodiscard]] std::shared_ptr<const IModelLayerWeights> toLegacy() const override
            {
                auto out = std::make_shared<Qwen4ExpLayerWeightsBundle>();
                out->weights = mapQwen4ExpLayerWeights(bindings, legacyTensor);
                return out;
            }
        };

        struct Qwen4ExpHeadWeightsBundle final : IModelWeightBundle
        {
            HyperConnectionWeights<TensorBase *> hyper_connection_head;
        };

        struct Qwen4ExpHeadWeightBindingsBundle final : IModelWeightBundleBindings
        {
            HyperConnectionWeights<const WeightBinding *> hyper_connection_head;

            [[nodiscard]] std::shared_ptr<const IModelWeightBundle> toLegacy() const override
            {
                auto out = std::make_shared<Qwen4ExpHeadWeightsBundle>();
                out->hyper_connection_head = mapHyperConnectionWeights(hyper_connection_head, legacyTensor);
                return out;
            }
        };

        [[nodiscard]] inline const Qwen4ExpLayerWeights<TensorBase *> &layerWeights(
            const LayerWeights &layer) noexcept
        {
            static const Qwen4ExpLayerWeights<TensorBase *> kEmpty{};
            if (const auto *b = dynamic_cast<const Qwen4ExpLayerWeightsBundle *>(layer.model_weights.get()))
                return b->weights;
            return kEmpty;
        }

        [[nodiscard]] inline const Qwen4ExpLayerWeights<const WeightBinding *> &layerWeightBindings(
            const LayerWeightBindings &layer) noexcept
        {
            static const Qwen4ExpLayerWeights<const WeightBinding *> kEmpty{};
            if (const auto *b = dynamic_cast<const Qwen4ExpLayerWeightBindingsBundle *>(layer.model_weights.get()))
                return b->bindings;
            return kEmpty;
        }

        [[nodiscard]] inline const HyperConnectionWeights<TensorBase *> &headWeights(
            const ModelWeights &model) noexcept
        {
            static const HyperConnectionWeights<TensorBase *> kEmpty{};
            if (const auto *b = dynamic_cast<const Qwen4ExpHeadWeightsBundle *>(model.model_weights.get()))
                return b->hyper_connection_head;
            return kEmpty;
        }

        [[nodiscard]] inline const HyperConnectionWeights<TensorBase *> &headWeights(
            const MTPDepthWeights &depth) noexcept
        {
            static const HyperConnectionWeights<TensorBase *> kEmpty{};
            if (const auto *b = dynamic_cast<const Qwen4ExpHeadWeightsBundle *>(depth.model_weights.get()))
                return b->hyper_connection_head;
            return kEmpty;
        }

        [[nodiscard]] inline const HyperConnectionWeights<const WeightBinding *> &headWeightBindings(
            const ModelWeightBindings &model) noexcept
        {
            static const HyperConnectionWeights<const WeightBinding *> kEmpty{};
            if (const auto *b = dynamic_cast<const Qwen4ExpHeadWeightBindingsBundle *>(model.model_weights.get()))
                return b->hyper_connection_head;
            return kEmpty;
        }

        [[nodiscard]] inline const HyperConnectionWeights<const WeightBinding *> &headWeightBindings(
            const MTPDepthWeightBindings &depth) noexcept
        {
            static const HyperConnectionWeights<const WeightBinding *> kEmpty{};
            if (const auto *b = dynamic_cast<const Qwen4ExpHeadWeightBindingsBundle *>(depth.model_weights.get()))
                return b->hyper_connection_head;
            return kEmpty;
        }

        inline void setLayerWeights(LayerWeights &layer, Qwen4ExpLayerWeights<TensorBase *> weights)
        {
            auto bundle = std::make_shared<Qwen4ExpLayerWeightsBundle>();
            bundle->weights = std::move(weights);
            layer.model_weights = std::move(bundle);
        }

        inline void setLayerWeightBindings(LayerWeightBindings &layer,
                                           Qwen4ExpLayerWeights<const WeightBinding *> bindings)
        {
            auto bundle = std::make_shared<Qwen4ExpLayerWeightBindingsBundle>();
            bundle->bindings = std::move(bindings);
            layer.model_weights = std::move(bundle);
        }

        inline void setHeadWeights(ModelWeights &model, HyperConnectionWeights<TensorBase *> head)
        {
            auto bundle = std::make_shared<Qwen4ExpHeadWeightsBundle>();
            bundle->hyper_connection_head = std::move(head);
            model.model_weights = std::move(bundle);
        }

        inline void setHeadWeights(MTPDepthWeights &depth, HyperConnectionWeights<TensorBase *> head)
        {
            auto bundle = std::make_shared<Qwen4ExpHeadWeightsBundle>();
            bundle->hyper_connection_head = std::move(head);
            depth.model_weights = std::move(bundle);
        }

        inline void setHeadWeightBindings(ModelWeightBindings &model,
                                          HyperConnectionWeights<const WeightBinding *> head)
        {
            auto bundle = std::make_shared<Qwen4ExpHeadWeightBindingsBundle>();
            bundle->hyper_connection_head = std::move(head);
            model.model_weights = std::move(bundle);
        }

        inline void setHeadWeightBindings(MTPDepthWeightBindings &depth,
                                          HyperConnectionWeights<const WeightBinding *> head)
        {
            auto bundle = std::make_shared<Qwen4ExpHeadWeightBindingsBundle>();
            bundle->hyper_connection_head = std::move(head);
            depth.model_weights = std::move(bundle);
        }

        [[nodiscard]] std::shared_ptr<const IModelWeightBindingLoader> makeWeightBindingLoader();
    } // namespace qwen4exp
} // namespace llaminar2
