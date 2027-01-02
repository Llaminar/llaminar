/**
 * @file Qwen4ExpMemoryGeometry.h
 * @brief Qwen4Exp (Flash Next) planning geometry, predictor metadata, and ModelMemoryProfile accessors.
 */
#pragma once

#include "Qwen4ExpPredictorPolicy.h"
#include "../../planning/ModelMemoryProfile.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace llaminar2
{
    class Qwen4ExpConfig;

    /**
     * @brief Exact HC/QSA/PLE allocation inputs retained without runtime state.
     *
     * This is a typed metadata BOM contribution, not live memory accounting.
     * Table source capacity is separate from ordinary staged model weights.
     * Request history sizes retain token/channel geometry so every allocator
     * and archive format can derive its own admitted representation exactly.
     */
    struct Qwen4ExpMemoryGeometry
    {
        uint32_t residual_width = 0;
        uint32_t terminal_head_width = 0;
        uint32_t residual_branches = 0;
        uint32_t residual_gate_rank = 0;
        uint32_t indexer_query_heads = 0;
        uint32_t indexer_key_heads = 0;
        uint32_t indexer_head_dimension = 0;
        uint32_t compression_ratio = 0;
        uint32_t selected_token_budget = 0;
        uint32_t maximum_selected_tokens = 0;
        uint32_t ple_decoder_layer = 0;
        uint32_t ple_heads = 0;
        uint32_t ple_row_elements = 0;
        uint32_t ple_convolution_kernel = 0;
        uint32_t ple_convolution_dilation = 0;
        uint32_t ple_convolution_history = 0;
        uint32_t ple_hash_history_tokens = 0;
        uint32_t ple_table_gguf_type = 0;
        uint64_t ple_table_rows = 0;
        uint64_t ple_table_row_bytes = 0;
        uint64_t ple_table_native_bytes = 0;
        /** Original immutable head metadata; these are source facts, not derived storage ranges. */
        std::vector<std::uint64_t> ple_head_offsets;
        std::vector<std::uint64_t> ple_head_vocab_sizes;
        /** Main and exported predictor sparse layers in canonical block order. */
        std::vector<uint32_t> sparse_decoder_layers;
        /** @brief Project the validated immutable model config into this metadata-only contract. */
        [[nodiscard]] static Qwen4ExpMemoryGeometry fromConfig(const Qwen4ExpConfig &config);
        /** @return Index keys of every complete pool; raw keys of the incomplete ones and the n-gram histories. */
        [[nodiscard]] SparseServingState servingState(int main_layers) const;
        bool operator==(const Qwen4ExpMemoryGeometry &) const = default;
    };

    namespace qwen4exp
    {
        struct Qwen4ExpPlanningGeometry final : IModelPlanningGeometry
        {
            Qwen4ExpMemoryGeometry geometry;
            std::optional<Qwen4ExpPredictorMetadata> predictor;

            [[nodiscard]] const char *architectureName() const noexcept override { return "qwen4exp"; }
            [[nodiscard]] int residualWidth(int /*d_model*/) const noexcept override
            {
                return static_cast<int>(geometry.residual_width);
            }
            [[nodiscard]] bool hasSeparatePredictorLayers() const noexcept override { return true; }
            [[nodiscard]] std::optional<SparseServingState> sparseServingState(int n_layers) const override
            {
                return geometry.servingState(n_layers);
            }
            [[nodiscard]] std::size_t sparseQueryProgramCount(int main_layers) const override;
            [[nodiscard]] std::size_t sparseLayerCount(
                int first_layer, int last_layer, int total_layers) const override;
            [[nodiscard]] PlanningLayerStateKind layerStateKind(
                int layer, int main_layers, int total_layers) const override;
            [[nodiscard]] bool hasImmutableRowTable() const noexcept override { return true; }
            void validate(const ModelMemoryProfile &profile) const override;

            [[nodiscard]] Qwen4ExpLayerKind resolvedLayerKind(
                const ModelMemoryProfile &profile, int layer) const;
        };

        [[nodiscard]] inline const Qwen4ExpPlanningGeometry *planningGeometry(
            const ModelMemoryProfile &profile) noexcept
        {
            return profile.modelGeometryAs<Qwen4ExpPlanningGeometry>();
        }

        [[nodiscard]] inline const Qwen4ExpMemoryGeometry *memoryGeometry(
            const ModelMemoryProfile &profile) noexcept
        {
            const auto *pg = planningGeometry(profile);
            return pg ? &pg->geometry : nullptr;
        }

        [[nodiscard]] inline const std::optional<Qwen4ExpPredictorMetadata> &predictorMetadata(
            const ModelMemoryProfile &profile) noexcept
        {
            static const std::optional<Qwen4ExpPredictorMetadata> kEmpty = std::nullopt;
            const auto *pg = planningGeometry(profile);
            return pg ? pg->predictor : kEmpty;
        }

        template <typename Fn>
        inline void updatePlanningGeometry(ModelMemoryProfile &profile, Fn &&fn)
        {
            profile.updateModelGeometry<Qwen4ExpPlanningGeometry>(std::forward<Fn>(fn));
        }

        inline void setMemoryGeometry(ModelMemoryProfile &profile, Qwen4ExpMemoryGeometry geometry)
        {
            updatePlanningGeometry(profile, [&](Qwen4ExpPlanningGeometry &pg) {
                pg.geometry = std::move(geometry);
            });
        }

        inline void setPredictorMetadata(ModelMemoryProfile &profile,
                                         std::optional<Qwen4ExpPredictorMetadata> predictor)
        {
            updatePlanningGeometry(profile, [&](Qwen4ExpPlanningGeometry &pg) {
                pg.predictor = std::move(predictor);
            });
        }

        [[nodiscard]] Qwen4ExpLayerKind layerKind(const ModelMemoryProfile &profile, int layer);
        [[nodiscard]] size_t sparseLayerCount(
            const ModelMemoryProfile &profile, int first_layer, int last_layer);

        [[nodiscard]] std::shared_ptr<const IPlanningGeometryCodec> makePlanningGeometryCodec();
    } // namespace qwen4exp
} // namespace llaminar2
