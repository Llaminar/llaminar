/**
 * @file ModelPlanningGeometry.h
 * @brief Model-neutral planning geometry interface and wire codec registry for ModelMemoryProfile.
 */
#pragma once

#include "../execution/serving/ModelServingState.h"
#include "../loaders/SharedPredictorGGUFSource.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace llaminar2
{
    struct GGUFModel;
    struct GGUFTensorInfo;
    struct ModelMemoryProfile;

    /** @brief Model-neutral layer state classification used by memory estimators. */
    enum class PlanningLayerStateKind : uint8_t
    {
        Dense = 0,
        Recurrent = 1,
        SparseAttention = 2,
    };

    /**
     * @brief Immutable model-owned planning geometry attached to ModelMemoryProfile.
     *
     * Exposes generic planning-wide queries without leaking concrete model
     * geometry headers into planning/ModelMemoryProfile.{h,cpp}.
     */
    class IModelPlanningGeometry
    {
    public:
        virtual ~IModelPlanningGeometry() = default;

        /** @return Canonical architecture tag owning this geometry payload (e.g. "qwen4exp", "deepseek4", "nemochonk"). */
        [[nodiscard]] virtual const char *architectureName() const noexcept = 0;

        /** @return Full residual trunk width carried between pipeline stages. */
        [[nodiscard]] virtual int residualWidth(int d_model) const noexcept { return d_model; }

        /** @return True when GGUF block_count excludes trailing MTP/predictor blocks. */
        [[nodiscard]] virtual bool hasSeparatePredictorLayers() const noexcept { return false; }

        /** @return Serving state geometry for models that do not store K/V in a selectable codec. */
        [[nodiscard]] virtual std::optional<ModelServingState> servingState(int n_layers) const
        {
            (void)n_layers;
            return std::nullopt;
        }

        /** @return Sparse-attention serving state kept beside K/V. */
        [[nodiscard]] virtual std::optional<SparseServingState> sparseServingState(int n_layers) const
        {
            (void)n_layers;
            return std::nullopt;
        }

        /** @return Number of immutable serving query programs over the complete main model. */
        [[nodiscard]] virtual std::size_t sparseQueryProgramCount(int main_layers) const
        {
            (void)main_layers;
            return 1u;
        }

        /** @return Number of sparse attention layers in the inclusive [first_layer, last_layer] interval. */
        [[nodiscard]] virtual std::size_t sparseLayerCount(
            int first_layer, int last_layer, int total_layers) const
        {
            (void)first_layer;
            (void)last_layer;
            (void)total_layers;
            return 0u;
        }

        /** @return Model-neutral layer state kind for @p layer in [0, total_layers). */
        [[nodiscard]] virtual PlanningLayerStateKind layerStateKind(
            int layer, int main_layers, int total_layers) const
        {
            (void)layer;
            (void)main_layers;
            (void)total_layers;
            return PlanningLayerStateKind::Dense;
        }

        /** @return True when this model owns an immutable row table (e.g. PLE/n-gram table). */
        [[nodiscard]] virtual bool hasImmutableRowTable() const noexcept { return false; }

        /** @return Vision/image bank rows reserved per request (0 when absent). */
        [[nodiscard]] virtual uint32_t imageBankRows() const noexcept { return 0u; }

        /** @brief Validate geometry relationships against the enclosing profile before admission/wire export. */
        virtual void validate(const ModelMemoryProfile &profile) const { (void)profile; }
    };

    /**
     * @brief Model-registered codec owning GGUF extraction, validation, and binary wire framing.
     */
    class IPlanningGeometryCodec
    {
    public:
        virtual ~IPlanningGeometryCodec() = default;

        /** @return Canonical wire tag for this codec (e.g. "qwen4exp", "deepseek4", "nemochonk"). */
        [[nodiscard]] virtual const char *architectureName() const noexcept = 0;

        /** @return True when @p architecture is owned by this codec. */
        [[nodiscard]] virtual bool matchesArchitecture(const std::string &architecture) const = 0;

        /** @return True when this architecture publishes main block_count separately from trailing predictors even when model_geometry is absent. */
        [[nodiscard]] virtual bool hasSeparatePredictorLayersWithoutGeometry() const noexcept { return false; }

        /**
         * @brief Populate profile metadata and model_geometry from a parsed GGUF model.
         * @return True when the codec populated all scalar metadata fields itself; false when
         *         ModelMemoryProfile::fromGGUF should run generic scalar extraction first and
         *         then call finalizeFromGGUF().
         */
        [[nodiscard]] virtual bool populateFromGGUF(
            const GGUFModel &model, ModelMemoryProfile &profile) const = 0;

        /** @brief Optional post-generic-scalar hook (used e.g. to attach geometry and override MoE d_ff). */
        virtual void finalizeFromGGUF(const GGUFModel &model, ModelMemoryProfile &profile) const
        {
            (void)model;
            (void)profile;
        }

        /** @brief Apply an authenticated external shared predictor GGUF onto @p profile. */
        virtual void applySidecarPredictor(
            const GGUFModel &main,
            const GGUFModel &predictor,
            SharedPredictorMaterialization materialization,
            bool predictor_repack_q4_0,
            ModelMemoryProfile &profile,
            const std::function<void(const GGUFTensorInfo &)> &append_tensor) const
        {
            (void)main;
            (void)predictor;
            (void)materialization;
            (void)predictor_repack_q4_0;
            (void)profile;
            (void)append_tensor;
            throw std::invalid_argument(
                std::string("Shared predictor sidecar is unsupported for architecture: ") +
                architectureName());
        }

        /** @brief Validate a profile matching this architecture when model_geometry is absent. */
        virtual void validateWithoutGeometry(const ModelMemoryProfile &profile) const { (void)profile; }

        /** @brief Encode @p geometry into an opaque wire byte payload. */
        [[nodiscard]] virtual std::vector<uint8_t> serialize(
            const IModelPlanningGeometry &geometry) const = 0;

        /** @brief Decode an opaque wire byte payload into a validated immutable geometry. */
        [[nodiscard]] virtual std::shared_ptr<const IModelPlanningGeometry> deserialize(
            const uint8_t *data, size_t size, const ModelMemoryProfile &profile) const = 0;
    };

    /**
     * @brief Registry mapping architecture names / wire tags to model-owned planning geometry codecs.
     */
    class PlanningGeometryCodecRegistry
    {
    public:
        static void registerCodec(std::shared_ptr<const IPlanningGeometryCodec> codec);

        [[nodiscard]] static std::shared_ptr<const IPlanningGeometryCodec> findForArchitecture(
            const std::string &architecture);

        [[nodiscard]] static std::shared_ptr<const IPlanningGeometryCodec> findByTag(
            const std::string &tag);
    };

} // namespace llaminar2
