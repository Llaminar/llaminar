/**
 * @file NemoChonkPlanningGeometry.h
 * @brief NemoChonk planning geometry wrapper, wire codec factory, and ModelMemoryProfile accessors.
 */
#pragma once

#include "NemoChonkMemoryGeometry.h"
#include "../../planning/ModelMemoryProfile.h"

#include <memory>
#include <utility>

namespace llaminar2::nemochonk
{
    struct NemoChonkPlanningGeometry final : IModelPlanningGeometry
    {
        NemoChonkMemoryGeometry geometry;

        [[nodiscard]] const char *architectureName() const noexcept override { return "nemochonk"; }
        [[nodiscard]] bool hasSeparatePredictorLayers() const noexcept override { return true; }
        [[nodiscard]] std::optional<ModelServingState> servingState(int /*n_layers*/) const override
        {
            return geometry.servingState();
        }
        [[nodiscard]] PlanningLayerStateKind layerStateKind(
            int layer, int main_layers, int total_layers) const override;
        void validate(const ModelMemoryProfile &profile) const override;
    };

    [[nodiscard]] inline const NemoChonkPlanningGeometry *planningGeometry(
        const ModelMemoryProfile &profile) noexcept
    {
        return profile.modelGeometryAs<NemoChonkPlanningGeometry>();
    }

    [[nodiscard]] inline const NemoChonkMemoryGeometry *memoryGeometry(
        const ModelMemoryProfile &profile) noexcept
    {
        const auto *pg = planningGeometry(profile);
        return pg ? &pg->geometry : nullptr;
    }

    template <typename Fn>
    inline void updatePlanningGeometry(ModelMemoryProfile &profile, Fn &&fn)
    {
        profile.updateModelGeometry<NemoChonkPlanningGeometry>(std::forward<Fn>(fn));
    }

    inline void setMemoryGeometry(ModelMemoryProfile &profile, NemoChonkMemoryGeometry geometry)
    {
        updatePlanningGeometry(profile, [&](NemoChonkPlanningGeometry &pg) {
            pg.geometry = std::move(geometry);
        });
    }

    [[nodiscard]] std::shared_ptr<const IPlanningGeometryCodec> makePlanningGeometryCodec();
} // namespace llaminar2::nemochonk
