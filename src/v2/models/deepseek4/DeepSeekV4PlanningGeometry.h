/**
 * @file DeepSeekV4PlanningGeometry.h
 * @brief DeepSeek-V4 planning geometry wrapper, wire codec factory, and ModelMemoryProfile accessors.
 */
#pragma once

#include "DeepSeekV4BufferLayout.h"
#include "../../planning/ModelMemoryProfile.h"

#include <memory>
#include <utility>

namespace llaminar2::deepseek4
{
    struct DeepSeekV4PlanningGeometry final : IModelPlanningGeometry
    {
        DeepSeekV4MemoryGeometry geometry;

        [[nodiscard]] const char *architectureName() const noexcept override { return "deepseek4"; }
        [[nodiscard]] int residualWidth(int /*d_model*/) const noexcept override
        {
            return static_cast<int>(geometry.hidden * geometry.hc);
        }
        [[nodiscard]] std::optional<ModelServingState> servingState(int /*n_layers*/) const override
        {
            return geometry.servingState();
        }
        [[nodiscard]] PlanningLayerStateKind layerStateKind(
            int /*layer*/, int /*main_layers*/, int /*total_layers*/) const override
        {
            return PlanningLayerStateKind::SparseAttention;
        }
        [[nodiscard]] uint32_t imageBankRows() const noexcept override { return geometry.image_bank_rows; }
        void validate(const ModelMemoryProfile &profile) const override;
    };

    [[nodiscard]] inline const DeepSeekV4PlanningGeometry *planningGeometry(
        const ModelMemoryProfile &profile) noexcept
    {
        return profile.modelGeometryAs<DeepSeekV4PlanningGeometry>();
    }

    [[nodiscard]] inline const DeepSeekV4MemoryGeometry *memoryGeometry(
        const ModelMemoryProfile &profile) noexcept
    {
        const auto *pg = planningGeometry(profile);
        return pg ? &pg->geometry : nullptr;
    }

    template <typename Fn>
    inline void updatePlanningGeometry(ModelMemoryProfile &profile, Fn &&fn)
    {
        profile.updateModelGeometry<DeepSeekV4PlanningGeometry>(std::forward<Fn>(fn));
    }

    inline void setMemoryGeometry(ModelMemoryProfile &profile, DeepSeekV4MemoryGeometry geometry)
    {
        updatePlanningGeometry(profile, [&](DeepSeekV4PlanningGeometry &pg) {
            pg.geometry = std::move(geometry);
        });
    }

    [[nodiscard]] std::shared_ptr<const IPlanningGeometryCodec> makePlanningGeometryCodec();
} // namespace llaminar2::deepseek4
