/**
 * @file NemoChonkGraphConfigBuilder.h
 * @brief Declarative model geometry and typed weight wiring for NemoChonk.
 *
 * Implements IGraphConfigBuilder directly over the model-neutral
 * RankPlanGraphConfigProjector service (zero Qwen inheritance).
 */
#pragma once

#include "../IGraphConfigBuilder.h"

namespace llaminar2
{
    struct GGUFModel;

    class NemoChonkGraphConfigBuilder final : public IGraphConfigBuilder
    {
    public:
        GraphConfigBuildResult buildConfig(
            const RankExecutionPlan &plan,
            const ModelConfig &model_config,
            IWeightManager &weight_manager) override;

        bool buildGraphConfig(
            const RankExecutionPlan &plan,
            const ModelConfig &model_config,
            IWeightManager &weight_manager,
            GraphConfig &config) override;

        bool populateFromModelContext(IModelContext &ctx, GraphConfig &config) override;
        static void populateFromDirectory(const GGUFModel &model, GraphConfig &config);
        ModelWeights buildWeights(WeightAccessor get_weight) override;
    };

} // namespace llaminar2
