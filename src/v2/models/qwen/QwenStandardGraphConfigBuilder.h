/**
 * @file QwenStandardGraphConfigBuilder.h
 * @brief Qwen2/Qwen3 graph configuration builder.
 *
 * Composes RankPlanGraphConfigProjector for model-neutral TP/PP projection and
 * supplies Qwen2/Qwen3 GGUF KV-scale defaults and weight naming.
 */
#pragma once

#include "../IGraphConfigBuilder.h"

namespace llaminar2
{
    struct GraphConfig;

    class QwenStandardGraphConfigBuilder : public IGraphConfigBuilder
    {
    public:
        QwenStandardGraphConfigBuilder() = default;
        ~QwenStandardGraphConfigBuilder() override = default;

        GraphConfigBuildResult buildConfig(
            const RankExecutionPlan &plan,
            const ModelConfig &model_config,
            IWeightManager &weight_manager) override;

        bool buildGraphConfig(
            const RankExecutionPlan &plan,
            const ModelConfig &model_config,
            IWeightManager &weight_manager,
            GraphConfig &config) override;

        bool populateFromModelContext(
            IModelContext &ctx,
            GraphConfig &config) override;

        ModelWeights buildWeights(WeightAccessor get_weight) override;
    };

} // namespace llaminar2
