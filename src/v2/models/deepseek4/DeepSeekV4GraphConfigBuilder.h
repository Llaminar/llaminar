/**
 * @file DeepSeekV4GraphConfigBuilder.h
 * @brief Declarative model geometry and typed weight wiring for DeepSeek-V4.
 *
 * Implements IGraphConfigBuilder directly over the model-neutral
 * RankPlanGraphConfigProjector service (zero Qwen inheritance).
 */
#pragma once

#include "../IGraphConfigBuilder.h"

namespace llaminar2
{
struct GGUFModel;

/** @brief Metadata-only specialization; it never selects an execution backend. */
class DeepSeekV4GraphConfigBuilder final : public IGraphConfigBuilder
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

    /** @brief Authenticate exact metadata and populate the participant's model contract. */
    bool populateFromModelContext(IModelContext &ctx, GraphConfig &config) override;
    /** @brief Operand limit of the routed experts from the metadata of the file. */
    ExpertSwiGLUActivationPolicy routedExpertSwiGLU(const GGUFModel &model, int layer) const override;
    /** @brief Apply an exact directory to an existing local layer range. */
    static void populateFromDirectory(const GGUFModel &model, GraphConfig &config);
    /** @brief Bind ordinary MoE roles plus the DeepSeek-V4 extension roles. */
    ModelWeights buildWeights(WeightAccessor get_weight) override;
};
} // namespace llaminar2
