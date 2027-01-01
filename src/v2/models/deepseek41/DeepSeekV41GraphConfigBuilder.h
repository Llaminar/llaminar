/**
 * @file DeepSeekV41GraphConfigBuilder.h
 * @brief Graph configuration and typed weight wiring of an authenticated deepseek41 GGUF.
 */
#pragma once

#include "../IGraphConfigBuilder.h"

namespace llaminar2
{
struct GGUFModel;

/** @brief Metadata-only specialization over RankPlanGraphConfigProjector; it never selects a backend. */
class DeepSeekV41GraphConfigBuilder final : public IGraphConfigBuilder
{
public:
    GraphConfigBuildResult buildConfig(const RankExecutionPlan &plan, const ModelConfig &model_config,
                                       IWeightManager &weight_manager) override;
    bool buildGraphConfig(const RankExecutionPlan &plan, const ModelConfig &model_config, IWeightManager &weight_manager,
                          GraphConfig &config) override;
    bool populateFromModelContext(IModelContext &ctx, GraphConfig &config) override;
    /** @brief The CPU engines read every encoding; a GPU grid reads those of deepseek41::admitDenseFormat and admitExpertFormat. */
    void admitTensorFormats(IModelContext &ctx, DeviceId device) const override;
    ExpertSwiGLUActivationPolicy routedExpertSwiGLU(const GGUFModel &model, int layer) const override;
    /**
     * @brief Apply an exact directory.
     * @throws std::invalid_argument for a malformed directory or a partial layer range.
     */
    static void populateFromDirectory(const GGUFModel &model, GraphConfig &config);
    ModelWeights buildWeights(WeightAccessor get_weight) override;
};
} // namespace llaminar2
