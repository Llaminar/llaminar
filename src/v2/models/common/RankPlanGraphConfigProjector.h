/**
 * @file RankPlanGraphConfigProjector.h
 * @brief Model-neutral RankExecutionPlan -> GraphConfig / GraphConfigBuildResult projection service.
 *
 * Extracted once so every model family's IGraphConfigBuilder composes the exact
 * same TP/PP rank-plan projection without inheriting from QwenStandardGraphConfigBuilder.
 */
#pragma once

#include "../IGraphConfigBuilder.h"

#include <memory>
#include <vector>

namespace llaminar2
{
struct GraphConfig;

/**
 * @brief Stateless model-neutral projector from RankExecutionPlan into GraphConfig.
 */
class RankPlanGraphConfigProjector
{
public:
    /** @brief Build generic GraphConfigBuildResult from rank execution plan and model config. */
    static GraphConfigBuildResult buildConfig(
        const RankExecutionPlan &plan,
        const ModelConfig &model_config);

    /** @brief Populate GraphConfig TP/PP/device fields from rank execution plan and model config. */
    static bool buildGraphConfig(
        const RankExecutionPlan &plan,
        const ModelConfig &model_config,
        GraphConfig &config);

    /** @brief Populate standard GGUF architecture dimensions from IModelContext. */
    static bool populateStandardFromModelContext(
        IModelContext &ctx,
        GraphConfig &config);

    /** @brief Compute head start index for a TP shard. */
    static int computeHeadStart(
        int total_heads,
        int shard_index,
        int total_shards,
        const std::vector<float> &weights);

    /** @brief Compute local head count for a TP shard. */
    static int computeLocalHeads(
        int total_heads,
        int shard_index,
        int total_shards,
        const std::vector<float> &weights);

private:
    static std::unique_ptr<LayerDevicePlacement> createPlacement(
        const RankExecutionPlan &plan,
        const ModelConfig &model_config);
    static void configureAttentionTP(
        GraphConfig &config,
        const RankExecutionPlan &plan,
        const ModelConfig &model_config,
        const LayerDevicePlacement &placement);
    static void configureFFNTP(
        GraphConfig &config,
        const RankExecutionPlan &plan,
        const ModelConfig &model_config);
    static void configureLMHeadTP(
        GraphConfig &config,
        const RankExecutionPlan &plan,
        const ModelConfig &model_config);
};

} // namespace llaminar2
