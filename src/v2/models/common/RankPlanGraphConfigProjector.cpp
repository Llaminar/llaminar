/**
 * @file RankPlanGraphConfigProjector.cpp
 * @brief Implementation of model-neutral RankExecutionPlan -> GraphConfig projection.
 */
#include "RankPlanGraphConfigProjector.h"
#include "../GraphTypes.h"
#include "../../interfaces/IModelContext.h"
#include "../../loaders/IModelLoader.h"
#include "../../utils/DebugEnv.h"
#include "../../utils/Logger.h"

#include <cmath>
#include <numeric>

namespace llaminar2
{
GraphConfigBuildResult RankPlanGraphConfigProjector::buildConfig(
    const RankExecutionPlan &plan,
    const ModelConfig &model_config)
{
    GraphConfigBuildResult result;

    auto placement = createPlacement(plan, model_config);
    if (!placement)
    {
        result.success = false;
        result.error = "Failed to create layer device placement";
        return result;
    }

    result.model_info.n_layers = model_config.n_layers;
    result.model_info.n_heads = model_config.n_heads;
    result.model_info.n_kv_heads = model_config.n_kv_heads;
    result.model_info.d_model = model_config.hidden_size;
    result.model_info.d_ff = model_config.intermediate_size;
    result.model_info.vocab_size = model_config.vocab_size;
    result.model_info.head_dim = model_config.head_dim;

    result.execution_info.first_layer = plan.first_layer;
    result.execution_info.last_layer = plan.last_layer;
    result.execution_info.has_embedding = plan.has_embedding;
    result.execution_info.has_lm_head = plan.has_lm_head;
    result.execution_info.shard_index = plan.weight_shard.shard_index;
    result.execution_info.total_shards = plan.weight_shard.total_shards;
    result.execution_info.local_heads = placement->headsForDevice(plan.primary_device);
    result.execution_info.local_kv_heads = placement->kvHeadsForDevice(plan.primary_device);

    result.placement = std::move(placement);
    result.success = true;
    return result;
}

bool RankPlanGraphConfigProjector::buildGraphConfig(
    const RankExecutionPlan &plan,
    const ModelConfig &model_config,
    GraphConfig &config)
{
    auto placement = createPlacement(plan, model_config);
    if (!placement)
        return false;

    config.n_layers = model_config.n_layers;
    config.total_n_layers = model_config.n_layers;
    config.d_model = model_config.hidden_size;
    config.n_heads = model_config.n_heads;
    config.n_kv_heads = model_config.n_kv_heads;
    config.head_dim = model_config.head_dim;
    config.d_ff = model_config.intermediate_size;
    config.vocab_size = model_config.vocab_size;

    config.mtp_verifier_outcome_ownership =
        MTPVerifierOutcomeOwnershipPolicy::ParticipantLocal;
    config.mtp_request_terminal_hidden_publication =
        MTPRequestTerminalHiddenPublicationPolicy::GraphCapturedDeviceGeometry;
    config.mtp_shifted_prefill_hidden_publication =
        MTPShiftedPrefillHiddenPublicationPolicy::GraphIntegratedKVTransaction;

    config.default_device = plan.primary_device.toLocalDeviceId();
    config.rope_on_read = debugEnv().runtime_debug.rope_on_read;

    configureAttentionTP(config, plan, model_config, *placement);
    configureFFNTP(config, plan, model_config);
    configureLMHeadTP(config, plan, model_config);

    return true;
}

bool RankPlanGraphConfigProjector::populateStandardFromModelContext(
    IModelContext &ctx,
    GraphConfig &config)
{
    config.n_layers = ctx.blockCount();
    config.total_n_layers = ctx.totalBlockCount();
    config.d_model = ctx.embeddingLength();
    config.n_heads = ctx.headCount();
    config.n_kv_heads = ctx.headCountKV();
    config.vocab_size = ctx.vocabSize();

    config.mtp_verifier_outcome_ownership =
        MTPVerifierOutcomeOwnershipPolicy::ParticipantLocal;
    config.mtp_request_terminal_hidden_publication =
        MTPRequestTerminalHiddenPublicationPolicy::GraphCapturedDeviceGeometry;
    config.mtp_shifted_prefill_hidden_publication =
        MTPShiftedPrefillHiddenPublicationPolicy::GraphIntegratedKVTransaction;

    config.head_dim = ctx.keyLength() > 0
                          ? ctx.keyLength()
                          : config.d_model / config.n_heads;

    const int d_ff = ctx.feedForwardLength();
    if (d_ff > 0)
    {
        config.d_ff = d_ff;
    }
    else
    {
        config.d_ff = config.d_model * 4;
        LOG_WARN("[RankPlanGraphConfigProjector] feedForwardLength() returned 0, using estimate: "
                 << config.d_ff);
    }

    if (auto loader = ctx.loader())
    {
        config.rope_theta = loader->ropeTheta();
        config.rms_norm_eps = loader->rmsNormEps();
    }

    return true;
}

std::unique_ptr<LayerDevicePlacement> RankPlanGraphConfigProjector::createPlacement(
    const RankExecutionPlan &plan,
    const ModelConfig &model_config)
{
    return LayerDevicePlacement::fromExecutionPlan(
        plan,
        model_config.n_layers,
        model_config.n_heads,
        model_config.n_kv_heads);
}

void RankPlanGraphConfigProjector::configureAttentionTP(
    GraphConfig &config,
    const RankExecutionPlan &plan,
    const ModelConfig &model_config,
    const LayerDevicePlacement &placement)
{
    const int shard_index = plan.weight_shard.shard_index;
    const int total_shards = plan.weight_shard.total_shards;

    if (total_shards <= 1)
    {
        config.local_n_heads = model_config.n_heads;
        config.local_n_kv_heads = model_config.n_kv_heads;
        config.head_start = 0;
        config.qkv_column_parallel = false;
        return;
    }

    std::vector<float> weights;
    if (plan.usesLocalTP())
        weights = plan.local_tp_weights;

    config.local_n_heads = placement.headsForDevice(plan.primary_device);
    config.local_n_kv_heads = placement.kvHeadsForDevice(plan.primary_device);
    config.head_start = computeHeadStart(model_config.n_heads, shard_index, total_shards, weights);
    config.qkv_column_parallel = true;
}

void RankPlanGraphConfigProjector::configureFFNTP(
    GraphConfig &config,
    const RankExecutionPlan &plan,
    const ModelConfig &model_config)
{
    const int total_shards = plan.weight_shard.total_shards;
    if (total_shards <= 1)
    {
        config.d_ff_local = model_config.intermediate_size;
        config.ffn_column_parallel = false;
        return;
    }

    if (plan.usesLocalTP() && !plan.local_tp_weights.empty())
    {
        const float my_weight = plan.local_tp_weights[plan.weight_shard.shard_index];
        config.d_ff_local = static_cast<int>(std::round(model_config.intermediate_size * my_weight));
    }
    else
    {
        config.d_ff_local = model_config.intermediate_size / total_shards;
    }

    constexpr int FFN_ALIGNMENT = 128;
    config.d_ff_local = ((config.d_ff_local + FFN_ALIGNMENT - 1) / FFN_ALIGNMENT) * FFN_ALIGNMENT;
    config.ffn_column_parallel = true;
}

void RankPlanGraphConfigProjector::configureLMHeadTP(
    GraphConfig &config,
    const RankExecutionPlan &plan,
    const ModelConfig &model_config)
{
    const int total_shards = plan.weight_shard.total_shards;
    if (total_shards <= 1)
    {
        config.vocab_local = model_config.vocab_size;
        config.lm_head_column_parallel = false;
        return;
    }

    if (plan.usesLocalTP() && !plan.local_tp_weights.empty())
    {
        const float my_weight = plan.local_tp_weights[plan.weight_shard.shard_index];
        config.vocab_local = static_cast<int>(std::round(model_config.vocab_size * my_weight));
    }
    else
    {
        config.vocab_local = model_config.vocab_size / total_shards;
    }
    config.lm_head_column_parallel = true;
}

int RankPlanGraphConfigProjector::computeHeadStart(
    int total_heads,
    int shard_index,
    int total_shards,
    const std::vector<float> &weights)
{
    if (total_shards <= 1 || shard_index == 0)
        return 0;

    if (!weights.empty() && static_cast<int>(weights.size()) >= total_shards)
    {
        int start = 0;
        for (int i = 0; i < shard_index; ++i)
            start += computeLocalHeads(total_heads, i, total_shards, weights);
        return start;
    }

    const int heads_per_shard = total_heads / total_shards;
    return shard_index * heads_per_shard;
}

int RankPlanGraphConfigProjector::computeLocalHeads(
    int total_heads,
    int shard_index,
    int total_shards,
    const std::vector<float> &weights)
{
    if (total_shards <= 1)
        return total_heads;

    if (!weights.empty() && static_cast<int>(weights.size()) >= total_shards)
    {
        const float total_weight = std::accumulate(weights.begin(), weights.begin() + total_shards, 0.0f);
        if (shard_index == total_shards - 1)
        {
            int used = 0;
            for (int i = 0; i < total_shards - 1; ++i)
                used += static_cast<int>(std::round(total_heads * weights[i] / total_weight));
            return total_heads - used;
        }
        return static_cast<int>(std::round(total_heads * weights[shard_index] / total_weight));
    }

    if (shard_index == total_shards - 1)
    {
        const int used = (total_heads / total_shards) * (total_shards - 1);
        return total_heads - used;
    }
    return total_heads / total_shards;
}

} // namespace llaminar2
