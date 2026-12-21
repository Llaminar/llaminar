/**
 * @file QwenStandardGraphConfigBuilder.cpp
 * @brief Implementation of QwenStandardGraphConfigBuilder over model-neutral RankPlanGraphConfigProjector.
 */
#include "QwenStandardGraphConfigBuilder.h"
#include "../GraphTypes.h"
#include "../common/RankPlanGraphConfigProjector.h"
#include "../../utils/Logger.h"

#include <memory>
#include <string>

namespace llaminar2
{
    std::unique_ptr<IGraphConfigBuilder> createQwenStandardGraphConfigBuilder()
    {
        return std::make_unique<QwenStandardGraphConfigBuilder>();
    }

    GraphConfigBuildResult QwenStandardGraphConfigBuilder::buildConfig(
        const RankExecutionPlan &plan,
        const ModelConfig &model_config,
        IWeightManager & /*weight_manager*/)
    {
        return RankPlanGraphConfigProjector::buildConfig(plan, model_config);
    }

    bool QwenStandardGraphConfigBuilder::buildGraphConfig(
        const RankExecutionPlan &plan,
        const ModelConfig &model_config,
        IWeightManager & /*weight_manager*/,
        GraphConfig &config)
    {
        return RankPlanGraphConfigProjector::buildGraphConfig(plan, model_config, config);
    }

    bool QwenStandardGraphConfigBuilder::populateFromModelContext(
        IModelContext &ctx,
        GraphConfig &config)
    {
        if (!RankPlanGraphConfigProjector::populateStandardFromModelContext(ctx, config))
            return false;

        // Qwen activation magnitudes (RoPE frequencies, QK-norm) require wide K/V
        // headroom for Q16_1 KV cache quantization.
        config.kv_cache_scale_k = 1024.0f;
        config.kv_cache_scale_v = 256.0f;
        return true;
    }

    ModelWeights QwenStandardGraphConfigBuilder::buildWeights(WeightAccessor get_weight)
    {
        ModelWeights weights;

        auto embedding = get_weight("token_embd.weight");
        auto final_norm = get_weight("output_norm.weight");
        auto lm_head = get_weight("output.weight");

        if (!lm_head && embedding)
        {
            LOG_DEBUG("[QwenStandardGraphConfigBuilder] output.weight not found, using tied embeddings");
            lm_head = embedding;
        }

        weights.embedding_table = embedding.get();
        weights.final_norm = final_norm.get();
        weights.lm_head = lm_head.get();

        weights.get_layer_weights = [get_weight](int layer_idx) -> LayerWeights
        {
            LayerWeights layer;
            const std::string prefix = "blk." + std::to_string(layer_idx) + ".";

            layer.wq = get_weight(prefix + "attn_q.weight").get();
            layer.wk = get_weight(prefix + "attn_k.weight").get();
            layer.wv = get_weight(prefix + "attn_v.weight").get();
            layer.wo = get_weight(prefix + "attn_output.weight").get();
            layer.attn_norm = get_weight(prefix + "attn_norm.weight").get();

            auto q_bias = get_weight(prefix + "attn_q.bias");
            auto k_bias = get_weight(prefix + "attn_k.bias");
            auto v_bias = get_weight(prefix + "attn_v.bias");
            layer.q_bias = q_bias ? q_bias.get() : nullptr;
            layer.k_bias = k_bias ? k_bias.get() : nullptr;
            layer.v_bias = v_bias ? v_bias.get() : nullptr;

            auto q_norm = get_weight(prefix + "attn_q_norm.weight");
            auto k_norm = get_weight(prefix + "attn_k_norm.weight");
            layer.q_norm = q_norm ? q_norm.get() : nullptr;
            layer.k_norm = k_norm ? k_norm.get() : nullptr;

            layer.gate_proj = get_weight(prefix + "ffn_gate.weight").get();
            layer.up_proj = get_weight(prefix + "ffn_up.weight").get();
            layer.down_proj = get_weight(prefix + "ffn_down.weight").get();
            layer.ffn_norm = get_weight(prefix + "ffn_norm.weight").get();

            return layer;
        };

        return weights;
    }

} // namespace llaminar2
