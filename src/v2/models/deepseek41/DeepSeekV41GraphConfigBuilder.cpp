/**
 * @file DeepSeekV41GraphConfigBuilder.cpp
 * @brief Populate GraphConfig and weight views from an authenticated deepseek41 GGUF.
 */
#include "DeepSeekV41GraphConfigBuilder.h"

#include "../GraphTypes.h"
#include "../ModelCapabilities.h"
#include "../common/RankPlanGraphConfigProjector.h"
#include "../../interfaces/IModelContext.h"
#include "../../loaders/IModelLoader.h"
#include "../../loaders/ModelLoader.h"
#include "../../kernels/deepseek41/DeepSeekV41Grids.h"
#include "DeepSeekV41Config.h"

#include <stdexcept>

namespace llaminar2
{
namespace
{
/** @brief Name the first tensor that no GPU grid can read, before any weight is loaded. */
void admitGridFormats(const GGUFModel &model, const DeepSeekV41Config &config)
{
    const auto type = [&](const std::string &name) { return ggufToTensorType(model.findTensor(name)->type); };
    for (int layer = 0; layer < config.layers; ++layer)
    {
        const auto prefix = "blk." + std::to_string(layer) + ".";
        for (const char *role : {"ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"}) deepseek41::admitExpertFormat(prefix + role + ".weight", type(prefix + role + ".weight"));
        for (const char *role : {"attn_q_a", "attn_q_b", "attn_kv", "attn_output_b", "attn_compressor_kv", "attn_compressor_gate", "indexer.attn_k", "indexer.attn_q_b",
                                 "indexer.proj", "engram_kv", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"})
            if (const auto name = prefix + role + ".weight"; model.findTensor(name)) (void)deepseek41::admitDenseFormat(name, type(name));
        // The router is read as published, for which only floating rows exist.
        if (const auto name = prefix + "ffn_gate_inp.weight"; type(name) != TensorType::FP32 && type(name) != TensorType::BF16)
            throw std::invalid_argument("DeepSeek-V4.1 GPU grid: " + name + " is " + tensorTypeName(type(name)) + "; the router needs FP32 or BF16");
    }
    (void)deepseek41::admitTableFormat("per_layer_token_embd.weight", type("per_layer_token_embd.weight"));
}
} // namespace

GraphConfigBuildResult DeepSeekV41GraphConfigBuilder::buildConfig(const RankExecutionPlan &plan, const ModelConfig &model_config,
                                                                 IWeightManager & /*weight_manager*/)
{
    return RankPlanGraphConfigProjector::buildConfig(plan, model_config);
}

bool DeepSeekV41GraphConfigBuilder::buildGraphConfig(const RankExecutionPlan &plan, const ModelConfig &model_config,
                                                    IWeightManager & /*weight_manager*/, GraphConfig &config)
{
    return RankPlanGraphConfigProjector::buildGraphConfig(plan, model_config, config);
}

bool DeepSeekV41GraphConfigBuilder::populateFromModelContext(IModelContext &ctx, GraphConfig &config)
{
    const auto loader = ctx.loader();
    if (!loader || !loader->ggufDirectory()) throw std::invalid_argument("DeepSeek-V4.1 requires an exact GGUF directory");
    config.n_layers = ctx.blockCount();
    populateFromDirectory(*loader->ggufDirectory(), config);
    return true;
}

void DeepSeekV41GraphConfigBuilder::admitTensorFormats(IModelContext &ctx, DeviceId device) const
{
    if (!device.is_gpu()) return;
    const auto &directory = *ctx.loader()->ggufDirectory();
    admitGridFormats(directory, DeepSeekV41Config(directory));
}

ExpertSwiGLUActivationPolicy DeepSeekV41GraphConfigBuilder::routedExpertSwiGLU(const GGUFModel &model, int layer) const
{
    return DeepSeekV41Config(model).layer(layer).routedSwiGLU;
}

std::vector<int> DeepSeekV41GraphConfigBuilder::automaticExpertFillShares(const GGUFModel &model, std::span<const int> layers) const
{
    const int last_source = DeepSeekV41Config(model).lastKVSource();
    std::vector<int> shares;
    for (const int layer : layers) shares.push_back(layer < last_source ? 2 : 1);
    return shares;
}

void DeepSeekV41GraphConfigBuilder::populateFromDirectory(const GGUFModel &model, GraphConfig &config)
{
    auto exact = std::make_shared<const DeepSeekV41Config>(model);
    const auto caps = modelCapabilitiesOf(model.architecture);
    // A shortlist and the KV behind it cross layers, so a partial layer range has no meaning without a transport for them.
    if (config.pp_layer_offset != 0) throw std::invalid_argument(std::string(caps.pipeline_parallel_message));
    config.n_layers = config.total_n_layers = exact->layers;
    config.d_model = exact->hidden;
    config.n_heads = exact->heads;
    config.n_kv_heads = 1;
    config.head_dim = exact->headDim;
    config.d_ff = exact->expertIntermediate;
    config.vocab_size = exact->vocab;
    config.rms_norm_eps = exact->normEps;
    config.rope_theta = exact->layer(0).rope.base;
    config.partial_rotary_factor = static_cast<float>(exact->ropeDim) / static_cast<float>(exact->headDim);
    const auto layers = static_cast<std::size_t>(exact->layers);
    config.layer_types.assign(layers, "full_attention");
    config.layer_head_dim.assign(layers, exact->headDim);
    config.attention_state_owner = caps.attention_state;
    // Stored attention state is rounded coarsely; see GraphConfig::row_exact_arithmetic.
    config.row_exact_arithmetic = true;
    config.moe.num_experts = exact->experts;
    config.moe.top_k = exact->expertsUsed;
    config.moe.intermediate_size = exact->expertIntermediate;
    config.moe.shared_intermediate_size = exact->expertIntermediate;
    config.moe.has_shared_expert = true;
    config.moe.norm_topk_prob = true;
    config.moe.shared_expert_gate = false;
    config.moe.decode_histogram_token_boundary_layer = exact->layers - 1;
    config.deepseek_v41 = std::move(exact);
}

ModelWeights DeepSeekV41GraphConfigBuilder::buildWeights(WeightAccessor get_weight)
{
    ModelWeights weights;
    weights.embedding_table = get_weight("token_embd.weight").get();
    weights.final_norm = get_weight("output_norm.weight").get();
    weights.lm_head = get_weight("output.weight").get();
    if (!weights.embedding_table || !weights.final_norm || !weights.lm_head)
        throw std::invalid_argument("DeepSeek-V4.1 requires token embedding, output norm and vocabulary head");
    weights.get_layer_weights = [get_weight](int index) {
        const std::string prefix = "blk." + std::to_string(index) + ".";
        const auto get = [&](const std::string &name) { return get_weight(prefix + name).get(); };
        LayerWeights layer;
        layer.attn_norm = get("attn_norm.weight");
        layer.ffn_norm = get("ffn_norm.weight");
        layer.moe_gate = get("ffn_gate_inp.weight");
        layer.moe_gate_exps = get("ffn_gate_exps.weight");
        layer.moe_up_exps = get("ffn_up_exps.weight");
        layer.moe_down_exps = get("ffn_down_exps.weight");
        layer.shared_expert_gate = get("ffn_gate_shexp.weight");
        layer.shared_expert_up = get("ffn_up_shexp.weight");
        layer.shared_expert_down = get("ffn_down_shexp.weight");
        layer.deepseek_v41 = loadDeepSeekV41LayerWeights(get);
        return layer;
    };
    return weights;
}
} // namespace llaminar2
