/**
 * @file NemoChonkGraphConfigBuilder.cpp
 * @brief Maps authenticated NemoChonk GGUF metadata and normalized weights into GraphConfig & ModelWeights.
 */
#include "NemoChonkGraphConfigBuilder.h"
#include "NemoChonkConfig.h"
#include "NemoChonkGraphExtension.h"
#include "../GraphTypes.h"
#include "../common/RankPlanGraphConfigProjector.h"
#include "../../interfaces/IModelContext.h"
#include "../../loaders/ModelLoader.h"

#include <stdexcept>
#include <string>

namespace llaminar2
{
    GraphConfigBuildResult NemoChonkGraphConfigBuilder::buildConfig(
        const RankExecutionPlan &plan,
        const ModelConfig &model_config,
        IWeightManager & /*weight_manager*/)
    {
        return RankPlanGraphConfigProjector::buildConfig(plan, model_config);
    }

    bool NemoChonkGraphConfigBuilder::buildGraphConfig(
        const RankExecutionPlan &plan,
        const ModelConfig &model_config,
        IWeightManager & /*weight_manager*/,
        GraphConfig &config)
    {
        return RankPlanGraphConfigProjector::buildGraphConfig(plan, model_config, config);
    }

    bool NemoChonkGraphConfigBuilder::populateFromModelContext(IModelContext &ctx, GraphConfig &config)
    {
        const auto loader = ctx.loader();
        if (!loader || !loader->ggufDirectory())
            throw std::invalid_argument("NemoChonk requires an exact GGUF directory");
        config.n_layers = ctx.blockCount();
        populateFromDirectory(*loader->ggufDirectory(), config);
        return true;
    }

    void NemoChonkGraphConfigBuilder::populateFromDirectory(const GGUFModel &model, GraphConfig &config)
    {
        auto exact = std::make_shared<const NemoChonkConfig>(model);
        const int main_layers = static_cast<int>(exact->mainLayers());
        if (config.pp_layer_offset < 0 || config.pp_layer_offset >= main_layers || config.n_layers < 0)
            throw std::invalid_argument("NemoChonk graph has an invalid main-decoder PP interval");
        if (config.n_layers == 0 || (config.pp_layer_offset == 0 && config.n_layers > main_layers))
            config.n_layers = main_layers - config.pp_layer_offset;
        if (config.n_layers > main_layers - config.pp_layer_offset)
            throw std::invalid_argument("NemoChonk PP interval exceeds main decoder layer count");

        config.total_n_layers = main_layers;
        config.d_model = static_cast<int>(exact->activations().compute);
        config.n_heads = static_cast<int>(exact->mqa().query_heads);
        config.n_kv_heads = static_cast<int>(exact->mqa().kv_heads);
        config.head_dim = static_cast<int>(exact->mqa().head_dim);
        config.d_ff = static_cast<int>(exact->moe().dense_intermediate);
        config.vocab_size = static_cast<int>(exact->vocabularySize());
        config.rms_norm_eps = exact->rmsNormEps();
        config.rope_theta = 1000000.0f; // NoPE on MQA layers; nominal positive value for shared validators
        config.partial_rotary_factor = 0.0f;
        config.has_attention_output_gate = false;

        // NemoChonk owns its GDP conv/recurrence state directly inside BufferArena
        // (NemoChonkBufferLayout), not through Qwen3.5's HybridGDNDeviceStateArena.
        config.gdn = {};
        config.layer_types.assign(main_layers, "full_attention");
        config.layer_head_dim.assign(main_layers, config.head_dim);

        config.moe.num_experts = static_cast<int>(exact->moe().expert_count);
        config.moe.top_k = static_cast<int>(exact->moe().top_k);
        config.moe.intermediate_size = static_cast<int>(exact->moe().expert_intermediate);
        config.moe.shared_intermediate_size = static_cast<int>(exact->moe().expert_intermediate);
        config.moe.has_shared_expert = true;
        config.moe.norm_topk_prob = exact->moe().weights_norm;
        config.moe.shared_expert_gate = false;
        config.moe.decode_histogram_token_boundary_layer = config.n_layers - 1;
        config.mtp_verifier_outcome_ownership = MTPVerifierOutcomeOwnershipPolicy::ParticipantLocal;
        config.mtp_request_terminal_hidden_publication = MTPRequestTerminalHiddenPublicationPolicy::GraphCapturedDeviceGeometry;
        config.mtp_shifted_prefill_hidden_publication = MTPShiftedPrefillHiddenPublicationPolicy::GraphIntegratedKVTransaction;

        nemochonk::updateGraphExtension(config, [&](nemochonk::NemoChonkGraphExtension &ext) {
            ext.config = std::move(exact);
        });
    }

    ModelWeights NemoChonkGraphConfigBuilder::buildWeights(WeightAccessor get_weight)
    {
        ModelWeights weights;
        weights.embedding_table = get_weight("token_embd.weight").get();
        weights.final_norm = get_weight("output_norm.weight").get();
        weights.lm_head = get_weight("output.weight").get();
        nemochonk::setHcHeadRead(weights, get_weight("hc_head_read.weight").get());

        weights.get_layer_weights = [get_weight](int layer_idx) -> LayerWeights {
            auto gw = [&get_weight](const std::string &name) -> TensorBase * {
                return get_weight(name).get();
            };
            LayerWeights lw;
            const std::string p = "blk." + std::to_string(layer_idx) + ".";
            NemoChonkLayerWeights nc;

            nc.attn_norm = gw(p + "attn_norm.weight");
            nc.hc_attn.read = gw(p + "hc_attn_read.weight");
            nc.hc_attn.write = gw(p + "hc_attn_write.weight");
            nc.hc_attn.mix = gw(p + "hc_attn_mix.weight");
            nc.hc_ffn.read = gw(p + "hc_ffn_read.weight");
            nc.hc_ffn.write = gw(p + "hc_ffn_write.weight");
            nc.hc_ffn.mix = gw(p + "hc_ffn_mix.weight");

            // GDP weights (present on GDP layers)
            nc.gdp.wq = gw(p + "attn_q.weight");
            nc.gdp.wk[0] = gw(p + "gdp_k0.weight");
            nc.gdp.wk[1] = gw(p + "gdp_k1.weight");
            nc.gdp.wk[2] = gw(p + "gdp_k2.weight");
            nc.gdp.wv[0] = gw(p + "gdp_v0.weight");
            nc.gdp.wv[1] = gw(p + "gdp_v1.weight");
            nc.gdp.wv[2] = gw(p + "gdp_v2.weight");
            nc.gdp.wg = gw(p + "attn_gate.weight");
            nc.gdp.wo = gw(p + "attn_output.weight");
            nc.gdp.ssm_alpha = gw(p + "ssm_alpha.weight");
            nc.gdp.ssm_beta[0] = gw(p + "gdp_beta0.weight");
            nc.gdp.ssm_beta[1] = gw(p + "gdp_beta1.weight");
            nc.gdp.ssm_beta[2] = gw(p + "gdp_beta2.weight");
            nc.gdp.ssm_a = gw(p + "ssm_a.weight");
            nc.gdp.ssm_dt_bias = gw(p + "ssm_dt.bias");
            nc.gdp.ssm_norm = gw(p + "ssm_norm.weight");
            nc.gdp.conv_q = gw(p + "gdp_conv_q.weight");
            nc.gdp.conv_k[0] = gw(p + "gdp_conv_k0.weight");
            nc.gdp.conv_k[1] = gw(p + "gdp_conv_k1.weight");
            nc.gdp.conv_k[2] = gw(p + "gdp_conv_k2.weight");
            nc.gdp.conv_v[0] = gw(p + "gdp_conv_v0.weight");
            nc.gdp.conv_v[1] = gw(p + "gdp_conv_v1.weight");
            nc.gdp.conv_v[2] = gw(p + "gdp_conv_v2.weight");

            // MQA+DSA weights (present on MQA layers)
            nc.mqa.wq = gw(p + "attn_q.weight");
            nc.mqa.wk = gw(p + "attn_k.weight");
            nc.mqa.wv = gw(p + "attn_v.weight");
            nc.mqa.wo = gw(p + "attn_output.weight");
            nc.mqa.idx_q_norm_w = gw(p + "indexer.q_norm.weight");
            nc.mqa.idx_q_norm_b = gw(p + "indexer.q_norm.bias");
            nc.mqa.idx_k_norm_w = gw(p + "indexer.k_norm.weight");
            nc.mqa.idx_k_norm_b = gw(p + "indexer.k_norm.bias");
            nc.mqa.idx_q_b = gw(p + "indexer.attn_q_b.weight");
            nc.mqa.idx_k = gw(p + "indexer.attn_k.weight");
            nc.mqa.idx_proj = gw(p + "indexer.proj.weight");

            // FFN / MoE weights
            nc.ffn.ffn_norm = gw(p + "ffn_norm.weight");
            nc.ffn.ffn_pre_exp_norm = gw(p + "ffn_pre_exp_norm.weight");
            nc.ffn.hc_moe_read = gw(p + "hc_moe_read.weight");
            nc.ffn.dense_up = gw(p + "ffn_up.weight");
            nc.ffn.dense_down = gw(p + "ffn_down.weight");
            nc.ffn.router = gw(p + "ffn_gate_inp.weight");
            nc.ffn.router_bias = gw(p + "exp_probs_b.bias");
            nc.ffn.latent_down = gw(p + "ffn_latent_down.weight");
            nc.ffn.latent_up = gw(p + "ffn_latent_up.weight");
            nc.ffn.routed_norm = gw(p + "ffn_routed_norm.weight");
            nc.ffn.shared_up = gw(p + "ffn_up_shexp.weight");
            nc.ffn.shared_down = gw(p + "ffn_down_shexp.weight");
            nc.ffn.routed_up_exps = gw(p + "ffn_up_exps.weight");
            nc.ffn.routed_down_exps = gw(p + "ffn_down_exps.weight");

            // Populate common aliases for generic validators
            lw.attn_norm = nc.attn_norm;
            lw.ffn_norm = nc.ffn.ffn_norm;
            lw.wq = nc.mqa.wq;
            lw.wk = nc.mqa.wk;
            lw.wv = nc.mqa.wv;
            lw.wo = nc.mqa.wo;
            lw.up_proj = nc.ffn.dense_up;
            lw.down_proj = nc.ffn.dense_down;
            nemochonk::setLayerWeights(lw, std::move(nc));
            return lw;
        };

        return weights;
    }

} // namespace llaminar2
