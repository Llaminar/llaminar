/**
 * @file DeepSeekV4Schema.h
 * @brief Declarative DeepSeek-V4 placement and native-weight contracts.
 *
 * Implements ISchemaFactory directly over model-neutral schema services
 * (standalone schema factory without cross-model inheritance). Routed/shared experts and
 * the router compose the shared neutral MoE schema roles; a dense participant
 * owns only its whole output groups and their query heads, while latent,
 * compressor, indexer, and hyper-connection operands are replicated.
 */
#pragma once

#include "../../execution/local_execution/graph/GraphSchema.h"
#include "../common/ModelSchemaServices.h"

#include <string>
#include <vector>

namespace llaminar2
{
/** @brief Source-independent schema policy; tensor geometry belongs to DeepSeekV4Config. */
class DeepSeekV4SchemaFactory final : public ISchemaFactory
{
public:
    std::string architectureName() const override { return "deepseek4"; }

    /** @brief The Sinkhorn terminal mixer and the ordinary output norm feed the vocabulary head. */
    std::vector<const char *> terminalInputWeightNames() const override
    {
        return {"output_hc_fn.weight", "output_hc_base.weight", "output_hc_scale.weight", "output_norm.weight"};
    }

    /** @brief DeepSeek-V4 emits DSML tool-call blocks. */
    ToolCallFormat getToolCallFormat() const override { return ToolCallFormat::DEEPSEEK_V4_DSML; }

    /**
     * @brief Budget close for the Llaminar thinking-budget extension.
     * @details DeepSeek-V4 answers immediately after "</think>", so the forced close ends with the bare delimiter.
     */
    std::string getStopThinkingPrompt() const override
    {
        return "\n\nConsidering the limited time by the user, I have to give the solution based on the "
               "thinking directly now.</think>";
    }

    GraphSchema createSchema() const override
    {
        GraphSchema schema;
        schema.name = architectureName();
        schema.version = "1.0";
        schema.required_params = {
            "n_layers", "d_model", "n_heads", "n_kv_heads",
            "head_dim", "d_ff", "vocab_size",
            "rms_norm_eps", "rope_theta"};

        model_schema::appendStandardEmbeddingAndLMHeadSpecs(schema);
        model_schema::appendCoreModelBuffers(schema);

        // Core layer buffers consumed by DeepSeek-V4 attention, residual trunk,
        // and terminal head selection (no GDN, no gated FA, no MTP sidecar roots).
        schema.layer_buffers = {
            {"normalized", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0,
             "RMSNorm / HC read output consumed by projections"},
            {"residual", {"seq_len", "d_model"}, "fp32", BufferSemantic::InOut, "", 0,
             "Residual trunk buffer (widened to dsv4_trunk by applyDeepSeekV4BufferLayout)"},
            {"Q", {"seq_len", "local_qkv_dim"}, "fp32", BufferSemantic::Scratch, "attn_scratch", 10,
             "Core query slot (retained on non-CUDA; dropped on CUDA in favor of dsv4_q)"},
            {"K", {"seq_len", "local_kv_dim"}, "fp32", BufferSemantic::Scratch, "attn_scratch", 5,
             "Raw KV projection scratch"},
            {"V", {"seq_len", "local_kv_dim"}, "fp32", BufferSemantic::Scratch, "attn_scratch", 5,
             "Core V slot"},
            {"attn_output", {"seq_len", "local_qkv_dim"}, "fp32", BufferSemantic::Scratch, "attn_scratch", 10,
             "Core attention output slot (retained on non-CUDA; dropped on CUDA in favor of dsv4_attn)"},
            {"attn_proj", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0,
             "Wo / FFN output projection fed to HC write"},
            {"gate", {"seq_len", "local_d_ff"}, "fp32", BufferSemantic::Scratch, "ffn_scratch", 10,
             "Core FFN gate scratch"},
            {"up", {"seq_len", "local_d_ff"}, "fp32", BufferSemantic::Scratch, "ffn_scratch", 10,
             "Core FFN up scratch"},
            {"ffn_output", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0,
             "Core FFN down output"},
            {"workspace_scores", {"batch_size * local_n_heads * seq_len", "seq_len"}, "fp32", BufferSemantic::Scratch,
             "attn_workspace", 10, "Attention scores workspace"},
            {"workspace_context", {"batch_size * local_n_heads * seq_len", "head_dim"}, "fp32", BufferSemantic::Scratch,
             "attn_workspace", 5, "Attention context workspace"},
            {"workspace_mask", {"batch_size * seq_len", "seq_len"}, "fp32", BufferSemantic::Scratch,
             "attn_workspace", 5, "Attention mask workspace"},
            {"lm_head_input_row", {"1", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0,
             "Stable selected hidden row for bucketed prefill LM head"},
            {"lm_head_input_rows", {"terminal_logit_row_capacity", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0,
             "Compact ordinary or verifier hidden rows for row-indexed LM head"},
        };

        model_schema::appendSharedMoELayerBuffers(schema);
        return schema;
    }

    /** @return Whole-group attention ownership; an indexer's qualified q_b is never a target q_b. */
    WeightShardingConfig getWeightShardingConfig() const override
    {
        using Mode = WeightShardingMode;
        using Dim = WeightDimensionType;
        using Match = WeightShardingPattern::Match;

        WeightShardingConfig config;
        config.default_mode = Mode::Replicate;
        model_schema::appendVocabParallelExactSharding(config);

        config.patterns = {
            {"attn_q_b.weight", Mode::ColumnParallel, Dim::DeepSeekV4QueryRows, "Query output rows", Match::ExactLayerOperand},
            {"attn_sinks.weight", Mode::ColumnParallel, Dim::DeepSeekV4SinkElements, "Per-head FP32 sinks", Match::ExactLayerOperand},
            {"attn_output_a.weight", Mode::ColumnParallel, Dim::DeepSeekV4GroupedRows, "Whole wo_a output groups", Match::ExactLayerOperand},
            {"attn_output_b.weight", Mode::InputParallel, Dim::DeepSeekV4OutputColumns, "wo_b local input groups", Match::ExactLayerOperand},
        };
        for (const char *prefix : {"hc_", "attn_q_a", "attn_kv", "attn_compressor", "indexer", "exp_probs_b", "ffn_gate_tid2eid"})
        {
            config.patterns.emplace_back(prefix, Mode::Replicate, Dim::None,
                                         "DeepSeek-V4 operands are replicated per participant");
        }
        model_schema::appendSharedMoEWeightShardingPatterns(config, /*include_shared_expert_gate=*/true);
        return config;
    }

    /** @brief Ratio- and hash-dependent roles are optional in the generic inventory; DeepSeekV4Config
     *         authenticates exact presence per layer. */
    bool isWeightOptional(const std::string &name) const override
    {
        for (const char *role : {
                 "attn_compressor", "indexer", "exp_probs_b", "ffn_gate_tid2eid",
                 "ffn_gate_inp_shexp", "attn_q.", "attn_k.", "attn_v.", "attn_output.weight",
                 "post_attention_norm", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
                 "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps", "ffn_gate_inp",
                 "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"})
        {
            if (name.find(role) != std::string::npos)
                return true;
        }
        return false;
    }

    std::vector<std::string> layerWeightSuffixes() const override
    {
        std::vector<std::string> names = {
            "attn_norm.weight", "ffn_norm.weight",
            "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
            "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight",
            "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight",
            "attn_kv.weight", "attn_kv_a_norm.weight",
            "attn_output_a.weight", "attn_output_b.weight", "attn_sinks.weight",
            "attn_compressor_kv.weight", "attn_compressor_gate.weight",
            "attn_compressor_ape.weight", "attn_compressor_norm.weight",
            "indexer_compressor_kv.weight", "indexer_compressor_gate.weight",
            "indexer_compressor_ape.weight", "indexer_compressor_norm.weight",
            "indexer.attn_q_b.weight", "indexer.proj.weight",
            "exp_probs_b.bias", "exp_probs_b_vl.bias", "ffn_gate_tid2eid.weight",
        };
        model_schema::appendSharedMoELayerWeightSuffixes(names, /*include_shared_expert_gate=*/true);
        return names;
    }

    StageShardingConfig getStageShardingConfig() const override
    {
        auto config = model_schema::standardCoreStageShardingConfig();
        model_schema::appendSharedMoEStageShardingConfig(config);
        return config;
    }
};
} // namespace llaminar2
