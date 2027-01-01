/**
 * @file DeepSeekV41Schema.h
 * @brief Declarative DeepSeek-V4.1 weight inventory, placement and core activation roots.
 *
 * Several cards cut the query, the sinks and the grouped output by whole output groups, and the shared expert by its inner values. Every
 * mixer, compressor, indexer and Engram operand is replicated, so that all cards keep the same state and choose the same shortlists.
 * Model-owned arena roots come from DeepSeekV41BufferLayout.
 */
#pragma once

#include "../../execution/local_execution/graph/GraphSchema.h"
#include "../common/ModelSchemaServices.h"

#include <string>
#include <vector>

namespace llaminar2
{
/** @brief Source-independent schema policy; tensor geometry belongs to DeepSeekV41Config. */
class DeepSeekV41SchemaFactory final : public ISchemaFactory
{
public:
    std::string architectureName() const override { return "deepseek41"; }

    /** @brief The last mixer already published the head's read weights, so only the norm feeds the vocabulary head. */
    std::vector<const char *> terminalInputWeightNames() const override { return {"output_norm.weight"}; }

    /** @brief V4.1 spells its DSML block "<｜DSML｜ calls>"; no parser for it exists yet. */
    ToolCallFormat getToolCallFormat() const override { return ToolCallFormat::NONE; }

    GraphSchema createSchema() const override
    {
        GraphSchema schema;
        schema.name = architectureName();
        schema.version = "1.0";
        schema.required_params = {"n_layers", "d_model", "n_heads", "n_kv_heads", "head_dim",
                                  "d_ff", "vocab_size", "rms_norm_eps", "rope_theta"};
        model_schema::appendStandardEmbeddingAndLMHeadSpecs(schema);
        model_schema::appendCoreModelBuffers(schema);
        model_schema::appendCoreTerminalLayerBuffers(schema);
        schema.layer_buffers.push_back({"attn_proj", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0,
                                        "Output of a sublayer before its stream write"});
        model_schema::appendSharedMoELayerBuffers(schema);
        return schema;
    }

    WeightShardingConfig getWeightShardingConfig() const override
    {
        using Mode = WeightShardingMode;
        WeightShardingConfig config;
        config.default_mode = Mode::Replicate;
        model_schema::appendVocabParallelExactSharding(config);
        using Dim = WeightDimensionType;
        using Match = WeightShardingPattern::Match;
        config.patterns = {
            {"attn_q_b.weight", Mode::ColumnParallel, Dim::DeepSeekV4QueryRows, "Queries of whole output groups", Match::ExactLayerOperand},
            {"attn_sinks.weight", Mode::ColumnParallel, Dim::DeepSeekV4SinkElements, "Sinks of their heads", Match::ExactLayerOperand},
            {"attn_output_a.weight", Mode::ColumnParallel, Dim::DeepSeekV4GroupedRows, "Whole output groups", Match::ExactLayerOperand},
            {"attn_output_b.weight", Mode::InputParallel, Dim::DeepSeekV4OutputColumns, "Inputs from these groups", Match::ExactLayerOperand},
        };
        for (const char *prefix : {"hc_", "attn_q_a", "attn_kv", "attn_compressor", "attn_norm", "indexer", "engram_", "exp_probs_b"})
            config.patterns.emplace_back(prefix, Mode::Replicate, Dim::None, "DeepSeek-V4.1 operand that every card needs whole");
        model_schema::appendSharedMoEWeightShardingPatterns(config, /*include_shared_expert_gate=*/false);
        return config;
    }

    /** @brief Roles that depend on the layer kind, and expert stacks that a storage owner may hold elsewhere. */
    bool isWeightOptional(const std::string &name) const override
    {
        for (const char *role : {"attn_compressor", "indexer.", "engram_", "exp_probs_b_vl", "_exps.weight"})
            if (name.find(role) != std::string::npos) return true;
        return false;
    }

    std::vector<std::string> layerWeightSuffixes() const override
    {
        std::vector<std::string> names{
            "attn_norm.weight", "ffn_norm.weight",
            "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
            "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight",
            "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight",
            "attn_kv.weight", "attn_kv_a_norm.weight", "attn_sinks.weight",
            "attn_output_a.weight", "attn_output_b.weight",
            "attn_compressor_kv.weight", "attn_compressor_gate.weight", "attn_compressor_norm.weight",
            "indexer.attn_k.weight", "indexer.k_norm.weight", "indexer.attn_q_b.weight", "indexer.proj.weight",
            "engram_kv.weight", "engram_gate.weight",
            "exp_probs_b.bias", "exp_probs_b_vl.bias"};
        model_schema::appendSharedMoELayerWeightSuffixes(names, /*include_shared_expert_gate=*/false);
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
