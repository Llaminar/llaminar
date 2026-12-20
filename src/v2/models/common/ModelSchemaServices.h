/**
 * @file ModelSchemaServices.h
 * @brief Model-neutral declarative schema, MoE buffer, weight-sharding, and snapshot-sharding helpers.
 *
 * Extracted once so model-owned ISchemaFactory implementations (Qwen3.5 MoE,
 * DeepSeek-V4, NemoChonk, and future architectures) compose shared MoE and
 * core-pipeline roles directly without inheriting a dense Qwen schema factory.
 */
#pragma once

#include "../../execution/local_execution/graph/GraphSchema.h"

#include <string>
#include <vector>

namespace llaminar2::model_schema
{
/** @brief Populate canonical model-level buffers (hidden, logits, logits_local). */
inline void appendCoreModelBuffers(GraphSchema &schema)
{
    schema.model_buffers.push_back(
        {"hidden", {"seq_len", "d_model"}, "fp32", BufferSemantic::InOut, "", 0,
         "Main hidden state, accumulates residuals"});
    schema.model_buffers.push_back(
        {"logits", {"1", "vocab_size"}, "fp32", BufferSemantic::Output, "", 0,
         "Final logits for sampling"});
    schema.model_buffers.push_back(
        {"logits_local", {"1", "local_vocab"}, "fp32", BufferSemantic::Scratch, "", 0,
         "Local logits shard (TP only)"});
}

/** @brief Populate canonical terminal-head and norm layer buffers (normalized, lm_head_input_row(s)). */
inline void appendCoreTerminalLayerBuffers(GraphSchema &schema)
{
    schema.layer_buffers.push_back(
        {"normalized", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0,
         "RMSNorm output, consumed by projections"});
    schema.layer_buffers.push_back(
        {"lm_head_input_row", {"1", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0,
         "Stable selected hidden row for bucketed prefill LM head"});
    schema.layer_buffers.push_back(
        {"lm_head_input_rows", {"terminal_logit_row_capacity", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0,
         "Compact ordinary or verifier hidden rows for row-indexed LM head"});
}

/** @brief Populate canonical embedding and LM-head declarative stage specs. */
inline void appendStandardEmbeddingAndLMHeadSpecs(GraphSchema &schema)
{
    schema.embedding = StageSpec{
        .name = "embedding",
        .type = StageType::Embedding,
        .inputs = {
            {"token_ids", BufferSemantic::Input},
            {"weights.embedding_table", BufferSemantic::Input}},
        .outputs = {{"hidden", BufferSemantic::Output}},
        .tp_mode = TPMode::RowParallel,
        .is_optional = true,
        .exec_policy_key = "exec_embedding"};

    schema.lm_head_stages = {
        StageSpec{
            .name = "final_norm",
            .type = StageType::RMSNorm,
            .inputs = {
                {"hidden", BufferSemantic::InOut},
                {"weights.final_norm", BufferSemantic::Input}},
            .outputs = {{"hidden", BufferSemantic::InOut}},
            .is_optional = true,
            .exec_policy_key = "exec_rmsnorm"},
        StageSpec{
            .name = "lm_head",
            .type = StageType::LMHead,
            .inputs = {
                {"hidden", BufferSemantic::Input},
                {"weights.lm_head", BufferSemantic::Input}},
            .outputs = {{"logits", BufferSemantic::Output}},
            .dependencies = {"final_norm"},
            .tp_mode = TPMode::ColumnParallel,
            .is_optional = true,
            .exec_policy_key = "exec_lm_head"}};
}

/** @brief Append canonical vocab-parallel exact sharding rules for token_embd.weight and output.weight. */
inline void appendVocabParallelExactSharding(WeightShardingConfig &config)
{
    config.exact_matches["output.weight"] = WeightShardingMode::ColumnParallel;
    config.exact_dimension_matches["output.weight"] = WeightDimensionType::Vocab;
    config.exact_matches["token_embd.weight"] = WeightShardingMode::ColumnParallel;
    config.exact_dimension_matches["token_embd.weight"] = WeightDimensionType::Vocab;
}

/** @brief Append the 7 canonical shared MoE layer activation buffers. */
inline void appendSharedMoELayerBuffers(GraphSchema &schema)
{
    schema.layer_buffers.push_back(
        {"moe_expert_indices", {"moe_activation_rows", "moe_top_k"}, "fp32", BufferSemantic::Scratch,
         "moe_scratch", 10, "MoE top-k expert indices per token (as float)"});
    schema.layer_buffers.push_back(
        {"moe_expert_weights", {"moe_activation_rows", "moe_top_k"}, "fp32", BufferSemantic::Scratch,
         "moe_scratch", 9, "MoE top-k routing weights per token"});
    schema.layer_buffers.push_back(
        {"moe_combined_output", {"moe_activation_rows", "d_model"}, "fp32", BufferSemantic::Scratch,
         "moe_output_scratch", 10, "Combined routed expert FFN output"});
    schema.layer_buffers.push_back(
        {"moe_canonical_route_contributions", {"moe_activation_rows", "moe_canonical_publication_slots", "d_model"},
         "fp32", BufferSemantic::Scratch, "moe_canonical_route_scratch", 10,
         "Canonical route evidence: dense GPU slots/rank banks or packed indexed CPU rows plus a count trailer"});
    schema.layer_buffers.push_back(
        {"moe_shared_expert_output", {"moe_activation_rows", "d_model"}, "fp32", BufferSemantic::Scratch,
         "moe_output_scratch", 5, "Shared expert FFN output"});
    schema.layer_buffers.push_back(
        {"moe_gate_scratch", {"moe_activation_rows", "moe_ffn_intermediate_max"}, "fp32", BufferSemantic::Scratch,
         "moe_gemm_scratch", 10, "Routed/shared expert gate projection scratch"});
    schema.layer_buffers.push_back(
        {"moe_up_scratch", {"moe_activation_rows", "moe_ffn_intermediate_max"}, "fp32", BufferSemantic::Scratch,
         "moe_gemm_scratch", 5, "Routed/shared expert up projection scratch"});
}

/** @brief Append canonical SwiGLU MoE routed + router + shared-expert sharding patterns. */
inline void appendSharedMoEWeightShardingPatterns(
    WeightShardingConfig &config,
    bool include_shared_expert_gate = true)
{
    config.patterns.push_back(
        {"ffn_gate_exps.weight", WeightShardingMode::ExpertIdApportioned, WeightDimensionType::FFNHidden,
         "MoE expert gate weights - expert-id parallel"});
    config.patterns.push_back(
        {"ffn_up_exps.weight", WeightShardingMode::ExpertIdApportioned, WeightDimensionType::FFNHidden,
         "MoE expert up weights - expert-id parallel"});
    config.patterns.push_back(
        {"ffn_down_exps.weight", WeightShardingMode::ExpertIdApportioned, WeightDimensionType::FFNHidden,
         "MoE expert down weights - expert-id parallel"});
    config.patterns.push_back(
        {"ffn_gate_inp.weight", WeightShardingMode::Replicate, WeightDimensionType::FFNHidden,
         "MoE router weights - replicated"});
    if (include_shared_expert_gate)
    {
        config.patterns.push_back(
            {"ffn_gate_inp_shexp.weight", WeightShardingMode::Replicate, WeightDimensionType::FFNHidden,
             "MoE shared expert gate - replicated"});
    }
    config.patterns.push_back(
        {"ffn_gate_shexp.weight", WeightShardingMode::ColumnParallel, WeightDimensionType::FFNHidden,
         "Shared expert gate - column parallel"});
    config.patterns.push_back(
        {"ffn_up_shexp.weight", WeightShardingMode::ColumnParallel, WeightDimensionType::FFNHidden,
         "Shared expert up - column parallel"});
    config.patterns.push_back(
        {"ffn_down_shexp.weight", WeightShardingMode::InputParallel, WeightDimensionType::FFNHidden,
         "Shared expert down - input parallel"});
}

/** @brief Append canonical SwiGLU MoE layer weight suffixes. */
inline void appendSharedMoELayerWeightSuffixes(
    std::vector<std::string> &suffixes,
    bool include_shared_expert_gate = true)
{
    suffixes.push_back("ffn_gate_exps.weight");
    suffixes.push_back("ffn_up_exps.weight");
    suffixes.push_back("ffn_down_exps.weight");
    suffixes.push_back("ffn_gate_inp.weight");
    if (include_shared_expert_gate)
        suffixes.push_back("ffn_gate_inp_shexp.weight");
    suffixes.push_back("ffn_gate_shexp.weight");
    suffixes.push_back("ffn_up_shexp.weight");
    suffixes.push_back("ffn_down_shexp.weight");
}

/** @brief Return canonical stage-sharding entries for core transformer boundaries. */
inline StageShardingConfig standardCoreStageShardingConfig()
{
    return {
        {"EMBEDDING", SnapshotShardingMode::ROW_PARALLEL},
        {"EMBEDDING_ALLREDUCED", SnapshotShardingMode::REPLICATED},
        {"Q_PROJECTION", SnapshotShardingMode::COLUMN_PARALLEL},
        {"K_PROJECTION", SnapshotShardingMode::COLUMN_PARALLEL},
        {"V_PROJECTION", SnapshotShardingMode::COLUMN_PARALLEL},
        {"QKV_PROJECTION", SnapshotShardingMode::COLUMN_PARALLEL},
        {"Q_NORM", SnapshotShardingMode::COLUMN_PARALLEL},
        {"K_NORM", SnapshotShardingMode::COLUMN_PARALLEL},
        {"Q_ROPE", SnapshotShardingMode::COLUMN_PARALLEL},
        {"K_ROPE", SnapshotShardingMode::COLUMN_PARALLEL},
        {"KV_APPEND_SOURCE_K", SnapshotShardingMode::COLUMN_PARALLEL},
        {"KV_APPEND_SOURCE_V", SnapshotShardingMode::COLUMN_PARALLEL},
        {"KV_CACHE_K", SnapshotShardingMode::COLUMN_PARALLEL},
        {"KV_CACHE_V", SnapshotShardingMode::COLUMN_PARALLEL},
        {"ATTENTION_EFFECTIVE_K", SnapshotShardingMode::COLUMN_PARALLEL},
        {"ATTENTION_EFFECTIVE_V", SnapshotShardingMode::COLUMN_PARALLEL},
        {"ATTENTION_DEVICE_KV_COUNT_REQUEST_*", SnapshotShardingMode::REPLICATED},
        {"ATTENTION_DEVICE_KV_HEAD_REQUEST_*", SnapshotShardingMode::REPLICATED},
        {"ATTENTION_CONTEXT", SnapshotShardingMode::COLUMN_PARALLEL},
        {"ATTENTION_OUTPUT", SnapshotShardingMode::ROW_PARALLEL},
        {"ATTENTION_OUTPUT_ALLREDUCED", SnapshotShardingMode::REPLICATED},
        {"ATTENTION_NORM", SnapshotShardingMode::REPLICATED},
        {"ATTENTION_NORM_RESIDUAL_OUT", SnapshotShardingMode::REPLICATED},
        {"FFN_NORM", SnapshotShardingMode::REPLICATED},
        {"FFN_NORM_RESIDUAL_OUT", SnapshotShardingMode::REPLICATED},
        {"FINAL_NORM", SnapshotShardingMode::REPLICATED},
        {"FFN_GATE", SnapshotShardingMode::COLUMN_PARALLEL},
        {"FFN_UP", SnapshotShardingMode::COLUMN_PARALLEL},
        {"FFN_GATE_UP", SnapshotShardingMode::COLUMN_PARALLEL},
        {"FUSED_FFN_GATE_UP", SnapshotShardingMode::COLUMN_PARALLEL},
        {"FFN_SWIGLU", SnapshotShardingMode::COLUMN_PARALLEL},
        {"FFN_DOWN", SnapshotShardingMode::ROW_PARALLEL},
        {"FFN_DOWN_ALLREDUCED", SnapshotShardingMode::REPLICATED},
        {"ATTENTION_RESIDUAL", SnapshotShardingMode::REPLICATED},
        {"FFN_RESIDUAL", SnapshotShardingMode::REPLICATED},
        {"LM_HEAD", SnapshotShardingMode::GATHERED},
    };
}

/** @brief Append canonical MoE stage-sharding entries for TP snapshot reassembly. */
inline void appendSharedMoEStageShardingConfig(StageShardingConfig &config)
{
    config["MOE_ROUTER"] = SnapshotShardingMode::REPLICATED;
    config["MOE_ROUTER_OUTPUT"] = SnapshotShardingMode::REPLICATED;
    config["MOE_ROUTING_INDICES"] = SnapshotShardingMode::REPLICATED;
    config["MOE_ROUTING_WEIGHTS"] = SnapshotShardingMode::REPLICATED;
    config["MOE_EXPERT_FFN"] = SnapshotShardingMode::REPLICATED;
    config["MOE_SHARED_EXPERT"] = SnapshotShardingMode::REPLICATED;
    config["MOE_EXPERT_OUTPUT"] = SnapshotShardingMode::ROW_PARALLEL;
    config["MOE_SHARED_EXPERT_OUTPUT"] = SnapshotShardingMode::ROW_PARALLEL;
    config["MOE_SHARED_GATE_OUTPUT"] = SnapshotShardingMode::ROW_PARALLEL;
    config["MOE_COMBINED_OUTPUT"] = SnapshotShardingMode::REPLICATED;
    config["MOE_EXPERT_OUTPUT_ALLREDUCED"] = SnapshotShardingMode::REPLICATED;
    config["MOE_SHARED_EXPERT_OUTPUT_ALLREDUCED"] = SnapshotShardingMode::REPLICATED;
    config["MOE_ROUTE_CONTRIBUTIONS"] = SnapshotShardingMode::ROW_PARALLEL;
    config["MOE_SHARED_RANK_BANK_PUBLISH"] = SnapshotShardingMode::ROW_PARALLEL;
    config["MOE_CANONICAL_PUBLICATION_REDUCE_TO_ROOT"] = SnapshotShardingMode::ROOT_ONLY;
    config["MOE_CANONICAL_ROUTES_GATHER_TO_ROOT"] = SnapshotShardingMode::ROOT_ONLY;
    config["MOE_CANONICAL_ROUTES_REDUCE_TO_ROOT"] = SnapshotShardingMode::ROOT_ONLY;
    config["MOE_DOMAIN_ROUTE_PARTICIPANT_IDS"] = SnapshotShardingMode::ROOT_ONLY;
    config["MOE_RUNTIME_ROUTE_WEIGHTS"] = SnapshotShardingMode::ROOT_ONLY;
    config["MOE_OVERLAY_ROUTE_PARTICIPANTS_BANK0"] = SnapshotShardingMode::ROOT_ONLY;
    config["MOE_OVERLAY_ROUTE_BANK0_EPOCH"] = SnapshotShardingMode::ROOT_ONLY;
    config["MOE_OVERLAY_ROUTE_PARTICIPANTS_BANK1"] = SnapshotShardingMode::ROOT_ONLY;
    config["MOE_OVERLAY_ROUTE_BANK1_EPOCH"] = SnapshotShardingMode::ROOT_ONLY;
    config["MOE_OVERLAY_ROUTE_SELECTED_BANK"] = SnapshotShardingMode::ROOT_ONLY;
    config["MOE_CANONICAL_PUBLICATION_BROADCAST"] = SnapshotShardingMode::REPLICATED;
}

} // namespace llaminar2::model_schema
