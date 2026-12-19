/**
 * @file NemoChonkSchema.h
 * @brief Declarative placement, TP sharding, and snapshot contracts for NemoChonk.
 *
 * GDP step-grouped tensors (`attn_k`, `attn_v`, `ssm_beta`, `ssm_conv1d`) are
 * normalized into zero-copy per-step slices (`gdp_k{0,1,2}`, `gdp_v{0,1,2}`,
 * `gdp_beta{0,1,2}`, `gdp_conv_{q,k0..2,v0..2}`) by ModelLoader so every GDP
 * head-sharded weight uses standard ColumnParallel + ProportionalHeads across
 * arbitrary TP degrees dividing 24 (1, 2, 3, 4, 6, 8, 12, 24).
 *
 * MQA has 1 KV head (`attn_k`, `attn_v` are replicated [256, 3072]); Q (`16`
 * heads) and Wo are sharded across TP degrees dividing 16 (1, 2, 4, 8, 16).
 *
 * MoE uses TP-sharded shared expert (`ffn_up_shexp` ColumnParallel,
 * `ffn_down_shexp` InputParallel) and replicated `ffn_latent_down`/`ffn_latent_up`
 * so `[shared_partial (3072) | routed_partial (768)]` reduces in ONE single
 * `PeerPush` AllReduce per MoE layer.
 */
#pragma once

#include "../qwen/Qwen2Schema.h"
#include <string>
#include <vector>

namespace llaminar2
{
    class NemoChonkSchemaFactory final : public Qwen2SchemaFactory
    {
    public:
        std::string architectureName() const override { return "nemochonk"; }

        /** @brief NemoChonk emits Mistral V15 [TOOL_CALLS]<name>[ARGS]<json> blocks. */
        ToolCallFormat getToolCallFormat() const override { return ToolCallFormat::MISTRAL_V15; }

        /** @brief Budget close for the Llaminar thinking-budget extension using Mistral V15 [/THINK]. */
        std::string getStopThinkingPrompt() const override
        {
            return "\nConsidering the limited time by the user, I have to give the solution based on the "
                   "thinking directly now.[/THINK]";
        }

        std::vector<const char *> terminalInputWeightNames() const override
        {
            return {"hc_head_read.weight", "output_norm.weight"};
        }

        GraphSchema createSchema() const override
        {
            auto schema = Qwen2SchemaFactory::createSchema();
            schema.name = architectureName();
            // Shrink unused legacy Qwen2 attention/FFN/workspace layer buffers to compact 1x1
            // metadata descriptors: NemoChonk executes entirely inside persistent megakernels
            // backed by NEMOCHONK_MEGAKERNEL_SCRATCH (reclaims ~48 MiB/GPU on TP=2!).
            for (auto &spec : schema.layer_buffers)
            {
                if (spec.name == "residual" || spec.name == "Q" || spec.name == "K" || spec.name == "V" ||
                    spec.name == "attn_output" || spec.name == "attn_proj" ||
                    spec.name == "Q_rope" || spec.name == "K_rope" || spec.name == "V_dequant" ||
                    spec.name == "gate" || spec.name == "up" || spec.name == "ffn_output" ||
                    spec.name == "workspace_scores" || spec.name == "workspace_context" || spec.name == "workspace_mask")
                {
                    spec.shape = {"1", "1"};
                    spec.alias_group.clear();
                }
            }
            // Declare MTP sidecar activation and logits buffers owned by the arena
            // (resolved via QwenGraphBase::getResolverConfig mtp_* formulas).
            // NemoChonk blk.40 executes inside persistent megakernels using
            // NEMOCHONK_MEGAKERNEL_SCRATCH, so legacy fragmented intermediate roles
            // carry compact 1-col metadata descriptors (zero VRAM bloat).
            const std::vector<BufferSpec> mtp_specs = {
                {"mtp_embedding", {"mtp_kv_prefill_rows", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP draft-token embedding"},
                {"mtp_norm_hidden", {"mtp_kv_prefill_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused norm_hidden slot (fused in MTPInputMix)"},
                {"mtp_norm_embedding", {"mtp_kv_prefill_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused norm_embedding slot (fused in MTPInputMix)"},
                {"mtp_concat", {"mtp_kv_prefill_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused concat slot (fused in MTPInputMix)"},
                {"mtp_projected", {"mtp_kv_prefill_rows", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP projected residual"},
                {"mtp_hidden", {"mtp_target_query_rows", "d_model"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP final hidden"},
                {"mtp_q_raw", {"mtp_kv_prefill_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused q_raw slot (fused in MQADSA)"},
                {"mtp_q_gate", {"mtp_kv_prefill_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused q_gate slot (fused in MQADSA)"},
                {"mtp_q", {"mtp_kv_prefill_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused q slot (fused in MQADSA)"},
                {"mtp_k", {"mtp_kv_prefill_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused k slot (fused in MQADSA)"},
                {"mtp_v", {"mtp_kv_prefill_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused v slot (fused in MQADSA)"},
                {"mtp_attn_output", {"mtp_target_query_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused attn_output slot"},
                {"mtp_attn_proj", {"mtp_target_query_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused attn_proj slot"},
                {"mtp_gate", {"mtp_target_query_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused gate slot"},
                {"mtp_up", {"mtp_target_query_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused up slot"},
                {"mtp_ffn_output", {"mtp_target_query_rows", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MTP unused ffn_output slot"},
                {"mtp_logits", {"mtp_target_query_rows", "mtp_vocab"}, "fp32", BufferSemantic::Scratch, "", 0, "Participant MTP logits"},
                {"mtp_logits_gathered", {"mtp_gather_rows", "mtp_gather_vocab"}, "fp32", BufferSemantic::Scratch, "", 0, "Gathered MTP logits or compact shard argmax"},
                {"moe_expert_indices", {"seq_len", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MoE unused indices metadata slot (fused in FFNMoE megakernel)"},
                {"moe_expert_weights", {"seq_len", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MoE unused weights metadata slot (fused in FFNMoE megakernel)"},
                {"moe_combined_output", {"seq_len", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MoE unused combined metadata slot"},
                {"moe_shared_expert_output", {"seq_len", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MoE unused shared metadata slot"},
                {"moe_gate_scratch", {"seq_len", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MoE unused gate metadata slot"},
                {"moe_up_scratch", {"seq_len", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MoE unused up metadata slot"},
                {"moe_canonical_route_contributions", {"seq_len", "1"}, "fp32", BufferSemantic::Scratch, "", 0, "MoE unused route contrib metadata slot"},
            };
            for (const auto &spec : mtp_specs)
                schema.layer_buffers.push_back(spec);
            return schema;
        }

        WeightShardingConfig getWeightShardingConfig() const override
        {
            WeightShardingConfig config;
            config.default_mode = WeightShardingMode::Replicate;
            config.main_kv_head_coverage = KVHeadCoveragePolicy::QueryInterval;

            // 1. Replicated small control, norm, wide-residual, indexer, router, latent, and MTP mix weights
            for (const char *rep : {
                     "hc_",
                     "indexer.",
                     "attn_norm.weight",
                     "ffn_norm.weight",
                     "ffn_pre_exp_norm.weight",
                     "ffn_routed_norm.weight",
                     "output_norm.weight",
                     "ffn_gate_inp.weight",
                     "exp_probs_b.bias",
                     "ffn_latent_down.weight",
                     "ffn_latent_up.weight",
                     "nextn.enorm.weight",
                     "nextn.hnorm.weight",
                     "nextn.shared_head_norm.weight",
                     "nextn.eh_proj.weight"})
            {
                config.patterns.emplace_back(rep, WeightShardingMode::Replicate, WeightDimensionType::None,
                                             "NemoChonk replicated control/norm/wide-res/indexer/latent/embedding");
            }

            // 2. GDP normalized per-step head-sharded weights (24 heads -> ProportionalHeads)
            for (const char *gdp_col : {
                     "gdp_k0.weight", "gdp_k1.weight", "gdp_k2.weight",
                     "gdp_v0.weight", "gdp_v1.weight", "gdp_v2.weight",
                     "gdp_beta0.weight", "gdp_beta1.weight", "gdp_beta2.weight",
                     "gdp_conv_q.weight",
                     "gdp_conv_k0.weight", "gdp_conv_k1.weight", "gdp_conv_k2.weight",
                     "gdp_conv_v0.weight", "gdp_conv_v1.weight", "gdp_conv_v2.weight",
                     "attn_gate.weight",
                     "ssm_alpha.weight",
                     "ssm_a.weight",
                     "ssm_dt.bias",
                     "ssm_norm.weight"})
            {
                config.patterns.emplace_back(gdp_col, WeightShardingMode::ColumnParallel,
                                             WeightDimensionType::ProportionalHeads,
                                             "NemoChonk GDP head-parallel projection/state");
            }

            // 3. Attention Q (both GDP 24*128 and MQA 16*256 split proportionally by TP rank)
            config.patterns.emplace_back("attn_q.weight", WeightShardingMode::ColumnParallel,
                                         WeightDimensionType::ProportionalHeads,
                                         "NemoChonk Q projection - column parallel by heads");
            // MQA K/V have n_kv_heads = 1 (256 rows) -> replicate on every TP participant
            config.patterns.emplace_back("attn_k.weight", WeightShardingMode::Replicate,
                                         WeightDimensionType::None,
                                         "NemoChonk MQA single-head K - replicated");
            config.patterns.emplace_back("attn_v.weight", WeightShardingMode::Replicate,
                                         WeightDimensionType::None,
                                         "NemoChonk MQA single-head V - replicated");
            config.patterns.emplace_back("attn_output.weight", WeightShardingMode::InputParallel,
                                         WeightDimensionType::ProportionalHeads,
                                         "NemoChonk GDP/MQA output projection - input parallel + AllReduce");

            // 4. Dense FFN & Shared Expert
            config.patterns.emplace_back("ffn_up.weight", WeightShardingMode::ColumnParallel,
                                         WeightDimensionType::FFNHidden,
                                         "NemoChonk Dense FFN up - column parallel");
            config.patterns.emplace_back("ffn_down.weight", WeightShardingMode::InputParallel,
                                         WeightDimensionType::FFNHidden,
                                         "NemoChonk Dense FFN down - input parallel + AllReduce");
            config.patterns.emplace_back("ffn_up_shexp.weight", WeightShardingMode::ColumnParallel,
                                         WeightDimensionType::ProportionalHeads,
                                         "NemoChonk shared expert up - column parallel");
            config.patterns.emplace_back("ffn_down_shexp.weight", WeightShardingMode::InputParallel,
                                         WeightDimensionType::ProportionalHeads,
                                         "NemoChonk shared expert down - input parallel + AllReduce");

            // 5. Routed MoE Experts (ExpertIdApportioned default; StationaryTensorShard / IntermediateShard overrides along F=4096)
            config.patterns.emplace_back("ffn_up_exps.weight", WeightShardingMode::ExpertIdApportioned,
                                         WeightDimensionType::FFNHidden,
                                         "NemoChonk routed expert up (no gate)");
            config.patterns.emplace_back("ffn_down_exps.weight", WeightShardingMode::ExpertIdApportioned,
                                         WeightDimensionType::FFNHidden,
                                         "NemoChonk routed expert down");

            // 6. Embedding & LM Head (ColumnParallel across vocab=262144)
            config.patterns.emplace_back("token_embd.weight", WeightShardingMode::ColumnParallel,
                                         WeightDimensionType::Vocab,
                                         "NemoChonk token embedding - vocab column parallel");
            config.patterns.emplace_back("output.weight", WeightShardingMode::ColumnParallel,
                                         WeightDimensionType::Vocab,
                                         "NemoChonk LM head - vocab column parallel");

            return config;
        }

        bool isWeightOptional(const std::string &name) const override
        {
            // Heterogeneity across GDP / MQA+DSA / DenseFFN / MoE / Mixer-only layers is
            // strictly validated per-layer by NemoChonkConfig.
            if (name == "token_embd.weight" || name == "output.weight" ||
                name == "output_norm.weight" || name == "hc_head_read.weight")
                return false;
            return true;
        }

        std::vector<std::string> layerWeightSuffixes() const override
        {
            return {
                "attn_norm.weight",
                "hc_attn_read.weight", "hc_attn_write.weight", "hc_attn_mix.weight",
                "hc_ffn_read.weight", "hc_ffn_write.weight", "hc_ffn_mix.weight",
                "hc_moe_read.weight",
                "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "attn_gate.weight",
                "gdp_k0.weight", "gdp_k1.weight", "gdp_k2.weight",
                "gdp_v0.weight", "gdp_v1.weight", "gdp_v2.weight",
                "gdp_beta0.weight", "gdp_beta1.weight", "gdp_beta2.weight",
                "gdp_conv_q.weight",
                "gdp_conv_k0.weight", "gdp_conv_k1.weight", "gdp_conv_k2.weight",
                "gdp_conv_v0.weight", "gdp_conv_v1.weight", "gdp_conv_v2.weight",
                "ssm_alpha.weight", "ssm_a.weight", "ssm_dt.bias", "ssm_norm.weight",
                "indexer.q_norm.weight", "indexer.q_norm.bias",
                "indexer.k_norm.weight", "indexer.k_norm.bias",
                "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.proj.weight",
                "ffn_norm.weight", "ffn_pre_exp_norm.weight",
                "ffn_up.weight", "ffn_down.weight",
                "ffn_gate_inp.weight", "exp_probs_b.bias",
                "ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_routed_norm.weight",
                "ffn_up_exps.weight", "ffn_down_exps.weight",
                "ffn_up_shexp.weight", "ffn_down_shexp.weight",
            };
        }
    };

} // namespace llaminar2
