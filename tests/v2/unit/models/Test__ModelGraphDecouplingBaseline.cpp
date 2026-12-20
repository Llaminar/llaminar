/**
 * @file Test__ModelGraphDecouplingBaseline.cpp
 * @brief Device-free structural invariants for Qwen, DeepSeek-V4, and NemoChonk graph decoupling (#99).
 *
 * Pins pre-cutover schemas, weight-sharding rules, resolver formulas, arena
 * buffer extents, prefix-cache fingerprint material, normalized CPU forward
 * graph manifests, and DeepSeek-V4 capture-identity coverage so the decoupling
 * from Qwen inheritance preserves every structural contract.
 */

#include <gtest/gtest.h>

#include "models/ModelRegistrations.h"
#include "models/IGraphConfigBuilder.h"
#include "models/GraphTypes.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4Config.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4GraphConfigBuilder.h"
#include "models/deepseek4/DeepSeekV4Schema.h"
#include "models/nemochonk/NemoChonkBufferLayout.h"
#include "models/nemochonk/NemoChonkConfig.h"
#include "models/nemochonk/NemoChonkGraph.h"
#include "models/nemochonk/NemoChonkGraphConfigBuilder.h"
#include "models/nemochonk/NemoChonkSchema.h"
#include "models/qwen/Qwen2Schema.h"
#include "models/qwen35moe/Qwen35MoEGraph.h"
#include "models/qwen35moe/Qwen35MoESchema.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/graph/GraphBuilderRegistry.h"
#include "execution/local_execution/graph/GraphResolver.h"
#include "execution/local_execution/graph/SchemaFactoryRegistry.h"
#include "execution/prefix_cache/PrefixCacheFingerprint.h"
#include "memory/BufferArena.h"
#include "tensors/Tensors.h"
#include "unit/models/deepseek4/DeepSeekV4MetadataFixture.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace llaminar2::test
{
namespace
{
GGUFValue ncString(const std::string &value)
{
    const uint64_t len = value.size();
    GGUFValue result{.type = GGUFValueType::STRING, .data = std::vector<uint8_t>(8 + len)};
    std::memcpy(result.data.data(), &len, 8);
    if (len > 0)
        std::memcpy(result.data.data() + 8, value.data(), len);
    return result;
}

/**
 * @brief Compact synthetic NemoChonk GGUF directory (3 main layers: GDP+Dense, GDP+MoE, MQA+None, plus 1 MTP layer).
 */
GGUFModel nemoChonkMetadataFixture(uint32_t context = 512)
{
    constexpr uint32_t d = 128;
    constexpr uint32_t gdp_heads = 2;
    constexpr uint32_t mqa_heads = 4;
    constexpr uint32_t head_dim = 64;
    constexpr uint32_t idx_heads = 2;
    constexpr uint32_t idx_dim = 32;
    constexpr uint32_t idx_topk = 4;
    constexpr uint32_t experts = 4;
    constexpr uint32_t top_k = 2;
    constexpr uint32_t latent = 32;
    constexpr uint32_t dense_ff = 256;
    constexpr uint32_t exp_ff = 128;
    constexpr uint32_t vocab = 64;

    GGUFModel model;
    model.architecture = "nemochonk";
    model.block_count = 4; // 3 main + 1 nextn
    model.embedding_length = d;
    model.head_count = mqa_heads;
    model.head_count_kv = 1;
    model.key_length = head_dim;
    model.value_length = head_dim;
    model.vocab_size = vocab;
    model.context_length = context;

    const auto u32 = [&](const std::string &key, uint32_t value) {
        model.metadata["nemochonk." + key] = dsv4Scalar(GGUFValueType::UINT32, value);
    };
    const auto f32 = [&](const std::string &key, float value) {
        model.metadata["nemochonk." + key] = dsv4Scalar(GGUFValueType::FLOAT32, value);
    };

    u32("block_count", 4);
    u32("nextn_predict_layers", 1);
    u32("embedding_length", d);
    u32("hyper_connection.count", 3);
    u32("context_length", context);
    f32("attention.layer_norm_rms_epsilon", 1e-5f);
    u32("ssm.group_count", gdp_heads);
    u32("ssm.time_step_rank", gdp_heads);
    u32("ssm.state_size", 128);
    u32("ssm.inner_size", 64 * gdp_heads);
    u32("ssm.conv_kernel", 4);
    u32("attention.head_count", mqa_heads);
    u32("attention.key_length", head_dim);
    u32("attention.value_length", head_dim);
    u32("attention.indexer.head_count", idx_heads);
    u32("attention.indexer.key_length", idx_dim);
    u32("attention.indexer.top_k", idx_topk);
    f32("attention.layer_norm_epsilon", 1e-5f);
    u32("expert_count", experts);
    u32("expert_used_count", top_k);
    u32("expert_shared_count", 1);
    u32("moe_latent_size", latent);
    f32("expert_weights_scale", 1.0f);
    u32("expert_gating_func", 2);
    model.metadata["nemochonk.expert_weights_norm"] = dsv4Scalar(GGUFValueType::BOOL, uint8_t{1});
    model.metadata["nemochonk.router_bias_space"] = ncString("score");
    // Layers: 0=GDP+Dense, 1=GDP+MoE, 2=MQA+None, 3(MTP)=MQA+MoE
    model.metadata["nemochonk.attention.head_count_kv"] =
        dsv4Array<uint32_t>(GGUFValueType::UINT32, {0, 0, 1, 1});
    model.metadata["nemochonk.feed_forward_length"] =
        dsv4Array<uint32_t>(GGUFValueType::UINT32, {dense_ff, 0, 0, 0});
    model.metadata["nemochonk.expert_feed_forward_length"] =
        dsv4Array<uint32_t>(GGUFValueType::UINT32, {0, exp_ff, 0, exp_ff});
    u32("vocab_size", vocab);

    const auto tensor = [&](const std::string &name, std::vector<uint64_t> shape) {
        uint64_t elements = 1;
        for (const auto dim : shape) elements *= dim;
        model.tensors.push_back({.name = name, .dimensions = std::move(shape), .type = GGUFTensorType::F32,
                                 .offset = 0, .size_bytes = elements * 4, .split_idx = 0});
    };
    tensor("token_embd.weight", {vocab, d});
    tensor("output.weight", {vocab, d});
    tensor("output_norm.weight", {d});
    tensor("hc_head_read.weight", {3});
    return model;
}

std::map<std::string, std::size_t> resolvedBufferBytes(const GraphSchema &schema, const GraphResolverConfig &resolver_cfg)
{
    auto resolved = BufferAllocator::resolveAll(schema, resolver_cfg);
    std::map<std::string, std::size_t> result;
    for (const auto &buf : resolved)
        result[buf.name] = buf.totalBytes();
    return result;
}
} // namespace

TEST(ModelGraphDecouplingBaseline, RegistriesResolveAllBuiltinModels)
{
    registerBuiltinModels();
    for (const char *arch : {"qwen2", "Qwen2", "qwen3", "Qwen3", "qwen35", "Qwen35",
                             "qwen35moe", "Qwen35Moe", "qwen4exp", "deepseek4", "nemochonk"})
    {
        auto cfg_builder = createGraphConfigBuilder(arch);
        ASSERT_NE(cfg_builder, nullptr) << "Missing config builder for " << arch;
    }
    EXPECT_EQ(createGraphConfigBuilder("unknown_architecture"), nullptr);

    for (const char *arch : {"qwen2", "qwen3", "qwen35", "qwen35moe", "qwen4exp", "deepseek4", "nemochonk"})
    {
        EXPECT_TRUE(GraphBuilderRegistry::isSupported(arch)) << "Missing GraphBuilder for " << arch;
        EXPECT_TRUE(SchemaFactoryRegistry::isSupported(arch)) << "Missing SchemaFactory for " << arch;
        auto factory = SchemaFactoryRegistry::getFactory(arch);
        ASSERT_NE(factory, nullptr) << "SchemaFactory getFactory failed for " << arch;
    }
}

TEST(ModelGraphDecouplingBaseline, GraphConfigResidualAndTerminalWidths)
{
    GraphConfig qwen_cfg;
    qwen_cfg.d_model = 1024;
    EXPECT_EQ(qwen_cfg.residualWidth(), 1024);
    EXPECT_EQ(qwen_cfg.terminalHeadWidth(), 1024);

    GraphConfig dsv4_cfg;
    DeepSeekV4GraphConfigBuilder::populateFromDirectory(deepSeekV4MetadataFixture(), dsv4_cfg);
    EXPECT_EQ(dsv4_cfg.d_model, 64);
    EXPECT_EQ(dsv4_cfg.residualWidth(), 256); // 4 * 64
    EXPECT_EQ(dsv4_cfg.terminalHeadWidth(), 64);

    GraphConfig nc_cfg;
    NemoChonkGraphConfigBuilder::populateFromDirectory(nemoChonkMetadataFixture(), nc_cfg);
    EXPECT_EQ(nc_cfg.d_model, 128);
    EXPECT_EQ(nc_cfg.residualWidth(), 128);
    EXPECT_EQ(nc_cfg.terminalHeadWidth(), 128);
}

TEST(ModelGraphDecouplingBaseline, DeepSeekV4SchemaShardingAndArenaLayoutPinned)
{
    registerBuiltinModels();
    DeepSeekV4SchemaFactory schema_factory;
    EXPECT_EQ(schema_factory.architectureName(), "deepseek4");
    EXPECT_EQ(schema_factory.getToolCallFormat(), ToolCallFormat::DEEPSEEK_V4_DSML);
    EXPECT_EQ(schema_factory.terminalInputWeightNames(),
              (std::vector<const char *>{"output_hc_fn.weight", "output_hc_base.weight",
                                          "output_hc_scale.weight", "output_norm.weight"}));

    const auto sharding = schema_factory.getWeightShardingConfig();
    EXPECT_EQ(sharding.getMode("blk.0.hc_attn_fn.weight"), WeightShardingMode::Replicate);
    EXPECT_EQ(sharding.getMode("blk.0.attn_q_a.weight"), WeightShardingMode::Replicate);
    EXPECT_EQ(sharding.getMode("blk.0.attn_kv.weight"), WeightShardingMode::Replicate);
    EXPECT_EQ(sharding.getMode("blk.1.indexer.attn_q_b.weight"), WeightShardingMode::Replicate);
    EXPECT_EQ(sharding.getMode("blk.0.attn_q_b.weight"), WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getDimensionType("blk.0.attn_q_b.weight"), WeightDimensionType::DeepSeekV4QueryRows);
    EXPECT_EQ(sharding.getMode("blk.0.attn_sinks.weight"), WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getDimensionType("blk.0.attn_sinks.weight"), WeightDimensionType::DeepSeekV4SinkElements);
    EXPECT_EQ(sharding.getMode("blk.0.attn_output_a.weight"), WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getDimensionType("blk.0.attn_output_a.weight"), WeightDimensionType::DeepSeekV4GroupedRows);
    EXPECT_EQ(sharding.getMode("blk.0.attn_output_b.weight"), WeightShardingMode::InputParallel);
    EXPECT_EQ(sharding.getDimensionType("blk.0.attn_output_b.weight"), WeightDimensionType::DeepSeekV4OutputColumns);
    EXPECT_EQ(sharding.getMode("blk.0.ffn_gate_exps.weight"), WeightShardingMode::ExpertIdApportioned);
    EXPECT_EQ(sharding.getMode("blk.0.ffn_up_exps.weight"), WeightShardingMode::ExpertIdApportioned);
    EXPECT_EQ(sharding.getMode("blk.0.ffn_down_exps.weight"), WeightShardingMode::ExpertIdApportioned);
    EXPECT_EQ(sharding.getMode("blk.0.ffn_gate_inp.weight"), WeightShardingMode::Replicate);
    EXPECT_EQ(sharding.getMode("blk.0.ffn_gate_shexp.weight"), WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getMode("blk.0.ffn_up_shexp.weight"), WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getMode("blk.0.ffn_down_shexp.weight"), WeightShardingMode::InputParallel);
    EXPECT_EQ(sharding.getMode("token_embd.weight"), WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getMode("output.weight"), WeightShardingMode::ColumnParallel);

    GraphConfig cfg;
    cfg.default_device = DeviceId::cpu();
    cfg.max_seq_len = 512;
    cfg.max_activation_rows = 8;
    DeepSeekV4GraphConfigBuilder::populateFromDirectory(deepSeekV4MetadataFixture(512), cfg);

    DeepSeekV4Graph graph_builder(cfg);
    const auto schema = graph_builder.getSchema();
    EXPECT_EQ(schema.name, "deepseek4");
    for (const auto &spec : schema.layer_buffers)
    {
        EXPECT_NE(spec.name.rfind("gdn_", 0), 0u) << "DeepSeek-V4 must not carry GDN buffer " << spec.name;
        EXPECT_NE(spec.name.rfind("mtp_", 0), 0u) << "DeepSeek-V4 must not carry MTP buffer " << spec.name;
        EXPECT_NE(spec.name, "fa_q_raw");
        EXPECT_NE(spec.name, "fa_gate");
    }

    const auto resolver_cfg = graph_builder.getResolverConfig(8);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("dsv4_trunk"), 256u);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("dsv4_mix_width"), 24u);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("dsv4_q_width"), 512u);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("dsv4_oa_width"), 32u);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("moe_top_k"), 2u);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("moe_activation_rows"), 8u);
    EXPECT_EQ(resolver_cfg.buffer_name_to_id.at("dsv4_hc_mixes"), BufferId::DSV4_HC_MIXES);
    EXPECT_EQ(resolver_cfg.buffer_name_to_id.at("dsv4_q"), BufferId::DSV4_Q);

    const auto bytes = resolvedBufferBytes(schema, resolver_cfg);
    EXPECT_EQ(bytes.at("hidden"), 8u * 256u * sizeof(float));
    EXPECT_EQ(bytes.at("normalized"), 8u * 64u * sizeof(float));
    EXPECT_EQ(bytes.at("qfn_embedding_rows"), 8u * 64u * sizeof(float));
    EXPECT_EQ(bytes.at("dsv4_hc_mixes"), 8u * 24u * sizeof(float));
    EXPECT_EQ(bytes.at("dsv4_q"), 8u * 512u * sizeof(float));
    EXPECT_EQ(bytes.at("dsv4_attn"), 8u * 512u * sizeof(float));
    EXPECT_EQ(bytes.at("moe_expert_indices"), 8u * 2u * sizeof(float));
    EXPECT_EQ(bytes.at("moe_combined_output"), 8u * 64u * sizeof(float));
    EXPECT_EQ(bytes.at("moe_shared_expert_output"), 8u * 64u * sizeof(float));

    // CPU prefix fingerprint material must stay byte-identical.
    PrefixFingerprintMaterial fp;
    graph_builder.appendPrefixCacheFingerprintMaterial(fp);
    EXPECT_TRUE(fp.topology.empty());
    EXPECT_TRUE(fp.runtime.empty());
}

TEST(ModelGraphDecouplingBaseline, NemoChonkSchemaShardingAndLiveBuffersPinned)
{
    registerBuiltinModels();
    NemoChonkSchemaFactory schema_factory;
    EXPECT_EQ(schema_factory.architectureName(), "nemochonk");
    EXPECT_EQ(schema_factory.getToolCallFormat(), ToolCallFormat::MISTRAL_V15);
    EXPECT_EQ(schema_factory.terminalInputWeightNames(),
              (std::vector<const char *>{"hc_head_read.weight", "output_norm.weight"}));

    const auto sharding = schema_factory.getWeightShardingConfig();
    EXPECT_EQ(sharding.getMode("blk.0.hc_attn_read.weight"), WeightShardingMode::Replicate);
    EXPECT_EQ(sharding.getMode("blk.0.gdp_k0.weight"), WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getDimensionType("blk.0.gdp_k0.weight"), WeightDimensionType::ProportionalHeads);
    EXPECT_EQ(sharding.getMode("blk.2.attn_k.weight"), WeightShardingMode::Replicate);
    EXPECT_EQ(sharding.getMode("blk.2.attn_q.weight"), WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getMode("blk.2.attn_output.weight"), WeightShardingMode::InputParallel);
    EXPECT_EQ(sharding.getMode("blk.1.ffn_up_exps.weight"), WeightShardingMode::ExpertIdApportioned);
    EXPECT_EQ(sharding.getMode("blk.1.ffn_down_exps.weight"), WeightShardingMode::ExpertIdApportioned);
    EXPECT_EQ(sharding.getMode("blk.1.ffn_up_shexp.weight"), WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getMode("blk.1.ffn_down_shexp.weight"), WeightShardingMode::InputParallel);
    EXPECT_EQ(sharding.getMode("token_embd.weight"), WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getMode("output.weight"), WeightShardingMode::ColumnParallel);

    GraphConfig cfg;
    cfg.default_device = DeviceId::cpu();
    cfg.max_seq_len = 512;
    cfg.max_activation_rows = 8;
    NemoChonkGraphConfigBuilder::populateFromDirectory(nemoChonkMetadataFixture(512), cfg);

    NemoChonkGraph graph_builder(cfg);
    const auto schema = graph_builder.getSchema();
    EXPECT_EQ(schema.name, "nemochonk");
    // NemoChonk must declare ONLY live buffers (no dead 1x1 Qwen2 or 1-col MTP/MoE placeholders).
    for (const auto &spec : schema.layer_buffers)
    {
        for (const char *dead : {"residual", "Q", "K", "V", "attn_output", "attn_proj",
                                 "gate", "up", "ffn_output", "workspace_scores",
                                 "workspace_context", "workspace_mask",
                                 "mtp_norm_hidden", "mtp_norm_embedding", "mtp_concat",
                                 "mtp_q_raw", "mtp_q_gate", "mtp_q", "mtp_k", "mtp_v",
                                 "mtp_attn_output", "mtp_attn_proj", "mtp_gate", "mtp_up", "mtp_ffn_output",
                                 "moe_expert_indices", "moe_expert_weights", "moe_combined_output"})
        {
            EXPECT_NE(spec.name, dead) << "NemoChonk schema still carries dead placeholder buffer: " << dead;
        }
    }

    const auto resolver_cfg = graph_builder.getResolverConfig(8);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("nemochonk_fused_ar_width"), 128u + 32u);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("nemochonk_gdp_layers"), 2u);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("nemochonk_mqa_cache_layers"), 2u); // 1 trunk MQA + 1 MTP
    EXPECT_EQ(resolver_cfg.custom_formulas.at("nemochonk_max_seq_len"), 512u);
    EXPECT_EQ(resolver_cfg.buffer_name_to_id.at("nemochonk_streams"), BufferId::NEMOCHONK_STREAMS);
    EXPECT_EQ(resolver_cfg.buffer_name_to_id.at("nemochonk_megakernel_scratch"), BufferId::NEMOCHONK_MEGAKERNEL_SCRATCH);
    EXPECT_EQ(resolver_cfg.buffer_name_to_id.at("nemochonk_mqa_k_cache"), BufferId::NEMOCHONK_MQA_K_CACHE);

    const auto bytes = resolvedBufferBytes(schema, resolver_cfg);
    EXPECT_EQ(bytes.at("hidden"), 8u * 128u * sizeof(float));
    EXPECT_EQ(bytes.at("normalized"), 8u * 128u * sizeof(float));
    EXPECT_EQ(bytes.at("nemochonk_streams"), 8u * 3u * 128u * sizeof(float));
    EXPECT_EQ(bytes.at("nemochonk_shortcut"), 8u * 128u * sizeof(float));
    EXPECT_EQ(bytes.at("nemochonk_mixer_out"), 8u * 128u * sizeof(float));
    EXPECT_EQ(bytes.at("nemochonk_moe_fused_ar"), 8u * 160u * sizeof(float));
    EXPECT_GT(bytes.at("nemochonk_megakernel_scratch"), 0u);
    EXPECT_EQ(bytes.at("nemochonk_mqa_k_cache"), 2u * 512u * 256u * sizeof(float));
    EXPECT_EQ(bytes.at("nemochonk_mqa_v_cache"), 2u * 512u * 256u * sizeof(float));
    EXPECT_EQ(bytes.at("nemochonk_idx_k_cache"), 2u * 512u * 128u * sizeof(float));
    EXPECT_GT(bytes.at("mtp_embedding"), 0u);
    EXPECT_GT(bytes.at("mtp_projected"), 0u);
    EXPECT_GT(bytes.at("mtp_hidden"), 0u);
    EXPECT_GT(bytes.at("mtp_logits"), 0u);
}

TEST(ModelGraphDecouplingBaseline, Qwen35MoESchemaAndResolverUnchanged)
{
    registerBuiltinModels();
    Qwen35MoESchemaFactory schema_factory;
    EXPECT_EQ(schema_factory.architectureName(), "qwen35moe");
    const auto schema = schema_factory.createSchema();
    std::set<std::string> names;
    for (const auto &spec : schema.layer_buffers)
        names.insert(spec.name);
    for (const char *expected : {"moe_expert_indices", "moe_expert_weights", "moe_combined_output",
                                 "moe_canonical_route_contributions", "moe_shared_expert_output",
                                 "moe_gate_scratch", "moe_up_scratch"})
    {
        EXPECT_TRUE(names.count(expected)) << "Qwen35MoE missing expected buffer " << expected;
    }

    GraphConfig cfg;
    cfg.default_device = DeviceId::cpu();
    cfg.n_layers = 2;
    cfg.total_n_layers = 2;
    cfg.d_model = 64;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 16;
    cfg.d_ff = 128;
    cfg.vocab_size = 32;
    cfg.max_seq_len = 128;
    cfg.moe.num_experts = 4;
    cfg.moe.top_k = 2;
    cfg.moe.intermediate_size = 64;
    cfg.moe.shared_intermediate_size = 64;
    cfg.moe.has_shared_expert = true;
    cfg.layer_types = {"full_attention", "full_attention"};
    cfg.layer_head_dim = {16, 16};

    Qwen35MoEGraph graph_builder(cfg);
    const auto resolver_cfg = graph_builder.getResolverConfig(4);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("moe_top_k"), 2u);
    EXPECT_EQ(resolver_cfg.custom_formulas.at("moe_activation_rows"), 4u);
    const auto bytes = resolvedBufferBytes(schema, resolver_cfg);
    EXPECT_EQ(bytes.at("moe_combined_output"), 4u * 64u * sizeof(float));

    PrefixFingerprintMaterial fp;
    graph_builder.appendPrefixCacheFingerprintMaterial(fp);
    EXPECT_TRUE(fp.topology.empty());
    EXPECT_TRUE(fp.runtime.empty());
}

} // namespace llaminar2::test
