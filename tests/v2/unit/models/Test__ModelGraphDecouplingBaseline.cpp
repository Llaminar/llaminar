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
#include "models/deepseek4/DeepSeekV4GraphExtension.h"
#include "models/deepseek4/DeepSeekV4Schema.h"
#include "models/qwen4exp/Qwen4ExpGraphExtension.h"
#include "models/nemochonk/NemoChonkBufferLayout.h"
#include "models/nemochonk/NemoChonkConfig.h"
#include "models/nemochonk/NemoChonkGraph.h"
#include "models/nemochonk/NemoChonkGraphConfigBuilder.h"
#include "models/nemochonk/NemoChonkSchema.h"
#include "models/qwen/Qwen2Schema.h"
#include "models/qwen/QwenGraphBase.h"
#include "models/qwen/QwenStandardGraphConfigBuilder.h"
#include "models/qwen35moe/Qwen35MoEGraph.h"
#include "models/qwen35moe/Qwen35MoESchema.h"
#include "execution/compute_stages/stages/deepseek4/DeepSeekV4PrimitiveStage.h"
#include "execution/local_execution/graph/GraphBuilderRegistry.h"
#include "execution/local_execution/graph/GraphResolver.h"
#include "execution/local_execution/graph/SchemaFactoryRegistry.h"
#include "execution/prefix_cache/PrefixCacheFingerprint.h"
#include "loaders/PreparedWeightIdentityContract.h"
#include "memory/BufferArena.h"
#include "tensors/Tensors.h"
#include "unit/models/deepseek4/DeepSeekV4MetadataFixture.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>
#include "models/deepseek4/DeepSeekV4BufferId.h"
#include "models/nemochonk/NemoChonkBufferId.h"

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
    for (const char *arch : {"qwen4exp", "Qwen4Exp", "deepseek4", "DeepSeek4", "nemochonk", "NemoChonk"})
    {
        auto cfg_builder = createGraphConfigBuilder(arch);
        ASSERT_NE(cfg_builder, nullptr) << "Missing config builder for " << arch;
    }
    EXPECT_EQ(createGraphConfigBuilder("unknown_architecture"), nullptr);

    for (const char *arch : {"qwen4exp", "deepseek4", "nemochonk"})
    {
        EXPECT_TRUE(GraphBuilderRegistry::isSupported(arch)) << "Missing GraphBuilder for " << arch;
        EXPECT_TRUE(SchemaFactoryRegistry::isSupported(arch)) << "Missing SchemaFactory for " << arch;
        auto factory = SchemaFactoryRegistry::getFactory(arch);
        ASSERT_NE(factory, nullptr) << "SchemaFactory getFactory failed for " << arch;
    }

    for (const char *retired : {"qwen2", "qwen3", "qwen35", "qwen35moe"})
    {
        EXPECT_EQ(createGraphConfigBuilder(retired), nullptr) << "Retired config builder still registered: " << retired;
        EXPECT_FALSE(GraphBuilderRegistry::isSupported(retired)) << "Retired GraphBuilder still registered: " << retired;
        EXPECT_FALSE(SchemaFactoryRegistry::isSupported(retired)) << "Retired SchemaFactory still registered: " << retired;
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

/** @test Replicated Sinkhorn matrices still need prepared engines; wide-residual controls never do. */
TEST(ModelGraphDecouplingBaseline, HyperConnectionPackingFollowsExactOperandRoles)
{
    const auto dense = DeepSeekV4SchemaFactory{}.getWeightShardingConfig();
    const auto wide = NemoChonkSchemaFactory{}.getWeightShardingConfig();
    for (const auto *name : {"blk.0.hc_attn_fn.weight", "blk.42.hc_ffn_fn.weight", "output_hc_fn.weight"})
    {
        SCOPED_TRACE(name);
        EXPECT_EQ(dense.getMode(name), WeightShardingMode::Replicate);
        EXPECT_FALSE(dense.isNonGemmWeight(name));
        for (auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
            EXPECT_NE(PreparedWeightIdentityContract::classifyOriginalMatrix(inferWeightRole(name), device),
                      PreparedGemmClassification::Rejected);
    }
    for (const auto *name : {"blk.0.hc_attn_scale.weight", "blk.42.hc_ffn_base.weight", "output_hc_scale.weight"})
    {
        EXPECT_TRUE(dense.isNonGemmWeight(name)) << name;
        EXPECT_EQ(inferWeightRole(name), WeightRole::DeepSeekV4Operator) << name;
    }
    for (const auto *name : {"hc_head_read.weight", "blk.4.hc_moe_read.weight", "blk.2.hc_attn_read.weight",
                             "blk.2.hc_attn_write.weight", "blk.2.hc_attn_mix.weight", "blk.2.hc_ffn_read.weight",
                             "blk.2.hc_ffn_write.weight", "blk.2.hc_ffn_mix.weight"})
    {
        EXPECT_TRUE(wide.isNonGemmWeight(name)) << name;
        EXPECT_EQ(inferWeightRole(name), WeightRole::HyperConnectionNorm) << name;
    }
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
    // Without an engine for these the graph cannot mix its residual streams.
    for (const char *projection : {"blk.0.hc_attn_fn.weight", "blk.0.hc_ffn_fn.weight", "output_hc_fn.weight", "blk.0.attn_q_a.weight"})
        EXPECT_FALSE(sharding.isNonGemmWeight(projection)) << projection;
    for (const char *operand : {"blk.0.hc_attn_base.weight", "blk.0.hc_ffn_scale.weight", "blk.0.hc_attn_read.weight", "blk.0.hc_moe_read.weight"})
        EXPECT_TRUE(sharding.isNonGemmWeight(operand)) << operand;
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
    EXPECT_EQ(resolver_cfg.buffer_name_to_id.at("dsv4_hc_mixes"), deepseek4::DSV4_HC_MIXES);
    EXPECT_EQ(resolver_cfg.buffer_name_to_id.at("dsv4_q"), deepseek4::DSV4_Q);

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
    EXPECT_EQ(resolver_cfg.buffer_name_to_id.at("nemochonk_streams"), nemochonk::NEMOCHONK_STREAMS);
    EXPECT_EQ(resolver_cfg.buffer_name_to_id.at("nemochonk_megakernel_scratch"), nemochonk::NEMOCHONK_MEGAKERNEL_SCRATCH);
    EXPECT_EQ(resolver_cfg.buffer_name_to_id.at("nemochonk_mqa_k_cache"), nemochonk::NEMOCHONK_MQA_K_CACHE);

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

// Compile-time non-inheritance proofs: DeepSeek-V4 and NemoChonk own their
// graphs, schemas, and config builders directly on neutral services.
static_assert(std::is_base_of_v<IGraphBuilder, DeepSeekV4Graph>);
static_assert(!std::is_base_of_v<QwenGraphBase, DeepSeekV4Graph>);
static_assert(!std::is_base_of_v<Qwen35MoEGraph, DeepSeekV4Graph>);
static_assert(std::is_base_of_v<ISchemaFactory, DeepSeekV4SchemaFactory>);
static_assert(!std::is_base_of_v<Qwen2SchemaFactory, DeepSeekV4SchemaFactory>);
static_assert(!std::is_base_of_v<Qwen35MoESchemaFactory, DeepSeekV4SchemaFactory>);
static_assert(std::is_base_of_v<IGraphConfigBuilder, DeepSeekV4GraphConfigBuilder>);
static_assert(!std::is_base_of_v<QwenStandardGraphConfigBuilder, DeepSeekV4GraphConfigBuilder>);

static_assert(std::is_base_of_v<IGraphBuilder, NemoChonkGraph>);
static_assert(!std::is_base_of_v<QwenGraphBase, NemoChonkGraph>);
static_assert(!std::is_base_of_v<Qwen35MoEGraph, NemoChonkGraph>);
static_assert(std::is_base_of_v<ISchemaFactory, NemoChonkSchemaFactory>);
static_assert(!std::is_base_of_v<Qwen2SchemaFactory, NemoChonkSchemaFactory>);
static_assert(!std::is_base_of_v<Qwen35MoESchemaFactory, NemoChonkSchemaFactory>);
static_assert(std::is_base_of_v<IGraphConfigBuilder, NemoChonkGraphConfigBuilder>);
static_assert(!std::is_base_of_v<QwenStandardGraphConfigBuilder, NemoChonkGraphConfigBuilder>);

TEST(ModelGraphDecouplingBaseline, DeepSeekV4CaptureIdentityAuthenticatesScalarsAndRoots)
{
    constexpr int rows = 4;
    constexpr int hc = 4;
    constexpr int hidden = 32;
    constexpr int mix_width = (2 + hc) * hc;

    FP32Tensor trunk({rows + 1, hc * hidden});
    FP32Tensor mixes({rows, mix_width});
    FP32Tensor output({rows, hidden});
    FP32Tensor post({rows, hc});
    FP32Tensor comb({rows, hc * hc});
    FP32Tensor scale_a({3});
    FP32Tensor scale_b({3});
    FP32Tensor base({mix_width});
    FP32Tensor gain({hidden});

    auto makeHCRead = [&](int sinkhorn_iters, float norm_eps, float hc_eps, float output_eps,
                          std::size_t trunk_byte_offset, const TensorBase &scale_tensor, int capacity) {
        return DeepSeekV4PrimitiveStage(DeepSeekV4PrimitiveStage::Params{
            .device_id = DeviceId::cpu(),
            .rows = StageRows{capacity, std::nullopt},
            .operation = DeepSeekV4PrimitiveStage::HCRead{
                .hc = hc,
                .hidden = hidden,
                .head = false,
                .normEps = norm_eps,
                .hcEps = hc_eps,
                .outputEps = output_eps,
                .sinkhornIters = sinkhorn_iters,
                .trunk = FloatBinding{trunk, BufferId::HIDDEN_STATE, trunk_byte_offset},
                .mixes = FloatBinding{mixes, deepseek4::DSV4_HC_MIXES},
                .scale = ImmutableWeightBinding{scale_tensor},
                .base = ImmutableWeightBinding{base},
                .gain = ImmutableWeightBinding{gain},
                .mixed = std::nullopt,
                .output = FloatBinding{output, BufferId::NORMALIZED},
                .post = FloatBinding{post, deepseek4::DSV4_HC_POST},
                .comb = FloatBinding{comb, deepseek4::DSV4_HC_COMB},
            },
        });
    };

    const auto base_stage = makeHCRead(20, 1e-6f, 1e-6f, 1e-6f, 0, scale_a, rows);
    const auto identical_stage = makeHCRead(20, 1e-6f, 1e-6f, 1e-6f, 0, scale_a, rows);
    const auto base_sig = base_stage.graphCaptureVariantSignature();
    EXPECT_NE(base_sig, 0ull);
    EXPECT_EQ(base_sig, identical_stage.graphCaptureVariantSignature());

    EXPECT_NE(base_sig, makeHCRead(21, 1e-6f, 1e-6f, 1e-6f, 0, scale_a, rows).graphCaptureVariantSignature());
    EXPECT_NE(base_sig, makeHCRead(20, 2e-6f, 1e-6f, 1e-6f, 0, scale_a, rows).graphCaptureVariantSignature());
    EXPECT_NE(base_sig, makeHCRead(20, 1e-6f, 2e-6f, 1e-6f, 0, scale_a, rows).graphCaptureVariantSignature());
    EXPECT_NE(base_sig, makeHCRead(20, 1e-6f, 1e-6f, 2e-6f, 0, scale_a, rows).graphCaptureVariantSignature());
    EXPECT_NE(base_sig, makeHCRead(20, 1e-6f, 1e-6f, 1e-6f, 4, scale_a, rows).graphCaptureVariantSignature());
    EXPECT_NE(base_sig, makeHCRead(20, 1e-6f, 1e-6f, 1e-6f, 0, scale_b, rows).graphCaptureVariantSignature());
    EXPECT_NE(base_sig, makeHCRead(20, 1e-6f, 1e-6f, 1e-6f, 0, scale_a, rows - 1).graphCaptureVariantSignature());

    // HeadNormRope: RoPE/YaRN/QAT/eps/normalize/inverse scalars all affect capture identity.
    // Use headDim=128, ropeDim=64 (nopeDim=64, one FP8 block) so FP8NopeBF16Rope is representable.
    FP32Tensor head_data({rows, 2 * 128});
    FP32Tensor head_gain({128});
    INT32Tensor positions({rows});
    auto makeHead = [&](bool normalize, float eps, bool inverse, deepseek4::ActivationQuant quant,
                        deepseek4::RopePolicy rope) {
        return DeepSeekV4PrimitiveStage(DeepSeekV4PrimitiveStage::Params{
            .device_id = DeviceId::cpu(),
            .rows = StageRows{rows, std::nullopt},
            .operation = DeepSeekV4PrimitiveStage::HeadNormRope{
                .heads = 2,
                .headDim = 128,
                .normalize = normalize,
                .eps = eps,
                .gain = ImmutableWeightBinding{head_gain},
                .rope = rope,
                .inverse = inverse,
                .quant = quant,
                .positions = IntInput{IntBinding{positions, BufferId::REQUEST_POSITION_IDS}},
                .data = FloatBinding{head_data, deepseek4::DSV4_Q},
            },
        });
    };
    const deepseek4::RopePolicy rope_a{64, 10000.0f, false, 1.0f, 0.0f, 1.0f};
    const deepseek4::RopePolicy rope_b{64, 500000.0f, false, 1.0f, 0.0f, 1.0f};
    const deepseek4::RopePolicy rope_yarn{64, 10000.0f, true, 4.0f, 1.0f, 8.0f};
    const auto head_base = makeHead(true, 1e-6f, false, deepseek4::ActivationQuant::None, rope_a).graphCaptureVariantSignature();
    EXPECT_NE(head_base, 0ull);
    EXPECT_NE(head_base, makeHead(false, 1e-6f, false, deepseek4::ActivationQuant::None, rope_a).graphCaptureVariantSignature());
    EXPECT_NE(head_base, makeHead(true, 1e-5f, false, deepseek4::ActivationQuant::None, rope_a).graphCaptureVariantSignature());
    EXPECT_NE(head_base, makeHead(true, 1e-6f, true, deepseek4::ActivationQuant::None, rope_a).graphCaptureVariantSignature());
    EXPECT_NE(head_base, makeHead(true, 1e-6f, false, deepseek4::ActivationQuant::FP8NopeBF16Rope, rope_a).graphCaptureVariantSignature());
    EXPECT_NE(head_base, makeHead(true, 1e-6f, false, deepseek4::ActivationQuant::None, rope_b).graphCaptureVariantSignature());
    EXPECT_NE(head_base, makeHead(true, 1e-6f, false, deepseek4::ActivationQuant::None, rope_yarn).graphCaptureVariantSignature());

    // Route: routeScale affects capture identity.
    FP32Tensor route_logits({rows, 8});
    FP32Tensor route_bias({8});
    INT32Tensor route_ids({rows, 2});
    FP32Tensor route_weights({rows, 2});
    auto makeRoute = [&](float route_scale) {
        return DeepSeekV4PrimitiveStage(DeepSeekV4PrimitiveStage::Params{
            .device_id = DeviceId::cpu(),
            .rows = StageRows{rows, std::nullopt},
            .operation = DeepSeekV4PrimitiveStage::Route{
                .experts = 8,
                .topK = 2,
                .routeScale = route_scale,
                .logits = FloatBinding{route_logits, BufferId::MOE_ROUTER_LOGITS},
                .bias = ImmutableWeightBinding{route_bias},
                .hashTable = std::nullopt,
                .tokens = std::nullopt,
                .ids = IntBinding{route_ids, BufferId::MOE_EXPERT_INDICES},
                .weights = FloatBinding{route_weights, BufferId::MOE_EXPERT_WEIGHTS},
            },
        });
    };
    const auto route_sig = makeRoute(2.5f).graphCaptureVariantSignature();
    EXPECT_NE(route_sig, 0ull);
    EXPECT_NE(route_sig, makeRoute(1.0f).graphCaptureVariantSignature());
}

TEST(ModelGraphDecouplingBaseline, BidirectionalModelDecouplingSourcePolicy)
{
    namespace fs = std::filesystem;
    const auto findRepoRoot = []() -> fs::path {
        std::vector<fs::path> starts;
#ifdef LLAMINAR_REPO_ROOT
        starts.push_back(fs::path(LLAMINAR_REPO_ROOT));
#endif
        starts.push_back(fs::current_path());
        starts.push_back(fs::path(__FILE__));
        for (auto start : starts)
        {
            if (fs::is_regular_file(start)) start = start.parent_path();
            for (fs::path candidate = start; !candidate.empty(); candidate = candidate.parent_path())
            {
                if (fs::exists(candidate / "src" / "v2" / "models" / "common" / "ParticipantGraphCore.h") &&
                    fs::exists(candidate / "tests" / "v2" / "CMakeLists.txt"))
                {
                    return candidate;
                }
                if (candidate == candidate.root_path()) break;
            }
        }
        return fs::current_path();
    };
    const fs::path repo_root = findRepoRoot();
    const fs::path src_v2 = repo_root / "src" / "v2";
    ASSERT_TRUE(fs::exists(src_v2 / "models" / "common" / "ParticipantGraphCore.h"))
        << "Expected repo root at " << repo_root.string();

    const auto readText = [](const fs::path &path) {
        std::ifstream in(path);
        std::ostringstream ss;
        ss << in.rdbuf();
        return ss.str();
    };
    const auto toLower = [](std::string s) {
        std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
        return s;
    };
    const auto isSource = [](const fs::path &p) {
        const auto ext = p.extension().string();
        return ext == ".h" || ext == ".hpp" || ext == ".cpp" || ext == ".cu" || ext == ".hip";
    };

    // 1. Qwen model directories must carry zero DeepSeek-V4 or NemoChonk references.
    for (const char *dir : {"models/qwen", "models/qwen35", "models/qwen35moe", "models/qwen4exp"})
    {
        const fs::path root = src_v2 / dir;
        ASSERT_TRUE(fs::exists(root));
        for (const auto &entry : fs::recursive_directory_iterator(root))
        {
            if (!entry.is_regular_file() || !isSource(entry.path())) continue;
            const std::string lower = toLower(readText(entry.path()));
            EXPECT_EQ(lower.find("deepseek"), std::string::npos)
                << "Qwen source must not reference DeepSeek: " << entry.path().string();
            EXPECT_EQ(lower.find("nemochonk"), std::string::npos)
                << "Qwen source must not reference NemoChonk: " << entry.path().string();
        }
    }

    // 2. DeepSeek-V4 and NemoChonk sources must never include or inherit from Qwen.
    for (const char *dir : {"models/deepseek4", "execution/compute_stages/stages/deepseek4",
                            "models/nemochonk", "execution/compute_stages/stages/nemochonk"})
    {
        const fs::path root = src_v2 / dir;
        ASSERT_TRUE(fs::exists(root));
        for (const auto &entry : fs::recursive_directory_iterator(root))
        {
            if (!entry.is_regular_file() || !isSource(entry.path())) continue;
            std::ifstream in(entry.path());
            std::string line;
            int line_no = 0;
            while (std::getline(in, line))
            {
                ++line_no;
                const std::string lower = toLower(line);
                if (lower.find("#include") != std::string::npos)
                {
                    EXPECT_EQ(lower.find("qwen"), std::string::npos)
                        << entry.path().string() << ":" << line_no << " includes a Qwen header: " << line;
                }
                for (const char *forbidden_symbol : {"QwenGraphBase", "Qwen35MoEGraph", "Qwen35Graph",
                                                     "Qwen2SchemaFactory", "Qwen35MoESchemaFactory",
                                                     "QwenStandardGraphConfigBuilder", "Qwen4Exp"})
                {
                    EXPECT_EQ(line.find(forbidden_symbol), std::string::npos)
                        << entry.path().string() << ":" << line_no << " references Qwen type " << forbidden_symbol;
                }
            }
        }
    }

    // 3. Neutral common services must not include concrete model graph/schema headers.
    {
        const fs::path root = src_v2 / "models" / "common";
        ASSERT_TRUE(fs::exists(root));
        for (const auto &entry : fs::recursive_directory_iterator(root))
        {
            if (!entry.is_regular_file() || !isSource(entry.path())) continue;
            std::ifstream in(entry.path());
            std::string line;
            int line_no = 0;
            while (std::getline(in, line))
            {
                ++line_no;
                const std::string lower = toLower(line);
                if (lower.find("#include") != std::string::npos)
                {
                    for (const char *forbidden : {"models/qwen/", "models/qwen35/", "models/qwen35moe/",
                                                  "models/deepseek", "models/nemochonk"})
                    {
                        EXPECT_EQ(lower.find(forbidden), std::string::npos)
                            << entry.path().string() << ":" << line_no << " includes model-specific header " << forbidden;
                    }
                }
            }
        }
    }

    // 4. DeviceGraphOrchestrator must use typed IGraphBuilder interfaces, never dynamic_cast<Qwen*>.
    {
        const fs::path root = src_v2 / "execution" / "local_execution" / "orchestrators";
        ASSERT_TRUE(fs::exists(root));
        for (const auto &entry : fs::recursive_directory_iterator(root))
        {
            if (!entry.is_regular_file() || !isSource(entry.path())) continue;
            const std::string text = readText(entry.path());
            EXPECT_EQ(text.find("dynamic_cast<const Qwen35MoEGraph"), std::string::npos)
                << "Orchestrator must not dynamic_cast to Qwen35MoEGraph: " << entry.path().string();
            EXPECT_EQ(text.find("dynamic_cast<Qwen35MoEGraph"), std::string::npos)
                << "Orchestrator must not dynamic_cast to Qwen35MoEGraph: " << entry.path().string();
        }
    }

    // 5. Core BufferId and ComputeStageType headers must contain zero model-family identifiers (#167).
    {
        for (const fs::path &rel : {
                 fs::path("memory/BufferId.h"),
                 fs::path("execution/compute_stages/IComputeStage.h"),
                 fs::path("execution/compute_stages/ComputeStageBase.cpp")})
        {
            const fs::path file = src_v2 / rel;
            ASSERT_TRUE(fs::exists(file)) << file.string();
            const std::string lower = toLower(readText(file));
            for (const char *forbidden : {"qwen4exp", "qfn", "deepseek", "dsv4", "dspark", "nemochonk"})
            {
                EXPECT_EQ(lower.find(forbidden), std::string::npos)
                    << file.string() << " must not contain model-family identifier '" << forbidden << "'";
            }
        }
    }

    // 6. Core GraphTypes and ModelMemoryProfile headers/sources must have zero concrete model includes (#167).
    {
        for (const fs::path &rel : {
                 fs::path("models/GraphTypes.h"),
                 fs::path("models/GraphTypes.cpp"),
                 fs::path("planning/ModelMemoryProfile.h"),
                 fs::path("planning/ModelMemoryProfile.cpp")})
        {
            const fs::path file = src_v2 / rel;
            ASSERT_TRUE(fs::exists(file)) << file.string();
            std::ifstream in(file);
            std::string line;
            int line_no = 0;
            while (std::getline(in, line))
            {
                ++line_no;
                const std::string lower = toLower(line);
                if (lower.find("#include") == std::string::npos)
                    continue;
                for (const char *forbidden : {"qwen4exp/", "deepseek4/", "nemochonk/"})
                {
                    EXPECT_EQ(lower.find(forbidden), std::string::npos)
                        << file.string() << ":" << line_no
                        << " must not include concrete model header matching '" << forbidden << "'";
                }
                if (rel.filename().string().rfind("GraphTypes.", 0) == 0)
                {
                    EXPECT_EQ(lower.find("modelmemoryprofile.h"), std::string::npos)
                        << file.string() << ":" << line_no
                        << " must not reintroduce models/ <-> planning/ ModelMemoryProfile.h include cycle";
                }
            }
        }
    }
}

TEST(ModelWeightBindingLoaderRegistryTest, SharedRouterBiasDoesNotMisclassifyNemoChonkAsDeepSeekV4)
{
    registerBuiltinModels();
    WeightBinding dummy_binding{};
    auto lookup_router_bias_only = [&](const std::string &suffix) -> const WeightBinding *
    {
        return suffix == "exp_probs_b.bias" ? &dummy_binding : nullptr;
    };

    // Probing without architecture must not claim a shared NemoChonk MoE/MTP tensor as DeepSeek-V4.
    EXPECT_EQ(ModelWeightBindingLoaderRegistry::loadLayerWeights(lookup_router_bias_only), nullptr);
    // Explicit NemoChonk dispatch returns nullptr (NemoChonk uses core LayerWeightBindings).
    EXPECT_EQ(ModelWeightBindingLoaderRegistry::loadLayerWeights(lookup_router_bias_only, "nemochonk"), nullptr);
    // Explicit DeepSeek-V4 dispatch still binds router_bias when architecture is known.
    const auto explicit_dsv4 =
        ModelWeightBindingLoaderRegistry::loadLayerWeights(lookup_router_bias_only, "deepseek4");
    ASSERT_NE(explicit_dsv4, nullptr);
    const auto *dsv4_bundle =
        dynamic_cast<const deepseek4::DeepSeekV4LayerWeightBindingsBundle *>(explicit_dsv4.get());
    ASSERT_NE(dsv4_bundle, nullptr);
    EXPECT_EQ(dsv4_bundle->bindings.router_bias, &dummy_binding);

    // Probing without architecture rejects ambiguous matches across two model families.
    auto lookup_ambiguous = [&](const std::string &suffix) -> const WeightBinding *
    {
        if (suffix == "attn_q_a.weight" || suffix == "indexer.q_proj.weight")
            return &dummy_binding;
        return nullptr;
    };
    EXPECT_THROW(
        (void)ModelWeightBindingLoaderRegistry::loadLayerWeights(lookup_ambiguous),
        std::logic_error);
    // Explicit architecture disambiguates cleanly.
    const auto disambiguated =
        ModelWeightBindingLoaderRegistry::loadLayerWeights(lookup_ambiguous, "qwen4exp");
    ASSERT_NE(disambiguated, nullptr);
    const auto *qwen_bundle =
        dynamic_cast<const qwen4exp::Qwen4ExpLayerWeightBindingsBundle *>(disambiguated.get());
    ASSERT_NE(qwen_bundle, nullptr);
    EXPECT_EQ(qwen_bundle->bindings.indexer.query, &dummy_binding);
}

} // namespace llaminar2::test
