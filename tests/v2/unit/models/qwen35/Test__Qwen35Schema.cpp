/**
 * @file Test__Qwen35Schema.cpp
 * @brief Unit tests for Qwen 3.5 schema, config builder, graph builder, and registration
 *
 * Tests:
 * - Qwen35SchemaFactory creates valid schema with named templates (gdn, full_attention)
 * - GDN template has correct stages (gdn_proj, short_conv, gdn_recurrence, gated_norm, etc.)
 * - FA template has standard attention stages
 * - Both templates share FFN stages
 * - Weight suffix and optional weight handling
 * - Qwen35GraphConfigBuilder populates GDN fields correctly
 * - Layer type pattern generation from full_attention_interval
 * - "qwen35" architecture registration in factories
 * - GDN attention graph construction: correct stages, wiring, interface usage
 * - FA attention graph delegation to QwenStandardGraph
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <unordered_set>

#include "models/qwen35/Qwen35Schema.h"
#include "models/qwen35/Qwen35GraphConfigBuilder.h"
#include "models/qwen35/Qwen35Graph.h"
#include "models/qwen4exp/Qwen4ExpGraphExtension.h"
#include "execution/factory/EagerWeightValidator.h"
#include "execution/local_execution/graph/GraphBuilderRegistry.h"
#include "execution/local_execution/graph/SchemaFactoryRegistry.h"
#include "execution/local_execution/graph/GraphSchema.h"
#include "execution/local_execution/graph/GraphResolver.h"
#include "execution/compute_stages/stages/GDNProjectionStage.h"
#include "execution/compute_stages/stages/ShortConv1dStage.h"
#include "execution/compute_stages/stages/GDNRecurrenceStage.h"
#include "execution/compute_stages/stages/GatedRMSNormStage.h"
#include "execution/compute_stages/stages/AttentionOutputGateStage.h"
#include "execution/compute_stages/stages/GEMMStage.h"
#include "execution/compute_stages/stages/KVCacheAppendStage.h"
#include "config/TensorParallelConfig.h"
#include "kernels/IKVCache.h"
#include "kernels/IHybridKVCache.h"
#include "kernels/HybridKVCacheConfig.h"
#include "loaders/WeightPlan.h"
#include "tensors/TensorKernels.h"
#include "memory/BufferId.h"
#include "../../../mocks/MockModelContext.h"
#include "../../../mocks/MockLocalTPContext.h"
#include "../../../mocks/MockMPIContext.h"
#include "../../../utils/TestTensorFactory.h"

using namespace llaminar2;
using namespace llaminar2::test;

// ============================================================================
// Stub implementations for unit testing (graph construction only, never executed)
// ============================================================================

namespace
{
    /// Minimal ITensorShortConvolution stub — forward() is never called during graph build
    class StubShortConvolution : public ITensorShortConvolution
    {
    public:
        bool forward(const float *, const float *, const float *,
                     float *, float *, int, int, int, bool) override
        {
            return true;
        }
    };

    /// Minimal ITensorGatedDeltaNet stub — methods never called during graph build
    class StubGatedDeltaNet : public ITensorGatedDeltaNet
    {
    public:
        bool chunk_forward(const float *, const float *, const float *,
                           const float *, const float *, const float *, const float *,
                           float *, float *, int, int, int, int, int, bool) override
        {
            return true;
        }
        bool chunkForwardMergedQKV(
            const float *, int,
            const float *, const float *, const float *, const float *,
            float *, float *, int, int, int, int, int, int, int, bool) override
        {
            return true;
        }
        bool recurrent_step(const float *, const float *, const float *,
                            const float *, const float *, const float *, const float *,
                            float *, float *, int, int, int, bool) override
        {
            return true;
        }
    };

    /**
     * @brief Minimal hybrid KV cache stub for graph construction tests.
     *
     * Provides GDN state and stub kernels so buildGDNAttentionGraph() can
     * succeed without requiring a full KV cache implementation.
     * IKVCache methods are stubbed out — they're never called by graph builders.
     */
    class StubHybridKVCache : public IKVCache, public IHybridKVCache
    {
    public:
        StubHybridKVCache(const GraphConfig &config)
        {
            n_layers_ = config.n_layers;
            layer_types_ = config.layer_types;

            // Compute GDN dimensions
            const int n_k = config.gdn.group_count > 0 ? config.gdn.group_count : config.n_heads;
            const int n_v = config.gdn.time_step_rank > 0 ? config.gdn.time_step_rank : n_k;
            const int d_k = config.gdn.state_size;
            const int d_v = d_k;
            const int qkv_dim = 2 * n_k * d_k + n_v * d_v;

            gdn_states_.resize(n_layers_);
            for (int i = 0; i < n_layers_; ++i)
            {
                if (i < static_cast<int>(layer_types_.size()) && layer_types_[i] == "gdn")
                {
                    auto &s = gdn_states_[i];
                    s.n_v_heads = n_v;
                    s.n_k_heads = n_k;
                    s.d_k = d_k;
                    s.d_v = d_v;
                    s.conv_kernel_size = config.gdn.conv_kernel_size;
                    s.initializeCPUState(qkv_dim);
                    s.conv_kernel = std::make_shared<StubShortConvolution>();
                    s.rec_kernel = std::make_shared<StubGatedDeltaNet>();
                }
            }
        }

        // --- IHybridKVCache ---
        bool isGDNLayer(int layer) const override
        {
            return layer >= 0 && layer < static_cast<int>(layer_types_.size()) &&
                   layer_types_[layer] == "gdn";
        }
        bool isFullAttentionLayer(int layer) const override { return !isGDNLayer(layer); }
        int kvLayerCount() const override
        {
            return static_cast<int>(std::count(layer_types_.begin(), layer_types_.end(), "full_attention"));
        }
        int gdnLayerCount() const override { return n_layers_ - kvLayerCount(); }
        HybridGDNLayerState *getGDNState(int layer) override
        {
            if (!isGDNLayer(layer))
                return nullptr;
            return &gdn_states_[layer];
        }
        const HybridGDNLayerState *getGDNState(int layer) const override
        {
            if (!isGDNLayer(layer))
                return nullptr;
            return &gdn_states_[layer];
        }
        float *getRecurrenceState(int layer) override
        {
            auto *s = getGDNState(layer);
            return s ? s->recurrence_state.data() : nullptr;
        }
        float *getConvState(int layer) override
        {
            auto *s = getGDNState(layer);
            return s ? s->conv_state.data() : nullptr;
        }
        ITensorShortConvolution *getConvKernel(int layer) override
        {
            auto *s = getGDNState(layer);
            return s ? s->conv_kernel.get() : nullptr;
        }
        ITensorGatedDeltaNet *getRecurrenceKernel(int layer) override
        {
            auto *s = getGDNState(layer);
            return s ? s->rec_kernel.get() : nullptr;
        }
        void resetGDNStates() override
        {
            for (auto &s : gdn_states_)
                s.reset();
        }
        size_t gdnMemoryBytes() const override
        {
            size_t total = 0;
            for (const auto &s : gdn_states_)
                total += s.cpuMemoryBytes();
            return total;
        }
        HybridPrefixStateMetadata hybridPrefixStateMetadata() const override
        {
            HybridPrefixStateMetadata metadata;
            metadata.total_layers = n_layers_;
            metadata.gdn_layers = gdnLayerCount();
            metadata.host_bytes = gdnMemoryBytes();
            return metadata;
        }
        bool exportHybridPrefixState(const HybridPrefixStateDescriptor &desc,
                                     void *dst_host,
                                     void *dst_device) const override
        {
            (void)dst_device;
            if (desc.seq_idx < 0)
                return false;
            if (gdnMemoryBytes() > 0 && !dst_host)
                return false;

            auto *cursor = static_cast<char *>(dst_host);
            for (int layer = 0; layer < n_layers_; ++layer)
            {
                const auto *s = getGDNState(layer);
                if (!s)
                    continue;

                const size_t recurrence_bytes = s->recurrence_state.size() * sizeof(float);
                const size_t conv_bytes = s->conv_state.size() * sizeof(float);
                if (recurrence_bytes > 0)
                {
                    std::memcpy(cursor, s->recurrence_state.data(), recurrence_bytes);
                    cursor += recurrence_bytes;
                }
                if (conv_bytes > 0)
                {
                    std::memcpy(cursor, s->conv_state.data(), conv_bytes);
                    cursor += conv_bytes;
                }
            }
            return true;
        }
        bool importHybridPrefixState(const HybridPrefixStateDescriptor &desc,
                                     const void *src_host,
                                     const void *src_device) override
        {
            (void)src_device;
            if (desc.seq_idx < 0)
                return false;
            if (gdnMemoryBytes() > 0 && !src_host)
                return false;

            const auto *cursor = static_cast<const char *>(src_host);
            for (int layer = 0; layer < n_layers_; ++layer)
            {
                auto *s = getGDNState(layer);
                if (!s)
                    continue;

                const size_t recurrence_bytes = s->recurrence_state.size() * sizeof(float);
                const size_t conv_bytes = s->conv_state.size() * sizeof(float);
                if (recurrence_bytes > 0)
                {
                    std::memcpy(s->recurrence_state.data(), cursor, recurrence_bytes);
                    cursor += recurrence_bytes;
                }
                if (conv_bytes > 0)
                {
                    std::memcpy(s->conv_state.data(), cursor, conv_bytes);
                    cursor += conv_bytes;
                }
            }
            return true;
        }

        // --- IKVCache stubs (never called by graph builders) ---
        ActivationPrecision k_precision() const override { return ActivationPrecision::FP32; }
        int get_cached_tokens(int layer, int) const override
        {
            queried_cache_layers.push_back(layer);
            return 0;
        }
        int max_seq_len() const override { return 32; }
        int n_layers() const override { return n_layers_; }
        bool get_kv(int, int, ITensor **, ITensor **, int *) override { return false; }
        bool get_kv(int, int, const ITensor **, const ITensor **, int *) const override { return false; }
        ITensor *get_k(int, int) override { return nullptr; }
        const ITensor *get_k(int, int) const override { return nullptr; }
        ITensor *get_v(int, int) override { return nullptr; }
        const ITensor *get_v(int, int) const override { return nullptr; }
        bool append(int, int, const ITensor *, const ITensor *, int) override { return false; }
        bool resetRequestState(const StateResetContext &) override { return true; }
        bool resetSequenceState(int, const StateResetContext &) override { return true; }
        bool resetLayerSequenceState(
            int,
            int,
            const StateResetContext &) override
        {
            return true;
        }
        bool resetLayerState(int, const StateResetContext &) override { return true; }

        mutable std::vector<int> queried_cache_layers;

    private:
        int n_layers_ = 0;
        std::vector<std::string> layer_types_;
        std::vector<HybridGDNLayerState> gdn_states_;
    };
} // namespace

namespace
{
    // Helper to find a stage by name in a vector of StageSpec
    bool hasStageNamed(const std::vector<StageSpec> &stages, const std::string &name)
    {
        return std::any_of(stages.begin(), stages.end(),
                           [&](const StageSpec &s)
                           { return s.name == name; });
    }

    bool hasStageOfType(const std::vector<StageSpec> &stages, StageType type)
    {
        return std::any_of(stages.begin(), stages.end(),
                           [&](const StageSpec &s)
                           { return s.type == type; });
    }

    const StageSpec *findStage(const std::vector<StageSpec> &stages, const std::string &name)
    {
        auto it = std::find_if(stages.begin(), stages.end(),
                               [&](const StageSpec &s)
                               { return s.name == name; });
        return it != stages.end() ? &(*it) : nullptr;
    }
} // namespace

// ============================================================================
// Schema Factory Tests
// ============================================================================

TEST(Test__Qwen35Schema, ArchitectureName)
{
    Qwen35SchemaFactory factory;
    EXPECT_EQ(factory.architectureName(), "qwen35");
}

TEST(Test__Qwen35Schema, CreatesValidSchema)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    EXPECT_EQ(schema.name, "qwen35");
    EXPECT_EQ(schema.version, "1.0");
    EXPECT_FALSE(schema.required_params.empty());
}

TEST(Test__Qwen35Schema, SnapshotShardingDeclaresCapturedDenseSemanticKeys)
{
    Qwen35SchemaFactory factory;
    StageShardingConfig sharding = factory.getStageShardingConfig();

    EXPECT_EQ(sharding.at("EMBEDDING"), SnapshotShardingMode::ROW_PARALLEL);
    EXPECT_EQ(sharding.at("EMBEDDING_ALLREDUCED"), SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(sharding.at("ATTENTION_OUTPUT"), SnapshotShardingMode::ROW_PARALLEL);
    EXPECT_EQ(sharding.at("ATTENTION_OUTPUT_ALLREDUCED"), SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(sharding.at("FFN_DOWN"), SnapshotShardingMode::ROW_PARALLEL);
    EXPECT_EQ(sharding.at("FFN_DOWN_ALLREDUCED"), SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(sharding.at("Q_NORM"), SnapshotShardingMode::COLUMN_PARALLEL);
    EXPECT_EQ(sharding.at("K_NORM"), SnapshotShardingMode::COLUMN_PARALLEL);
    EXPECT_EQ(sharding.at("KV_APPEND_SOURCE_K"), SnapshotShardingMode::COLUMN_PARALLEL);
    EXPECT_EQ(sharding.at("KV_CACHE_K"), SnapshotShardingMode::COLUMN_PARALLEL);
    EXPECT_EQ(
        sharding.at("ATTENTION_DEVICE_KV_COUNT_REQUEST_*"),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("ATTENTION_DEVICE_KV_HEAD_REQUEST_*"),
        SnapshotShardingMode::REPLICATED);
    EXPECT_EQ(
        sharding.at("QKV_PROJECTION"),
        SnapshotShardingMode::PACKED_COLUMN_PARALLEL);
    EXPECT_EQ(
        sharding.at("GDN_CONV1D_OUTPUT"),
        SnapshotShardingMode::PACKED_COLUMN_PARALLEL);
    for (const char *stage : {
             "GDN_Z_PROJECTION",
             "GDN_ALPHA",
             "GDN_BETA",
             "GDN_RECURRENCE",
             "GDN_DELTA_RULE_OUTPUT",
             "GATED_RMSNORM",
             "GDN_NORM_GATE_OUTPUT",
         })
    {
        EXPECT_EQ(
            sharding.at(stage),
            SnapshotShardingMode::PACKED_COLUMN_PARALLEL)
            << stage;
    }
}

TEST(Test__Qwen35Schema, GDNValueHeadWeightsUseProportionalHeadSharding)
{
    Qwen35SchemaFactory factory;
    WeightShardingConfig sharding = factory.getWeightShardingConfig();

    EXPECT_EQ(sharding.getMode("blk.0.attn_gate.weight"),
              WeightShardingMode::ColumnParallel);
    EXPECT_EQ(sharding.getDimensionType("blk.0.attn_gate.weight"),
              WeightDimensionType::ProportionalHeads);

    EXPECT_EQ(sharding.getMode("blk.0.ssm_out.weight"),
              WeightShardingMode::InputParallel);
    EXPECT_EQ(sharding.getDimensionType("blk.0.ssm_out.weight"),
              WeightDimensionType::ProportionalHeads);
}

TEST(Test__Qwen35Schema, HasNamedTemplates)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    // Must have exactly 2 named templates
    ASSERT_EQ(schema.named_templates.size(), 2u);
    EXPECT_TRUE(schema.named_templates.count("gdn") > 0);
    EXPECT_TRUE(schema.named_templates.count("full_attention") > 0);
}

// ============================================================================
// GDN Template Tests
// ============================================================================

TEST(Test__Qwen35Schema, GDNTemplate_HasGDNProjection)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    const auto &gdn = schema.named_templates.at("gdn");
    EXPECT_TRUE(hasStageOfType(gdn.attention_stages, StageType::GDNProjection))
        << "GDN template should have GDNProjection stage";
}

TEST(Test__Qwen35Schema, GDNTemplate_HasShortConv1d)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    const auto &gdn = schema.named_templates.at("gdn");
    EXPECT_TRUE(hasStageOfType(gdn.attention_stages, StageType::ShortConv1d))
        << "GDN template should have ShortConv1d stage";
}

TEST(Test__Qwen35Schema, GDNTemplate_HasGDNRecurrence)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    const auto &gdn = schema.named_templates.at("gdn");
    EXPECT_TRUE(hasStageOfType(gdn.attention_stages, StageType::GDNRecurrence))
        << "GDN template should have GDNRecurrence stage";
}

TEST(Test__Qwen35Schema, GDNTemplate_HasGatedRMSNorm)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    const auto &gdn = schema.named_templates.at("gdn");
    EXPECT_TRUE(hasStageOfType(gdn.attention_stages, StageType::GatedRMSNorm))
        << "GDN template should have GatedRMSNorm stage";
}

TEST(Test__Qwen35Schema, GDNTemplate_HasAttentionOutputGate)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    const auto &gdn = schema.named_templates.at("gdn");
    EXPECT_TRUE(hasStageOfType(gdn.attention_stages, StageType::AttentionOutputGate))
        << "GDN template should have AttentionOutputGate stage";
}

TEST(Test__Qwen35Schema, GDNTemplate_HasCorrectStageOrder)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    const auto &gdn = schema.named_templates.at("gdn");
    const auto &stages = gdn.attention_stages;

    // Verify key stages are present and in order
    ASSERT_GE(stages.size(), 6u) << "GDN template should have at least 6 attention stages";

    // First stage should be attn_norm
    EXPECT_TRUE(hasStageNamed(stages, "attn_norm"));

    // GDN projection stage should exist
    EXPECT_TRUE(hasStageNamed(stages, "gdn_proj"));

    // Short conv should follow gdn_proj
    EXPECT_TRUE(hasStageNamed(stages, "short_conv"));

    // GDN recurrence should follow short_conv
    EXPECT_TRUE(hasStageNamed(stages, "gdn_recurrence"));

    // Gated norm follows recurrence
    EXPECT_TRUE(hasStageNamed(stages, "gated_norm"));
}

/**
 * @brief Prove the declarative GDN graph exposes an out-of-place convolution handoff.
 *
 * Short convolution reads neighboring projection rows while producing each
 * transformed recurrence row. The source and destination must consequently be
 * distinct live buffers. This schema regression prevents a future graph or
 * arena refactor from restoring the former in-place repair copy or aliasing the
 * two physical allocations.
 */
TEST(Test__Qwen35Schema, GDNTemplate_DeclaresDistinctRecurrenceInputLifetime)
{
    Qwen35SchemaFactory factory;
    const GraphSchema schema = factory.createSchema();
    const auto &stages = schema.named_templates.at("gdn").attention_stages;

    const StageSpec *short_conv = findStage(stages, "short_conv");
    const StageSpec *recurrence = findStage(stages, "gdn_recurrence");
    ASSERT_NE(short_conv, nullptr);
    ASSERT_NE(recurrence, nullptr);

    ASSERT_EQ(short_conv->inputs.size(), 2u);
    ASSERT_EQ(short_conv->outputs.size(), 1u);
    EXPECT_EQ(short_conv->inputs.front().name, "gdn_qkv");
    EXPECT_EQ(short_conv->inputs.front().semantic, BufferSemantic::Input);
    EXPECT_EQ(short_conv->outputs.front().name, "gdn_recurrence_in");
    EXPECT_EQ(short_conv->outputs.front().semantic, BufferSemantic::Output);

    ASSERT_FALSE(recurrence->inputs.empty());
    EXPECT_EQ(recurrence->inputs.front().name, "gdn_recurrence_in");
    EXPECT_EQ(recurrence->inputs.front().semantic, BufferSemantic::Input);

    const auto recurrence_buffer = std::find_if(
        schema.layer_buffers.begin(),
        schema.layer_buffers.end(),
        [](const BufferSpec &spec)
        { return spec.name == "gdn_recurrence_in"; });
    ASSERT_NE(recurrence_buffer, schema.layer_buffers.end());
    EXPECT_TRUE(recurrence_buffer->alias_group.empty())
        << "Projection source and convolution destination overlap in lifetime.";
}

TEST(Test__Qwen35Schema, GDNTemplate_NoKVCache)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    const auto &gdn = schema.named_templates.at("gdn");

    // GDN layers should NOT have KVCacheAppend or standard Attention
    EXPECT_FALSE(hasStageOfType(gdn.attention_stages, StageType::KVCacheAppend))
        << "GDN layers should not use KV cache";
    EXPECT_FALSE(hasStageOfType(gdn.attention_stages, StageType::AttentionCompute))
        << "GDN layers should not use standard attention";
}

// ============================================================================
// Full Attention Template Tests
// ============================================================================

TEST(Test__Qwen35Schema, FATemplate_HasStandardAttention)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    const auto &fa = schema.named_templates.at("full_attention");

    // FA template should have QKV projection
    EXPECT_TRUE(hasStageOfType(fa.attention_stages, StageType::FusedQKVGEMM) ||
                hasStageNamed(fa.attention_stages, "qkv_proj"))
        << "FA template should have QKV projection";

    // FA template should have RoPE
    EXPECT_TRUE(hasStageOfType(fa.attention_stages, StageType::RoPE))
        << "FA template should have RoPE";

    // FA template should have attention output gate
    EXPECT_TRUE(hasStageOfType(fa.attention_stages, StageType::AttentionOutputGate))
        << "FA template should have AttentionOutputGate";
}

TEST(Test__Qwen35Schema, FATemplate_NoGDNStages)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    const auto &fa = schema.named_templates.at("full_attention");

    // FA template should NOT have GDN-specific stages
    EXPECT_FALSE(hasStageOfType(fa.attention_stages, StageType::GDNProjection))
        << "FA layers should not have GDN projection";
    EXPECT_FALSE(hasStageOfType(fa.attention_stages, StageType::ShortConv1d))
        << "FA layers should not have short conv";
    EXPECT_FALSE(hasStageOfType(fa.attention_stages, StageType::GDNRecurrence))
        << "FA layers should not have GDN recurrence";
}

// ============================================================================
// Shared FFN Tests
// ============================================================================

TEST(Test__Qwen35Schema, BothTemplates_HaveFFN)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    for (const auto &[name, tmpl] : schema.named_templates)
    {
        EXPECT_GE(tmpl.ffn_stages.size(), 4u)
            << "Template '" << name << "' should have at least 4 FFN stages";
        EXPECT_TRUE(hasStageNamed(tmpl.ffn_stages, "ffn_norm"))
            << "Template '" << name << "' should have ffn_norm";
        EXPECT_TRUE(hasStageNamed(tmpl.ffn_stages, "gate_up_proj"))
            << "Template '" << name << "' should have gate_up_proj";
        EXPECT_TRUE(hasStageNamed(tmpl.ffn_stages, "down_proj"))
            << "Template '" << name << "' should have down_proj";
    }
}

// ============================================================================
// Weight Suffix and Optional Weight Tests
// ============================================================================

TEST(Test__Qwen35Schema, WeightSuffixes_ContainsGDNWeights)
{
    Qwen35SchemaFactory factory;
    auto suffixes = factory.layerWeightSuffixes();

    auto hasSuffix = [&](const std::string &s)
    {
        return std::find(suffixes.begin(), suffixes.end(), s) != suffixes.end();
    };

    // GDN-specific weights
    EXPECT_TRUE(hasSuffix("attn_qkv.weight")) << "Missing attn_qkv.weight";
    EXPECT_TRUE(hasSuffix("ssm_a")) << "Missing ssm_a";
    EXPECT_TRUE(hasSuffix("ssm_conv1d.weight")) << "Missing ssm_conv1d.weight";
    EXPECT_TRUE(hasSuffix("ssm_dt.bias")) << "Missing ssm_dt.bias";
    EXPECT_TRUE(hasSuffix("ssm_norm.weight")) << "Missing ssm_norm.weight";
    EXPECT_TRUE(hasSuffix("ssm_out.weight")) << "Missing ssm_out.weight";
}

TEST(Test__Qwen35Schema, WeightSuffixes_ContainsFAWeights)
{
    Qwen35SchemaFactory factory;
    auto suffixes = factory.layerWeightSuffixes();

    auto hasSuffix = [&](const std::string &s)
    {
        return std::find(suffixes.begin(), suffixes.end(), s) != suffixes.end();
    };

    // FA-specific weights
    EXPECT_TRUE(hasSuffix("attn_q.weight")) << "Missing attn_q.weight";
    EXPECT_TRUE(hasSuffix("attn_k.weight")) << "Missing attn_k.weight";
    EXPECT_TRUE(hasSuffix("attn_v.weight")) << "Missing attn_v.weight";
    EXPECT_TRUE(hasSuffix("attn_output.weight")) << "Missing attn_output.weight";
}

TEST(Test__Qwen35Schema, OptionalWeights)
{
    Qwen35SchemaFactory factory;

    // FA-only weights should be optional
    EXPECT_TRUE(factory.isWeightOptional("attn_q.weight"));
    EXPECT_TRUE(factory.isWeightOptional("attn_k.weight"));
    EXPECT_TRUE(factory.isWeightOptional("attn_v.weight"));
    EXPECT_TRUE(factory.isWeightOptional("attn_output.weight"));

    // GDN-only weights should be optional
    EXPECT_TRUE(factory.isWeightOptional("attn_qkv.weight"));
    EXPECT_TRUE(factory.isWeightOptional("ssm_a"));
    EXPECT_TRUE(factory.isWeightOptional("ssm_conv1d.weight"));

    // Shared weights should NOT be optional
    EXPECT_FALSE(factory.isWeightOptional("attn_norm.weight"));
    EXPECT_FALSE(factory.isWeightOptional("ffn_gate.weight"));
    EXPECT_FALSE(factory.isWeightOptional("ffn_up.weight"));
    EXPECT_FALSE(factory.isWeightOptional("ffn_down.weight"));
    EXPECT_FALSE(factory.isWeightOptional("ffn_norm.weight"));
}

// ============================================================================
// GraphConfig Layer Type Pattern Tests
// ============================================================================

TEST(Test__Qwen35Schema, LayerTypes_Interval4)
{
    // With full_attention_interval=4 and 32 layers:
    // FA at layers 3,7,11,15,19,23,27,31 → 8 FA, 24 GDN
    GraphConfig config;
    config.n_layers = 32;
    config.gdn.full_attention_interval = 4;

    // Simulate what Qwen35GraphConfigBuilder does
    config.layer_types.resize(32);
    for (int i = 0; i < 32; ++i)
    {
        bool is_fa = (config.gdn.full_attention_interval > 0) &&
                     ((i + 1) % config.gdn.full_attention_interval == 0);
        config.layer_types[i] = is_fa ? "full_attention" : "gdn";
    }

    // Count types
    int gdn_count = 0, fa_count = 0;
    for (const auto &t : config.layer_types)
    {
        if (t == "gdn")
            gdn_count++;
        else if (t == "full_attention")
            fa_count++;
    }
    EXPECT_EQ(gdn_count, 24);
    EXPECT_EQ(fa_count, 8);

    // Specific layer checks
    EXPECT_EQ(config.layer_types[0], "gdn");
    EXPECT_EQ(config.layer_types[1], "gdn");
    EXPECT_EQ(config.layer_types[2], "gdn");
    EXPECT_EQ(config.layer_types[3], "full_attention");
    EXPECT_EQ(config.layer_types[4], "gdn");
    EXPECT_EQ(config.layer_types[7], "full_attention");
    EXPECT_EQ(config.layer_types[31], "full_attention");
}

TEST(Test__Qwen35Schema, ConfigBuilder_LayerTypesPreferTensorInventory)
{
    auto ctx = MockModelContextBuilder()
                   .setArchitecture("qwen35")
                   .setBlockCount(5)
                   .setEmbeddingLength(256)
                   .setHeadCount(4)
                   .setHeadCountKV(1)
                   .setFeedForwardLength(512)
                   .setVocabSize(1024)
                   .build();

    auto &loader = ctx->mockLoader();
    loader.setIntParam("qwen35.ssm.conv_kernel", 4);
    loader.setIntParam("qwen35.ssm.state_size", 64);
    loader.setIntParam("qwen35.ssm.inner_size", 256);
    loader.setIntParam("qwen35.ssm.group_count", 2);
    loader.setIntParam("qwen35.ssm.time_step_rank", 4);
    loader.setIntParam("qwen35.full_attention_interval", 4);

    // The interval fallback would mark layer 3 full-attention and layer 4 GDN.
    // Real Qwen3.6 nextn layouts prove the tensor directory is more specific.
    loader.addFP32ZerosTensor("blk.3.attn_qkv.weight", {512, 256});
    loader.addFP32ZerosTensor("blk.4.attn_q.weight", {256, 256});

    GraphConfig config;
    Qwen35GraphConfigBuilder builder;
    ASSERT_TRUE(builder.populateFromModelContext(*ctx, config));

    ASSERT_EQ(config.layer_types.size(), 5u);
    EXPECT_EQ(config.layer_types[0], "gdn");
    EXPECT_EQ(config.layer_types[1], "gdn");
    EXPECT_EQ(config.layer_types[2], "gdn");
    EXPECT_EQ(config.layer_types[3], "gdn");
    EXPECT_EQ(config.layer_types[4], "full_attention");
}

TEST(Test__Qwen35Schema, ConfigBuilder_ExcludesTrailingNextNBlocksFromMainGraph)
{
    auto ctx = MockModelContextBuilder()
                   .setArchitecture("qwen35")
                   .setBlockCount(5)
                   .setEmbeddingLength(256)
                   .setHeadCount(4)
                   .setHeadCountKV(1)
                   .setFeedForwardLength(512)
                   .setVocabSize(1024)
                   .build();

    auto &loader = ctx->mockLoader();
    loader.setIntParam("qwen35.ssm.conv_kernel", 4);
    loader.setIntParam("qwen35.ssm.state_size", 64);
    loader.setIntParam("qwen35.ssm.inner_size", 256);
    loader.setIntParam("qwen35.ssm.group_count", 2);
    loader.setIntParam("qwen35.ssm.time_step_rank", 4);
    loader.setIntParam("qwen35.full_attention_interval", 4);
    loader.setIntParam("qwen35.nextn_predict_layers", 1);

    loader.addFP32ZerosTensor("blk.4.nextn.eh_proj.weight", {256, 512});
    loader.addFP32ZerosTensor("blk.4.attn_q.weight", {512, 256});
    loader.addFP32ZerosTensor("blk.3.attn_qkv.weight", {512, 256});

    GraphConfig config;
    Qwen35GraphConfigBuilder builder;
    ASSERT_TRUE(builder.populateFromModelContext(*ctx, config));

    EXPECT_EQ(config.n_layers, 4);
    EXPECT_EQ(config.total_n_layers, 4);
    ASSERT_EQ(config.layer_types.size(), 4u);
    EXPECT_EQ(config.layer_types[3], "gdn")
        << "The trailing nextn block owns layer 4 tensors but must not enter the main graph";
}

TEST(Test__Qwen35Schema, ConfigBuilder_MainLayerCountDrivesEagerValidation)
{
    auto ctx = MockModelContextBuilder()
                   .setArchitecture("qwen35")
                   .setBlockCount(5)
                   .setEmbeddingLength(256)
                   .setHeadCount(4)
                   .setHeadCountKV(1)
                   .setFeedForwardLength(512)
                   .setVocabSize(1024)
                   .build();

    auto &loader = ctx->mockLoader();
    loader.setIntParam("qwen35.ssm.conv_kernel", 4);
    loader.setIntParam("qwen35.ssm.state_size", 64);
    loader.setIntParam("qwen35.ssm.inner_size", 256);
    loader.setIntParam("qwen35.ssm.group_count", 2);
    loader.setIntParam("qwen35.ssm.time_step_rank", 4);
    loader.setIntParam("qwen35.full_attention_interval", 4);
    loader.setIntParam("qwen35.nextn_predict_layers", 1);
    loader.addFP32ZerosTensor("blk.4.nextn.eh_proj.weight", {256, 512});

    GraphConfig config;
    Qwen35GraphConfigBuilder builder;
    ASSERT_TRUE(builder.populateFromModelContext(*ctx, config));
    ASSERT_EQ(config.n_layers, 4);

    Qwen35SchemaFactory schema;
    std::unordered_set<std::string> tensors;
    for (int layer = 0; layer < config.n_layers; ++layer)
    {
        const std::string prefix = "blk." + std::to_string(layer) + ".";
        tensors.insert(prefix + "attn_norm.weight");
        tensors.insert(prefix + "post_attention_norm.weight");
        tensors.insert(prefix + "ffn_gate.weight");
        tensors.insert(prefix + "ffn_up.weight");
        tensors.insert(prefix + "ffn_down.weight");
    }

    auto has_tensor = [&tensors](const std::string &name)
    {
        return tensors.count(name) != 0;
    };

    auto main_validation = validateLayerWeights(schema, config.n_layers, has_tensor);
    EXPECT_TRUE(main_validation.success) << main_validation.error_message();

    auto raw_validation = validateLayerWeights(schema, ctx->blockCount(), has_tensor);
    EXPECT_FALSE(raw_validation.success)
        << "Raw GGUF block_count includes the trailing nextn sidecar block and must not drive main eager validation";
}

TEST(Test__Qwen35Schema, IsFullAttentionLayer_Shortcut)
{
    GraphConfig config;
    config.n_layers = 8;
    config.gdn.full_attention_interval = 4;
    config.layer_types = {"gdn", "gdn", "gdn", "full_attention",
                          "gdn", "gdn", "gdn", "full_attention"};

    EXPECT_FALSE(config.isFullAttentionLayer(0));
    EXPECT_FALSE(config.isFullAttentionLayer(1));
    EXPECT_FALSE(config.isFullAttentionLayer(2));
    EXPECT_TRUE(config.isFullAttentionLayer(3));
    EXPECT_FALSE(config.isFullAttentionLayer(4));
    EXPECT_TRUE(config.isFullAttentionLayer(7));
}

TEST(Test__Qwen35Schema, HasGDN)
{
    GraphConfig config;
    config.gdn.conv_kernel_size = 4;
    config.gdn.state_size = 128;
    EXPECT_TRUE(config.hasGDN());

    GraphConfig config2;
    config2.gdn.conv_kernel_size = 0;
    EXPECT_FALSE(config2.hasGDN());
}

// ============================================================================
// Schema Dispatch Tests (getTemplateForLayer)
// ============================================================================

TEST(Test__Qwen35Schema, SchemaDispatchesCorrectly)
{
    Qwen35SchemaFactory factory;
    GraphSchema schema = factory.createSchema();

    // Simulate 8 layers: gdn, gdn, gdn, full_attention, gdn, gdn, gdn, full_attention
    schema.layer_template_names = {
        "gdn", "gdn", "gdn", "full_attention",
        "gdn", "gdn", "gdn", "full_attention"};

    // Layer 0 (GDN) should have GDNProjection
    const auto &l0 = schema.getTemplateForLayer(0);
    EXPECT_TRUE(hasStageOfType(l0.attention_stages, StageType::GDNProjection));

    // Layer 3 (FA) should have FusedQKVGEMM or similar
    const auto &l3 = schema.getTemplateForLayer(3);
    EXPECT_FALSE(hasStageOfType(l3.attention_stages, StageType::GDNProjection));
    EXPECT_TRUE(hasStageOfType(l3.attention_stages, StageType::RoPE));
}

// ============================================================================
// Registration Tests
// ============================================================================

TEST(Test__Qwen35Schema, RegistrationInGraphBuilderRegistry)
{
    EXPECT_FALSE(GraphBuilderRegistry::isSupported("qwen35"))
        << "retired non-megakernel qwen35 must not be registered in GraphBuilderRegistry";
    EXPECT_TRUE(GraphBuilderRegistry::isSupported("qwen4exp"))
        << "qwen4exp megakernel builder should be registered in GraphBuilderRegistry";
}

TEST(Test__Qwen35Schema, RegistrationInSchemaFactoryRegistry)
{
    EXPECT_FALSE(SchemaFactoryRegistry::isSupported("qwen35"))
        << "retired non-megakernel qwen35 must not be registered in SchemaFactoryRegistry";
    auto factory = SchemaFactoryRegistry::getFactory("qwen4exp");
    ASSERT_NE(factory, nullptr) << "qwen4exp should be registered in SchemaFactoryRegistry";
    EXPECT_EQ(factory->architectureName(), "qwen4exp");
}

// ============================================================================
// Qwen35Graph Basic Tests
// ============================================================================

TEST(Test__Qwen35Schema, GraphArchitectureName)
{
    GraphConfig config;
    config.n_layers = 8;
    Qwen35Graph graph(config, nullptr);
    EXPECT_EQ(graph.architectureName(), "qwen35");
}

TEST(Test__Qwen35Schema, GraphGetSchema_HasNamedTemplates)
{
    GraphConfig config;
    config.n_layers = 8;
    config.layer_types = {"gdn", "gdn", "gdn", "full_attention",
                          "gdn", "gdn", "gdn", "full_attention"};

    Qwen35Graph graph(config, nullptr);
    GraphSchema schema = graph.getSchema();

    EXPECT_EQ(schema.name, "qwen35");
    EXPECT_EQ(schema.named_templates.size(), 2u);
    ASSERT_EQ(schema.layer_template_names.size(), 8u);
    EXPECT_EQ(schema.layer_template_names[0], "gdn");
    EXPECT_EQ(schema.layer_template_names[3], "full_attention");
}

// ============================================================================
// BufferId Tests
// ============================================================================

TEST(Test__Qwen35Schema, GDN_BufferIds_Exist)
{
    // Verify GDN-specific BufferIds can be converted to strings
    EXPECT_NE(bufferIdName(BufferId::GDN_QKV), "UNKNOWN");
    EXPECT_NE(bufferIdName(BufferId::GDN_Z), "UNKNOWN");
    EXPECT_NE(bufferIdName(BufferId::GDN_ALPHA), "UNKNOWN");
    EXPECT_NE(bufferIdName(BufferId::GDN_BETA), "UNKNOWN");
}

// ============================================================================
// GDN Attention Graph Construction Tests
// ============================================================================

namespace
{
    /**
     * @brief Test fixture for Qwen35Graph GDN attention graph construction
     *
     * Creates a minimal Qwen35 config with 4 layers (3 GDN + 1 FA)
     * and mock tensors to test buildAttentionGraph dispatching and
     * GDN sub-graph construction.
     */
    class Qwen35GraphBuildTest : public ::testing::Test
    {
    protected:
        void SetUp() override
        {
            config_.n_layers = 4;
            config_.d_model = 64;
            config_.n_heads = 4;
            config_.n_kv_heads = 2;
            config_.head_dim = 16;
            config_.d_ff = 128;
            config_.vocab_size = 1000;
            config_.rms_norm_eps = 1e-6f;
            config_.rope_theta = 10000.0f;
            config_.default_device = DeviceId::cpu();
            config_.max_seq_len = 32;

            // GDN config matching Qwen3.5-4B pattern
            config_.gdn.conv_kernel_size = 4;
            config_.gdn.state_size = 16;  // d_v per head
            config_.gdn.inner_size = 128; // 4 * n_heads * d_v
            config_.gdn.group_count = 4;
            config_.gdn.time_step_rank = 8;
            config_.gdn.full_attention_interval = 4;

            // Set up layer types: gdn, gdn, gdn, full_attention
            config_.layer_types = {"gdn", "gdn", "gdn", "full_attention"};

            // Create mock tensors for weights and buffers
            // Using small sizes for unit tests
            const size_t d = static_cast<size_t>(config_.d_model);
            const size_t inner = static_cast<size_t>(config_.gdn.inner_size);
            const size_t nh = static_cast<size_t>(config_.n_heads);

            // Layer weights
            // Weight shapes must be consistent with GDN config for head count derivation:
            // qkv_dim = 2*n_k_heads*d_k + n_v_heads*d_v = 2*4*16 + 8*16 = 256
            // value_dim = n_v_heads*d_v = 8*16 = 128
            const int n_k = config_.gdn.group_count;     // 4
            const int n_v = config_.gdn.time_step_rank;  // 8
            const int dk = config_.gdn.state_size;        // 16
            const size_t qkv_total = static_cast<size_t>(2 * n_k * dk + n_v * dk);
            const size_t value_total = static_cast<size_t>(n_v * dk);

            norm_weight_ = TestTensorFactory::createFP32Ones({d});
            attn_qkv_weight_ = TestTensorFactory::createFP32Random({qkv_total, d});
            attn_gate_weight_ = TestTensorFactory::createFP32Random({value_total, d}); // Z proj
            ssm_alpha_weight_ = TestTensorFactory::createFP32Random({static_cast<size_t>(n_v), d});
            ssm_beta_weight_ = TestTensorFactory::createFP32Random({static_cast<size_t>(n_v), d});
            ssm_conv_weight_ = TestTensorFactory::createFP32Random({qkv_total, 4});
            ssm_dt_bias_ = TestTensorFactory::createFP32Zeros({static_cast<size_t>(n_v)});
            ssm_a_ = TestTensorFactory::createFP32Random({static_cast<size_t>(n_v)});
            ssm_norm_weight_ = TestTensorFactory::createFP32Ones({inner});
            ssm_out_weight_ = TestTensorFactory::createFP32Random({d, inner});

            // Activation buffers
            hidden_ = TestTensorFactory::createFP32({2, d});
            normalized_ = TestTensorFactory::createFP32({2, d});
            gdn_qkv_ = TestTensorFactory::createFP32({2, qkv_total});
            gdn_recurrence_in_ = TestTensorFactory::createFP32({2, qkv_total});
            gdn_z_ = TestTensorFactory::createFP32({2, value_total});
            gdn_alpha_ = TestTensorFactory::createFP32({2, static_cast<size_t>(n_v)});
            gdn_beta_ = TestTensorFactory::createFP32({2, static_cast<size_t>(n_v)});
            attn_output_ = TestTensorFactory::createFP32({2, inner});
            attn_proj_ = TestTensorFactory::createFP32({2, d});
            gate_ = TestTensorFactory::createFP32({2, value_total});
            attn_output_ = TestTensorFactory::createFP32({2, d});
            attn_proj_ = TestTensorFactory::createFP32({2, d});
            gate_ = TestTensorFactory::createFP32({2, nh * 16});

            // Populate layer weights
            layer_.attn_norm = norm_weight_.get();
            layer_.attn_qkv = attn_qkv_weight_.get();
            layer_.attn_gate = attn_gate_weight_.get();
            layer_.ssm_alpha = ssm_alpha_weight_.get();
            layer_.ssm_beta = ssm_beta_weight_.get();
            layer_.ssm_conv1d = ssm_conv_weight_.get();
            layer_.ssm_dt_bias = ssm_dt_bias_.get();
            layer_.ssm_a = ssm_a_.get();
            layer_.ssm_norm = ssm_norm_weight_.get();
            layer_.ssm_out = ssm_out_weight_.get();

            // Populate activation buffers
            buffers_.current_hidden = hidden_.get();
            buffers_.normalized = normalized_.get();
            buffers_.extensions[BufferId::GDN_QKV] = gdn_qkv_.get();
            buffers_.extensions[BufferId::GDN_RECURRENCE_IN] =
                gdn_recurrence_in_.get();
            buffers_.extensions[BufferId::GDN_Z] = gdn_z_.get();
            buffers_.extensions[BufferId::GDN_ALPHA] = gdn_alpha_.get();
            buffers_.extensions[BufferId::GDN_BETA] = gdn_beta_.get();
            buffers_.attn_output = attn_output_.get();
            buffers_.attn_proj = attn_proj_.get();
            buffers_.gate = gate_.get();

            // Create a stub hybrid KV cache for GDN graph construction tests
            stub_cache_ = std::make_unique<StubHybridKVCache>(config_);
        }

        GraphConfig config_;
        LayerWeights layer_;
        ActivationBuffers buffers_;
        std::unique_ptr<StubHybridKVCache> stub_cache_;

        // Weight tensors (ownership)
        std::unique_ptr<FP32Tensor> norm_weight_;
        std::unique_ptr<FP32Tensor> attn_qkv_weight_;
        std::unique_ptr<FP32Tensor> attn_gate_weight_;
        std::unique_ptr<FP32Tensor> ssm_alpha_weight_;
        std::unique_ptr<FP32Tensor> ssm_beta_weight_;
        std::unique_ptr<FP32Tensor> ssm_conv_weight_;
        std::unique_ptr<FP32Tensor> ssm_dt_bias_;
        std::unique_ptr<FP32Tensor> ssm_a_;
        std::unique_ptr<FP32Tensor> ssm_norm_weight_;
        std::unique_ptr<FP32Tensor> ssm_out_weight_;

        // Activation buffers (ownership)
        std::unique_ptr<FP32Tensor> hidden_;
        std::unique_ptr<FP32Tensor> normalized_;
        std::unique_ptr<FP32Tensor> gdn_qkv_;
        std::unique_ptr<FP32Tensor> gdn_recurrence_in_;
        std::unique_ptr<FP32Tensor> gdn_z_;
        std::unique_ptr<FP32Tensor> gdn_alpha_;
        std::unique_ptr<FP32Tensor> gdn_beta_;
        std::unique_ptr<FP32Tensor> attn_output_;
        std::unique_ptr<FP32Tensor> attn_proj_;
        std::unique_ptr<FP32Tensor> gate_;
    };
} // namespace

TEST_F(Qwen35GraphBuildTest, GDNAttentionGraph_HasExpectedNodeCount)
{
    Qwen35Graph graph(config_, nullptr);

    // Build attention graph for GDN layer 0
    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, /*layer_idx=*/0, /*seq_len=*/2,
        /*batch_size=*/1, /*kv_cache=*/stub_cache_.get(), /*position_ids=*/nullptr,
        DeviceId::cpu());

    // Expected nodes: attn_norm, gdn_proj, short_conv, gdn_recurrence,
    //                 gated_norm, gdn_out_proj
    // (No output_gate or residual — FFN FusedResidualNorm handles residual)
    EXPECT_EQ(attn_graph.size(), 6u)
        << "GDN attention graph should have 6 stages";
}

TEST_F(Qwen35GraphBuildTest, GDNAttentionGraph_NodesExist)
{
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    EXPECT_NE(attn_graph.getNode("layer0_attn_norm"), nullptr);
    EXPECT_NE(attn_graph.getNode("layer0_gdn_proj"), nullptr);
    EXPECT_NE(attn_graph.getNode("layer0_short_conv"), nullptr);
    EXPECT_NE(attn_graph.getNode("layer0_gdn_recurrence"), nullptr);
    EXPECT_NE(attn_graph.getNode("layer0_gated_norm"), nullptr);
    EXPECT_NE(attn_graph.getNode("layer0_gdn_out_proj"), nullptr);
    // No output_gate or residual — FFN FusedResidualNorm handles residual
    EXPECT_EQ(attn_graph.getNode("layer0_attn_output_gate"), nullptr);
    EXPECT_EQ(attn_graph.getNode("layer0_attn_residual"), nullptr);
}

TEST_F(Qwen35GraphBuildTest, GDNAttentionGraph_StageTypes)
{
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    auto *proj = attn_graph.getNode("layer0_gdn_proj");
    ASSERT_NE(proj, nullptr);
    EXPECT_EQ(proj->stage->type(), ComputeStageType::GDN_PROJECTION);

    auto *conv = attn_graph.getNode("layer0_short_conv");
    ASSERT_NE(conv, nullptr);
    EXPECT_EQ(conv->stage->type(), ComputeStageType::SHORT_CONV1D);

    auto *rec = attn_graph.getNode("layer0_gdn_recurrence");
    ASSERT_NE(rec, nullptr);
    EXPECT_EQ(rec->stage->type(), ComputeStageType::GDN_RECURRENCE);

    auto *gnorm = attn_graph.getNode("layer0_gated_norm");
    ASSERT_NE(gnorm, nullptr);
    EXPECT_EQ(gnorm->stage->type(), ComputeStageType::GATED_RMS_NORM);

    // Output gate removed from GDN — only used in FA layers
    EXPECT_EQ(attn_graph.getNode("layer0_attn_output_gate"), nullptr);
}

TEST_F(Qwen35GraphBuildTest, GDNAttentionGraph_DependencyChain)
{
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    // Verify linear dependency chain
    auto verifyDep = [&](const std::string &node, const std::string &expected_dep)
    {
        auto *n = attn_graph.getNode(node);
        ASSERT_NE(n, nullptr) << "Node " << node << " missing";
        bool has_dep = std::find(n->dependencies.begin(), n->dependencies.end(),
                                 expected_dep) != n->dependencies.end();
        EXPECT_TRUE(has_dep) << node << " should depend on " << expected_dep;
    };

    verifyDep("layer0_gdn_proj", "layer0_attn_norm");
    verifyDep("layer0_short_conv", "layer0_gdn_proj");
    verifyDep("layer0_gdn_recurrence", "layer0_short_conv");
    verifyDep("layer0_gated_norm", "layer0_gdn_recurrence");
    verifyDep("layer0_gdn_out_proj", "layer0_gated_norm");
    // No output_gate or residual — chain ends at gdn_out_proj
}

TEST_F(Qwen35GraphBuildTest, GDNProjection_ZWeightIsAttnGate)
{
    // The Z projection weight must be attn_gate (in_proj_z), NOT ssm_norm
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    auto *proj_node = attn_graph.getNode("layer0_gdn_proj");
    ASSERT_NE(proj_node, nullptr);

    auto *proj_stage = dynamic_cast<GDNProjectionStage *>(proj_node->stage.get());
    ASSERT_NE(proj_stage, nullptr) << "Should be a GDNProjectionStage";

    const auto &params = proj_stage->getParams();

    // w_z must point to attn_gate weight, not ssm_norm
    EXPECT_EQ(params.w_z, layer_.attn_gate)
        << "Z projection weight should be attn_gate (in_proj_z), not ssm_norm";
    EXPECT_NE(params.w_z, layer_.ssm_norm)
        << "Z projection weight must NOT be ssm_norm (that's the GDN output norm gamma)";
}

TEST_F(Qwen35GraphBuildTest, GDNProjection_AllWeightsWired)
{
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    auto *proj_stage = dynamic_cast<GDNProjectionStage *>(
        attn_graph.getNode("layer0_gdn_proj")->stage.get());
    ASSERT_NE(proj_stage, nullptr);

    const auto &params = proj_stage->getParams();
    EXPECT_EQ(params.w_qkv, layer_.attn_qkv);
    EXPECT_EQ(params.w_z, layer_.attn_gate);
    EXPECT_EQ(params.w_a, layer_.ssm_alpha);
    EXPECT_EQ(params.w_b, layer_.ssm_beta);
}

/**
 * @brief Live request-batch conditions require serial-equivalent grouped GDN math.
 *
 * The live condition graph advances request-owned short-conv and recurrence
 * banks, so it must not enable speculative verifier state capture.  That state
 * ownership distinction must not disable decode-equivalent projection kernels:
 * its M=2 QKV/Z/alpha/beta rows are still publishable main-model state and must
 * be byte-identical to two ordinary M=1 decode projections.
 */
TEST_F(Qwen35GraphBuildTest, LiveMTPRequestBatchConditionUsesDecodeEquivalentGDNProjection)
{
    config_.mtp.enabled = true;
    config_.live_mtp_request_batch_condition = true;

    Qwen35Graph graph(config_, nullptr);
    const std::vector<int> request_lengths = {1, 1};
    ComputeGraph condition_graph = graph.buildAttentionGraph(
        layer_,
        buffers_,
        /*layer_idx=*/0,
        /*seq_len=*/1,
        /*batch_size=*/2,
        stub_cache_.get(),
        /*position_ids=*/nullptr,
        DeviceId::cpu(),
        &request_lengths);

    ComputeNode *projection_node = condition_graph.getNode("layer0_gdn_proj");
    ASSERT_NE(projection_node, nullptr);
    auto *projection = dynamic_cast<GDNProjectionStage *>(
        projection_node->stage.get());
    ASSERT_NE(projection, nullptr);
    EXPECT_TRUE(
        projection->getParams().force_decode_equivalent_verifier_prefill)
        << "Grouped live conditions must select the serial-row-equivalent GDN projection route";
}

/**
 * @brief Live request conditions must not reinterpret logical lengths as copy widths.
 *
 * The device row passed to a live condition contains absolute sequence lengths
 * such as `[17, 12]`.  Its full-attention KV append has captured width one and
 * must therefore use exact-shape publication, while the same logical row stays
 * available to recurrent state and terminal-logit selection elsewhere in the
 * declarative graph.
 */
TEST_F(Qwen35GraphBuildTest, LiveMTPRequestBatchConditionUsesExactShapeKVAppend)
{
    config_.mtp.enabled = true;
    config_.live_mtp_request_batch_condition = true;

    Qwen35Graph graph(config_, nullptr);
    const size_t d = static_cast<size_t>(config_.d_model);
    const size_t q_dim =
        static_cast<size_t>(config_.n_heads * config_.head_dim);
    const size_t kv_dim =
        static_cast<size_t>(config_.n_kv_heads * config_.head_dim);
    constexpr int request_count = 2;
    constexpr int query_rows = 1;
    constexpr int total_rows = request_count * query_rows;

    auto attn_norm = TestTensorFactory::createFP32Ones({d});
    auto wq = TestTensorFactory::createFP32Random({q_dim * 2, d});
    auto wk = TestTensorFactory::createFP32Random({kv_dim, d});
    auto wv = TestTensorFactory::createFP32Random({kv_dim, d});
    auto wo = TestTensorFactory::createFP32Random({d, q_dim});
    LayerWeights fa_layer;
    fa_layer.attn_norm = attn_norm.get();
    fa_layer.wq = wq.get();
    fa_layer.wk = wk.get();
    fa_layer.wv = wv.get();
    fa_layer.wo = wo.get();

    ActivationBuffers fa_buffers;
    auto hidden = TestTensorFactory::createFP32({total_rows, d});
    auto residual = TestTensorFactory::createFP32({total_rows, d});
    auto normalized = TestTensorFactory::createFP32({total_rows, d});
    auto fa_q_raw = TestTensorFactory::createFP32({total_rows, q_dim * 2});
    auto fa_gate = TestTensorFactory::createFP32({total_rows, q_dim});
    auto q = TestTensorFactory::createFP32({total_rows, q_dim});
    auto k = TestTensorFactory::createFP32({total_rows, kv_dim});
    auto v = TestTensorFactory::createFP32({total_rows, kv_dim});
    auto attn_output = TestTensorFactory::createFP32({total_rows, q_dim});
    auto attn_proj = TestTensorFactory::createFP32({total_rows, d});
    fa_buffers.current_hidden = hidden.get();
    fa_buffers.residual = residual.get();
    fa_buffers.normalized = normalized.get();
    fa_buffers.Q = q.get();
    fa_buffers.K = k.get();
    fa_buffers.V = v.get();
    fa_buffers.attn_output = attn_output.get();
    fa_buffers.attn_proj = attn_proj.get();
    fa_buffers.extensions[BufferId::FA_Q_RAW] = fa_q_raw.get();
    fa_buffers.extensions[BufferId::FA_GATE] = fa_gate.get();

    const std::vector<int> logical_lengths_host = {17, 12};
    const std::array<int32_t, 2> logical_lengths_device_sentinel = {17, 12};
    ComputeGraph condition_graph = graph.buildAttentionGraph(
        fa_layer,
        fa_buffers,
        /*layer_idx=*/3,
        /*seq_len=*/query_rows,
        /*batch_size=*/request_count,
        stub_cache_.get(),
        /*position_ids=*/nullptr,
        DeviceId::cpu(),
        &logical_lengths_host,
        /*position_ids_device=*/nullptr,
        logical_lengths_device_sentinel.data());

    ComputeNode *append_node = condition_graph.getNode("layer3_kv_append");
    ASSERT_NE(append_node, nullptr);
    auto *append = dynamic_cast<KVCacheAppendStage *>(append_node->stage.get());
    ASSERT_NE(append, nullptr);
    EXPECT_EQ(append->getParams().seq_len, 1);
    EXPECT_EQ(append->getParams().batch_size, 2);
    EXPECT_EQ(append->getParams().request_sequence_lengths_device, nullptr)
        << "Absolute live sequence lengths must never become captured KV copy widths";
    EXPECT_EQ(
        append->getParams().append_semantics,
        KVCacheAppendSemantics::Standard)
        << "A live main-model condition is not a speculative verifier append";
}

TEST_F(Qwen35GraphBuildTest, HybridPPFullAttentionUsesGlobalLayerIdsForCacheStages)
{
    /*
     * Regression for LocalPP Qwen3.5/Qwen3.6 hybrid caches.  A PP stage such as
     * [20, 64) owns a hybrid cache whose layer map starts at global layer 20.
     * The graph must pass global FA layer ids (for example 43) into that cache;
     * passing a PP-local id (23) lets the cache subtract first_layer_index again
     * and aliases layer 43 onto layer 23's compressed KV slot.
     */
    GraphConfig pp_config = config_;
    pp_config.pp_layer_offset = 20;
    pp_config.n_layers = 44;
    pp_config.total_n_layers = 64;
    pp_config.layer_types.clear();
    pp_config.layer_types.reserve(static_cast<size_t>(pp_config.n_layers));
    for (int global_layer = pp_config.pp_layer_offset;
         global_layer < pp_config.pp_layer_offset + pp_config.n_layers;
         ++global_layer)
    {
        pp_config.layer_types.push_back((global_layer % 4 == 3) ? "full_attention" : "gdn");
    }

    Qwen35Graph graph(pp_config, nullptr);
    StubHybridKVCache cache(pp_config);

    const size_t d = static_cast<size_t>(pp_config.d_model);
    const size_t q_dim = static_cast<size_t>(pp_config.n_heads * pp_config.head_dim);
    const size_t kv_dim = static_cast<size_t>(pp_config.n_kv_heads * pp_config.head_dim);
    constexpr int seq_len = 2;

    auto attn_norm = TestTensorFactory::createFP32Ones({d});
    auto wq = TestTensorFactory::createFP32Random({q_dim * 2, d});
    auto wk = TestTensorFactory::createFP32Random({kv_dim, d});
    auto wv = TestTensorFactory::createFP32Random({kv_dim, d});
    auto wo = TestTensorFactory::createFP32Random({d, q_dim});

    LayerWeights fa_layer;
    fa_layer.attn_norm = attn_norm.get();
    fa_layer.wq = wq.get();
    fa_layer.wk = wk.get();
    fa_layer.wv = wv.get();
    fa_layer.wo = wo.get();

    ActivationBuffers fa_buffers;
    auto hidden = TestTensorFactory::createFP32({seq_len, d});
    auto residual = TestTensorFactory::createFP32({seq_len, d});
    auto normalized = TestTensorFactory::createFP32({seq_len, d});
    auto fa_q_raw = TestTensorFactory::createFP32({seq_len, q_dim * 2});
    auto fa_gate = TestTensorFactory::createFP32({seq_len, q_dim});
    auto q = TestTensorFactory::createFP32({seq_len, q_dim});
    auto k = TestTensorFactory::createFP32({seq_len, kv_dim});
    auto v = TestTensorFactory::createFP32({seq_len, kv_dim});
    auto attn_output = TestTensorFactory::createFP32({seq_len, q_dim});
    auto attn_proj = TestTensorFactory::createFP32({seq_len, d});

    fa_buffers.current_hidden = hidden.get();
    fa_buffers.residual = residual.get();
    fa_buffers.normalized = normalized.get();
    fa_buffers.Q = q.get();
    fa_buffers.K = k.get();
    fa_buffers.V = v.get();
    fa_buffers.attn_output = attn_output.get();
    fa_buffers.attn_proj = attn_proj.get();
    fa_buffers.extensions[BufferId::FA_Q_RAW] = fa_q_raw.get();
    fa_buffers.extensions[BufferId::FA_GATE] = fa_gate.get();

    int position_ids[seq_len] = {0, 1};
    ComputeGraph attn_graph = graph.buildAttentionGraph(
        fa_layer,
        fa_buffers,
        /*layer_idx=*/43,
        /*seq_len=*/seq_len,
        /*batch_size=*/1,
        &cache,
        position_ids,
        DeviceId::cpu(),
        /*sequence_lengths=*/nullptr,
        /*position_ids_device=*/nullptr);

    EXPECT_NE(std::find(cache.queried_cache_layers.begin(), cache.queried_cache_layers.end(), 43),
              cache.queried_cache_layers.end());
    EXPECT_EQ(std::find(cache.queried_cache_layers.begin(), cache.queried_cache_layers.end(), 23),
              cache.queried_cache_layers.end());

    auto expectStageLayer = [&](const char *node_name)
    {
        auto *node = attn_graph.getNode(node_name);
        ASSERT_NE(node, nullptr) << node_name;
        const auto &dump = node->stage->getDumpInfo();
        auto it = std::find_if(dump.scalars.begin(), dump.scalars.end(),
                               [](const StageDumpInfo::ScalarParam &scalar)
                               {
                                   return std::strcmp(scalar.name, "layer_idx") == 0;
                               });
        ASSERT_NE(it, dump.scalars.end()) << node_name << " did not expose layer_idx";
        EXPECT_EQ(static_cast<int>(it->value), 43) << node_name;
    };

    expectStageLayer("layer43_kv_append");
    expectStageLayer("layer43_attention");
}

TEST_F(Qwen35GraphBuildTest, OutputGate_NotUsedInGDNLayers)
{
    // GDN layers do NOT use an attention output gate — only FA layers do.
    // The gated RMSNorm stage handles the equivalent gating in GDN.
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    // Should NOT have an output gate node in GDN layers
    EXPECT_EQ(attn_graph.getNode("layer0_attn_output_gate"), nullptr)
        << "GDN layers should NOT have an AttentionOutputGateStage";

    // Should NOT have a separate gate projection GEMM node
    EXPECT_EQ(attn_graph.getNode("layer0_attn_gate_proj"), nullptr)
        << "GDN layers should NOT have a separate gate projection GEMM";
}

TEST_F(Qwen35GraphBuildTest, ShortConv_UsesInterfaceKernel)
{
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    auto *conv_stage = dynamic_cast<ShortConv1dStage *>(
        attn_graph.getNode("layer0_short_conv")->stage.get());
    ASSERT_NE(conv_stage, nullptr);

    // The kernel pointer should be non-null (interface-typed)
    EXPECT_NE(conv_stage->getParams().kernel, nullptr)
        << "ShortConv1dStage should have a kernel instance";
}

TEST_F(Qwen35GraphBuildTest, GDNRecurrence_UsesInterfaceKernel)
{
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    auto *rec_stage = dynamic_cast<GDNRecurrenceStage *>(
        attn_graph.getNode("layer0_gdn_recurrence")->stage.get());
    ASSERT_NE(rec_stage, nullptr);

    EXPECT_NE(rec_stage->getParams().kernel, nullptr)
        << "GDNRecurrenceStage should have a kernel instance";
}

TEST_F(Qwen35GraphBuildTest, GDNRecurrence_DKConsistentWithState)
{
    // d_k calculation should be consistent between state allocation
    // and stage parameter wiring
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    auto *rec_stage = dynamic_cast<GDNRecurrenceStage *>(
        attn_graph.getNode("layer0_gdn_recurrence")->stage.get());
    ASSERT_NE(rec_stage, nullptr);

    const auto &params = rec_stage->getParams();

    // d_k = d_v = gdn_state_size
    // n_heads = n_v_heads (gdn_time_step_rank), n_k_heads = gdn_group_count
    // inner=128, n_v_heads=8, n_k_heads=4, d_v=16, d_k=16
    EXPECT_EQ(params.d_k, 16) << "d_k should equal d_v (gdn_state_size)";
    EXPECT_EQ(params.d_v, 16) << "d_v should be gdn_state_size";
    EXPECT_EQ(params.n_heads, 8) << "n_heads should be n_v_heads (gdn_time_step_rank)";
    EXPECT_EQ(params.n_k_heads, 4) << "n_k_heads should be gdn_group_count";
}

TEST_F(Qwen35GraphBuildTest, IsGDNLayer_DispatchesCorrectly)
{
    Qwen35Graph graph(config_, nullptr);

    // Layer 0 = GDN: should produce GDN graph (has gdn_proj)
    ComputeGraph gdn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());
    EXPECT_NE(gdn_graph.getNode("layer0_gdn_proj"), nullptr)
        << "Layer 0 should produce GDN graph";

    // Layer 3 = FA: should NOT produce GDN graph
    // (We can't fully test FA without KV cache, but we can verify
    //  it doesn't have GDN-specific nodes)
    LayerWeights fa_layer;
    fa_layer.attn_norm = norm_weight_.get();
    fa_layer.wq = TestTensorFactory::createFP32Random({64, 64}).release();
    fa_layer.wk = TestTensorFactory::createFP32Random({32, 64}).release();
    fa_layer.wv = TestTensorFactory::createFP32Random({32, 64}).release();
    fa_layer.wo = TestTensorFactory::createFP32Random({64, 64}).release();

    ComputeGraph fa_graph = graph.buildAttentionGraph(
        fa_layer, buffers_, 3, 2, 1, nullptr, nullptr, DeviceId::cpu());
    EXPECT_EQ(fa_graph.getNode("layer3_gdn_proj"), nullptr)
        << "Layer 3 (FA) should NOT have GDN projection";

    // Clean up manually allocated tensors
    delete fa_layer.wq;
    delete fa_layer.wk;
    delete fa_layer.wv;
    delete fa_layer.wo;
}

TEST_F(Qwen35GraphBuildTest, GatedNorm_UsesCorrectWeightAndBuffers)
{
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    auto *gnorm_stage = dynamic_cast<GatedRMSNormStage *>(
        attn_graph.getNode("layer0_gated_norm")->stage.get());
    ASSERT_NE(gnorm_stage, nullptr);

    const auto &params = gnorm_stage->getParams();

    // Gated norm gamma should be ssm_norm (the GDN output normalization weight)
    EXPECT_EQ(params.gamma, layer_.ssm_norm)
        << "Gated RMSNorm gamma should be ssm_norm weight";

    // Gate should be the Z buffer (gdn_z)
    EXPECT_EQ(params.gate, buffers_.get(BufferId::GDN_Z))
        << "Gated RMSNorm gate should be gdn_z buffer";
}

// ============================================================================
// Regression: attn_output buffer must be max(local_qkv_dim, gdn_inner_size)
// Bug: attn_output was sized as local_qkv_dim (FA dimension), which is smaller
// than gdn_inner_size when the model has more GDN heads than FA heads.
// GatedRMSNorm reads the buffer column count to determine how many groups to
// process, so an undersized buffer caused it to skip heads, leaving garbage
// in the output that produced NaN via Q8_1 FP16 overflow in gdn_out_proj.
// ============================================================================

TEST_F(Qwen35GraphBuildTest, ResolverConfig_AttnOutputDim_IsMaxOfFAAndGDN)
{
    // The existing fixture has: n_heads=4, head_dim=16, gdn_inner=128
    // Without TP: local_qkv_dim = 4*16=64, gdn_inner=128
    // attn_output_dim must be max(64, 128) = 128
    Qwen35Graph graph(config_, nullptr);
    auto resolver_config = graph.getResolverConfig(/*seq_len=*/2);

    auto it = resolver_config.custom_formulas.find("attn_output_dim");
    ASSERT_NE(it, resolver_config.custom_formulas.end())
        << "attn_output_dim must be defined in resolver custom formulas";

    const size_t local_qkv_dim = static_cast<size_t>(config_.n_heads * config_.head_dim);
    const size_t gdn_inner = static_cast<size_t>(config_.gdn.inner_size);
    const size_t expected = std::max(local_qkv_dim, gdn_inner);

    EXPECT_EQ(it->second, expected)
        << "attn_output_dim should be max(local_qkv_dim=" << local_qkv_dim
        << ", gdn_inner=" << gdn_inner << ") = " << expected;
}

TEST(Test__Qwen35Schema, ResolverConfig_AttnOutputDim_WithTP)
{
    // Regression test for the exact bug: with 2-way TP,
    // local_n_heads is halved but gdn_inner_size is also halved,
    // and gdn_inner > local_qkv_dim. The buffer must accommodate both.
    //
    // Qwen3.5-4B dimensions: n_heads=20, head_dim=128, gdn_inner=4096,
    // gdn_group_count=16, gdn_time_step_rank=32, gdn_state_size=64
    // With TP=2: local_n_heads=10, local_qkv_dim=1280, local_gdn_inner=2048
    GraphConfig config;
    config.n_layers = 4;
    config.d_model = 2560;
    config.n_heads = 20;
    config.n_kv_heads = 4;
    config.head_dim = 128;
    config.d_ff = 8960;
    config.vocab_size = 248320;
    config.rms_norm_eps = 1e-6f;
    config.rope_theta = 10000.0f;
    config.default_device = DeviceId::cpu();
    config.max_seq_len = 2048;
    config.gdn.conv_kernel_size = 4;
    config.gdn.state_size = 64;
    config.gdn.inner_size = 4096;
    config.gdn.group_count = 16;
    config.gdn.time_step_rank = 32;
    config.gdn.full_attention_interval = 4;
    config.layer_types = {"gdn", "gdn", "gdn", "full_attention"};

    // Simulate 2-way TP: halve the local head count
    config.qkv_column_parallel = true;
    config.local_n_heads = 10;  // 20 / 2

    Qwen35Graph graph(config, nullptr);
    auto resolver_config = graph.getResolverConfig(/*seq_len=*/1);

    auto it = resolver_config.custom_formulas.find("attn_output_dim");
    ASSERT_NE(it, resolver_config.custom_formulas.end())
        << "attn_output_dim must be defined in resolver custom formulas";

    // local_qkv_dim = 10 * 128 = 1280
    // gdn_inner (TP-local) = 4096 * (10/20) = 2048
    // attn_output_dim = max(1280, 2048) = 2048
    EXPECT_GE(it->second, static_cast<size_t>(2048))
        << "attn_output_dim must be at least gdn_inner_size (2048) with TP=2, "
           "not just local_qkv_dim (1280). Without this, GatedRMSNorm skips "
           "heads beyond the FA buffer boundary, producing garbage in gdn_out_proj.";

    EXPECT_GE(it->second, static_cast<size_t>(1280))
        << "attn_output_dim must also accommodate FA local_qkv_dim";
}

/**
 * @brief Local vocabulary shards retain a complete condition/verifier output bank.
 *
 * The restored-prefix MTP condition graph binds gathered logits even when its
 * participants share one rank. Storage ownership follows the output layout,
 * not the presence of a GlobalTP collective. This device-free test checks the
 * production resolver for all backends and retained depths without inference.
 */
TEST_F(Qwen35GraphBuildTest, ShardedMTPGatherCapacityIsIndependentOfRankScope)
{
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0), DeviceId::rocm(0)})
    for (const int degree : {2, 4, 8})
    for (const int depth : {1, 3, 15})
    for (const bool global : {false, true})
    for (const bool enabled : {false, true})
    for (const auto policy : {MTPTerminalHeadPolicy::VocabularySharded,
                              MTPTerminalHeadPolicy::MirroredFullVocabulary})
    {
        SCOPED_TRACE(device.toString() + "/" + std::to_string(degree) + "/" +
                     std::to_string(depth) + "/" + std::to_string(global) + "/" + std::to_string(enabled));
        MockLocalTPContext local_tp;
        std::vector<GlobalDeviceAddress> devices;
        for (int index = 0; index < degree; ++index)
            devices.push_back(device.is_cuda() ? GlobalDeviceAddress::cuda(index) :
                device.is_rocm() ? GlobalDeviceAddress::rocm(index) : GlobalDeviceAddress::cpu(index));
        local_tp.setDevices(std::move(devices));
        config_.default_device = device;
        config_.tp_ctx = global ? nullptr : &local_tp;
        config_.lm_head_column_parallel = true;
        config_.vocab_size = 256;
        config_.vocab_local = config_.vocab_size / degree;
        config_.mtp.enabled = enabled;
        config_.mtp.draft_tokens = depth;
        config_.mtp.graph_capacity_draft_tokens = depth;
        config_.mtp.terminal_head_policy = policy;

        const auto mpi = std::make_shared<MockMPIContext>(0, global ? degree : 1);
        const auto resolver = Qwen35Graph(config_, mpi).getResolverConfig(1);
        const bool sharded = policy == MTPTerminalHeadPolicy::VocabularySharded;
        EXPECT_EQ(resolver.custom_formulas.at("mtp_gather_rows"),
                  sharded ? static_cast<size_t>(resolveMTPMaxTargetQueryRows(config_.mtp)) : 1u);
        EXPECT_EQ(resolver.custom_formulas.at("mtp_gather_vocab"),
                  sharded ? static_cast<size_t>(config_.vocab_size) : 1u);
    }
}

/**
 * @brief A full-width decode arena must not inherit the participant's TP head offset.
 *
 * The second and later TP participants once combined their nonzero prefill
 * head start with the full decode head count.  This is an invalid GDN interval
 * and prevented graph construction before any inference could run.
 */
TEST_F(Qwen35GraphBuildTest, PhaseSplitDenseDecodeUsesFullGDNResolverGeometryOnEveryTPRank)
{
    config_.n_kv_heads = 4;
    config_.qkv_column_parallel = true;
    config_.dense_tp_enabled = true;
    config_.local_n_heads = 1;
    config_.local_n_kv_heads = 1;

    for (int rank = 0; rank < config_.n_heads; ++rank)
    {
        SCOPED_TRACE(rank);
        config_.head_start = rank;

        // Prefill remains dependency-closed and TP-local.
        config_.dense_tp_decode_replicated = false;
        const auto sharded = Qwen35Graph(config_, nullptr).getResolverConfig(1);
        EXPECT_EQ(sharded.custom_formulas.at("gdn_inner_size"), 32u);
        EXPECT_EQ(sharded.custom_formulas.at("gdn_time_step_rank"), 2u);

        // The same participant's retained decode graph needs complete GDN
        // dimensions, independent of the shard's global start offset.
        config_.dense_tp_decode_replicated = true;
        const auto replicated = Qwen35Graph(config_, nullptr).getResolverConfig(1);
        EXPECT_EQ(replicated.local_n_heads, config_.n_heads);
        EXPECT_EQ(replicated.custom_formulas.at("gdn_inner_size"), 128u);
        EXPECT_EQ(replicated.custom_formulas.at("gdn_time_step_rank"), 8u);
    }
}

/**
 * @brief Full decode reservation must not widen the sharded prefill gate.
 *
 * The same retained activation backing serves the actual phase-split production
 * builders. Raw context, split gate and gated context must publish one identical
 * live extent even when the shared GDN/decode arena is wider than both phases.
 */
TEST_F(Qwen35GraphBuildTest, PhaseSplitFAGateUsesActualHeadsInsteadOfRetainedCapacity)
{
    // The sharded prefill hands full KV state to replicated decode through
    // the same explicit CPU LocalTP domain as production.
    MockLocalTPContext local_tp;
    local_tp.setDevices({GlobalDeviceAddress::cpu(0), GlobalDeviceAddress::cpu(1)});
    local_tp.setBackend(CollectiveBackendType::HOST);
    config_.tp_ctx = &local_tp;
    config_.qkv_column_parallel = true;
    config_.dense_tp_enabled = true;
    config_.dense_tp_decode_replicated = true;
    config_.local_n_heads = 2;
    config_.local_n_kv_heads = 1;
    constexpr size_t capacity_rows = 5;
    const size_t d = static_cast<size_t>(config_.d_model);
    const size_t capacity_columns = static_cast<size_t>(config_.gdn.inner_size);
    Qwen35Graph builder(config_, nullptr);
    ModelWeightBindings decode_source;
    // Construction-only source declaration, as in the existing phase-split
    // fixtures. Each phase below supplies its actual shaped raw FA weights.
    decode_source.get_layer_weights = [](int) { return LayerWeightBindings{}; };
    builder.setDecodeReplicatedDenseWeightBindings(decode_source);
    EXPECT_EQ(builder.getResolverConfig(3).local_n_heads, config_.n_heads);

    auto hidden = TestTensorFactory::createFP32({capacity_rows, d});
    auto normalized = TestTensorFactory::createFP32({capacity_rows, d});
    auto q_raw = TestTensorFactory::createFP32({capacity_rows, capacity_columns * 2});
    auto gate = TestTensorFactory::createFP32({capacity_rows, capacity_columns});
    auto q = TestTensorFactory::createFP32({capacity_rows, capacity_columns});
    auto k = TestTensorFactory::createFP32({capacity_rows, capacity_columns});
    auto v = TestTensorFactory::createFP32({capacity_rows, capacity_columns});
    const size_t full_kv_width = static_cast<size_t>(config_.n_kv_heads * config_.head_dim);
    auto k_full = TestTensorFactory::createFP32({capacity_rows, full_kv_width});
    auto v_full = TestTensorFactory::createFP32({capacity_rows, full_kv_width});
    auto context = TestTensorFactory::createFP32({capacity_rows, capacity_columns});
    auto projected = TestTensorFactory::createFP32({capacity_rows, d});
    ActivationBuffers buffers;
    buffers.current_hidden = hidden.get();
    buffers.normalized = normalized.get();
    buffers.Q = q.get();
    buffers.K = k.get();
    buffers.V = v.get();
    buffers.K_full_prefill = k_full.get();
    buffers.V_full_prefill = v_full.get();
    buffers.attn_output = context.get();
    buffers.attn_proj = projected.get();
    buffers.extensions[BufferId::FA_Q_RAW] = q_raw.get();
    buffers.extensions[BufferId::FA_GATE] = gate.get();

    for (const bool decode : {false, true})
    {
        SCOPED_TRACE(decode ? "full decode" : "sharded prefill");
        const int rows = decode ? 1 : 3;
        const int heads = decode ? config_.n_heads : config_.local_n_heads;
        const int kv_heads = decode ? config_.n_kv_heads : config_.local_n_kv_heads;
        const size_t width = static_cast<size_t>(heads * config_.head_dim);
        const size_t kv_width = static_cast<size_t>(kv_heads * config_.head_dim);
        auto wq = TestTensorFactory::createFP32({width * 2, d});
        auto wk = TestTensorFactory::createFP32({kv_width, d});
        auto wv = TestTensorFactory::createFP32({kv_width, d});
        auto wo = TestTensorFactory::createFP32({d, width});
        LayerWeights layer;
        layer.attn_norm = norm_weight_.get();
        layer.wq = wq.get();
        layer.wk = wk.get();
        layer.wv = wv.get();
        layer.wo = wo.get();

        auto graph = builder.buildAttentionGraph(layer, buffers, 3, rows, 1,
                                                 stub_cache_.get(), nullptr, DeviceId::cpu());
        EXPECT_EQ(graph.getNode("layer3_tp_kv_state_allgather") != nullptr, !decode);
        const auto *gate_node = graph.getNode("layer3_attn_output_gate");
        const auto *split_node = graph.getNode("layer3_q_gate_split");
        const auto *context_node = graph.getNode("layer3_attention");
        ASSERT_NE(gate_node, nullptr);
        ASSERT_NE(split_node, nullptr);
        ASSERT_NE(context_node, nullptr);
        const auto *gate_stage = dynamic_cast<const AttentionOutputGateStage *>(gate_node->stage.get());
        ASSERT_NE(gate_stage, nullptr);
        EXPECT_EQ(gate_stage->getParams().feature_dim, static_cast<int>(width));
        EXPECT_LT(width, capacity_columns);
        const auto gated_dump = gate_stage->buildDumpInfoImpl();
        const auto split_dump = split_node->stage->getDumpInfo();
        const auto raw_dump = context_node->stage->getDumpInfo();
        ASSERT_EQ(gated_dump.outputs.size(), 1u);
        ASSERT_EQ(split_dump.outputs.size(), 2u);
        ASSERT_GE(raw_dump.outputs.size(), 1u);
        for (const auto *entry : {&gated_dump.outputs[0], &split_dump.outputs[1], &raw_dump.outputs[0]})
        {
            EXPECT_EQ(entry->rows, static_cast<size_t>(rows));
            EXPECT_EQ(entry->cols, width);
            EXPECT_EQ(entry->byte_size, static_cast<size_t>(rows) * width * sizeof(float));
        }
    }
}

/**
 * @brief A replicated MTP predictor reserves full sidecar buffers without
 *        widening the tensor-parallel main graph.
 */
TEST(Test__Qwen35Schema, ResolverConfig_ReplicatedMTPSidecarHasIndependentFullGeometry)
{
    GraphConfig config;
    config.n_layers = 4;
    config.d_model = 2560;
    config.n_heads = 20;
    config.n_kv_heads = 4;
    config.head_dim = 128;
    config.d_ff = 8960;
    config.d_ff_local = 4480;
    config.vocab_size = 248320;
    config.vocab_local = 124160;
    config.default_device = DeviceId::cpu();
    config.max_seq_len = 2048;
    config.qkv_column_parallel = true;
    config.ffn_column_parallel = true;
    config.dense_tp_enabled = true;
    config.local_n_heads = 10;
    config.local_n_kv_heads = 2;
    config.mtp.enabled = true;
    config.mtp.sidecar_dense_policy =
        MTPSidecarDensePolicy::ReplicatedPerParticipant;
    config.tp_config = std::make_shared<TensorParallelConfig>(
        TensorParallelConfig::equalSplit(
            /*world_size=*/2,
            config.n_heads,
            config.n_kv_heads,
            config.d_ff,
            config.vocab_size));
    config.gdn.conv_kernel_size = 4;
    config.gdn.state_size = 64;
    config.gdn.inner_size = 4096;
    config.gdn.group_count = 16;
    config.gdn.time_step_rank = 32;
    config.gdn.full_attention_interval = 4;
    config.layer_types = {"gdn", "gdn", "gdn", "full_attention"};

    Qwen35Graph graph(config, nullptr);
    const auto resolver = graph.getResolverConfig(/*seq_len=*/18);

    EXPECT_EQ(resolver.local_n_heads, 10)
        << "main prefill geometry must remain TP-local";
    EXPECT_EQ(resolver.local_n_kv_heads, 2)
        << "main prefill KV geometry must remain TP-local";
    EXPECT_EQ(resolver.local_d_ff, 4480)
        << "main prefill FFN geometry must remain TP-local";
    EXPECT_EQ(resolver.custom_formulas.at("mtp_q_dim"), 2560u);
    EXPECT_EQ(resolver.custom_formulas.at("mtp_kv_dim"), 512u);
    EXPECT_EQ(resolver.custom_formulas.at("mtp_fa_q_full_dim"), 5120u);
    EXPECT_EQ(resolver.custom_formulas.at("mtp_attn_output_dim"), 2560u);
    EXPECT_EQ(resolver.custom_formulas.at("mtp_d_ff"), 8960u);

    const Qwen35SchemaFactory factory;
    const auto requirements =
        BufferAllocator::resolveLayerBuffers(factory.createSchema(), resolver);
    const auto find_buffer = [&](std::string_view name) -> const BufferDescriptor *
    {
        const auto it = std::find_if(
            requirements.buffers.begin(),
            requirements.buffers.end(),
            [&](const BufferDescriptor &buffer)
            {
                return buffer.name == name;
            });
        return it == requirements.buffers.end() ? nullptr : &*it;
    };
    const auto *mtp_k = find_buffer("mtp_k");
    const auto *main_k = find_buffer("K");
    ASSERT_NE(mtp_k, nullptr);
    ASSERT_NE(main_k, nullptr);
    EXPECT_EQ(mtp_k->shape[1], 512u);
    EXPECT_EQ(main_k->shape[1], 256u);
}

TEST_F(Qwen35GraphBuildTest, GDNOutProj_KDimMatchesGDNInner)
{
    // The GEMM K dimension comes from ssm_out weight shape[1], which must
    // equal gdn_inner_size. The attn_output buffer (A input) must have at
    // least K valid elements per row for the GEMV to read valid data.
    Qwen35Graph graph(config_, nullptr);

    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, 0, 2, 1, stub_cache_.get(), nullptr, DeviceId::cpu());

    auto *gemm_node = attn_graph.getNode("layer0_gdn_out_proj");
    ASSERT_NE(gemm_node, nullptr);

    auto *gemm_stage = dynamic_cast<GEMMStage *>(gemm_node->stage.get());
    ASSERT_NE(gemm_stage, nullptr);

    const auto &params = gemm_stage->getParams();

    // K must equal gdn_inner_size (weight shape[1])
    EXPECT_EQ(params.k, config_.gdn.inner_size)
        << "gdn_out_proj K dimension must match gdn_inner_size, not local_qkv_dim";

    // N must equal d_model (weight shape[0])
    EXPECT_EQ(params.n, config_.d_model)
        << "gdn_out_proj N dimension must be d_model";
}

// ============================================================================
// GDN State Reset Tests
// ============================================================================

TEST_F(Qwen35GraphBuildTest, ResetState_DoesNotCrash)
{
    Qwen35Graph graph(config_, nullptr);

    // Should be safe to call immediately after construction
    EXPECT_NO_THROW(graph.resetState());
}

TEST_F(Qwen35GraphBuildTest, ResetState_Idempotent)
{
    Qwen35Graph graph(config_, nullptr);

    // Calling multiple times should be safe
    EXPECT_NO_THROW(graph.resetState());
    EXPECT_NO_THROW(graph.resetState());
    EXPECT_NO_THROW(graph.resetState());
}

TEST_F(Qwen35GraphBuildTest, ResetState_SafeAfterGraphBuild)
{
    Qwen35Graph graph(config_, nullptr);

    // Build a GDN attention graph (this internally uses conv/recurrence state)
    ComputeGraph attn_graph = graph.buildAttentionGraph(
        layer_, buffers_, /*layer_idx=*/0, /*seq_len=*/2,
        /*batch_size=*/1, /*kv_cache=*/stub_cache_.get(), /*position_ids=*/nullptr,
        DeviceId::cpu());
    ASSERT_GT(attn_graph.size(), 0u);

    // Reset state after building — should be safe
    EXPECT_NO_THROW(graph.resetState());

    // Should be able to build another graph after reset
    ComputeGraph attn_graph2 = graph.buildAttentionGraph(
        layer_, buffers_, /*layer_idx=*/0, /*seq_len=*/2,
        /*batch_size=*/1, /*kv_cache=*/stub_cache_.get(), /*position_ids=*/nullptr,
        DeviceId::cpu());
    EXPECT_GT(attn_graph2.size(), 0u);
}

TEST(Test__IGraphBuilder_ResetState, DefaultImplementation_IsNoOp)
{
    // IGraphBuilder::resetState() has a default no-op implementation.
    // Non-GDN models (like Qwen2) should just call the base version without issue.
    GraphConfig config;
    config.n_layers = 2;
    config.d_model = 64;
    config.n_heads = 4;
    config.n_kv_heads = 2;
    config.head_dim = 16;
    config.d_ff = 128;
    config.vocab_size = 1000;

    // Qwen35Graph with NO GDN config → hasGDN() returns false,
    // ensureGDNStates() is a no-op, states are empty
    Qwen35Graph graph(config, nullptr);
    EXPECT_NO_THROW(graph.resetState());
}

/** @test A QFN-only diagnostic selection cannot change ordinary Qwen GDN projection arithmetic. */
TEST_F(Qwen35GraphBuildTest, QFNOutputPolicyCannotAlterOrdinaryGDNGraph)
{
    qwen4exp::updateGraphExtension(config_, [](auto &ext) {
        ext.gdn_output_activation = QuantizedActivationOperandPrecision::TwoTermQ8;
    });
    ASSERT_EQ(qwen4exp::config(config_), nullptr);
    Qwen35Graph builder(config_, nullptr);
    auto graph = builder.buildAttentionGraph(layer_, buffers_, 0, 2, 1,
        stub_cache_.get(), nullptr, DeviceId::cpu());
    const auto *output = graph.getNode("layer0_gdn_out_proj");
    ASSERT_NE(output, nullptr);
    const auto *stage = dynamic_cast<const GEMMStage *>(output->stage.get());
    ASSERT_NE(stage, nullptr);
    EXPECT_EQ(stage->getParams().quantized_operand_precision, QuantizedActivationOperandPrecision::SingleQ8);
    EXPECT_EQ(stage->getParams().B, ssm_out_weight_.get());
    EXPECT_EQ(stage->getParams().k, config_.gdn.inner_size);
    EXPECT_EQ(stage->getParams().n, config_.d_model);
    EXPECT_EQ(stage->getParams().alpha, 1.0f);
    EXPECT_EQ(stage->getParams().beta, 0.0f);
}
