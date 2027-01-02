/**
 * @file Test__ModelMemoryProfile.cpp
 * @brief Unit coverage for GGUF-to-planning model memory profiles.
 *
 * These tests validate tensor inventory extraction, layer ownership parsing,
 * serialization, and preservation of GGUF quantization names used by downstream
 * memory estimators.
 * Malformed length/count/trailer cases must fail before allocating an invented
 * tensor directory; metadata publication consumes one exact versioned payload.
 */
#include <gtest/gtest.h>
#include "planning/ModelMemoryProfile.h"
#include "models/deepseek4/DeepSeekV4PlanningGeometry.h"
#include "models/nemochonk/NemoChonkPlanningGeometry.h"
#include "models/qwen4exp/Qwen4ExpMemoryGeometry.h"
#include "loaders/ModelLoader.h"
#include "../models/qwen4exp/Qwen4ExpMetadataFixture.h"
#include <cstring>
#include <array>
#include <limits>
#include <string>
#include <vector>

using namespace llaminar2;

namespace
{

    /**
     * @brief Store one unsigned GGUF metadata scalar in the test model.
     * @param model Model receiving the metadata entry.
     * @param key Fully qualified GGUF metadata key.
     * @param value Unsigned value encoded with the GGUF UINT32 wire type.
     */
    void setUInt32Metadata(
        GGUFModel &model,
        const std::string &key,
        uint32_t value)
    {
        GGUFValue metadata;
        metadata.type = GGUFValueType::UINT32;
        metadata.data.resize(sizeof(value));
        std::memcpy(metadata.data.data(), &value, sizeof(value));
        model.metadata[key] = std::move(metadata);
    }

    // Helper: create a minimal GGUFModel resembling Qwen2.5-0.5B (2 layers only)
    // block_count is set to 2 to match the actual tensor count.
    // Tests that need 24 layers should use createTestModel(24).
    GGUFModel createTestModel(int num_layers = 2)
    {
        GGUFModel model;
        model.architecture = "qwen2";
        model.block_count = num_layers;
        model.embedding_length = 896;
        model.head_count = 14;
        model.head_count_kv = 2;
        model.key_length = 64;
        model.value_length = 64;
        model.vocab_size = 151936;
        model.context_length = 32768;

        // Add embedding tensor
        GGUFTensorInfo embd;
        embd.name = "token_embd.weight";
        embd.dimensions = {896, 151936};
        embd.type = GGUFTensorType::Q8_0;
        embd.size_bytes = 896ULL * 151936 * 34 / 32; // Q8_0: 34 bytes per 32 elements
        embd.offset = 0;
        model.tensors.push_back(embd);

        // Add output norm
        GGUFTensorInfo out_norm;
        out_norm.name = "output_norm.weight";
        out_norm.dimensions = {896};
        out_norm.type = GGUFTensorType::F32;
        out_norm.size_bytes = 896 * 4;
        out_norm.offset = 0;
        model.tensors.push_back(out_norm);

        // Add LM head (output.weight)
        GGUFTensorInfo lm_head;
        lm_head.name = "output.weight";
        lm_head.dimensions = {896, 151936};
        lm_head.type = GGUFTensorType::Q8_0;
        lm_head.size_bytes = 896ULL * 151936 * 34 / 32;
        lm_head.offset = 0;
        model.tensors.push_back(lm_head);

        // Add 'num_layers' layers worth of tensors
        for (int layer = 0; layer < num_layers; ++layer)
        {
            std::string prefix = "blk." + std::to_string(layer) + ".";

            // attn_q
            GGUFTensorInfo q;
            q.name = prefix + "attn_q.weight";
            q.dimensions = {896, 896};
            q.type = GGUFTensorType::Q8_0;
            q.size_bytes = 896ULL * 896 * 34 / 32;
            q.offset = 0;
            model.tensors.push_back(q);

            // attn_k
            GGUFTensorInfo k;
            k.name = prefix + "attn_k.weight";
            k.dimensions = {128, 896};
            k.type = GGUFTensorType::Q8_0;
            k.size_bytes = 128ULL * 896 * 34 / 32;
            k.offset = 0;
            model.tensors.push_back(k);

            // attn_v
            GGUFTensorInfo v;
            v.name = prefix + "attn_v.weight";
            v.dimensions = {128, 896};
            v.type = GGUFTensorType::Q8_0;
            v.size_bytes = 128ULL * 896 * 34 / 32;
            v.offset = 0;
            model.tensors.push_back(v);

            // attn_output
            GGUFTensorInfo wo;
            wo.name = prefix + "attn_output.weight";
            wo.dimensions = {896, 896};
            wo.type = GGUFTensorType::Q8_0;
            wo.size_bytes = 896ULL * 896 * 34 / 32;
            wo.offset = 0;
            model.tensors.push_back(wo);

            // ffn_gate
            GGUFTensorInfo gate;
            gate.name = prefix + "ffn_gate.weight";
            gate.dimensions = {4864, 896};
            gate.type = GGUFTensorType::Q8_0;
            gate.size_bytes = 4864ULL * 896 * 34 / 32;
            gate.offset = 0;
            model.tensors.push_back(gate);

            // ffn_up
            GGUFTensorInfo up;
            up.name = prefix + "ffn_up.weight";
            up.dimensions = {4864, 896};
            up.type = GGUFTensorType::Q8_0;
            up.size_bytes = 4864ULL * 896 * 34 / 32;
            up.offset = 0;
            model.tensors.push_back(up);

            // ffn_down
            GGUFTensorInfo down;
            down.name = prefix + "ffn_down.weight";
            down.dimensions = {896, 4864};
            down.type = GGUFTensorType::Q8_0;
            down.size_bytes = 896ULL * 4864 * 34 / 32;
            down.offset = 0;
            model.tensors.push_back(down);

            // attn_norm
            GGUFTensorInfo attn_norm;
            attn_norm.name = prefix + "attn_norm.weight";
            attn_norm.dimensions = {896};
            attn_norm.type = GGUFTensorType::F32;
            attn_norm.size_bytes = 896 * 4;
            attn_norm.offset = 0;
            model.tensors.push_back(attn_norm);

            // ffn_norm
            GGUFTensorInfo ffn_norm;
            ffn_norm.name = prefix + "ffn_norm.weight";
            ffn_norm.dimensions = {896};
            ffn_norm.type = GGUFTensorType::F32;
            ffn_norm.size_bytes = 896 * 4;
            ffn_norm.offset = 0;
            model.tensors.push_back(ffn_norm);
        }

        return model;
    }

    struct ExpectedGGUFTypeName
    {
        GGUFTensorType type;
        std::string name;
    };

    const std::vector<ExpectedGGUFTypeName> &supportedGGUFTypeNames()
    {
        static const std::vector<ExpectedGGUFTypeName> types = {
            {GGUFTensorType::F32, "F32"},
            {GGUFTensorType::F16, "F16"},
            {GGUFTensorType::BF16, "BF16"},
            {GGUFTensorType::Q4_0, "Q4_0"},
            {GGUFTensorType::Q4_1, "Q4_1"},
            {GGUFTensorType::Q5_0, "Q5_0"},
            {GGUFTensorType::Q5_1, "Q5_1"},
            {GGUFTensorType::Q8_0, "Q8_0"},
            {GGUFTensorType::Q2_K, "Q2_K"},
            {GGUFTensorType::Q3_K, "Q3_K"},
            {GGUFTensorType::Q4_K, "Q4_K"},
            {GGUFTensorType::Q5_K, "Q5_K"},
            {GGUFTensorType::Q6_K, "Q6_K"},
            {GGUFTensorType::Q8_K, "Q8_K"},
            {GGUFTensorType::IQ4_NL, "IQ4_NL"},
            {GGUFTensorType::IQ4_XS, "IQ4_XS"},
            {GGUFTensorType::IQ2_XXS, "IQ2_XXS"},
            {GGUFTensorType::IQ2_XS, "IQ2_XS"},
            {GGUFTensorType::IQ3_XXS, "IQ3_XXS"},
            {GGUFTensorType::IQ2_S, "IQ2_S"},
            {GGUFTensorType::IQ3_S, "IQ3_S"},
            {GGUFTensorType::IQ1_S, "IQ1_S"},
            {GGUFTensorType::IQ1_M, "IQ1_M"},
            {GGUFTensorType::MXFP4, "MXFP4"},
        };
        return types;
    }

    /** @brief Byte offset of the v9 `has_model_geometry` presence flag for @p architecture. */
    size_t geometryFlagOffset(const std::string &architecture)
    {
        // magic(4) + version(4) + arch_len(4) + arch + 20*int32(80) + uint64 total_native_bytes(8)
        return 3u * sizeof(uint32_t) + architecture.size() + 20u * sizeof(int32_t) + sizeof(uint64_t);
    }

    uint32_t readWireU32(const std::vector<uint8_t> &wire, size_t offset)
    {
        uint32_t value = 0;
        std::memcpy(&value, wire.data() + offset, sizeof(value));
        return value;
    }

    void writeWireU32(std::vector<uint8_t> &wire, size_t offset, uint32_t value)
    {
        std::memcpy(wire.data() + offset, &value, sizeof(value));
    }

    ModelMemoryProfile createDeepSeekV4Profile()
    {
        ModelMemoryProfile profile;
        profile.architecture = "deepseek4";
        profile.n_layers = 4;
        profile.d_model = 512;
        profile.d_ff = 1024;
        profile.n_heads = 16;
        profile.n_kv_heads = 1;
        profile.head_dim = 256;
        profile.rope_dimension_count = 64;
        profile.vocab_size = 32000;
        profile.max_seq_len = 8192;
        profile.expert_count = 16;
        profile.expert_used_count = 2;
        profile.expert_feed_forward_length = 1024;
        profile.expert_shared_feed_forward_length = 1024;

        DeepSeekV4MemoryGeometry geom;
        geom.layers = 4;
        geom.hidden = 512;
        geom.hc = 4;
        geom.heads = 16;
        geom.head_dim = 256;
        geom.q_rank = 128;
        geom.o_groups = 4;
        geom.o_rank = 128;
        geom.window = 128;
        geom.index_heads = 8;
        geom.index_head_dim = 64;
        geom.index_topk = 64;
        geom.experts = 16;
        geom.experts_used = 2;
        geom.csa_layers = 2;
        geom.hca_layers = 1;
        geom.rope_dim = 64;
        geom.image_bank_rows = 257;
        geom.compress_ratios = {0u, 4u, 128u, 4u};
        deepseek4::setMemoryGeometry(profile, std::move(geom));
        return profile;
    }

    ModelMemoryProfile createNemoChonkProfile()
    {
        ModelMemoryProfile profile;
        profile.architecture = "nemochonk";
        profile.n_layers = 10;
        profile.mtp_layer_count = 1;
        profile.d_model = 512;
        profile.d_ff = 1024;
        profile.n_heads = 16;
        profile.n_kv_heads = 1;
        profile.head_dim = 128;
        profile.rope_dimension_count = 0;
        profile.vocab_size = 32000;
        profile.max_seq_len = 8192;
        profile.expert_count = 16;
        profile.expert_used_count = 2;
        profile.expert_feed_forward_length = 512;
        profile.expert_shared_feed_forward_length = 512;
        profile.full_attention_interval = 5;
        profile.gdn_conv_kernel_size = 4;
        profile.gdn_state_size = 64;
        profile.gdn_inner_size = 512;
        profile.gdn_group_count = 8;
        profile.gdn_time_step_rank = 8;

        NemoChonkMemoryGeometry geom;
        geom.hidden = 512;
        geom.latent = 128;
        geom.gdp_heads = 8;
        geom.gdp_key_dim = 64;
        geom.gdp_value_dim = 64;
        geom.query_heads = 16;
        geom.head_dim = 128;
        geom.index_heads = 4;
        geom.index_dim = 64;
        geom.index_top_k = 128;
        geom.experts = 16;
        geom.experts_used = 2;
        geom.expert_width = 512;
        geom.dense_width = 1024;
        geom.gdp_layers = 8;
        geom.mqa_layers = 2;
        nemochonk::setMemoryGeometry(profile, geom);
        return profile;
    }

} // anonymous namespace

TEST(Test__ModelMemoryProfile, FromGGUF_ExtractsArchitecture)
{
    auto model = createTestModel();
    auto profile = ModelMemoryProfile::fromGGUF(model);

    EXPECT_EQ(profile.architecture, "qwen2");
    EXPECT_EQ(profile.n_layers, 2);
    EXPECT_EQ(profile.d_model, 896);
    EXPECT_EQ(profile.n_heads, 14);
    EXPECT_EQ(profile.n_kv_heads, 2);
    EXPECT_EQ(profile.head_dim, 64);
    EXPECT_EQ(profile.vocab_size, 151936);
    EXPECT_EQ(profile.max_seq_len, 32768);
}

/** @test The declared partial rotary width is retained, wire-stable, and bounds the effective width. */
TEST(Test__ModelMemoryProfile, FromGGUF_ExtractsPartialRotaryDimension)
{
    auto model = createTestModel();
    auto undeclared = ModelMemoryProfile::fromGGUF(model);
    EXPECT_EQ(undeclared.rope_dimension_count, 0);
    EXPECT_EQ(undeclared.effectiveRotaryDimension(), 64);

    setUInt32Metadata(model, "qwen2.rope.dimension_count", 32);
    const auto partial = ModelMemoryProfile::fromGGUF(model);
    EXPECT_EQ(partial.rope_dimension_count, 32);
    EXPECT_EQ(partial.effectiveRotaryDimension(), 32);
    const auto wire = partial.serialize();
    const auto restored = ModelMemoryProfile::deserialize(wire.data(), wire.size());
    EXPECT_EQ(restored.rope_dimension_count, 32);
    EXPECT_EQ(restored.effectiveRotaryDimension(), 32);

    // A declared width that is not a proper prefix rotates the full head.
    setUInt32Metadata(model, "qwen2.rope.dimension_count", 64);
    EXPECT_EQ(ModelMemoryProfile::fromGGUF(model).effectiveRotaryDimension(), 64);
}

TEST(Test__ModelMemoryProfile, FromGGUF_ExtractsExactMoEGeometry)
{
    auto model = createTestModel();
    model.architecture = "qwen35moe";
    setUInt32Metadata(model, "qwen35moe.expert_count", 256);
    setUInt32Metadata(model, "qwen35moe.expert_used_count", 8);
    setUInt32Metadata(
        model,
        "qwen35moe.expert_feed_forward_length",
        512);
    setUInt32Metadata(
        model,
        "qwen35moe.expert_shared_feed_forward_length",
        768);

    const auto profile = ModelMemoryProfile::fromGGUF(model);

    EXPECT_EQ(profile.expert_count, 256);
    EXPECT_EQ(profile.expert_used_count, 8);
    EXPECT_EQ(profile.expert_feed_forward_length, 512);
    EXPECT_EQ(profile.expert_shared_feed_forward_length, 768);
}

/**
 * @brief A routed parent's outer expert axis must never masquerade as GEMM K.
 */
TEST(Test__ModelMemoryProfile, FromGGUF_ExtractsLogicalMatrixKFrom3DExpertParent)
{
    GGUFModel model;
    model.architecture = "qwen35moe";
    model.block_count = 1;
    setUInt32Metadata(model, "qwen35moe.expert_count", 256);

    GGUFTensorInfo gate;
    gate.name = "blk.0.ffn_gate_exps.weight";
    // ModelLoader intentionally retains GGUF's [K, N, experts] order for 3-D
    // parents so expert slicing can operate on the outer axis.
    gate.dimensions = {3072, 1024, 256};
    gate.type = GGUFTensorType::Q8_K;
    gate.size_bytes = 1;
    model.tensors.push_back(gate);

    const auto profile = ModelMemoryProfile::fromGGUF(model);
    ASSERT_EQ(profile.tensors.size(), 1u);
    EXPECT_EQ(profile.tensors.front().elements,
              3072ULL * 1024ULL * 256ULL);
    EXPECT_EQ(profile.tensors.front().K, 3072u);

    const auto serialized = profile.serialize();
    const auto restored = ModelMemoryProfile::deserialize(
        serialized.data(), serialized.size());
    ASSERT_EQ(restored.tensors.size(), 1u);
    EXPECT_EQ(restored.tensors.front().K, 3072u);
}

/** @brief Reject malformed routed parents before any memory decision is made. */
TEST(Test__ModelMemoryProfile, FromGGUF_RejectsMismatchedExpertAxis)
{
    GGUFModel model;
    model.architecture = "qwen35moe";
    setUInt32Metadata(model, "qwen35moe.expert_count", 256);

    GGUFTensorInfo gate;
    gate.name = "blk.0.ffn_gate_exps.weight";
    gate.dimensions = {3072, 1024, 255};
    gate.type = GGUFTensorType::Q8_K;
    gate.size_bytes = 1;
    model.tensors.push_back(gate);

    EXPECT_THROW(ModelMemoryProfile::fromGGUF(model), std::invalid_argument);
}

TEST(Test__ModelMemoryProfile, FromGGUF_SumsTensorBytes)
{
    auto model = createTestModel();
    auto profile = ModelMemoryProfile::fromGGUF(model);

    EXPECT_GT(profile.total_native_bytes, 0u);

    // Verify sum matches individual tensors
    size_t manual_sum = 0;
    for (const auto &t : profile.tensors)
    {
        manual_sum += t.native_bytes;
    }
    EXPECT_EQ(profile.total_native_bytes, manual_sum);
}

TEST(Test__ModelMemoryProfile, FromGGUF_ParsesLayerIndices)
{
    auto model = createTestModel();
    auto profile = ModelMemoryProfile::fromGGUF(model);

    int layer0_count = 0, layer1_count = 0, non_layer_count = 0;
    for (const auto &t : profile.tensors)
    {
        if (t.layer_index == 0)
            layer0_count++;
        else if (t.layer_index == 1)
            layer1_count++;
        else if (t.layer_index == -1)
            non_layer_count++;
    }

    // Each layer has 9 tensors (q, k, v, wo, gate, up, down, attn_norm, ffn_norm)
    EXPECT_EQ(layer0_count, 9);
    EXPECT_EQ(layer1_count, 9);
    // Non-layer: token_embd, output_norm, output.weight
    EXPECT_EQ(non_layer_count, 3);
}

TEST(Test__ModelMemoryProfile, FromGGUF_InfersDFFFromTensorShapes)
{
    auto model = createTestModel();
    auto profile = ModelMemoryProfile::fromGGUF(model);

    // d_ff should be inferred from ffn_gate dimensions[0] = 4864
    EXPECT_EQ(profile.d_ff, 4864);
}

/**
 * @brief The MoE router's expert axis must never become the dense FFN width.
 *
 * Qwen3.6-35B-A3B declares no `feed_forward_length`; its first tensor matching
 * `ffn_gate` is the router `blk.0.ffn_gate_inp.weight` ([d_model, experts]).
 * Planning once took 256 from it while graph construction used the 512-wide
 * shared expert, under-admitting the CPU activation arena by two 8192x256
 * FP32 roots. Planning and graph configuration now share one authority.
 */
TEST(Test__ModelMemoryProfile, FromGGUF_MoEDFFUsesSharedExpertNotRouterAxis)
{
    GGUFModel model;
    model.architecture = "qwen35moe";
    model.block_count = 1;
    model.embedding_length = 2048;
    model.head_count = 16;
    model.head_count_kv = 2;
    model.key_length = 256;
    model.vocab_size = 248320;
    model.context_length = 262144;
    setUInt32Metadata(model, "qwen35moe.expert_count", 256);
    setUInt32Metadata(model, "qwen35moe.expert_used_count", 8);
    setUInt32Metadata(model, "qwen35moe.expert_feed_forward_length", 512);
    setUInt32Metadata(model, "qwen35moe.expert_shared_feed_forward_length", 512);
    GGUFTensorInfo router;
    router.name = "blk.0.ffn_gate_inp.weight";
    router.dimensions = {256, 2048};
    router.type = GGUFTensorType::F32;
    router.size_bytes = 256ULL * 2048 * 4;
    model.tensors.push_back(router);

    const auto profile = ModelMemoryProfile::fromGGUF(model);
    EXPECT_EQ(profile.d_ff, 512);
    EXPECT_EQ(static_cast<uint64_t>(profile.d_ff), ggufFeedForwardLength(model));

    // An explicit dense width remains authoritative over expert widths.
    setUInt32Metadata(model, "qwen35moe.feed_forward_length", 1536);
    EXPECT_EQ(ModelMemoryProfile::fromGGUF(model).d_ff, 1536);
    EXPECT_EQ(ggufFeedForwardLength(model), 1536u);
}

TEST(Test__ModelMemoryProfile, WeightBytesForLayers_FullRange)
{
    auto model = createTestModel();
    auto profile = ModelMemoryProfile::fromGGUF(model);

    size_t layer0 = profile.layerWeightBytes(0);
    size_t layer1 = profile.layerWeightBytes(1);
    size_t both = profile.weightBytesForLayers(0, 1);

    EXPECT_GT(layer0, 0u);
    EXPECT_EQ(both, layer0 + layer1);
}

TEST(Test__ModelMemoryProfile, WeightBytesForLayers_PPSlice)
{
    auto model = createTestModel();
    auto profile = ModelMemoryProfile::fromGGUF(model);

    size_t layer0_only = profile.weightBytesForLayers(0, 0);
    size_t layer1_only = profile.weightBytesForLayers(1, 1);

    EXPECT_EQ(layer0_only, profile.layerWeightBytes(0));
    EXPECT_EQ(layer1_only, profile.layerWeightBytes(1));
}

TEST(Test__ModelMemoryProfile, EmbeddingBytes_MatchesTokenEmbd)
{
    auto model = createTestModel();
    auto profile = ModelMemoryProfile::fromGGUF(model);

    // token_embd.weight: 896 × 151936 Q8_0 = 896 * 151936 * 34 / 32
    size_t expected = 896ULL * 151936 * 34 / 32;
    EXPECT_EQ(profile.embeddingBytes(), expected);
}

TEST(Test__ModelMemoryProfile, LmHeadBytes_MatchesOutputWeight)
{
    auto model = createTestModel();
    auto profile = ModelMemoryProfile::fromGGUF(model);

    size_t expected = 896ULL * 151936 * 34 / 32;
    EXPECT_EQ(profile.lmHeadBytes(), expected);
}

TEST(Test__ModelMemoryProfile, NormBytes_CountsNonLayerNorms)
{
    auto model = createTestModel();
    auto profile = ModelMemoryProfile::fromGGUF(model);

    // output_norm.weight = 896 × 4 = 3584 bytes
    EXPECT_EQ(profile.normBytes(), 896u * 4);
}

TEST(Test__ModelMemoryProfile, FromGGUF_PreservesSupportedQuantTypeNames)
{
    GGUFModel model;
    model.architecture = "qwen3moe";
    model.block_count = 0;

    for (size_t i = 0; i < supportedGGUFTypeNames().size(); ++i)
    {
        GGUFTensorInfo tensor;
        tensor.name = "tensor." + std::to_string(i) + ".weight";
        tensor.dimensions = {32, 32};
        tensor.type = supportedGGUFTypeNames()[i].type;
        tensor.size_bytes = 1024;
        tensor.offset = 0;
        model.tensors.push_back(tensor);
    }

    const auto profile = ModelMemoryProfile::fromGGUF(model);
    ASSERT_EQ(profile.tensors.size(), supportedGGUFTypeNames().size());

    for (size_t i = 0; i < supportedGGUFTypeNames().size(); ++i)
    {
        SCOPED_TRACE(supportedGGUFTypeNames()[i].name);
        EXPECT_EQ(profile.tensors[i].quant_type, supportedGGUFTypeNames()[i].name);
    }
}

// =========================================================================
// Serialize / Deserialize round-trip tests
// =========================================================================

TEST(Test__ModelMemoryProfile, SerializeDeserialize_RoundTrip_ScalarFields)
{
    auto model = createTestModel();
    model.architecture = "qwen35moe";
    setUInt32Metadata(model, "qwen35moe.expert_count", 256);
    setUInt32Metadata(model, "qwen35moe.expert_used_count", 8);
    setUInt32Metadata(
        model,
        "qwen35moe.expert_feed_forward_length",
        512);
    setUInt32Metadata(
        model,
        "qwen35moe.expert_shared_feed_forward_length",
        512);
    auto original = ModelMemoryProfile::fromGGUF(model);

    auto buf = original.serialize();
    ASSERT_GT(buf.size(), 0u);

    auto restored = ModelMemoryProfile::deserialize(buf.data(), buf.size());

    EXPECT_EQ(restored.architecture, original.architecture);
    EXPECT_EQ(restored.n_layers, original.n_layers);
    EXPECT_EQ(restored.d_model, original.d_model);
    EXPECT_EQ(restored.d_ff, original.d_ff);
    EXPECT_EQ(restored.n_heads, original.n_heads);
    EXPECT_EQ(restored.n_kv_heads, original.n_kv_heads);
    EXPECT_EQ(restored.head_dim, original.head_dim);
    EXPECT_EQ(restored.vocab_size, original.vocab_size);
    EXPECT_EQ(restored.max_seq_len, original.max_seq_len);
    EXPECT_EQ(restored.expert_count, original.expert_count);
    EXPECT_EQ(restored.expert_used_count, original.expert_used_count);
    EXPECT_EQ(
        restored.expert_feed_forward_length,
        original.expert_feed_forward_length);
    EXPECT_EQ(
        restored.expert_shared_feed_forward_length,
        original.expert_shared_feed_forward_length);
    EXPECT_EQ(restored.mtp_layer_count, original.mtp_layer_count);
    EXPECT_EQ(
        restored.full_attention_interval,
        original.full_attention_interval);
    EXPECT_EQ(
        restored.gdn_conv_kernel_size,
        original.gdn_conv_kernel_size);
    EXPECT_EQ(restored.gdn_state_size, original.gdn_state_size);
    EXPECT_EQ(restored.gdn_inner_size, original.gdn_inner_size);
    EXPECT_EQ(restored.gdn_group_count, original.gdn_group_count);
    EXPECT_EQ(
        restored.gdn_time_step_rank,
        original.gdn_time_step_rank);
    EXPECT_EQ(restored.total_native_bytes, original.total_native_bytes);
}

TEST(Test__ModelMemoryProfile, SerializeDeserialize_RoundTrip_TensorInventory)
{
    auto model = createTestModel();
    auto original = ModelMemoryProfile::fromGGUF(model);

    auto buf = original.serialize();
    auto restored = ModelMemoryProfile::deserialize(buf.data(), buf.size());

    ASSERT_EQ(restored.tensors.size(), original.tensors.size());

    for (size_t i = 0; i < original.tensors.size(); ++i)
    {
        SCOPED_TRACE("tensor index " + std::to_string(i));
        EXPECT_EQ(restored.tensors[i].name, original.tensors[i].name);
        EXPECT_EQ(restored.tensors[i].native_bytes, original.tensors[i].native_bytes);
        EXPECT_EQ(restored.tensors[i].quant_type, original.tensors[i].quant_type);
        EXPECT_EQ(restored.tensors[i].elements, original.tensors[i].elements);
        EXPECT_EQ(restored.tensors[i].K, original.tensors[i].K);
        EXPECT_EQ(restored.tensors[i].layer_index, original.tensors[i].layer_index);
    }
}

TEST(Test__ModelMemoryProfile, SerializeDeserialize_QueryMethodsMatch)
{
    auto model = createTestModel();
    auto original = ModelMemoryProfile::fromGGUF(model);

    auto buf = original.serialize();
    auto restored = ModelMemoryProfile::deserialize(buf.data(), buf.size());

    // All query helpers must return the same results after round-trip
    EXPECT_EQ(restored.embeddingBytes(), original.embeddingBytes());
    EXPECT_EQ(restored.lmHeadBytes(), original.lmHeadBytes());
    EXPECT_EQ(restored.normBytes(), original.normBytes());
    EXPECT_EQ(restored.layerWeightBytes(0), original.layerWeightBytes(0));
    EXPECT_EQ(restored.layerWeightBytes(1), original.layerWeightBytes(1));
    EXPECT_EQ(restored.weightBytesForLayers(0, 1), original.weightBytesForLayers(0, 1));
}

TEST(Test__ModelMemoryProfile, SerializeDeserialize_24Layers)
{
    // Verify larger model serializes correctly
    auto model = createTestModel(24);
    auto original = ModelMemoryProfile::fromGGUF(model);

    auto buf = original.serialize();
    auto restored = ModelMemoryProfile::deserialize(buf.data(), buf.size());

    EXPECT_EQ(restored.n_layers, 24);
    EXPECT_EQ(restored.tensors.size(), original.tensors.size());
    EXPECT_EQ(restored.total_native_bytes, original.total_native_bytes);
    EXPECT_EQ(restored.weightBytesForLayers(0, 23),
              original.weightBytesForLayers(0, 23));
}

TEST(Test__ModelMemoryProfile, SerializeDeserialize_EmptyProfile)
{
    // Default-constructed profile should round-trip cleanly
    ModelMemoryProfile empty;
    auto buf = empty.serialize();
    auto restored = ModelMemoryProfile::deserialize(buf.data(), buf.size());

    EXPECT_EQ(restored.architecture, "");
    EXPECT_EQ(restored.n_layers, 0);
    EXPECT_EQ(restored.tensors.size(), 0u);
    EXPECT_EQ(restored.total_native_bytes, 0u);
}

TEST(Test__ModelMemoryProfile, Deserialize_TruncatedBuffer_Throws)
{
    auto model = createTestModel();
    auto original = ModelMemoryProfile::fromGGUF(model);
    auto buf = original.serialize();

    // Truncate to 10 bytes — should throw on deserialization
    EXPECT_THROW(
        ModelMemoryProfile::deserialize(buf.data(), 10),
        std::runtime_error);
}

TEST(Test__ModelMemoryProfile, Deserialize_RejectsUnknownWireVersion)
{
    auto original = ModelMemoryProfile::fromGGUF(createTestModel());
    auto buffer = original.serialize();
    ASSERT_GE(buffer.size(), 2 * sizeof(uint32_t));
    EXPECT_EQ(readWireU32(buffer, sizeof(uint32_t)), 9U);

    for (const uint32_t bad_version : {8U, 0xFFFFFFFFU})
    {
        auto stale = buffer;
        writeWireU32(stale, sizeof(uint32_t), bad_version);
        EXPECT_THROW(
            ModelMemoryProfile::deserialize(stale.data(), stale.size()),
            std::runtime_error);
    }
}

TEST(Test__ModelMemoryProfile, Deserialize_RejectsNullOrTrailingPayload)
{
    EXPECT_THROW(ModelMemoryProfile::deserialize(nullptr, 0), std::runtime_error);
    auto bytes = ModelMemoryProfile{}.serialize();
    bytes.push_back(0);
    EXPECT_THROW(ModelMemoryProfile::deserialize(bytes.data(), bytes.size()), std::runtime_error);
}

TEST(Test__ModelMemoryProfile, Deserialize_RejectsImpossibleCountBeforeAllocation)
{
    auto bytes = ModelMemoryProfile{}.serialize();
    const uint32_t impossible_count = UINT32_MAX;
    // The empty profile ends with its zero tensor count, so no guessed scalar
    // offset or duplicated schema inventory is needed to corrupt this field.
    std::memcpy(bytes.data() + bytes.size() - sizeof(uint32_t), &impossible_count, sizeof(uint32_t));
    EXPECT_THROW(ModelMemoryProfile::deserialize(bytes.data(), bytes.size()), std::runtime_error);
}

/** @test Native metadata survives MPI publication without collapsing trunk into compute width. */
TEST(Test__ModelMemoryProfile, FlashNextGeometryAndNativeRowTableRoundTrip)
{
    auto model = llaminar2::test::qwen4MetadataFixture();
    model.findTensor("token_embd.weight")->size_bytes = 248320ULL * 2560 * 2;
    const auto profile = ModelMemoryProfile::fromGGUF(model);
    const auto *fn = qwen4exp::memoryGeometry(profile);
    ASSERT_NE(fn, nullptr);
    EXPECT_EQ(profile.n_layers, 48);
    EXPECT_EQ(profile.mtp_layer_count, 1);
    EXPECT_EQ(profile.d_model, 2560);
    EXPECT_EQ(profile.residualWidth(), 10240);
    EXPECT_TRUE(profile.hasImmutableRowTable());
    EXPECT_EQ(profile.imageBankRows(), 0u);
    EXPECT_EQ(profile.sparseQueryProgramCount(), 2u);
    EXPECT_EQ(profile.sparseLayerCount(0, 48), 13u);
    EXPECT_EQ(fn->residual_width, 10240u);
    EXPECT_EQ(fn->terminal_head_width, 2560u);
    EXPECT_EQ(fn->maximum_selected_tokens, 2051u);
    EXPECT_EQ(fn->ple_convolution_history, 9u);
    EXPECT_EQ(fn->ple_table_row_bytes, 90u);
    EXPECT_EQ(fn->ple_table_native_bytes, 28800138240ULL);
    EXPECT_EQ(fn->sparse_decoder_layers.size(), 13u);
    EXPECT_EQ(fn->sparse_decoder_layers.back(), 48u);
    // The PLE tensor appears before ordinary embeddings in the fixture. Name
    // substrings must not charge the 26.8GiB row store as token embeddings.
    EXPECT_EQ(profile.embeddingBytes(), 248320ULL * 2560 * 2);
    const auto wire = profile.serialize();
    EXPECT_EQ(readWireU32(wire, sizeof(uint32_t)), 9U);
    const auto restored = ModelMemoryProfile::deserialize(wire.data(), wire.size());
    const auto *restored_fn = qwen4exp::memoryGeometry(restored);
    ASSERT_NE(restored_fn, nullptr);
    EXPECT_EQ(*restored_fn, *fn);
    EXPECT_EQ(qwen4exp::predictorMetadata(restored), qwen4exp::predictorMetadata(profile));
    EXPECT_EQ(restored.d_model, profile.d_model);
    EXPECT_EQ(restored.n_layers, profile.n_layers);
    EXPECT_EQ(restored.residualWidth(), 10240);
    EXPECT_TRUE(restored.hasImmutableRowTable());
    EXPECT_EQ(restored.tensors.front().quant_type, "F16");
}

/** @test Corrupt or foreign Flash Next geometry fails before it can influence admission. */
TEST(Test__ModelMemoryProfile, FlashNextGeometryRejectsStaleAndCorruptAllocationInputs)
{
    auto profile = ModelMemoryProfile::fromGGUF(llaminar2::test::qwen4MetadataFixture());
    qwen4exp::updatePlanningGeometry(profile, [](auto &pg) { pg.geometry.residual_width = 2560; });
    EXPECT_THROW(profile.serialize(), std::runtime_error);
    profile = ModelMemoryProfile::fromGGUF(llaminar2::test::qwen4MetadataFixture());
    qwen4exp::updatePlanningGeometry(profile, [](auto &pg) { pg.geometry.ple_table_row_bytes = 89; });
    EXPECT_THROW(profile.serialize(), std::runtime_error);
    profile = ModelMemoryProfile::fromGGUF(llaminar2::test::qwen4MetadataFixture());
    profile.architecture = "qwen35moe";
    EXPECT_THROW(profile.serialize(), std::runtime_error);
    profile.architecture = "qwen4exp";
    auto wire = profile.serialize();
    for (const uint32_t stale_version : {2U, 8U})
    {
        auto stale = wire;
        writeWireU32(stale, sizeof(uint32_t), stale_version);
        EXPECT_THROW(ModelMemoryProfile::deserialize(stale.data(), stale.size()), std::runtime_error);
    }
}

/** @test Physical BF16 projection facts retain their true native format name. */
TEST(Test__ModelMemoryProfile, BF16InventoryKeepsExactNativeFormat)
{
    auto model = createTestModel();
    model.tensors.front().type = GGUFTensorType::BF16;
    EXPECT_EQ(ModelMemoryProfile::fromGGUF(model).tensors.front().quant_type, "BF16");
}

/** @test Relationship-consistent foreign geometries and omitted sparse layers cannot pass wire admission. */
TEST(Test__ModelMemoryProfile, FlashNextWireAuthenticatesPublishedGeometry)
{
    const auto source = ModelMemoryProfile::fromGGUF(llaminar2::test::qwen4MetadataFixture());
    auto changed = source;
    qwen4exp::updatePlanningGeometry(changed, [](auto &pg) {
        pg.geometry.sparse_decoder_layers.erase(pg.geometry.sparse_decoder_layers.begin());
    });
    EXPECT_THROW(changed.serialize(), std::runtime_error);
    changed = source;
    qwen4exp::updatePlanningGeometry(changed, [](auto &pg) {
        pg.geometry.selected_token_budget = 1024;
        pg.geometry.maximum_selected_tokens = 1027;
    });
    EXPECT_THROW(changed.serialize(), std::runtime_error);
    changed = source;
    qwen4exp::updatePlanningGeometry(changed, [](auto &pg) {
        pg.geometry.residual_branches = 2;
        pg.geometry.residual_width = 5120;
    });
    EXPECT_THROW(changed.serialize(), std::runtime_error);
    changed = source;
    qwen4exp::updatePlanningGeometry(changed, [](auto &pg) {
        pg.geometry.ple_convolution_dilation = 2;
        pg.geometry.ple_convolution_history = 6;
    });
    EXPECT_THROW(changed.serialize(), std::runtime_error);
}

/** @test Mixed globals and layer groups remain exact across optimized reduction boundaries. */
TEST(Test__ModelMemoryProfile, SelectedNativeByteTotalsPreserveEveryInventoryLane)
{
    for (size_t count = 0; count <= 129; ++count)
    {
        ModelMemoryProfile profile;
        std::array<size_t, 6> partition_bytes{};
        for (size_t index = 0; index < count; ++index)
        {
            const size_t partition = index % partition_bytes.size();
            const size_t bytes = (size_t{1} << 34) + index * 97 + 1;
            partition_bytes[partition] += bytes;
            profile.tensors.push_back({.name = "native_extent", .native_bytes = bytes,
                .layer_index = static_cast<int>(partition) - 1});
        }
        for (size_t partition = 0; partition < partition_bytes.size(); ++partition)
        {
            SCOPED_TRACE(std::to_string(count) + ":" + std::to_string(partition));
            const int layer = static_cast<int>(partition) - 1;
            EXPECT_EQ(profile.weightBytesForLayers(layer, layer), partition_bytes[partition]);
            EXPECT_EQ(profile.layerWeightBytes(layer), partition_bytes[partition]);
        }
        EXPECT_EQ(profile.weightBytesForLayers(0, 3),
            partition_bytes[1] + partition_bytes[2] + partition_bytes[3] + partition_bytes[4]);
    }
}

/** @test Exact native-byte queries reject an unrepresentable BOM instead of wrapping. */
TEST(Test__ModelMemoryProfile, NativeByteQueriesRejectSelectedOverflow)
{
    ModelMemoryProfile profile;
    profile.tensors = {{.name = "output_norm.weight", .native_bytes = std::numeric_limits<size_t>::max(), .layer_index = -1},
        {.name = "output_norm.extra", .native_bytes = 1, .layer_index = -1}};
    EXPECT_THROW((void)profile.normBytes(), std::overflow_error);
    EXPECT_THROW((void)profile.weightBytesForLayers(-1, -1), std::overflow_error);
    EXPECT_THROW((void)profile.layerWeightBytes(-1), std::overflow_error);
    EXPECT_EQ(profile.weightBytesForLayers(0, 48), 0u);
    EXPECT_EQ(profile.layerWeightBytes(48), 0u);
}

// =========================================================================
// Version 9 tagged planning geometry wire round-trip & mismatch tests
// =========================================================================

/** @test DeepSeek-V4 tagged v9 wire round-trip preserves compress_ratios, imageBankRows, servingState, and residualWidth. */
TEST(Test__ModelMemoryProfile, DeepSeekV4TaggedWireRoundTrip)
{
    const auto original = createDeepSeekV4Profile();
    const auto *orig_geom = deepseek4::memoryGeometry(original);
    ASSERT_NE(orig_geom, nullptr);
    EXPECT_EQ(original.residualWidth(), 2048);
    EXPECT_EQ(original.imageBankRows(), 257u);
    EXPECT_FALSE(original.hasImmutableRowTable());
    const auto orig_state = original.servingState();
    ASSERT_TRUE(orig_state.has_value());
    EXPECT_FALSE(orig_state->sections.empty());
    EXPECT_FALSE(orig_state->regions.empty());

    const auto wire = original.serialize();
    EXPECT_EQ(readWireU32(wire, sizeof(uint32_t)), 9U);
    const size_t flag_off = geometryFlagOffset(original.architecture);
    ASSERT_LT(flag_off + 1u + sizeof(uint32_t), wire.size());
    EXPECT_EQ(wire[flag_off], 1u);
    const uint32_t tag_len = readWireU32(wire, flag_off + 1u);
    ASSERT_EQ(tag_len, 9u);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(wire.data() + flag_off + 5u), tag_len), "deepseek4");

    const auto restored = ModelMemoryProfile::deserialize(wire.data(), wire.size());
    const auto *restored_geom = deepseek4::memoryGeometry(restored);
    ASSERT_NE(restored_geom, nullptr);
    EXPECT_EQ(qwen4exp::memoryGeometry(restored), nullptr);
    EXPECT_EQ(nemochonk::memoryGeometry(restored), nullptr);

    EXPECT_EQ(restored_geom->layers, orig_geom->layers);
    EXPECT_EQ(restored_geom->hidden, orig_geom->hidden);
    EXPECT_EQ(restored_geom->hc, orig_geom->hc);
    EXPECT_EQ(restored_geom->heads, orig_geom->heads);
    EXPECT_EQ(restored_geom->head_dim, orig_geom->head_dim);
    EXPECT_EQ(restored_geom->q_rank, orig_geom->q_rank);
    EXPECT_EQ(restored_geom->o_groups, orig_geom->o_groups);
    EXPECT_EQ(restored_geom->o_rank, orig_geom->o_rank);
    EXPECT_EQ(restored_geom->window, orig_geom->window);
    EXPECT_EQ(restored_geom->index_heads, orig_geom->index_heads);
    EXPECT_EQ(restored_geom->index_head_dim, orig_geom->index_head_dim);
    EXPECT_EQ(restored_geom->index_topk, orig_geom->index_topk);
    EXPECT_EQ(restored_geom->experts, orig_geom->experts);
    EXPECT_EQ(restored_geom->experts_used, orig_geom->experts_used);
    EXPECT_EQ(restored_geom->csa_layers, orig_geom->csa_layers);
    EXPECT_EQ(restored_geom->hca_layers, orig_geom->hca_layers);
    EXPECT_EQ(restored_geom->rope_dim, orig_geom->rope_dim);
    EXPECT_EQ(restored_geom->image_bank_rows, 257u);
    EXPECT_EQ(restored_geom->compress_ratios, (std::vector<uint32_t>{0u, 4u, 128u, 4u}));

    EXPECT_EQ(restored.imageBankRows(), 257u);
    EXPECT_EQ(restored.residualWidth(), 2048);
    EXPECT_FALSE(restored.hasImmutableRowTable());
    for (int layer = 0; layer < 4; ++layer)
        EXPECT_EQ(restored.layerStateKind(layer), PlanningLayerStateKind::SparseAttention);

    const auto restored_state = restored.servingState();
    ASSERT_TRUE(restored_state.has_value());
    EXPECT_EQ(restored_state->sections, orig_state->sections);
    EXPECT_EQ(restored_state->predictor, orig_state->predictor);
    EXPECT_EQ(restored_state->regions, orig_state->regions);

    // Mismatched compress_ratios length fails validation on serialize.
    auto invalid = original;
    deepseek4::updatePlanningGeometry(invalid, [](auto &pg) {
        pg.geometry.compress_ratios.pop_back();
    });
    EXPECT_THROW((void)invalid.serialize(), std::runtime_error);
}

/** @test NemoChonk tagged v9 wire round-trip preserves servingState, layerStateKind, and residualWidth. */
TEST(Test__ModelMemoryProfile, NemoChonkTaggedWireRoundTrip)
{
    const auto original = createNemoChonkProfile();
    const auto *orig_geom = nemochonk::memoryGeometry(original);
    ASSERT_NE(orig_geom, nullptr);
    EXPECT_EQ(original.residualWidth(), 512);
    EXPECT_EQ(original.mainLayerCount(), 10);
    EXPECT_EQ(original.totalLayerCount(), 11);
    EXPECT_EQ(original.imageBankRows(), 0u);
    EXPECT_FALSE(original.hasImmutableRowTable());
    const auto orig_state = original.servingState();
    ASSERT_TRUE(orig_state.has_value());
    EXPECT_EQ(orig_state->sections.size(), 4u);
    EXPECT_EQ(orig_state->predictor.size(), 2u);
    EXPECT_EQ(orig_state->regions.size(), 16u);

    const auto wire = original.serialize();
    EXPECT_EQ(readWireU32(wire, sizeof(uint32_t)), 9U);
    const size_t flag_off = geometryFlagOffset(original.architecture);
    ASSERT_LT(flag_off + 1u + sizeof(uint32_t), wire.size());
    EXPECT_EQ(wire[flag_off], 1u);
    const uint32_t tag_len = readWireU32(wire, flag_off + 1u);
    ASSERT_EQ(tag_len, 9u);
    EXPECT_EQ(std::string(reinterpret_cast<const char *>(wire.data() + flag_off + 5u), tag_len), "nemochonk");

    const auto restored = ModelMemoryProfile::deserialize(wire.data(), wire.size());
    const auto *restored_geom = nemochonk::memoryGeometry(restored);
    ASSERT_NE(restored_geom, nullptr);
    EXPECT_EQ(qwen4exp::memoryGeometry(restored), nullptr);
    EXPECT_EQ(deepseek4::memoryGeometry(restored), nullptr);

    EXPECT_EQ(restored_geom->hidden, orig_geom->hidden);
    EXPECT_EQ(restored_geom->latent, orig_geom->latent);
    EXPECT_EQ(restored_geom->gdp_heads, orig_geom->gdp_heads);
    EXPECT_EQ(restored_geom->gdp_key_dim, orig_geom->gdp_key_dim);
    EXPECT_EQ(restored_geom->gdp_value_dim, orig_geom->gdp_value_dim);
    EXPECT_EQ(restored_geom->query_heads, orig_geom->query_heads);
    EXPECT_EQ(restored_geom->head_dim, orig_geom->head_dim);
    EXPECT_EQ(restored_geom->index_heads, orig_geom->index_heads);
    EXPECT_EQ(restored_geom->index_dim, orig_geom->index_dim);
    EXPECT_EQ(restored_geom->index_top_k, orig_geom->index_top_k);
    EXPECT_EQ(restored_geom->experts, orig_geom->experts);
    EXPECT_EQ(restored_geom->experts_used, orig_geom->experts_used);
    EXPECT_EQ(restored_geom->expert_width, orig_geom->expert_width);
    EXPECT_EQ(restored_geom->dense_width, orig_geom->dense_width);
    EXPECT_EQ(restored_geom->gdp_layers, orig_geom->gdp_layers);
    EXPECT_EQ(restored_geom->mqa_layers, orig_geom->mqa_layers);

    EXPECT_EQ(restored.residualWidth(), 512);
    EXPECT_EQ(restored.mainLayerCount(), 10);
    EXPECT_EQ(restored.totalLayerCount(), 11);
    for (int layer = 0; layer < 10; ++layer)
    {
        const auto expected = ((layer + 1) % 5 == 0)
                                  ? PlanningLayerStateKind::SparseAttention
                                  : PlanningLayerStateKind::Recurrent;
        EXPECT_EQ(restored.layerStateKind(layer), expected) << "layer=" << layer;
    }
    EXPECT_EQ(restored.layerStateKind(10), PlanningLayerStateKind::SparseAttention);
    EXPECT_THROW((void)restored.layerStateKind(-1), std::invalid_argument);
    EXPECT_THROW((void)restored.layerStateKind(11), std::invalid_argument);

    const auto restored_state = restored.servingState();
    ASSERT_TRUE(restored_state.has_value());
    EXPECT_EQ(restored_state->sections, orig_state->sections);
    EXPECT_EQ(restored_state->predictor, orig_state->predictor);
    EXPECT_EQ(restored_state->regions, orig_state->regions);
}

/** @test Architecture/tag mismatches, unknown codec tags, payload truncation/trailers, and missing qwen4exp geometry fail closed. */
TEST(Test__ModelMemoryProfile, TaggedGeometryRejectsMismatchesUnknownTagsTruncationTrailersAndMissingRequired)
{
    // 1. Architecture vs geometry-tag mismatch on serialize().
    {
        auto ds_wrong_arch = createDeepSeekV4Profile();
        ds_wrong_arch.architecture = "nemochonk";
        EXPECT_THROW((void)ds_wrong_arch.serialize(), std::runtime_error);
        ds_wrong_arch.architecture = "qwen2";
        EXPECT_THROW((void)ds_wrong_arch.serialize(), std::runtime_error);

        auto nc_wrong_arch = createNemoChonkProfile();
        nc_wrong_arch.architecture = "deepseek4";
        EXPECT_THROW((void)nc_wrong_arch.serialize(), std::runtime_error);
        nc_wrong_arch.architecture = "qwen2";
        EXPECT_THROW((void)nc_wrong_arch.serialize(), std::runtime_error);

        auto qfn_wrong_arch = ModelMemoryProfile::fromGGUF(llaminar2::test::qwen4MetadataFixture());
        qfn_wrong_arch.architecture = "deepseek4";
        EXPECT_THROW((void)qfn_wrong_arch.serialize(), std::runtime_error);

        // Mutating with a conflicting geometry family throws std::invalid_argument.
        auto conflict = createDeepSeekV4Profile();
        EXPECT_THROW(nemochonk::setMemoryGeometry(conflict, NemoChonkMemoryGeometry{}), std::invalid_argument);
    }

    // 2. Architecture vs geometry-tag mismatch on deserialize().
    {
        auto ds_wire = createDeepSeekV4Profile().serialize();
        constexpr size_t kArchBytesOffset = 3u * sizeof(uint32_t);
        ASSERT_EQ(readWireU32(ds_wire, 2u * sizeof(uint32_t)), 9u);
        ASSERT_EQ(std::string(reinterpret_cast<const char *>(ds_wire.data() + kArchBytesOffset), 9u), "deepseek4");
        // Overwrite profile architecture with same-length "nemochonk" while keeping geometry tag "deepseek4".
        std::memcpy(ds_wire.data() + kArchBytesOffset, "nemochonk", 9u);
        EXPECT_THROW((void)ModelMemoryProfile::deserialize(ds_wire.data(), ds_wire.size()), std::runtime_error);

        auto nc_wire = createNemoChonkProfile().serialize();
        ASSERT_EQ(readWireU32(nc_wire, 2u * sizeof(uint32_t)), 9u);
        ASSERT_EQ(std::string(reinterpret_cast<const char *>(nc_wire.data() + kArchBytesOffset), 9u), "nemochonk");
        // Overwrite profile architecture with same-length "deepseek4" while keeping geometry tag "nemochonk".
        std::memcpy(nc_wire.data() + kArchBytesOffset, "deepseek4", 9u);
        EXPECT_THROW((void)ModelMemoryProfile::deserialize(nc_wire.data(), nc_wire.size()), std::runtime_error);
    }

    // 3. Unknown codec tag and invalid presence tag on deserialize().
    {
        auto wire = createDeepSeekV4Profile().serialize();
        const size_t flag_off = geometryFlagOffset("deepseek4");
        ASSERT_EQ(wire[flag_off], 1u);
        const size_t tag_bytes_off = flag_off + 1u + sizeof(uint32_t);
        ASSERT_EQ(readWireU32(wire, flag_off + 1u), 9u);
        ASSERT_EQ(std::string(reinterpret_cast<const char *>(wire.data() + tag_bytes_off), 9u), "deepseek4");

        auto unknown_tag = wire;
        std::memcpy(unknown_tag.data() + tag_bytes_off, "unknown99", 9u);
        EXPECT_THROW((void)ModelMemoryProfile::deserialize(unknown_tag.data(), unknown_tag.size()), std::runtime_error);

        auto bad_presence = wire;
        bad_presence[flag_off] = 2u;
        EXPECT_THROW((void)ModelMemoryProfile::deserialize(bad_presence.data(), bad_presence.size()), std::runtime_error);
    }

    // 4. Truncated geometry payload (outer framing overrun AND codec-level short payload) on deserialize().
    for (const auto &profile : {createDeepSeekV4Profile(), createNemoChonkProfile()})
    {
        const auto wire = profile.serialize();
        const size_t flag_off = geometryFlagOffset(profile.architecture);
        ASSERT_EQ(wire[flag_off], 1u);
        const uint32_t tag_len = readWireU32(wire, flag_off + 1u);
        const size_t payload_len_off = flag_off + 1u + sizeof(uint32_t) + tag_len;
        const size_t payload_start = payload_len_off + sizeof(uint32_t);
        const uint32_t payload_len = readWireU32(wire, payload_len_off);
        ASSERT_GT(payload_len, sizeof(uint32_t));
        ASSERT_LE(payload_start + payload_len, wire.size());

        // Outer framing: declared payload_bytes exceeds available wire buffer.
        auto declared_overrun = wire;
        writeWireU32(declared_overrun, payload_len_off, payload_len + 64u);
        EXPECT_THROW((void)ModelMemoryProfile::deserialize(declared_overrun.data(), declared_overrun.size()),
                     std::runtime_error);

        // Outer framing: buffer cut mid-payload.
        EXPECT_THROW((void)ModelMemoryProfile::deserialize(wire.data(), payload_start + payload_len - 4u),
                     std::runtime_error);

        // Codec-level: payload_bytes shortened by 4 bytes (with trailing tensor count kept intact).
        auto short_payload = wire;
        writeWireU32(short_payload, payload_len_off, payload_len - static_cast<uint32_t>(sizeof(uint32_t)));
        short_payload.erase(
            short_payload.begin() + static_cast<std::ptrdiff_t>(payload_start + payload_len - sizeof(uint32_t)),
            short_payload.begin() + static_cast<std::ptrdiff_t>(payload_start + payload_len));
        EXPECT_THROW((void)ModelMemoryProfile::deserialize(short_payload.data(), short_payload.size()),
                     std::runtime_error);
    }

    // 5. Trailing geometry payload bytes inside the framed payload on deserialize() (all three codecs).
    for (const auto &profile : {createDeepSeekV4Profile(), createNemoChonkProfile(),
                                ModelMemoryProfile::fromGGUF(llaminar2::test::qwen4MetadataFixture())})
    {
        auto wire = profile.serialize();
        const size_t flag_off = geometryFlagOffset(profile.architecture);
        ASSERT_EQ(wire[flag_off], 1u);
        const uint32_t tag_len = readWireU32(wire, flag_off + 1u);
        const size_t payload_len_off = flag_off + 1u + sizeof(uint32_t) + tag_len;
        const size_t payload_start = payload_len_off + sizeof(uint32_t);
        const uint32_t payload_len = readWireU32(wire, payload_len_off);

        writeWireU32(wire, payload_len_off, payload_len + 1u);
        wire.insert(wire.begin() + static_cast<std::ptrdiff_t>(payload_start + payload_len), 0xABu);
        EXPECT_THROW((void)ModelMemoryProfile::deserialize(wire.data(), wire.size()), std::runtime_error);
    }

    // 6. Missing required qwen4exp geometry on both serialize() and deserialize().
    {
        auto missing = ModelMemoryProfile::fromGGUF(llaminar2::test::qwen4MetadataFixture());
        missing.model_geometry.reset();
        EXPECT_THROW((void)missing.serialize(), std::runtime_error);

        // Build a valid no-geometry wire buffer with an 8-byte generic architecture, then patch to "qwen4exp".
        ModelMemoryProfile generic_no_geom;
        generic_no_geom.architecture = "qwen35mo";
        auto wire = generic_no_geom.serialize();
        constexpr size_t kArchBytesOffset = 3u * sizeof(uint32_t);
        ASSERT_EQ(readWireU32(wire, 2u * sizeof(uint32_t)), 8u);
        ASSERT_EQ(wire[geometryFlagOffset("qwen35mo")], 0u);
        std::memcpy(wire.data() + kArchBytesOffset, "qwen4exp", 8u);
        EXPECT_THROW((void)ModelMemoryProfile::deserialize(wire.data(), wire.size()), std::runtime_error);
    }
}
