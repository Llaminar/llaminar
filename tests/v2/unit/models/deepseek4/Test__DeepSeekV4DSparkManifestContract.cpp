/**
 * @file Test__DeepSeekV4DSparkManifestContract.cpp
 * @brief Authenticate explicit DSpark directory pairing without payloads or devices.
 */
#include "DeepSeekV4MetadataFixture.h"
#include "models/deepseek4/DeepSeekV4DSparkManifest.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <array>
#include <functional>
#include <numeric>
#include <stdexcept>

namespace llaminar2::test
{
namespace
{
/** @return One synthetic dflash directory sharing the original target token IDs. */
GGUFModel draftDirectory(GGUFModel &target)
{
    GGUFValue tokens{.type = GGUFValueType::ARRAY, .array_length = target.vocab_size,
                     .array_element_type = GGUFValueType::STRING};
    for (unsigned i = 0; i < target.vocab_size; ++i)
        tokens.string_array_value.push_back("token-" + std::to_string(i));
    target.metadata["tokenizer.ggml.tokens"] = tokens;
    target.metadata["tokenizer.ggml.bos_token_id"] = dsv4Scalar(GGUFValueType::UINT32, 1u);
    target.metadata["tokenizer.ggml.eos_token_id"] = dsv4Scalar(GGUFValueType::UINT32, 2u);
    GGUFModel draft;
    draft.architecture = "dflash";
    draft.metadata = {{"tokenizer.ggml.tokens", tokens},
                      {"tokenizer.ggml.bos_token_id", target.metadata.at("tokenizer.ggml.bos_token_id")},
                      {"tokenizer.ggml.eos_token_id", target.metadata.at("tokenizer.ggml.eos_token_id")},
                      {"tokenizer.ggml.mask_token_id", dsv4Scalar(GGUFValueType::UINT32, 31u)},
                      {"tokenizer.ggml.padding_token_id", dsv4Scalar(GGUFValueType::UINT32, 30u)}};
    const std::pair<const char *, unsigned> integers[]{
        {"block_count", 1}, {"block_size", 5}, {"hash_layer_count", 0}, {"expert_gating_func", 4},
        {"embedding_length", 64}, {"context_length", 512}, {"attention.sliding_window", 4},
        {"attention.key_length", 128}, {"attention.value_length", 128}, {"rope.dimension_count", 64},
        {"attention.head_count_kv", 1}, {"attention.head_count", 4}, {"attention.output_group_count", 2},
        {"attention.output_lora_rank", 16}, {"attention.q_lora_rank", 32}, {"expert_count", 4},
        {"expert_feed_forward_length", 32}, {"expert_shared_count", 1}, {"expert_used_count", 2},
        {"hyper_connection.count", 4}, {"hyper_connection.sinkhorn_iterations", 20}};
    for (const auto &[name, value] : integers)
        draft.metadata[std::string("dflash.") + name] = dsv4Scalar(GGUFValueType::UINT32, value);
    const auto set = [&](const char *name, float value) {
        draft.metadata[std::string("dflash.") + name] = dsv4Scalar(GGUFValueType::FLOAT32, value);
    };
    set("rope.freq_base", 10000.0f);
    set("attention.layer_norm_rms_epsilon", 1e-6f);
    set("hyper_connection.epsilon", 1e-6f);
    set("expert_weights_scale", 1.5f);
    draft.metadata["dflash.expert_weights_norm"] = dsv4Scalar(GGUFValueType::BOOL, uint8_t{1});
    draft.metadata["dflash.attention.compress_ratios"] = dsv4Array(GGUFValueType::UINT32, std::vector{0u});
    draft.metadata["dflash.target_layers"] = dsv4Array(GGUFValueType::UINT32, std::vector{1u, 3u});
    for (const auto *key : {"dflash.swiglu_clamp_exp", "dflash.swiglu_clamp_shexp"})
        draft.metadata[key] = dsv4Array(GGUFValueType::FLOAT32, std::vector{10.0f});
    const auto tensor = [&](std::string name, std::vector<uint64_t> shape, GGUFTensorType type = GGUFTensorType::F32) {
        const auto cells = std::accumulate(shape.begin(), shape.end(), uint64_t{1}, std::multiplies<>{});
        if (shape.size() == 2) std::ranges::reverse(shape);
        GGUFTensorInfo desc{.name = std::move(name), .dimensions = std::move(shape), .type = type,
                            .offset = 0, .size_bytes = 0, .split_idx = 0};
        desc.size_bytes = (cells / (desc.isQuantized() ? desc.getBlockSize() : 1u)) * desc.getTypeSize();
        draft.tensors.push_back(std::move(desc));
    };
    tensor("fc.weight", {128,64}); tensor("enc.output_norm.weight", {64}); tensor("output_norm.weight", {64});
    tensor("output_hc_fn.weight", {256,4}); tensor("output_hc_base.weight", {4}); tensor("output_hc_scale.weight", {1});
    tensor("markov_w1.weight", {16,32}); tensor("markov_w2.weight", {16,32}); tensor("conf_proj.weight", {80,1});
    const auto stage = [&](const char *name, std::vector<uint64_t> shape, GGUFTensorType type = GGUFTensorType::F32) {
        tensor(std::string("blk.0.") + name + ".weight", std::move(shape), type);
    };
    stage("attn_norm", {64}); stage("ffn_norm", {64});
    for (const std::string base : {"hc_attn_", "hc_ffn_"})
    {
        stage((base + "fn").c_str(), {256,24});
        stage((base + "base").c_str(), {24});
        stage((base + "scale").c_str(), {3});
    }
    stage("attn_sinks", {4}); stage("attn_q_a", {64,32}); stage("attn_q_a_norm", {32});
    stage("attn_q_b", {32,512}); stage("attn_kv", {64,128}); stage("attn_kv_a_norm", {128});
    stage("attn_output_a", {256,32}); stage("attn_output_b", {32,64});
    stage("ffn_gate_inp", {64,4}); tensor("blk.0.exp_probs_b.bias", {4});
    stage("ffn_gate_exps", {64,32,4}, GGUFTensorType::MXFP4);
    stage("ffn_up_exps", {64,32,4}, GGUFTensorType::MXFP4);
    stage("ffn_down_exps", {32,64,4}, GGUFTensorType::MXFP4);
    stage("ffn_gate_shexp", {64,32}); stage("ffn_up_shexp", {64,32}); stage("ffn_down_shexp", {32,64});
    return draft;
}
}

TEST(DeepSeekV4DSparkManifestContract, SharesVocabularyButNotPaddingOrWeightOwnership)
{
    using namespace deepseek4;
    auto target = deepSeekV4MetadataFixture();
    auto draft = draftDirectory(target);
    const DeepSeekV4DSparkManifest manifest(target, draft);
    EXPECT_EQ(manifest.noiseToken(), 31);
    EXPECT_EQ(manifest.stages(), 1u);
    EXPECT_TRUE(std::ranges::equal(manifest.targetLayers(), std::array{0,2}));
    EXPECT_EQ(manifest.global(DSparkGlobalWeight::TargetEmbedding).file, DSparkFile::Target);
    EXPECT_EQ(manifest.global(DSparkGlobalWeight::TargetOutput).file, DSparkFile::Target);
    EXPECT_EQ(manifest.stage(0, DSparkStageWeight::KV).file, DSparkFile::Draft);
    draft.metadata.at("tokenizer.ggml.tokens").string_array_value[0] = "different";
    EXPECT_THROW(DeepSeekV4DSparkManifest(target, draft), std::invalid_argument);
}

TEST(DeepSeekV4DSparkManifestContract, RejectsInvalidCaptureBoundariesAndTensorExtent)
{
    using namespace deepseek4;
    auto target = deepSeekV4MetadataFixture();
    auto draft = draftDirectory(target);
    const auto valid = draft;
    draft.metadata.at("dflash.target_layers") = dsv4Array(GGUFValueType::UINT32, std::vector{1u, 4u});
    EXPECT_THROW(DeepSeekV4DSparkManifest(target, draft), std::invalid_argument);
    draft = valid;
    --draft.findTensor("blk.0.attn_kv.weight")->size_bytes;
    EXPECT_THROW(DeepSeekV4DSparkManifest(target, draft), std::invalid_argument);
    EXPECT_THROW(DeepSeekV4DSparkManifest(target, target), std::invalid_argument);
}
}
