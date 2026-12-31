/**
 * @file ReducedQwen4ExpGGUF.h
 * @brief Random Qwen4exp files with the published widths, but few layers and experts.
 *
 * Production accepts the published geometry only. A test that opens these files is linked
 * with a Qwen4ExpConfig and a ModelMemoryProfile that expect kReducedQwen4ExpLayers and
 * kReducedQwen4ExpExperts (see tests/v2/CMakeLists.txt).
 */
#pragma once

#include "utils/TinyModelGGUF.h"

namespace llaminar2::test
{
inline constexpr int kReducedQwen4ExpLayers = LLAMINAR_TEST_QWEN4EXP_LAYERS;
inline constexpr int kReducedQwen4ExpExperts = LLAMINAR_TEST_QWEN4EXP_EXPERTS;

/**
 * @param predictor Write the separate file of the MTP predictor instead of the model.
 * @param quiet All blocks change their input little, so model and predictor often agree on a token.
 */
inline void writeReducedQwen4Exp(const std::string &path, bool predictor, bool quiet = false)
{
    constexpr int kMain = kReducedQwen4ExpLayers, kExperts = kReducedQwen4ExpExperts;
    const int layers = kMain + predictor;
    constexpr int kWidth = 2560, kTrunk = 4 * kWidth, kRank = 320, kVocab = 248320, kTableRows = 1009;
    TinyGGUF model("qwen4exp");
    model.number("tokenizer.ggml.token_count", std::uint32_t(kVocab));
    for (const auto &[key, value] : std::vector<std::pair<std::string, std::uint32_t>>{
             {"embedding_length", kWidth}, {"hyper_connection.count", 4}, {"hyper_connection.low_rank", kRank},
             {"context_length", 262144}, {"block_count", std::uint32_t(layers)}, {"full_attention_interval", 4}, {"ssm.group_count", 16},
             {"ssm.time_step_rank", 48}, {"ssm.state_size", 128}, {"ssm.inner_size", 6144}, {"ssm.conv_kernel", 4},
             {"attention.head_count", 24}, {"attention.head_count_kv", 2}, {"attention.key_length", 256},
             {"attention.value_length", 256}, {"rope.dimension_count", 64}, {"attention.indexer.head_count", 4},
             {"attention.indexer.key_length", 128}, {"attention.indexer.top_k", 2048}, {"expert_count", kExperts},
             {"expert_used_count", 10}, {"expert_feed_forward_length", 640}, {"expert_shared_feed_forward_length", 640},
             {"ple.ngram_size", 3}, {"ple.heads_per_ngram", 8}, {"embedding_length_per_layer_input", 160},
             {"ple.conv_kernel", 4}, {"ple.eos_token_id", 248044}, {"feed_forward_length", 640}})
        model.set(key, value);
    model.set("attention.layer_norm_rms_epsilon", 1e-6f);
    model.set("rope.freq_base", 1e7f);
    if (predictor)
    {
        model.set("nextn_predict_layers", std::uint32_t{1});
        model.set("nextn_shared_target_tensors", true);
    }
    // The predictor's file must repeat the vocabulary.
    std::vector<std::string> tokens;
    for (int token = 0; token < kVocab; ++token) tokens.push_back("t" + std::to_string(token));
    model.number("tokenizer.ggml.tokens", tokens);
    model.set("rope.dimension_sections", std::vector<std::uint32_t>{11, 11, 10, 0});
    model.set("ple.layers", std::vector<std::uint32_t>{1});
    model.set("ple.layer_multipliers", std::vector<std::uint64_t>{(1ull << 44) + 1, (1ull << 44) + 3, (1ull << 44) + 7});
    std::vector<std::uint64_t> offsets, sizes(16, kTableRows);
    for (std::uint64_t head = 0; head < 16; ++head) offsets.push_back(head * kTableRows);
    model.set("ple.head_offsets", offsets);
    model.set("ple.head_vocab_sizes", sizes);
    std::vector<std::uint32_t> ratios;
    std::vector<bool> recurrent;
    for (int layer = 0; layer < layers; ++layer)
    {
        const bool sparse = layer >= kMain || (layer + 1) % 4 == 0;
        ratios.push_back(sparse && layer < kMain ? 4 : 0);
        recurrent.push_back(!sparse);
    }
    model.set("attention.compress_ratios", ratios);
    model.set("attention.recurrent_layers", recurrent);

    const float change = quiet ? 0.05f : 1.0f;
    const auto matrix = [&](const std::string &name, const std::vector<int> &shape, float gain = 1.0f) {
        model.nibbles(name, shape, GGUFTensorType::Q4_0, gain / std::sqrt(static_cast<float>(shape.back())) / 4.6f);
    };
    const auto connection = [&](const std::string &name, bool writes) {
        model.norm(name + "_norm.weight", kTrunk);
        matrix(name + "_down.weight", {kRank, kTrunk});
        matrix(name + "_up.weight", {kTrunk, kRank}, change);
        if (writes) model.control(name + "_inject.weight", {4, kTrunk});
    };
    if (!predictor)
    {
        matrix("token_embd.weight", {kVocab, kWidth}, std::sqrt(float{kWidth}));
        model.norm("output_norm.weight", kWidth);
        matrix("output.weight", {kVocab, kWidth}, 4.0f);
        connection("output_hc", false);
        model.nibbles("per_layer_token_embd.weight", {16 * kTableRows, 160}, GGUFTensorType::IQ4_NL, 0.02f);
    }
    for (int layer = predictor ? kMain : 0; layer < layers; ++layer)
    {
        const std::string block = "blk." + std::to_string(layer) + ".";
        if (!predictor) model.norm(block + "attn_norm.weight", kWidth);
        if (!predictor) model.norm(block + "post_attention_norm.weight", kWidth);
        connection(block + "hc_attn", true);
        connection(block + "hc_ffn", true);
        if (recurrent[layer])
        {
            matrix(block + "attn_qkv.weight", {10240, kWidth});
            matrix(block + "attn_gate.weight", {6144, kWidth});
            matrix(block + "ssm_out.weight", {kWidth, 6144}, change);
            model.matrix(block + "ssm_alpha.weight", {48, kWidth});
            model.matrix(block + "ssm_beta.weight", {48, kWidth});
            model.control(block + "ssm_conv1d.weight", {10240, 4});
            model.values(block + "ssm_a", {48}, -0.5f, 0.1f);
            model.values(block + "ssm_dt.bias", {48}, 0.0f, 0.5f);
            model.norm(block + "ssm_norm.weight", 128);
        }
        else
        {
            matrix(block + "attn_q.weight", {12288, kWidth});
            matrix(block + "attn_k.weight", {512, kWidth});
            matrix(block + "attn_v.weight", {512, kWidth});
            matrix(block + "attn_output.weight", {kWidth, 6144}, change);
            model.norm(block + "attn_q_norm.weight", 256);
            model.norm(block + "attn_k_norm.weight", 256);
            model.matrix(block + "indexer.q_proj.weight", {512, kWidth});
            model.matrix(block + "indexer.k_proj.weight", {128, kWidth});
            model.norm(block + "indexer.q_norm.weight", 128);
            model.norm(block + "indexer.k_norm.weight", 128);
        }
        if (layer >= kMain)
        {
            // Starts from the embedding of the next token.
            model.identity(block + "nextn.eh_proj.weight", kWidth, 2 * kWidth);
            model.norm(block + "nextn.enorm.weight", kWidth);
            model.norm(block + "nextn.hnorm.weight", kTrunk);
            connection(block + "nextn.hc_head", false);
        }
        if (layer == 1)
        {
            matrix(block + "ple_key.weight", {kTrunk, kWidth});
            matrix(block + "ple_value.weight", {kWidth, kWidth}, change);
            for (const char *name : {"ple_norm_key", "ple_norm_query", "ple_norm_conv"}) model.norm(block + name + ".weight", kTrunk);
            model.control(block + "ple_conv1d.weight", {kTrunk, 4});
        }
        model.control(block + "ffn_gate_inp.weight", {kExperts, kWidth});
        model.values(block + "ffn_gate_inp_shexp.weight", {kWidth}, 0.0f, 0.02f);
        for (const char *part : {"gate", "up", "down"})
        {
            const bool down = part[0] == 'd';
            const int rows = down ? kWidth : 640, columns = down ? 640 : kWidth;
            matrix(block + "ffn_" + part + "_exps.weight", {kExperts, rows, columns}, down ? change : 1.0f);
            matrix(block + "ffn_" + part + "_shexp.weight", {rows, columns}, down ? change : 1.0f);
        }
    }
    model.write(path);
}
inline void writeReducedQwen4ExpMain(const std::string &path) { writeReducedQwen4Exp(path, false); }
inline void writeQuietQwen4Exp(const std::string &path) { writeReducedQwen4Exp(path, false, true); }
inline void writeQuietQwen4ExpPredictor(const std::string &path) { writeReducedQwen4Exp(path, true, true); }
} // namespace llaminar2::test
