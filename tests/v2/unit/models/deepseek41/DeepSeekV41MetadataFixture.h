/**
 * @file DeepSeekV41MetadataFixture.h
 * @brief Device-free synthetic deepseek41 GGUF directory (metadata and tensor shapes only).
 */
#pragma once

#include "../deepseek4/DeepSeekV4MetadataFixture.h"

#include <algorithm>

namespace llaminar2::test
{
/** @brief Which layers of a synthetic directory have which part. The default compresses the release pattern to ten layers. */
struct DeepSeekV41LayerPattern
{
    std::size_t layers = 10;
    std::vector<std::int32_t> ratios{0, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0}; ///< With a trailing drafter entry, as in the release file.
    std::vector<std::int32_t> kvSources{1, 3, 4}, indexerSources{1, 3, 4, 7}, engramLayers{0, 2};
    /** @return The 40 layers of the released model. */
    static DeepSeekV41LayerPattern release()
    {
        DeepSeekV41LayerPattern p{.layers = 40, .ratios = {0, 0}, .kvSources = {2, 8, 14, 20}, .indexerSources = {2, 8, 14, 20, 24, 28, 32, 36}, .engramLayers = {1, 14}};
        p.ratios.insert(p.ratios.end(), 18, 2);
        p.ratios.insert(p.ratios.end(), 20, 1);
        p.ratios.push_back(0);
        return p;
    }
};
/** @brief Small directory with the layers of @p pattern. */
inline GGUFModel deepSeekV41MetadataFixture(const DeepSeekV41LayerPattern &pattern = {})
{
    constexpr std::uint64_t d = 64, heads = 4, hd = 128, rank = 32, groups = 2, low = 32, ih = 2, id = 64, ff = 64, experts = 6, vocab = 32;
    const auto layers = pattern.layers;
    const auto lastSource = static_cast<std::size_t>(pattern.kvSources.back());
    const auto has = [](const std::vector<std::int32_t> &list, std::size_t layer) { return std::ranges::find(list, static_cast<std::int32_t>(layer)) != list.end(); };
    GGUFModel model;
    model.architecture = "deepseek41";
    model.vocab_size = vocab;
    model.block_count = layers;
    model.embedding_length = d;
    model.head_count = heads;
    model.head_count_kv = 1;
    model.key_length = model.value_length = hd;
    model.context_length = 4096;
    const auto put = [&](const std::string &key, GGUFValue value) { model.metadata["deepseek41." + key] = std::move(value); };
    const auto u32 = [&](const std::string &key, std::uint32_t value) { put(key, dsv4Scalar(GGUFValueType::UINT32, value)); };
    const auto f32 = [&](const std::string &key, float value) { put(key, dsv4Scalar(GGUFValueType::FLOAT32, value)); };
    const auto i32s = [&](const std::string &key, const std::vector<std::int32_t> &v) { put(key, dsv4Array(GGUFValueType::INT32, v)); };
    const auto i64s = [&](const std::string &key, const std::vector<std::int64_t> &v) { put(key, dsv4Array(GGUFValueType::INT64, v)); };
    for (const auto &[key, value] : std::initializer_list<std::pair<const char *, std::uint32_t>>{
             {"block_count", static_cast<std::uint32_t>(layers)}, {"embedding_length", d}, {"attention.head_count", heads}, {"attention.head_count_kv", 1},
             {"attention.key_length", hd}, {"attention.value_length", hd}, {"rope.dimension_count", 32}, {"attention.q_lora_rank", rank},
             {"attention.output_group_count", groups}, {"attention.output_lora_rank", low / groups}, {"attention.sliding_window", 4},
             {"expert_count", experts}, {"expert_used_count", 2}, {"expert_feed_forward_length", ff}, {"expert_shared_count", 1},
             {"hash_layer_count", 0}, {"expert_gating_func", 4}, {"attention.indexer.head_count", ih}, {"attention.indexer.key_length", id},
             {"attention.indexer.top_k", 5}, {"attention.indexer.candidate_source_layer", static_cast<std::uint32_t>(lastSource)}, {"attention.indexer.candidate_top_k_blocks", 3},
             {"attention.indexer.candidate_block_size", 4}, {"hyper_connection.count", 4}, {"hyper_connection.sinkhorn_iterations", 20},
             {"context_length", 4096}, {"rope.scaling.original_context_length", 64}, {"ple.ngram_size", 3}, {"ple.heads_per_ngram", 2},
             {"embedding_length_per_layer_input", 32}, {"engram.compressed_vocab_size", 16}, {"engram.pad_token_id", 2}})
        u32(key, value);
    for (const auto &[key, value] : std::initializer_list<std::pair<const char *, float>>{
             {"expert_weights_scale", 1.5f}, {"hyper_connection.epsilon", 1e-6f}, {"attention.layer_norm_rms_epsilon", 1e-20f},
             {"rope.freq_base", 1e4f}, {"attention.compress_rope_freq_base", 1.6e5f}, {"rope.scaling.factor", 16.f},
             {"rope.scaling.yarn_beta_fast", 32.f}, {"rope.scaling.yarn_beta_slow", 1.f}})
        f32(key, value);
    put("expert_weights_norm", dsv4Scalar(GGUFValueType::BOOL, std::uint8_t{1}));
    for (const char *key : {"swiglu_clamp_exp", "swiglu_clamp_shexp"})
        put(key, dsv4Array(GGUFValueType::FLOAT32, std::vector<float>(layers, 10.f)));
    i32s("attention.compress_ratios", pattern.ratios);
    i32s("attention.kv_source_layers", pattern.kvSources);
    i32s("attention.indexer.source_layers", pattern.indexerSources);
    i32s("ple.layers", pattern.engramLayers);
    i64s("ple.layer_multipliers", {12345677, 7654321, 1111111, 9999991, 3333333, 5555555});
    i64s("ple.head_vocab_sizes", {11, 13, 17, 19, 23, 29, 31, 37});
    i64s("ple.head_offsets", {0, 11, 24, 41, 60, 83, 112, 143});
    std::vector<std::int32_t> map(vocab);
    for (std::size_t i = 0; i < map.size(); ++i) map[i] = static_cast<std::int32_t>(i / 2);
    i32s("engram.token_map", map);

    const auto tensor = [&](const std::string &name, std::vector<std::uint64_t> shape) {
        std::uint64_t bytes = 4;
        for (const auto extent : shape) bytes *= extent;
        model.tensors.push_back({.name = name, .dimensions = std::move(shape), .type = GGUFTensorType::F32, .offset = 0, .size_bytes = bytes, .split_idx = 0});
    };
    tensor("token_embd.weight", {vocab, d}); tensor("output.weight", {vocab, d}); tensor("output_norm.weight", {d});
    tensor("per_layer_token_embd.weight", {180, 32});
    for (std::size_t il = 0; il < layers; ++il)
    {
        const std::string p = "blk." + std::to_string(il) + ".";
        for (const char *part : {"attn", "ffn"})
        {
            tensor(p + "hc_" + part + "_fn.weight", {24, 4 * d}); tensor(p + "hc_" + part + "_base.weight", {24});
            tensor(p + "hc_" + part + "_scale.weight", {3}); tensor(p + part + "_norm.weight", {d});
        }
        tensor(p + "attn_q_a.weight", {rank, d}); tensor(p + "attn_q_a_norm.weight", {rank}); tensor(p + "attn_q_b.weight", {hd * heads, rank});
        tensor(p + "attn_kv.weight", {hd, d}); tensor(p + "attn_kv_a_norm.weight", {hd}); tensor(p + "attn_sinks.weight", {heads});
        tensor(p + "attn_output_a.weight", {low, hd * heads / groups}); tensor(p + "attn_output_b.weight", {d, low});
        if (has(pattern.kvSources, il))
        {
            tensor(p + "attn_compressor_kv.weight", {hd, d}); tensor(p + "attn_compressor_norm.weight", {hd});
            if (il != lastSource) tensor(p + "attn_compressor_gate.weight", {hd, d});
            tensor(p + "indexer.attn_k.weight", {id, hd}); tensor(p + "indexer.k_norm.weight", {id});
        }
        if (has(pattern.indexerSources, il)) { tensor(p + "indexer.attn_q_b.weight", {ih * id, rank}); tensor(p + "indexer.proj.weight", {ih, d}); }
        if (has(pattern.engramLayers, il)) { tensor(p + "engram_kv.weight", {5 * d, 4 * 32}); tensor(p + "engram_gate.weight", {4, d}); }
        tensor(p + "ffn_gate_inp.weight", {experts, d}); tensor(p + "exp_probs_b.bias", {experts});
        tensor(p + "ffn_gate_exps.weight", {d, ff, experts}); tensor(p + "ffn_up_exps.weight", {d, ff, experts}); tensor(p + "ffn_down_exps.weight", {ff, d, experts});
        tensor(p + "ffn_gate_shexp.weight", {ff, d}); tensor(p + "ffn_up_shexp.weight", {ff, d}); tensor(p + "ffn_down_shexp.weight", {d, ff});
    }
    return model;
}
} // namespace llaminar2::test
