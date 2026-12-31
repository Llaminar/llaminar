/**
 * @file Test__DeepSeekV41Config.cpp
 * @brief Device-free contracts of the deepseek41 directory, stored records and Engram hash.
 *
 * Record and hash expectations come from the independent Python reference
 * (scripts/deepseek41/make_reference_golden.py), never from this implementation.
 */
#include "../deepseek4/DeepSeekV4MetadataFixture.h"
#include "kernels/deepseek41/DeepSeekV41KVFormat.h"
#include "models/deepseek41/DeepSeekV41Config.h"

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <functional>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
#include "fixtures/deepseek41_reference_golden.inc"

/** @brief Small directory with the release layer pattern compressed to ten layers. */
GGUFModel fixture()
{
    constexpr std::uint64_t d = 64, heads = 4, hd = 128, rank = 32, groups = 2, low = 32, ih = 2, id = 64, ff = 32, experts = 6, vocab = 32;
    const std::vector<std::int32_t> ratios{0, 2, 2, 2, 1, 1, 1, 1, 1, 1, 0}; // Trailing drafter entry, as in the release file.
    constexpr std::size_t layers = 10;
    GGUFModel model;
    model.architecture = "deepseek41";
    model.vocab_size = vocab;
    const auto put = [&](const std::string &key, GGUFValue value) { model.metadata["deepseek41." + key] = std::move(value); };
    const auto u32 = [&](const std::string &key, std::uint32_t value) { put(key, dsv4Scalar(GGUFValueType::UINT32, value)); };
    const auto f32 = [&](const std::string &key, float value) { put(key, dsv4Scalar(GGUFValueType::FLOAT32, value)); };
    const auto i32s = [&](const std::string &key, const std::vector<std::int32_t> &v) { put(key, dsv4Array(GGUFValueType::INT32, v)); };
    const auto i64s = [&](const std::string &key, const std::vector<std::int64_t> &v) { put(key, dsv4Array(GGUFValueType::INT64, v)); };
    for (const auto &[key, value] : std::initializer_list<std::pair<const char *, std::uint32_t>>{
             {"block_count", layers}, {"embedding_length", d}, {"attention.head_count", heads}, {"attention.head_count_kv", 1},
             {"attention.key_length", hd}, {"attention.value_length", hd}, {"rope.dimension_count", 32}, {"attention.q_lora_rank", rank},
             {"attention.output_group_count", groups}, {"attention.output_lora_rank", low / groups}, {"attention.sliding_window", 4},
             {"expert_count", experts}, {"expert_used_count", 2}, {"expert_feed_forward_length", ff}, {"expert_shared_count", 1},
             {"hash_layer_count", 0}, {"expert_gating_func", 4}, {"attention.indexer.head_count", ih}, {"attention.indexer.key_length", id},
             {"attention.indexer.top_k", 5}, {"attention.indexer.candidate_source_layer", 4}, {"attention.indexer.candidate_top_k_blocks", 3},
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
    i32s("attention.compress_ratios", ratios);
    i32s("attention.kv_source_layers", {1, 3, 4});
    i32s("attention.indexer.source_layers", {1, 3, 4, 7});
    i32s("ple.layers", {0, 2});
    i64s("ple.layer_multipliers", {12345677, 7654321, 1111111, 9999991, 3333333, 5555555});
    i64s("ple.head_vocab_sizes", {11, 13, 17, 19, 23, 29, 31, 37});
    i64s("ple.head_offsets", {0, 11, 24, 41, 60, 83, 112, 143});
    std::vector<std::int32_t> map(vocab);
    for (std::size_t i = 0; i < map.size(); ++i) map[i] = static_cast<std::int32_t>(i / 2);
    i32s("engram.token_map", map);

    const auto tensor = [&](const std::string &name, std::vector<std::uint64_t> shape) {
        model.tensors.push_back({.name = name, .dimensions = std::move(shape), .type = GGUFTensorType::F32, .offset = 0, .size_bytes = 0, .split_idx = 0});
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
        if (il == 1 || il == 3 || il == 4)
        {
            tensor(p + "attn_compressor_kv.weight", {hd, d}); tensor(p + "attn_compressor_norm.weight", {hd});
            if (il != 4) tensor(p + "attn_compressor_gate.weight", {hd, d});
            tensor(p + "indexer.attn_k.weight", {id, hd}); tensor(p + "indexer.k_norm.weight", {id});
        }
        if (il == 1 || il == 3 || il == 4 || il == 7) { tensor(p + "indexer.attn_q_b.weight", {ih * id, rank}); tensor(p + "indexer.proj.weight", {ih, d}); }
        if (il == 0 || il == 2) { tensor(p + "engram_kv.weight", {5 * d, 4 * 32}); tensor(p + "engram_gate.weight", {4, d}); }
        tensor(p + "ffn_gate_inp.weight", {experts, d}); tensor(p + "exp_probs_b.bias", {experts});
        tensor(p + "ffn_gate_exps.weight", {d, ff, experts}); tensor(p + "ffn_up_exps.weight", {d, ff, experts}); tensor(p + "ffn_down_exps.weight", {ff, d, experts});
        tensor(p + "ffn_gate_shexp.weight", {ff, d}); tensor(p + "ffn_up_shexp.weight", {ff, d}); tensor(p + "ffn_down_shexp.weight", {d, ff});
    }
    return model;
}

template <class Format> void expectReferenceRecords(const Format &format, const std::uint32_t *expected)
{
    for (int row = 0; row < kGoldenRows; ++row)
    {
        std::array<float, 128> input;
        for (int i = 0; i < 128; ++i) input[i] = std::bit_cast<float>(kGoldenInput[row * 128 + i]);
        std::vector<std::uint8_t> record(format.bytes()), again(format.bytes());
        format.pack(input.data(), record.data());
        for (int i = 0; i < 128; ++i)
        {
            // Compare values: the reference may write -0 where the record keeps the sign of a rounded zero.
            ASSERT_EQ(format.value(record.data(), i), std::bit_cast<float>(expected[row * 128 + i])) << "row " << row << " channel " << i;
            input[i] = format.value(record.data(), i);
        }
        format.pack(input.data(), again.data());
        for (int i = 0; i < 128; ++i) ASSERT_EQ(format.value(again.data(), i), input[i]) << "repacking changed row " << row;
    }
}
} // namespace

TEST(DeepSeekV41Records, WindowMatchesReference) { expectReferenceRecords(deepseek41::WindowKVFormat{128}, kGoldenWindow); }
TEST(DeepSeekV41Records, CompressedMatchesReference) { expectReferenceRecords(deepseek41::CompressedKVFormat{128}, kGoldenCompressed); }
TEST(DeepSeekV41Records, IndexKeyMatchesReference) { expectReferenceRecords(deepseek41::IndexKeyFormat{128}, kGoldenIndex); }

TEST(DeepSeekV41Engram, ReleaseHashMatchesReference)
{
    DeepSeekV41EngramGeometry g;
    g.layers = {1, 14};
    g.maximumOrder = 4;
    g.headsPerOrder = 8;
    g.multipliers = kReleaseMultipliers;
    g.primes = kReleasePrimes;
    g.offsets = kReleaseOffsets;
    std::array<std::int32_t, 4> history;
    std::array<std::int64_t, 24> rows;
    ASSERT_EQ(kGoldenEngramRows.size(), kGoldenTokens.size() * 2 * rows.size());
    for (std::size_t at = 0; at < kGoldenTokens.size(); ++at)
        for (int layer = 0; layer < 2; ++layer)
        {
            for (std::size_t back = 0; back < history.size(); ++back)
                history[back] = back > at ? kReleaseCompressedPad : static_cast<std::int32_t>(kGoldenTokens[at - back]);
            g.hash(layer, history, rows);
            for (std::size_t i = 0; i < rows.size(); ++i)
                ASSERT_EQ(rows[i], kGoldenEngramRows[(at * 2 + layer) * rows.size() + i]) << "token " << at << " layer " << layer << " head " << i;
        }
    EXPECT_THROW(g.hash(2, history, rows), std::invalid_argument);
    EXPECT_THROW(g.hash(0, std::span(history).first(3), rows), std::invalid_argument);
}

TEST(DeepSeekV41Config, NamesTheOwnerOfEveryCrossLayerRead)
{
    const DeepSeekV41Config c(fixture());
    using K = DeepSeekV41AttentionKind;
    const std::array kinds{K::Window, K::Source, K::Reuse, K::Source, K::Source, K::Reuse, K::Reuse, K::Select, K::Reuse, K::Reuse};
    const std::array kv{-1, 1, 1, 3, 4, 4, 4, 4, 4, 4}, shortlist{-1, 1, 1, 3, 4, 4, 4, 7, 7, 7}, engram{0, -1, 1, -1, -1, -1, -1, -1, -1, -1};
    for (int il = 0; il < c.layers; ++il)
    {
        const auto &p = c.layer(il);
        EXPECT_EQ(p.kind, kinds[il]) << il;
        EXPECT_EQ(p.kvSource, kv[il]) << il;
        EXPECT_EQ(p.shortlistSource, shortlist[il]) << il;
        EXPECT_EQ(p.engramIndex, engram[il]) << il;
        EXPECT_EQ(p.publishesCandidates, il == 4) << il;
        EXPECT_EQ(p.usesCandidates, il == 7) << il;
        EXPECT_EQ(p.rope.yarn, il != 0) << il;
    }
    EXPECT_FALSE(c.visionCapable);
    EXPECT_EQ(c.engram.rows, 180u);
    EXPECT_EQ(c.engram.compressedPad, 1);
    EXPECT_THROW((void)c.layer(10), std::out_of_range);
}

TEST(DeepSeekV41Config, SuffixAndStateBytes)
{
    const DeepSeekV41Config c(fixture());
    EXPECT_EQ(c.suffixInputs(4, 1000), 1000); // The last source compresses every row.
    EXPECT_EQ(c.suffixInputs(5, 1000), 16);   // 1 + 3 * 5
    EXPECT_EQ(c.suffixInputs(9, 1000), 4);
    EXPECT_EQ(c.suffixInputs(5, 7), 7);
    EXPECT_EQ(c.compressedStateBytes(1000), (500 + 500 + 1000) * (72u + 36u));
}

TEST(DeepSeekV41Config, RejectsUnsupportedOrMalformedDirectories)
{
    const auto expectReject = [](const std::string &fragment, const std::function<void(GGUFModel &)> &edit) {
        GGUFModel model = fixture();
        edit(model);
        try { DeepSeekV41Config config(model); ADD_FAILURE() << "accepted: " << fragment; }
        catch (const std::invalid_argument &error) { EXPECT_NE(std::string(error.what()).find(fragment), std::string::npos) << error.what(); }
    };
    const auto i32 = [](std::vector<std::int32_t> v) { return dsv4Array(GGUFValueType::INT32, v); };
    expectReject("requires deepseek41", [](auto &m) { m.architecture = "deepseek4"; });
    expectReject("has no KV source", [&](auto &m) { m.metadata["deepseek41.attention.kv_source_layers"] = i32({3, 4}); });
    expectReject("must select its own shortlist", [&](auto &m) { m.metadata["deepseek41.attention.indexer.source_layers"] = i32({1, 4, 7}); });
    expectReject("must be the last KV source", [](auto &m) { m.metadata["deepseek41.attention.indexer.candidate_source_layer"] = dsv4Scalar(GGUFValueType::UINT32, 3u); });
    expectReject("cannot fill the shortlist", [](auto &m) { m.metadata["deepseek41.attention.indexer.candidate_top_k_blocks"] = dsv4Scalar(GGUFValueType::UINT32, 1u); });
    expectReject("increasing layer indices", [&](auto &m) { m.metadata["deepseek41.ple.layers"] = i32({2, 0}); });
    expectReject("must be contiguous", [](auto &m) { m.metadata["deepseek41.ple.head_offsets"] = dsv4Array(GGUFValueType::INT64, std::vector<std::int64_t>{0, 11, 24, 41, 60, 83, 112, 144}); });
    expectReject("exceeds 64 bits", [](auto &m) { m.metadata["deepseek41.ple.layer_multipliers"] = dsv4Array(GGUFValueType::INT64, std::vector<std::int64_t>{1, 1, 1, 1, 1, std::int64_t{1} << 60}); });
    expectReject("outside the compressed vocabulary", [](auto &m) { m.metadata["deepseek41.engram.compressed_vocab_size"] = dsv4Scalar(GGUFValueType::UINT32, 15u); });
    expectReject("token-id routing", [](auto &m) { m.metadata["deepseek41.hash_layer_count"] = dsv4Scalar(GGUFValueType::UINT32, 1u); });
    expectReject("blk.7.indexer.proj.weight", [](auto &m) { std::erase_if(m.tensors, [](const auto &t) { return t.name == "blk.7.indexer.proj.weight"; }); });
    expectReject("per_layer_token_embd.weight", [](auto &m) { m.findTensor("per_layer_token_embd.weight")->dimensions = {179, 32}; });
    expectReject("on every layer", [](auto &m) { m.tensors.push_back({.name = "blk.0.exp_probs_b_vl.bias", .dimensions = {6}, .type = GGUFTensorType::F32}); });
}
