/**
 * @file Test__DeepSeekV41Config.cpp
 * @brief Device-free contracts of the deepseek41 directory, stored records and Engram hash.
 *
 * Record and hash expectations come from the independent Python reference
 * (scripts/deepseek41/make_reference_golden.py), never from this implementation.
 */
#include "DeepSeekV41MetadataFixture.h"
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
    const DeepSeekV41Config c(deepSeekV41MetadataFixture());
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
    const DeepSeekV41Config c(deepSeekV41MetadataFixture());
    EXPECT_EQ(c.suffixInputs(4, 1000), 1000); // The last source compresses every row.
    EXPECT_EQ(c.suffixInputs(5, 1000), 16);   // 1 + 3 * 5
    EXPECT_EQ(c.suffixInputs(9, 1000), 4);
    EXPECT_EQ(c.suffixInputs(5, 7), 7);
    EXPECT_EQ(c.compressedStateBytes(1000), (500 + 500 + 1000) * (72u + 36u));
}

/** @brief However a prompt is split, a layer reads exactly the trailing rows that the last logits depend on. */
TEST(DeepSeekV41Config, ChunksShareOnePromptSuffix)
{
    const DeepSeekV41Config c(deepSeekV41MetadataFixture());
    for (const int prompt : {1, 3, 16, 17, 40})
        for (const int rows : {1, 4, 7, 40})
            for (int layer = 0; layer <= c.layers; ++layer)
            {
                int computed = 0;
                for (int first = 0; first < prompt; first += rows)
                {
                    const int chunk = std::min(rows, prompt - first), inputs = c.chunkInputs(layer, chunk, prompt - first - chunk);
                    // A row is an input exactly when it lies in the suffix.
                    EXPECT_EQ(inputs, std::max(0, first + chunk - std::max(first, prompt - c.suffixInputs(layer, prompt))));
                    computed += inputs;
                }
                EXPECT_EQ(computed, c.suffixInputs(layer, prompt)) << "layer " << layer << " prompt " << prompt << " chunks of " << rows;
            }
    EXPECT_EQ(c.chunkInputs(10, 8, 0), 1); // The vocabulary head.
    EXPECT_EQ(c.chunkInputs(10, 8, 1), 0);
}

TEST(DeepSeekV41Config, RejectsUnsupportedOrMalformedDirectories)
{
    const auto expectReject = [](const std::string &fragment, const std::function<void(GGUFModel &)> &edit) {
        GGUFModel model = deepSeekV41MetadataFixture();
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
    expectReject("reads FP32, BF16 and Q8_0 only", [](auto &m) { m.findTensor("blk.6.attn_output_a.weight")->type = GGUFTensorType::Q4_K; });
    expectReject("the mixer reads FP32 only", [](auto &m) { m.findTensor("blk.6.hc_ffn_fn.weight")->type = GGUFTensorType::BF16; });
    expectReject("on every layer", [](auto &m) { m.tensors.push_back({.name = "blk.0.exp_probs_b_vl.bias", .dimensions = {6}, .type = GGUFTensorType::F32}); });
}
