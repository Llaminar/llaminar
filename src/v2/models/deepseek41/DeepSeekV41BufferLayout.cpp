/**
 * @file DeepSeekV41BufferLayout.cpp
 * @brief DeepSeek-V4.1 arena declarations, their formulas and the pre-attention scratch overlay.
 */
#include "DeepSeekV41BufferLayout.h"

#include "DeepSeekV41SizeArithmetic.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
using deepseek41::product;
using deepseek41::sum;
namespace
{
constexpr std::size_t kStreams = 4;
const std::vector<DeepSeekV41BufferDeclaration> kDeclarations{
    // Written by one mixer and read by the next sublayer, also across layers.
    {BufferId::DSV41_PRE, {"dsv41_pre", {"seq_len", "dsv41_streams"}, "fp32", BufferSemantic::InOut}},
    {BufferId::DSV41_POST, {"dsv41_post", {"seq_len", "dsv41_streams"}, "fp32", BufferSemantic::Scratch}},
    {BufferId::DSV41_COMB, {"dsv41_comb", {"seq_len", "dsv41_streams_square"}, "fp32", BufferSemantic::Scratch}},
    // Written by a selecting layer and read by the layers up to the next one.
    {BufferId::DSV41_SHORTLIST, {"dsv41_shortlist", {"seq_len", "dsv41_index_topk"}, "int32", BufferSemantic::InOut}},
    {BufferId::DSV41_CANDIDATES, {"dsv41_candidates", {"seq_len", "dsv41_candidate_blocks"}, "int32", BufferSemantic::InOut}},
    // State of the request.
    {BufferId::DSV41_RING, {"dsv41_ring", {"dsv41_ring_words"}, "int32", BufferSemantic::InOut}},
    {BufferId::DSV41_KV_POOL, {"dsv41_kv_pool", {"dsv41_kv_pool_words"}, "int32", BufferSemantic::InOut}},
    {BufferId::DSV41_INDEX_POOL, {"dsv41_index_pool", {"dsv41_index_pool_words"}, "int32", BufferSemantic::InOut}},
    {BufferId::DSV41_CARRY_KV, {"dsv41_carry_kv", {"dsv41_carry_elements"}, "fp32", BufferSemantic::InOut}},
    {BufferId::DSV41_CARRY_SCORE, {"dsv41_carry_score", {"dsv41_carry_elements"}, "fp32", BufferSemantic::InOut}},
    {BufferId::DSV41_TOKEN_HISTORY, {"dsv41_token_history", {"dsv41_token_history"}, "int32", BufferSemantic::InOut}},
    {BufferId::DSV41_SCRATCH, {"dsv41_scratch", {"dsv41_scratch_words"}, "fp32", BufferSemantic::Scratch}},
};

std::vector<std::pair<std::string, std::size_t>> formulas(const DeepSeekV41MemoryGeometry &g, int rows, int contextTokens)
{
    const DeepSeekV41StateLayout layout(g, contextTokens);
    return {
        {"dsv41_trunk", product(kStreams, g.hidden)},
        {"dsv41_streams", kStreams},
        {"dsv41_streams_square", kStreams * kStreams},
        {"dsv41_index_topk", g.index_topk},
        {"dsv41_candidate_blocks", g.candidate_blocks},
        {"dsv41_ring_words", layout.ringBankWords()},
        {"dsv41_kv_pool_words", layout.kvPoolBankWords()},
        {"dsv41_index_pool_words", layout.indexPoolBankWords()},
        {"dsv41_carry_elements", layout.carryBankElements()},
        // The n-grams that end at the next token need the order - 1 tokens before it.
        {"dsv41_token_history", std::max<std::size_t>(1, g.engram_order - 1u)},
        {"dsv41_scratch_words", DeepSeekV41PreAttentionScratch::resolve(layout, rows).words},
    };
}
} // namespace

DeepSeekV41PreAttentionScratch DeepSeekV41PreAttentionScratch::resolve(const DeepSeekV41StateLayout &layout, int rows)
{
    if (rows <= 0) throw std::invalid_argument("DeepSeek-V4.1 scratch requires positive rows");
    const auto &g = layout.geometry();
    const auto r = static_cast<std::size_t>(rows);
    DeepSeekV41PreAttentionScratch s{.rows = rows};
    for (std::size_t source = 0; source < layout.sources(); ++source)
        s.scoreStride = std::max(s.scoreStride, static_cast<std::size_t>(layout.poolRows(source)));
    s.scoreRows = static_cast<int>(std::min(r, std::max<std::size_t>(1, kDeepSeekV41ScoreBudgetBytes / sizeof(float) / s.scoreStride)));

    constexpr std::size_t kLine = 16; // 64-byte regions, so no two workers share a cache line across regions.
    std::size_t end = 0;
    const auto place = [&](std::size_t &offset, std::size_t extent) {
        offset = end;
        end = sum(end, product((extent + kLine - 1) / kLine, kLine));
    };
    place(s.engramIds, product(r, product(2, g.engram_rows_per_layer)));
    place(s.engramNative, product(r, product(g.engram_rows_per_layer, g.engram_row_bytes)) / 4 + 1);
    place(s.engramRows, product(r, product(g.engram_rows_per_layer, g.engram_row_elements)));
    place(s.engramProjected, product(r, product(kStreams + 1, g.hidden)));
    s.words = end;
    end = 0;
    place(s.windowKV, product(r, g.head_dim));
    place(s.compressorKV, product(r, g.head_dim));
    place(s.compressorScore, product(r, g.head_dim));
    place(s.latent, product(r, g.head_dim));
    place(s.indexKey, product(r, g.index_dim));
    place(s.queryRank, product(r, g.q_rank));
    place(s.query, product(r, product(g.heads, g.head_dim)));
    place(s.indexQuery, product(r, product(g.index_heads, g.index_dim)));
    place(s.indexWeights, product(r, g.index_heads));
    place(s.scores, product(static_cast<std::size_t>(s.scoreRows), s.scoreStride));
    place(s.attended, product(r, product(g.heads, g.head_dim)));
    place(s.outputLow, product(r, product(g.output_groups, g.output_rank)));
    place(s.mixes, product(r, (2 + kStreams) * kStreams));
    s.words = std::max(s.words, end);
    return s;
}

std::span<const DeepSeekV41BufferDeclaration> deepSeekV41BufferDeclarations() { return kDeclarations; }

void applyDeepSeekV41BufferLayout(GraphSchema &schema)
{
    const auto named = [&](const std::string &name) {
        const auto same = [&](const BufferSpec &spec) { return spec.name == name; };
        return std::ranges::any_of(schema.layer_buffers, same) || std::ranges::any_of(schema.model_buffers, same);
    };
    for (const auto &entry : kDeclarations)
        if (named(entry.spec.name)) throw std::invalid_argument("DeepSeek-V4.1 buffer layout was applied twice: " + entry.spec.name);
    const auto hidden = std::ranges::find(schema.model_buffers, std::string("hidden"), &BufferSpec::name);
    if (hidden == schema.model_buffers.end()) throw std::invalid_argument("DeepSeek-V4.1 schema has no hidden trunk");
    hidden->shape.back() = "dsv41_trunk";
    for (const auto &entry : kDeclarations) schema.layer_buffers.push_back(entry.spec);
}

void applyDeepSeekV41BufferGeometry(GraphResolverConfig &resolver, const DeepSeekV41MemoryGeometry &geometry, int rows, int contextTokens)
{
    for (const auto &[name, value] : formulas(geometry, rows, contextTokens)) resolver.custom_formulas[name] = value;
    for (const auto &entry : kDeclarations) resolver.buffer_name_to_id[entry.spec.name] = entry.id;
}

std::size_t deepSeekV41ArenaExtensionBytes(const DeepSeekV41MemoryGeometry &g, int rows, int contextTokens)
{
    const auto table = formulas(g, rows, contextTokens);
    std::size_t bytes = product(static_cast<std::size_t>(rows), product((kStreams - 1) * sizeof(float), g.hidden));
    for (const auto &entry : kDeclarations)
    {
        std::size_t elements = 1;
        for (const auto &axis : entry.spec.shape)
        {
            const auto found = std::ranges::find(table, axis, &std::pair<std::string, std::size_t>::first);
            if (axis != "seq_len" && found == table.end()) throw std::logic_error("DeepSeek-V4.1 declaration uses an unpublished dimension: " + axis);
            elements = product(elements, axis == "seq_len" ? static_cast<std::size_t>(rows) : found->second);
        }
        bytes = sum(bytes, product(elements, 4)); // Every root holds FP32 or INT32.
    }
    return bytes;
}
} // namespace llaminar2
