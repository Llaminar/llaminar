/**
 * @file DeepSeekV41BufferLayout.cpp
 * @brief DeepSeek-V4.1 arena declarations, their formulas and the pre-attention scratch overlay.
 */
#include "DeepSeekV41BufferLayout.h"

#include "DeepSeekV41SizeArithmetic.h"
#include "../../execution/qwen4exp/ImmutableLookupProtocol.h"
#include "../../kernels/deepseek41/DeepSeekV41Grids.h"
#include "../../utils/DebugEnv.h"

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
const std::vector<DeepSeekV41BufferDeclaration> kCPUDeclarations{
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
    {BufferId::DSV41_PREFIX_SLOTS, {"dsv41_prefix_slots", {"dsv41_prefix_slot_words"}, "int32", BufferSemantic::InOut}},
    {BufferId::DSV41_SCRATCH, {"dsv41_scratch", {"dsv41_scratch_words"}, "fp32", BufferSemantic::Scratch}},
};
const std::vector<DeepSeekV41BufferDeclaration> kGPUDeclarations = [] {
    auto all = kCPUDeclarations;
    // Written by one post grid and folded by the next pre grid.
    all.push_back({BufferId::DSV41_FFN_OUTPUT, {"dsv41_ffn_output", {"dsv41_ffn_output_elements"}, "fp32", BufferSemantic::Scratch}});
    // The card hashes, so it holds the token map and the received rows.
    all.push_back({BufferId::DSV41_TOKEN_MAP, {"dsv41_token_map", {"dsv41_vocab"}, "int32", BufferSemantic::InOut}});
    all.push_back({BufferId::DSV41_ENGRAM_NATIVE, {"dsv41_engram_native", {"dsv41_engram_native_words"}, "int32", BufferSemantic::Scratch}});
    all.push_back({BufferId::DSV41_CHUNK_WORDS, {"dsv41_chunk_words", {"dsv41_chunk_word_count"}, "int32", BufferSemantic::InOut}});
    all.push_back({BufferId::DSV41_ENGRAM_LOOKUP_STATE, {"dsv41_engram_lookup_state", {"dsv41_engram_lookup_words"}, "int32", BufferSemantic::InOut}});
    return all;
}();

std::vector<std::pair<std::string, std::size_t>> formulas(const DeepSeekV41MemoryGeometry &g, int rows, int contextTokens, int prefixSlots, DeepSeekV41ArenaProgram program,
                                                            const DeepSeekV41DenseShare &share)
{
    if (prefixSlots < 0) throw std::invalid_argument("DeepSeek-V4.1 needs a number of prefix slots");
    const DeepSeekV41StateLayout layout(g, contextTokens);
    const bool grids = program == DeepSeekV41ArenaProgram::GPUGrids;
    std::vector<std::pair<std::string, std::size_t>> all{
        {"dsv41_trunk", product(kStreams, g.hidden)},
        {"dsv41_streams", kStreams},
        {"dsv41_streams_square", kStreams * kStreams},
        {"dsv41_index_topk", g.index_topk},
        {"dsv41_candidate_blocks", g.candidate_blocks},
        {"dsv41_ring_words", layout.ringBankWords()},
        {"dsv41_kv_pool_words", layout.kvPoolBankWords()},
        {"dsv41_index_pool_words", layout.indexPoolBankWords()},
        {"dsv41_carry_elements", layout.carryBankElements()},
        {"dsv41_token_history", layout.tokenHistoryWords()},
        // A root has storage also when no conversation is kept.
        {"dsv41_prefix_slot_words", std::max<std::size_t>(1, product(static_cast<std::size_t>(prefixSlots), DeepSeekV41PrefixSlotLayout(layout).words))},
        {"dsv41_scratch_words", grids ? DeepSeekV41GridScratch::resolve(layout, rows, share).words : DeepSeekV41PreAttentionScratch::resolve(layout, rows).words},
    };
    if (grids)
    {
        all.emplace_back("dsv41_ffn_output_elements", DeepSeekV41FFNOutput::resolve(g, rows, static_cast<int>(share.participants)).elements);
        all.emplace_back("dsv41_vocab", g.vocab);
        all.emplace_back("dsv41_engram_native_words", product(static_cast<std::size_t>(rows), product(product(g.engram_layers.size(), g.engram_rows_per_layer), g.engram_row_bytes) / 4));
        all.emplace_back("dsv41_chunk_word_count", DeepSeekV41ChunkWords::rootWords(g.layers, debugEnv().runtime_debug.deepseek41_grid_records));
        all.emplace_back("dsv41_engram_lookup_words", sizeof(qwen4exp::ImmutableLookupDeviceState) / 4);
    }
    return all;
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

DeepSeekV41GridScratch DeepSeekV41GridScratch::resolve(const DeepSeekV41StateLayout &layout, int rows, const DeepSeekV41DenseShare &share)
{
    if (rows <= 0) throw std::invalid_argument("DeepSeek-V4.1 grid scratch requires positive rows");
    const auto &g = layout.geometry();
    const auto r = static_cast<std::size_t>(rows);
    constexpr std::size_t kLine = 16; // Vector loads need sixteen bytes; whole cache lines keep the regions apart.
    std::size_t end = 0, most = 0;
    const auto place = [&](std::size_t &offset, std::size_t extent) {
        offset = end;
        end = sum(end, product((extent + kLine - 1) / kLine, kLine));
        most = std::max(most, end);
    };
    DeepSeekV41GridScratch s{.rows = rows};
    for (std::size_t source = 0; source < layout.sources(); ++source) s.scoreStride = std::max(s.scoreStride, static_cast<std::size_t>(layout.poolRows(source)));
    s.blockStride = s.scoreStride / g.candidate_block_size + 1;
    constexpr std::size_t kMostPassRows = 512;
    s.attentionRows = static_cast<int>(std::min(r, kMostPassRows));
    s.scoreRows = static_cast<int>(std::clamp<std::size_t>(kDeepSeekV41GridScoreBudgetBytes / sizeof(float) / s.scoreStride, 1, std::min(r, kMostPassRows)));
    place(s.mixes, product(r, deepseek41::kMixStride));
    const auto shared = end;
    place(s.selection, deepseek41::SelectionScratch::kWords);
    const auto afterStreams = end;
    place(s.engramRows, product(r, product(g.engram_rows_per_layer, g.engram_row_elements)));
    place(s.engramProjected, product(r, product(kStreams + 1, g.hidden)));
    end = afterStreams;
    place(s.windowKV, product(r, g.head_dim));
    place(s.compressorKV, product(r, g.head_dim));
    place(s.compressorScore, product(r, g.head_dim));
    place(s.latent, product(r, g.head_dim));
    place(s.indexKey, product(r, g.index_dim));
    place(s.queryRank, product(r, g.q_rank));
    place(s.query, product(r, product(share.heads, g.head_dim)));
    place(s.indexQuery, product(r, product(g.index_heads, g.index_dim)));
    place(s.indexWeights, product(r, g.index_heads));
    place(s.scores, product(static_cast<std::size_t>(s.scoreRows), s.scoreStride));
    place(s.blockScores, product(static_cast<std::size_t>(s.scoreRows), s.blockStride));
    place(s.attentionWeights, product(static_cast<std::size_t>(s.attentionRows), deepseek41::attentionWeightElements(static_cast<int>(share.heads), static_cast<int>(g.window), static_cast<int>(g.index_topk))));
    place(s.attended, product(r, product(share.heads, g.head_dim)));
    place(s.outputLow, product(r, product(share.output_groups, g.output_rank)));
    end = shared;
    place(s.routerLogits, product(r, g.experts));
    place(s.experts, product(2, g.routes)); // Pointers.
    place(s.localRoutes, 1 + static_cast<std::size_t>(g.routes));
    place(s.hostedEntries, 1);
    place(s.laneOffsets, deepSeekV41LaneOffsetWords(r));
    place(s.expertRows, product(g.experts, static_cast<std::size_t>(deepseek41::expertRowWords(rows))));
    place(s.expertFirst, product(2, g.experts + 1u));
    place(s.routeOrder, product(r, g.routes));
    place(s.inputCodes, product(r, g.hidden / 4));
    place(s.inputScales, product(r, g.hidden / 32));
    place(s.activationCodes, product(r, product(g.routes, g.expert_width) / 4));
    place(s.activationScales, product(r, product(g.routes, g.expert_width) / 32));
    place(s.sharedGate, product(r, share.shared_width));
    place(s.sharedUp, product(r, share.shared_width));
    s.words = most;
    return s;
}

DeepSeekV41FFNOutput DeepSeekV41FFNOutput::resolve(const DeepSeekV41MemoryGeometry &g, int rows, int participants)
{
    const auto r = static_cast<std::size_t>(rows);
    DeepSeekV41FFNOutput f;
    f.shared = product(r, product(g.routes, g.hidden));
    f.routeWeights = sum(f.shared, product(r, g.hidden));
    f.routeIds = sum(f.routeWeights, product(r, g.routes));
    f.peerPart = product((sum(f.routeIds, product(r, g.routes)) + 15) / 16, 16);
    f.elements = participants > 1 ? sum(f.peerPart, product(r, g.hidden)) : sum(f.routeIds, product(r, g.routes));
    return f;
}

std::span<const DeepSeekV41BufferDeclaration> deepSeekV41BufferDeclarations(DeepSeekV41ArenaProgram program)
{
    return program == DeepSeekV41ArenaProgram::GPUGrids ? kGPUDeclarations : kCPUDeclarations;
}

void applyDeepSeekV41BufferLayout(GraphSchema &schema, DeepSeekV41ArenaProgram program)
{
    const auto declarations = deepSeekV41BufferDeclarations(program);
    const auto named = [&](const std::string &name) {
        const auto same = [&](const BufferSpec &spec) { return spec.name == name; };
        return std::ranges::any_of(schema.layer_buffers, same) || std::ranges::any_of(schema.model_buffers, same);
    };
    for (const auto &entry : declarations)
        if (named(entry.spec.name)) throw std::invalid_argument("DeepSeek-V4.1 buffer layout was applied twice: " + entry.spec.name);
    const auto hidden = std::ranges::find(schema.model_buffers, std::string("hidden"), &BufferSpec::name);
    if (hidden == schema.model_buffers.end()) throw std::invalid_argument("DeepSeek-V4.1 schema has no hidden trunk");
    hidden->shape.back() = "dsv41_trunk";
    for (const auto &entry : declarations) schema.layer_buffers.push_back(entry.spec);
}

void applyDeepSeekV41BufferGeometry(GraphResolverConfig &resolver, const DeepSeekV41MemoryGeometry &geometry, int rows, int contextTokens, int prefixSlots,
                                    DeepSeekV41ArenaProgram program, const std::optional<DeepSeekV41DenseShare> &share)
{
    for (const auto &[name, value] : formulas(geometry, rows, contextTokens, prefixSlots, program, share.value_or(DeepSeekV41DenseShare::whole(geometry)))) resolver.custom_formulas[name] = value;
    for (const auto &entry : deepSeekV41BufferDeclarations(program)) resolver.buffer_name_to_id[entry.spec.name] = entry.id;
}
} // namespace llaminar2
