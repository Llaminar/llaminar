/**
 * @file DeepSeekV4BufferLayout.cpp
 * @brief Overflow-checked DeepSeek-V4 arena declarations, formulas and state offsets.
 *
 * Every size is produced once, by deepSeekV4Formulas(): the resolver receives
 * those formulas for allocation and deepSeekV4ArenaExtensionBytes() resolves
 * the same declarations through them for admission. Per-layer bank regions are
 * concatenated in model layer order; inside a region the sequence axis is
 * outermost, then rows, then the row payload (FP32 elements or packed words).
 */
#include "DeepSeekV4BufferLayout.h"
#include "DeepSeekV4BufferId.h"
#include "models/deepseek4/DeepSeekV4ResidentRoots.h"
#include "DeepSeekV4Config.h"
#include "DeepSeekV4GraphExtension.h"
#include "execution/moe/MoEIntermediateShardStaticGraphAdmission.h"
#include "memory/BufferArena.h"
#include "DeepSeekV4TensorParallelGeometry.h"
#include "DeepSeekV4ImagePreprocess.h"
#include "../GraphTypes.h"
#include "../../execution/local_execution/graph/GraphResolver.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace llaminar2
{
namespace
{
std::size_t product(std::size_t a, std::size_t b)
{
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("DeepSeek-V4 arena geometry exceeds addressable capacity");
    return a * b;
}

std::size_t sum(std::size_t a, std::size_t b)
{
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error("DeepSeek-V4 arena geometry exceeds addressable capacity");
    return a + b;
}

const std::vector<DeepSeekV4BufferDeclaration> declarations{
    {BufferId::EMBEDDING_ROWS, {"qfn_embedding_rows", {"seq_len", "d_model"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_HC_MIXES, {"dsv4_hc_mixes", {"seq_len", "dsv4_mix_width"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_HC_POST, {"dsv4_hc_post", {"seq_len", "dsv4_hc"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_HC_COMB, {"dsv4_hc_comb", {"seq_len", "dsv4_hc_square"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_QR, {"dsv4_qr", {"seq_len", "dsv4_q_rank"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_Q, {"dsv4_q", {"seq_len", "dsv4_q_width"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_COMP_KV, {"dsv4_comp_kv", {"seq_len", "dsv4_comp_width"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_COMP_SCORE, {"dsv4_comp_score", {"seq_len", "dsv4_comp_width"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_IDX_Q, {"dsv4_idx_q", {"seq_len", "dsv4_idx_q_width"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_IDX_W, {"dsv4_idx_w", {"seq_len", "dsv4_idx_heads"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_IDX_KV, {"dsv4_idx_kv", {"seq_len", "dsv4_idx_comp_width"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_IDX_SCORE, {"dsv4_idx_score", {"seq_len", "dsv4_idx_comp_width"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_IDX_SCORES, {"dsv4_idx_scores", {"dsv4_idx_score_rows", "dsv4_idx_score_blocks"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_IDX_SELECTED, {"dsv4_idx_selected", {"seq_len", "dsv4_idx_topk"}, "int32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_ATTN, {"dsv4_attn", {"seq_len", "dsv4_q_width"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_ATTN_PARTIAL, {"dsv4_attn_partial", {"dsv4_attn_partial_width"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_OA, {"dsv4_oa", {"seq_len", "dsv4_oa_width"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_ROUTER_LOGITS, {"dsv4_router_logits", {"seq_len", "dsv4_experts"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_ROUTE_IDS, {"dsv4_route_ids", {"seq_len", "dsv4_experts_used"}, "int32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_ROUTE_WEIGHTS, {"dsv4_route_weights", {"seq_len", "dsv4_experts_used"}, "fp32", BufferSemantic::Scratch}},
    {deepseek4::DSV4_RAW_RING, {"dsv4_raw_ring", {"dsv4_raw_ring_words"}, "int32", BufferSemantic::InOut}},
    {deepseek4::DSV4_COMP_RING_KV, {"dsv4_comp_ring_kv", {"dsv4_comp_state_elements"}, "fp32", BufferSemantic::InOut}},
    {deepseek4::DSV4_COMP_RING_SCORE, {"dsv4_comp_ring_score", {"dsv4_comp_state_elements"}, "fp32", BufferSemantic::InOut}},
    {deepseek4::DSV4_COMP_POOL, {"dsv4_comp_pool", {"dsv4_comp_pool_words"}, "int32", BufferSemantic::InOut}},
    {deepseek4::DSV4_IDX_RING_KV, {"dsv4_idx_ring_kv", {"dsv4_idx_state_elements"}, "fp32", BufferSemantic::InOut}},
    {deepseek4::DSV4_IDX_RING_SCORE, {"dsv4_idx_ring_score", {"dsv4_idx_state_elements"}, "fp32", BufferSemantic::InOut}},
    {deepseek4::DSV4_IDX_POOL, {"dsv4_idx_pool", {"dsv4_idx_pool_words"}, "int32", BufferSemantic::InOut}},
    // Live rows behind the last attention of a prefill whose head reads one row, and that row's token.
    {deepseek4::DSV4_TERMINAL_ROW, {"dsv4_terminal_row", {"dsv4_terminal_row_words"}, "int32", BufferSemantic::Scratch}},
    // Vision: request image rows (four learned sentinels at their type index,
    // then encoded IMAGE rows) and the per-position bank row (-1 = token
    // embedding). Uploaded at request admission; one element for text models.
    {deepseek4::DSV4_IMAGE_BANK, {"dsv4_image_bank", {"dsv4_image_bank_rows", "d_model"}, "fp32", BufferSemantic::InOut}},
    {deepseek4::DSV4_IMAGE_ROW_MAP, {"dsv4_image_row_map", {"dsv4_image_map_rows"}, "int32", BufferSemantic::InOut}},
};

/** @brief Sequence slots of every persistent bank (one request per graph today). */
constexpr std::size_t kSequences = 1;

std::size_t ceilDivSize(std::size_t a, std::size_t b) { return (a + b - 1) / b; }

void requireGeometry(const DeepSeekV4MemoryGeometry &g, int rows, int contextTokens)
{
    if (rows <= 0 || contextTokens <= 0 || !g.layers || !g.hidden || !g.hc || !g.window)
        throw std::invalid_argument("DeepSeek-V4 arena admission requires positive rows, context and geometry");
    if (!g.kvFormat().valid() || !g.indexerFormat().valid())
        throw std::invalid_argument("DeepSeek-V4 packed KV record geometry is not representable");
}

/**
 * @brief The one formula table: every custom dimension of every declaration.
 * @details "seq_len" is the admitted row count and is resolved by the caller.
 * @p localHeads / @p localGroups size the participant-local query/attention
 * scratch and wo_a output; a single participant passes every head and group.
 */
std::vector<std::pair<std::string, std::size_t>> deepSeekV4Formulas(const DeepSeekV4MemoryGeometry &g, int rows,
                                                                    int contextTokens, std::uint32_t localHeads,
                                                                    std::uint32_t localGroups)
{
    requireGeometry(g, rows, contextTokens);
    if (!localHeads || localHeads > g.heads || !localGroups || localGroups > g.o_groups)
        throw std::invalid_argument("DeepSeek-V4 participant must own a positive subset of the query heads and groups");
    const std::size_t context = static_cast<std::size_t>(contextTokens);
    const std::size_t csa_pool = ceilDivSize(context, 4), hca_pool = ceilDivSize(context, 128);
    const std::size_t kv_words = static_cast<std::size_t>(g.kvFormat().entryWords());
    const std::size_t idx_words = static_cast<std::size_t>(g.indexerFormat().entryWords());
    // Carried compressor state is 2 * ratio rows of the projection width.
    const std::size_t csa_state = product(2 * 4, 2ull * g.head_dim), hca_state = product(2 * 128, g.head_dim);
    const std::size_t idx_state = product(2 * 4, 2ull * g.index_head_dim);
    const std::size_t per_seq = kSequences;
    return {
        {"dsv4_trunk", product(g.hc, g.hidden)},
        {"dsv4_hc", g.hc},
        {"dsv4_hc_square", std::size_t{g.hc} * g.hc},
        {"dsv4_mix_width", (2ull + g.hc) * g.hc},
        {"dsv4_q_rank", g.q_rank},
        // Only the per-head query/attention scratch and the wo_a output are
        // participant-local; every bank and the indexer are replicated.
        {"dsv4_q_width", product(localHeads, g.head_dim)},
        // Only a single decode row uses these partials; CUDA addresses whole head tiles.
        {"dsv4_attn_partial_width", deepseek4::deepSeekV4SparseAttentionPartialElements(localHeads, g.head_dim)},
        {"dsv4_comp_width", 2ull * g.head_dim},
        {"dsv4_idx_q_width", product(g.index_heads, g.index_head_dim)},
        {"dsv4_idx_heads", g.index_heads},
        {"dsv4_idx_comp_width", 2ull * g.index_head_dim},
        {"dsv4_idx_topk", g.index_topk},
        {"dsv4_idx_score_rows", static_cast<std::size_t>(deepSeekV4IndexerScoreRows(rows, contextTokens))},
        {"dsv4_idx_score_blocks", csa_pool},
        {"dsv4_csa_pool_rows", csa_pool},
        {"dsv4_oa_width", product(localGroups, g.o_rank)},
        {"dsv4_experts", g.experts},
        {"dsv4_experts_used", g.experts_used},
        {"dsv4_raw_ring_words", product(product(product(g.layers, per_seq), g.window), kv_words)},
        {"dsv4_comp_state_elements", std::max<std::size_t>(1,
            sum(product(product(g.csa_layers, per_seq), csa_state), product(product(g.hca_layers, per_seq), hca_state)))},
        {"dsv4_comp_pool_words", std::max<std::size_t>(1,
            sum(product(product(g.csa_layers, per_seq), product(csa_pool, kv_words)),
                product(product(g.hca_layers, per_seq), product(hca_pool, kv_words))))},
        {"dsv4_idx_state_elements", std::max<std::size_t>(1, product(product(g.csa_layers, per_seq), idx_state))},
        {"dsv4_idx_pool_words", std::max<std::size_t>(1,
            product(product(g.csa_layers, per_seq), product(csa_pool, idx_words)))},
        {"dsv4_image_bank_rows", std::max<std::size_t>(1, g.image_bank_rows)},
        {"dsv4_terminal_row_words", 2},
        {"dsv4_image_map_rows", g.image_bank_rows ? product(per_seq, context) : std::size_t{1}},
    };
}

int ceilDiv(int a, int b) { return (a + b - 1) / b; }
} // namespace

int deepSeekV4IndexerScoreRows(int rows, int contextTokens)
{
    if (rows <= 0 || contextTokens <= 0)
        throw std::invalid_argument("DeepSeek-V4 indexer scratch requires positive rows and context");
    const std::size_t row_bytes = ceilDivSize(static_cast<std::size_t>(contextTokens), 4) * sizeof(float);
    const std::size_t budget_rows = std::max<std::size_t>(1, kDeepSeekV4IndexerScoreBudgetBytes / row_bytes);
    return static_cast<int>(std::min<std::size_t>(static_cast<std::size_t>(rows), budget_rows));
}

DeepSeekV4StateLayout deepSeekV4StateLayout(const DeepSeekV4Config &model, int maxRows, int contextTokens,
    deepseek4::IndexerStorage storage, int firstLayer)
{
    if (maxRows <= 0 || contextTokens <= 0)
        throw std::invalid_argument("DeepSeek-V4 state layout requires positive row and context envelopes");
    if (firstLayer < 0 || firstLayer >= model.layers())
        throw std::invalid_argument("DeepSeek-V4 state layout firstLayer is outside the model");
    DeepSeekV4StateLayout layout;
    layout.firstLayer = firstLayer;
    layout.sequences = static_cast<int>(kSequences);
    layout.window = model.window();
    layout.csaPoolRows = ceilDiv(contextTokens, 4);
    layout.hcaPoolRows = ceilDiv(contextTokens, 128);
    layout.csaBlocks = layout.csaPoolRows;
    layout.hcaBlocks = layout.hcaPoolRows;
    layout.indexerScoreRows = deepSeekV4IndexerScoreRows(maxRows, contextTokens);
    layout.kv = {model.headDim(), model.ropeDim()};
    layout.indexer = {model.indexerHeadDim(), storage};
    if (!layout.kv.valid() || !layout.indexer.valid() || layout.window <= 0)
        throw std::invalid_argument("DeepSeek-V4 packed KV record geometry is not representable");
    return layout;
}

std::size_t DeepSeekV4StateLayout::rawRingWordOffset(int layer, int sequence) const
{
    if (layer < firstLayer)
        throw std::out_of_range("DeepSeek-V4 rawRingWordOffset layer precedes stage firstLayer");
    const std::size_t local_layer = static_cast<std::size_t>(layer - firstLayer);
    const std::size_t region = product(product(static_cast<std::size_t>(sequences), window), kv.entryWords());
    return sum(product(local_layer, region),
               product(product(static_cast<std::size_t>(sequence), window), kv.entryWords()));
}

std::size_t DeepSeekV4StateLayout::compStateElementOffset(const DeepSeekV4Config &model, int layer, int sequence) const
{
    if (layer < firstLayer)
        throw std::out_of_range("DeepSeek-V4 compStateElementOffset layer precedes stage firstLayer");
    const auto region = [&](int ratio) {
        return product(2ull * ratio, ratio == 4 ? 2ull * model.headDim() : static_cast<std::size_t>(model.headDim()));
    };
    std::size_t offset = 0;
    for (int il = firstLayer; il < layer; ++il)
        if (const int ratio = model.layer(il).ratio) offset = sum(offset, product(sequences, region(ratio)));
    return sum(offset, product(static_cast<std::size_t>(sequence), region(model.layer(layer).ratio)));
}

std::size_t DeepSeekV4StateLayout::compPoolWordOffset(const DeepSeekV4Config &model, int layer, int sequence) const
{
    if (layer < firstLayer)
        throw std::out_of_range("DeepSeek-V4 compPoolWordOffset layer precedes stage firstLayer");
    const auto region = [&](int ratio) {
        return product(static_cast<std::size_t>(ratio == 4 ? csaPoolRows : hcaPoolRows), kv.entryWords());
    };
    std::size_t offset = 0;
    for (int il = firstLayer; il < layer; ++il)
        if (const int ratio = model.layer(il).ratio) offset = sum(offset, product(sequences, region(ratio)));
    return sum(offset, product(static_cast<std::size_t>(sequence), region(model.layer(layer).ratio)));
}

std::size_t DeepSeekV4StateLayout::indexerStateElementOffset(const DeepSeekV4Config &model, int layer,
                                                             int sequence) const
{
    if (layer < firstLayer)
        throw std::out_of_range("DeepSeek-V4 indexerStateElementOffset layer precedes stage firstLayer");
    const std::size_t region = product(8, 2ull * model.indexerHeadDim());
    std::size_t offset = 0;
    for (int il = firstLayer; il < layer; ++il)
        if (model.layer(il).ratio == 4) offset = sum(offset, product(sequences, region));
    return sum(offset, product(static_cast<std::size_t>(sequence), region));
}

std::size_t DeepSeekV4StateLayout::indexerPoolWordOffset(const DeepSeekV4Config &model, int layer, int sequence) const
{
    if (layer < firstLayer)
        throw std::out_of_range("DeepSeek-V4 indexerPoolWordOffset layer precedes stage firstLayer");
    const std::size_t region = product(static_cast<std::size_t>(csaPoolRows), indexer.entryWords());
    std::size_t offset = 0;
    for (int il = firstLayer; il < layer; ++il)
        if (model.layer(il).ratio == 4) offset = sum(offset, product(sequences, region));
    return sum(offset, product(static_cast<std::size_t>(sequence), region));
}

std::span<const DeepSeekV4BufferDeclaration> deepSeekV4BufferDeclarations() { return declarations; }

deepseek4::DeepSeekV4LayerArchive deepSeekV4LayerArchive(int ratio, int headDim, int indexerHeadDim)
{
    if (!(ratio == 0 || ratio == 4 || ratio == 128) || headDim <= 0 || indexerHeadDim <= 0)
        throw std::invalid_argument("DeepSeek-V4 archive layer requires a supported ratio and positive head widths");
    // Ratio 4 pools overlapping windows of two blocks, so its compressor
    // projects 2 * head_dim channels; ratio 128 projects head_dim.
    return {ratio, ratio == 0 ? 0 : (ratio == 4 ? 2 * headDim : headDim), ratio == 4 ? 2 * indexerHeadDim : 0};
}

deepseek4::DeepSeekV4ArchiveGeometry deepSeekV4ArchiveGeometry(const DeepSeekV4Config &model, int contextTokens,
    deepseek4::IndexerStorage storage, int firstLayer, int layerCount)
{
    const int count = layerCount < 0 ? model.layers() - firstLayer : layerCount;
    if (firstLayer < 0 || count <= 0 || firstLayer + count > model.layers())
        throw std::invalid_argument("DeepSeek-V4 archive layer slice is outside the model");
    const auto layout = deepSeekV4StateLayout(model, 1, contextTokens, storage, firstLayer);
    deepseek4::DeepSeekV4ArchiveGeometry geometry;
    geometry.window = layout.window;
    geometry.contextTokens = contextTokens;
    geometry.kvEntryBytes = static_cast<std::size_t>(layout.kv.entryBytes());
    geometry.indexerEntryBytes = static_cast<std::size_t>(layout.indexer.entryBytes());
    for (int il = firstLayer; il < firstLayer + count; ++il)
        geometry.layers.push_back(deepSeekV4LayerArchive(model.layer(il).ratio, model.headDim(), model.indexerHeadDim()));
    geometry.validate();
    return geometry;
}

deepseek4::DeepSeekV4ArchiveGeometry deepSeekV4ArchiveGeometry(const DeepSeekV4MemoryGeometry &g, int contextTokens)
{
    if (contextTokens <= 0 || g.csa_layers + g.hca_layers > g.layers)
        throw std::invalid_argument("DeepSeek-V4 planning archive geometry has inconsistent layer counts or context");
    deepseek4::DeepSeekV4ArchiveGeometry geometry;
    geometry.window = static_cast<int>(g.window);
    geometry.contextTokens = contextTokens;
    geometry.kvEntryBytes = static_cast<std::size_t>(g.kvFormat().entryBytes());
    geometry.indexerEntryBytes = static_cast<std::size_t>(g.indexerFormat().entryBytes());
    const int head_dim = static_cast<int>(g.head_dim), index_head_dim = static_cast<int>(g.index_head_dim);
    // Canonical order (window-only, ratio 4, ratio 128); see the header.
    for (uint32_t i = 0; i < g.layers - g.csa_layers - g.hca_layers; ++i)
        geometry.layers.push_back(deepSeekV4LayerArchive(0, head_dim, index_head_dim));
    for (uint32_t i = 0; i < g.csa_layers; ++i)
        geometry.layers.push_back(deepSeekV4LayerArchive(4, head_dim, index_head_dim));
    for (uint32_t i = 0; i < g.hca_layers; ++i)
        geometry.layers.push_back(deepSeekV4LayerArchive(128, head_dim, index_head_dim));
    geometry.validate();
    return geometry;
}

DeepSeekV4MemoryGeometry DeepSeekV4MemoryGeometry::fromConfig(const DeepSeekV4Config &m)
{
    const auto u = [](int v) { return static_cast<uint32_t>(v); };
    return {u(m.layers()), u(m.hidden()), u(m.hcMult()), u(m.heads()), u(m.headDim()), u(m.qLoraRank()),
            u(m.outputGroups()), u(m.outputLoraRank()), u(m.window()), u(m.indexerHeads()), u(m.indexerHeadDim()),
            u(m.indexerTopK()), u(m.experts()), u(m.expertsUsed()),
            u(m.countLayers(DeepSeekV4AttentionKind::Compressed)), u(m.countLayers(DeepSeekV4AttentionKind::Heavy)),
            u(m.ropeDim()), m.visionCapable() ? u(deepseek4::imageBankRows()) : 0u, [&] {
                std::vector<uint32_t> ratios;
                for (int layer = 0; layer < m.layers(); ++layer) ratios.push_back(u(m.layer(layer).ratio));
                return ratios;
            }()};
}

DeepSeekV4MemoryGeometry DeepSeekV4MemoryGeometry::slice(int first_layer, int last_layer) const
{
    const int total = static_cast<int>(layers);
    if (first_layer < 0 || last_layer < first_layer || last_layer >= total)
        throw std::invalid_argument("DeepSeek-V4 layer slice is outside [0, layers)");
    if (first_layer == 0 && last_layer == total - 1)
        return *this;
    if (compress_ratios.size() != layers)
        throw std::invalid_argument("DeepSeek-V4 PP layer slice requires per-layer compression ratios");
    DeepSeekV4MemoryGeometry sliced = *this;
    const auto begin = compress_ratios.begin() + first_layer;
    const auto end = compress_ratios.begin() + last_layer + 1;
    sliced.compress_ratios.assign(begin, end);
    sliced.layers = static_cast<uint32_t>(sliced.compress_ratios.size());
    sliced.csa_layers = static_cast<uint32_t>(std::count(sliced.compress_ratios.begin(), sliced.compress_ratios.end(), 4u));
    sliced.hca_layers = static_cast<uint32_t>(std::count(sliced.compress_ratios.begin(), sliced.compress_ratios.end(), 128u));
    if (first_layer > 0)
        sliced.image_bank_rows = 0u;
    return sliced;
}

DeepSeekV4MemoryGeometry::ServingLayer DeepSeekV4MemoryGeometry::servingLayer(int layer) const
{
    ServingLayer at;
    int section = 0;
    for (int index = 0;; ++index)
    {
        const auto ratio = compress_ratios.at(static_cast<std::size_t>(index));
        if (index == layer)
        {
            if (ratio) at.pool = section;
            if (ratio == 4) at.indexer = section + 1;
            return at;
        }
        section += ratio == 4 ? 2 : ratio ? 1 : 0;
        at.region += ratio == 4 ? 5 : ratio ? 3 : 1;
    }
}

std::size_t DeepSeekV4MemoryGeometry::servingDrafterRegion(std::size_t stage) const
{
    if (stage >= drafter_stages)
        throw std::out_of_range("DeepSeek-V4 serving drafter stage exceeds declared drafter stages");
    std::size_t region = 0;
    for (const auto ratio : compress_ratios)
        region += ratio == 4 ? 5 : ratio ? 3 : 1;
    return region + stage;
}

ModelServingState DeepSeekV4MemoryGeometry::servingState() const
{
    if (compress_ratios.size() != layers)
        throw std::logic_error("DeepSeek-V4 serving state needs the compression ratio of every layer");
    if (drafter_stages && (!drafter_stage_bytes || drafter_stage_bytes % sizeof(float) != 0))
        throw std::invalid_argument("DeepSeek-V4 serving drafter ring stage bytes must be a positive multiple of 4");
    ModelServingState state;
    for (const auto ratio : compress_ratios)
    {
        const auto tokens = static_cast<int>(ratio);
        state.regions.push_back(std::size_t{window} * static_cast<std::size_t>(kvFormat().entryWords()));
        const auto carried = [&](const deepseek4::CompressorGeometry &geometry) {
            const auto floats = static_cast<std::size_t>(geometry.stateRows()) * geometry.projectionWidth();
            state.regions.insert(state.regions.end(), 2, floats);
        };
        if (!ratio) continue;
        state.sections.push_back({.row_bytes = static_cast<std::size_t>(kvFormat().entryBytes()), .row_tokens = tokens});
        carried({tokens, static_cast<int>(head_dim), 1, deepseek4::CompressedStream::Attention, static_cast<int>(rope_dim)});
        if (ratio != 4) continue;
        state.sections.push_back({.row_bytes = static_cast<std::size_t>(indexerFormat().entryBytes()), .row_tokens = tokens});
        carried({tokens, static_cast<int>(index_head_dim), 1, deepseek4::CompressedStream::Indexer, 0});
    }
    for (uint32_t stage = 0; stage < drafter_stages; ++stage)
        state.regions.push_back(drafter_stage_bytes / sizeof(float));
    return state;
}

namespace
{
/** @return One filter shared by the schema and independent arena-byte check. */
bool includesDeepSeekV4Root(BufferId id, DeepSeekV4PromptImageLayout images)
{
    return images == DeepSeekV4PromptImageLayout::CheckpointBank ||
           (id != deepseek4::DSV4_IMAGE_BANK && id != deepseek4::DSV4_IMAGE_ROW_MAP);
}
}

std::size_t deepSeekV4ArenaExtensionBytes(const DeepSeekV4MemoryGeometry &g, int rows, int contextTokens)
{
    return deepSeekV4ParticipantArenaExtensionBytes(g, g.heads, g.o_groups, rows, contextTokens,
        deepSeekV4PromptImageLayout(g.image_bank_rows != 0, 1, PromptEmbeddingPeerPublication::None));
}

std::size_t deepSeekV4ParticipantArenaExtensionBytes(const DeepSeekV4MemoryGeometry &g, std::uint32_t localHeads,
                                                     std::uint32_t localGroups, int rows, int contextTokens,
                                                     DeepSeekV4PromptImageLayout images)
{
    const auto formulas = deepSeekV4Formulas(g, rows, contextTokens, localHeads, localGroups);
    const auto dimension = [&](const std::string &name) -> std::size_t {
        if (name == "seq_len") return static_cast<std::size_t>(rows);
        if (name == "d_model") return g.hidden;
        for (const auto &[key, value] : formulas)
            if (key == name) return value;
        throw std::logic_error("DeepSeek-V4 declaration uses an unpublished dimension: " + name);
    };
    std::size_t bytes = 0;
    for (const auto &entry : declarations)
    {
        if (!includesDeepSeekV4Root(entry.id, images)) continue;
        if (entry.spec.dtype != "fp32" && entry.spec.dtype != "int32")
            throw std::logic_error("DeepSeek-V4 declarations are 4-byte FP32/INT32 roots");
        std::size_t elements = 1;
        for (const auto &axis : entry.spec.shape) elements = product(elements, dimension(axis));
        bytes = sum(bytes, product(elements, 4));
    }
    // HIDDEN_STATE and RESIDUAL widen from hidden to hc * hidden.
    return sum(bytes, product(2 * static_cast<std::size_t>(rows), product(g.hc - 1, g.hidden) * sizeof(float)));
}

std::size_t deepSeekV4PersistentPoolBytes(const DeepSeekV4MemoryGeometry &g, int contextTokens)
{
    std::size_t bytes = 0;
    for (const auto &[key, value] : deepSeekV4Formulas(g, 1, contextTokens, g.heads, g.o_groups))
        if (key == "dsv4_comp_pool_words" || key == "dsv4_idx_pool_words") bytes = sum(bytes, product(value, 4));
    return bytes;
}

RoutedProjectionWorkspaceOwnership graphProjectionOwnership(const GraphConfig &config)
{
    const bool has_dsv4 = deepseek4::config(config) != nullptr;
    const bool native = has_dsv4 && config.default_device.is_cuda() &&
        config.moe.routed_compute_policy == RoutedExpertComputePolicy::TensorSharded &&
        config.tp_ctx && config.tp_ctx->isLocal() && config.tp_ctx->degree() > 1;
    const auto path = selectGPUIntermediateShardGraphPath(config.moe.routed_expert_plan.get(),
        config.default_device, native, has_dsv4, retainsMTPGraphCapacity(config.mtp));
    const auto owner = routedProjectionWorkspaceOwnership(path);
    if (owner == RoutedProjectionWorkspaceOwnership::NativeDeepSeekV4CUDAIntermediateShard &&
        (config.attention_state_owner != AttentionStateOwner::ModelBanks || config.isHybridQ16() ||
         !config.dense_tp_enabled || config.moe.shared_expert_gate))
        throw std::invalid_argument("DeepSeek-V4 resident roots require the native HC trunk and ungated shared fold");
    return owner;
}

void bindDeepSeekV4ResidentRoots(GraphSchema &schema, RoutedProjectionWorkspaceOwnership ownership)
{
    if (ownership == RoutedProjectionWorkspaceOwnership::IncludesGenericProjections) return;
    if (ownership != RoutedProjectionWorkspaceOwnership::NativeDeepSeekV4CUDAIntermediateShard)
        throw std::invalid_argument("DeepSeek-V4 unknown resident root policy");
    // Reject a foreign inherited schema before mutation. The canonical route
    // role is present in the generic F-shard schema but never leaves the
    // resident post program. Its actual scratch is already in the MoE BOM.
    const auto count = [&](BufferId id) {
        return std::ranges::count_if(schema.layer_buffers, [id](const auto &spec) {
            return BufferArena::bufferNameToId(spec.name) == id;
        });
    };
    for (auto id : residentRetiredRoots)
        if (count(id) != 1) throw std::invalid_argument("DeepSeek-V4 missing or duplicate inherited arena role");
    for (auto id : {BufferId::MOE_COMBINED_OUTPUT, BufferId::MOE_SHARED_EXPERT_OUTPUT,
                    BufferId::MOE_GATE_SCRATCH, BufferId::MOE_UP_SCRATCH})
        if (count(id) != 1) throw std::invalid_argument("DeepSeek-V4 missing or duplicate resident FFN root");
    std::erase_if(schema.layer_buffers, [](const auto &spec) {
        const auto id = BufferArena::bufferNameToId(spec.name);
        return std::ranges::find(residentRetiredRoots, id) != residentRetiredRoots.end();
    });
}

void applyDeepSeekV4BufferLayout(GraphSchema &schema, DeepSeekV4PromptImageLayout images,
    CoreAttentionActivationLayout attention)
{
    const bool model_roots = attention.query == deepseek4::DSV4_Q && attention.output == deepseek4::DSV4_ATTN;
    if (!model_roots && (attention.query != BufferId::Q_PROJ || attention.output != BufferId::ATTN_OUTPUT))
        throw std::invalid_argument("DeepSeek-V4 schema received a foreign core attention layout");
    const auto widen = [](BufferSpec &spec) {
        if (spec.name == "hidden" || spec.name == "residual") spec.shape.back() = "dsv4_trunk";
    };
    for (auto &spec : schema.model_buffers) widen(spec);
    for (auto &spec : schema.layer_buffers) widen(spec);
    // CUDA binds the model-specific query and attention output instead of the
    // two core layer roots. The standalone schema has no other decoder's roles.
    if (model_roots)
        std::erase_if(schema.layer_buffers, [](const BufferSpec &spec) {
            return spec.name == "Q" || spec.name == "attn_output";
        });
    for (const auto &entry : declarations)
    {
        if (!includesDeepSeekV4Root(entry.id, images)) continue;
        const auto duplicate = [&entry](const BufferSpec &spec) { return spec.name == entry.spec.name; };
        if (std::any_of(schema.layer_buffers.begin(), schema.layer_buffers.end(), duplicate) ||
            std::any_of(schema.model_buffers.begin(), schema.model_buffers.end(), duplicate))
            throw std::invalid_argument("DeepSeek-V4 buffer layout was applied twice: " + entry.spec.name);
        schema.layer_buffers.push_back(entry.spec);
    }
}

void applyDeepSeekV4RequestContext(GraphResolverConfig &resolver, const DeepSeekV4MemoryGeometry &g, int rows, int context_tokens)
{
    // The indexer scores the keys of the whole context, also those in pages.
    resolver.custom_formulas.at("dsv4_idx_score_rows") = static_cast<std::size_t>(deepSeekV4IndexerScoreRows(rows, context_tokens));
    resolver.custom_formulas.at("dsv4_idx_score_blocks") = ceilDivSize(static_cast<std::size_t>(context_tokens), 4);
    if (g.image_bank_rows) resolver.custom_formulas.at("dsv4_image_map_rows") = static_cast<std::size_t>(context_tokens);
}

void applyDeepSeekV4BufferGeometry(GraphResolverConfig &resolver, const DeepSeekV4MemoryGeometry &g,
                                   int rows, int contextTokens)
{
    applyDeepSeekV4BufferGeometry(resolver, g, rows, contextTokens,
        DeepSeekV4TensorParallelGeometry::partition(g, 1).shard(0));
}

void applyDeepSeekV4BufferGeometry(GraphResolverConfig &resolver, const DeepSeekV4MemoryGeometry &g,
                                   int rows, int contextTokens, const DeepSeekV4AttentionShard &shard)
{
    for (const auto &[key, value] : deepSeekV4Formulas(g, rows, contextTokens, shard.head_count, shard.group_count))
        resolver.custom_formulas[key] = value;
    for (const auto &entry : declarations)
    {
        const auto [found, inserted] = resolver.buffer_name_to_id.emplace(entry.spec.name, entry.id);
        if (!inserted && found->second != entry.id)
            throw std::invalid_argument("DeepSeek-V4 buffer name is already bound to another identity: " + entry.spec.name);
    }
}
} // namespace llaminar2
