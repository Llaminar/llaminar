/**
 * @file Test__DeepSeekV41BufferLayout.cpp
 * @brief Device-free contracts of the deepseek41 banks: offsets, scratch overlay, admission bytes and state owner.
 */
#include "DeepSeekV41MetadataFixture.h"
#include "execution/mtp/GenerationRequestSeeds.h"
#include "memory/DeviceArgmaxArenaGeometry.h"
#include "memory/GraphArenaStorageLayout.h"
#include "models/deepseek41/DeepSeekV41BufferLayout.h"
#include "models/deepseek41/DeepSeekV41Config.h"
#include "models/deepseek41/DeepSeekV41Schema.h"
#include "models/deepseek41/DeepSeekV41TensorParallel.h"
#include "planning/ActivationMemoryEstimator.h"
#include "planning/DeepSeekV41DenseTPAdmission.h"
#include "planning/ModelMemoryProfile.h"
#include "planning/WorkspaceMemoryEstimator.h"
#include "utils/DebugEnv.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <vector>

using namespace llaminar2;
using namespace llaminar2::test;

namespace
{
DeepSeekV41MemoryGeometry tiny() { return DeepSeekV41MemoryGeometry::fromConfig(DeepSeekV41Config(deepSeekV41MetadataFixture())); }

/** @brief Release dimensions, from the published directory. */
DeepSeekV41MemoryGeometry release()
{
    return {.layers = 40, .hidden = 5120, .heads = 64, .head_dim = 512, .q_rank = 1280, .output_groups = 8, .output_rank = 1024,
            .window = 128, .index_heads = 32, .index_dim = 128, .index_topk = 512, .candidate_blocks = 2048, .candidate_block_size = 8,
            .vocab = 129280, .experts = 384, .routes = 6, .expert_width = 2304,
            .engram_order = 4, .engram_rows_per_layer = 24, .engram_row_elements = 256, .engram_table_type = 8, .engram_row_bytes = 272,
            .engram_table_rows = 768022850, .engram_layers = {1, 14},
            .source_layers = {2, 8, 14, 20}, .source_ratios = {2, 2, 2, 1}};
}

/** @return Bytes of every model-owned root plus the three additional streams of the trunk, written out from the design. */
std::size_t arenaExtensionBytes(const DeepSeekV41MemoryGeometry &g, int rows, int context, int slots)
{
    const DeepSeekV41StateLayout layout(g, context);
    const std::size_t mixer = 4 + 4 + 4 * 4, selection = g.index_topk + g.candidate_blocks;
    return 4 * (static_cast<std::size_t>(rows) * (3 * g.hidden + mixer + selection) + layout.ringBankWords() + layout.kvPoolBankWords() +
                layout.indexPoolBankWords() + 2 * layout.carryBankElements() + (g.engram_order - 1) +
                std::max<std::size_t>(1, static_cast<std::size_t>(slots) * DeepSeekV41PrefixSlotLayout(layout).words) +
                DeepSeekV41PreAttentionScratch::resolve(layout, rows).words);
}
} // namespace

TEST(DeepSeekV41BufferLayout, BanksFollowTheKVSources)
{
    const DeepSeekV41StateLayout layout(tiny(), 100);
    EXPECT_EQ(layout.geometry().source_layers, (std::vector<std::uint32_t>{1, 3, 4}));
    EXPECT_EQ(layout.geometry().source_ratios, (std::vector<std::uint32_t>{2, 2, 1}));
    EXPECT_EQ(layout.sourceOrdinal(3), 1);
    EXPECT_EQ(layout.sourceOrdinal(2), -1);
    EXPECT_EQ(layout.sourceOrdinal(-1), -1);
    // head_dim 128: a window record has 128 + 4 bytes, a compressed one 64 + 8; index_dim 64: 32 + 2, padded to 36.
    EXPECT_EQ(layout.ringWords(), 4u * 33u);
    EXPECT_EQ(layout.ringOffset(9), 9u * 4u * 33u);
    EXPECT_EQ(layout.kvPoolOffset(2), (50u + 50u) * 18u);
    EXPECT_EQ(layout.kvPoolBankWords(), (50u + 50u + 100u) * 18u);
    EXPECT_EQ(layout.indexPoolBankWords(), (50u + 50u + 100u) * 9u);
    EXPECT_EQ(layout.carryOffset(1), 2u * 128u);
    EXPECT_EQ(layout.carryBankElements(), 2u * 2u * 128u) << "ratio 1 has no open group";
    EXPECT_THROW((void)layout.ringOffset(10), std::out_of_range);
    EXPECT_THROW(DeepSeekV41StateLayout(tiny(), 0), std::invalid_argument);
    auto broken = tiny();
    broken.source_ratios.pop_back();
    EXPECT_THROW(broken.validate(), std::invalid_argument);
}

TEST(DeepSeekV41BufferLayout, ContextStateOfTheReleaseModelIs890BytesPerToken)
{
    constexpr int context = 1 << 20;
    const DeepSeekV41StateLayout layout(release(), context);
    EXPECT_EQ((layout.kvPoolBankWords() + layout.indexPoolBankWords()) * 4, std::size_t{890} * context);
}

TEST(DeepSeekV41BufferLayout, ScratchRegionsOfOneStageDoNotOverlap)
{
    for (const auto &geometry : {tiny(), release()})
        for (const int rows : {1, 7, 512})
        {
            const DeepSeekV41StateLayout layout(geometry, 70000);
            const auto s = DeepSeekV41PreAttentionScratch::resolve(layout, rows);
            const auto &g = geometry;
            const std::size_t r = rows;
            std::vector<std::pair<std::size_t, std::size_t>> regions{
                {s.windowKV, r * g.head_dim}, {s.compressorKV, r * g.head_dim}, {s.compressorScore, r * g.head_dim}, {s.latent, r * g.head_dim},
                {s.indexKey, r * g.index_dim}, {s.queryRank, r * g.q_rank}, {s.query, r * g.heads * g.head_dim},
                {s.indexQuery, r * g.index_heads * g.index_dim}, {s.indexWeights, r * g.index_heads}, {s.scores, s.scoreRows * s.scoreStride},
                {s.attended, r * g.heads * g.head_dim}, {s.outputLow, r * g.output_groups * g.output_rank}, {s.mixes, r * 24}};
            std::ranges::sort(regions);
            for (std::size_t i = 0; i + 1 < regions.size(); ++i) EXPECT_LE(regions[i].first + regions[i].second, regions[i + 1].first);
            EXPECT_LE(regions.back().first + regions.back().second, s.words);
            EXPECT_LE(s.engramIds + r * 2 * g.engram_rows_per_layer, s.engramNative);
            EXPECT_LE(s.engramNative * 4 + r * g.engram_rows_per_layer * g.engram_row_bytes, s.engramRows * 4);
            EXPECT_LE(s.engramRows + r * g.engram_rows_per_layer * g.engram_row_elements, s.engramProjected);
            EXPECT_LE(s.engramProjected + r * 5 * g.hidden, s.words);
            EXPECT_GE(s.scoreRows, 1);
            EXPECT_TRUE(s.scoreRows == 1 || s.scoreRows * s.scoreStride * sizeof(float) <= kDeepSeekV41ScoreBudgetBytes);
        }
}

/** @brief A GPU grid's regions: what one wave writes and a later wave reads must not share words, for one row and for a chunk. */
TEST(DeepSeekV41BufferLayout, GridRegionsThatLiveTogetherDoNotOverlap)
{
    for (const auto &g : {tiny(), release()})
        for (const std::size_t r : {1u, 63u, 512u, 2048u})
        {
            const DeepSeekV41StateLayout layout(g, 70000);
            const auto s = DeepSeekV41GridScratch::resolve(layout, static_cast<int>(r), DeepSeekV41DenseShare::whole(g));
            using Region = std::pair<std::size_t, std::size_t>;
            const auto apart = [&](std::vector<Region> regions) {
                std::ranges::sort(regions);
                for (std::size_t i = 0; i + 1 < regions.size(); ++i) EXPECT_LE(regions[i].first + regions[i].second, regions[i + 1].first) << i;
                EXPECT_LE(regions.back().first + regions.back().second, s.words);
                for (const auto &[offset, extent] : regions) EXPECT_EQ(offset % 4, 0u) << "vector loads need sixteen bytes";
            };
            std::size_t entries = 0;
            for (std::size_t source = 0; source < layout.sources(); ++source) entries = std::max<std::size_t>(entries, layout.poolRows(source));
            EXPECT_EQ(s.scoreStride, entries);
            EXPECT_GE(s.blockStride * g.candidate_block_size, entries);
            EXPECT_TRUE(s.scoreRows >= 1 && s.scoreRows <= static_cast<int>(r) && s.attentionRows >= 1 && s.attentionRows <= static_cast<int>(r));
            const std::size_t scored = s.scoreRows, attending = s.attentionRows, width = g.heads * g.head_dim;
            const Region mixes{s.mixes, r * 32}, selection{s.selection, 6144};
            apart({mixes, selection, {s.engramRows, r * g.engram_rows_per_layer * g.engram_row_elements}, {s.engramProjected, r * 5 * g.hidden}});
            apart({mixes, selection, {s.windowKV, r * g.head_dim}, {s.compressorKV, r * g.head_dim}, {s.compressorScore, r * g.head_dim}, {s.latent, r * g.head_dim},
                   {s.indexKey, r * g.index_dim}, {s.queryRank, r * g.q_rank}, {s.query, r * width}, {s.indexQuery, r * g.index_heads * g.index_dim}, {s.indexWeights, r * g.index_heads},
                   {s.scores, scored * s.scoreStride}, {s.blockScores, scored * s.blockStride}, {s.attentionWeights, attending * g.heads * (g.window + g.index_topk)}, {s.attended, r * width},
                   {s.outputLow, r * g.output_groups * g.output_rank}});
            apart({mixes, {s.routerLogits, r * g.experts}, {s.experts, 2 * g.routes}, {s.expertRows, g.experts * ((r + 31) / 32)}, {s.expertFirst, 2 * (g.experts + 1)},
                   {s.routeOrder, r * g.routes}, {s.inputCodes, r * g.hidden / 4}, {s.inputScales, r * g.hidden / 32}, {s.activationCodes, r * g.routes * g.expert_width / 4},
                   {s.activationScales, r * g.routes * g.expert_width / 32}, {s.sharedGate, r * g.expert_width}, {s.sharedUp, r * g.expert_width}});
            const auto f = DeepSeekV41FFNOutput::resolve(g, static_cast<int>(r), 1);
            EXPECT_EQ(f.elements, r * (g.routes * g.hidden + g.hidden + 2 * g.routes));
            // Two cards compute half of the heads and of the shared expert each, and keep room for one part of the other card.
            const DeepSeekV41DenseShare half{g.heads / 2, g.output_groups / 2, g.expert_width / 2, 2};
            const auto both = DeepSeekV41FFNOutput::resolve(g, static_cast<int>(r), 2);
            EXPECT_TRUE(both.slots == f.slots && both.shared == f.shared && both.routeWeights == f.routeWeights && both.routeIds == f.routeIds);
            EXPECT_TRUE(both.peerPart >= f.elements && both.peerPart % 16 == 0 && both.elements == both.peerPart + r * g.hidden);
            EXPECT_LT(DeepSeekV41GridScratch::resolve(layout, static_cast<int>(r), half).words, s.words);
        }
    // Scores of a million positions stay inside their budget: fewer rows share a pass.
    const auto longest = DeepSeekV41GridScratch::resolve(DeepSeekV41StateLayout(release(), 1 << 20), 2048, DeepSeekV41DenseShare::whole(release()));
    EXPECT_EQ(longest.scoreRows, 64);
    EXPECT_LE(longest.scoreRows * longest.scoreStride * sizeof(float), kDeepSeekV41GridScoreBudgetBytes);
    EXPECT_THROW((void)DeepSeekV41GridScratch::resolve(DeepSeekV41StateLayout(release(), 4096), 0, DeepSeekV41DenseShare::whole(release())), std::invalid_argument);
}

/** @brief A card holds the token map and the lookup lane; a CPU participant does not pay for them. */
TEST(DeepSeekV41BufferLayout, OnlyAGPUArenaHoldsTheExchange)
{
    const auto cpu = deepSeekV41BufferDeclarations(), gpu = deepSeekV41BufferDeclarations(DeepSeekV41ArenaProgram::GPUGrids);
    for (const auto id : {BufferId::DSV41_TOKEN_MAP, BufferId::DSV41_ENGRAM_NATIVE, BufferId::DSV41_ENGRAM_LOOKUP_STATE, BufferId::DSV41_FFN_OUTPUT, BufferId::DSV41_CHUNK_WORDS})
    {
        EXPECT_EQ(std::ranges::count(cpu, id, &DeepSeekV41BufferDeclaration::id), 0);
        EXPECT_EQ(std::ranges::count(gpu, id, &DeepSeekV41BufferDeclaration::id), 1);
    }
    GraphResolverConfig resolver;
    applyDeepSeekV41BufferGeometry(resolver, release(), 2048, 1 << 20, 0, DeepSeekV41ArenaProgram::GPUGrids);
    EXPECT_EQ(resolver.custom_formulas.at("dsv41_vocab"), 129280u);
    EXPECT_EQ(resolver.custom_formulas.at("dsv41_engram_native_words") * 4, 2048u * 48u * 272u);
    EXPECT_EQ(resolver.custom_formulas.at("dsv41_engram_lookup_words") * 4, 64u);
}

/** @brief What one saved conversation costs on a card: the pools of the whole context, the rings of 40 layers, and one row of logits. */
TEST(DeepSeekV41BufferLayout, PrefixSlotHoldsTheStateOfOneConversation)
{
    constexpr int context = 32704;
    const DeepSeekV41StateLayout state(release(), context);
    const DeepSeekV41PrefixSlotLayout slot(state);
    EXPECT_LE(slot.ring + state.ringBankWords(), slot.kvPool);
    EXPECT_LE(slot.kvPool + state.kvPoolBankWords(), slot.indexPool);
    EXPECT_LE(slot.indexPool + state.indexPoolBankWords(), slot.carryKV);
    EXPECT_LE(slot.carryKV + state.carryBankElements(), slot.carryScore);
    EXPECT_LE(slot.carryScore + state.carryBankElements(), slot.tokenHistory);
    EXPECT_LE(slot.tokenHistory + 3, slot.logits);
    EXPECT_LE(slot.logits + 129280, slot.words);
    const std::size_t rings = std::size_t{40} * 128 * 528, pools = std::size_t{890} * context, open = 2 * 3 * 2 * 512 * 4, logits = std::size_t{129280} * 4;
    EXPECT_GE(slot.words * 4, rings + pools + open + logits + 12);
    EXPECT_LE(slot.words * 4, rings + pools + open + logits + 12 + 7 * 64);
    const auto words = [&](int slots) {
        GraphResolverConfig resolver;
        applyDeepSeekV41BufferGeometry(resolver, release(), 512, context, slots, DeepSeekV41ArenaProgram::GPUGrids);
        return resolver.custom_formulas.at("dsv41_prefix_slot_words");
    };
    EXPECT_EQ(words(4), 4 * slot.words);
    EXPECT_EQ(words(0), 1u);
    EXPECT_THROW((void)words(-1), std::invalid_argument);
}

/** @brief Times of the grids take memory only while LLAMINAR_DEEPSEEK41_GRID_RECORDS asks for them. */
TEST(DeepSeekV41BufferLayout, GridRecordsCostNothingWhenTheyAreOff)
{
    struct Restore
    {
        bool &value = mutableDebugEnv().runtime_debug.deepseek41_grid_records;
        const bool earlier = value;
        ~Restore() { value = earlier; }
    } records_switch;
    const auto words = [&](bool records) {
        records_switch.value = records;
        GraphResolverConfig resolver;
        applyDeepSeekV41BufferGeometry(resolver, release(), 512, 4096, 0, DeepSeekV41ArenaProgram::GPUGrids);
        return resolver.custom_formulas.at("dsv41_chunk_word_count");
    };
    EXPECT_EQ(words(false), DeepSeekV41ChunkWords::kWords);
    EXPECT_EQ(words(true), DeepSeekV41ChunkWords::times(81));
}

TEST(DeepSeekV41BufferLayout, SchemaDeclaresEveryRootOnce)
{
    auto schema = DeepSeekV41SchemaFactory{}.createSchema();
    applyDeepSeekV41BufferLayout(schema);
    for (const auto &entry : deepSeekV41BufferDeclarations())
        EXPECT_EQ(std::ranges::count(schema.layer_buffers, entry.spec.name, &BufferSpec::name), 1) << entry.spec.name;
    EXPECT_EQ(std::ranges::find(schema.model_buffers, std::string("hidden"), &BufferSpec::name)->shape.back(), "dsv41_trunk");
    EXPECT_THROW(applyDeepSeekV41BufferLayout(schema), std::invalid_argument);
}

/** @brief The arena that planning prices and the one that the graph declares resolve to the same roots and bytes. */
TEST(DeepSeekV41BufferLayout, AdmissionPricesTheDeclaredArena)
{
    const auto profile = ModelMemoryProfile::fromGGUF(deepSeekV41MetadataFixture());
    ASSERT_TRUE(profile.deepseek_v41);
    EXPECT_EQ(*profile.deepseek_v41, tiny());
    constexpr int rows = 32, context = 256;
    ActivationGraphMemoryGeometry geometry;
    geometry.batch_size = 1;
    geometry.resident_graph_rows = rows;
    geometry.context_tokens = context;
    geometry.local_d_ff = profile.d_ff;
    geometry.local_n_heads = profile.n_heads;
    geometry.local_n_kv_heads = profile.n_kv_heads;
    for (const int slots : {0, 3})
    {
        geometry.prefix_slots = slots;
        const auto layout = ActivationMemoryEstimator::declareCPUStorage(profile, geometry, DeviceId::cpu());
        std::size_t bytes = 0;
        for (const auto &declared : deepSeekV41BufferDeclarations())
        {
            const auto found = std::ranges::find(layout.entries(), declared.id, &GraphArenaStorageEntry::id);
            ASSERT_NE(found, layout.entries().end()) << declared.spec.name;
            bytes += found->descriptor.sizeBytes();
        }
        const auto trunk = std::ranges::find(layout.entries(), BufferId::HIDDEN_STATE, &GraphArenaStorageEntry::id);
        ASSERT_NE(trunk, layout.entries().end());
        EXPECT_EQ(trunk->descriptor.sizeBytes(), std::size_t{rows} * 4 * 64 * sizeof(float));
        EXPECT_EQ(bytes + trunk->descriptor.sizeBytes() * 3 / 4, arenaExtensionBytes(tiny(), rows, context, slots)) << slots << " slots";
    }
    // A card is priced from the roots of its own program, for any number of rows.
    for (const int chunk : {rows, 64 * rows})
    {
        geometry.resident_graph_rows = chunk;
        std::size_t roots = 0;
        for (const auto &entry : ActivationMemoryEstimator::declareSchemaStorage(profile, geometry, DeviceId::cuda(0)).entries()) roots += entry.descriptor.sizeBytes();
        EXPECT_EQ(ActivationMemoryEstimator::estimate(profile, geometry, DeviceId::cuda(0)),
                  roots + GenerationRequestSeedGeometry(geometry.batch_size, geometry.generation_request_capacity).bytes() + DeviceArgmaxArenaGeometry::bytes()) << chunk << " rows";
    }
    // Planning metadata crosses ranks.
    const auto wire = profile.serialize();
    EXPECT_EQ(ModelMemoryProfile::deserialize(wire.data(), wire.size()).deepseek_v41, profile.deepseek_v41);
}

/** @brief The banks of the model are its only KV state, so no scratch for another precision grows with the context. */
TEST(DeepSeekV41BufferLayout, WorkspaceDoesNotGrowWithTheContext)
{
    const auto profile = ModelMemoryProfile::fromGGUF(deepSeekV41MetadataFixture());
    const auto bytes = [&](int context) {
        return WorkspaceMemoryEstimator::estimate(profile, {.device = DeviceId::cuda(0), .device_compute_units = 82, .batch_size = 1, .resident_graph_rows = 64, .max_context_rows = context,
            .local_d_ff = profile.d_ff, .local_query_heads = profile.n_heads, .local_kv_heads = profile.n_kv_heads, .first_layer = 0, .last_layer = profile.n_layers - 1, .total_shards = 1});
    };
    EXPECT_EQ(bytes(256), bytes(1 << 20));
    // The grids compute the layers in the arena, so the workspace has no room for other expert or projection kernels.
    EXPECT_LT(bytes(256), std::size_t{8} << 20);
}

TEST(DeepSeekV41BufferLayout, OnlyCopiedDenseWeightsCostHostMemory)
{
    auto profile = ModelMemoryProfile::fromGGUF(deepSeekV41MetadataFixture());
    std::size_t vectors = 0, routers = 0, mixers = 0, down = 0;
    for (auto &tensor : profile.tensors)
    {
        const auto has = [&](const char *text) { return tensor.name.find(text) != std::string::npos; };
        if (has("_exps.") || has("per_layer_token_embd")) continue;
        if (has("ffn_gate_inp")) routers += tensor.native_bytes;
        else if (has("hc_attn_fn") || has("hc_ffn_fn")) mixers += tensor.native_bytes;
        else if (tensor.K && tensor.K != tensor.elements && !has("engram_gate") && !has("_base") && !has("_scale") && !has("sinks"))
        {
            tensor.quant_type = "BF16";
            tensor.native_bytes /= 2;
            if (has("ffn_down_shexp")) down += tensor.native_bytes;
        }
        else vectors += tensor.native_bytes;
    }
    ASSERT_GT(down, 0u);
    EXPECT_EQ(deepSeekV41HostWeightCopyBytes(profile, DeviceId::cuda(0), 0, 1, {}), vectors + routers + mixers) << "one card needs no clones and no cuts";
    const std::vector<DeviceId> cards{DeviceId::cuda(0), DeviceId::cuda(1)};
    const auto parts = DeepSeekV4TensorParallelGeometry::partition(groupedAttentionDimensions(*profile.deepseek_v41), 2).bindParticipants(cards, profile.expert_feed_forward_length, profile.vocab_size);
    const auto bytes = [&](int shard) { return deepSeekV41HostWeightCopyBytes(profile, cards[static_cast<std::size_t>(shard)], shard, 2, parts.forRank(shard)); };
    EXPECT_EQ(bytes(0) - bytes(1), vectors + routers + mixers) << "the first card pays for the originals";
    EXPECT_GE(bytes(1), routers + down / 2);
    EXPECT_LE(bytes(1), vectors + routers + mixers + down / 2);
}
