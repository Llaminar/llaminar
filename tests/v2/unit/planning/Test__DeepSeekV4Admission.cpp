/**
 * @file Test__DeepSeekV4Admission.cpp
 * @brief Device-free admission regressions for DeepSeek-V4 model-owned attention state.
 *
 * DeepSeek-V4 keeps its raw window ring, compressor state and packed
 * compressed/indexer pools in model arena banks; the canonical cache is a
 * frontier-only hybrid of model_state layers. These tests pin the three
 * admission invariants that follow:
 *  - the GPU graph arena is priced from exactly the resolved schema roots the
 *    orchestrator registers (formerly the GPU estimate returned before the
 *    DeepSeek-V4 extension, so no bank was charged), and the banks scale with
 *    context only through the packed pools and bounded indexer scratch;
 *  - the canonical cache charges no KV payload (layers are ModelOwned);
 *  - no full-context K/V conversion scratch is admitted for a cache without
 *    attention layers (formerly ~4 GiB at 1M context);
 *  - the admitted roots equal, root by root, the actual DeepSeekV4Graph
 *    schema/resolver inventory the orchestrator registers (CPU and GPU
 *    allocators, several row envelopes).
 */
#include <gtest/gtest.h>

#include "backends/DeviceId.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4SpreadGeometry.h"

TEST(DeepSeekV4Admission, SparseSpreadIdentitySeparatesAdmittedExtents)
{
    using llaminar2::deepseek4::cuda::SparseSpreadGeometry;
    // 80 live keys need five tiles; one score row is exactly one tile.
    constexpr SparseSpreadGeometry exact{288, 8, 4, 72, 128, 6, 1024};
    auto shortByTile = exact;
    --shortByTile.scoreRows;
    EXPECT_TRUE(exact.fits());
    EXPECT_FALSE(shortByTile.fits());
    constexpr unsigned direct = 1, spread = 2;
    EXPECT_NE(exact.captureIdentity(42, spread), shortByTile.captureIdentity(42, direct));
    EXPECT_NE(exact.captureIdentity(42, direct), shortByTile.captureIdentity(42, direct));
    const auto sameExtent = exact;
    EXPECT_EQ(exact.captureIdentity(42, spread), sameExtent.captureIdentity(42, spread));
    for (int ratio : {0, 128})
    {
        auto unchanged = exact;
        unchanged.ratio = ratio;
        EXPECT_FALSE(unchanged.fits());
    }
}

#include "execution/debug/BufferRole.h"
#include "memory/GraphArenaStorageLayout.h"
#include "memory/DeviceArgmaxArenaGeometry.h"
#include "models/deepseek4/DeepSeekV4BufferLayout.h"
#include "models/deepseek4/DeepSeekV4TensorParallelGeometry.h"
#include "planning/ActivationMemoryEstimator.h"
#include "planning/KVCacheMemoryEstimator.h"
#include "planning/ModelMemoryProfile.h"
#include "planning/GPUServingDeclaration.h"
#include "planning/MemoryPlanner.h"
#include "models/deepseek4/DeepSeekV4ServingRows.h"
#include "planning/PagedKVInstancePlan.h"
#include "planning/CollectiveMemoryEstimator.h"
#include "execution/config/RuntimeConfig.h"
#include "execution/serving/GPUServingGeometry.h"
#include "execution/serving/GPUServingSeatStates.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4ProjectionFP8Planes.h"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
#include "execution/prefix_cache/PrefixPayloadLayout.h"
#include "execution/prefix_cache/PrefixCacheFingerprint.h"
#include "kernels/deepseek4/DeepSeekV4ArchiveGeometry.h"
#include "planning/PersistentStateMemoryEstimator.h"
#include "planning/WorkspaceMemoryEstimator.h"
#include "models/deepseek4/DeepSeekV4Graph.h"
#include "models/deepseek4/DeepSeekV4GraphConfigBuilder.h"
#include "../models/deepseek4/DeepSeekV4MetadataFixture.h"

#include <algorithm>
#include <map>
#include <tuple>

#include <cstdint>
#include <string>
#include <vector>

using namespace llaminar2;

#if defined(HAVE_CUDA) && defined(__linux__)
#include "fixtures/backends/RecordedCUDAHardware.h"

namespace llaminar2
{
    /**
     * @brief Recorded sm_80 inventory for device-free CUDA graph admission.
     *
     * CUDA DeepSeek-V4 graph construction reads the admitted physical facts
     * (prefill arithmetic roster and prefix fingerprint). Unit tests never
     * admit a device, so this binary supplies five recorded A100-class cards,
     * enough for the widest participant roster below. The arena and topology
     * facts checked here do not depend on the architecture; sm_80 keeps the
     * weightless graphs off the Hopper split-ingress identity, which hashes
     * loaded source types and is covered by the Hopper replays.
     */
    const CUDAHardwareInventory &cudaHardwareMetadata()
    {
        static const auto inventory = test::recordedCUDAHardware(5, 8, 0, "Recorded A100");
        return inventory;
    }
}
#endif

namespace
{
/** @brief Release DeepSeek-V4-Flash geometry (43 layers: 21 CSA, 20 HCA). */
DeepSeekV4MemoryGeometry releaseGeometry()
{
    return {43, 4096, 4, 64, 512, 1024, 8, 1024, 128, 64, 128, 512, 256, 6, 21, 20, 64};
}

ModelMemoryProfile deepSeekV4Profile()
{
    ModelMemoryProfile profile;
    profile.architecture = "deepseek4";
    profile.n_layers = 43;
    profile.d_model = 4096;
    profile.d_ff = 2048;
    profile.n_heads = 64;
    profile.n_kv_heads = 1;
    profile.head_dim = 512;
    profile.vocab_size = 129280;
    profile.max_seq_len = 1 << 20;
    profile.expert_count = 256;
    profile.expert_used_count = 6;
    profile.expert_feed_forward_length = 2048;
    profile.expert_shared_feed_forward_length = 2048;
    profile.deepseek_v4 = releaseGeometry();
    return profile;
}

ActivationGraphMemoryGeometry graphGeometry(int rows, int context)
{
    ActivationGraphMemoryGeometry geometry;
    geometry.batch_size = 1;
    geometry.resident_graph_rows = rows;
    geometry.context_tokens = context;
    geometry.local_d_ff = 2048;
    geometry.local_n_heads = 64;
    geometry.local_n_kv_heads = 1;
    geometry.local_vocab = 129280;
    geometry.last_layer = 42;
    geometry.total_shards = 1;
    geometry.mtp_target_query_rows = 2;
    return geometry;
}

/** @brief Independent linear sum of resolved roots (GPU arenas are unpadded). */
std::size_t linearRootBytes(const GraphArenaStorageLayout &layout, bool deepSeekOnly)
{
    std::size_t bytes = 0;
    for (const auto &entry : layout.entries())
    {
        bool declared = false;
        for (const auto &declaration : deepSeekV4BufferDeclarations()) declared |= declaration.id == entry.id;
        if (deepSeekOnly && !declared) continue;
        std::size_t elements = 1;
        for (const auto dimension : entry.descriptor.shape) elements *= dimension;
        const bool half = entry.descriptor.tensor_type == BufferTensorType::BF16 ||
                          entry.descriptor.tensor_type == BufferTensorType::FP16;
        bytes += elements * (half ? 2 : 4);
    }
    return bytes;
}
} // namespace

TEST(DeepSeekV4Admission, GPUArenaPricesEveryRegisteredRootOnce)
{
    const auto profile = deepSeekV4Profile();
    const auto device = DeviceId::cuda(0);
    for (const int rows : {64, 512})
    {
        const auto small = graphGeometry(rows, 32768), large = graphGeometry(rows, 1 << 20);
        const std::size_t admitted = ActivationMemoryEstimator::estimate(profile, small, device);
        const auto layout = ActivationMemoryEstimator::declareSchemaStorage(profile, small, device);
        const std::size_t supplemental = admitted - linearRootBytes(layout, false);
        EXPECT_EQ(supplemental, sizeof(std::uint64_t) + DeviceArgmaxArenaGeometry::bytes())
            << "request seeds and device argmax partials lie outside the schema";
        // The declared DeepSeek-V4 roots are exactly the extension inventory.
        const std::size_t trunk = 2ull * rows * 3 * 4096 * sizeof(float);
        EXPECT_EQ(linearRootBytes(layout, true) + trunk, deepSeekV4ArenaExtensionBytes(releaseGeometry(), rows, 32768));
        // Context scales only the packed pools and the bounded score scratch.
        const auto scratch = [&](int context) {
            return static_cast<std::size_t>(deepSeekV4IndexerScoreRows(rows, context)) *
                   ((static_cast<std::size_t>(context) + 3) / 4) * sizeof(float);
        };
        EXPECT_EQ(ActivationMemoryEstimator::estimate(profile, large, device) - admitted,
                  deepSeekV4PersistentPoolBytes(releaseGeometry(), 1 << 20) -
                      deepSeekV4PersistentPoolBytes(releaseGeometry(), 32768) + scratch(1 << 20) - scratch(32768));
        EXPECT_LE(scratch(1 << 20), kDeepSeekV4IndexerScoreBudgetBytes);
    }
    // 1M: 3.43 GiB of pools (21 * (584/4 + 68/4) + 20 * 584/128 bytes per token).
    EXPECT_EQ(deepSeekV4PersistentPoolBytes(releaseGeometry(), 1 << 20), 3684958208ull);
    EXPECT_EQ(deepSeekV4PersistentPoolBytes(releaseGeometry(), 32768), 115154944ull);
}

/**
 * @test The device arena holds only roots the DeepSeek-V4 graph binds.
 *
 * The inherited Qwen gated-attention (fa_q_raw, fa_gate), MTP sidecar (mtp_*)
 * and GDN (gdn_*) roles were registered and admitted at full resident-row size
 * although DeepSeek-V4 never touches them: ~490 MiB of the GB10's shared pool
 * at 512 rows that could otherwise hold KV cache. Q and attn_output remain as
 * orchestrator core state.
 */
TEST(DeepSeekV4Admission, ArenaRegistersNoInheritedRootsTheGraphNeverBinds)
{
    const auto profile = deepSeekV4Profile();
    const auto layout = ActivationMemoryEstimator::declareSchemaStorage(profile, graphGeometry(512, 32768),
                                                                       DeviceId::cuda(0));
    for (const auto &entry : layout.entries())
    {
        const auto &name = entry.descriptor.name;
        SCOPED_TRACE(name);
        EXPECT_NE(name.rfind("mtp_", 0), 0u);
        EXPECT_NE(name.rfind("gdn_", 0), 0u);
        EXPECT_NE(name, "fa_q_raw");
        EXPECT_NE(name, "fa_gate");
    }
    // Release geometry at 512 rows: the whole arena stays below 720 MiB
    // (it was 1.18 GiB with the inherited roots).
    EXPECT_LT(linearRootBytes(layout, false), 720ull << 20);
}

/**
 * @test A serving session on two cards: every card pays the same pages, seats and tables, the smaller card gives the size, and a page
 * in RAM holds the frames of both.
 */
TEST(DeepSeekV4Admission, ServingSessionOnTwoCardsHasOneSize)
{
#if !defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
    GTEST_SKIP() << "the grouped verifier rows need the Hopper split object library linked into this build";
#endif
    auto directory = test::deepSeekV4MetadataFixture(512, {4096, 64, 512, 1024, 8, 1024, 64, 128, 2048}); // Widths of the published model: the FP8 planes need whole blocks.
    for (auto &tensor : directory.tensors)
        if (tensor.name.ends_with("ffn_gate_tid2eid.weight")) tensor.type = GGUFTensorType::I32;
        else if (deepseek4::ProjectionFP8Identity::parse(tensor.name) || tensor.name.ends_with("_shexp.weight"))
        {
            tensor.type = GGUFTensorType::BF16;
            tensor.size_bytes /= 2;
        }
    const auto sources = directory.tensors;
    for (const auto &tensor : sources)
        if (tensor.name.ends_with(".indexer_compressor_kv.weight"))
        {
            auto gate = tensor;
            gate.name.replace(gate.name.size() - std::string_view("kv.weight").size(), std::string_view("kv.weight").size(), "gate.weight");
            directory.tensors.push_back(std::move(gate));
        }
    const auto profile = ModelMemoryProfile::fromGGUF(directory);
    const std::vector<DeviceId> devices{DeviceId::cuda(0), DeviceId::cuda(1)};
    const auto assignment = DeepSeekV4TensorParallelGeometry::partition(*profile.deepseek_v4, 2).bindParticipants(devices, profile.d_ff, profile.vocab_size);
    constexpr std::size_t GiB = std::size_t{1} << 30;
    const auto cardsWith = [&](std::size_t first, std::size_t second, bool lower) {
        std::vector<DevicePlanConfig> cards;
        for (const auto &shard : assignment.assignments())
        {
            auto &cfg = cards.emplace_back();
            cfg.device = shard.device;
            cfg.device_compute_units = 132;
            cfg.device_total_bytes = cfg.device_free_bytes = shard.local_rank ? second : first;
            // 64K already shows the session against full-context banks, and
            // still fits the fabricated 40 GiB smaller card: the state of a
            // 1M context with several seats needs more card memory than this
            // fixture hosts.
            cfg.max_seq_len = 65536;
            cfg.activation_seq_len = 512;
            cfg.local_tp_backend = CollectiveBackendType::NCCL;
            cfg.total_shards = assignment.worldSize();
            cfg.shard_index = shard.local_rank;
            cfg.prefix_cache = PrefixCacheRuntimeConfig{};
            cfg.associated_host_memory = PhysicalMemoryResource{.world_rank = -1, .device = DeviceId::cpu(), .total_bytes = 512 * GiB, .admission_available_bytes = 512 * GiB};
            cfg.bindTensorParallelAssignment(shard);
            cfg.deepseek_v4_resolved_routed_prefill_arithmetic = deepseek4::CountedRoutedArithmetic::GroupedBF16;
            cfg.observed_cuda = ObservedCUDAArchitecture{.device = shard.device, .sm_major = 9, .sm_minor = 0};
            cfg.gpu_serving_request = GPUServingRequest{.seats = 4, .geometry = {.page_tokens = 256, .chunk_tokens = 512}, .window_steps = 8};
            if (lower) cfg.gpu_serving_request->lower_tier = PagedKVTierLimits{.pool_cap_bytes = 8 * GiB};
        }
        return cards;
    };
    const auto rowOf = [](const MemoryPlan &plan, DeviceId device) -> const PhysicalMemoryBOM & {
        return std::ranges::find_if(plan.devices, [&](const auto &row) { return row.device() == device; })->bom();
    };
    using Owner = PhysicalMemoryOwner;
    const auto plan = MemoryPlanner::plan(profile, cardsWith(64 * GiB, 40 * GiB, true));
    const auto session = plan.gpuServing();
    ASSERT_TRUE(session);
    EXPECT_EQ(session->cards, 2u);
    EXPECT_EQ(session->most_body_rows, 4u) << "dynamically computed from seats * (1 + drafts)";
    EXPECT_EQ(session->mostRows(), 4u);
    EXPECT_EQ(session->counted_decode_min, deepseek4::decode_flow::PreAttentionRowsSchedule::kMaxRows + 1u);
    EXPECT_EQ(session->refusal(), "");
    // With seats=16 on TP2 Hopper, counted_decode_min=9 collapses 16 plain decode bodies into 9 (8 exact + 1 counted).
    {
        auto cards16 = cardsWith(64 * GiB, 40 * GiB, false);
        for (auto &c : cards16) c.gpu_serving_request->seats = 16;
        const auto plan16 = MemoryPlanner::plan(profile, cards16);
        const auto s16 = plan16.gpuServing();
        ASSERT_TRUE(s16);
        EXPECT_EQ(s16->most_body_rows, 16u);
        EXPECT_EQ(s16->counted_decode_min, 9u);
        EXPECT_EQ(serving_step::plainDecodeBodyCount(s16->bodyLimits()), 9u);
        EXPECT_LT(serving_step::modelBodyCount(s16->bodyLimits(), 0u), 16u + 5u);
    }
    const auto state = profile.deepseek_v4->withIndexerStorage(deepseek4::indexerStorage(deepseek4::CountedRoutedArithmetic::GroupedBF16)).servingState();
    EXPECT_EQ(session->pages.sections.size(), state.sections.size());
    EXPECT_EQ(session->state_spans, state.regions.size());
    EXPECT_TRUE(session->pages.layers.empty());
    std::size_t seat = 0;
    for (const auto floats : state.regions) seat += floats * sizeof(float);
    EXPECT_EQ(session->state_bytes, seat);
    for (const auto device : devices)
    {
        const auto &bom = rowOf(plan, device);
        EXPECT_EQ(bom.bytes(Owner::KVCache), session->frameBytes());
        EXPECT_EQ(bom.bytes(Owner::RecurrentLiveState), GPUServingRegionBank::physicalBytes(state.regions, 4));
        EXPECT_GE(bom.bytes(Owner::SequenceMetadata), session->controlBytes());
        EXPECT_EQ(bom.bytes(Owner::RecurrentCheckpointState), session->checkpointBytes());
    }
    EXPECT_TRUE(plan.fits()) << plan.renderTable();
    const auto lower = plan.gpuServingLowerTier();
    ASSERT_TRUE(lower);
    // A page in RAM holds the rows of both cards. It has no gaps behind the sections, which a card needs.
    const auto joined = session->joinedPages();
    ASSERT_EQ(joined.sections.size(), 2 * session->pages.sections.size());
    EXPECT_EQ(joined.frame_bytes, 2 * session->pages.frame_bytes);
    std::size_t rows = 0, end = 0;
    for (const auto &section : joined.sections)
    {
        EXPECT_GE(section.offset, end) << "sections overlap";
        const std::size_t bytes = section.lead_bytes + std::size_t(session->page_rows / section.row_tokens) * section.row_bytes;
        end = section.offset + bytes;
        rows += bytes;
    }
    EXPECT_LE(end, joined.frame_bytes);
    EXPECT_GE(lower->pool_geometry.page.bytes(), rows);
    EXPECT_EQ(lower->recurrent_image_bytes, 2 * session->state_bytes);

    // The smaller card decides, whichever it is.
    const auto swapped = MemoryPlanner::plan(profile, cardsWith(40 * GiB, 64 * GiB, true));
    EXPECT_EQ(swapped.gpuServing()->frames, session->frames);

    // The pools of the arena keep their smallest size: the context is in the pages.
    auto ring = cardsWith(64 * GiB, 64 * GiB, false);
    for (auto &cfg : ring) cfg.gpu_serving_request.reset();
    const auto old = MemoryPlanner::plan(profile, ring);
    EXPECT_FALSE(old.gpuServing());
    EXPECT_LT(rowOf(plan, devices[0]).bytes(Owner::ActivationArena), rowOf(old, devices[0]).bytes(Owner::ActivationArena));

    // The session has its own pages for prefixes. It does not pay for the tiers of the ring's prefix cache, which nothing allocates beside it.
    const auto tiered = [&](std::vector<DevicePlanConfig> cards) {
        for (auto &cfg : cards)
        {
            cfg.prefix_cache.enabled = true;
            cfg.prefix_cache.storage_mode = PrefixCacheStorageMode::Tiered;
            cfg.prefix_cache.device_budget_bytes = cfg.prefix_cache.ram_budget_bytes = 4 * GiB;
        }
        return cards;
    };
    const auto priced = MemoryPlanner::plan(profile, tiered(cardsWith(64 * GiB, 64 * GiB, false)));
    const auto ring_tiers = MemoryPlanner::plan(profile, tiered(ring));
    for (const auto device : devices)
    {
        EXPECT_GT(rowOf(ring_tiers, device).bytes(Owner::PrefixDeviceTier), 0u);
        EXPECT_EQ(rowOf(priced, device).bytes(Owner::PrefixDeviceTier), 0u);
        EXPECT_EQ(rowOf(priced, device).bytes(Owner::PrefixArchiveStaging), priced.gpuServing()->stagingBytes());
    }

    // Owners planned later, such as experts, need room: first learn how much, then give the session no more.
    auto limited = cardsWith(64 * GiB, 64 * GiB, true);
    for (auto &cfg : limited) cfg.gpu_serving_request->most_bytes = 0;
    const auto probe = MemoryPlanner::plan(profile, limited).gpuServing();
    EXPECT_EQ(probe->frames, probe->pagesPerRequest());
    EXPECT_EQ(probe->checkpoints, 0u);
    const auto takes = [](const GPUServingGeometry &g) { return g.frameBytes() + g.controlBytes() + g.checkpointBytes() + g.stagingBytes(); };
    const std::size_t most = takes(*probe) + 100 * probe->pages.frame_bytes;
    for (auto &cfg : limited) cfg.gpu_serving_request->most_bytes = most;
    const auto bounded = MemoryPlanner::plan(profile, limited).gpuServing();
    EXPECT_GT(bounded->frames, probe->frames);
    EXPECT_LE(takes(*bounded), most);

    // Rows of more requests in one body: the arena grows by exactly what the graph will register.
    const auto rowsFor = [&](DeviceId device, int rows) {
        return deepseek4::DeepSeekV4ServingRows::declare(*profile.deepseek_v4, {.device = device, .rows = rows, .context = static_cast<int>(session->context), .cards = 2,
            .vocabulary = static_cast<int>(profile.vocab_size), .arithmetic = deepseek4::CountedRoutedArithmetic::GroupedBF16})->bytes();
    };
    auto fewer = cardsWith(64 * GiB, 64 * GiB, false);
    for (auto &cfg : fewer) cfg.gpu_serving_request->seats = 2;
    const auto two = MemoryPlanner::plan(profile, fewer), four = MemoryPlanner::plan(profile, cardsWith(64 * GiB, 64 * GiB, false));
    for (const auto device : devices)
    {
        EXPECT_GT(rowsFor(device, 4), rowsFor(device, 2));
        EXPECT_EQ(rowOf(four, device).bytes(Owner::ActivationArena) - rowOf(two, device).bytes(Owner::ActivationArena),
            rowsFor(device, 4) - rowsFor(device, 2) + 2 * profile.vocab_size * sizeof(float)) << "with the complete logits, which the session owns";
    }
    EXPECT_THROW((void)rowsFor(devices[0], deepseek4::decode_flow::kMaxWideBodyRows + 1), std::invalid_argument) << "more rows than a launch takes";

    // Dynamic computeServingBodyRows() sizing table (Issue #163 Stage 1).
    EXPECT_EQ(computeServingBodyRows(profile, 1u, 0u, false), 1u);
    EXPECT_EQ(computeServingBodyRows(profile, 1u, 2u, true), 3u);
    EXPECT_EQ(computeServingBodyRows(profile, 1u, 5u, true), 6u);
    EXPECT_EQ(computeServingBodyRows(profile, 4u, 0u, false), 4u);
    EXPECT_EQ(computeServingBodyRows(profile, 8u, 2u, true), 24u);
    EXPECT_EQ(computeServingBodyRows(profile, 8u, 5u, true), 48u);
    EXPECT_EQ(computeServingBodyRows(profile, 16u, 2u, true), 48u);
    EXPECT_EQ(computeServingBodyRows(profile, 16u, 5u, true), 64u);
    EXPECT_EQ(computeServingBodyRows(profile, 64u, 0u, false), 64u);
    // Smooth graph_body_budget step-down (never below most_drafts + 1).
    EXPECT_EQ(computeServingBodyRows(profile, 8u, 5u, true, 32u), 32u);
    EXPECT_EQ(computeServingBodyRows(profile, 8u, 5u, true, 2u), 6u);
    // Counted wide decode bodies (Issue #163 Stage 2): collapsing rows >= 9 into 1 graph lets
    // seats=16, drafts=5 keep the full 64-row body budget even under a tight graph-body cap of 12.
    EXPECT_EQ(computeServingBodyRows(profile, 16u, 5u, true, 12u, 9u), 64u);
    EXPECT_EQ(computeServingBodyRows(profile, 16u, 0u, false, 12u, 9u), 16u);
    // Uniform-width budget step-down (seats=8, drafts=2 -> decode bodies = min(8,B) + min(8,B/2) + min(8,B/3)).
    EXPECT_EQ(computeServingBodyRows(profile, 8u, 2u, false, 16u), 11u);
    // QFN 16-row hardware kernel cap still bounds demand cleanly.
    ModelMemoryProfile qfn_profile = profile;
    qfn_profile.flash_next.emplace();
    EXPECT_EQ(computeServingBodyRows(qfn_profile, 4u, 0u, false), 4u);
    EXPECT_EQ(computeServingBodyRows(qfn_profile, 8u, 5u, false), 16u);

    auto different = cardsWith(64 * GiB, 64 * GiB, false);
    different[1].gpu_serving_request->seats = 3;
    EXPECT_THROW((void)MemoryPlanner::plan(profile, different), std::invalid_argument);
    different = cardsWith(64 * GiB, 64 * GiB, false);
    different[1].gpu_serving_request.reset();
    EXPECT_ANY_THROW((void)MemoryPlanner::plan(profile, different)) << "one card without the session";
}

/** @test The native FP32 contract retains the graph fence, not context-wide FP16 conversion. */
TEST(DeepSeekV4Admission, NativeFP32DenseTPDoesNotOwnFP16Scratch)
{
    // A complete original source roster: a Hopper-split build quotes the
    // ingress and Wo banks from the source types of every layer.
    auto directory = test::deepSeekV4MetadataFixture(512, {64, 16, 128, 32, 8, 32, 2, 64, 256});
    // The planner admits the token-id hash routing table only in its
    // original GGUF integer storage (same 4-byte width as the fixture's F32).
    for (auto &tensor : directory.tensors)
        if (tensor.name.ends_with("ffn_gate_tid2eid.weight")) tensor.type = GGUFTensorType::I32;
    // The shared fixture omits the indexer compressor gate; the Hopper
    // ingress quote binds it on every ratio-4 layer, shaped like its KV peer.
    const auto sources = directory.tensors;
    for (const auto &tensor : sources)
        if (tensor.name.ends_with(".indexer_compressor_kv.weight"))
        {
            auto gate = tensor;
            gate.name.replace(gate.name.size() - std::string_view("kv.weight").size(),
                              std::string_view("kv.weight").size(), "gate.weight");
            directory.tensors.push_back(std::move(gate));
        }
    const auto profile = ModelMemoryProfile::fromGGUF(directory);
    ASSERT_TRUE(profile.deepseek_v4);
    const std::vector<DeviceId> devices{DeviceId::cuda(0), DeviceId::cuda(1)};
    const auto assignment = DeepSeekV4TensorParallelGeometry::partition(*profile.deepseek_v4, 2)
        .bindParticipants(devices, profile.d_ff, profile.vocab_size);
    for (const int context : {512, 32768, 1 << 20})
    {
        constexpr auto backend = CollectiveBackendType::NCCL;
        const auto mixed = CollectiveMemoryEstimator::localTP(context, profile.d_model, backend);
        const auto fp32 = CollectiveMemoryEstimator::localTP(context, profile.d_model, backend,
            LocalTPWireContract::NativeFP32Only);
        EXPECT_EQ(fp32.backend_payload_capacity_bytes, mixed.backend_payload_capacity_bytes);
        EXPECT_GT(mixed.fp16_scratch_elements, 0u);
        EXPECT_EQ(fp32.fp16_scratch_elements, 0u);
        EXPECT_EQ(fp32.fp16_scratch_bytes, 0u);
        EXPECT_EQ(fp32.perDeviceBytes(), sizeof(std::int32_t));
        EXPECT_EQ(mixed.perDeviceBytes() - fp32.perDeviceBytes(), mixed.fp16_scratch_bytes);
        for (const auto &shard : assignment.assignments())
        {
            DevicePlanConfig cfg;
            cfg.device = shard.device;
            cfg.device_compute_units = 48;
            cfg.device_total_bytes = cfg.device_free_bytes = std::size_t{512} << 30;
            cfg.max_seq_len = context;
            cfg.activation_seq_len = 512;
            cfg.local_tp_backend = backend;
            cfg.total_shards = assignment.worldSize();
            cfg.shard_index = shard.local_rank;
            cfg.bindTensorParallelAssignment(shard);
            const auto planned = MemoryPlanner::plan(profile, {cfg});
            ASSERT_EQ(planned.devices.size(), 1u);
            EXPECT_EQ(planned.devices.front().bom().bytes(PhysicalMemoryOwner::LocalCollective), fp32.perDeviceBytes());
        }
    }
}

TEST(DeepSeekV4Admission, CanonicalCacheChargesNoKVPayload)
{
    const auto profile = deepSeekV4Profile();
    for (const auto device : {DeviceId::cpu(), DeviceId::cuda(0)})
    {
        const auto estimate = PersistentStateMemoryEstimator::estimate(profile, device, 1, 1 << 20, 1, 1, 0, 64, 0, -1,
                                                                       "fp16", MTPStateRole::Disabled);
        EXPECT_EQ(estimate.main_full_attention_layers, 0);
        EXPECT_EQ(estimate.main_gdn_layers, 0);
        EXPECT_EQ(estimate.main_model_owned_layers, 43);
        EXPECT_EQ(estimate.main_kv_family, KVCacheFamily::Hybrid);
        EXPECT_EQ(estimate.main_kv_cache_bytes,
                  KVCacheMemoryEstimator::estimate(KVCacheFamily::Hybrid, 0, 1, 1 << 20, 1, 512, "fp16", device));
        EXPECT_LT(estimate.kv_cache_bytes, std::size_t{4096}) << "only frontier metadata remains";
        EXPECT_EQ(estimate.live_recurrent_state_bytes, 0u);
        EXPECT_FALSE(PersistentStateMemoryEstimator::isFullAttentionLayer(profile, 7));
        EXPECT_EQ(PersistentStateMemoryEstimator::layerStateKind(profile, 7), LayerStateKind::ModelOwned);
    }
}

TEST(DeepSeekV4Admission, NoKVConversionScratchWithoutAttentionLayers)
{
    // An ordinary dense model reserves full-context conversion scratch; the
    // same profile with model-owned attention state reserves none, so its
    // workspace is independent of the context horizon.
    auto profile = deepSeekV4Profile();
    WorkspaceMemoryGeometry geometry{
        .device = DeviceId::cuda(0),
        .device_compute_units = 82,
        .batch_size = 1,
        .resident_graph_rows = 64,
        .max_context_rows = 32768,
        .local_d_ff = 2048,
        .local_query_heads = 64,
        .local_kv_heads = 1,
        .first_layer = 0,
        .last_layer = 42,
        .total_shards = 1,
    };
    auto longContext = geometry;
    longContext.max_context_rows = 1 << 20;
    EXPECT_EQ(WorkspaceMemoryEstimator::estimate(profile, geometry),
              WorkspaceMemoryEstimator::estimate(profile, longContext));
    profile.deepseek_v4.reset();
    profile.architecture = "llama";
    profile.n_heads = 32;
    profile.n_kv_heads = 8;
    profile.head_dim = 128;
    geometry.local_query_heads = longContext.local_query_heads = 32;
    geometry.local_kv_heads = longContext.local_kv_heads = 8;
    EXPECT_GT(WorkspaceMemoryEstimator::estimate(profile, longContext),
              WorkspaceMemoryEstimator::estimate(profile, geometry) + (std::size_t{1} << 30))
        << "control: a full-attention cache converts the complete context";
}

TEST(DeepSeekV4Admission, AdmittedRootsEqualTheActualGraphInventory)
{
    const auto directory = test::deepSeekV4MetadataFixture();
    const auto profile = ModelMemoryProfile::fromGGUF(directory);
    ASSERT_TRUE(profile.deepseek_v4.has_value());
    for (const auto device : {DeviceId{DeviceType::CPU, 1}, DeviceId::cuda(0)})
        for (const int rows : {1, 3, 64})
        {
            SCOPED_TRACE(::testing::Message() << device.toString() << " rows=" << rows);
            GraphConfig config;
            config.default_device = device;
            DeepSeekV4GraphConfigBuilder::populateFromDirectory(directory, config);
            config.max_seq_len = 512;
            config.max_activation_rows = rows;
            config.max_request_count = 1;
            DeepSeekV4Graph graph(config, nullptr);
            // Exactly the orchestrator's registration (no retained MTP roots).
            const auto actual = GraphArenaStorageLayout::resolve(graph.getSchema(), graph.getResolverConfig(rows), {});

            ActivationGraphMemoryGeometry geometry;
            geometry.batch_size = 1;
            geometry.resident_graph_rows = rows;
            geometry.context_tokens = config.max_seq_len;
            geometry.local_d_ff = config.d_ff;
            geometry.local_n_heads = config.n_heads;
            geometry.local_n_kv_heads = config.n_kv_heads;
            geometry.local_vocab = config.vocab_size;
            geometry.last_layer = config.n_layers - 1;
            geometry.total_shards = 1;
            geometry.routed_compute_policy = config.moe.routed_compute_policy;
            geometry.mtp_target_query_rows = 1;
            geometry.mtp_terminal_logits_layout = config.mtpTerminalLogitsLayout();
            const auto admitted = ActivationMemoryEstimator::declareSchemaStorage(profile, geometry, device);

            std::map<BufferId, const BufferDescriptor *> want, got;
            for (const auto &entry : actual.entries()) ASSERT_TRUE(want.emplace(entry.id, &entry.descriptor).second);
            for (const auto &entry : admitted.entries()) ASSERT_TRUE(got.emplace(entry.id, &entry.descriptor).second);
            EXPECT_EQ(got.size(), want.size());
            using Policy = BufferDescriptor::StoragePolicy;
            const auto expected = device.is_gpu() ? Policy::DeviceOnly : Policy::Standard;
            for (const auto id : {BufferId::DSV4_RAW_RING, BufferId::DSV4_COMP_POOL, BufferId::DSV4_IDX_POOL,
                                  BufferId::NORMALIZED, BufferId::K_PROJ, BufferId::ATTN_PROJ, BufferId::HIDDEN_STATE,
                                  BufferId::LM_HEAD_INPUT_ROW, BufferId::LM_HEAD_INPUT_ROWS,
                                  BufferId::MOE_EXPERT_INDICES, BufferId::MOE_EXPERT_WEIGHTS,
                                  BufferId::MOE_GATE_SCRATCH, BufferId::MOE_UP_SCRATCH,
                                  BufferId::MOE_COMBINED_OUTPUT, BufferId::MOE_SHARED_EXPERT_OUTPUT})
            {
                ASSERT_TRUE(want.contains(id));
                EXPECT_EQ(want.at(id)->storage, expected) << bufferIdName(id);
            }
            for (const auto &entry : deepSeekV4BufferDeclarations())
                if (entry.spec.semantic == BufferSemantic::Scratch)
                {
                    ASSERT_TRUE(want.contains(entry.id));
                    EXPECT_EQ(want.at(entry.id)->storage, expected) << bufferIdName(entry.id);
                }
            for (const auto &[id, descriptor] : want)
            {
                SCOPED_TRACE(std::string(bufferIdName(id)) + " root " + descriptor->name);
                const auto found = got.find(id);
                ASSERT_NE(found, got.end());
                EXPECT_EQ(found->second->tensor_type, descriptor->tensor_type);
                EXPECT_EQ(found->second->shape, descriptor->shape);
            }
            EXPECT_EQ(linearRootBytes(admitted, false), linearRootBytes(actual, false));
            if (device.is_gpu())
                EXPECT_EQ(ActivationMemoryEstimator::estimate(profile, geometry, device),
                          linearRootBytes(actual, false) + sizeof(std::uint64_t) + DeviceArgmaxArenaGeometry::bytes());
        }
}


/** @test The actual resolver and physical admission consume the same unequal participant intervals. */
TEST(DeepSeekV4Admission, ParticipantArenaResolvesOnlyItsAssignedQueriesAndGroups)
{
    // A real TP plan requires at least one aligned FFN tile per member.
    auto directory = test::deepSeekV4MetadataFixture(512, {64, 16, 128, 32, 8, 32, 2, 64, 256});
    for (std::size_t layer = 0; layer < directory.block_count; ++layer)
        directory.tensors.push_back({.name = "blk." + std::to_string(layer) + ".exp_probs_b_vl.bias",
            .dimensions = {4}, .type = GGUFTensorType::F32, .offset = 0, .size_bytes = 16, .split_idx = 0});
    const auto profile = ModelMemoryProfile::fromGGUF(directory);
    ASSERT_TRUE(profile.deepseek_v4);
    ASSERT_GT(profile.deepseek_v4->image_bank_rows, 0u);
    constexpr int rows = 3, context = 256;
    // Text TP (no --mmproj) keeps zero image roots even on this vision-capable
    // checkpoint; sealed rooted publication admits one bank and one map on
    // every original member, identically in the graph and in admission.
    std::map<std::pair<int, int>, std::size_t> textBytes;
    for (const auto publication : {PromptEmbeddingPeerPublication::None, PromptEmbeddingPeerPublication::RootedBroadcast})
    for (const int width : {2, 3, 5})
    {
        const bool images = publication == PromptEmbeddingPeerPublication::RootedBroadcast;
        std::vector<DeviceId> devices;
        for (int p = 0; p < width; ++p) devices.push_back(DeviceId::cuda(p));
        const auto partition = DeepSeekV4TensorParallelGeometry::partition(*profile.deepseek_v4, width);
        const auto tp = std::make_shared<TensorParallelConfig>(partition.bindParticipants(devices, profile.d_ff,
            profile.vocab_size).withPromptEmbeddingPublication(publication));
        for (const auto &assignment : tp->assignments())
        {
            SCOPED_TRACE(::testing::Message() << "width=" << width << " participant=" << assignment.local_rank
                                              << " images=" << images);
            GraphConfig config;
            DeepSeekV4GraphConfigBuilder::populateFromDirectory(directory, config);
            config.default_device = assignment.device;
            config.max_seq_len = context;
            config.max_activation_rows = rows;
            config.max_request_count = 1;
            config.tp_config = tp;
            config.local_rank = assignment.local_rank;
            config.local_n_heads = assignment.head_count;
            config.local_n_kv_heads = assignment.kv_head_count;
            config.qkv_column_parallel = true;
            DeepSeekV4Graph graph(config, nullptr);
            // Prefix fingerprint: only the sealed image contract adds a field,
            // so archives of text TP keep their previously published bytes.
            PrefixFingerprintMaterial material;
            graph.appendPrefixCacheFingerprintMaterial(material);
            const auto field = std::find_if(material.topology.begin(), material.topology.end(),
                [](const auto &f) { return f.name == "dsv4.prompt_image_publication"; });
            if (images)
            {
                ASSERT_NE(field, material.topology.end());
                EXPECT_EQ(field->value, "rooted_broadcast");
                EXPECT_EQ(material.topology.size(), 1u);
            }
            else
                EXPECT_TRUE(material.topology.empty()) << "text TP fingerprint material must be unchanged";
            const auto schema = graph.getSchema();
            const auto resolver = graph.getResolverConfig(rows);
            const auto graphLayout = GraphArenaStorageLayout::resolve(schema, resolver, {});
            ActivationGraphMemoryGeometry geometry{
                .batch_size = 1, .resident_graph_rows = rows, .context_tokens = context,
                .local_d_ff = config.d_ff, .local_n_heads = assignment.head_count,
                .local_n_kv_heads = assignment.kv_head_count, .local_vocab = config.vocab_size,
                .last_layer = config.n_layers - 1, .total_shards = width,
                .shard_index = assignment.local_rank, .shared_tp_assignment = assignment};
            const auto admitted = ActivationMemoryEstimator::declareSchemaStorage(profile, geometry, assignment.device);
            for (const auto &declaration : deepSeekV4BufferDeclarations())
            {
                const auto find = [&](const auto &layout) {
                    return std::find_if(layout.entries().begin(), layout.entries().end(),
                        [&](const auto &entry) { return entry.id == declaration.id; });
                };
                const auto slot = find(graphLayout), claim = find(admitted);
                if (!images &&
                    (declaration.id == BufferId::DSV4_IMAGE_BANK || declaration.id == BufferId::DSV4_IMAGE_ROW_MAP))
                {
                    EXPECT_EQ(slot, graphLayout.entries().end());
                    EXPECT_EQ(claim, admitted.entries().end());
                    EXPECT_FALSE(static_cast<const IGraphBuilder &>(graph).promptEmbeddingBank());
                    continue;
                }
                ASSERT_NE(slot, graphLayout.entries().end());
                ASSERT_NE(claim, admitted.entries().end());
                EXPECT_EQ(slot->descriptor.shape, claim->descriptor.shape) << declaration.spec.name;
                if (declaration.id == BufferId::DSV4_IMAGE_BANK || declaration.id == BufferId::DSV4_IMAGE_ROW_MAP)
                    EXPECT_EQ(slot->descriptor.storage, BufferDescriptor::StoragePolicy::DeviceOnly);
            }
            const auto &formula = resolver.custom_formulas;
            const auto groups = 8 / width + (assignment.local_rank < 8 % width);
            EXPECT_EQ(formula.at("dsv4_q_width"), std::size_t(groups) * 2 * config.head_dim);
            EXPECT_EQ(formula.at("dsv4_oa_width"), std::size_t(groups) * 32);
            EXPECT_EQ(formula.at("dsv4_idx_q_width"), 128u);
            const auto bytes = ActivationMemoryEstimator::estimate(profile, geometry, assignment.device);
            EXPECT_GT(bytes, 0u);
            const auto key = std::make_pair(width, assignment.local_rank);
            if (!images)
                textBytes[key] = bytes;
            else
                EXPECT_EQ(bytes - textBytes.at(key), sizeof(float) * profile.deepseek_v4->image_bank_rows *
                    profile.deepseek_v4->hidden + sizeof(std::int32_t) * static_cast<std::size_t>(context))
                    << "exactly one bank and one map per member";
            geometry.shared_tp_assignment->head_start++;
            EXPECT_THROW((void)ActivationMemoryEstimator::estimate(profile, geometry, assignment.device), std::invalid_argument);
        }
    }
}

/**
 * @test Memory admission and the live cache owner derive identical prefix
 * archive extents. Planning only knows layer counts per ratio; the live owner
 * builds layers in model order from the authenticated config. The fixed-slot
 * capacity layout of both must be byte-identical for every block size and
 * context, otherwise the planned prefix tiers could undersize the runtime slot.
 */
TEST(DeepSeekV4Admission, PlanningPrefixArchiveGeometryEqualsTheLiveOwner)
{
    const auto directory = test::deepSeekV4MetadataFixture();
    const auto profile = ModelMemoryProfile::fromGGUF(directory);
    ASSERT_TRUE(profile.deepseek_v4.has_value());
    GraphConfig config;
    config.default_device = DeviceId::cuda(0);
    DeepSeekV4GraphConfigBuilder::populateFromDirectory(directory, config);
    ASSERT_TRUE(config.deepseek_v4);
    const auto key = [](const deepseek4::DeepSeekV4LayerArchive &l) {
        return std::make_tuple(l.ratio, l.compressorWidth, l.indexerWidth);
    };
    for (const int context : {1, 63, 64, 127, 128, 129, 255, 513, 4096})
    {
        SCOPED_TRACE(::testing::Message() << "context=" << context);
        const auto live = deepSeekV4ArchiveGeometry(*config.deepseek_v4, context);
        const auto planned = deepSeekV4ArchiveGeometry(*profile.deepseek_v4, context);
        EXPECT_EQ(planned.window, live.window);
        EXPECT_EQ(planned.kvEntryBytes, live.kvEntryBytes);
        EXPECT_EQ(planned.indexerEntryBytes, live.indexerEntryBytes);
        ASSERT_EQ(planned.layers.size(), live.layers.size());
        std::vector<std::tuple<int, int, int>> a, b;
        for (const auto &l : live.layers) a.push_back(key(l));
        for (const auto &l : planned.layers) b.push_back(key(l));
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        EXPECT_EQ(a, b) << "same per-ratio layer archives";
        EXPECT_EQ(planned.maximumEndpointBytes(), live.maximumEndpointBytes());
        for (const int block : {1, 16, 64, 256})
        {
            SCOPED_TRACE(::testing::Message() << "block=" << block);
            EXPECT_EQ(planned.maximumBlockBytes(block), live.maximumBlockBytes(block));
            PrefixPayloadLayout base;
            base.device = DeviceId::cuda(0);
            base.block_size = block;
            base.model_state_layers = static_cast<int>(live.layers.size());
            EXPECT_EQ(deepSeekV4PrefixCapacityLayout(base, planned).totalBytes(),
                      deepSeekV4PrefixCapacityLayout(base, live).totalBytes());
        }
    }
}

/**
 * @test Defect regression: DeepSeek-V4 layers are model-owned (no K/V, no GDN),
 * and admission treated that as "no restorable prefix state". It priced zero
 * prefix-tier bytes while the runtime, which archives the model-owned banks,
 * reserved the configured RAM tier. Serving then failed with "Physical memory
 * reservation exceeds admitted prefix_host_tier bytes ... admitted=0
 * requested=4294967296". Admission must price the RAM tier on the associated
 * host (GPU) or the device allocator (CPU), and size the device-hot tier in
 * whole DeepSeek-V4 slots.
 */
TEST(DeepSeekV4Admission, PrefixCacheTiersArePricedForModelOwnedState)
{
    const auto profile = deepSeekV4Profile();
    constexpr std::size_t GiB = std::size_t{1} << 30;
    constexpr int context = 32768;
    for (const auto device : {DeviceId::cuda(0), DeviceId::cpu()})
    {
        SCOPED_TRACE(device.toString());
        DevicePlanConfig cfg;
        cfg.device = device;
        cfg.device_compute_units = 48;
        cfg.device_total_bytes = 512 * GiB;
        cfg.device_free_bytes = cfg.device_total_bytes;
        cfg.batch_size = 1;
        cfg.max_seq_len = context;
        cfg.kv_precision = "fp16";
        cfg.prefix_cache = PrefixCacheRuntimeConfig{};
        cfg.prefix_cache.disk_budget_bytes = 0;
        if (device.is_gpu())
            cfg.associated_host_memory = PhysicalMemoryResource{
                .world_rank = -1,
                .device = DeviceId::cpu(),
                .total_bytes = 512 * GiB,
                .admission_available_bytes = 512 * GiB,
            };
        const auto plan = MemoryPlanner::plan(profile, {cfg});
        const auto host = std::find_if(plan.devices.begin(), plan.devices.end(),
                                       [](const auto &candidate) { return candidate.device().is_cpu(); });
        ASSERT_NE(host, plan.devices.end());
        EXPECT_EQ(host->bom().bytes(PhysicalMemoryOwner::PrefixHostTier), cfg.prefix_cache.ram_budget_bytes)
            << plan.renderTable();
        if (device.is_gpu())
        {
            const auto gpu = std::find_if(plan.devices.begin(), plan.devices.end(),
                                          [](const auto &candidate) { return candidate.device().is_cuda(); });
            ASSERT_NE(gpu, plan.devices.end());
            PrefixPayloadLayout base;
            base.device = device;
            base.block_size = cfg.prefix_cache.block_size;
            base.model_state_layers = 43;
            const auto slot = deepSeekV4PrefixCapacityLayout(
                base, deepSeekV4ArchiveGeometry(*profile.deepseek_v4, context)).totalBytes();
            ASSERT_GT(slot, 0u);
            // The planned slot additionally carries the terminal logits row,
            // so it is at least the auxiliary-only slot computed here.
            const auto device_tier = gpu->bom().bytes(PhysicalMemoryOwner::PrefixDeviceTier);
            ASSERT_GE(cfg.prefix_cache.device_budget_bytes, slot) << "default budget holds one DeepSeek-V4 slot";
            EXPECT_GE(device_tier, slot) << plan.renderTable();
            EXPECT_LE(device_tier, cfg.prefix_cache.device_budget_bytes);
        }
    }
    // Control: without the prefix cache no tier is priced.
    DevicePlanConfig off;
    off.device = DeviceId::cpu();
    off.device_total_bytes = off.device_free_bytes = 512 * GiB;
    off.max_seq_len = context;
    off.kv_precision = "fp16";
    off.prefix_cache = PrefixCacheRuntimeConfig{};
    off.prefix_cache.enabled = false;
    const auto plan = MemoryPlanner::plan(profile, {off});
    for (const auto &device : plan.devices) EXPECT_EQ(device.bom().bytes(PhysicalMemoryOwner::PrefixHostTier), 0u);
}
