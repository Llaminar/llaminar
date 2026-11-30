/**
 * @file Test__PagedKVInstancePlan.cpp
 * @brief Bundled pooled-KV instance plan contracts (design §4.2/§4.3).
 *
 * These tests prove one candidate is complete or absent (no partial pool or
 * table readiness), that an explicit pool cap bounds the pool while the table
 * metadata remains priced within the same remaining budget, and that invalid
 * intents/policies fail typed before any plan can be built. PMA remains the
 * sole admission authority — the candidate is only a priced input.
 */
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "planning/PagedKVInstance.h"
#include "planning/PagedKVInstancePlan.h"
#include <gtest/gtest.h>

using namespace llaminar2;

namespace
{
PagedKVPoolBudget budgetFor(std::size_t remaining = 4096 * 1024)
{
    PagedKVPoolBudget budget;
    budget.remaining_budget_bytes = remaining;
    budget.frame_bytes = 64 * 1024;
    budget.request_records = 4;
    budget.max_pages_per_request = 4;
    return budget;
}
}

/** @test Auto intent bundles pool + table whose complete BOM fits the budget. */
TEST(PagedKVInstancePlan, AutoIntentProducesCompleteCandidate)
{
    PagedKVTierConfig config; // Auto pool, host off, disk off (defaults).
    auto plan = planPagedKVInstance(config, budgetFor(),
        PagedKVInstancePolicy{8, 2, 4, 4}, DeviceId::cpu());
    ASSERT_TRUE(plan);
    EXPECT_GT(plan->pool_geometry.frames, 0u);
    EXPECT_EQ(plan->pool_geometry.frame_bytes, 64 * 1024u);
    EXPECT_EQ(plan->table_geometry.page_tokens, 8);
    EXPECT_EQ(plan->table_geometry.bank_count, 2u);
    EXPECT_GT(plan->table_geometry.frame_capacity, 0u);
    EXPECT_LE(plan->total_bytes, 4096 * 1024u);
    EXPECT_GT(plan->total_bytes, 0u);
    // Table metadata is priced inside the same remaining budget, so the pool
    // never over-admits: pool + table bytes stay within the supplied value.
    EXPECT_LE(plan->pool_geometry.frames * plan->pool_geometry.frame_bytes +
        CPUFP32PagedKVTable::physicalBytes(plan->table_geometry, DeviceId::cpu()),
        4096 * 1024u);
    // Both geometries are independently valid.
    EXPECT_NO_THROW(plan->pool_geometry.validate());
    EXPECT_NO_THROW(plan->table_geometry.validate());
}

/** @test An explicit cap bounds the pool frames without exceeding the budget. */
TEST(PagedKVInstancePlan, ExplicitCapBoundsPoolWithinBudget)
{
    PagedKVTierConfig config;
    config.pool_budget_mode = PagedKVPoolBudgetMode::Cap;
    config.pool_cap_bytes = 256 * 1024; // Exactly 4 frames at 64KiB.
    auto plan = planPagedKVInstance(config, budgetFor(),
        PagedKVInstancePolicy{8, 2, 4, 4}, DeviceId::cpu());
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->pool_geometry.frames * plan->pool_geometry.frame_bytes, 256 * 1024u);
    EXPECT_EQ(plan->pool_geometry.frames, 4u);
    // A cap below one full per-request set is refused as never-admitted.
    config.pool_cap_bytes = 128 * 1024; // 2 frames < bound 4.
    EXPECT_FALSE(planPagedKVInstance(config, budgetFor(),
        PagedKVInstancePolicy{8, 2, 4, 4}, DeviceId::cpu()));
}

/** @test Insufficient remaining budget yields NO candidate (no partial plan). */
TEST(PagedKVInstancePlan, InsufficientBudgetYieldsNoPartialPlan)
{
    PagedKVTierConfig config;
    // 64KiB remaining: metadata fits but no frame can, or per-request bound
    // exceeds the frame count: either way no candidate exists.
    auto plan = planPagedKVInstance(config, budgetFor(64 * 1024),
        PagedKVInstancePolicy{8, 2, 4, 4}, DeviceId::cpu());
    EXPECT_FALSE(plan);
}

/** @test A 24-layer, four-seat frame BOM retains equal useful payload under a fixed 1-GiB envelope. */
TEST(PagedKVInstancePlan, AllLayerFramesPriceEqualUsefulCapacity)
{
    constexpr int page_tokens = 8, context = 1024;
    constexpr std::size_t layers = 24, seats = 4;
    constexpr std::size_t pages = context / page_tokens + 4;
    constexpr std::size_t useful_frames = seats * pages;
    constexpr std::size_t limit = std::size_t{1} << 30;
    const auto device = DeviceId::cpu();
    const auto layout = KVNativeStorageLayout::resolve(KVCacheFamily::AttentionOnly, 2, 64, "fp32", device);
    const auto per_layer_bytes = layout.pagePayload(page_tokens).totalBytes();
    const auto packed = pricePagedKVAttentionFrames(limit, layout, page_tokens, layers, seats + 2, pages);
    EXPECT_EQ(packed.frame_bytes, layers * per_layer_bytes);

    PagedKVTierConfig config;
    config.pool_budget_mode = PagedKVPoolBudgetMode::Cap;
    config.pool_cap_bytes = useful_frames * packed.frame_bytes;
    const PagedKVForwardWorkspacePlan workspaces{seats, 64, 2, 64};
    EXPECT_EQ(workspaces.maxSuffixBlocks(page_tokens), 9u);
    const auto plan = planPagedKVInstance(config, packed,
        PagedKVInstancePolicy{page_tokens, useful_frames + seats, 4, seats + 2, workspaces}, device);
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->pool_geometry.frames, useful_frames);
    EXPECT_EQ(plan->pool_geometry.layers, layers);
    EXPECT_EQ(plan->pool_geometry.layerBytes(), per_layer_bytes);
    EXPECT_EQ(plan->table_geometry.page_capacity, pages);
    EXPECT_EQ(plan->table_geometry.page_tokens, page_tokens);

    // Same payload, not a comparison against fewer useful context tokens.
    const auto layer_local = pricePagedKVAttentionFrames(limit, layout, page_tokens, 1, seats + 2, pages);
    EXPECT_EQ(useful_frames * layers * layer_local.frame_bytes,
        plan->pool_geometry.frames * plan->pool_geometry.frame_bytes);
    EXPECT_EQ(plan->total_bytes,
        PhysicalPagePool::physicalBytes(plan->pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(plan->table_geometry, device) +
        workspaces.physicalBytes(page_tokens, device, CPUStoragePlacement::local()));
    EXPECT_LT(plan->total_bytes, limit);
}

/** @test The admitted BOM fully materializes persistent seats and rolls back a short physical plan. */
TEST(PagedKVInstancePlan, ServingWorkspaceIsSeatedOnceAndReused)
{
    constexpr int page_tokens = 4, dimension = 4;
    const auto device = DeviceId::cpu();
    const auto placement = CPUStoragePlacement::local();
    auto budget = pricePagedKVAttentionFrames(1024 * 1024,
        KVNativeStorageLayout::resolve(KVCacheFamily::AttentionOnly, 1, dimension, "fp32", device),
        page_tokens, 3, 5, 4);
    PagedKVTierConfig config;
    config.pool_budget_mode = PagedKVPoolBudgetMode::Cap;
    config.pool_cap_bytes = 6 * budget.frame_bytes;
    const PagedKVForwardWorkspacePlan workspaces{3, 4, 1, dimension};
    const PagedKVInstancePolicy policy{page_tokens, 8, 4, 5, workspaces};
    const auto candidate = planPagedKVInstance(config, budget, policy, device, placement);
    ASSERT_TRUE(candidate);
    const auto bytes = candidate->total_bytes;
    auto authorityFor = [&](std::size_t admitted) {
        PhysicalMemoryPlanBuilder memory;
        memory.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
            PhysicalMemoryOwner::KVCache, admitted);
        return std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(memory.build()), 0);
    };
    auto shortfall = authorityFor(bytes - 1);
    EXPECT_THROW(PagedKVInstance::create(shortfall, *candidate, device, placement), std::exception);
    EXPECT_EQ(shortfall->claimedBytes(device, PhysicalMemoryOwner::KVCache,
        PhysicalMemoryMaterializationKind::NewAllocation), 0u);

    auto authority = authorityFor(bytes);
    auto instance = PagedKVInstance::create(authority, *candidate, device, placement);
    ASSERT_TRUE(instance);
    EXPECT_EQ(authority->claimedBytes(device, PhysicalMemoryOwner::KVCache,
        PhysicalMemoryMaterializationKind::NewAllocation), bytes);
    EXPECT_THROW(instance->forwardSeat(3), std::out_of_range);
    auto *seat = &instance->forwardSeat(2);
    PagedKVInstance moved = std::move(*instance);
    EXPECT_EQ(&moved.forwardSeat(2), seat);
    for (std::uint64_t id = 10; id != 13; ++id)
    {
        seat->open(id);
        ASSERT_TRUE(seat->prepare(1));
        std::array<float, dimension> kv{static_cast<float>(id)};
        for (std::size_t layer = 0; layer < 3; ++layer)
        {
            const PhysicalPagePool::FrameLayer named{layer};
            seat->writeLayer(named, kv, kv);
            ASSERT_TRUE(seat->consumeLayer(named, [](const auto &) { return true; }));
        }
        seat->commit();
        EXPECT_EQ(seat->publication().ref.request_id, id);
        EXPECT_EQ(seat->publication().ref.slot, 2);
        seat->clear();
        EXPECT_EQ(authority->claimedBytes(device, PhysicalMemoryOwner::KVCache,
            PhysicalMemoryMaterializationKind::NewAllocation), bytes);
    }
    moved = PagedKVInstance{};
    EXPECT_EQ(authority->claimedBytes(device, PhysicalMemoryOwner::KVCache,
        PhysicalMemoryMaterializationKind::NewAllocation), 0u);
}

/** @test At an exact budget boundary, the allocator-rounded complete BOM owns the maximum. */
TEST(PagedKVInstancePlan, CompleteBOMMaximizesUnderRoundedCapacity)
{
    const auto device = DeviceId::cpu();
    auto budget = budgetFor();
    const PagedKVInstancePolicy policy{8, 2, 4, 4};
    auto geometry = PhysicalPagePoolGeometry{4, budget.frame_bytes, 4, budget.max_pages_per_request};
    const auto quote = [&](std::size_t frames) {
        geometry.frames = frames;
        return PhysicalPagePool::physicalBytes(geometry, device) +
            CPUFP32PagedKVTable::physicalBytes({4, 2, 4, 8, 2 * frames + 4}, device);
    };
    budget.remaining_budget_bytes = quote(5) - 1;
    const auto plan = planPagedKVInstance(PagedKVTierConfig{}, budget, policy, device);
    ASSERT_TRUE(plan);
    EXPECT_EQ(plan->pool_geometry.frames, 4u);
    EXPECT_EQ(plan->total_bytes, quote(4));
    budget.remaining_budget_bytes = quote(4) - 1;
    EXPECT_FALSE(planPagedKVInstance(PagedKVTierConfig{}, budget, policy, device));
}

/** @test Invalid intents and policies fail typed before any plan exists. */
/** @test R54c: the host retained tier (auto/cap) is a parsed-but-unconsumed
 * operator surface on a CPU pooled route (the discrete GPU/RAM tier is the
 * O3 route's consumer). An inert capability grant is forbidden — the typed
 * planner refuses the intent precisely, and the OFF control remains the
 * only admitted CPU host-tier value. */
TEST(PagedKVInstancePlan, CPURouteRefusesHostRetainedTierPrecisely)
{
    PagedKVTierConfig tiers;
    tiers.pool_budget_mode = PagedKVPoolBudgetMode::Cap;
    tiers.pool_cap_bytes = 1u << 20;
    tiers.disk_enabled = true;
    tiers.disk_cap_bytes = 8u << 20;
    tiers.disk_journal_membership = 64;
    tiers.disk_dir = "/tmp";
    tiers.host_tier_mode = PagedKVHostTierMode::Cap;
    tiers.host_cap_bytes = 1u << 20;
    try
    {
        planPagedKVInstance(tiers, budgetFor(),
            PagedKVInstancePolicy{8, 2, 4, 4}, DeviceId::cpu());
        FAIL() << "a CPU route must refuse an unconsumed host retained tier";
    }
    catch (const std::invalid_argument &e)
    {
        const std::string what = e.what();
        EXPECT_NE(what.find("host retained tier"), std::string::npos) << what;
        EXPECT_NE(what.find("GPU/RAM"), std::string::npos) << what;
    }
    // Auto host tier is equally inert on this route.
    tiers.host_tier_mode = PagedKVHostTierMode::Auto;
    EXPECT_THROW(planPagedKVInstance(tiers, budgetFor(),
        PagedKVInstancePolicy{8, 2, 4, 4}, DeviceId::cpu()), std::invalid_argument);
    // The OFF control stays the only admitted CPU host-tier value (control).
    tiers.host_tier_mode = PagedKVHostTierMode::Off;
    EXPECT_TRUE(planPagedKVInstance(tiers, budgetFor(),
        PagedKVInstancePolicy{8, 2, 4, 4}, DeviceId::cpu()).has_value());
}

TEST(PagedKVInstancePlan, InvalidIntentsFailTyped)
{
    PagedKVTierConfig disk_without_dir;
    disk_without_dir.disk_enabled = true; // No quota/dir: invalid intent.
    EXPECT_THROW(planPagedKVInstance(disk_without_dir, budgetFor(),
        PagedKVInstancePolicy{8, 2, 4, 4}, DeviceId::cpu()), std::invalid_argument);
    EXPECT_THROW(planPagedKVInstance(PagedKVTierConfig{}, budgetFor(),
        PagedKVInstancePolicy{0, 2, 4, 4}, DeviceId::cpu()), std::invalid_argument);
}
