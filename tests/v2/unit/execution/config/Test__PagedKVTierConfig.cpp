/**
 * @file Test__PagedKVTierConfig.cpp
 * @brief Typed paged-KV tier intent validation (design §4.3 contract).
 *
 * These are constructed configuration contract tests: they verify that an
 * impossible tier combination is rejected before any instance is built, that
 * explicit caps require finite quotas, and that the pool/tier modes pass into
 * a resolved runtime config unchanged, and that the packed CPU serving
 * route selection is one typed decision. They do not claim a live serving
 * route, UMA observation or disk durability (those remain P3/P6).
 */
#include "execution/config/PackedCPUServingSelection.h"
#include "execution/config/RuntimeConfig.h"
#include <gtest/gtest.h>

using namespace llaminar2;

/** @test Default intent is legal: auto pool, host off, disk off. */
TEST(PagedKVTierConfig, DefaultIntentIsLegalAndExplicit)
{
    PagedKVTierConfig config;
    std::string error;
    EXPECT_TRUE(config.valid(&error)) << error;
    EXPECT_EQ(config.pool_budget_mode, PagedKVPoolBudgetMode::Auto);
    EXPECT_EQ(config.host_tier_mode, PagedKVHostTierMode::Off);
    EXPECT_FALSE(config.disk_enabled);
    EXPECT_EQ(pagedKVPoolBudgetModeToString(config.pool_budget_mode), std::string("auto"));
    EXPECT_EQ(pagedKVHostTierModeToString(config.host_tier_mode), std::string("off"));
}

/** @test Explicit caps require positive finite budgets; zero refuses typed. */
TEST(PagedKVTierConfig, ExplicitCapsRequirePositiveFiniteBudgets)
{
    PagedKVTierConfig cap_pool;
    cap_pool.pool_budget_mode = PagedKVPoolBudgetMode::Cap;
    EXPECT_FALSE(cap_pool.valid());
    cap_pool.pool_cap_bytes = 4096;
    EXPECT_TRUE(cap_pool.valid());

    PagedKVTierConfig cap_host;
    cap_host.host_tier_mode = PagedKVHostTierMode::Cap;
    EXPECT_FALSE(cap_host.valid());
    cap_host.host_cap_bytes = 8192;
    EXPECT_TRUE(cap_host.valid());
}

/** @test Disk enablement requires an explicit finite quota and configured directory. */
TEST(PagedKVTierConfig, DiskEnablementRequiresQuotaAndDirectory)
{
    PagedKVTierConfig config;
    config.disk_enabled = true;
    EXPECT_FALSE(config.valid()); // No quota or directory.
    config.disk_cap_bytes = 1ull << 30;
    EXPECT_FALSE(config.valid()); // Still no directory.
    config.disk_dir = "/var/lib/llaminar/kv";
    EXPECT_FALSE(config.valid()); // Still no admitted extent membership.
    config.disk_journal_membership = 128;
    EXPECT_TRUE(config.valid());
    // A directory without a quota still refuses.
    config.disk_cap_bytes = 0;
    EXPECT_FALSE(config.valid());
}

/** @test Resolution fails closed on an invalid authored intent. */
TEST(PagedKVTierConfig, ResolutionFailsClosedOnInvalidIntent)
{
    PagedKVTierConfig invalid;
    invalid.disk_enabled = true;
    invalid.disk_cap_bytes = 0;
    EXPECT_THROW(RuntimeConfig::fromOrchestrationConfig(4096, 1, "fp32", "fp32",
        FusedAttentionBackend::JIT, RoutedExpertComputePolicy::Apportioned,
        MoEHotExpertCacheConfig{}, RoutedExpertPrefillRuntimeConfig{},
        MoERebalanceRuntimeConfig{}, {}, invalid), std::invalid_argument);
}

/** @test A complete typed intent survives resolution unchanged. */
TEST(PagedKVTierConfig, CompleteIntentSurvivesResolutionUnchanged)
{
    PagedKVTierConfig intent;
    intent.pool_budget_mode = PagedKVPoolBudgetMode::Cap;
    intent.pool_cap_bytes = 5 * 1024 * 1024;
    intent.host_tier_mode = PagedKVHostTierMode::Cap;
    intent.host_cap_bytes = 2 * 1024 * 1024;
    intent.disk_enabled = true;
    intent.disk_cap_bytes = 64 * 1024 * 1024;
    intent.disk_journal_membership = 256;
    intent.disk_dir = "/tmp/llaminar-kv-tier";
    auto runtime = RuntimeConfig::fromOrchestrationConfig(4096, 2, "fp32", "fp32",
        FusedAttentionBackend::JIT, RoutedExpertComputePolicy::Apportioned,
        MoEHotExpertCacheConfig{}, RoutedExpertPrefillRuntimeConfig{},
        MoERebalanceRuntimeConfig{}, {}, intent);
    EXPECT_EQ(runtime.paged_kv_tiers.pool_cap_bytes, 5 * 1024 * 1024u);
    EXPECT_EQ(runtime.paged_kv_tiers.host_cap_bytes, 2 * 1024 * 1024u);
    EXPECT_EQ(runtime.paged_kv_tiers.disk_cap_bytes, 64 * 1024 * 1024u);
    EXPECT_EQ(runtime.paged_kv_tiers.disk_journal_membership, 256u);
    EXPECT_TRUE(runtime.paged_kv_tiers.disk_enabled);
    EXPECT_EQ(runtime.paged_kv_tiers.disk_dir, std::string("/tmp/llaminar-kv-tier"));
}

namespace
{
/** @brief An eligible HTTP-serving dense CPU participant with defaults. */
PackedCPUServingFacts eligibleServing()
{
    return PackedCPUServingFacts{
        .serving = true,
        .single_cpu_participant = true,
        .dense_attention_without_mtp = true,
        .kv_storage = ActivationPrecision::Q16_1,
        .pool_cap_authored = false,
        .disk_enabled = false,
    };
}

/** @return Whether the facts select the ring without a refusal. */
bool selectsRing(const PackedCPUServingFacts &facts)
{
    const auto selection = resolvePackedCPUServingRoute(facts);
    return selection.ok() && selection.route == PackedCPUServingRoute::Ring &&
           !selection.ring_reason.empty();
}
} // namespace

/** @test The packed pool follows from facts alone: dense single-participant
 * CPU HTTP serving with the production default Q16_1 codec and disk off, and
 * FP32 with or without disk. An authored cap only bounds that same pool. */
TEST(PagedKVTierConfig, PackedRouteFollowsEligibleServingFacts)
{
    EXPECT_TRUE(resolvePackedCPUServingRoute(eligibleServing()).packed());
    auto fp32 = eligibleServing();
    fp32.kv_storage = ActivationPrecision::FP32;
    EXPECT_TRUE(resolvePackedCPUServingRoute(fp32).packed());
    fp32.disk_enabled = true;
    EXPECT_TRUE(resolvePackedCPUServingRoute(fp32).packed());
    auto capped = eligibleServing();
    capped.pool_cap_authored = true;
    EXPECT_TRUE(resolvePackedCPUServingRoute(capped).packed())
        << "a cap bounds the pool; it neither selects nor changes the route";
}

/** @test Every ineligible fact selects the ring with a diagnostic reason,
 * regardless of the pool controls. */
TEST(PagedKVTierConfig, IneligibleFactsSelectTheRing)
{
    auto facts = eligibleServing();
    facts.serving = false;
    EXPECT_TRUE(selectsRing(facts)) << "single-request execution keeps the ring";
    facts = eligibleServing();
    facts.single_cpu_participant = false;
    EXPECT_TRUE(selectsRing(facts));
    facts = eligibleServing();
    facts.dense_attention_without_mtp = false;
    EXPECT_TRUE(selectsRing(facts));
    facts = eligibleServing();
    facts.kv_storage = ActivationPrecision::FP16;
    EXPECT_TRUE(selectsRing(facts));
}

/** @test No config value selects the implementation: an authored pool cap
 * where the facts select the ring is refused precisely (never an inert cap,
 * never a forced packed route). */
TEST(PagedKVTierConfig, PoolCapOnTheRingRouteRefuses)
{
    const auto refusal = [](PackedCPUServingFacts f) {
        f.pool_cap_authored = true;
        const auto selection = resolvePackedCPUServingRoute(f);
        EXPECT_FALSE(selection.packed());
        return selection.refusal;
    };
    auto facts = eligibleServing();
    facts.serving = false;
    EXPECT_NE(refusal(facts).find("HTTP continuous batching"), std::string::npos);
    facts = eligibleServing();
    facts.single_cpu_participant = false;
    EXPECT_NE(refusal(facts).find("one original"), std::string::npos);
    facts = eligibleServing();
    facts.dense_attention_without_mtp = false;
    EXPECT_NE(refusal(facts).find("dense attention-only"), std::string::npos);
    facts = eligibleServing();
    facts.kv_storage = ActivationPrecision::FP16;
    EXPECT_NE(refusal(facts).find("fp32 and q16_1"), std::string::npos);
}

/** @test Until the Q16_1 archive lands, a configured disk tier refuses
 * instead of being left unconsumed. */
TEST(PagedKVTierConfig, Q16PackedServingRefusesDiskTier)
{
    auto facts = eligibleServing();
    facts.disk_enabled = true;
    const auto selection = resolvePackedCPUServingRoute(facts);
    EXPECT_FALSE(selection.ok());
    EXPECT_NE(selection.refusal.find("disk archive is not implemented"), std::string::npos);
}
