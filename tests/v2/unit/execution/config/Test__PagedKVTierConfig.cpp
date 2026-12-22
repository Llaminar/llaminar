/**
 * @file Test__PagedKVTierConfig.cpp
 * @brief Typed paged-KV tier intent validation (design §4.3 contract).
 *
 * These are constructed configuration contract tests: they verify that the
 * packed pool's limits derive from the prefix-cache configuration, that an
 * impossible tier combination is rejected before any instance is built, that
 * the storage modes parse per the storage table, and that the packed CPU
 * serving route selection is one typed decision. They do not claim a live serving
 * route, UMA observation or disk durability (those remain P3/P6).
 */
#include "execution/config/PackedCPUServingSelection.h"
#include "models/GraphTypes.h"
#include "execution/config/RuntimeConfig.h"
#include <gtest/gtest.h>

using namespace llaminar2;

/** @test The packed pool's limits derive from the prefix-cache config: the
 * RAM budget bounds the pool (all KV in the tier) and the storage mode decides
 * the disk tier per the CPU storage table. */
TEST(PagedKVTierConfig, PackedLimitsDeriveFromPrefixCacheConfig)
{
    PrefixCacheRuntimeConfig prefix;
    EXPECT_FALSE(resolvePackedCPUServingLimits(prefix).pool_cap_exact)
        << "the default RAM budget adapts";
    prefix.ram_budget_authored = true;
    EXPECT_TRUE(resolvePackedCPUServingLimits(prefix).pool_cap_exact)
        << "--prefix-cache-ram-budget-mb is exact";
    prefix.ram_budget_bytes = 96ull << 20;
    prefix.disk_budget_bytes = 64ull << 20;
    prefix.disk_dir = "/tmp/llaminar-kv-tier";
    for (const auto mode : {PrefixCacheStorageMode::Device, PrefixCacheStorageMode::Ram})
    {
        prefix.storage_mode = mode;
        const auto limits = resolvePackedCPUServingLimits(prefix);
        EXPECT_EQ(limits.pool_cap_bytes, 96ull << 20);
        EXPECT_FALSE(limits.diskEnabled()) << "CPU device/ram keep prefixes in RAM only";
        EXPECT_TRUE(limits.disk_dir.empty());
        EXPECT_TRUE(limits.valid());
    }
    for (const auto mode : {PrefixCacheStorageMode::Disk, PrefixCacheStorageMode::Tiered})
    {
        prefix.storage_mode = mode;
        const auto limits = resolvePackedCPUServingLimits(prefix);
        EXPECT_EQ(limits.pool_cap_bytes, 96ull << 20);
        EXPECT_EQ(limits.disk_cap_bytes, 64ull << 20) << "CPU disk/tiered add the disk tier";
        EXPECT_EQ(limits.disk_dir, "/tmp/llaminar-kv-tier");
        EXPECT_TRUE(limits.valid());
    }
    prefix.enabled = false;
    const auto off = resolvePackedCPUServingLimits(prefix);
    EXPECT_EQ(off.pool_cap_bytes, 96ull << 20) << "the RAM budget still bounds the pool";
    EXPECT_FALSE(off.diskEnabled()) << "--no-prefix-cache retains nothing on disk";
}

/** @test The pool's disk extents live in a per-instance subdirectory named by
 * model identity, codec and KV geometry, so servers sharing the prefix
 * directory never share or retire each other's extents. */
TEST(PagedKVTierConfig, DiskSubdirectoryIsPerInstanceIdentity)
{
    const auto base = packedCPUServingDiskSubdirectory("abc123", ActivationPrecision::FP32, 24, 2, 64, 8);
    EXPECT_EQ(base, "pooled-kv.abc123.fp32.l24.h2.d64.p8");
    EXPECT_NE(base, packedCPUServingDiskSubdirectory("abc124", ActivationPrecision::FP32, 24, 2, 64, 8));
    EXPECT_NE(base, packedCPUServingDiskSubdirectory("abc123", ActivationPrecision::Q16_1, 24, 2, 64, 8));
    EXPECT_NE(base, packedCPUServingDiskSubdirectory("abc123", ActivationPrecision::FP32, 24, 2, 64, 16));
    EXPECT_NE(base, packedCPUServingDiskSubdirectory("abc123", ActivationPrecision::FP32, 24, 4, 64, 8));
}

/** @test Interim default (until the device default lands): default tiered
 * storage on the CPU pool asks for a disk tier, so the default q16_1 codec
 * refuses with one remedy, and --prefix-cache-storage ram starts. */
TEST(PagedKVTierConfig, DefaultTieredStorageWithQ16RefusesWithOneRemedy)
{
    const PrefixCacheRuntimeConfig defaults;
    ASSERT_EQ(defaults.storage_mode, PrefixCacheStorageMode::Tiered);
    PackedCPUServingFacts facts{.serving = true, .single_cpu_participant = true,
        .architecture = "qwen2", .kv_storage = ActivationPrecision::Q16_1,
        .disk_enabled = resolvePackedCPUServingLimits(defaults).diskEnabled()};
    const auto refused = resolvePackedCPUServingRoute(facts);
    ASSERT_FALSE(refused.ok());
    EXPECT_NE(refused.refusal.find("--prefix-cache-storage ram"), std::string::npos) << refused.refusal;
    auto ram = defaults;
    ram.storage_mode = PrefixCacheStorageMode::Ram;
    facts.disk_enabled = resolvePackedCPUServingLimits(ram).diskEnabled();
    EXPECT_TRUE(resolvePackedCPUServingRoute(facts).packed());
}

/** @test The serving page is the prefix-cache block and the prefill chunk is
 * the largest prefill bucket; a chunk that is not a whole number of pages is
 * refused naming both flags. */
TEST(PagedKVTierConfig, ServingGeometryRequiresWholePageChunks)
{
    EXPECT_TRUE((ServingGeometry{64, 512}.aligned()));
    EXPECT_TRUE((ServingGeometry{8, 64}.aligned()));
    std::string error;
    EXPECT_FALSE((ServingGeometry{48, 512}.aligned(&error)));
    EXPECT_NE(error.find("--prefill-max-bucket-size"), std::string::npos) << error;
    EXPECT_NE(error.find("--prefix-cache-block-size"), std::string::npos) << error;
    EXPECT_FALSE((ServingGeometry{0, 512}.aligned()));
}

/** @test The packed pool never reads a zero RAM budget as "all remaining
 * memory": it is refused, naming the flag. Resolving limits itself does not
 * refuse, so routes that never select the pool keep their own handling. */
TEST(PagedKVTierConfig, ZeroRamBudgetRefusesOnlyForThePool)
{
    PrefixCacheRuntimeConfig prefix;
    prefix.ram_budget_bytes = 0;
    prefix.ram_budget_authored = true;
    EXPECT_NO_THROW((void)resolvePackedCPUServingLimits(prefix));
    const std::string refusal = packedCPUServingRamBudgetRefusal(prefix);
    EXPECT_NE(refusal.find("--prefix-cache-ram-budget-mb"), std::string::npos) << refusal;
    prefix.ram_budget_bytes = 1;
    EXPECT_TRUE(packedCPUServingRamBudgetRefusal(prefix).empty());
}

/** @test Resolved limits refuse an unconsumed or incomplete disk tier. */
TEST(PagedKVTierConfig, DiskLimitsRequireQuotaAndDirectory)
{
    PagedKVTierLimits limits;
    EXPECT_TRUE(limits.valid());
    limits.disk_cap_bytes = 1ull << 30;
    EXPECT_FALSE(limits.valid()); // No directory.
    limits.disk_dir = "/var/lib/llaminar/kv";
    EXPECT_TRUE(limits.valid());
    limits.disk_cap_bytes = 0;
    EXPECT_FALSE(limits.valid()); // A directory alone is unconsumed.
}

/** @test 'disabled' is not a storage mode: it refuses with a pointer to
 * --no-prefix-cache, and the four table modes parse. */
TEST(PagedKVTierConfig, StorageModesParseAndDisabledRefuses)
{
    EXPECT_EQ(parsePrefixCacheStorageMode("device"), PrefixCacheStorageMode::Device);
    EXPECT_EQ(parsePrefixCacheStorageMode("ram"), PrefixCacheStorageMode::Ram);
    EXPECT_EQ(parsePrefixCacheStorageMode("disk"), PrefixCacheStorageMode::Disk);
    EXPECT_EQ(parsePrefixCacheStorageMode("tiered"), PrefixCacheStorageMode::Tiered);
    EXPECT_FALSE(parsePrefixCacheStorageMode("vram").has_value());
    for (const char *token : {"disabled", "off"})
    {
        try
        {
            (void)parsePrefixCacheStorageMode(token);
            ADD_FAILURE() << token << " must refuse";
        }
        catch (const std::invalid_argument &e)
        {
            EXPECT_NE(std::string(e.what()).find("--no-prefix-cache"), std::string::npos) << e.what();
        }
    }
}

/** @test The ring prefix cache refuses disk storage (no RAM base tier)
 * instead of substituting another combination; device, ram and tiered keep
 * their existing ring behaviour, and a disabled cache is served. */
TEST(PagedKVTierConfig, RingRefusesDiskStorage)
{
    PrefixCacheRuntimeConfig prefix;
    for (const auto mode : {PrefixCacheStorageMode::Device, PrefixCacheStorageMode::Ram,
                            PrefixCacheStorageMode::Tiered})
    {
        prefix.storage_mode = mode;
        EXPECT_STREQ(ringPrefixCacheStorageRefusal(prefix), "");
    }
    prefix.storage_mode = PrefixCacheStorageMode::Disk;
    EXPECT_NE(std::string(ringPrefixCacheStorageRefusal(prefix)).find("disk"), std::string::npos);
    prefix.enabled = false;
    EXPECT_STREQ(ringPrefixCacheStorageRefusal(prefix), "");
}

namespace
{
/** @brief An eligible HTTP-serving dense CPU participant with defaults. */
PackedCPUServingFacts eligibleServing()
{
    return PackedCPUServingFacts{
        .serving = true,
        .single_cpu_participant = true,
        .architecture = "qwen2",
        .kv_storage = ActivationPrecision::Q16_1,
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
 * FP32 with or without disk. */
TEST(PagedKVTierConfig, PackedRouteFollowsEligibleServingFacts)
{
    EXPECT_TRUE(resolvePackedCPUServingRoute(eligibleServing()).packed());
    auto fp32 = eligibleServing();
    fp32.kv_storage = ActivationPrecision::FP32;
    EXPECT_TRUE(resolvePackedCPUServingRoute(fp32).packed());
    fp32.disk_enabled = true;
    EXPECT_TRUE(resolvePackedCPUServingRoute(fp32).packed());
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
    facts.architecture = "qwen4exp";
    EXPECT_TRUE(selectsRing(facts));
    facts.mtp = true;
    EXPECT_TRUE(selectsRing(facts)) << "Qwen4exp sparse attention keeps the ring with or without MTP";
    facts = eligibleServing();
    facts.kv_storage = ActivationPrecision::FP16;
    EXPECT_TRUE(selectsRing(facts));
}

/** @test Disabling prefix reuse and MTP must not admit a model whose graph
 * never consumes the pool. A disk request must not trigger a pooled-codec
 * refusal on the model's own storage path. */
TEST(PagedKVTierConfig, OnlyGraphsWithPooledAppendAndAttentionAdmitPages)
{
    auto facts = eligibleServing();
    for (const auto architecture : {"qwen2", "qwen3", "qwen35", "qwen35moe"})
    {
        facts.architecture = architecture;
        EXPECT_TRUE(resolvePackedCPUServingRoute(facts).packed()) << architecture;
    }
    for (const auto architecture : {"deepseek4", "nemochonk", "qwen4exp", "unknown"})
    {
        facts.architecture = architecture;
        for (bool disk : {false, true})
        {
            facts.disk_enabled = disk;
            EXPECT_TRUE(selectsRing(facts)) << architecture;
            EXPECT_NE(resolvePackedCPUServingRoute(facts).ring_reason.find(architecture), std::string::npos);
        }
    }
}

/** @test A hybrid model (recurrent layers beside attention) takes the pool
 * when prefix reuse is off, on both pooled codecs, and keeps the ring with a
 * reason while prefix reuse is on: the pool keeps no recurrent checkpoint at
 * prefix boundaries yet. Prefix reuse alone never moves a dense model. */
TEST(PagedKVTierConfig, HybridModelTakesThePoolOnlyWithoutPrefixReuse)
{
    auto facts = eligibleServing();
    facts.recurrent_layers = true;
    EXPECT_TRUE(resolvePackedCPUServingRoute(facts).packed());
    facts.kv_storage = ActivationPrecision::FP32;
    EXPECT_TRUE(resolvePackedCPUServingRoute(facts).packed());
    facts.prefix_reuse = true;
    EXPECT_TRUE(selectsRing(facts));
    EXPECT_NE(resolvePackedCPUServingRoute(facts).ring_reason.find("recurrent checkpoints"), std::string::npos);
    facts.recurrent_layers = false;
    EXPECT_TRUE(resolvePackedCPUServingRoute(facts).packed()) << "dense prefix reuse stays on the pool";
}

/** @test Routed experts are not a model refusal: a hybrid MoE model (qwen35moe)
 * presents the same facts as a hybrid model and follows the same rule, the
 * graph refusal identifies the unsupported architecture, and MTP on a
 * routed-expert model keeps the ring with its own reason. */
TEST(PagedKVTierConfig, RoutedExpertsFollowTheHybridRule)
{
    auto facts = eligibleServing();
    facts.recurrent_layers = true;
    EXPECT_TRUE(resolvePackedCPUServingRoute(facts).packed());
    facts.prefix_reuse = true;
    EXPECT_TRUE(selectsRing(facts));
    facts = eligibleServing();
    facts.routed_experts = true;
    EXPECT_TRUE(resolvePackedCPUServingRoute(facts).packed()) << "a dense MoE model takes the pool";
    facts.mtp = true;
    ASSERT_TRUE(selectsRing(facts));
    EXPECT_NE(resolvePackedCPUServingRoute(facts).ring_reason.find("MoE"), std::string::npos);
    facts = eligibleServing();
    facts.architecture = "qwen4exp";
    const auto reason = resolvePackedCPUServingRoute(facts).ring_reason;
    EXPECT_EQ(reason.find("routed experts"), std::string::npos) << reason;
    EXPECT_NE(reason.find("qwen4exp"), std::string::npos) << reason;
}

/** @test No config value selects the implementation: a configured disk tier
 * on a ring run belongs to the ring prefix cache and is not a refusal or a
 * forced packed route. */
TEST(PagedKVTierConfig, DiskTierDoesNotSelectTheRoute)
{
    auto facts = eligibleServing();
    facts.serving = false;
    facts.disk_enabled = true;
    EXPECT_TRUE(selectsRing(facts));
    facts = eligibleServing();
    facts.kv_storage = ActivationPrecision::FP16;
    facts.disk_enabled = true;
    EXPECT_TRUE(selectsRing(facts));
}

/** @test Until the Q16_1 archive lands, a configured disk tier refuses
 * instead of being left unconsumed. */
TEST(PagedKVTierConfig, Q16PackedServingRefusesDiskTier)
{
    auto facts = eligibleServing();
    facts.disk_enabled = true;
    const auto selection = resolvePackedCPUServingRoute(facts);
    EXPECT_FALSE(selection.ok());
    // One cause and exactly one remedy: fp32 is not suggested because the
    // default tiered storage would then enable the disk tier.
    EXPECT_NE(selection.refusal.find("no disk archive yet"), std::string::npos) << selection.refusal;
    EXPECT_NE(selection.refusal.find("--prefix-cache-storage ram"), std::string::npos) << selection.refusal;
    EXPECT_EQ(selection.refusal.find("fp32"), std::string::npos) << selection.refusal;
}

/** @test Regression (M1 real-model run): a qwen35 model whose layers are all
 * full attention keeps GDN geometry in its metadata but has no recurrent
 * layers, so the packed pool treats it as an attention model; a layer map with
 * one GDN layer is hybrid. */
TEST(PagedKVTierConfig, GDNMetadataWithoutRecurrentLayersIsNotHybrid)
{
    GraphConfig config;
    config.gdn.conv_kernel_size = 4;
    config.gdn.state_size = 128;
    ASSERT_TRUE(config.hasGDN());
    config.layer_types = {"full_attention", "full_attention", "full_attention"};
    EXPECT_FALSE(config.hasRecurrentLayers());
    config.layer_types[1] = "gdn";
    EXPECT_TRUE(config.hasRecurrentLayers());
    GraphConfig dense;
    dense.layer_types = {"gdn"};
    EXPECT_FALSE(dense.hasRecurrentLayers()) << "no GDN geometry, no recurrent state";
}

/** @test Regression (M1 real-model run): a serving runner's MTP request
 * envelope covers every seat, so its grouped-verifier graph family (seats x
 * verifier rows) fits the retained row capacity; a fixed cohort keeps its
 * configured batch. */
TEST(PagedKVTierConfig, ServingMTPEnvelopeCoversEverySeat)
{
    EXPECT_EQ(servingMTPRequestEnvelope(1, 4, /*serving=*/true), 4);
    EXPECT_EQ(servingMTPRequestEnvelope(6, 4, /*serving=*/true), 6);
    EXPECT_EQ(servingMTPRequestEnvelope(1, 4, /*serving=*/false), 1);
}

/** @test Regression (M1 real-model run): the packed pool keeps no ring MTP
 * rollback checkpoint pool; a ring runner that retains MTP does. */
TEST(PagedKVTierConfig, PackedMTPKeepsNoRingCheckpointPool)
{
    EXPECT_FALSE(packedCPUServingKeepsRingMTPCheckpoints(/*retains_mtp=*/true, /*packed=*/true));
    EXPECT_TRUE(packedCPUServingKeepsRingMTPCheckpoints(/*retains_mtp=*/true, /*packed=*/false));
    EXPECT_FALSE(packedCPUServingKeepsRingMTPCheckpoints(/*retains_mtp=*/false, /*packed=*/false));
}

/** @test MTP takes the pool on an attention-only model with prefix reuse
 * off, on both pooled codecs. With prefix reuse (the shifted history is not
 * retained with prefix entries yet) or recurrent layers (no rollback of
 * recurrent state for rejected verifier rows yet) it keeps the ring with its
 * reason; the hybrid prefix reason still wins for a hybrid model with prefix
 * reuse. */
TEST(PagedKVTierConfig, MTPTakesThePoolOnlyForAttentionModelsWithoutPrefixReuse)
{
    auto facts = eligibleServing();
    facts.mtp = true;
    EXPECT_TRUE(resolvePackedCPUServingRoute(facts).packed());
    facts.kv_storage = ActivationPrecision::FP32;
    EXPECT_TRUE(resolvePackedCPUServingRoute(facts).packed());

    facts.prefix_reuse = true;
    ASSERT_TRUE(selectsRing(facts));
    EXPECT_NE(resolvePackedCPUServingRoute(facts).ring_reason.find("shifted MTP history"), std::string::npos);

    facts.prefix_reuse = false;
    facts.recurrent_layers = true;
    ASSERT_TRUE(selectsRing(facts));
    EXPECT_NE(resolvePackedCPUServingRoute(facts).ring_reason.find("rewind recurrent state"), std::string::npos);

    facts.prefix_reuse = true;
    ASSERT_TRUE(selectsRing(facts));
    EXPECT_NE(resolvePackedCPUServingRoute(facts).ring_reason.find("recurrent checkpoints"), std::string::npos);
}
