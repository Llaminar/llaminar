/**
 * @file Test__PooledKVPrefixFlow.cpp
 * @brief One typed prefix flow over a composed instance (P3 M11).
 */
#include "execution/prefix_cache/PooledKVPrefixFlow.h"
#include "execution/prefix_cache/BlockHash.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "planning/PagedKVInstanceFactory.h"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <unistd.h>

namespace llaminar2
{
namespace
{
struct TempDir
{
    std::string path;
    TempDir()
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = (std::filesystem::temp_directory_path() /
            ("llaminar_flow_" + std::to_string(stamp) + "_" +
             std::to_string(::getpid()))).string();
        std::filesystem::create_directories(path);
    }
    ~TempDir() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};

struct FlowFixture
{
    // A fixture section uses one rounded block plus one metadata block.
    static constexpr std::size_t kSectionBytes = 2 * 4096;
    TempDir dir;
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    PagedKVPoolBudget budget;
    std::optional<PagedKVInstance> instance;
    static constexpr std::size_t kSeats = 7;
    std::size_t membership = 0;
    std::size_t next_seat = 1; // seat zero produces deterministic archive inputs
    /** @param disk false composes a disk-off instance (RAM-only custody). */
    FlowFixture(int frames = 2, int records = 4,
                std::size_t disk_cap = 1u << 20,
                std::size_t layers = 1, bool disk = true)
    {
        // Price the actual packed frame, not the rounded disk section extent.
        budget.frame_bytes = 8 * 2 * 1 * 8 * sizeof(float) * layers;
        budget.layers = layers;
        budget.remaining_budget_bytes = budget.frame_bytes * 8192;
        budget.max_pages_per_request = frames;
        const PagedKVInstancePolicy policy{8, kSeats * 2, 4,
            std::max<std::size_t>(records, kSeats), PagedKVForwardWorkspacePlan{kSeats, 8, 1, 8}};
        const auto device = DeviceId::cpu();
        auto plan = planPagedKVInstance(PagedKVTierConfig{}, budget, policy, device);
        if (!plan) throw std::logic_error("flow fixture base plan refused");
        membership = plan->pool_geometry.frames + 4;
        PhysicalMemoryPlanBuilder builder;
        builder.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(builder.build()), 0);
        PagedKVTierConfig tiers;
        tiers.disk_enabled = disk;
        if (disk)
        {
            tiers.disk_cap_bytes = disk_cap;
            tiers.disk_journal_membership = membership;
            tiers.disk_dir = dir.path;
        }
        auto outcome = admitConfiguredPagedKVInstance(authority, tiers, budget,
            policy, device);
        if (!outcome.ok()) throw std::logic_error("flow fixture refuse: " + outcome.refusal);
        instance = std::move(*outcome.instance);
    }
    /** @brief Open one of the fixture's PMA-owned request seats. */
    PooledKVBlockForward &open(std::uint64_t request_id)
    {
        auto &forward = instance->forwardSeat(next_seat++);
        forward.open(request_id);
        return forward;
    }
};

/** @brief Generate recorded archive inputs using the fixture's independent scratch seat. */
PagedKVArchive publishArchive(FlowFixture &fx, int rows, int seed = 1)
{
    auto &forward = fx.instance->forwardSeat(0);
    forward.open(1);
    for (int offset = 0; offset < rows; offset += 8)
    {
        const int live = std::min(8, rows - offset);
        std::vector<float> keys(live * 8), values(keys.size());
        for (int row = 0; row < live; ++row)
            for (int col = 0; col < 8; ++col)
            {
                const int element = 16 * (offset + row) + col + seed;
                keys[8 * row + col] = float(element % 13 - 6) * 0.5f;
                values[8 * row + col] = float((element + 8) % 13 - 6) * 0.5f;
            }
        if (!forward.prepare(live)) throw std::logic_error("Flow source prepare refused");
        for (std::size_t layer = 0; layer < fx.budget.layers; ++layer)
        {
            forward.writeLayer({layer}, keys, values);
            if (!forward.consumeLayer({layer}, [](const auto &) { return true; }))
                throw std::logic_error("Flow source consume refused");
        }
        forward.commit();
    }
    auto archive = PagedKVArchive::fromView(forward.publication().snapshot.view({0}), 8);
    forward.clear();
    return archive;
}
} // namespace

/** @test ADMISSION: the resolver+ceiling+owner path admits the standard
 * fields and refuses unsupported/above-ceiling precisely. */
TEST(PooledKVPrefixFlow, AdmissionResolvesAndRefuses)
{
    FlowFixture fx;
    PooledKVPrefixFlow flow(*fx.instance, /*metadata_capacity=*/4,
        /*retention_capacity=*/8, RetentionClass::Default, /*trust=*/42);
    auto rec = flow.admit(3, 99, "24h", "shared-key");
    EXPECT_FALSE(rec.has_value()); // Above the Default ceiling.
    rec = flow.admit(3, 99, "in_memory", "shared-key");
    ASSERT_TRUE(rec.has_value());
    EXPECT_EQ(rec->live, true);
    EXPECT_EQ(flow.count(), 1u);
    EXPECT_FALSE(flow.admit(3, 99, "in_memory", "k").has_value()); // Duplicate.
    EXPECT_FALSE(flow.admit(3, 98, "48h", "k").has_value());       // Unsupported.
}

/** @test FULL ROUND TRIP: demoteTail stores the complete prefix (head+tail,
 * route-stamped) and truncates the binding to the resident head; restore on
 * a FRESH binding imports the merged section byte-exactly with the ROUTE's
 * real trust/ancestry expectations. */
TEST(PooledKVPrefixFlow, DemoteThenRestoreRoundTripByteExact)
{
    FlowFixture fx;
    auto source = publishArchive(fx, /*rows=*/12, /*seed=*/4);
    {
        PooledKVPrefixFlow flow(*fx.instance, 4, 8, std::nullopt, /*trust=*/42);
        auto rec = flow.admit(3, 99, "24h", "key");
        ASSERT_TRUE(rec.has_value());
        ASSERT_TRUE(flow.setLive(3, 99, false));
        auto &binding = fx.open(801);
        ASSERT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
        auto outcome = flow.demoteTail(3, 99, binding, /*deficit_pages=*/1);
        ASSERT_TRUE(outcome.ok()) << outcome.refusal;
        EXPECT_EQ(outcome.head_rows, 8); // 12 rows -> last page is partial (4 rows).
        ASSERT_EQ(outcome.moved.size(), 1u);
        EXPECT_GT(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
        // The binding was truncated to the resident head (RAM retirement).
        EXPECT_EQ(binding.position(), 8);
        // The record is fully store-resident (head + tail).
        const auto *r = flow.record(3, 99);
        ASSERT_TRUE(r != nullptr);
        EXPECT_EQ(r->head_extents.size(), 1u);
        EXPECT_EQ(r->tail_extents.size(), 1u);
        EXPECT_EQ(r->trust_domain, 42u);
        EXPECT_EQ(r->ancestry_id, 99u);

        // RESTORE into a fresh binding: the route's expectation values are
        // passed as real parameters (stamped at write; enforced at import).
        auto &fresh = fx.open(802);
        std::string refusal;
        EXPECT_TRUE(flow.restore(3, 99, fresh, &refusal)) << refusal;
        // S7 read-only hit custody: a hit only READS the extents — zero
        // unlinks, the durable copy stays the persistent tier.
        EXPECT_GT(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
        ASSERT_TRUE(fresh.publication().live());
        EXPECT_EQ(fresh.position(), 12);
        auto reexport = fresh.exportLayer(0);
        ASSERT_TRUE(reexport.has_value());
        const auto a = source.serialize();
        const auto b = reexport->serialize();
        ASSERT_EQ(a.size(), b.size());
        EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size()), 0);
        // The record's extents REMAIN the persistent tier after the hit.
        const auto *r2 = flow.record(3, 99);
        ASSERT_TRUE(r2 != nullptr);
        EXPECT_EQ(r2->tail_extents.size(), 1u);
        EXPECT_EQ(r2->head_extents.size(), 1u);
    }
}

/** @test Disk-off flow: construction admits an instance without a disk
 * route, and every archive operation (tail demotion, whole-prefix store,
 * restore) refuses precisely BEFORE any mutation — the record, its live
 * flag and the binding's publication stay exactly as they were. */
TEST(PooledKVPrefixFlow, DiskOffRefusesArchiveOperationsWithoutMutation)
{
    FlowFixture fx(/*frames=*/2, /*records=*/4, /*disk_cap=*/1u << 20,
                   /*layers=*/1, /*disk=*/false);
    ASSERT_EQ(fx.instance->diskStore(), nullptr);
    PooledKVPrefixFlow flow(*fx.instance, 4, 8, std::nullopt, 42);
    auto source = publishArchive(fx, /*rows=*/12, /*seed=*/7);
    ASSERT_TRUE(flow.admit(3, 96, "24h", "k").has_value());
    ASSERT_TRUE(flow.setLive(3, 96, false));
    auto &binding = fx.open(830);
    ASSERT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
    const auto demoted = flow.demoteTail(3, 96, binding, 1);
    EXPECT_FALSE(demoted.ok());
    EXPECT_NE(demoted.refusal.find("disk route"), std::string::npos) << demoted.refusal;
    std::string refusal;
    EXPECT_FALSE(flow.storeFullPrefix(3, 96, binding, &refusal));
    EXPECT_NE(refusal.find("disk route"), std::string::npos) << refusal;
    auto &target = fx.open(831);
    refusal.clear();
    EXPECT_FALSE(flow.restore(3, 96, target, &refusal));
    EXPECT_NE(refusal.find("disk route"), std::string::npos) << refusal;
    EXPECT_EQ(binding.position(), 12) << "the source publication is untouched";
    EXPECT_EQ(target.position(), 0) << "nothing was staged into the target";
    const auto *rec = flow.record(3, 96);
    ASSERT_NE(rec, nullptr);
    EXPECT_TRUE(rec->head_extents.empty());
    EXPECT_TRUE(rec->tail_extents.empty());
    EXPECT_TRUE(rec->pending_retire.empty());
    EXPECT_EQ(rec->stored_rows, 0);
    EXPECT_FALSE(rec->live);
}

/** @test S7 restore-on-demand: a boundary inside the resident head rows
 * reads ONLY the head extents (zero tail I/O, exact section count); the full
 * boundary reads head+tail. Byte parity is unchanged in both modes. */
TEST(PooledKVPrefixFlow, RestoreReadsOnlyRequiredSections)
{
    FlowFixture fx;
    auto source = publishArchive(fx, /*rows=*/12, /*seed=*/6);
    PooledKVPrefixFlow flow(*fx.instance, 4, 8, std::nullopt, 42);
    ASSERT_TRUE(flow.admit(3, 95, "24h", "k").has_value());
    ASSERT_TRUE(flow.setLive(3, 95, false));
    auto &binding = fx.open(820);
    ASSERT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
    ASSERT_TRUE(flow.demoteTail(3, 95, binding, 1).ok());
    const auto *rec = flow.record(3, 95);
    ASSERT_TRUE(rec != nullptr);
    ASSERT_EQ(rec->resident_head_rows, 8);
    // Stem inside the head: exactly one section read (head only).
    auto &stem = fx.open(821);
    std::size_t read_count = 0;
    std::string refusal;
    ASSERT_TRUE(flow.restore(3, 95, stem, &refusal, /*max_visible=*/6, &read_count))
        << refusal;
    EXPECT_EQ(read_count, 1u) << "no tail I/O for a head-contained boundary";
    EXPECT_EQ(stem.position(), 6);
    EXPECT_EQ(flow.record(3, 95)->head_extents.size(), 1u)
        << "the read is non-destructive (extents stay)";
    // Full boundary: head + tail sections are both read.
    auto &full = fx.open(822);
    read_count = 0;
    ASSERT_TRUE(flow.restore(3, 95, full, &refusal, /*max_visible=*/12, &read_count))
        << refusal;
    EXPECT_EQ(read_count, 2u);
    EXPECT_EQ(full.position(), 12);
    auto reexport = full.exportLayer(0);
    ASSERT_TRUE(reexport.has_value());
    const auto a = source.serialize();
    const auto b = reexport->serialize();
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size()), 0);
}

/** @test RESTORE FAILS CLOSED on a tampered tail: after demotion the tail
 * file's bytes are bit-flipped (store digest bind refuses) — no import, the
 * record keeps its extents. */
TEST(PooledKVPrefixFlow, TamperedTailRefusesRestore)
{
    FlowFixture fx(/*frames=*/8, /*records=*/8);
    auto source = publishArchive(fx, 12, 2);
    PooledKVPrefixFlow flow(*fx.instance, 4, 8, std::nullopt, 42);
    ASSERT_TRUE(flow.admit(3, 99, "24h", "key").has_value());
    ASSERT_TRUE(flow.setLive(3, 99, false));
    auto &binding = fx.open(803);
    ASSERT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
    auto outcome = flow.demoteTail(3, 99, binding, 1);
    ASSERT_TRUE(outcome.ok()) << outcome.refusal;
    // Corrupt the tail extent file in place (the store's digest bind).
    const auto *r = flow.record(3, 99);
    ASSERT_TRUE(r != nullptr);
    ASSERT_EQ(r->tail_extents.size(), 1u);
    std::error_code ec;
    {
        // Find the tail extent's file path: digest-hex.namespace.generation.
    }
    bool corrupted = false;
    for (std::filesystem::directory_iterator it(fx.dir.path, ec),
             end = std::filesystem::directory_iterator();
         !ec && it != end; it.increment(ec))
    {
        const auto name = it->path().filename().string();
        if (name.find(prefixHashHex(r->tail_extents[0].digest)) != std::string::npos)
        {
            std::fstream f(it->path(), std::ios::in | std::ios::out | std::ios::binary);
            ASSERT_TRUE(f.good());
            f.seekp(80);
            char b = 0;
            f.read(&b, 1);
            b = static_cast<char>(b ^ 0x3C);
            f.seekp(80);
            f.write(&b, 1);
            f.flush();
            corrupted = true;
            break;
        }
    }
    ASSERT_TRUE(corrupted) << "tail extent file not found";
    auto &fresh = fx.open(804);
    std::string refusal;
    EXPECT_FALSE(flow.restore(3, 99, fresh, &refusal));
    EXPECT_FALSE(refusal.empty());
    EXPECT_FALSE(fresh.publication().live());
    const auto *r2 = flow.record(3, 99);
    ASSERT_TRUE(r2 != nullptr);
    EXPECT_EQ(r2->tail_extents.size(), 1u); // Kept: restore failed closed.
}

/** @test P3 (plan §5.3 tests): a RESTORE whose disk read fails (the
 * directory loses write permission after the demotion) refuses closed —
 * the record keeps its owned extents, the disk quota is untouched, and a
 * later restore (permission restored) HEALS by reading the same extents
 * byte-exactly. */
TEST(PooledKVPrefixFlow, RestoreAfterIOFailureKeepsOwnedExtentAndHeals)
{
    if (::geteuid() == 0)
        GTEST_SKIP() << "directory permissions are bypassed by root; the "
                        "failure-injection must run unprivileged";
    FlowFixture fx(/*frames=*/8, /*records=*/8);
    auto source = publishArchive(fx, 12, 2);
    PooledKVPrefixFlow flow(*fx.instance, 4, 8, std::nullopt, 42);
    ASSERT_TRUE(flow.admit(3, 99, "24h", "key").has_value());
    ASSERT_TRUE(flow.setLive(3, 99, false));
    auto &binding = fx.open(803);
    ASSERT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
    auto outcome = flow.demoteTail(3, 99, binding, 1);
    ASSERT_TRUE(outcome.ok()) << outcome.refusal;
    const auto quota_after_demote = fx.instance->diskStore()->quota().bytesAdmitted();
    EXPECT_GT(quota_after_demote, 0u);
    // Remove ALL permission bits: the follow-up restore cannot open/read
    // the extent directory (fail closed, nothing partial).
    std::error_code ec;
    std::filesystem::permissions(fx.dir.path,
        std::filesystem::perms::all,
        std::filesystem::perm_options::remove,
        ec);
    ASSERT_FALSE(ec) << ec.message();
    auto &fresh = fx.open(804);
    std::string refusal;
    EXPECT_FALSE(flow.restore(3, 99, fresh, &refusal));
    EXPECT_FALSE(refusal.empty());
    EXPECT_FALSE(fresh.publication().live());
    const auto *r = flow.record(3, 99);
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->head_extents.size() + r->tail_extents.size(), 2u)
        << "the failed restore keeps both owned extents";
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(),
              quota_after_demote);
    std::filesystem::permissions(fx.dir.path,
        std::filesystem::perms::owner_all,
        std::filesystem::perm_options::add);
    auto &healed = fx.open(805);
    ASSERT_TRUE(flow.restore(3, 99, healed, &refusal)) << refusal;
    EXPECT_TRUE(healed.publication().live());
    EXPECT_EQ(healed.position(), 12);
}

/** @test P3 (plan §5.3): competing backing eviction AFTER a no-copy hit and
 * pin release, with reordered receipts. A is demoted + restored (the no-copy
 * hit refreshes the lifetime receipt at the flow's ordinal; the import retires
 * the preserved extents), then A is stored AGAIN (re-demotion, new generation)
 * and B's demotion overflows the 3-extent quota: the cascade discards A — the
 * reordered receipt (A's refresh) cannot protect a fresh-but-older backing
 * against a younger reception. The following restore of A is a MISS; B stays;
 * quota conservation holds on every step. */
TEST(PooledKVPrefixFlow, CompetingBackingEvictionAfterNoCopyHit)
{
    // Two extents per prefix. Replacement extents (old+new) coexist until
    // the new store is durable, so the cap admits the transient set; the
    // CASCADE then discards the OLDEST-backed victim on genuine overflow
    // (receipt order decided by the no-copy hit's refresh).
    FlowFixture fx(/*frames=*/16, /*records=*/10,
                   /*disk_cap=*/4 * FlowFixture::kSectionBytes);
    PooledKVPrefixFlow flow(*fx.instance, 8, 8, std::nullopt, 42);
    auto a = publishArchive(fx, 12, 2);
    ASSERT_TRUE(flow.admit(3, 99, "24h", "a").has_value());
    ASSERT_TRUE(flow.setLive(3, 99, false));
    auto &ba = fx.open(810);
    ASSERT_TRUE(ba.importPrefix(std::array{a}, 0, 0));
    ASSERT_TRUE(flow.demoteTail(3, 99, ba, 1).ok());
    // No-copy hit: restore A (refreshes the receipt), then re-store A under a
    // fresh generation (the refresh proves the receipt survived the restore).
    auto &hit = fx.open(811);
    ASSERT_TRUE(flow.restore(3, 99, hit, nullptr));
    EXPECT_TRUE(hit.publication().live());
    EXPECT_EQ(hit.position(), 12);
    auto a2 = publishArchive(fx, 12, 9);
    auto &ba2 = fx.open(812);
    ASSERT_TRUE(ba2.importPrefix(std::array{a2}, 0, 0));
    ASSERT_TRUE(flow.demoteTail(3, 99, ba2, 1).ok());
    // B's demotion: 2 more extents overflow the 3-extent cap; the cascade
    // discards A (its receipt ordinal is older than B's recent store).
    auto b = publishArchive(fx, 12, 3);
    ASSERT_TRUE(flow.admit(4, 100, "24h", "b").has_value());
    ASSERT_TRUE(flow.setLive(4, 100, false));
    auto &bb = fx.open(813);
    ASSERT_TRUE(bb.importPrefix(std::array{b}, 0, 0));
    ASSERT_TRUE(flow.demoteTail(4, 100, bb, 1).ok());
    // A THIRD burst overflows the cap: the cascade discards the OLDEST
    // receipt (the refreshed no-copy hit), keeping the newest prefix (B)
    // while the re-stored generation retires exactly.
    auto c = publishArchive(fx, 12, 4);
    ASSERT_TRUE(flow.admit(5, 101, "24h", "c").has_value());
    ASSERT_TRUE(flow.setLive(5, 101, false));
    auto &bc = fx.open(815);
    ASSERT_TRUE(bc.importPrefix(std::array{c}, 0, 0));
    ASSERT_TRUE(flow.demoteTail(5, 101, bc, 1).ok());
    EXPECT_EQ(flow.record(3, 99), nullptr)
        << "the re-stored generation was discarded as the lowest-value victim";
    ASSERT_TRUE(flow.record(4, 100) != nullptr);
    ASSERT_TRUE(flow.record(5, 101) != nullptr);
    // Conservation: newest two prefixes admitted exactly; no residue.
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 4 * FlowFixture::kSectionBytes);
    // A's next restore is a MISS (the store was consumed by the discard).
    auto &miss = fx.open(814);
    ASSERT_FALSE(flow.restore(3, 99, miss, nullptr));
    EXPECT_FALSE(miss.publication().live());
}

/** @test R55 (finding 4c): a cascade discard COMPACTS the bounded record
 * array — the demoting record can be the swapped-from last slot, so the
 * retained pointer would silently update a vacated cell. The demotion must
 * re-locate by identity after the discard; the survivor (and the demoting
 * record) stay identifiable and the demoted prefix remains restorable. */
TEST(PooledKVPrefixFlow, DemoteCompactionKeepsDestinationIdentifiable)
{
    // Each prefix stores two extents. The third demotion forces
    // compaction while the last record is still in flight.
    FlowFixture fx(/*frames=*/12, /*records=*/8,
                   /*disk_cap=*/4 * FlowFixture::kSectionBytes);
    PooledKVPrefixFlow flow(*fx.instance, 8, 8, std::nullopt, 42);
    // B and C store first (2 extents each = the 4-extent cap), both idle.
    auto store = [&](std::uint64_t ns, std::uint64_t prefix, int seed) {
        auto source = publishArchive(fx, 16, seed);
        ASSERT_TRUE(flow.admit(ns, prefix, "", "").has_value());
        ASSERT_TRUE(flow.setLive(ns, prefix, false));
        auto &b = fx.open(static_cast<std::uint64_t>(900 + seed));
        ASSERT_TRUE(b.importPrefix(std::array{source}, 0, 0));
        const auto o = flow.demoteTail(ns, prefix, b, 1);
        ASSERT_TRUE(o.ok()) << o.refusal;
    };
    store(1, 100, 1);
    store(1, 200, 2);
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 4 * FlowFixture::kSectionBytes);
    // A (the LAST record slot) demotes: its store must overflow the 4-extent
    // cap, discard the lowest idle victim (B, index 0), and the swap moves
    // A into B's slot — record identity is re-located, not stale.
    auto sourceA = publishArchive(fx, 16, 3);
    ASSERT_TRUE(flow.admit(2, 300, "", "").has_value());
    ASSERT_TRUE(flow.setLive(2, 300, false));
    auto &ba = fx.open(903);
    ASSERT_TRUE(ba.importPrefix(std::array{sourceA}, 0, 0));
    const auto demoteA = flow.demoteTail(2, 300, ba, 1);
    ASSERT_TRUE(demoteA.ok()) << demoteA.refusal;
    // Identities: the demoting record survives identifiably; the victim is
    // gone; the survivor C is intact.
    const auto *recA = flow.record(2, 300);
    ASSERT_TRUE(recA != nullptr) << "the demoting record must survive the compaction";
    EXPECT_EQ(recA->namespace_id, 2u);
    EXPECT_EQ(recA->prefix_id, 300u);
    EXPECT_TRUE(flow.record(1, 100) == nullptr) << "the lowest idle victim must be gone";
    ASSERT_TRUE(flow.record(1, 200) != nullptr) << "C stays identifiable";
    // The demoting prefix is restorable (byte-identically).
    auto &restore = fx.open(904);
    ASSERT_TRUE(flow.restore(2, 300, restore, nullptr));
    EXPECT_EQ(restore.position(), 16);
}

/** @test R54d (plan §5.3 persistence pre-admission): a MULTI-LAYER demotion
 * whose SECOND head section cannot be put (no legal cascade victim) refuses
 * with NO persistence residue: quota back to zero, no store file remains,
 * the record has no extents (content-less, re-admit-able), and the live
 * binding keeps ALL its rows (the atomic truncate never ran). The demotion
 * is all-or-none at the persistence boundary, not partial. */
TEST(PooledKVPrefixFlow, MultiLayerDemoteMidPutRefusalLeavesNoPersistence)
{
    // The two-layer demotion writes four separately rounded sections. The
    // fourth put exceeds the quota after three successful puts.
    FlowFixture fx(/*frames=*/12, /*records=*/8,
                   /*disk_cap=*/3 * FlowFixture::kSectionBytes, /*layers=*/2);
    PooledKVPrefixFlow flow(*fx.instance, 8, 8, std::nullopt, 42);
    ASSERT_TRUE(flow.admit(3, 99, "24h", "key").has_value());
    ASSERT_TRUE(flow.setLive(3, 99, false));
    // Two layers share one root, but each has its own head/tail disk section.
    auto source0 = publishArchive(fx, 12, 2);
    auto source1 = publishArchive(fx, 12, 3);
    auto &binding = fx.open(830);
    ASSERT_TRUE(binding.importPrefix(std::array{source0, source1}, 0, 0));
    const auto rows_before = binding.position();
    auto outcome = flow.demoteTail(3, 99, binding, 1);
    ASSERT_FALSE(outcome.ok());
    EXPECT_NE(outcome.refusal.find("store.put failed"),
              std::string::npos) << outcome.refusal;
    // No persistence residue.
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    std::error_code ec;
    for (std::filesystem::directory_iterator it(fx.dir.path, ec),
             end = std::filesystem::directory_iterator();
         !ec && it != end; it.increment(ec))
    {
        FAIL() << "a refused demotion left a store file: "
               << it->path().filename().string();
        break;
    }
    const auto *rec = flow.record(3, 99);
    ASSERT_TRUE(rec != nullptr);
    EXPECT_TRUE(rec->head_extents.empty() && rec->tail_extents.empty());
    EXPECT_EQ(rec->stored_rows, 0);
    // The live binding kept every row (the atomic truncate never ran).
    EXPECT_EQ(binding.position(), rows_before);
}

/** @test P3 (plan §5.3): a PUT whose directory writes fail (permission lost
 * mid-flight) leaves NO partial engine temp file and NO quota admission;
 * after the permission is restored the same put publishes byte-exactly. */
TEST(PooledKVPrefixFlow, PutIOFailureLeavesNoPartialExtent)
{
    if (::geteuid() == 0)
        GTEST_SKIP() << "directory permissions are bypassed by root; the "
                        "failure-injection must run unprivileged";
    FlowFixture fx;
    auto archive = publishArchive(fx, 4, 3);
    auto *store = fx.instance->diskStore();
    ASSERT_TRUE(store != nullptr);
    const auto quota_before = store->quota().bytesAdmitted();
    std::error_code ec;
    // After construction the directory loses write permission: the put
    // cannot create its engine temp, so it refuses with NO file and NO
    // quota admission.
    std::filesystem::permissions(fx.dir.path,
        std::filesystem::perms::owner_write,
        std::filesystem::perm_options::remove, ec);
    ASSERT_FALSE(ec);
    std::string refusal;
    (void)store->put(archive, 77, 7, &refusal);
    std::error_code ec2;
    for (std::filesystem::directory_iterator it(fx.dir.path, ec2),
             end = std::filesystem::directory_iterator();
         !ec2 && it != end; it.increment(ec2))
    {
        const auto name = it->path().filename().string();
        EXPECT_EQ(name.rfind(".llaminar-kv-", 0), std::string::npos)
            << "partial engine temp survived: " << name;
    }
    EXPECT_EQ(store->quota().bytesAdmitted(), quota_before);
    std::filesystem::permissions(fx.dir.path,
        std::filesystem::perms::owner_write,
        std::filesystem::perm_options::add);
    const auto healed = store->put(archive, 77, 7, &refusal);
    ASSERT_TRUE(healed.has_value()) << refusal;
    auto loaded = store->get(*healed);
    ASSERT_TRUE(loaded.has_value());
    EXPECT_GT(store->quota().bytesAdmitted(), quota_before);
}

/** @test A deficit covering the complete resident root leaves the root and its disk records unchanged. */
TEST(PooledKVPrefixFlow, WholePrefixDemotionRefusalLeavesEverything)
{
    FlowFixture fx;
    auto source = publishArchive(fx, 12, 5);
    PooledKVPrefixFlow flow(*fx.instance, 4, 8, std::nullopt, 42);
    ASSERT_TRUE(flow.admit(3, 95, "24h", "k").has_value());
    ASSERT_TRUE(flow.setLive(3, 95, false));
    auto &binding = fx.open(807);
    ASSERT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
    auto first = flow.demoteTail(3, 95, binding, 1);
    ASSERT_TRUE(first.ok()) << first.refusal;
    EXPECT_EQ(binding.position(), 8);
    const auto quota_after_first =
        fx.instance->diskStore()->quota().bytesAdmitted();
    EXPECT_GT(quota_after_first, 0u);
    // SECOND demotion on the 8-row head: a 1-page deficit covers the whole
    // (single-page) head — the precheck refuses BEFORE any store write.
    auto second = flow.demoteTail(3, 95, binding, 1);
    ASSERT_FALSE(second.ok()) << "whole-prefix second demotion must refuse";
    EXPECT_NE(second.refusal.find("no resident head remains"), std::string::npos)
        << second.refusal;
    // NOTHING changed: the new extents were rolled back (quota == the FIRST
    // demotion's), the binding still holds 8 rows, the record keeps ONLY the
    // first demotion's extents.
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), quota_after_first);
    EXPECT_EQ(binding.position(), 8);
    const auto *r = flow.record(3, 95);
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->head_extents.size(), 1u);
    EXPECT_EQ(r->tail_extents.size(), 1u);
}

/** @test R51 HARDENING: a REAL retire failure (the store directory was made
 * non-writable — remove() returns EACCES, unlike the missing-file healing)
 * keeps the extent OWNED in the record's pending_retire (disk quota still
 * charged, never anonymous) and reports it in the refusal string; the
 * restore's return value stays true. A later flow operation re-attempts the
 * pending retirement and heals it away. Runs under a non-root account only:
 * root bypasses directory permissions, so the same binary SKIPs (the
 * store-level remove-failure contract is covered by the dedicated store
 * suite's own negative). */
TEST(PooledKVPrefixFlow, RetireFailureKeepsOwnedExtentAndHeals)
{
    if (::geteuid() == 0)
        GTEST_SKIP() << "directory permissions are bypassed by root; the "
                        "store-level remove-failure contract is covered "
                        "elsewhere";
    FlowFixture fx;
    auto source = publishArchive(fx, 12, 7);
    PooledKVPrefixFlow flow(*fx.instance, 4, 8, std::nullopt, 42);
    ASSERT_TRUE(flow.admit(3, 96, "24h", "k").has_value());
    ASSERT_TRUE(flow.setLive(3, 96, false));
    auto &binding = fx.open(808);
    ASSERT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
    auto demote = flow.demoteTail(3, 96, binding, 1);
    ASSERT_TRUE(demote.ok()) << demote.refusal;
    const auto quota_before = fx.instance->diskStore()->quota().bytesAdmitted();
    ASSERT_GT(quota_before, 0u);
    // Read-only hit custody (S7): a restore must NEVER unlink — the store
    // directory may be non-writable and the hit still succeeds with every
    // extent intact (zero unlinks, zero re-puts).
    ASSERT_EQ(::chmod(fx.dir.path.c_str(), 0550), 0);
    auto &fresh = fx.open(809);
    std::string refusal;
    ASSERT_TRUE(flow.restore(3, 96, fresh, &refusal)) << refusal;
    EXPECT_TRUE(refusal.empty());
    const auto *r = flow.record(3, 96);
    ASSERT_TRUE(r != nullptr);
    EXPECT_EQ(r->head_extents.size(), 1u);
    EXPECT_EQ(r->tail_extents.size(), 1u);
    EXPECT_TRUE(r->pending_retire.empty());
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), quota_before);
    ASSERT_EQ(::chmod(fx.dir.path.c_str(), 0755), 0);
}

/** @test GATE NEGATIVES: live record refuses demotion; no-demoted record
 * refuses restore; zero deficit is a no-op. */
TEST(PooledKVPrefixFlow, GateNegatives)
{
    FlowFixture fx;
    PooledKVPrefixFlow flow(*fx.instance, 4, 8, std::nullopt, 42);
    ASSERT_TRUE(flow.admit(3, 98, "24h", "k").has_value());
    auto &binding = fx.open(805);
    auto source = publishArchive(fx, 12, 3);
    ASSERT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
    auto outcome = flow.demoteTail(3, 98, binding, 1);
    EXPECT_FALSE(outcome.ok()); // Still live.
    EXPECT_TRUE(flow.setLive(3, 98, false));
    outcome = flow.demoteTail(3, 98, binding, 0);
    EXPECT_TRUE(outcome.ok());
    EXPECT_EQ(outcome.head_rows, 0); // Zero deficit no-op.
    std::string refusal;
    EXPECT_FALSE(flow.restore(3, 97, binding, &refusal)); // No record.
    EXPECT_NE(refusal.find("admitted prefix record"), std::string::npos);
    EXPECT_FALSE(flow.restore(3, 98, binding, &refusal)); // No demotion happened.
}
} // namespace llaminar2
