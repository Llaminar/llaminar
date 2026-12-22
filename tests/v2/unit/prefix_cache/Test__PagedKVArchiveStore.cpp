/**
 * @file Test__PagedKVArchiveStore.cpp
 * @brief Durable finite-quota disk archive store contracts (plan P3 §11.3).
 */
#include "execution/prefix_cache/PagedKVArchiveStore.h"
#include "execution/prefix_cache/BlockHash.h"

#include "kernels/cpu/attention/CPUFP32PagedKVTable.h"
#include "kernels/cpu/attention/PagedKVArchive.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <chrono>
#include <optional>
#include <sys/wait.h>
#include <thread>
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
            ("llaminar_kv_store_" + std::to_string(stamp) + "_" +
             std::to_string(::getpid()))).string();
        std::filesystem::create_directories(path);
    }
    ~TempDir() { std::error_code ec; std::filesystem::remove_all(path, ec); }
};

struct ArchiveFixture
{
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::shared_ptr<PhysicalPagePool> pool;
    std::shared_ptr<CPUFP32PagedKVTable> table;
    ArchiveFixture()
    {
        const auto device = DeviceId::cpu();
        const PhysicalPagePoolGeometry pool_geometry{4,
            static_cast<std::size_t>(8) * 2 * 2 * 8 * sizeof(float), 2, 4};
        const CPUFP32PagedKVTableGeometry table_geometry{2, 4, 4, 8, 32};
        const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
            CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
        PhysicalMemoryPlanBuilder plan;
        plan.add({.world_rank=0, .device=device, .total_bytes=bytes,
            .admission_available_bytes=bytes},
            PhysicalMemoryOwner::KVCache, bytes);
        authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
        table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    }
};

PagedKVArchive makeArchive(ArchiveFixture &fx, int tokens = 4, int heads = 1, int dimension = 8)
{
    auto grant = fx.pool->tryAdmit(1);
    if (!grant) throw std::logic_error("Archive fixture grant refused");
    auto frame = grant->assignFrame();
    const auto width = static_cast<size_t>(heads) * static_cast<size_t>(dimension);
    std::vector<float> rows(static_cast<size_t>(tokens) * 2 * width);
    for (size_t i = 0; i < rows.size(); ++i)
        rows[i] = static_cast<float>(static_cast<int>(i % 17) - 8) * 0.25f;
    auto plan = grant->prepareFreshWrite(frame, rows.size() * sizeof(float));
    if (!plan) throw std::logic_error("Archive fixture write refused");
    plan->copyFrom(std::as_bytes(std::span(rows)));
    auto page = CPUFP32KVPage(plan->commit(), heads, dimension);
    auto update = fx.table->tryBeginUpdate();
    if (!update) throw std::logic_error("Archive fixture table refused");
    update->append(std::move(page));
    auto snapshot = update->commit();
    return PagedKVArchive::fromView(snapshot.view());
}

PagedKVTierLimits tierWithDisk(const std::string &dir, std::size_t cap)
{
    PagedKVTierLimits tiers;
    tiers.disk_cap_bytes = cap;
    tiers.disk_dir = dir;
    return tiers;
}
} // namespace

/** @test Round-trip: put verifies the exact admitted extent, get re-parses
 * the section with provenance AND digest verification; bytes are identical. */
TEST(PagedKVArchiveStore, PutGetRoundTripPreservesExactBytes)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    auto archive = makeArchive(fx, /*tokens=*/4, /*heads=*/1, /*dimension=*/8);

    std::string refusal;
    auto key = store.put(archive, /*generation=*/1, /*namespace_id=*/7, &refusal);
    ASSERT_TRUE(key.has_value()) << refusal;
    EXPECT_EQ(key->generation, 1u);
    EXPECT_EQ(key->namespace_id, 7u);
    EXPECT_GT(key->digest, 0u);
    EXPECT_GE(key->bytes, archive.serialize().size());
    EXPECT_TRUE(store.quota().contains({key->generation, key->namespace_id,
        key->digest, key->bytes}));

    auto loaded = store.get(*key, &refusal);
    ASSERT_TRUE(loaded.has_value()) << refusal;
    EXPECT_EQ(loaded->meta(), archive.meta());
    const auto a = archive.serialize();
    const auto b = loaded->serialize();
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size()), 0);
}

/** @test Retirement removes exactly the extent and releases its quota. */
TEST(PagedKVArchiveStore, RetireRemovesExtentAndReleasesQuota)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    auto archive = makeArchive(fx);
    auto key = store.put(archive, 1, 7);
    ASSERT_TRUE(key.has_value());
    const auto before = store.quota().bytesAdmitted();
    EXPECT_GT(before, 0u);
    EXPECT_TRUE(store.retire(*key));
    EXPECT_FALSE(store.quota().contains({key->generation, key->namespace_id,
        key->digest, key->bytes}));
    EXPECT_EQ(store.quota().bytesAdmitted(), 0u);
    // A second retire is a no-op refusal.
    EXPECT_FALSE(store.retire(*key));
    // A get on a retired extent refuses.
    std::string refusal;
    EXPECT_FALSE(store.get(*key, &refusal).has_value());
    EXPECT_FALSE(refusal.empty());
}

/** @test H2: an admitted-but-missing extent heals on retire — the quota is
 * released (the extent holds no storage, its charge must not stick until
 * restart) and a second retire no-ops. */
TEST(PagedKVArchiveStore, RetireHealsAdmittedButMissingExtent)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    auto archive = makeArchive(fx);
    auto key = store.put(archive, 1, 7);
    ASSERT_TRUE(key.has_value());
    EXPECT_GT(store.quota().bytesAdmitted(), 0u);
    // Simulate external loss of the extent file (crash prune, admin removal).
    std::error_code ec;
    const auto path = dir.path + "/" + prefixHashHex(key->digest) + ".7.1";
    ASSERT_TRUE(std::filesystem::remove(path, ec));
    EXPECT_TRUE(store.retire(*key));
    EXPECT_EQ(store.quota().bytesAdmitted(), 0u);
    EXPECT_FALSE(store.quota().contains({key->generation, key->namespace_id,
        key->digest, key->bytes}));
    EXPECT_FALSE(store.retire(*key)); // Already withdrawn.
}

/** @test A quota that cannot hold the rounded extent refuses BEFORE storage:
 * no file, no quota admission, precise diagnostic. */
TEST(PagedKVArchiveStore, QuotaFullRefusesBeforeAnyFile)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 512), 8);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    auto archive = makeArchive(fx);
    std::string refusal;
    auto key = store.put(archive, 1, 7, &refusal);
    EXPECT_FALSE(key.has_value());
    EXPECT_FALSE(refusal.empty());
    EXPECT_EQ(store.quota().bytesAdmitted(), 0u);
    // No file was created in the directory.
    std::error_code ec;
    EXPECT_EQ(std::filesystem::directory_iterator(dir.path, ec) ==
              std::filesystem::directory_iterator(), true);
    // A later larger quota admits the same section (no burned state).
    const auto route2 = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    PagedKVArchiveStore store2(route2);
    EXPECT_TRUE(store2.put(archive, 1, 7).has_value());
}

/** @test A corrupt/tampered extent refuses on read (digest bind + parse). */
TEST(PagedKVArchiveStore, CorruptAndTamperedExtentRefuse)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    auto archive = makeArchive(fx);
    auto key = store.put(archive, 1, 7);
    ASSERT_TRUE(key.has_value());
    // Flip one payload byte in place: the file still exists, the parse may
    // succeed geometrically but the digest bind must refuse.
    {
        const auto path = dir.path + "/" + prefixHashHex(key->digest) + ".7.1";
        std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
        ASSERT_TRUE(f.good());
        f.seekp(64); // payload region (after the fixed header).
        char b = 0;
        f.read(&b, 1);
        b = static_cast<char>(b ^ 0x5A);
        f.seekp(64);
        f.write(&b, 1);
        f.flush();
    }
    std::string refusal;
    EXPECT_FALSE(store.get(*key, &refusal).has_value());
    EXPECT_FALSE(refusal.empty());
    // Retirement still works for the admitted identity (the file exists).
    EXPECT_TRUE(store.retire(*key));
}

/** @test Namespace-safe cleanup (H1): removes ONLY the exact engine temp
 * shape whose owning pid is PROVABLY GONE; a live process's in-flight temp, a
 * named extent and a foreign file are never touched. */
TEST(PagedKVArchiveStore, CleanupIsNamespaceSafeAndOwnershipProof)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    auto archive = makeArchive(fx);
    auto key = store.put(archive, 1, 7);
    ASSERT_TRUE(key.has_value());
    // A genuinely dead owner: fork a child that exits immediately, then use
    // its pid (kill(pid,0) -> ESRCH afterwards — provably gone).
    const pid_t child = ::fork();
    ASSERT_GE(child, 0);
    if (child == 0) _exit(0);
    int status = 0;
    ASSERT_EQ(::waitpid(child, &status, 0), child);
    // Orphan engine temp of the DEAD child pid + live temp of THIS process
    // (an in-flight concurrent put of a live job) + a foreign file.
    {
        std::ofstream t(dir.path + "/.llaminar-kv-" + std::to_string(child) + "-1.tmp");
        t << "orphan";
    }
    {
        std::ofstream t(dir.path + "/.llaminar-kv-" + std::to_string(::getpid()) + "-999.tmp");
        t << "live in-flight";
    }
    {
        std::ofstream f(dir.path + "/foreign-file.txt");
        f << "keep me";
    }
    EXPECT_EQ(store.cleanOrphanedTemps(), 1u);
    // Dead-owner orphan removed; LIVE temp MUST remain (ownership proof);
    // foreign file MUST remain; named extent MUST remain and still read.
    EXPECT_FALSE(std::filesystem::exists(
        dir.path + "/.llaminar-kv-" + std::to_string(child) + "-1.tmp"));
    EXPECT_TRUE(std::filesystem::exists(
        dir.path + "/.llaminar-kv-" + std::to_string(::getpid()) + "-999.tmp"));
    EXPECT_TRUE(std::filesystem::exists(dir.path + "/foreign-file.txt"));
    std::string refusal;
    EXPECT_TRUE(store.get(*key, &refusal).has_value()) << refusal;
    EXPECT_EQ(store.cleanOrphanedTemps(), 0u);
}

/** @test H1: a live process's engine temp is NEVER removed by cleanup
 * (negative control: pid liveness beats name matching). */
TEST(PagedKVArchiveStore, LiveTempNegativeIsNeverCleaned)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    {
        std::ofstream t(dir.path + "/.llaminar-kv-" + std::to_string(::getpid()) + "-7.tmp");
        t << "in flight";
    }
    EXPECT_EQ(store.cleanOrphanedTemps(), 0u);
    EXPECT_TRUE(std::filesystem::exists(
        dir.path + "/.llaminar-kv-" + std::to_string(::getpid()) + "-7.tmp"));
}

/** @test H1: concurrent puts in one process use fresh exclusive temp names
 * (O_EXCL per-operation) and never corrupt each other. */
TEST(PagedKVArchiveStore, ConcurrentPutsUseFreshExclusiveTemps)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 32);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    // One shared immutable section is REPLACED per thread under its own
    // generation (distinct final paths; the caller's real replacement shape).
    auto archive = makeArchive(fx, 4);
    std::vector<std::optional<PagedKVArchiveExtentKey>> keys(8);
    std::vector<std::thread> threads;
    for (size_t i = 0; i < keys.size(); ++i)
        threads.emplace_back([&, i]() {
            keys[i] = store.put(archive, static_cast<std::uint64_t>(100 + i), 7);
        });
    for (auto &t : threads) t.join();
    for (size_t i = 0; i < keys.size(); ++i)
    {
        ASSERT_TRUE(keys[i].has_value()) << "put " << i << " failed";
        ASSERT_EQ(keys[i]->generation, static_cast<std::uint64_t>(100 + i));
        std::string refusal;
        auto loaded = store.get(*keys[i], &refusal);
        ASSERT_TRUE(loaded.has_value()) << refusal;
        const auto a = archive.serialize();
        const auto b = loaded->serialize();
        ASSERT_EQ(a.size(), b.size());
        EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size()), 0);
    }
    // No temp files remain after the concurrent puts.
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir.path, ec),
             end = std::filesystem::directory_iterator();
         !ec && it != end; it.increment(ec))
    {
        const auto name = it->path().filename().string();
        EXPECT_EQ(name.rfind(".llaminar-kv-", 0), std::string::npos) << name;
    }
}

/** @test R55 (finding 5): a NEW store over an EXISTING directory RECONCILES
 * — engine-shaped extent files are adopted into the ledger with the SAME
 * charging rule (extent bytes derived from the file length), so restart
 * never leaves cumulative physical usage unbounded; adopted extents remain
 * readable and later puts charge against the same finite quota. */
TEST(PagedKVArchiveStore, RestartReconcileAdoptsExistingExtents)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 64);
    ASSERT_TRUE(route.valid);
    ArchiveFixture fx;
    auto archive = makeArchive(fx, 4);
    std::string refusal;
    PagedKVArchiveExtentKey key;
    {
        PagedKVArchiveStore first(route);
        auto put = first.put(archive, 7, 7, &refusal);
        ASSERT_TRUE(put.has_value()) << refusal;
        key = *put;
        // "Crash": the first store's destructor drops its ledger WITHOUT
        // retiring the extents (no retireAll); the files remain.
    }
    PagedKVArchiveStore second(route); // Reconcile: adopt the existing file.
    EXPECT_EQ(second.quota().bytesAdmitted(), key.bytes);
    EXPECT_EQ(second.quota().count(), 1u);
    auto loaded = second.get(key);
    ASSERT_TRUE(loaded.has_value());
    const auto a = archive.serialize();
    const auto b = loaded->serialize();
    ASSERT_EQ(a.size(), b.size());
    EXPECT_EQ(std::memcmp(a.data(), b.data(), a.size()), 0);
    // Later puts charge against the same adhered quota.
    auto again = second.put(archive, 9, 9, &refusal);
    ASSERT_TRUE(again.has_value()) << refusal;
    EXPECT_GT(second.quota().bytesAdmitted(), key.bytes);
}

/** @test A lowered budget keeps the newest whole prefixes and removes the
 * rest; a foreign file is never touched. */
TEST(PagedKVArchiveStore, RestartWithSmallerQuotaKeepsTheNewestPrefixes)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 64);
    ASSERT_TRUE(route.valid);
    ArchiveFixture fx;
    auto archive = makeArchive(fx, 4);
    std::string refusal;
    std::optional<PagedKVArchiveExtentKey> older, newer;
    {
        PagedKVArchiveStore first(route);
        older = first.put(archive, 7, 7, &refusal);
        newer = first.put(archive, 8, 7, &refusal);
        ASSERT_TRUE(older && newer) << refusal;
        for (const auto &entry : std::filesystem::directory_iterator(dir.path))
            if (entry.path().filename().string().find(".7.7") != std::string::npos)
                std::filesystem::last_write_time(entry.path(),
                    std::filesystem::last_write_time(entry.path()) - std::chrono::hours(1));
    }
    std::ofstream(dir.path + "/notes.txt") << "not ours";
    PagedKVTierLimits small = tierWithDisk(dir.path, newer->bytes);
    const auto small_route = validatePagedKVDiskRoute(small, 64);
    ASSERT_TRUE(small_route.valid);
    PagedKVArchiveStore second(small_route);
    EXPECT_FALSE(second.get(*older));
    EXPECT_TRUE(second.get(*newer));
    EXPECT_EQ(second.quota().bytesAdmitted(), newer->bytes);
    EXPECT_TRUE(std::filesystem::exists(dir.path + "/notes.txt"));
}

/** @test Construction refuses a wrong directory (engine-only namespace). */
TEST(PagedKVArchiveStore, WrongDirectoryRefusesConstruction)
{
    TempDir dir;
    // The route directory names a plain FILE, not a directory.
    const auto bad = dir.path + "/not-a-dir";
    {
        std::ofstream f(bad);
        f << "x";
    }
    const auto route = validatePagedKVDiskRoute(tierWithDisk(bad, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    EXPECT_THROW(PagedKVArchiveStore{route}, std::invalid_argument);
    // A missing per-instance directory (and its missing parents) is created
    // on demand: the shared prefix directory may not exist yet.
    const auto fresh = dir.path + "/parent/pooled-kv.instance";
    const auto route2 = validatePagedKVDiskRoute(tierWithDisk(fresh, 1 << 20), 8);
    ASSERT_TRUE(route2.valid);
    PagedKVArchiveStore created{route2};
    EXPECT_TRUE(std::filesystem::is_directory(fresh));
}

/** @test Teardown retires typed extents exactly: retireAll rebuilds the full
 * layer/part identity, so every typed file is unlinked (never an ENOENT near
 * miss that would retire the ledger entry while the file stays). */
TEST(PagedKVArchiveStore, RetireAllUnlinksTypedExtents)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    const auto archive = makeArchive(fx);
    std::string refusal;
    const auto head = store.put(archive, 1, 7, &refusal, /*layer=*/3, /*part=*/0);
    const auto tail = store.put(archive, 1, 7, &refusal, /*layer=*/3, /*part=*/1);
    ASSERT_TRUE(head) << refusal;
    ASSERT_TRUE(tail) << refusal;
    std::size_t files = 0;
    for (const auto &entry : std::filesystem::directory_iterator(dir.path))
        files += entry.is_regular_file() ? 1u : 0u;
    ASSERT_EQ(files, 2u);
    EXPECT_EQ(store.retireAll(), 2u);
    EXPECT_EQ(store.quota().count(), 0u);
    EXPECT_TRUE(std::filesystem::is_empty(dir.path))
        << "every typed extent file is removed with its ledger entry";
}

/** @test Restart reconcile adopts typed extent names: they are charged against
 * the quota (never treated as foreign and left outside it) and retired at the
 * next teardown. */
TEST(PagedKVArchiveStore, RestartReconcileAdoptsTypedExtents)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    ArchiveFixture fx;
    const auto archive = makeArchive(fx);
    std::string refusal;
    PagedKVArchiveExtentKey key;
    {
        PagedKVArchiveStore first(route);
        const auto put = first.put(archive, 5, 9, &refusal, /*layer=*/3, /*part=*/1);
        ASSERT_TRUE(put) << refusal;
        key = *put;
        // "Crash": the ledger drops without retireAll; the typed file stays.
    }
    PagedKVArchiveStore second(route);
    EXPECT_EQ(second.quota().count(), 1u);
    EXPECT_EQ(second.quota().bytesAdmitted(), key.bytes);
    const auto loaded = second.get(key);
    ASSERT_TRUE(loaded.has_value()) << "the adopted typed identity is the exact key";
    EXPECT_EQ(second.retireAll(), 1u);
    EXPECT_TRUE(std::filesystem::is_empty(dir.path));
}

/** @test Pending/old replacement extents: two generations coexist under the
 * quota until the old one is explicitly retired (never overwritten). */
TEST(PagedKVArchiveStore, ReplacementGenerationsCoexistUntilRetired)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    auto first = makeArchive(fx, 4);
    auto second = makeArchive(fx, 3);
    auto k1 = store.put(first, 1, 7);
    ASSERT_TRUE(k1.has_value());
    auto k2 = store.put(second, 2, 7);
    ASSERT_TRUE(k2.has_value());
    EXPECT_NE(k1->digest, k2->digest);
    // Both are admitted (old + new), never an in-place overwrite.
    EXPECT_TRUE(store.quota().contains({k1->generation, k1->namespace_id,
        k1->digest, k1->bytes}));
    EXPECT_TRUE(store.quota().contains({k2->generation, k2->namespace_id,
        k2->digest, k2->bytes}));
    // Both readable; then retire the old generation: only it is gone.
    std::string refusal;
    EXPECT_TRUE(store.get(*k1, &refusal).has_value()) << refusal;
    EXPECT_TRUE(store.get(*k2, &refusal).has_value()) << refusal;
    EXPECT_TRUE(store.retire(*k1));
    EXPECT_FALSE(store.quota().contains({k1->generation, k1->namespace_id,
        k1->digest, k1->bytes}));
    EXPECT_TRUE(store.get(*k2, &refusal).has_value()) << refusal;
}

/** @test Teardown retires each owned extent once and keeps only a failed unlink charged. */
TEST(PagedKVArchiveStore, RetireAllVisitsEveryExtentAcrossLedgerCompaction)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    const auto archive = makeArchive(fx);
    const auto first = store.put(archive, 1, 7);
    const auto middle = store.put(archive, 2, 7);
    const auto last = store.put(archive, 3, 7);
    ASSERT_TRUE(first);
    ASSERT_TRUE(middle);
    ASSERT_TRUE(last);
    const auto path = [&](const PagedKVArchiveExtentKey &key) {
        return dir.path + "/" + prefixHashHex(key.digest) + ".7." + std::to_string(key.generation);
    };
    // A directory at the middle identity is not an extent this store can
    // remove. The unrelated successful entries must still retire exactly once.
    ASSERT_TRUE(std::filesystem::remove(path(*middle)));
    ASSERT_TRUE(std::filesystem::create_directory(path(*middle)));
    EXPECT_EQ(store.retireAll(), 2u);
    EXPECT_FALSE(std::filesystem::exists(path(*first)));
    EXPECT_FALSE(std::filesystem::exists(path(*last)));
    EXPECT_TRUE(std::filesystem::is_directory(path(*middle)));
    EXPECT_EQ(store.quota().count(), 1u);
    EXPECT_EQ(store.quota().bytesAdmitted(), middle->bytes);
    EXPECT_FALSE(store.retire(*first));
    EXPECT_FALSE(store.retire(*last));

    ASSERT_TRUE(std::filesystem::remove(path(*middle)));
    EXPECT_EQ(store.retireAll(), 1u);
    EXPECT_EQ(store.quota().bytesAdmitted(), 0u);
    EXPECT_EQ(store.retireAll(), 0u);
}

/** @test Disabled tier: an off route admits nothing and refuses clearly. */
TEST(PagedKVArchiveStore, DisabledRouteNeverAdmits)
{
    TempDir dir;
    PagedKVTierLimits tiers;
    const auto route = validatePagedKVDiskRoute(tiers, 0);
    ASSERT_TRUE(route.valid);
    PagedKVArchiveStore store(route);
    ArchiveFixture fx;
    auto archive = makeArchive(fx);
    EXPECT_FALSE(store.put(archive, 1, 7).has_value());
    EXPECT_EQ(store.quota().bytesAdmitted(), 0u);
    EXPECT_EQ(store.quota().capacity(), 1u); // Reserved off-record (representable).
}

/** @test Every stored extent is one typed section: its file name carries the
 * section kind and page role with the layer and part, and its header names
 * the same extent. A file whose header names another layer than its
 * identity refuses on read instead of restoring the wrong layer. */
TEST(PagedKVArchiveStore, ExtentsAreTypedSectionsAndHeadersMustNameTheExtent)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    ArchiveFixture fx;
    const auto archive = makeArchive(fx);
    std::string refusal;
    PagedKVArchiveExtentKey key;
    std::filesystem::path written;
    {
        PagedKVArchiveStore store(route);
        const auto put = store.put(archive, 2, 9, &refusal, /*layer=*/3, /*part=*/0);
        ASSERT_TRUE(put) << refusal;
        key = *put;
        EXPECT_EQ(key.kind, PagedKVSectionKind::AttentionPages);
        EXPECT_EQ(key.role, PagedKVPageRole::Main);
        for (const auto &entry : std::filesystem::directory_iterator(dir.path))
            written = entry.path();
        EXPECT_NE(written.filename().string().find(".k1.r0.l3.p0"), std::string::npos) << written;
        // The file is the section envelope around the archive.
        std::ifstream in(written, std::ios::binary);
        std::vector<char> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto section = PagedKVSection::parse(std::as_bytes(std::span(raw.data(), raw.size())));
        EXPECT_EQ(section.header().layer, 3);
        EXPECT_EQ(section.header().kind, PagedKVSectionKind::AttentionPages);
        EXPECT_EQ(section.attentionArchive().meta(), archive.meta());
    }
    // Rename the file so its identity says layer 4 while its header says 3.
    auto renamed = written.string();
    renamed.replace(renamed.find(".l3."), 4, ".l4.");
    std::filesystem::rename(written, renamed);
    PagedKVArchiveStore restarted(route);
    auto moved = key;
    moved.layer = 4;
    EXPECT_FALSE(restarted.get(moved, &refusal).has_value());
    EXPECT_NE(refusal.find("another kind, role or layer"), std::string::npos) << refusal;
    EXPECT_EQ(restarted.retireAll(), 1u);
}

/** @test A directory written before sections carried a kind and role in their
 * names (`.l<layer>.p<part>`) still reconciles, as attention sections of the
 * main role, so restart accounting never leaves such files outside the
 * quota. */
TEST(PagedKVArchiveStore, OlderTypedNamesReconcileAsMainAttention)
{
    TempDir dir;
    const auto route = validatePagedKVDiskRoute(tierWithDisk(dir.path, 1 << 20), 8);
    ASSERT_TRUE(route.valid);
    {
        std::ofstream(std::filesystem::path(dir.path) / "00000000000000ab.9.2.l3.p1") << "older extent";
    }
    PagedKVArchiveStore store(route);
    EXPECT_EQ(store.quota().count(), 1u);
    EXPECT_EQ(store.retireAll(), 1u);
    EXPECT_TRUE(std::filesystem::is_empty(dir.path)) << "retired under the attention/main identity it was adopted as";
}
} // namespace llaminar2
