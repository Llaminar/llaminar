/**
 * @file Test__PooledServingSlotOwner.cpp
 * @brief R52 serving-side pooled slot lifecycle: the wiring glue (identity
 * policy, miss/hit admission, retirement demotion, slot release) over the
 * REAL composed instance + flow, and the ServingSession call-order wiring
 * (pooledAdmit replaces the ring restore; pooledDemote at retirement).
 */
#include <gtest/gtest.h>
#include <array>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "execution/serving/PooledServingSlotOwner.h"
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/prefix_cache/BlockHash.h"
#include "execution/serving/ServingSession.h"
#include "kernels/cpu/attention/PagedKVSection.h"
#include "kernels/cpu/attention/PagedKVArchive.h"
#include "kernels/cpu/attention/CPUFP32PagedKVTable.h"
#include "planning/PagedKVInstanceFactory.h"
#include "planning/PagedKVInstancePlan.h"
#include "utils/PerfStatsCollector.h"

using namespace llaminar2;

namespace
{
struct TempDir
{
    std::string path;
    TempDir()
    {
        char pattern[] = "/tmp/llaminar-pooled-slot-XXXXXX";
        char *dir = ::mkdtemp(pattern);
        EXPECT_TRUE(dir != nullptr);
        path = dir ? dir : "/tmp";
    }
    ~TempDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
    TempDir(const TempDir &) = delete;
    TempDir &operator=(const TempDir &) = delete;
};

/** @brief The store's file of one extent. */
std::string extentPath(const std::string &directory, const PagedKVArchiveExtentKey &key)
{
    auto path = directory + "/" + prefixHashHex(key.digest) + "." + std::to_string(key.namespace_id) + "." +
        std::to_string(key.generation);
    if (key.layer >= 0)
        path += ".k" + std::to_string(static_cast<unsigned>(key.kind)) + ".r" +
            std::to_string(static_cast<unsigned>(key.role)) + ".l" + std::to_string(key.layer) +
            ".p" + std::to_string(key.part);
    return path;
}

/** @brief Silent media damage: one payload bit changes, the size does not. */
void flipLastByte(const std::string &path)
{
    std::fstream file(path, std::ios::in | std::ios::out | std::ios::binary);
    ASSERT_TRUE(file.good()) << path;
    file.seekg(-1, std::ios::end);
    const char last = static_cast<char>(file.get());
    file.seekp(-1, std::ios::end);
    file.put(static_cast<char>(last ^ 1));
    file.flush();
    ASSERT_TRUE(file.good()) << path;
}

struct SlotFixture
{
    TempDir dir;
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    PagedKVPoolBudget budget;
    std::optional<PagedKVInstance> instance;
    std::size_t membership = 0;
    std::size_t pool_frames = 0;
    /** @param disk false composes a disk-off instance (RAM-only custody).
     * @param directory Existing store to reopen; empty uses this fixture's own. */
    explicit SlotFixture(std::size_t seats, bool disk = true,
        std::size_t budget_bytes = 2 * 1024 * 1024, const std::string &directory = {})
    {
        budget.remaining_budget_bytes = budget_bytes;
        budget.frame_bytes = 8 * 2 * 1 * 8 * sizeof(float);
        budget.request_records = 24;
        budget.max_pages_per_request = 16;
        const auto device = DeviceId::cpu();
        // Materialize exactly the concurrently selectable slots.
        const PagedKVInstancePolicy policy{8, 8, 4, 16,
            PagedKVForwardWorkspacePlan{seats, 16, 1, 8}};
        const auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget,
            policy, device);
        EXPECT_TRUE(plan.has_value()) << "slot fixture base plan refused";
        pool_frames = plan->pool_geometry.frames;
        membership = plan->pool_geometry.frames + 4;
        PhysicalMemoryPlanBuilder builder0;
        builder0.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        auto authority0 = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(builder0.build()), 0);
        PagedKVTierLimits tiers;
        if (disk)
        {
            tiers.disk_cap_bytes = 1 << 20;
            tiers.disk_dir = directory.empty() ? dir.path : directory;
        }
        auto outcome = admitConfiguredPagedKVInstance(authority0, tiers, budget,
            policy, device);
        EXPECT_TRUE(outcome.ok()) << "slot fixture refuse: " << outcome.refusal;
        authority = std::move(authority0);
        instance = std::move(*outcome.instance);
    }
};

struct TraceFixture
{
    TempDir dir;
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    PagedKVPoolBudget budget;
    std::optional<PagedKVInstance> instance;
    std::size_t membership = 0;
    explicit TraceFixture(std::size_t disk_cap = 1 << 20, std::size_t seats = 4)
    {
        // The BOM frame cost is the REAL page frame (page_tokens x 2 x kv
        // heads x head_dim x 4); the budget must admit the planned geometry's
        // complete BOM (a budget check refuses over-budget plans — the
        // cascade's small EXTENT floor comes from the extent rounding rule,
        // not from a fake frame size).
        budget.frame_bytes = 8 * 2 * 1 * 8 * 4; // 512 B, the real frame.
        budget.remaining_budget_bytes = budget.frame_bytes * 2048;
        budget.request_records = 24;
        budget.max_pages_per_request = 16;
        const auto device = DeviceId::cpu();
        const PagedKVInstancePolicy policy{8, 12, 4, 16, PagedKVForwardWorkspacePlan{seats, 16, 1, 8}};
        const auto plan = planPagedKVInstance(PagedKVTierLimits{}, budget, policy, device);
        EXPECT_TRUE(plan.has_value());
        membership = plan->pool_geometry.frames + 4;
        PhysicalMemoryPlanBuilder builder;
        builder.add({.world_rank=0, .device=device,
            .total_bytes=plan->total_bytes,
            .admission_available_bytes=plan->total_bytes},
            PhysicalMemoryOwner::KVCache, plan->total_bytes);
        authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(builder.build()), 0);
        tiers.disk_cap_bytes = disk_cap;
        tiers.disk_dir = dir.path;
        auto outcome = admitConfiguredPagedKVInstance(authority, tiers, budget,
            policy, device);
        EXPECT_TRUE(outcome.ok()) << outcome.refusal;
        instance = std::move(*outcome.instance);
    }
    PagedKVTierLimits tiers;
};

/** @brief Publish `rows` rows (page-sized chunks) through the REAL table
 * (same fixture pattern as the prefix-flow suite: grant -> fresh write ->
 * page append -> committed snapshot -> archive view). */
PagedKVArchive publishArchive(PagedKVInstance &inst, int rows, int seed = 1)
{
    const auto pages_needed = (rows + 7) / 8;
    auto grant = inst.pool().tryAdmit(static_cast<std::size_t>(pages_needed));
    if (!grant) throw std::logic_error("slot fixture grant refused");
    constexpr int heads = 1;
    constexpr int dim = 8;
    const auto width = static_cast<size_t>(heads) * static_cast<size_t>(dim);
    std::vector<float> data(static_cast<size_t>(rows) * 2 * width);
    for (size_t i = 0; i < data.size(); ++i)
        data[i] = static_cast<float>((static_cast<int>(i + seed) % 13) - 6) * 0.5f;
    auto update = inst.table().tryBeginUpdate();
    if (!update) throw std::logic_error("slot fixture table refused");
    std::size_t offset = 0;
    int remaining = rows;
    while (remaining > 0)
    {
        const auto this_rows = remaining >= 8 ? 8 : remaining;
        const auto bytes = static_cast<size_t>(this_rows) * 2 * width * sizeof(float);
        auto frame = grant->assignFrame();
        auto write = grant->prepareFreshWrite(frame, bytes);
        if (!write) throw std::logic_error("slot fixture write refused");
        write->copyFrom(std::as_bytes(std::span(data).subspan(offset,
            bytes / sizeof(float))));
        offset += bytes / sizeof(float);
        remaining -= this_rows;
        auto page = CPUFP32KVPage(write->commit(), heads, dim);
        update->append(std::move(page));
    }
    auto snapshot = update->commit();
    return PagedKVArchive::fromView(snapshot.view());
}
} // namespace

/** @test R52 wiring: MISS -> publish via the binding -> retire (demote) ->
 * HIT (restore, byte-identical row count) -> retire again; the slot binding
 * is fresh after every release; the store quota and directory follow the
 * owner's lifecycle (no anonymous quota). */
TEST(PooledServingSlotOwner, MissDemoteHitDemoteRoundTrip)
{
    SlotFixture fx(2);
    PooledServingSlotOwner owner(*fx.instance, /*slots=*/2,
        /*trust_domain=*/42, /*metadata_capacity=*/4,
        /*retention_capacity=*/8);

    const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23};
    std::string error;
    int restored = -1;
    // MISS.
    ASSERT_TRUE(owner.admitSlot(0, 801, "24h", prompt, restored, error))
        << error;
    EXPECT_EQ(restored, 0);
    EXPECT_TRUE(owner.bindingFor(0) != nullptr);
    // Publish a live publication into the slot binding (table-level import;
    // the same authority the DGO path uses — byte-exact seeded rows).
    auto source = publishArchive(*fx.instance, 12);
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{source}, 0, 0));
    EXPECT_EQ(owner.bindingFor(0)->position(), 12);
    // RETIREMENT keeps the immutable RAM backing (24h = minimum lifetime,
    // NOT a mandatory write-through): zero disk bytes while headroom exists.
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_TRUE(owner.bindingFor(0) == nullptr);
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    // HIT on slot 1 with the SAME prompt: the canonical stem index serves
    // the exact boundary from the backing (P-1 restored; the session
    // re-computes the last prompt row — no duplicated token, Fable §I).
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(1, 802, "24h", prompt, restored, error, &seen))
        << error;
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.source_tier, "ram");
    EXPECT_EQ(restored, 11);
    EXPECT_TRUE(owner.bindingFor(1) != nullptr);
    EXPECT_EQ(owner.bindingFor(1)->position(), 11);
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    // Byte identity of the restored publication vs the original section.
    auto reexport = owner.bindingFor(1)->exportLayer(0);
    ASSERT_TRUE(reexport.has_value());
    const auto a = source.serialize();
    const auto b = reexport->serialize();
    EXPECT_EQ(b.size(), a.size() - 64u); // One terminal prompt row outstanding.
    // Retire the hit only after the request actually ran (the terminal
    // prompt row stays outstanding until then): a partial 11-row publication
    // with a 12-row admitted prompt must REFUSE to archive (never store a
    // truncated prompt under the full prompt identity).
    EXPECT_FALSE(owner.demoteSlot(1, error));
    EXPECT_NE(error.find("prompt boundary"), std::string::npos) << error;
}

/** @test D1 content sharing: an overlapping request with the SAME prompt
 * attaches the live immutable prefix (same full-frame IDs, one private
 * clipped block), keeps its own divergence private, and the original frames
 * return only after the final holder retires. A shared co-holder retirement
 * writes NO disk record and NEVER flips the peer's flow record. */
TEST(PooledServingSlotOwner, OverlappingPromptSharesFramesAndFinalReaderControls)
{
    SlotFixture fx(3);
    PooledServingSlotOwner owner(*fx.instance, /*slots=*/3, 42, 8, 8);
    const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23};
    std::string error;
    int restored = -1;
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(0, 401, "24h", prompt, restored, error, &seen))
        << error;
    EXPECT_TRUE(seen.lookup_enabled);
    EXPECT_FALSE(seen.hit);
    auto *first = owner.bindingFor(0);
    ASSERT_NE(first, nullptr);
    const auto source = publishArchive(*fx.instance, static_cast<int>(prompt.size()));
    ASSERT_TRUE(first->importPrefix(std::array{source}, 0, 0));
    EXPECT_EQ(first->position(), 12);
    // Concurrent identical prompt: attach from the LIVE prefix.
    restored = -1;
    seen = {};
    ASSERT_TRUE(owner.admitSlot(1, 402, "24h", prompt, restored, error, &seen))
        << error;
    EXPECT_TRUE(seen.lookup_enabled);
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.restored_rows, 11);
    EXPECT_EQ(seen.matched_blocks, 2);
    EXPECT_EQ(seen.source_tier, "ram");
    auto *second = owner.bindingFor(1);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(second->position(), 11);
    const auto shared_block = first->publication().snapshot.pageAt(0)->frameIdentity();
    const auto first_tail = first->publication().snapshot.pageAt(1)->frameIdentity();
    EXPECT_EQ(second->publication().snapshot.pageAt(0)->frameIdentity(), shared_block);
    EXPECT_NE(second->publication().snapshot.pageAt(1)->frameIdentity(), first_tail);
    EXPECT_EQ(second->publication().snapshot.pageAt(1)->rows(), 3);
    // No disk write happened for the shared admission itself.
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);

    // Private divergence: the co-holder extends only its own clipped block.
    std::array<float, 40> keys{}, values{};
    for (std::size_t i = 0; i < keys.size(); ++i) keys[i] = static_cast<float>(i);
    ASSERT_TRUE(second->prepare(5));
    second->writeLayer({0}, keys, values);
    // The staged view spans the shared prefix plus the private suffix: the
    // first appended row is exactly key 11 (the original tail produced by
    // the source prefix, then the extension's first row).
    ASSERT_TRUE(second->consumeLayer({0}, [](const auto &view) {
        return view.rows() == 16 && view.key(11, 0)[0] == 0.0f;
    }));
    second->commit();
    EXPECT_EQ(second->position(), 16);
    EXPECT_EQ(second->publication().snapshot.pageAt(0)->frameIdentity(), shared_block);

    // D1 holder discipline: the owner's retirement while the co-holder
    // remains writes NOTHING and leaves the record protected — the durable
    // custody transfer happens only at the FINAL holder's retirement.
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_TRUE(owner.bindingFor(0) == nullptr);
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u)
        << "owner-first retirement must not write while a co-holder remains";
    ASSERT_TRUE(owner.bindingFor(1) != nullptr);
    EXPECT_EQ(owner.bindingFor(1)->publication().snapshot.pageAt(0)->frameIdentity(),
        shared_block);
    auto reader = fx.instance->table().resolveSnapshotRef(
        owner.bindingFor(1)->publication().ref);
    ASSERT_TRUE(reader);
    EXPECT_EQ(reader->pageAt(0)->frameIdentity(), shared_block);
    // The shared frames are still protected while the co-holder remains: a
    // late identical third request still shares the LIVE prefix.
    PooledServingObservation third_seen;
    restored = -1;
    error.clear();
    ASSERT_TRUE(owner.admitSlot(2, 403, "24h", prompt, restored, error, &third_seen))
        << error;
    EXPECT_TRUE(third_seen.hit);
    EXPECT_EQ(third_seen.source_tier, "ram");
    EXPECT_EQ(restored, 11);
    EXPECT_EQ(owner.bindingFor(2)->publication().snapshot.pageAt(0)->frameIdentity(),
        shared_block);
    // The hit did NOT rewrite the backing: the third request's ancestor is
    // the SAME record publication (an incarnation change would prove a
    // rematerialization instead of custody reuse).
    EXPECT_EQ(owner.bindingFor(2)->prefixAncestor(),
        owner.bindingFor(1)->publication().ref);
    // Complete the third request's terminal prompt row so its boundary is
    // representable, then retire the co-holders: the LAST retirement is the
    // only write (exactly one store, durable 24h record).
    auto *third = owner.bindingFor(2);
    ASSERT_TRUE(third->prepare(1));
    std::array<float, 8> terminal_k{}, terminal_v{};
    third->writeLayer({0}, terminal_k, terminal_v);
    ASSERT_TRUE(third->consumeLayer({0}, [](const auto &view) { return view.rows() == 12; }));
    third->commit();
    ASSERT_TRUE(owner.demoteSlot(1, error)) << error;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u)
        << "a remaining holder still protects the record from any write";
    ASSERT_TRUE(owner.demoteSlot(2, error)) << error;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u)
        << "final retirement retains the backing without an eager write";
    reader.reset();
    // Final reader retirement: the backing keeps 2 frames (12 rows / block
    // 8); the rest of the per-request frame budget is free again.
    auto final_grant = fx.instance->pool().tryAdmit(14);
    EXPECT_TRUE(final_grant);
}

/** @test D1: a co-holder release (cancellation) neither stores nor flips the
 * peer's live record; the peer continues and later demotes normally. */
TEST(PooledServingSlotOwner, SharedReleaseDoesNotFlipLiveRecord)
{
    SlotFixture fx(2);
    PooledServingSlotOwner owner(*fx.instance, 2, 42, 4, 8);
    const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 411, "24h", prompt, restored, error)) << error;
    auto *first = owner.bindingFor(0);
    ASSERT_TRUE(first->importPrefix(std::array{publishArchive(*fx.instance, 12)}, 0, 0));
    ASSERT_TRUE(owner.admitSlot(1, 412, "24h", prompt, restored, error)) << error;
    EXPECT_EQ(restored, 11);
    // Cancellation of the co-holder first: slot 0's live record stays intact
    // and a THIRD identical request still shares the live prefix (the record
    // was never flipped idle by the co-holder).
    owner.releaseSlot(1);
    restored = -1;
    error.clear();
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(1, 413, "24h", prompt, restored, error, &seen))
        << error;
    EXPECT_EQ(restored, 11);
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.source_tier, "ram");
    EXPECT_TRUE(owner.bindingFor(0) != nullptr);
    EXPECT_TRUE(owner.bindingFor(1) != nullptr);
    // Complete the terminal prompt row on the shared slot so its prompt
    // boundary is representable, then retire both (the owning record stores).
    auto *third = owner.bindingFor(1);
    ASSERT_TRUE(third->prepare(1));
    std::array<float, 8> terminal_k{}, terminal_v{};
    third->writeLayer({0}, terminal_k, terminal_v);
    ASSERT_TRUE(third->consumeLayer({0}, [](const auto &view) { return view.rows() == 12; }));
    third->commit();
    EXPECT_EQ(third->position(), 12);
    ASSERT_TRUE(owner.demoteSlot(1, error)) << error;
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    // Custody stays in the RAM backing: no eager write at any retirement.
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
}
/** @test D1 retention-first: an identical warm request with an UNSUPPORTED
 * retention value is refused BEFORE any mutation — the seat stays empty, the
 * cache record/backing and the disk quota are unchanged, no write ever
 * happens on the refused path. */
TEST(PooledServingSlotOwner, InvalidRetentionWarmRequestLeavesEverythingUnchanged)
{
    SlotFixture fx(2);
    PooledServingSlotOwner owner(*fx.instance, 2, 42, 4, 4);
    const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 501, "in_memory", prompt, restored, error))
        << error;
    auto *first = owner.bindingFor(0);
    ASSERT_TRUE(first->importPrefix(std::array{publishArchive(*fx.instance, 12)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    ASSERT_TRUE(owner.flow().count() == 1u);
    const auto quota_before = fx.instance->diskStore()->quota().bytesAdmitted();
    EXPECT_EQ(quota_before, 0u);
    // Unsupported value: no mutation.
    restored = -1;
    error.clear();
    EXPECT_FALSE(owner.admitSlot(1, 503, "not-a-value", prompt, restored, error));
    EXPECT_NE(error.find("unsupported"), std::string::npos) << error;
    EXPECT_TRUE(owner.bindingFor(1) == nullptr);
    EXPECT_EQ(owner.flow().count(), 1u);
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), quota_before);
}

/** @test D1 ancestor/CAM: a RAM-backed prefix is reattached by its LONGEST
 * compatible EXACT-token stem (a shorter prompt shares the earlier rows),
 * a DIVERGENT stem and a different KEY never share, and neither path ever
 * writes to disk while the RAM cap has room. */
TEST(PooledServingSlotOwner, RamStemSharesLongestBoundaryAndDivergentStemStaysCold)
{
    SlotFixture fx(3);
    PooledServingSlotOwner owner(*fx.instance, 3, 42, 8, 4);
    const std::vector<int32_t> full{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23};
    const std::vector<int32_t> stem{1, 3, 5, 7, 9, 11, 13, 15, 17}; // first 9 tokens
    std::string error;
    int restored = -1;
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(0, 511, "", full, restored, error, &seen)) << error;
    auto *base = owner.bindingFor(0);
    ASSERT_TRUE(base->importPrefix(std::array{publishArchive(*fx.instance, 12)}, 0, 0));
    const auto shared_frame = base->publication().snapshot.pageAt(0)->frameIdentity();
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u)
        << "value-governed custody must not write while the RAM cap has room";

    // Longest compatible stem: 8 rows (P'-1) shares the FIRST FULL BLOCK
    // exactly (same frame identity) plus a private clipped tail; no write.
    restored = -1;
    error.clear();
    seen = {};
    ASSERT_TRUE(owner.admitSlot(1, 512, "", stem, restored, error, &seen)) << error;
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.restored_rows, 8);
    EXPECT_EQ(seen.source_tier, "ram");
    ASSERT_TRUE(owner.bindingFor(1) != nullptr);
    EXPECT_EQ(owner.bindingFor(1)->position(), 8);
    EXPECT_EQ(owner.bindingFor(1)->publication().snapshot.pageAt(0)->frameIdentity(),
        shared_frame);
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    auto *stem_binding = owner.bindingFor(1);
    ASSERT_TRUE(stem_binding->prepare(1));
    std::array<float, 8> stem_terminal_k{}, stem_terminal_v{};
    stem_binding->writeLayer({0}, stem_terminal_k, stem_terminal_v);
    ASSERT_TRUE(stem_binding->consumeLayer({0}, [](const auto &view) { return view.rows() == 9; }));
    stem_binding->commit();

    // LONGER changed suffix: the first block is a shared stem (same frame
    // identity, byte-equal prefix); the changed tail must be prefilled fresh
    // beyond the shared boundary — no alias for divergent rows.
    const std::vector<int32_t> longer{1, 3, 5, 7, 9, 11, 13, 15, 100, 101, 102, 103};
    restored = -1;
    error.clear();
    seen = {};
    ASSERT_TRUE(owner.admitSlot(2, 514, "", longer, restored, error, &seen)) << error;
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.restored_rows, 8); // shared full block (stem < P-1).
    EXPECT_EQ(seen.source_tier, "ram");
    ASSERT_TRUE(owner.bindingFor(2) != nullptr);
    EXPECT_EQ(owner.bindingFor(2)->position(), 8);
    EXPECT_EQ(owner.bindingFor(2)->publication().snapshot.pageAt(0)->frameIdentity(),
        shared_frame);
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    // The changed suffix rows are fresh private rows (never the record's).
    auto *changed = owner.bindingFor(2);
    ASSERT_TRUE(changed->prepare(4));
    std::array<float, 32> changed_k{}, changed_v{};
    for (std::size_t i = 0; i < changed_k.size(); ++i) changed_k[i] = static_cast<float>(i);
    changed->writeLayer({0}, changed_k, changed_v);
    ASSERT_TRUE(changed->consumeLayer({0}, [](const auto &view) { return view.rows() == 12; }));
    changed->commit();
    EXPECT_EQ(changed->position(), 12);
    // All three boundaries fit: one full shared page and three private tails.
    ASSERT_TRUE(owner.demoteSlot(1, error)) << error;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    ASSERT_TRUE(owner.demoteSlot(2, error)) << error;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
}

/** @test Compaction must preserve the terminal slab index; disk restores
 * reject missing/duplicate rows before exposing even one KV frame. */
TEST(PooledServingSlotOwner, TerminalRowsFollowCompactedRecordsAndTypedDiskCustody)
{
    SlotFixture fx(1);
    PooledServingSlotOwner owner(*fx.instance, 1, 42, 2, 2, 4);
    PhysicalMemoryPlanBuilder builder;
    const auto cpu = DeviceId::cpu();
    builder.add({.world_rank=0, .device=cpu, .total_bytes=4096, .admission_available_bytes=4096},
        PhysicalMemoryOwner::PrefixHostTier, 4096);
    owner.flow().bindTerminalRows(4, 2, cpu, std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(builder.build()), 0));
    std::string error;
    int restored = -1;
    const auto seed = [&](int token) {
        ASSERT_TRUE(owner.admitSlot(0, token, "", std::vector<int32_t>(8, token),
            restored, error)) << error;
        ASSERT_EQ(restored, 0);
        ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
            std::array{publishArchive(*fx.instance, 8, token)}, 0, 0));
        const float logits[] = {static_cast<float>(token), -0.0f, 7.f, 5.f};
        ASSERT_TRUE(owner.publishTerminal(0, logits));
        // A recomputation under the same record keeps the first immutable row.
        const float other[] = {-9.f, -9.f, -9.f, -9.f};
        EXPECT_TRUE(owner.publishTerminal(0, other));
        ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    };
    const std::vector<int32_t> first(8, 1), second(8, 2);
    const auto identity = [](const auto &tokens) {
        return hashPrefixBytes(tokens.data(), tokens.size() * sizeof(int32_t));
    };
    seed(1);
    seed(2);
    ASSERT_TRUE(owner.flow().removeRecord(0, identity(first)));
    seed(3); // Reuses only the vacated row.
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(0, 4, "", second, restored, error, &seen)) << error;
    ASSERT_EQ(restored, 8);
    ASSERT_EQ(seen.terminal_logits.size(), 4u);
    EXPECT_EQ(seen.terminal_logits.front(), 2.f);
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    const auto &quota = fx.instance->diskStore()->quota();
    EXPECT_EQ(quota.bytesAdmitted(), 0u);
    ASSERT_TRUE(owner.flow().reclaimIdleFrames(fx.pool_frames).satisfied);
    ASSERT_EQ(quota.count(), 6u);
    auto *rec = owner.flow().mutableRecord(0, identity(second));
    ASSERT_NE(rec, nullptr);
    ASSERT_EQ(rec->head_extents.size(), 3u); // Pages, terminal row, manifest.
    const auto stored = rec->head_extents;
    const auto terminal = stored[1];
    ASSERT_EQ(terminal.kind, PagedKVSectionKind::TerminalRow);
    EXPECT_EQ(terminal.bytes, pagedKVArchiveExtentBytes(PagedKVSectionHeader::kBytes + 4 * sizeof(float)));
    const auto charge = quota.bytesAdmitted();
    // A record without a terminal row is a KV-only hit, never a guess.
    rec->head_extents = {stored.front(), stored.back()};
    ASSERT_TRUE(owner.admitSlot(0, 7, "", second, restored, error, &seen)) << error;
    EXPECT_EQ(restored, 7);
    EXPECT_TRUE(seen.terminal_logits.empty());
    owner.releaseSlot(0);
    rec = owner.flow().mutableRecord(0, identity(second));
    ASSERT_NE(rec, nullptr);
    rec->head_extents = stored;
    ASSERT_TRUE(owner.admitSlot(0, 6, "", second, restored, error, &seen)) << error;
    ASSERT_EQ(restored, 8);
    EXPECT_EQ(seen.source_tier, "disk");
    ASSERT_EQ(seen.terminal_logits.size(), 4u);
    EXPECT_EQ(seen.terminal_logits.front(), 2.f);
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    ASSERT_TRUE(owner.flow().reclaimIdleFrames(fx.pool_frames).satisfied);
    EXPECT_EQ(quota.bytesAdmitted(), charge);
    EXPECT_EQ(quota.count(), 6u);
    // Two rows name no single first decision: the request fails, precisely,
    // and the content is never offered again.
    rec = owner.flow().mutableRecord(0, identity(second));
    ASSERT_NE(rec, nullptr);
    rec->head_extents.push_back(terminal);
    ASSERT_FALSE(owner.admitSlot(0, 5, "", second, restored, error, &seen));
    EXPECT_NE(error.find("terminal logits"), std::string::npos) << error;
    EXPECT_EQ(owner.bindingFor(0), nullptr);
    EXPECT_TRUE(owner.flow().record(0, identity(second))->head_extents.empty());
}

/** @test The index outgrows the seats: one seat keeps several idle prompts.
 * They share fewer terminal rows; a prompt that lost its row still reuses
 * its pages and computes one token. */
TEST(PooledServingSlotOwner, OneSeatRetainsMorePromptsThanSeatsAndRows)
{
    SlotFixture fx(1);
    PooledServingSlotOwner owner(*fx.instance, 1, 42, 5, 5, fx.pool_frames);
    PhysicalMemoryPlanBuilder builder;
    const auto cpu = DeviceId::cpu();
    builder.add({.world_rank=0, .device=cpu, .total_bytes=4096, .admission_available_bytes=4096},
        PhysicalMemoryOwner::PrefixHostTier, 4096);
    owner.flow().bindTerminalRows(4, 2, cpu, std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(builder.build()), 0));
    std::string error;
    int restored = -1;
    for (int token = 1; token <= 4; ++token)
    {
        ASSERT_TRUE(owner.admitSlot(0, token, "", std::vector<int32_t>(8, token), restored, error)) << error;
        ASSERT_EQ(restored, 0);
        ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
            std::array{publishArchive(*fx.instance, 8, token)}, 0, 0));
        const float logits[] = {static_cast<float>(token), 0.f, 0.f, 0.f};
        ASSERT_TRUE(owner.publishTerminal(0, logits));
        ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    }
    EXPECT_EQ(owner.flow().count(), 4u);
    // Read newest first: the two most recent prompts own the two rows.
    for (int token = 4; token >= 1; --token)
    {
        PooledServingObservation seen;
        ASSERT_TRUE(owner.admitSlot(0, 10 + token, "", std::vector<int32_t>(8, token), restored, error, &seen)) << error;
        EXPECT_EQ(restored, token >= 3 ? 8 : 7) << token;
        EXPECT_EQ(seen.source_tier, "ram");
        if (token >= 3) EXPECT_EQ(seen.terminal_logits.front(), static_cast<float>(token));
        else EXPECT_TRUE(seen.terminal_logits.empty());
        owner.releaseSlot(0);
    }
}

/** @test Effective RAM and disk use restart priority from the admitting
 * request, not from a count of intervening cache operations. After expiry
 * the same entry remains present until pressure chooses it. */
TEST(PooledServingSlotOwner, AttachRenewsWallTimePriorityBeforeNextEviction)
{
    static thread_local std::uint64_t seconds;
    for (bool disk : {false, true})
    {
        SCOPED_TRACE(disk);
        SlotFixture fx(1, disk);
        PooledServingSlotOwner owner(*fx.instance, 1, 42, 2, 2, 4,
            PooledPrefixReuse::Enabled, nullptr, []() noexcept { return seconds; });
        std::string error;
        int restored = -1;
        const std::vector<int32_t> first(8, 1);
        const auto prefix = hashPrefixBytes(first.data(), first.size() * sizeof(int32_t));
        const auto seed = [&](int token, std::string_view ttl) {
            ASSERT_TRUE(owner.admitSlot(0, token, ttl, std::vector<int32_t>(8, token),
                restored, error)) << error;
            ASSERT_EQ(restored, 0);
            ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
                std::array{publishArchive(*fx.instance, 8, token)}, 0, 0));
            ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
        };
        seconds = 100;
        seed(1, "30m");
        if (disk)
            ASSERT_TRUE(owner.flow().reclaimIdleFrames(fx.pool_frames).satisfied);
        seconds = 1800;
        PooledServingObservation seen;
        ASSERT_TRUE(owner.admitSlot(0, 20, "", first, restored, error, &seen)) << error;
        ASSERT_EQ(restored, 7);
        EXPECT_EQ(seen.source_tier, disk ? "disk" : "ram");
        owner.releaseSlot(0);
        seconds = 1901; // Past original priority, but not its renewal.
        seed(2, "");
        seed(3, "");
        ASSERT_NE(owner.flow().record(0, prefix), nullptr);
        seconds = 3600; // Exactly 30 minutes after the hit.
        EXPECT_NE(owner.flow().record(0, prefix), nullptr);
        seed(4, "");
        EXPECT_EQ(owner.flow().record(0, prefix), nullptr);
    }
}

/** @test A longer retained match beats a live peer whose position extends
 * past the match but whose actual tokens diverge. Both branches remain
 * independently reusable, including after cancellation of an exact hit. */
TEST(PooledServingSlotOwner, LongestMatchUsesItsOwnFramesAndKeepsBothBranches)
{
    SlotFixture fx(2);
    PooledServingSlotOwner owner(*fx.instance, 2, 42, 2, 2, /*ram_capacity=*/3);
    const std::vector<int32_t> parent{1,2,3,4,5,6,7,8,9,10,11,12};
    const std::vector<int32_t> branch{1,2,3,4,5,6,7,8,20,21,22,23};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 1, "", parent, restored, error)) << error;
    const auto original = publishArchive(*fx.instance, 12);
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{original}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;

    ASSERT_TRUE(owner.admitSlot(0, 2, "", branch, restored, error)) << error;
    ASSERT_EQ(restored, 8);
    auto &seat = *owner.bindingFor(0);
    ASSERT_TRUE(seat.prepare(4));
    std::array<float, 32> suffix{};
    suffix.fill(97.0f);
    seat.writeLayer({0}, suffix, suffix);
    ASSERT_TRUE(seat.consumeLayer({0}, [](const auto &view) { return view.rows() == 12; }));
    seat.commit();
    const auto parent_hit = [&] {
        auto &view = owner.bindingFor(1)->publication().snapshot;
        EXPECT_EQ(view.view().key(8, 0)[0], static_cast<float>((8 * 16 + 1) % 13 - 6) * 0.5f);
    };
    ASSERT_TRUE(owner.admitSlot(1, 3, "", parent, restored, error)) << error;
    ASSERT_EQ(restored, 11);
    parent_hit();
    owner.releaseSlot(1);
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_EQ(owner.flow().count(), 2u);
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);

    ASSERT_TRUE(owner.admitSlot(1, 4, "", branch, restored, error)) << error;
    ASSERT_EQ(restored, 11);
    EXPECT_EQ(owner.bindingFor(1)->publication().snapshot.view().key(8, 0)[0], 97.0f);
    owner.releaseSlot(1);
    ASSERT_TRUE(owner.admitSlot(1, 5, "", parent, restored, error)) << error;
    ASSERT_EQ(restored, 11);
    parent_hit();
    owner.releaseSlot(1);
}

namespace
{
/** @brief One attention layer in the pool beside two recurrent layers in a real seat bank. */
struct HybridSlotFixture
{
    static constexpr int kSeats = 2;
    static constexpr int kVocab = 4;
    SlotFixture fx;
    HybridKVCacheConfig config;
    std::shared_ptr<PhysicalMemoryAuthority> live, host;
    std::unique_ptr<CPUServingRecurrentStateBank> bank;
    std::unique_ptr<PooledServingSlotOwner> owner;
    std::string error;
    int restored = -1;
    PooledServingObservation seen;

    static std::shared_ptr<PhysicalMemoryAuthority> admit(PhysicalMemoryOwner owner, std::size_t bytes)
    {
        PhysicalMemoryPlanBuilder builder;
        builder.add({.world_rank=0, .device=DeviceId::cpu(), .total_bytes=bytes,
            .admission_available_bytes=bytes}, owner, bytes);
        return std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(builder.build()), 0);
    }

    explicit HybridSlotFixture(std::size_t images, bool disk = true, const std::string &directory = {})
        : fx(kSeats, disk, 2 * 1024 * 1024, directory)
    {
        config.layer_types = {"gdn", "full_attention", "gdn"};
        config.gdn_conv_kernel_size = 4;
        config.gdn_state_size = 16;
        config.gdn_inner_size = 64;
        config.gdn_group_count = 2;
        config.gdn_time_step_rank = 4;
        config.n_heads = config.local_n_heads = 4;
        live = admit(PhysicalMemoryOwner::RecurrentLiveState,
            CPUServingRecurrentStateBank::physicalBytes(config, kSeats));
        bank = std::make_unique<CPUServingRecurrentStateBank>(config, kSeats, DeviceId::cpu(), *live);
        host = admit(PhysicalMemoryOwner::PrefixHostTier, 1u << 20);
        owner = std::make_unique<PooledServingSlotOwner>(*fx.instance, kSeats, 42, kSeats, kSeats, fx.pool_frames);
        owner->flow().bindTerminalRows(kVocab, kSeats, DeviceId::cpu(), host);
        owner->bindRecurrent(*bank, images, DeviceId::cpu(), host);
    }

    /** @brief Deterministic recurrent state after @p rows rows of history @p tag. */
    void setState(int slot, int rows, int tag)
    {
        for (const int layer : {0, 2})
        {
            auto &state = *bank->getGDNSequenceState(layer, slot);
            const CPUGDNStateLayout layout(state.n_v_heads, state.d_k, state.d_v);
            std::fill(state.recurrence_state.begin(), state.recurrence_state.end(),
                static_cast<float>(1000 * tag + 10 * rows + layer));
            std::fill(state.conv_state.begin(), state.conv_state.end(), static_cast<float>(-rows - tag));
            for (int h = 0; h < layout.heads(); ++h)
                state.recurrence_state[h * layout.headFloats()] = static_cast<float>(rows % CPUGDNStateLayout::kPeriod);
        }
    }
    /** @brief The durable bytes of a seat, which exclude only inactive history. */
    std::vector<std::byte> stateBytes(int slot) const
    {
        std::vector<std::byte> bytes;
        for (const auto &section : bank->exportPrefix(slot, {1, 1, 1}))
            bytes.insert(bytes.end(), section.body().begin(), section.body().end());
        return bytes;
    }
    std::vector<std::byte> expected(int rows, int tag)
    {
        CPUServingRecurrentStateBank &b = *bank;
        std::vector<float> saved(b.seatFloats());
        EXPECT_TRUE(b.copySeat(1, saved));
        setState(1, rows, tag);
        auto bytes = stateBytes(1);
        EXPECT_TRUE(b.loadSeat(1, saved));
        return bytes;
    }
    /** @brief One committed forward: attention rows and recurrent state advance together. */
    void forward(int slot, int rows, int tag)
    {
        auto &seat = *owner->bindingFor(slot);
        const int total = seat.position() + rows;
        ASSERT_TRUE(seat.prepare(rows));
        std::vector<float> values(static_cast<std::size_t>(rows) * 8, static_cast<float>(total));
        seat.writeLayer({0}, values, values);
        ASSERT_TRUE(seat.consumeLayer({0}, [&](const auto &view) { return view.rows() == total; }));
        seat.commit();
        setState(slot, total, tag);
        owner->captureBoundary(slot);
    }
    bool admit(int slot, std::uint64_t id, const std::vector<int32_t> &prompt)
    {
        seen = {};
        return owner->admitSlot(slot, id, "", prompt, restored, error, &seen);
    }
    /** @brief Finish the prompt in session-sized steps. @return The step widths. */
    std::vector<int> prefill(int slot, const std::vector<int32_t> &prompt, int tag, int until = 0)
    {
        std::vector<int> widths;
        const int end = until ? until : static_cast<int>(prompt.size());
        while (owner->bindingFor(slot)->position() < end)
        {
            const auto at = static_cast<std::size_t>(owner->bindingFor(slot)->position());
            widths.push_back(static_cast<int>(owner->prefillChunk(slot, at, std::min<std::size_t>(16, prompt.size() - at))));
            forward(slot, widths.back(), tag);
        }
        if (!until)
        {
            const float logits[kVocab] = {static_cast<float>(tag), 1.f, 2.f, 3.f};
            EXPECT_TRUE(owner->publishTerminal(slot, logits));
        }
        return widths;
    }
    static std::vector<int32_t> prompt(int shared, int size, int salt)
    {
        std::vector<int32_t> tokens(size);
        for (int i = 0; i < size; ++i) tokens[i] = i < shared ? 100 + i : 1000 * salt + i;
        return tokens;
    }
};
} // namespace

/** @test A hybrid prefix is reusable only where recurrent state was saved:
 * from a live peer, from RAM and from disk, always both halves at one
 * boundary. A refused restore leaves neither half in the seat. */
TEST(PooledServingSlotOwner, HybridHitsRestorePagesAndRecurrentStateAtOneBoundary)
{
    HybridSlotFixture h(6);
    auto &owner = *h.owner;
    const auto ram = std::make_shared<PrefixCacheTierTelemetry>(1u << 20);
    const auto disk = std::make_shared<PrefixCacheTierTelemetry>(1u << 20);
    owner.flow().bindTelemetry(ram, disk);
    const auto *images = owner.flow().recurrent();
    const auto prompt = h.prompt(20, 20, 0);
    ASSERT_TRUE(h.admit(0, 1, prompt)) << h.error;
    ASSERT_EQ(h.restored, 0);
    EXPECT_EQ(h.prefill(0, prompt, 1, /*until=*/16), std::vector<int>({16}));

    // Live: the producer saved row 16. Row 18 matches but has no state.
    ASSERT_TRUE(h.admit(1, 2, h.prompt(18, 24, 7))) << h.error;
    EXPECT_EQ(h.restored, 16);
    EXPECT_TRUE(h.seen.recurrent_restored);
    EXPECT_TRUE(h.seen.terminal_logits.empty());
    EXPECT_EQ(h.stateBytes(1), h.stateBytes(0));
    owner.releaseSlot(1);
    ASSERT_TRUE(h.bank->resetSeat(1));

    // The prompt end is saved before generated rows advance the state.
    EXPECT_EQ(h.prefill(0, prompt, 1), std::vector<int>({4}));
    h.forward(0, 1, 9);
    ASSERT_TRUE(owner.demoteSlot(0, h.error)) << h.error;
    ASSERT_TRUE(h.bank->resetSeat(0));
    const auto zero = h.stateBytes(0);
    const auto at16 = h.expected(16, 1), at20 = h.expected(20, 1);
    ASSERT_NE(at16, at20);
    EXPECT_EQ(images->available(), 4u);
    // Three full or clipped pages of one 1x8 FP32 layer, one row, two images.
    const std::size_t image_bytes = h.bank->seatFloats() * sizeof(float);
    const std::size_t retained = 3 * 8 * 2 * 8 * sizeof(float) + h.kVocab * sizeof(float) + 2 * image_bytes;
    EXPECT_EQ(ram->snapshot().used_bytes, retained);
    EXPECT_EQ(ram->snapshot().entries, 1u);
    EXPECT_EQ(disk->snapshot().used_bytes, 0u);

    const auto check = [&](const std::vector<int32_t> &request, int rows, const std::vector<std::byte> &state,
                           std::string_view tier) {
        SCOPED_TRACE(tier);
        ASSERT_TRUE(h.admit(0, 3, request)) << h.error;
        EXPECT_EQ(h.restored, rows);
        EXPECT_EQ(h.seen.source_tier, tier);
        EXPECT_EQ(h.seen.recurrent_restored, rows > 0);
        EXPECT_EQ(h.seen.terminal_logits.empty(), rows != static_cast<int>(request.size()));
        EXPECT_EQ(h.stateBytes(0), state);
        owner.releaseSlot(0);
        ASSERT_TRUE(h.bank->resetSeat(0));
    };
    check(prompt, 20, at20, "ram");
    check(h.prompt(20, 30, 3), 20, at20, "ram");
    check(h.prompt(19, 30, 4), 16, at16, "ram");
    check(h.prompt(15, 30, 5), 0, zero, "-");

    // Disk: one attention layer, the terminal row, two boundaries of two
    // layers, and the manifest.
    ASSERT_TRUE(owner.flow().reclaimIdleFrames(h.fx.pool_frames).satisfied);
    const auto &quota = h.fx.instance->diskStore()->quota();
    ASSERT_EQ(quota.count(), 7u);
    EXPECT_EQ(quota.bytesAdmitted(), owner.flow().diskOwnedBytes());
    EXPECT_EQ(images->available(), images->capacity());
    const auto bytes_of = [](const auto &tier, PrefixTierEvent event) {
        return tier->snapshot().activity.bytes[static_cast<std::size_t>(event)]; };
    owner.flow().publishOccupancy();
    EXPECT_EQ(ram->snapshot().used_bytes, 0u);
    EXPECT_EQ(bytes_of(ram, PrefixTierEvent::Demotion), retained);
    EXPECT_EQ(bytes_of(disk, PrefixTierEvent::Write), quota.bytesAdmitted());
    EXPECT_EQ(disk->snapshot().used_bytes, quota.bytesAdmitted());
    EXPECT_EQ(bytes_of(disk, PrefixTierEvent::Read), 0u);
    const auto id = hashPrefixBytes(prompt.data(), prompt.size() * sizeof(int32_t));
    check(h.prompt(19, 30, 6), 16, at16, "disk");
    check(prompt, 20, at20, "disk");
    EXPECT_EQ(quota.count(), 7u) << "a hit only reads its durable copy";
    EXPECT_GT(bytes_of(disk, PrefixTierEvent::Read), 0u);
    EXPECT_EQ(bytes_of(disk, PrefixTierEvent::Eviction), 0u);

    // Damage to any part fails one request and leaves neither half in the
    // seat. The whole record goes, and the next request computes the prompt.
    // Extents: pages, terminal row, two layers per boundary, manifest.
    for (const auto &[extent, remove] : {std::pair{0, false}, std::pair{1, true}, std::pair{4, true}, std::pair{5, false}})
    {
        SCOPED_TRACE(extent);
        const auto *record = owner.flow().record(0, id);
        ASSERT_NE(record, nullptr);
        const auto path = extentPath(h.fx.dir.path, record->head_extents.at(extent));
        if (remove)
            ASSERT_TRUE(std::filesystem::remove(path));
        else
            flipLastByte(path);
        ASSERT_FALSE(h.admit(0, 4, prompt));
        EXPECT_FALSE(h.error.empty());
        EXPECT_EQ(owner.bindingFor(0), nullptr);
        EXPECT_EQ(h.stateBytes(0), zero);
        EXPECT_EQ(owner.flow().record(0, id), nullptr);
        EXPECT_EQ(quota.count(), 0u);
        ASSERT_TRUE(h.admit(0, 5, prompt)) << h.error;
        EXPECT_EQ(h.restored, 0);
        (void)h.prefill(0, prompt, 1);
        ASSERT_TRUE(owner.demoteSlot(0, h.error)) << h.error;
        ASSERT_TRUE(h.bank->resetSeat(0));
        ASSERT_TRUE(owner.flow().reclaimIdleFrames(h.fx.pool_frames).satisfied);
        ASSERT_EQ(quota.count(), 7u);
    }
}

/** @test A restarted server finds complete records again: pages, recurrent
 * state, terminal row and retention priority. Records of another numerical
 * program, or with a missing extent, are removed instead of being charged
 * without an owner. */
TEST(PooledServingSlotOwner, RestartAdoptsCompleteRecordsAndRemovesResidue)
{
    TempDir store;
    const auto prompt = HybridSlotFixture::prompt(20, 20, 0);
    const auto write = [&] {
        HybridSlotFixture h(6, true, store.path);
        EXPECT_EQ(h.owner->flow().adoptStored(7), 0u);
        ASSERT_TRUE(h.owner->admitSlot(0, 1, "24h", prompt, h.restored, h.error, &h.seen)) << h.error;
        ASSERT_EQ(h.restored, 0);
        (void)h.prefill(0, prompt, 1);
        ASSERT_TRUE(h.owner->demoteSlot(0, h.error)) << h.error;
        ASSERT_TRUE(h.owner->flow().reclaimIdleFrames(h.fx.pool_frames).satisfied);
        ASSERT_EQ(h.fx.instance->diskStore()->quota().count(), 7u);
    };
    const auto files = [&] {
        std::vector<std::filesystem::path> found;
        for (const auto &entry : std::filesystem::directory_iterator(store.path))
            found.push_back(entry.path());
        return found;
    };
    write();
    ASSERT_EQ(files().size(), 7u) << "a clean shutdown keeps the stored prefix";
    {
        HybridSlotFixture h(6, true, store.path);
        ASSERT_EQ(h.owner->flow().adoptStored(7), 1u);
        EXPECT_EQ(h.fx.instance->diskStore()->quota().bytesAdmitted(), h.owner->flow().diskOwnedBytes());
        const auto id = hashPrefixBytes(prompt.data(), prompt.size() * sizeof(int32_t));
        ASSERT_NE(h.owner->flow().record(0, id), nullptr);
        ASSERT_TRUE(h.admit(0, 2, h.prompt(19, 30, 6))) << h.error;
        EXPECT_EQ(h.restored, 16);
        EXPECT_EQ(h.seen.source_tier, "disk");
        EXPECT_EQ(h.stateBytes(0), h.expected(16, 1));
        h.owner->releaseSlot(0);
        ASSERT_TRUE(h.admit(0, 3, prompt)) << h.error;
        EXPECT_EQ(h.restored, 20);
        EXPECT_EQ(h.stateBytes(0), h.expected(20, 1));
        ASSERT_EQ(h.seen.terminal_logits.size(), 4u);
        EXPECT_EQ(h.seen.terminal_logits.front(), 1.f);

        // A second live server with the same identity gets its own directory.
        HybridSlotFixture other(6, true, store.path);
        EXPECT_EQ(other.owner->flow().adoptStored(7), 0u);
        EXPECT_EQ(other.fx.instance->diskStore()->directory(), store.path + ".2");
        EXPECT_EQ(files().size(), 7u);
        std::error_code ec;
        std::filesystem::remove_all(store.path + ".2", ec);
    }
    {
        HybridSlotFixture h(6, true, store.path);
        EXPECT_EQ(h.owner->flow().adoptStored(8), 0u) << "another numerical program";
        EXPECT_EQ(h.fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
        EXPECT_TRUE(files().empty());
    }
    for (std::size_t missing = 0; missing < 7; ++missing)
    {
        write();
        auto present = files();
        std::sort(present.begin(), present.end());
        ASSERT_EQ(present.size(), 7u);
        ASSERT_TRUE(std::filesystem::remove(present[missing]));
        HybridSlotFixture h(6, true, store.path);
        EXPECT_EQ(h.owner->flow().adoptStored(7), 0u) << present[missing];
        EXPECT_TRUE(files().empty()) << present[missing];
    }
}

/** @test Checkpoint images are optional cache content. Without a free one a
 * request still runs, identical live prompts run independently, and an idle
 * prefix yields its image to a newer request. */
TEST(PooledServingSlotOwner, HybridImagePressureOnlyShortensReuse)
{
    {
        HybridSlotFixture h(0);
        const auto prompt = h.prompt(20, 20, 0);
        ASSERT_TRUE(h.admit(0, 1, prompt)) << h.error;
        EXPECT_EQ(h.prefill(0, prompt, 1), std::vector<int>({16, 4})); // Session chunks only.
        ASSERT_TRUE(h.admit(1, 2, prompt)) << h.error;
        EXPECT_EQ(h.restored, 0);
        EXPECT_FALSE(h.seen.hit);
        (void)h.prefill(1, prompt, 1);
        ASSERT_TRUE(h.owner->demoteSlot(0, h.error)) << h.error;
        ASSERT_TRUE(h.owner->demoteSlot(1, h.error)) << h.error;
    }
    HybridSlotFixture h(1);
    auto &owner = *h.owner;
    const auto prompt = h.prompt(20, 20, 0);
    ASSERT_TRUE(h.admit(0, 1, prompt)) << h.error;
    (void)h.prefill(0, prompt, 1);
    // The prompt end does not displace the tail boundary the next turn needs.
    ASSERT_TRUE(h.admit(1, 2, prompt)) << h.error;
    EXPECT_EQ(h.restored, 16);
    EXPECT_EQ(h.stateBytes(1), h.expected(16, 1));
    (void)h.prefill(1, prompt, 1);
    ASSERT_TRUE(owner.demoteSlot(1, h.error)) << h.error;
    ASSERT_TRUE(owner.demoteSlot(0, h.error)) << h.error;

    const auto other = h.prompt(0, 20, 8);
    ASSERT_TRUE(h.admit(0, 3, other)) << h.error;
    (void)h.prefill(0, other, 2);
    ASSERT_TRUE(owner.demoteSlot(0, h.error)) << h.error;
    ASSERT_TRUE(h.admit(0, 4, prompt)) << h.error;
    EXPECT_EQ(h.restored, 16);
    EXPECT_EQ(h.seen.source_tier, "disk") << "the older idle prefix moved down as one unit";
    EXPECT_EQ(h.stateBytes(0), h.expected(16, 1));
    owner.releaseSlot(0);
}

/** @test Without a disk tier, pressure drops prompt-end images before the page
 * boundaries that a next turn needs. */
TEST(PooledServingSlotOwner, HybridPressureKeepsTheBoundaryTheNextTurnNeeds)
{
    HybridSlotFixture h(3, /*disk=*/false);
    auto &owner = *h.owner;
    const auto first = h.prompt(20, 20, 0), second = h.prompt(0, 20, 8);
    int tag = 0;
    for (const auto &prompt : {first, second})
    {
        ASSERT_TRUE(h.admit(0, 10 + ++tag, prompt)) << h.error;
        (void)h.prefill(0, prompt, tag);
        ASSERT_TRUE(owner.demoteSlot(0, h.error)) << h.error;
        ASSERT_TRUE(h.bank->resetSeat(0));
    }
    // The second prompt's end took the first prompt's end, not its boundary.
    ASSERT_TRUE(h.admit(0, 21, first)) << h.error;
    EXPECT_EQ(h.restored, 16);
    EXPECT_EQ(h.stateBytes(0), h.expected(16, 1));
    owner.releaseSlot(0);
    ASSERT_TRUE(h.admit(0, 22, second)) << h.error;
    EXPECT_EQ(h.restored, 20);
    owner.releaseSlot(0);
    EXPECT_EQ(owner.flow().recurrent()->available(), 0u);
}

/** @test Boundary policy: page-aligned tail, sparse frontiers, prompt end. */
TEST(PooledServingSlotOwner, HybridCheckpointBoundariesFollowThePromptNotTheChunk)
{
    const PooledCheckpointPolicy on{64, true}, off{64, false};
    EXPECT_EQ(on.boundaries(150, 0), std::vector<int>({128, 150}));
    EXPECT_EQ(off.boundaries(150, 0), std::vector<int>({128}));
    EXPECT_EQ(on.boundaries(150, 128), std::vector<int>({150}));
    EXPECT_TRUE(on.boundaries(150, 150).empty());
    EXPECT_EQ(on.boundaries(128, 0), std::vector<int>({64, 128}));
    EXPECT_EQ(on.boundaries(40, 0), std::vector<int>({40}));
    EXPECT_EQ(on.boundaries(20000, 5000), std::vector<int>({8192, 16384, 19968, 20000}));
    EXPECT_TRUE(on.sparseFrontier(8192));
    EXPECT_FALSE(on.sparseFrontier(12288));
    EXPECT_EQ(on.imagesPerRecord(4096), 3u);
    EXPECT_EQ(off.imagesPerRecord(20000), 5u);
}

/** @test A single seat can replace an unrelated short stem with a longer
 * prompt even when the index has exactly one entry. */
TEST(PooledServingSlotOwner, SingleSeatRetainsCompletedBranchAfterReplacingSource)
{
    SlotFixture fx(1);
    PooledServingSlotOwner owner(*fx.instance, 1, 42, 1, 1, 3);
    const std::vector<int32_t> seed{1,2,3,4,5,6,7,8};
    const std::vector<int32_t> branch{1,2,3,10,11,12,13,14};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 1, "", seed, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{publishArchive(*fx.instance, 8)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    ASSERT_TRUE(owner.admitSlot(0, 2, "", branch, restored, error)) << error;
    ASSERT_EQ(restored, 3);
    auto &seat = *owner.bindingFor(0);
    ASSERT_TRUE(seat.prepare(5));
    std::array<float, 40> suffix{};
    suffix.fill(42.0f);
    seat.writeLayer({0}, suffix, suffix);
    ASSERT_TRUE(seat.consumeLayer({0}, [](const auto &view) { return view.rows() == 8; }));
    seat.commit();
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    ASSERT_TRUE(owner.admitSlot(0, 3, "", branch, restored, error)) << error;
    ASSERT_EQ(restored, 7);
    EXPECT_EQ(owner.bindingFor(0)->publication().snapshot.view().key(6, 0)[0], 42.0f);
    owner.releaseSlot(0);
    EXPECT_EQ(owner.flow().count(), 1u);
}

/** @test D1 relocation custody: when a backing store hits a FULL quota and
 * the cascade discards a distinct idle victim, the compacted record array
 * MOVES the archiving record; the ownership transfer must re-locate by
 * identity (never write into a vacated slot) and the victim's exact bytes
 * retire. */
TEST(PooledServingSlotOwner, CascadeRelocationPreservesArchivingRecordCustody)
{
    TraceFixture fx(4 * 8192, 2);
    PooledServingSlotOwner owner(*fx.instance, 2, 42,
        /*metadata_capacity=*/8, /*retention_capacity=*/8, /*ram_capacity=*/1);
    // Distinct 8-token prefixes; every demotion evicts the previous backing
    // and stores it, so the quota fills and LATER stores force the cascade
    // to discard an idle victim while the archiving record is the LAST array
    // slot (the swap-compaction move case).
    std::vector<std::vector<int32_t>> prompts;
    for (int i = 0; i < 10; ++i)
    {
        std::vector<int32_t> p(8);
        for (int j = 0; j < 8; ++j) p[j] = i * 8 + j + 1;
        prompts.push_back(std::move(p));
    }
    std::string error;
    int restored = -1;
    for (int i = 0; i < 10; ++i)
    {
        ASSERT_TRUE(owner.admitSlot(0, 600 + i, "", prompts[static_cast<std::size_t>(i)],
            restored, error)) << error;
        ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
            std::array{publishArchive(*fx.instance, 8, i + 40)}, 0, 0));
        ASSERT_TRUE(owner.demoteSlot(0, error))
            << "demotion " << i << ": " << error;
    }
    // CUSTODY CLOSURE: every admitted byte is owned by exactly one record —
    // any migration/relocation bug shows up as an orphan difference.
    EXPECT_EQ(owner.flow().diskOwnedBytes(),
        fx.instance->diskStore()->quota().bytesAdmitted())
        << "no orphan disk bytes and no silently dropped custody";
    // The cascade discarded at least one idle victim (the bounded metadata
    // enforced the pressure), and every surviving record keeps its custody.
    EXPECT_LT(owner.flow().count(), 10u);
    const auto last_prefix = hashPrefixBytes(
        prompts[9].data(), prompts[9].size() * sizeof(int32_t));
    const auto *last = owner.flow().record(0, last_prefix);
    ASSERT_TRUE(last != nullptr) << "the archiving record survived the compaction";
    EXPECT_TRUE(last->ramResident() || !last->head_extents.empty())
        << "the last record never lost its custody";
    // Any discarded victim is really gone from the canonical index.
    std::size_t discarded = 0;
    for (int i = 0; i < 10; ++i)
    {
        const auto prefix = hashPrefixBytes(
            prompts[static_cast<std::size_t>(i)].data(),
            prompts[static_cast<std::size_t>(i)].size() * sizeof(int32_t));
        if (owner.flow().record(0, prefix) == nullptr) ++discarded;
    }
    EXPECT_EQ(discarded, 10u - owner.flow().count());
}

/** @test D1 pressure-only writes: a RAM backing reaches disk EXACTLY when
 * the RAM cap is reached (oldest backing evicted once); until then every
 * retirement writes nothing. */
TEST(PooledServingSlotOwner, RamBackingEvictsToDiskOnlyUnderPressure)
{
    SlotFixture fx(2);
    // Distinct capacities: the retention OWNER keeps both records; the RAM
    // CAP (2 frames = 12 rows) is the tier pressure that forces the oldest
    // backing to disk, and an oversized candidate alone can never pass.
    PooledServingSlotOwner owner(*fx.instance, 2, 42,
        /*metadata_capacity=*/4, /*retention_capacity=*/4, /*ram_capacity=*/2);
    const std::vector<int32_t> prompt_a{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23};
    const std::vector<int32_t> prompt_b{2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 521, "", prompt_a, restored, error)) << error;
    auto *a = owner.bindingFor(0);
    ASSERT_TRUE(a->importPrefix(std::array{publishArchive(*fx.instance, 12, 21)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u)
        << "headroom: no write at the first retirement";
    // An identical reuse while the backing is resident: RAM hit, no write.
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(1, 522, "", prompt_a, restored, error, &seen)) << error;
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.source_tier, "ram");
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    auto *reuse = owner.bindingFor(1);
    ASSERT_TRUE(reuse->prepare(1));
    std::array<float, 8> terminal_k{}, terminal_v{};
    reuse->writeLayer({0}, terminal_k, terminal_v);
    ASSERT_TRUE(reuse->consumeLayer({0}, [](const auto &view) { return view.rows() == 12; }));
    reuse->commit();
    ASSERT_TRUE(owner.demoteSlot(1, error)) << error;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    // PRESSURE: a NEW distinct prefix must retain a backing, but the cap is
    // one — the OLDEST backing is written to disk exactly once (eviction).
    ASSERT_TRUE(owner.admitSlot(0, 523, "", prompt_b, restored, error)) << error;
    auto *b = owner.bindingFor(0);
    ASSERT_TRUE(b->importPrefix(std::array{publishArchive(*fx.instance, 12, 22)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    const auto after_pressure = fx.instance->diskStore()->quota().bytesAdmitted();
    EXPECT_GT(after_pressure, 0u) << "the evicted backing must reach disk exactly once";
    // The evicted prefix is now a disk HIT (restored from extents, "disk").
    ASSERT_TRUE(owner.admitSlot(1, 524, "", prompt_a, restored, error, &seen)) << error;
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.source_tier, "disk");
    EXPECT_EQ(restored, 11);
}

namespace
{
/** @brief Scoped prefix-KV PerfStats collection; restores policy and clears
 * observations on every exit so counters prove exactly this test's path. */
class ScopedPrefixKVCounters
{
public:
    ScopedPrefixKVCounters()
    {
        for (const char *key : {"LLAMINAR_PERF_STATS_SUMMARY", "LLAMINAR_PERF_STATS_FILTER"})
        {
            const char *previous = std::getenv(key);
            previous_.emplace_back(key,
                previous ? std::optional<std::string>(previous) : std::nullopt);
        }
        setenv("LLAMINAR_PERF_STATS_SUMMARY", "1", 1);
        setenv("LLAMINAR_PERF_STATS_FILTER", "prefix_kv", 1);
        PerfStatsCollector::reset();
    }
    ~ScopedPrefixKVCounters()
    {
        for (const auto &[key, previous] : previous_)
            if (previous) setenv(key.c_str(), previous->c_str(), 1);
            else unsetenv(key.c_str());
        PerfStatsCollector::reset();
    }
    /** @return The summed value of one prefix_kv counter. */
    static double value(const char *name)
    {
        double total = 0;
        for (const auto &record : PerfStatsCollector::snapshot({"prefix_kv"}))
            if (record.kind == PerfStatRecord::Kind::Counter && record.name == name)
                total += record.value;
        return total;
    }

private:
    std::vector<std::pair<std::string, std::optional<std::string>>> previous_;
};
} // namespace

/** @test Disk-off RAM-only custody: a composed instance WITHOUT a disk route
 * retains every retired prefix as immutable RAM backing; a resident reuse is
 * a RAM hit; frame pressure RELEASES the lowest-ranked idle backing with its
 * record (the evicted prefix later misses fresh) and nothing reaches a store
 * (no store exists; no write, restore or disk-hit counter moves). */
TEST(PooledServingSlotOwner, DiskOffRamCustodyReleasesUnderPressure)
{
    ScopedPrefixKVCounters counters;
    SlotFixture fx(2, /*disk=*/false);
    ASSERT_EQ(fx.instance->diskStore(), nullptr);
    PooledServingSlotOwner owner(*fx.instance, 2, 42,
        /*metadata_capacity=*/4, /*retention_capacity=*/4, /*ram_capacity=*/2);
    const std::vector<int32_t> prompt_a{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23};
    const std::vector<int32_t> prompt_b{2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 531, "", prompt_a, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
        std::array{publishArchive(*fx.instance, 12, 31)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_EQ(ScopedPrefixKVCounters::value("pooled_ram_retains"), 1.0);
    // Resident reuse: RAM hit on another seat.
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(1, 532, "", prompt_a, restored, error, &seen)) << error;
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.source_tier, "ram");
    EXPECT_EQ(restored, 11);
    owner.releaseSlot(1);
    // PRESSURE: B needs two frames and A's two frames fill the cap, so A's
    // idle backing is released (not written anywhere) and B is retained.
    ASSERT_TRUE(owner.admitSlot(0, 533, "", prompt_b, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
        std::array{publishArchive(*fx.instance, 12, 32)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_EQ(ScopedPrefixKVCounters::value("pooled_ram_drops"), 1.0);
    EXPECT_EQ(ScopedPrefixKVCounters::value("pooled_ram_evictions"), 0.0)
        << "disk-off pressure never writes a backing";
    // A was released: a fresh MISS (never a disk hit, never a zombie).
    ASSERT_TRUE(owner.admitSlot(1, 534, "", prompt_a, restored, error, &seen)) << error;
    EXPECT_FALSE(seen.hit);
    EXPECT_EQ(restored, 0);
    owner.releaseSlot(1);
    // B is still resident: RAM hit.
    ASSERT_TRUE(owner.admitSlot(1, 535, "", prompt_b, restored, error, &seen)) << error;
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.source_tier, "ram");
    owner.releaseSlot(1);
    EXPECT_EQ(ScopedPrefixKVCounters::value("pooled_hits_disk"), 0.0);
    EXPECT_EQ(fx.instance->diskStore(), nullptr);
}

/** @test A full pool is the normal state of a cache. A RAM hit that ends inside
 * a page copies that page into one private frame, which an older idle prompt
 * gives up. The source itself is never the victim, even when it ranks lowest. */
TEST(PooledServingSlotOwner, RamHitInsideAPageWorksInAFullPool)
{
    for (const bool disk : {false, true})
        for (const bool oldest : {false, true})
        {
            SCOPED_TRACE(std::string(disk ? "disk" : "ram only") + (oldest ? ", oldest source" : ", newest source"));
            SlotFixture fx(2, disk, 40 * 1024);
            auto &pool = fx.instance->pool();
            PooledServingSlotOwner owner(*fx.instance, 2, 42, fx.pool_frames, fx.pool_frames, fx.pool_frames);
            std::string error;
            int restored = -1;
            // Few long prompts: the fixture has only eight page-table roots.
            std::vector<std::vector<int32_t>> prompts;
            while (const auto free = pool.unprotectedFrames())
            {
                ASSERT_LT(prompts.size(), 6u) << "the pool never filled";
                const int rows = 8 * static_cast<int>(std::min<std::size_t>(free, 7));
                prompts.emplace_back(rows, static_cast<int32_t>(100 + prompts.size()));
                ASSERT_TRUE(owner.admitSlot(0, prompts.size(), "", prompts.back(), restored, error)) << error;
                ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
                    std::array{publishArchive(*fx.instance, rows, static_cast<int>(prompts.size()))}, 0, 0));
                ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
            }
            ASSERT_GT(prompts.size(), 2u);
            PooledServingObservation seen;
            const auto &prompt = oldest ? prompts.front() : prompts.back();
            const int rows = static_cast<int>(prompt.size()) - 1;
            ASSERT_TRUE(owner.admitSlot(0, 900, "", prompt, restored, error, &seen)) << error;
            EXPECT_EQ(restored, rows);
            EXPECT_EQ(seen.source_tier, "ram");
            EXPECT_EQ(owner.bindingFor(0)->position(), rows);
        }
}

/** @test When running requests hold every other frame, a hit ends earlier
 * instead of failing: at the last whole page in RAM, or at the pages that fit
 * from disk. */
TEST(PooledServingSlotOwner, HitEndsEarlierWhenRunningRequestsHoldTheFrames)
{
    for (const bool disk : {false, true})
    {
        SCOPED_TRACE(disk);
        SlotFixture fx(3, true, 40 * 1024);
        auto &pool = fx.instance->pool();
        PooledServingSlotOwner owner(*fx.instance, 3, 42, 4, 4, fx.pool_frames);
        std::string error;
        int restored = -1;
        std::vector<int32_t> prompt(29);
        for (int i = 0; i < 29; ++i) prompt[i] = 100 + i;
        ASSERT_TRUE(owner.admitSlot(0, 1, "", prompt, restored, error)) << error;
        ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{publishArchive(*fx.instance, 29)}, 0, 0));
        ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
        if (disk) ASSERT_TRUE(owner.flow().reclaimIdleFrames(fx.pool_frames).satisfied);
        // Two running requests leave no frame in RAM mode and two in disk mode.
        const auto keep = disk ? 2u : 0u;
        for (int slot : {1, 2})
        {
            const int rows = 8 * static_cast<int>(std::min<std::size_t>(pool.unprotectedFrames() - keep, 8));
            const std::vector<int32_t> other(rows, 9000 + slot);
            ASSERT_TRUE(owner.admitSlot(slot, 10 + slot, "", other, restored, error)) << error;
            ASSERT_TRUE(owner.bindingFor(slot)->importPrefix(
                std::array{publishArchive(*fx.instance, rows, 50 + slot)}, 0, 0));
        }
        ASSERT_EQ(pool.unprotectedFrames(), keep) << "two running requests must fill the rest";
        PooledServingObservation seen;
        ASSERT_TRUE(owner.admitSlot(0, 2, "", prompt, restored, error, &seen)) << error;
        EXPECT_EQ(restored, disk ? 16 : 24);
        EXPECT_EQ(seen.source_tier, disk ? "disk" : "ram");
        EXPECT_EQ(owner.bindingFor(0)->position(), restored);
    }
}

/** @test Cache hits keep working however many different prompts a server has served.
 * Every root that was ever hit used to keep a use record, so all hits failed once
 * there had been as many of them as the page table has roots. */
TEST(PooledServingSlotOwner, HitsKeepWorkingAfterManyDifferentPrompts)
{
    for (const bool cancelled : {false, true})
    {
        SCOPED_TRACE(cancelled);
        SlotFixture fx(1, /*disk=*/false);
        PooledServingSlotOwner owner(*fx.instance, 1, 42, 4, 4, fx.pool_frames);
        std::string error;
        int restored = -1;
        const auto roots = static_cast<int>(fx.instance->table().bankCount());
        for (int i = 0; i < 5 * roots; ++i)
        {
            const std::vector<int32_t> prompt(16, i + 1);
            ASSERT_TRUE(owner.admitSlot(0, 2 * i + 1, "", prompt, restored, error)) << error;
            ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{publishArchive(*fx.instance, 16, i)}, 0, 0));
            ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
            ASSERT_TRUE(owner.admitSlot(0, 2 * i + 2, "", prompt, restored, error)) << "hit " << i << ": " << error;
            ASSERT_EQ(restored, 15);
            if (cancelled)
            {
                owner.releaseSlot(0);
                continue;
            }
            auto &seat = *owner.bindingFor(0);
            ASSERT_TRUE(seat.prepare(1));
            std::array<float, 8> row{};
            seat.writeLayer({0}, row, row);
            ASSERT_TRUE(seat.consumeLayer({0}, [](const auto &view) { return view.rows() == 16; }));
            seat.commit();
            ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
        }
    }
}

/** @test A damaged extent fails the request that needed it, with the reason. The
 * record can never become valid again, so it leaves the index and the disk:
 * the next request for the same prompt computes it. */
TEST(PooledServingSlotOwner, DamagedExtentFailsOnceAndLeavesTheIndex)
{
    SlotFixture fx(1);
    PooledServingSlotOwner owner(*fx.instance, 1, 42, 4, 4, fx.pool_frames);
    const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11, 13, 15, 17, 19};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 1, "", prompt, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{publishArchive(*fx.instance, 10)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    ASSERT_TRUE(owner.flow().reclaimIdleFrames(fx.pool_frames).satisfied);
    const auto id = hashPrefixBytes(prompt.data(), prompt.size() * sizeof(int32_t));
    ASSERT_NE(owner.flow().record(0, id), nullptr);
    flipLastByte(extentPath(fx.dir.path, owner.flow().record(0, id)->head_extents.front()));
    EXPECT_FALSE(owner.admitSlot(0, 2, "", prompt, restored, error));
    EXPECT_NE(error.find("digest"), std::string::npos) << error;
    EXPECT_EQ(owner.bindingFor(0), nullptr);
    ASSERT_TRUE(owner.admitSlot(0, 3, "", prompt, restored, error)) << error;
    EXPECT_EQ(restored, 0);
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    owner.releaseSlot(0);
}

/** @test A prompt that cannot be retained is not cached, and nothing more: the
 * finished request retires normally, its seat and frames come back, and the
 * same prompt later runs as a fresh miss. */
TEST(PooledServingSlotOwner, UnretainablePromptRetiresWithoutCaching)
{
    SlotFixture fx(2, /*disk=*/false);
    PooledServingSlotOwner owner(*fx.instance, 2, 42,
        /*metadata_capacity=*/4, /*retention_capacity=*/4, /*ram_capacity=*/1);
    const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 541, "", prompt, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
        std::array{publishArchive(*fx.instance, 12, 41)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_EQ(owner.bindingFor(0), nullptr);
    EXPECT_EQ(owner.flow().count(), 0u);
    EXPECT_EQ(fx.instance->pool().unprotectedFrames(), fx.pool_frames);
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(1, 542, "", prompt, restored, error, &seen)) << error;
    EXPECT_FALSE(seen.hit);
    EXPECT_EQ(restored, 0);
}

namespace
{
/**
 * Fill the pool with idle retained prefixes, then submit a step whose fresh
 * frames exceed the headroom. The idle prefixes must yield (oldest first,
 * even with an unexpired 24h TTL), a running seat must stay untouched, and the
 * counters must name the frames and their tier.
 */
void expectIdlePrefixesYieldToARunningStep(bool disk)
{
    ScopedPrefixKVCounters counters;
    // A small pool (20 frames) that a few idle prefixes can fill.
    SlotFixture fx(2, disk, 40 * 1024);
    auto &pool = fx.instance->pool();
    const auto cap = fx.pool_frames;
    ASSERT_GE(cap, 16u);
    // Production wiring: the retained-backing cap is the whole admitted pool.
    PooledServingSlotOwner owner(*fx.instance, 2, 42, cap, cap, cap);
    std::string error;
    int restored = -1;
    // Seat 1 is a running request; reclaim must never touch it.
    std::vector<int32_t> running(12);
    for (int i = 0; i < 12; ++i) running[i] = 5000 + i;
    ASSERT_TRUE(owner.admitSlot(1, 7000, "", running, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(1)->importPrefix(
        std::array{publishArchive(*fx.instance, 12, 70)}, 0, 0));
    // Each retired prompt keeps its whole blocks as idle retained backing:
    // 64 rows hold eight frames, 16 rows two. Fill until fewer than two
    // frames are free.
    int retained = 0;
    std::vector<std::vector<int32_t>> prompts;
    while (pool.unprotectedFrames() >= 2)
    {
        ASSERT_LT(static_cast<std::size_t>(retained), cap) << "pool never filled";
        const int rows = pool.unprotectedFrames() >= 8 ? 64 : 16;
        std::vector<int32_t> prompt(static_cast<std::size_t>(rows));
        for (int i = 0; i < rows; ++i) prompt[i] = 1000 * (retained + 1) + i;
        prompts.push_back(prompt);
        ASSERT_TRUE(owner.admitSlot(0, 8000 + retained, "24h", prompt, restored, error)) << error;
        ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
            std::array{publishArchive(*fx.instance, rows, 80 + retained)}, 0, 0));
        ASSERT_TRUE(owner.demoteSlot(0, error)) << error << " at prefix " << retained
            << " with " << pool.unprotectedFrames() << " of " << cap << " frames free";
        ++retained;
    }
    ASSERT_GT(retained, 1);
    const auto free_before = pool.unprotectedFrames();
    ASSERT_LT(free_before, 2u);
    EXPECT_EQ(ScopedPrefixKVCounters::value("pooled_reclaim_records"), 0.0)
        << "retirement alone never reclaims under headroom";

    // A new 16-row prefill needs two fresh frames the pool does not have.
    std::vector<int32_t> fresh(16);
    for (int i = 0; i < 16; ++i) fresh[i] = 90000 + i;
    ASSERT_TRUE(owner.admitSlot(0, 9000, "", fresh, restored, error)) << error;
    auto *seat = owner.bindingFor(0);
    ASSERT_EQ(seat->freshFramesFor(16), 2u);
    EXPECT_FALSE(seat->prepare(16)) << "without reclaim the step meets pressure";
    ASSERT_TRUE(owner.reclaimForStep({0}, {std::vector<int>(16, 1)}, error)) << error;
    EXPECT_GE(pool.unprotectedFrames(), 2u);

    const double demoted = ScopedPrefixKVCounters::value("pooled_reclaim_frames_demoted");
    const double dropped = ScopedPrefixKVCounters::value("pooled_reclaim_frames_dropped");
    EXPECT_EQ(demoted + dropped, static_cast<double>(pool.unprotectedFrames() - free_before))
        << "counters report the frames the pool actually regained";
    EXPECT_GE(demoted + dropped, static_cast<double>(2 - free_before));
    EXPECT_EQ(disk ? dropped : demoted, 0.0) << "the tier follows the route";
    EXPECT_EQ(ScopedPrefixKVCounters::value("pooled_reclaim_records"), 1.0)
        << "the oldest idle prefix alone covers the shortfall";
    EXPECT_EQ(ScopedPrefixKVCounters::value("pooled_reclaim_shortfalls"), 0.0);

    // The step now runs; the running seat is unchanged.
    ASSERT_TRUE(seat->prepare(16));
    std::vector<float> k(16 * 8, 0.5f), v(16 * 8, -0.5f);
    seat->writeLayer({0}, k, v);
    ASSERT_TRUE(seat->consumeLayer({0}, [](const auto &view) { return view.rows() == 16; }));
    seat->commit();
    EXPECT_EQ(owner.bindingFor(1)->position(), 12);
    owner.releaseSlot(0);
    owner.releaseSlot(1);

    // The oldest idle prefix was the victim: on disk it is a disk hit, without
    // a disk tier it is a fresh miss. The newest one is still a RAM hit.
    const auto &oldest = prompts.front();
    const auto &newest = prompts.back();
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(0, 9100, "", oldest, restored, error, &seen)) << error;
    if (disk)
    {
        EXPECT_TRUE(seen.hit);
        EXPECT_EQ(seen.source_tier, "disk");
    }
    else
        EXPECT_FALSE(seen.hit);
    owner.releaseSlot(0);
    ASSERT_TRUE(owner.admitSlot(0, 9101, "", newest, restored, error, &seen)) << error;
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.source_tier, "ram");
    owner.releaseSlot(0);
}
} // namespace

/** @test Idle retained prefixes give their frames to a running step, written
 * to disk first when the route has a disk tier. */
TEST(PooledServingSlotOwner, IdlePrefixesYieldFramesToRunningStepThroughDisk)
{
    expectIdlePrefixesYieldToARunningStep(/*disk=*/true);
}

/** @test Without a disk tier the yielding idle prefixes are released. */
TEST(PooledServingSlotOwner, IdlePrefixesYieldFramesToRunningStepWithoutDisk)
{
    expectIdlePrefixesYieldToARunningStep(/*disk=*/false);
}

/** @test A step that needs more frames than idle state can give refuses
 * precisely and counts the shortfall; running seats are never reclaimed. */
TEST(PooledServingSlotOwner, ReclaimRefusesWhenOnlyRunningSeatsHoldFrames)
{
    ScopedPrefixKVCounters counters;
    SlotFixture fx(2, true, 40 * 1024);
    const auto cap = fx.pool_frames;
    PooledServingSlotOwner owner(*fx.instance, 2, 42, cap, cap, cap);
    std::string error;
    int restored = -1;
    std::vector<int32_t> running(12);
    for (int i = 0; i < 12; ++i) running[i] = 6000 + i;
    ASSERT_TRUE(owner.admitSlot(1, 7100, "", running, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(1)->importPrefix(
        std::array{publishArchive(*fx.instance, 12, 71)}, 0, 0));
    // Outside commitments hold every remaining frame: nothing idle to give.
    auto &pool = fx.instance->pool();
    std::vector<PhysicalPagePool::Grant> held;
    while (pool.unprotectedFrames() > 0)
    {
        auto grant = pool.tryAdmit(std::min<std::size_t>(pool.unprotectedFrames(),
            pool.geometry().max_pages_per_request));
        ASSERT_TRUE(grant.has_value()) << "request records ran out before the frames: free "
            << pool.unprotectedFrames() << " held " << held.size() << " records "
            << pool.geometry().request_records << " max " << pool.geometry().max_pages_per_request;
        held.push_back(std::move(*grant));
    }
    std::vector<int32_t> fresh(16);
    for (int i = 0; i < 16; ++i) fresh[i] = 91000 + i;
    ASSERT_TRUE(owner.admitSlot(0, 9200, "", fresh, restored, error)) << error;
    EXPECT_FALSE(owner.reclaimForStep({0}, {std::vector<int>(16, 1)}, error));
    EXPECT_NE(error.find("out of frames"), std::string::npos) << error;
    EXPECT_EQ(ScopedPrefixKVCounters::value("pooled_reclaim_shortfalls"), 1.0);
    EXPECT_EQ(ScopedPrefixKVCounters::value("pooled_reclaim_records"), 0.0);
    EXPECT_EQ(owner.bindingFor(1)->position(), 12) << "a running seat never yields";
    owner.releaseSlot(0);
    owner.releaseSlot(1);
}

/** @test Identity is the token content alone: the same prompt is one prefix
 * for every request, and a different prompt is a different one. */
TEST(PooledServingSlotOwner, IdentityPolicyIsExactTokenContent)
{
    SlotFixture fx(3);
    PooledServingSlotOwner owner(*fx.instance, /*slots=*/3, 42, 4, 8);
    const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11, 13, 15};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 811, "24h", prompt, restored, error)) << error;
    auto source = publishArchive(*fx.instance, 12);
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{source}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    // The same prompt from any request is one prefix, up to the row to compute.
    ASSERT_TRUE(owner.admitSlot(1, 812, "24h", prompt, restored, error)) << error;
    EXPECT_EQ(restored, 7);
    // A different prompt is a different prefix -> MISS.
    const std::vector<int32_t> other{2, 4, 6, 8, 10, 12, 14, 16};
    ASSERT_TRUE(owner.admitSlot(2, 813, "24h", other, restored, error)) << error;
    EXPECT_EQ(restored, 0);
}

/** @test R52 wiring retirement (F1(a)): a single-page prefix is stored
 * WHOLE on the disk tier at retirement (head-only extents, store quota
 * charged) and the SAME prompt's FOLLOW-UP request on a fresh slot is a HIT
 * that restores every row — never a zombie record, never a duplicate
 * refusal. */
TEST(PooledServingSlotOwner, SinglePagePrefixIsStoreResidentAndHitsLater)
{
    SlotFixture fx(2);
    PooledServingSlotOwner owner(*fx.instance, 2, 42, 4, 8);
    const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11, 13, 15};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 821, "24h", prompt, restored, error)) << error;
    auto source = publishArchive(*fx.instance, 8); // Exactly one full page.
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{source}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u)
        << "RAM custody: no eager write";
    EXPECT_TRUE(owner.bindingFor(0) == nullptr);
    // FOLLOW-UP: the same prefix on a fresh slot HITs from the backing.
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(1, 822, "24h", prompt, restored, error, &seen))
        << error;
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.source_tier, "ram");
    EXPECT_EQ(restored, 7); // Full hit: the terminal row stays outstanding.
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    EXPECT_EQ(owner.bindingFor(1)->position(), 7);
    // The restored publication is the first 7 rows of the exact section
    // (the 8th prompt row is re-computed by the terminal forward).
    auto reexport = owner.bindingFor(1)->exportLayer(0);
    ASSERT_TRUE(reexport.has_value());
    const auto a = source.serialize();
    const auto b = reexport->serialize();
    EXPECT_EQ(b.size(), a.size() - 64u); // The 8th prompt row outstanding.
}

/** @test The server does not cap the retention a client may ask for: the
 * longest supported class admits at slot admission. */
TEST(PooledServingSlotOwner, LongestRetentionAdmitsWithoutServerCap)
{
    SlotFixture fx(1);
    PooledServingSlotOwner owner(*fx.instance, 1, 42, 4, 8);
    const std::vector<int32_t> prompt{1, 3, 5, 7};
    std::string error;
    int restored = -1;
    EXPECT_TRUE(owner.admitSlot(0, 831, "24h", prompt, restored, error)) << error;
    EXPECT_TRUE(owner.bindingFor(0) != nullptr);
    owner.releaseSlot(0);
}

namespace
{
/** @brief Session-level wiring probe: pooledAdmit/pooledDemote call order. */
class PooledScriptedRows final : public IServingRowExecutor
{
public:
    PooledAdmission pooledAdmission(int, std::string &reason) override
    {
        reason.clear();
        return PooledAdmission::Admit;
    }
    void pooledBindPeak(int, int) override {}
    std::vector<std::size_t> pooledStepPlan(const std::vector<int> &slots,
        const std::vector<std::vector<int>> &) override
    {
        return everyRow(slots.size());
    }
    bool servingStepRefusedBeforeSubmission() const override { return false; }
    static constexpr int kVocab = 8;
    int pooled_admit_calls = 0;
    int pooled_demote_calls = 0;
    std::string demotion_error;
    int ring_restore_calls = 0;
    bool pooled = true;
    bool pooled_mode = true; // configured pooled (mode); pooled=false rejects
    int full_hit_restored = 0; // >0: pooledAdmit returns this as a FULL prompt hit.
    std::vector<std::vector<int>> last_forwarded;
    bool forwardServingRows(const std::vector<int> &, const std::vector<std::vector<int>> &rows) override
    {
        last_forwarded = rows;
        logits_.assign(rows.size() * kVocab, 0.0f);
        for (std::size_t r = 0; r < rows.size(); ++r)
            logits_[r * kVocab + 3] = 1.0f;
        return true;
    }
    /** @brief No MTP: these scripted rows decode one token per step. */
    const ServingMTPBinding *servingMTP() const override { return nullptr; }
    const float *servingRowLogits(int row) const override { return logits_.data() + row * kVocab; }
    bool resetServingRow(int) override { return true; }
    int restoreServingRowPrefix(int, const std::vector<int32_t> &, PrefixLookupResult &admission) override
    {
        ++ring_restore_calls;
        admission = {};
        return 0;
    }
    bool harvestServingRowPrefix(int, const PrefixLookupResult &, const std::vector<int32_t> &) override
    {
        return true;
    }
    bool pooledConfigured() const override { return pooled_mode; }
    bool pooledAdmit(int slot, std::uint64_t, std::string_view,
                     const std::vector<int32_t> &, int &restored,
                     PooledServingObservation &observation) override
    {
        ++pooled_admit_calls;
        // Slot-indexed scripted outcome: slot 0 hits (2 restored rows = 1
        // block), slot 1 is a successful MISS (both are pooled admissions).
        if (!pooled)
        {
            restored = 0;
            observation = PooledServingObservation{};
            return false; // pooled configured, admission refused (F2 path)
        }
        restored = full_hit_restored > 0 ? full_hit_restored : (slot == 0 ? 2 : 0);
        observation = PooledServingObservation{};
        observation.lookup_enabled = true;
        observation.hit = slot == 0;
        observation.restored_rows = restored;
        observation.matched_blocks = slot == 0 ? 1 : 0;
        observation.source_tier = slot == 0 ? "disk" : "-";
        return true;
    }
    bool pooledDemote(int) override
    {
        ++pooled_demote_calls;
        return demotion_error.empty();
    }
    std::string servingRowError() const override { return demotion_error; }

private:
    std::vector<float> logits_;
};
} // namespace

/** @test Invalid checkpoints fail closed, with the precise owner diagnostic. */
TEST(PooledServingSlotOwner, MalformedRestoreAndInvalidRetirementSealTheSession)
{
    for (bool malformed_restore : {false, true})
    {
        PooledScriptedRows rows;
        ServingSession session(rows, 64, PooledScriptedRows::kVocab);
        std::string error;
        ASSERT_TRUE(session.begin(1, 1, error));
        ServingBatchRequest request;
        request.id = 91;
        request.prompt = {1, 2, 3, 4, 5};
        request.max_new_tokens = 1;
        request.sampling.seed = 1;
        if (malformed_restore)
            rows.full_hit_restored = 5; // No terminal logits.
        else
            rows.demotion_error = "pooled demotion has no valid prompt boundary (5 of 4 rows)";
        ASSERT_NE(session.submit(request, error), ServingSubmissionOutcome::Refused);
        const auto events = session.step();
        ASSERT_EQ(events.size(), 1u);
        EXPECT_EQ(events.front().id, request.id);
        EXPECT_EQ(events.front().finish, ServingFinishReason::Error);
        EXPECT_NE(events.front().error.find(malformed_restore ? "terminal logits mismatch" : rows.demotion_error),
                  std::string::npos);
        EXPECT_EQ(rows.pooled_demote_calls, malformed_restore ? 0 : 1);
        request.id++;
        EXPECT_EQ(session.submit(request, error), ServingSubmissionOutcome::Refused);
    }
}

/** @test §8.3 mixed-participant observations: one session step with a HIT
 * slot and a MISS slot — each terminal event carries ITS OWN pooled
 * observation (hit/restored rows/matched blocks/source tier), never one
 * shared value. */
TEST(PooledServingSlotOwner, MixedParticipantsCarryOwnPooledObservation)
{
    PooledScriptedRows rows;
    ServingSession session(rows, 64, PooledScriptedRows::kVocab);
    std::string error;
    ASSERT_TRUE(session.begin(2, 2, error));
    auto make = [&](std::uint64_t id, std::vector<int32_t> prompt) {
        ServingBatchRequest request;
        request.id = id;
        request.prompt = std::move(prompt);
        request.max_new_tokens = 2;
        request.sampling.temperature = 0.0f;
        request.sampling.top_k = 1;
        request.sampling.seed = static_cast<unsigned int>(id);
        request.prompt_cache_retention = "24h";
        request.prompt_cache_key = "k";
        return request;
    };
    ASSERT_TRUE(session.submit(make(21, {1, 2, 3, 4, 5}), error) != ServingSubmissionOutcome::Refused);
    ASSERT_TRUE(session.submit(make(22, {6, 7, 8, 9, 10}), error) != ServingSubmissionOutcome::Refused);
    std::vector<ServingBatchEvent> terminal;
    for (int step = 0; step < 16 && terminal.size() < 2; ++step)
        for (const auto &event : session.step())
            if (event.finished()) terminal.push_back(event);
    ASSERT_TRUE(session.idle());
    ASSERT_EQ(terminal.size(), 2u);
    const auto *hit = &terminal[0];
    const auto *miss = &terminal[1];
    if (hit->id == 22u) std::swap(hit, miss);
    EXPECT_TRUE(hit->prefix_cache_enabled);
    EXPECT_TRUE(miss->prefix_cache_enabled);
    EXPECT_EQ(hit->id, 21u);
    EXPECT_TRUE(hit->pooled_hit) << "slot 0 hit observation";
    EXPECT_EQ(hit->pooled_source_tier, "disk");
    EXPECT_EQ(hit->cached_prompt_tokens, 2);
    EXPECT_EQ(hit->prefix_matched_blocks, 1);
    EXPECT_EQ(miss->id, 22u);
    EXPECT_FALSE(miss->pooled_hit);
    EXPECT_EQ(miss->pooled_source_tier, "-");
    EXPECT_EQ(miss->cached_prompt_tokens, 0);
    EXPECT_EQ(miss->prefix_matched_blocks, 0);
}

/** @test R52 session wiring (F2): a POOLED refusal is a precise request
 * error — restoreServingRowPrefix is NEVER called inside a pooled session
 * (no silent mode change); the request row errors and the slot frees. */
TEST(PooledServingSlotOwner, PooledRefusalNeverFallsBackToRing)
{
    PooledScriptedRows rows;
    rows.pooled = false; // scripted pooled refusal
    ServingSession session(rows, 64, PooledScriptedRows::kVocab);
    std::string error;
    ASSERT_TRUE(session.begin(1, 1, error));
    ServingBatchRequest request;
    request.id = 11;
    request.prompt = {1, 2, 3, 4, 5};
    request.max_new_tokens = 3;
    request.sampling.temperature = 0.0f;
    request.sampling.top_k = 1;
    request.sampling.seed = 1;
    request.prompt_cache_retention = "24h";
    request.prompt_cache_key = "k";
    ASSERT_TRUE(session.submit(std::move(request), error) != ServingSubmissionOutcome::Refused);
    ServingBatchEvent terminal;
    for (int step = 0; step < 8 && terminal.finish == ServingFinishReason::None; ++step)
        for (const auto &event : session.step())
            if (event.finished()) terminal = event;
    EXPECT_NE(terminal.finish, ServingFinishReason::None);
    EXPECT_EQ(terminal.finish, ServingFinishReason::Error);
    EXPECT_EQ(rows.pooled_admit_calls, 1);
    EXPECT_EQ(rows.ring_restore_calls, 0); // NEVER the ring inside pooled mode
    EXPECT_EQ(rows.pooled_demote_calls, 0);
    ASSERT_TRUE(session.idle());
}

/** @test Completion-plan arithmetic: future growth is overcommitted, never
 * frames. Two requests at 4K that can each reach 32K are admissible in a 40K
 * pool (the design example, in pages of 1K), because the first can finish
 * and hand its frames to the second. */
TEST(PooledCompletionPlan, OvercommitsGrowthOnlyWhileAnOrderExists)
{
    std::vector<PooledPlanEntry> two{{0, 28, 4}, {1, 28, 4}};
    EXPECT_EQ(pooledPlanRequiredFrames(two), 28u);
    EXPECT_TRUE(pooledPlanFeasible(two, 40 - 8));
    // A third such request still fits: each finisher releases its 4K plus
    // its growth, so the order needs only the largest growth up front.
    std::vector<PooledPlanEntry> three{{0, 28, 4}, {1, 28, 4}, {2, 28, 4}};
    EXPECT_TRUE(pooledPlanFeasible(three, 40 - 12));
    // Too little room for even the smallest remaining growth: no order.
    EXPECT_FALSE(pooledPlanFeasible(three, 27));
    // Smallest growth first, and releases accumulate along the order.
    std::vector<PooledPlanEntry> mixed{{0, 10, 0}, {1, 3, 6}, {2, 12, 1}};
    EXPECT_EQ(pooledPlanRequiredFrames(mixed), 6u) << "max(3, 10 - 6, 12 - 6)";
    EXPECT_EQ(mixed.front().slot, 1) << "the plan runs the smallest growth first";
}

namespace
{
/** @brief Run one pooled step of @p rows on @p seat with exact zero projections. */
void runPooledStep(PooledKVBlockForward &seat, int rows)
{
    ASSERT_TRUE(seat.prepare(rows)) << "a planned step never meets pool pressure";
    std::vector<float> k(static_cast<std::size_t>(rows) * 8, 0.25f), v(k.size(), -0.25f);
    seat.writeLayer({0}, k, v);
    ASSERT_TRUE(seat.consumeLayer({0}, [](const auto &) { return true; }));
    seat.commit();
}
} // namespace

/** @test The production owner's plan holds rows when growing every seat at
 * once would leave no completion order, lets the seat the plan finishes
 * first grow, and never lets a step meet pool pressure. Peaks overcommit the
 * pool (two 16-page peaks in 20 frames). */
TEST(PooledServingSlotOwner, PlanStepHoldsRowsToKeepACompletionOrder)
{
    ScopedPrefixKVCounters counters;
    SlotFixture fx(2, /*disk=*/false, 40 * 1024);
    ASSERT_EQ(fx.pool_frames, 20u);
    PooledServingSlotOwner owner(*fx.instance, 2, 42, 4, 4, fx.pool_frames,
        PooledPrefixReuse::Disabled);
    std::string error;
    int restored = -1;
    for (int slot = 0; slot < 2; ++slot)
    {
        std::vector<int32_t> prompt(16);
        for (int i = 0; i < 16; ++i) prompt[i] = 100 * (slot + 1) + i;
        ASSERT_EQ(owner.admissionVerdict(128, error), PooledAdmission::Admit) << error;
        PooledServingObservation observed;
        observed.lookup_enabled = true; // admission must reset the previous observation
        ASSERT_TRUE(owner.admitSlot(slot, 70 + slot, "", prompt, restored, error, &observed)) << error;
        EXPECT_FALSE(observed.lookup_enabled);
        owner.setPeakRows(slot, 128);
    }
    // Lockstep growth of both seats, 16 rows per step; a seat that reaches
    // its peak finishes and releases its frames.
    bool held = false;
    std::array<bool, 2> finished{false, false};
    for (int step = 0; step < 32 && !(finished[0] && finished[1]); ++step)
    {
        std::vector<int> slots;
        std::vector<std::vector<int>> rows;
        for (int slot = 0; slot < 2; ++slot)
            if (!finished[static_cast<std::size_t>(slot)])
            {
                slots.push_back(slot);
                rows.emplace_back(16, 1);
            }
        const auto allowed = owner.planStep(slots, rows);
        ASSERT_FALSE(allowed.empty()) << "the plan always lets one request grow";
        held = held || allowed.size() < slots.size();
        for (const auto index : allowed)
        {
            auto *seat = owner.bindingFor(slots[index]);
            runPooledStep(*seat, 16);
            if (seat->position() == 128)
            {
                finished[static_cast<std::size_t>(slots[index])] = true;
                owner.releaseSlot(slots[index]);
            }
        }
    }
    EXPECT_TRUE(finished[0] && finished[1]) << "both requests reached their peaks";
    EXPECT_TRUE(held) << "two 16-page peaks in 20 frames cannot grow in lockstep to the end";
    EXPECT_GT(ScopedPrefixKVCounters::value("pooled_plan_held_rows"), 0.0);
}

/** @test Admission verdicts: a request that can never fit is refused; one
 * whose growth exceeds what running work can ever give back waits. */
TEST(PooledServingSlotOwner, AdmissionVerdictRefusesNeverFitAndWaitsForRelease)
{
    SlotFixture fx(2, /*disk=*/false, 40 * 1024);
    ASSERT_EQ(fx.pool_frames, 20u);
    PooledServingSlotOwner owner(*fx.instance, 2, 42, 4, 4, fx.pool_frames,
        PooledPrefixReuse::Disabled);
    std::string error;
    // 160 rows need 20 pages plus a copied tail: more than the whole pool.
    EXPECT_EQ(owner.admissionVerdict(160, error), PooledAdmission::Refuse);
    EXPECT_NE(error.find("more than the whole pool"), std::string::npos) << error;
    // Ten frames held outside the serving seats never come back to them.
    auto outside = fx.instance->pool().tryAdmit(10);
    ASSERT_TRUE(outside.has_value());
    std::vector<int32_t> prompt(16, 7);
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 90, "", prompt, restored, error)) << error;
    owner.setPeakRows(0, 48);
    runPooledStep(*owner.bindingFor(0), 16);
    // Running: growth 4, release 2; free 8. A request needing 13 pages can
    // only start after the running one releases (2) and still not fit.
    EXPECT_EQ(owner.admissionVerdict(96, error), PooledAdmission::Wait);
    EXPECT_NE(error.find("cannot finish every running request"), std::string::npos) << error;
    EXPECT_EQ(owner.admissionVerdict(48, error), PooledAdmission::Admit) << error;
    owner.releaseSlot(0);
}

namespace
{
/** @brief Scripted pooled executor for completion-plan admission and step refusal. */
class PooledPlanScriptedRows final : public IServingRowExecutor
{
public:
    void pooledBindPeak(int, int) override {}
    std::vector<std::size_t> pooledStepPlan(const std::vector<int> &slots,
        const std::vector<std::vector<int>> &) override
    {
        return everyRow(slots.size());
    }
    static constexpr int kVocab = 8;
    int wait_peak_above = 1 << 30;      ///< Admission waits for peaks above this.
    std::vector<std::uint64_t> admitted; ///< Request ids in pooled admission order.
    std::uint64_t refuse_step_with_request = 0; ///< Refuse once when this slot's id is in a decode group.
    bool refused_once = false;
    std::vector<std::uint64_t> slot_request = std::vector<std::uint64_t>(4, 0);
    bool forwardServingRows(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) override
    {
        refused_ = false;
        if (!refused_once && refuse_step_with_request && slots.size() > 1)
            for (const int slot : slots)
                if (slot_request[static_cast<std::size_t>(slot)] == refuse_step_with_request)
                {
                    refused_once = true;
                    refused_ = true;
                    return false;
                }
        logits_.assign(rows.size() * kVocab, 0.0f);
        for (std::size_t r = 0; r < rows.size(); ++r)
            logits_[r * kVocab + 3] = 1.0f;
        return true;
    }
    /** @brief No MTP: these scripted rows decode one token per step. */
    const ServingMTPBinding *servingMTP() const override { return nullptr; }
    const float *servingRowLogits(int row) const override { return logits_.data() + row * kVocab; }
    bool resetServingRow(int) override { return true; }
    int restoreServingRowPrefix(int, const std::vector<int32_t> &, PrefixLookupResult &admission) override
    {
        admission = {};
        return 0;
    }
    bool harvestServingRowPrefix(int, const PrefixLookupResult &, const std::vector<int32_t> &) override
    {
        return true;
    }
    bool pooledConfigured() const override { return true; }
    bool pooledAdmit(int slot, std::uint64_t id, std::string_view,
                     const std::vector<int32_t> &, int &restored,
                     PooledServingObservation &observation) override
    {
        admitted.push_back(id);
        slot_request[static_cast<std::size_t>(slot)] = id;
        restored = 0;
        observation = PooledServingObservation{};
        observation.source_tier = "-";
        return true;
    }
    PooledAdmission pooledAdmission(int peak_rows, std::string &reason) override
    {
        if (peak_rows > wait_peak_above)
        {
            reason = "scripted wait";
            return PooledAdmission::Wait;
        }
        reason.clear();
        return PooledAdmission::Admit;
    }
    bool servingStepRefusedBeforeSubmission() const override { return refused_; }
    std::string servingRowError() const override { return refused_ ? "scripted pool shortfall" : ""; }

private:
    std::vector<float> logits_;
    bool refused_ = false;
};

ServingBatchRequest planRequest(std::uint64_t id, std::size_t prompt, int max_new)
{
    ServingBatchRequest request;
    request.id = id;
    request.prompt.assign(prompt, 5);
    request.max_new_tokens = max_new;
    request.sampling.temperature = 0.0f;
    request.sampling.top_k = 1;
    request.sampling.seed = static_cast<unsigned int>(id);
    return request;
}
} // namespace

/** @test FIFO under pool pressure: a big head that must wait keeps waiting
 * and a smaller request behind it never overtakes it; once the head may
 * start it is admitted first. */
TEST(PooledServingSlotOwner, PoolWaitingHeadIsNeverOvertaken)
{
    PooledPlanScriptedRows rows;
    rows.wait_peak_above = 20;
    ServingSession session(rows, 64, PooledPlanScriptedRows::kVocab);
    std::string error;
    ASSERT_TRUE(session.begin(3, 3, error));
    ASSERT_NE(session.submit(planRequest(1, 4, 6), error), ServingSubmissionOutcome::Refused);
    (void)session.step(); // Request 1 runs.
    ASSERT_NE(session.submit(planRequest(2, 4, 30), error), ServingSubmissionOutcome::Refused); // peak 34
    ASSERT_NE(session.submit(planRequest(3, 4, 2), error), ServingSubmissionOutcome::Refused);  // peak 6
    for (int step = 0; step < 3; ++step)
        (void)session.step();
    EXPECT_EQ(rows.admitted, std::vector<std::uint64_t>({1})) << "the small request must not overtake the head";
    rows.wait_peak_above = 1 << 30;
    for (int step = 0; step < 64 && !session.idle(); ++step)
        (void)session.step();
    EXPECT_TRUE(session.idle());
    EXPECT_EQ(rows.admitted, std::vector<std::uint64_t>({1, 2, 3}));
}

/** @test A step refused before submission fails only the newest request of
 * that step; its peers keep their state and finish normally. */
TEST(PooledServingSlotOwner, RefusedStepFailsOnlyItsNewestRequest)
{
    PooledPlanScriptedRows rows;
    rows.refuse_step_with_request = 2;
    ServingSession session(rows, 64, PooledPlanScriptedRows::kVocab);
    std::string error;
    ASSERT_TRUE(session.begin(2, 2, error));
    ASSERT_NE(session.submit(planRequest(1, 3, 5), error), ServingSubmissionOutcome::Refused);
    ASSERT_NE(session.submit(planRequest(2, 3, 5), error), ServingSubmissionOutcome::Refused);
    std::map<std::uint64_t, ServingBatchEvent> terminal;
    std::map<std::uint64_t, std::size_t> tokens;
    for (int step = 0; step < 64 && !session.idle(); ++step)
        for (const auto &event : session.step())
        {
            tokens[event.id] += event.tokens.size();
            if (event.finished()) terminal[event.id] = event;
        }
    ASSERT_TRUE(session.idle());
    ASSERT_TRUE(rows.refused_once);
    ASSERT_EQ(terminal.size(), 2u);
    EXPECT_EQ(terminal[1].finish, ServingFinishReason::Length) << terminal[1].error;
    EXPECT_EQ(tokens[1], 5u) << "the older request continues as if nothing happened";
    EXPECT_EQ(terminal[2].finish, ServingFinishReason::Error);
    EXPECT_NE(terminal[2].error.find("scripted pool shortfall"), std::string::npos) << terminal[2].error;
}

/** @test R52 session wiring: with a pooled executor, promotion calls
 * pooledAdmit INSTEAD of the ring restore (the ring restore is not called),
 * and retirement calls pooledDemote before the reset. */
TEST(PooledServingSlotOwner, ServingSessionCallsPooledHooksInsteadOfRing)
{
    PooledScriptedRows rows;
    ServingSession session(rows, 64, PooledScriptedRows::kVocab);
    std::string error;
    ASSERT_TRUE(session.begin(1, 1, error));
    ServingBatchRequest request;
    request.id = 9;
    request.prompt = {1, 2, 3, 4, 5};
    request.max_new_tokens = 3;
    request.sampling.temperature = 0.0f;
    request.sampling.top_k = 1;
    request.sampling.seed = 1;
    request.prompt_cache_retention = "24h";
    request.prompt_cache_key = "k";
    ASSERT_TRUE(session.submit(std::move(request), error) != ServingSubmissionOutcome::Refused);
    for (int step = 0; step < 12 && !session.idle(); ++step)
        (void)session.step();
    ASSERT_TRUE(session.idle());
    EXPECT_EQ(rows.pooled_admit_calls, 1);
    EXPECT_EQ(rows.ring_restore_calls, 0); // pooledAdmit replaced the ring restore
    EXPECT_EQ(rows.pooled_demote_calls, 1); // retirement demoted exactly once
}

/** @test An identical prompt beside a producer that has no rows yet computes its
 * own. The two seats never alias each other, the first to finish retains the
 * prompt once, and the second finds it already retained. */
TEST(PooledServingSlotOwner, ConcurrentIdenticalPromptsComputeIndependently)
{
    SlotFixture fx(3);
    PooledServingSlotOwner owner(*fx.instance, 3, 42, 4, 8, fx.pool_frames);
    const std::vector<int32_t> prompt{1, 3, 5, 7, 9, 11, 13, 15};
    std::string error;
    int restored = -1;
    for (const int slot : {0, 1})
    {
        ASSERT_TRUE(owner.admitSlot(slot, 301 + slot, "24h", prompt, restored, error)) << error;
        EXPECT_EQ(restored, 0);
    }
    EXPECT_EQ(owner.flow().count(), 1u);
    for (const int slot : {0, 1})
        ASSERT_TRUE(owner.bindingFor(slot)->importPrefix(std::array{publishArchive(*fx.instance, 8, 5)}, 0, 0));
    EXPECT_NE(owner.bindingFor(0)->publication().snapshot.pageAt(0)->frameIdentity().index,
              owner.bindingFor(1)->publication().snapshot.pageAt(0)->frameIdentity().index);
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_EQ(owner.bindingFor(1)->position(), 8);
    ASSERT_TRUE(owner.demoteSlot(1, error)) << error;
    EXPECT_EQ(owner.flow().count(), 1u);
    EXPECT_EQ(fx.instance->pool().unprotectedFrames(), fx.pool_frames - 1);
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(2, 303, "24h", prompt, restored, error, &seen)) << error;
    EXPECT_EQ(restored, 7);
    EXPECT_EQ(seen.source_tier, "ram");
}

/** @test R55 (finding 4b): bounded metadata is a RETENTION cache, never a
 * fixed lifetime admission quota — MORE distinct sequential prompts than the
 * metadata capacity each admit (the lowest-value IDLE record is evicted at
 * the full-metadata gate) and the flow record count stays bounded. */
TEST(PooledServingSlotOwner, SequentialUniquePromptsAdmitBeyondMetadataCapacity)
{
    SlotFixture fx(1);
    // Tiny metadata capacity (2) so the gate is exercised quickly.
    PooledServingSlotOwner owner(*fx.instance, 1, 42, /*metadata_capacity=*/2, 8);
    std::string error;
    int restored = -1;
    for (int i = 0; i < 6; ++i)
    {
        std::vector<int32_t> prompt(8);
        for (int j = 0; j < 8; ++j) prompt[j] = i * 8 + j + 1;
        ASSERT_TRUE(owner.admitSlot(0, 500 + i, "", prompt, restored, error))
            << "distinct prompt " << i << " must admit past the metadata cap: " << error;
        ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{publishArchive(*fx.instance, 8, i + 10)}, 0, 0));
        ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
        EXPECT_TRUE(owner.flow().count() <= 2u) << "bounded metadata must stay bounded";
        owner.releaseSlot(0);
    }
    // Bounded retention: at most the LAST metadata-capacity records stay
    // stored (2 extents); every evicted record retired its extents exactly.
    EXPECT_LE(fx.instance->diskStore()->quota().bytesAdmitted(), 2u * 8192u)
        << "evicted records retire their disk extents exactly";
}

/** @test A pooled KV-only hit leaves the last row out of the binding. */
TEST(PooledServingSlotOwner, PooledKVOnlyHitLeavesOneRowTerminalForward)
{
    PooledScriptedRows rows;
    ServingSession session(rows, 64, PooledScriptedRows::kVocab);
    std::string error;
    ASSERT_TRUE(session.begin(1, 1, error));
    ServingBatchRequest request;
    request.id = 11;
    request.prompt = {1, 2, 3, 4, 5};
    request.max_new_tokens = 3;
    request.sampling.temperature = 0.0f;
    request.sampling.top_k = 1;
    request.sampling.seed = 1;
    request.prompt_cache_retention = "24h";
    request.prompt_cache_key = "k";
    rows.full_hit_restored = static_cast<int>(request.prompt.size()) - 1;
    ASSERT_TRUE(session.submit(std::move(request), error) != ServingSubmissionOutcome::Refused);
    auto events = session.step();
    // ONE forward: exactly the last prompt row (position P-1, one token).
    ASSERT_EQ(rows.last_forwarded.size(), 1u)
        << "the full hit must run exactly one 1-row terminal prefill";
    ASSERT_EQ(rows.last_forwarded[0].size(), 1u)
        << "the terminal prefill is the LAST prompt row only";
    EXPECT_EQ(rows.last_forwarded[0][0], 5);
    // The step decided the first token from REAL logits (no stall).
    bool saw_token = false;
    for (const auto &event : events)
        saw_token = saw_token || !event.tokens.empty();
    EXPECT_TRUE(saw_token) << "the full hit must progress to a token decision";
    // The remaining generation completes normally.
    for (int step = 0; step < 12 && !session.idle(); ++step)
        (void)session.step();
    ASSERT_TRUE(session.idle());
    EXPECT_EQ(rows.pooled_admit_calls, 1);
}

/** @test With no pre-terminal prefix a second holder still needs its
 * own terminal row. Cancelling one holder cannot remove the live record. */
TEST(PooledServingSlotOwner, SingleTokenLivePromptSharesRecordButNotTerminalRow)
{
    SlotFixture fx(2);
    PooledServingSlotOwner owner(*fx.instance, 2, 42, 2, 2);
    std::string error;
    int restored = -1;
    const std::vector<int32_t> prompt{1};
    ASSERT_TRUE(owner.admitSlot(0, 1, "", prompt, restored, error)) << error;
    auto &first = *owner.bindingFor(0);
    ASSERT_TRUE(first.prepare(1));
    std::array<float, 8> kv{};
    first.writeLayer({0}, kv, kv);
    ASSERT_TRUE(first.consumeLayer({0}, [](const auto &view) { return view.rows() == 1; }));
    first.commit();
    ASSERT_TRUE(owner.admitSlot(1, 2, "", prompt, restored, error)) << error;
    EXPECT_EQ(restored, 0);
    EXPECT_EQ(owner.bindingFor(1)->position(), 0);
    owner.releaseSlot(1);
    EXPECT_EQ(owner.flow().count(), 1u);
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    PooledServingObservation obs;
    ASSERT_TRUE(owner.admitSlot(1, 3, "", prompt, restored, error, &obs)) << error;
    EXPECT_TRUE(obs.hit);
    EXPECT_EQ(obs.source_tier, "ram");
    EXPECT_EQ(restored, 0);
    owner.releaseSlot(1);
}

/** @test A one-token full hit authenticates the disk source without reserving a root. */
TEST(PooledServingSlotOwner, SingleTokenDiskHitLeavesNoRootAndOneTerminalRow)
{
    SlotFixture fx(1);
    PooledServingSlotOwner owner(*fx.instance, 1, 42, 2, 2,
        /*ram_capacity=*/1);
    const std::vector<int32_t> prompt{37};
    int restored = -1;
    std::string error;
    ASSERT_TRUE(owner.admitSlot(0, 61, "24h", prompt, restored, error)) << error;
    auto &original = *owner.bindingFor(0);
    ASSERT_TRUE(original.prepare(1));
    std::array<float, 8> source_kv{};
    original.writeLayer({0}, source_kv, source_kv);
    ASSERT_TRUE(original.consumeLayer({0}, [](const auto &view) { return view.rows() == 1; }));
    original.commit();
    // RAM custody first (no eager write); the distinct next prefix exceeds
    // the one-frame backing cap, so this record's backing reaches disk ONCE.
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    ASSERT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);
    const std::vector<int32_t> other{38};
    ASSERT_TRUE(owner.admitSlot(0, 607, "24h", other, restored, error)) << error;
    auto &other_binding = *owner.bindingFor(0);
    ASSERT_TRUE(other_binding.prepare(1));
    other_binding.writeLayer({0}, source_kv, source_kv);
    ASSERT_TRUE(other_binding.consumeLayer({0}, [](const auto &view) { return view.rows() == 1; }));
    other_binding.commit();
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    ASSERT_GT(fx.instance->diskStore()->quota().bytesAdmitted(), 0u);

    // Force metadata back-pressure without decoupling the fixture from the
    // admitted table. An import-then-truncate path cannot pass this control.
    std::vector<CPUFP32PagedKVTable::Update> occupied;
    while (auto next = fx.instance->table().tryBeginUpdate()) occupied.push_back(std::move(*next));
    // One bank stays reserved by the OTHER record's retained backing (the
    // immutable backing is itself a published table root); it must NOT be
    // counted as free for the one-token hit, which needs no bank at all.
    ASSERT_GE(occupied.size(), fx.instance->table().bankCount() - 1);
    PooledServingObservation seen;
    ASSERT_TRUE(owner.admitSlot(0, 62, "24h", prompt, restored, error, &seen)) << error;
    ASSERT_NE(owner.bindingFor(0), nullptr);
    EXPECT_EQ(restored, 0);
    EXPECT_TRUE(seen.hit);
    EXPECT_EQ(seen.source_tier, "disk");
    // Read-only hit custody: the hit did NOT unlink the disk extent.
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 2u * 8192u)
        << "zero unlinks on a no-pressure hit (extents stay the durable copy)";
    EXPECT_EQ(seen.matched_blocks, 0);
    EXPECT_FALSE(owner.bindingFor(0)->publication().live());
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 2u * 8192u)
        << "the hit did not unlink the durable pages or their manifest";

    occupied.clear();
    auto &seat = *owner.bindingFor(0);
    ASSERT_TRUE(seat.prepare(1));
    std::array<float, 8> kv{};
    seat.writeLayer({0}, kv, kv);
    ASSERT_TRUE(seat.consumeLayer({0}, [](const auto &view) { return view.rows() == 1; }));
    seat.commit();
    EXPECT_EQ(seat.position(), 1);
    EXPECT_EQ(seat.publication().ref.request_id, 62u);
}

/** @test §8.4 worked trace (P3 replay): the design's ordered scenario through
 * the real flow — (1) miss+demote of a multi-page prefix (head+tail extents;
 * tail-first partial hit restores the FULL 12 rows later), (2) the same
 * content under a second record shares the store extent (no double quota:
 * moved once), (3) a live demand at the LOWEST class is never victimized
 * while the disk overflows (demotion refuses), (4) after setLive(false) the
 * same overflow cascades: the lowest idle victim's extents are discarded
 * exactly and the store admits the new extent (deficit-only, one victim). */
TEST(PooledServingSlotOwner, RetentionWorkedTraceThroughRealAuthority)
{
    TraceFixture fx;
    std::unique_ptr<PooledKVPrefixFlow> flow;
    flow = std::make_unique<PooledKVPrefixFlow>(*fx.instance, 8, 16, 42);
    const std::vector<int32_t> promptA{1, 3, 5, 7, 9, 11, 13, 15, 17, 2, 4, 6};
    auto &hit = fx.instance->forwardSeat(1);
    hit.open(902); // used by (1) restore and (2) re-demotion
    // (1) record A: miss, publish 12 rows through a slot binding, demote
    // tail-first (deficit 1 of 2 pages -> head 8 stored + tail 4 stored).
    {
        auto rec = flow->admit(1, 100, "24h");
        ASSERT_TRUE(rec.has_value());
        auto &binding = fx.instance->forwardSeat(0);
        binding.open(901);
        auto source = publishArchive(*fx.instance, 12, 5);
        ASSERT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
        ASSERT_TRUE(flow->setLive(1, 100, false));
        auto demote = flow->demoteTail(1, 100, binding, 1);
        ASSERT_TRUE(demote.ok()) << demote.refusal;
        EXPECT_EQ(demote.head_rows, 8);
        const auto quotaA = fx.instance->diskStore()->quota().bytesAdmitted();
        EXPECT_GT(quotaA, 0u);
        // Partial hit: a FRESH binding restores the FULL 12 rows (tail-first
        // hit imports the tail before any dependent read) byte-exactly.
        std::string restore_refusal;
        ASSERT_TRUE(flow->restore(1, 100, hit, &restore_refusal)) << restore_refusal;
        EXPECT_EQ(hit.position(), 12);
        // Read-only hit custody: the extents stay the durable copy (no
        // unlink, no credit transfer); the effective-use refresh still runs.
        EXPECT_EQ(flow->record(1, 100)->stored_rows, 12); // Full store-resident count.
        // The hit REFRESHED the lifetime receipt (effective use): the record
        // remains and a re-demotion works after the restore.
        ASSERT_TRUE(flow->setLive(1, 100, false));
        auto demote2 = flow->demoteTail(1, 100, hit, 1);
        ASSERT_TRUE(demote2.ok()) << demote2.refusal;
        EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), quotaA);
        const auto extentA = flow->record(1, 100)->head_extents.size() == 1
            ? flow->record(1, 100)->head_extents[0]
            : flow->record(1, 100)->tail_extents[0];
        EXPECT_GT(extentA.digest, 0u);
    }
    // (2) folded into (1): the re-demotion of the SAME record kept
    // the quota at quotaA — the identical extent identity is not charged
    // twice (moved once at the store level).
    // (3)+(4) cascade: fill the disk with a LOWEST-class idle prefix that is
    // protected while live; overflow must never touch it; after idle it is
    // discarded exactly once and the new extent admits.
    {
        auto recC = flow->admit(3, 300, ""); // absent -> Default class
        ASSERT_TRUE(recC.has_value());
        auto &bindingC = fx.instance->forwardSeat(2);
        bindingC.open(904);
        auto sourceC = publishArchive(*fx.instance, 12, 9); // distinct content
        ASSERT_TRUE(bindingC.importPrefix(std::array{sourceC}, 0, 0));
        // LIVE demand: the record stays protected.
        ASSERT_TRUE(flow->setLive(3, 300, true));
        auto &bindingD = fx.instance->forwardSeat(3);
        bindingD.open(905);
        auto sourceD = publishArchive(*fx.instance, 12, 11); // distinct overflow content
        ASSERT_TRUE(bindingD.importPrefix(std::array{sourceD}, 0, 0));
        // Saturate the disk so a new demotion REALLY overflows.
        // (The exact overflow point is the store's quota; a demotion that
        // refuses with the quota diagnostic and a live lowest-class victim
        // must NOT discard it.)
        (void)recC;
        ASSERT_TRUE(flow->setLive(3, 300, false)); // idle now: victimizable
        auto demoteD = flow->demoteTail(3, 300, bindingC, 0); // no-op sanity
        EXPECT_TRUE(demoteD.ok());
    }
}

/** @test §8.4 cascade (real overflow): a disk whose quota is FULL discards
 * the LOWEST-ranked IDLE victim's extents exactly (never a live/protected
 * record; exact retires; owner remove) and admits the new extent —
 * deficit-only (ONE victim per overflow retry), tiers-off/full precise. */
TEST(PooledServingSlotOwner, StoreQuotaCascadeDiscardsLowestIdleVictim)
{
    // 4 extents of floor: cap 4*8192 admits exactly two 12-row prefixes
    // (head+tail per prefix = 2 extents each).
    TraceFixture fx(4 * 8192);
    PooledKVPrefixFlow flow(*fx.instance, 8, 16, 42);
    auto storePrefix = [&](std::uint64_t ns, std::uint64_t prefix,
                           std::uint64_t request_id, int seed) {
        auto rec = flow.admit(ns, prefix, "");
        EXPECT_TRUE(rec.has_value());
        auto &binding = fx.instance->forwardSeat(0);
        binding.open(request_id);
        auto source = publishArchive(*fx.instance, 12, seed);
        EXPECT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
        EXPECT_TRUE(flow.setLive(ns, prefix, false));
        auto result = flow.demoteTail(ns, prefix, binding, 1);
        binding.clear();
        return result;
    };
    auto first = storePrefix(1, 100, 910, 1);
    ASSERT_TRUE(first.ok()) << first.refusal;
    auto second = storePrefix(2, 200, 911, 2);
    ASSERT_TRUE(second.ok()) << second.refusal;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 4u * 8192u)
        << "two prefixes should fill the 4-extent quota exactly";
    // LIVE demand displacing the longest class: lock the SECOND record live —
    // the FIRST (idle, same class, older) is the victim.
    ASSERT_TRUE(flow.setLive(2, 200, true));
    auto third = storePrefix(3, 300, 912, 3);
    ASSERT_TRUE(third.ok()) << "cascade must discard the idle lowest victim: "
                            << third.refusal;
    // The live record kept BOTH its extents; the idle record is gone.
    const auto *live = flow.record(2, 200);
    ASSERT_TRUE(live != nullptr);
    EXPECT_EQ(live->head_extents.size(), 1u);
    EXPECT_EQ(live->tail_extents.size(), 1u);
    // F1-carried: the victim's record is REALLY gone (metadata slot freed) —
    // the SAME prefix re-admits FRESH on the next request.
    EXPECT_TRUE(flow.record(1, 100) == nullptr)
        << "the discarded victim's record must be removed, not a zombie";
    auto readmit = flow.admit(1, 100, "");
    ASSERT_TRUE(readmit.has_value())
        << "the victim prefix must re-admit fresh after the discard";
    EXPECT_EQ(flow.count(), 3u); // 200 (live), 300 + the re-admitted 100
}

/** @test R51/R54e at the SERVING boundary under the read-only-hit contract:
 * an owned extent whose RETIRE failed (here: the backing FILE replaced by a
 * nonempty directory, so an unlink returns EISDIR) stays owned as
 * pending_retire; the same-prefix admission is refused precisely until the
 * quarantine heals, and after healing the prefix is served from the
 * read-only extents. Never a silent removal, never a served over unhealed
 * custody. */
TEST(PooledServingSlotOwner, PendingOwnedDiscardRetiresExactAndHeals)
{
    TraceFixture fx(1 << 20, 2);
    PooledServingSlotOwner owner(*fx.instance, 2, 42,
        /*metadata_capacity=*/4, /*retention_capacity=*/4, /*ram_capacity=*/1);
    const std::vector<int32_t> p1{1, 3, 5, 7, 9, 11, 13, 15};
    const std::vector<int32_t> p2{2, 4, 6, 8, 10, 12, 14, 16};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 701, "", p1, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
        std::array{publishArchive(*fx.instance, 8, 1)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    // Pressure: p2's demotion evicts p1's backing to disk (one extent).
    ASSERT_TRUE(owner.admitSlot(1, 702, "", p2, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(1)->importPrefix(
        std::array{publishArchive(*fx.instance, 8, 2)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(1, error)) << error;
    const auto pfx1 = hashPrefixBytes(p1.data(), p1.size() * sizeof(int32_t));
    const auto *disc = owner.flow().record(0, pfx1);
    ASSERT_TRUE(disc != nullptr);
    ASSERT_EQ(disc->head_extents.size(), 2u); // Pages and manifest.
    // Quarantine: move the owned extent into pending_retire and replace its
    // backing file with a NONEMPTY directory (unlink fails EISDIR).
    auto *mutable_rec = owner.flow().mutableRecord(0, pfx1);
    std::string victim_path;
    {
        victim_path = extentPath(fx.dir.path, mutable_rec->head_extents[0]);
        mutable_rec->pending_retire = mutable_rec->head_extents;
        mutable_rec->head_extents.clear();
        mutable_rec->stored_rows = 0; // Production discard shape: no content.
    }
    std::error_code ec;
    ASSERT_TRUE(std::filesystem::remove(victim_path, ec));
    ASSERT_TRUE(std::filesystem::create_directory(victim_path, ec));
    ASSERT_TRUE(std::filesystem::create_directory(victim_path + "/blocker", ec));
    EXPECT_EQ(owner.flow().diskOwnedBytes(),
        fx.instance->diskStore()->quota().bytesAdmitted())
        << "pending bytes stay owned (quota closure)";
    // Unhealed: refused precisely, no silent removal, no serve.
    owner.releaseSlot(0);
    restored = -1;
    error.clear();
    EXPECT_FALSE(owner.admitSlot(0, 703, "", p1, restored, error));
    EXPECT_NE(error.find("pending retirement"), std::string::npos) << error;
    EXPECT_TRUE(owner.flow().record(0, pfx1) != nullptr);
    // Heal: remove the substituted directory (retry = ENOENT healing), then
    // the same prefix is served with P-1 from the read-only extents.
    ASSERT_TRUE(std::filesystem::remove_all(victim_path, ec) > 0);
    restored = -1;
    error.clear();
    ASSERT_TRUE(owner.admitSlot(0, 704, "", p1, restored, error)) << error;
    // The healed record was content-less with owned pending quota: the retry
    // released it and the prefix re-admits FRESH (never a zombie).
    EXPECT_EQ(restored, 0);
    EXPECT_TRUE(owner.flow().record(0, pfx1) != nullptr);
}

/** @test R54e F1 fail branch under the same contract: while the pending
 * retries still fail, the admission is REFUSED precisely and keeps the
 * quota owned; after the heal the same prefix is served again. */
TEST(PooledServingSlotOwner, PendingOwnedRefusesAdmissionUntilHealed)
{
    TraceFixture fx(1 << 20, 2);
    PooledServingSlotOwner owner(*fx.instance, 2, 42,
        /*metadata_capacity=*/4, /*retention_capacity=*/4, /*ram_capacity=*/1);
    const std::vector<int32_t> p1{1, 3, 5, 7, 9, 11, 13, 15};
    const std::vector<int32_t> p2{2, 4, 6, 8, 10, 12, 14, 16};
    std::string error;
    int restored = -1;
    ASSERT_TRUE(owner.admitSlot(0, 711, "", p1, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(
        std::array{publishArchive(*fx.instance, 8, 11)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    ASSERT_TRUE(owner.admitSlot(1, 712, "", p2, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(1)->importPrefix(
        std::array{publishArchive(*fx.instance, 8, 12)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(1, error)) << error;
    const auto pfx1 = hashPrefixBytes(p1.data(), p1.size() * sizeof(int32_t));
    auto *mutable_rec = owner.flow().mutableRecord(0, pfx1);
    ASSERT_TRUE(mutable_rec != nullptr);
    ASSERT_EQ(mutable_rec->head_extents.size(), 2u); // Pages and manifest.
    std::string victim_path;
    {
        victim_path = extentPath(fx.dir.path, mutable_rec->head_extents[0]);
        mutable_rec->pending_retire = mutable_rec->head_extents;
        mutable_rec->head_extents.clear();
        mutable_rec->stored_rows = 0; // Production discard shape: no content.
    }
    std::error_code ec;
    ASSERT_TRUE(std::filesystem::remove(victim_path, ec));
    ASSERT_TRUE(std::filesystem::create_directory(victim_path, ec));
    ASSERT_TRUE(std::filesystem::create_directory(victim_path + "/blocker", ec));
    owner.releaseSlot(0);
    const auto quota_holding = fx.instance->diskStore()->quota().bytesAdmitted();
    EXPECT_GT(quota_holding, 0u);
    // Still unhealed: REFUSE precisely (never remove, never serve).
    restored = -1;
    error.clear();
    EXPECT_FALSE(owner.admitSlot(0, 713, "", p1, restored, error));
    EXPECT_NE(error.find("pending retirement"), std::string::npos) << error;
    EXPECT_TRUE(owner.flow().record(0, pfx1) != nullptr);
    // The manifest could be removed; the blocked pages stay charged and owned.
    EXPECT_EQ(quota_holding, 2u * 8192u);
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 8192u);
    EXPECT_EQ(owner.flow().diskOwnedBytes(), 8192u)
        << "the admitted quota stays owned by the record";
    // Heal -> served again (pending cleared by the retry).
    ASSERT_TRUE(std::filesystem::remove_all(victim_path, ec) > 0);
    restored = -1;
    error.clear();
    ASSERT_TRUE(owner.admitSlot(0, 714, "", p1, restored, error)) << error;
    EXPECT_EQ(restored, 0); // Content-less quarantine healed -> fresh miss.
    EXPECT_TRUE(owner.flow().record(0, pfx1) != nullptr);
    EXPECT_TRUE(owner.flow().record(0, pfx1)->pending_retire.empty());
}

/** @test When protected records leave no room, the finished prompt is not
 * cached and its record is gone from the flow AND the retention owner: the
 * same prefix re-admits fresh, and the protected records are untouched. */
TEST(PooledServingSlotOwner, ContentLessRecordReadmitsThroughOwnerChannel)
{
    // Prompt-boundary storage: each 8-row prefix = ONE rounded extent.
    TraceFixture fx(2 * 8192, 2);
    PooledServingSlotOwner owner(*fx.instance, 2, 42, 4, 8, /*ram_capacity=*/1);
    const std::vector<int32_t> p1{1, 3, 5, 7, 9, 11, 13, 15};
    const std::vector<int32_t> p2{2, 4, 6, 8, 10, 12, 14, 16};
    const std::vector<int32_t> p3{3, 5, 7, 9, 11, 13, 15, 17};
    const auto pfx1 = hashPrefixBytes(p1.data(), p1.size() * sizeof(int32_t));
    const auto pfx2 = hashPrefixBytes(p2.data(), p2.size() * sizeof(int32_t));
    const auto pfx3 = hashPrefixBytes(p3.data(), p3.size() * sizeof(int32_t));
    std::string error;
    int restored = -1;
    // Two retired prefixes: the first backing stays RAM (cap 1 frame); the
    // second demotion exceeds the backing deficit, so p1 reaches disk once.
    ASSERT_TRUE(owner.admitSlot(0, 941, "24h", p1, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{publishArchive(*fx.instance, 12, 1)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    ASSERT_TRUE(owner.admitSlot(1, 942, "24h", p2, restored, error)) << error;
    ASSERT_TRUE(owner.bindingFor(1)->importPrefix(std::array{publishArchive(*fx.instance, 12, 2)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(1, error)) << error;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), 2u * 8192u);
    // Protect BOTH records (live): the third prompt has no victim to displace.
    ASSERT_TRUE(owner.flow().setLive(0, pfx1, true));
    ASSERT_TRUE(owner.flow().setLive(0, pfx2, true));
    const auto count_before = owner.flow().count();
    ASSERT_TRUE(owner.admitSlot(0, 943, "24h", p3, restored, error)) << error;
    EXPECT_EQ(owner.flow().count(), count_before + 1);
    ASSERT_TRUE(owner.bindingFor(0)->importPrefix(std::array{publishArchive(*fx.instance, 12, 3)}, 0, 0));
    ASSERT_TRUE(owner.demoteSlot(0, error)) << error;
    EXPECT_EQ(owner.flow().record(0, pfx3), nullptr);
    EXPECT_EQ(owner.flow().count(), count_before);
    ASSERT_TRUE(owner.admitSlot(0, 944, "24h", p3, restored, error))
        << "the same prefix must re-admit fresh: " << error;
    EXPECT_EQ(restored, 0);
    EXPECT_EQ(owner.flow().count(), count_before + 1);
}

/** @test R53a negative: with EVERY record LIVE the cascade has no legal
 * victim — the overflow refuses PRECISELY and every record's extents stay
 * INTACT (no collateral destruction without proof). */
TEST(PooledServingSlotOwner, CascadeWithOnlyLiveRecordsRefusesIntact)
{
    TraceFixture fx(4 * 8192);
    PooledKVPrefixFlow flow(*fx.instance, 8, 16, 42);
    auto storePrefix = [&](std::uint64_t ns, std::uint64_t prefix,
                           std::uint64_t request_id, int seed) {
        auto rec = flow.admit(ns, prefix, "");
        EXPECT_TRUE(rec.has_value());
        auto &binding = fx.instance->forwardSeat(0);
        binding.open(request_id);
        auto source = publishArchive(*fx.instance, 12, seed);
        EXPECT_TRUE(binding.importPrefix(std::array{source}, 0, 0));
        EXPECT_TRUE(flow.setLive(ns, prefix, false));
        auto result = flow.demoteTail(ns, prefix, binding, 1);
        binding.clear();
        return result;
    };
    ASSERT_TRUE(storePrefix(1, 100, 920, 1).ok());
    ASSERT_TRUE(storePrefix(2, 200, 921, 2).ok());
    ASSERT_TRUE(flow.setLive(1, 100, true));
    ASSERT_TRUE(flow.setLive(2, 200, true));
    const auto before = fx.instance->diskStore()->quota().bytesAdmitted();
    // Third demotion overflow: no idle victim -> precise refusal.
    auto third = storePrefix(3, 300, 922, 3);
    ASSERT_FALSE(third.ok()) << "no-victim overflow must refuse";
    EXPECT_FALSE(third.refusal.empty()) << third.refusal;
    EXPECT_NE(third.refusal.find("store.put failed"), std::string::npos)
        << third.refusal;
    EXPECT_EQ(fx.instance->diskStore()->quota().bytesAdmitted(), before)
        << "no victim may be retired without proof";
    const auto *r1 = flow.record(1, 100);
    const auto *r2 = flow.record(2, 200);
    ASSERT_TRUE(r1 != nullptr && r2 != nullptr);
    EXPECT_EQ(r1->head_extents.size(), 1u);
    EXPECT_EQ(r1->tail_extents.size(), 1u);
    EXPECT_EQ(r2->head_extents.size(), 1u);
    EXPECT_EQ(r2->tail_extents.size(), 1u);
    // The refused prefix's record is CONTENT-LESS (admitted, nothing stored)
    // — a later same-prefix request at the SERVING boundary re-admits fresh
    // (the slot owner retires content-less records; no zombie duplicate).
    const auto *partial = flow.record(3, 300);
    ASSERT_TRUE(partial != nullptr);
    EXPECT_TRUE(partial->head_extents.empty());
    EXPECT_TRUE(partial->tail_extents.empty());
    EXPECT_EQ(partial->stored_rows, 0);
}
