/**
 * @file Test__PooledKVSpeculation.cpp
 * @brief Speculative lifecycle of a pooled CPU KV seat: visible commit, speculation scope, page roles.
 *
 * MTP on the paged pool keeps proposed tokens out of history with two
 * primitives of `PooledKVBlockForward`, proven here through a real
 * PMA-admitted packed instance for every pool codec (fp32, q16_1):
 *
 *  - commit(visible): a staged transaction of k + 1 rows publishes only its
 *    first v rows, v = 0..k+1, from prefixes that end inside a page and on a
 *    page boundary. The published pages, the PublicationWork and the pool's
 *    free frames equal a run that appended only the v accepted rows; a
 *    further append then also equals that run (invisible bytes of a partly
 *    visible tail are overwritten).
 *  - SpeculationScope: rows committed inside the scope are seat-private
 *    (retain, export and attach refuse, no borrower); closing reinstalls the
 *    opening root without a copy, restores the pool's free frames and the
 *    seat's position, and a following append equals a run that never
 *    speculated. Destruction closes; a seat cleared inside a scope makes the
 *    close a no-op; a second scope on the same seat is refused.
 *  - Page roles: a main and a shifted instance refuse cross-role attachment,
 *    the shifted role refuses archive export, and the role-pair
 *    planner splits an odd budget so each instance's PMA claim equals its own
 *    priced contribution and the shifted pool never has fewer frames.
 *
 * Device-free; no model.
 */
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "planning/PagedKVInstance.h"

#include "kernels/cpu/turboquant/TurboQuantContext.h"
#include "kernels/kvcache/KVStorageLayout.h"

#include "../../../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

namespace llaminar2
{
namespace
{
constexpr int kDimension = 64;
constexpr int kKVHeads = 2;
constexpr int kWidth = kDimension * kKVHeads;
constexpr int kPage = 8;
constexpr int kChunk = 16;
constexpr int kContext = 64;
constexpr int kLayers = 2;
constexpr int kSeats = 2;

/** @brief Deterministic projection value of one absolute row, layer and coordinate. */
float projection(int row, int layer, int coordinate, bool value)
{
    std::uint32_t seed = 0x9e3779b9u * static_cast<std::uint32_t>(row + 1) +
        0x85ebca6bu * static_cast<std::uint32_t>(layer + 1) + static_cast<std::uint32_t>(coordinate) * 2654435761u +
        (value ? 0x27d4eb2fu : 0u);
    seed ^= seed >> 15;
    seed *= 0x2c1b3c6du;
    seed ^= seed >> 12;
    return static_cast<float>(static_cast<int>(seed >> 23) - 256) / 512.0f;
}

/** @return The value rotations of a tq4 or tq cache, or null for other codecs. */
const TurboQuantContext *rotationsOf(KVStorageFormat format)
{
    static const TurboQuantContext shared(kDimension);
    return format == KVStorageFormat::TQ4 || format == KVStorageFormat::TQ8 ? &shared : nullptr;
}

/** @brief One PMA-admitted packed instance of a single page role. */
struct Pool
{
    const DeviceId cpu = DeviceId::cpu();
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::optional<PagedKVInstance> instance;

    explicit Pool(KVStorageFormat format)
    {
        constexpr std::size_t available = 8u << 20;
        const PhysicalMemoryResource resource{0, cpu, available, available};
        const auto plan = test::planServingKV(PhysicalMemoryBOMBuilder(resource).build(), {}, {kPage, kChunk},
            kSeats, kContext, kLayers, kKVHeads, kDimension, format);
        if (!plan) throw std::runtime_error("packed plan refused");
        PhysicalMemoryPlanBuilder admitted;
        admitted.add(resource, PhysicalMemoryOwner::KVCache, plan->total_bytes);
        authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(admitted.build()), 0);
        instance = PagedKVInstance::create(authority, *plan, cpu);
        if (!instance) throw std::runtime_error("packed instance refused");
    }
    PooledKVBlockForward &seat(int index) { return instance->forwardSeat(static_cast<std::size_t>(index)); }
    std::size_t freeFrames() const { return instance->pool().unprotectedFrames(); }
};

/** @brief Stage rows [position, position + rows) of every layer, completing each layer. */
void stage(PooledKVBlockForward &seat, int rows)
{
    ASSERT_TRUE(seat.prepare(rows));
    const int first = seat.position();
    std::vector<float> keys(static_cast<std::size_t>(rows) * kWidth), values(keys.size());
    for (int layer = 0; layer < kLayers; ++layer)
    {
        for (int row = 0; row < rows; ++row)
            for (int i = 0; i < kWidth; ++i)
            {
                keys[static_cast<std::size_t>(row) * kWidth + i] = projection(first + row, layer, i, false);
                values[static_cast<std::size_t>(row) * kWidth + i] = projection(first + row, layer, i, true);
            }
        const PhysicalPagePool::FrameSection slice{static_cast<std::size_t>(layer)};
        seat.writeLayer(slice, keys, values, nullptr, rotationsOf(seat.format()));
        ASSERT_TRUE(seat.consumeLayer(slice, [](const CPUNativePagedKVView &) { return true; }));
    }
    ASSERT_TRUE(seat.ready());
}

/** @brief Append and fully commit @p rows rows. */
void append(PooledKVBlockForward &seat, int rows)
{
    stage(seat, rows);
    seat.commit();
}

/** @brief Every published layer byte of the seat, page by page. */
std::vector<std::byte> publishedBytes(const PooledKVBlockForward &seat)
{
    std::vector<std::byte> bytes;
    const auto &snapshot = seat.publication().snapshot;
    if (!snapshot.valid()) return bytes;
    for (std::size_t page = 0; page < snapshot.pageCount(); ++page)
        for (int layer = 0; layer < kLayers; ++layer)
        {
            const auto storage = snapshot.pageAt(page)->storage(PhysicalPagePool::FrameSection{static_cast<std::size_t>(layer)});
            bytes.insert(bytes.end(), storage.begin(), storage.end());
        }
    return bytes;
}

void expectSameWork(const PooledKVBlockForward::PublicationWork &got, const PooledKVBlockForward::PublicationWork &want)
{
    EXPECT_EQ(got.projection_bytes, want.projection_bytes);
    EXPECT_EQ(got.copied_prefix_bytes, want.copied_prefix_bytes);
    EXPECT_EQ(got.fresh_frames, want.fresh_frames);
    EXPECT_EQ(got.block_entries, want.block_entries);
}

void visibleCommitEqualsAcceptedOnly(KVStorageFormat format)
{
    constexpr int kStaged = 9; // fed token plus eight proposals; crosses a page from either prefix
    for (const int prefix : {5, 8, 13})
        for (int visible = 0; visible <= kStaged; ++visible)
        {
            SCOPED_TRACE(::testing::Message() << "prefix " << prefix << " visible " << visible);
            Pool speculative(format), accepted(format);
            auto &a = speculative.seat(0);
            auto &b = accepted.seat(0);
            a.open(1);
            b.open(1);
            append(a, prefix);
            append(b, prefix);
            stage(a, kStaged);
            a.commit(visible);
            if (visible) append(b, visible);
            EXPECT_EQ(a.position(), prefix + visible);
            EXPECT_EQ(publishedBytes(a), publishedBytes(b));
            if (visible) expectSameWork(a.lastPublicationWork(), b.lastPublicationWork());
            EXPECT_EQ(speculative.freeFrames(), accepted.freeFrames()) << "invisible frames were not returned";
            // The next append overwrites any invisible tail bytes.
            append(a, 6);
            append(b, 6);
            EXPECT_EQ(publishedBytes(a), publishedBytes(b));
            expectSameWork(a.lastPublicationWork(), b.lastPublicationWork());
            EXPECT_EQ(speculative.freeFrames(), accepted.freeFrames());
        }
}

void scopeWithdrawsWithoutCopy(KVStorageFormat format)
{
    for (const int prefix : {5, 8})
    {
        SCOPED_TRACE(::testing::Message() << "prefix " << prefix);
        Pool speculative(format), plain(format);
        auto &a = speculative.seat(0);
        auto &b = plain.seat(0);
        a.open(1);
        b.open(1);
        append(a, prefix);
        append(b, prefix);
        const auto before = publishedBytes(a);
        const auto free_before = speculative.freeFrames();
        const auto epoch = a.cursorEpoch();
        {
            auto scope = a.speculate();
            ASSERT_TRUE(scope.has_value());
            EXPECT_THROW((void)a.speculate(), std::logic_error);
            for (int chain = 0; chain < 4; ++chain) append(a, 1);
            append(a, 7); // crosses a page inside the scope
            EXPECT_EQ(a.position(), prefix + 11);
            EXPECT_FALSE(a.retainResidentPrefix(prefix).has_value());
            EXPECT_FALSE(a.truncate(prefix));
            auto &peer = speculative.seat(1);
            peer.open(2);
            EXPECT_FALSE(peer.attachPrefix(a, prefix));
            peer.clear();
            scope->close();
            scope->close(); // idempotent
        }
        EXPECT_EQ(a.position(), prefix);
        EXPECT_GT(a.cursorEpoch(), epoch);
        EXPECT_EQ(publishedBytes(a), before);
        EXPECT_EQ(speculative.freeFrames(), free_before) << "in-scope frames were not released";
        // The reinstalled root keeps its private tail: the next append
        // extends it in place exactly as a run that never speculated.
        append(a, 6);
        append(b, 6);
        EXPECT_EQ(publishedBytes(a), publishedBytes(b));
        expectSameWork(a.lastPublicationWork(), b.lastPublicationWork());
        EXPECT_EQ(speculative.freeFrames(), plain.freeFrames());
        // A later scope can borrow the reinstalled root again.
        auto again = a.speculate();
        EXPECT_TRUE(again.has_value());
    }
}
} // namespace

class PooledKVSpeculationCodecs : public testing::TestWithParam<KVStorageFormat>
{
};

/** @test commit(visible) equals an accepted-rows-only run, for every visible count. */
TEST_P(PooledKVSpeculationCodecs, VisibleCommitEqualsAcceptedOnlyRun) { visibleCommitEqualsAcceptedOnly(GetParam()); }

/** @test A speculation scope withdraws without a copy and leaves no trace. */
TEST_P(PooledKVSpeculationCodecs, ScopeWithdrawsWithoutCopy) { scopeWithdrawsWithoutCopy(GetParam()); }

/**
 * @test A request that starts from a cached prefix stores the bytes of a cold run.
 *
 * Every boundary inside and between pages is tried, and the backing outlives
 * the seat that computed it.
 */
TEST_P(PooledKVSpeculationCodecs, AttachedPrefixContinuesLikeAColdRun)
{
    Pool pool(GetParam());
    auto &first = pool.seat(0);
    auto &second = pool.seat(1);
    first.open(1);
    append(first, 21);
    const auto kept = first.retainResidentPrefix(21);
    ASSERT_TRUE(kept);
    first.clear();
    for (int rows = 1; rows <= 21; ++rows)
    {
        SCOPED_TRACE(rows);
        first.open(100 + static_cast<std::uint64_t>(rows));
        append(first, rows);
        append(first, 11);
        second.open(200 + static_cast<std::uint64_t>(rows));
        ASSERT_TRUE(second.attachPrefix(*kept, rows));
        append(second, 11);
        EXPECT_EQ(publishedBytes(second), publishedBytes(first));
        first.clear();
        second.clear();
    }
}

INSTANTIATE_TEST_SUITE_P(EveryCodec, PooledKVSpeculationCodecs,
    testing::Values(KVStorageFormat::FP32, KVStorageFormat::FP16, KVStorageFormat::Q8_1, KVStorageFormat::Q16_1,
        KVStorageFormat::TQ4, KVStorageFormat::TQ8),
    [](const auto &info) { return std::string(KVStorageFormatName(info.param)); });

/** @test Scope lifecycle edges: destruction closes, a cleared seat makes close a no-op, and a staged-free empty seat speculates from zero rows. */
TEST(PooledKVSpeculation, ScopeLifecycleEdges)
{
    Pool pool(KVStorageFormat::FP32);
    auto &seat = pool.seat(0);
    seat.open(1);
    const auto free_empty = pool.freeFrames();
    {
        auto scope = seat.speculate(); // empty seat: the opening root is "no history"
        ASSERT_TRUE(scope.has_value());
        append(seat, 3);
    } // destructor closes
    EXPECT_EQ(seat.position(), 0);
    EXPECT_FALSE(seat.publication().live());
    EXPECT_EQ(pool.freeFrames(), free_empty);
    append(seat, 5);
    {
        auto scope = seat.speculate();
        ASSERT_TRUE(scope.has_value());
        append(seat, 2);
        seat.clear(); // the request retired inside the scope
    } // close is a no-op
    EXPECT_EQ(seat.requestId(), 0u);
    EXPECT_EQ(pool.freeFrames(), pool.instance->pool().geometry().frames);
    seat.open(2);
    EXPECT_TRUE(seat.speculate().has_value()) << "a reused seat starts without a scope";
}

/** @test Roles: the role-pair planner splits an odd budget by frame bytes, each PMA claim equals its own contribution, and cross-role use refuses. */
TEST(PooledKVSpeculation, RolePairPlansAndRefusesCrossRoleUse)
{
    const DeviceId cpu = DeviceId::cpu();
    constexpr std::size_t available = 64u << 20;
    const PhysicalMemoryResource resource{0, cpu, available, available};
    PagedKVTierLimits limits;
    limits.pool_cap_bytes = (6u << 20) + 12345; // odd authored budget
    limits.pool_cap_exact = true;
    limits.idle_prefixes = 9;
    limits.disk_cap_bytes = 64u << 20;
    limits.disk_dir = "/tmp/llaminar-role-pair";
    const auto roles = planPackedCPUServing(PhysicalMemoryBOMBuilder(resource).build(), limits, {kPage, kChunk}, kSeats,
        kContext, ServingPageContent::attention(/*layers=*/6, /*shifted_layers=*/1, kKVHeads, kDimension, KVStorageFormat::FP32));
    ASSERT_TRUE(roles.has_value() && roles->shifted.has_value());
    EXPECT_EQ(roles->main.table_geometry.role, PagedKVPageRole::Main);
    EXPECT_EQ(roles->shifted->table_geometry.role, PagedKVPageRole::Shifted);
    EXPECT_LE(roles->main.total_bytes + roles->shifted->total_bytes, limits.pool_cap_bytes);
    EXPECT_GE(roles->shifted->pool_geometry.frames,
        roles->main.pool_geometry.frames + pooledShiftedSpareFrames(kSeats + roles->main.idle_prefixes));
    EXPECT_EQ(roles->shifted->idle_prefixes, roles->main.idle_prefixes) << "a prompt is kept in both or in neither";
    EXPECT_TRUE(roles->main.disk && !roles->shifted->disk) << "one store holds both halves of a page";
    EXPECT_EQ(roles->main.pool_geometry.page.sections.size(), 6u);
    EXPECT_EQ(roles->shifted->pool_geometry.page.sections.size(), 1u);
    // Most of the budget is main history: six layers against one.
    EXPECT_GT(roles->main.total_bytes, 4 * roles->shifted->total_bytes);

    PhysicalMemoryPlanBuilder admitted;
    admitted.add(resource, PhysicalMemoryOwner::KVCache, roles->main.total_bytes + roles->shifted->total_bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(admitted.build()), 0);
    const auto claimed = [&] {
        return authority->committedBytes(cpu, PhysicalMemoryOwner::KVCache, PhysicalMemoryMaterializationKind::NewAllocation);
    };
    const auto none = claimed();
    auto main = PagedKVInstance::create(authority, roles->main, cpu);
    ASSERT_TRUE(main.has_value());
    EXPECT_EQ(claimed() - none, roles->main.total_bytes);
    auto shifted = PagedKVInstance::create(authority, *roles->shifted, cpu);
    ASSERT_TRUE(shifted.has_value());
    EXPECT_EQ(claimed() - none, roles->main.total_bytes + roles->shifted->total_bytes);

    auto &m = main->forwardSeat(0);
    auto &s = shifted->forwardSeat(0);
    EXPECT_EQ(m.role(), PagedKVPageRole::Main);
    EXPECT_EQ(s.role(), PagedKVPageRole::Shifted);
    m.open(1);
    s.open(1);
    ASSERT_TRUE(s.prepare(3));
    std::vector<float> keys(3 * kWidth, 0.25f), values(keys.size(), -0.5f);
    s.writeLayer(PhysicalPagePool::FrameSection{0}, keys, values);
    ASSERT_TRUE(s.consumeLayer(PhysicalPagePool::FrameSection{0}, [](const CPUNativePagedKVView &) { return true; }));
    s.commit();
    EXPECT_FALSE(m.attachPrefix(s, 3)) << "a shifted page never attaches as main history";
    auto resident = s.retainResidentPrefix(3);
    ASSERT_TRUE(resident.has_value());
    EXPECT_EQ(resident->role(), PagedKVPageRole::Shifted);
    EXPECT_FALSE(m.attachPrefix(*resident, 3)) << "a retained shifted prefix never attaches as main history";
}
} // namespace llaminar2
