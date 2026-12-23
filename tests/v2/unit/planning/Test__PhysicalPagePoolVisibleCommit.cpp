/**
 * @file Test__PhysicalPagePoolVisibleCommit.cpp
 * @brief Visible-prefix publication and unassigned-promise return of the physical page pool.
 *
 * Contract tests (constructed, not replay) for the two pool operations MTP
 * verification uses to keep rejected rows out of history:
 *  - AppendPlan::commitVisible / COWPlan::commitVisible publish a positive
 *    prefix of a completed write (1, count - 1 and count bytes); zero, more
 *    than the write, an incomplete write and a live staged borrow are
 *    refused. Invisible bytes are unreadable and the next exclusive tail
 *    append writes from the visible extent.
 *  - Grant::returnUnassigned returns exactly the remaining promises at once
 *    (tryAdmit sees them), is idempotent, refuses while a discard of the same
 *    grant waits for its borrower, and the ledger returns to its initial value
 *    after the grant retires.
 */
#include "planning/PhysicalPagePool.h"
#include "../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>
#include <cstring>
#include <vector>

using namespace llaminar2;
namespace
{
/** @brief Exact PMA backing with three request records and bounded frames. */
struct VisibleFixture
{
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::shared_ptr<PhysicalPagePool> pool;
    explicit VisibleFixture(std::size_t frames, std::size_t frame_bytes = 64, std::size_t max_pages = 4)
    {
        const auto device = DeviceId::cpu();
        const auto geometry = test::testPool(frames, test::bytePage(frame_bytes), 3, max_pages);
        const auto bytes = PhysicalPagePool::physicalBytes(geometry, device);
        PhysicalMemoryPlanBuilder plan;
        plan.add({.world_rank = 0, .device = device, .total_bytes = bytes, .admission_available_bytes = bytes},
            PhysicalMemoryOwner::KVCache, bytes);
        authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        pool = authority->createCPUPagePool(device, geometry, CPUStoragePlacement::local());
    }
};

std::vector<std::byte> pattern(std::size_t count, unsigned base)
{
    std::vector<std::byte> bytes(count);
    for (std::size_t i = 0; i < count; ++i) bytes[i] = static_cast<std::byte>(base + i);
    return bytes;
}
} // namespace

/** @test A completed append publishes exactly 1, count - 1 or count bytes; the rest stays unreadable. */
TEST(PhysicalPagePoolVisibleCommit, AppendPublishesOnlyItsVisiblePrefix)
{
    for (const std::size_t visible : {std::size_t{1}, std::size_t{23}, std::size_t{24}})
    {
        SCOPED_TRACE(visible);
        VisibleFixture fx(4);
        auto grant = *fx.pool->tryAdmit(2);
        const auto frame = grant.assignFrame();
        auto plan = grant.prepareFreshWrite(frame, 24);
        ASSERT_TRUE(plan);
        EXPECT_THROW((void)plan->commitVisible(visible), std::logic_error) << "the write is incomplete";
        const auto bytes = pattern(24, 1);
        plan->copyFrom(bytes);
        EXPECT_THROW((void)plan->commitVisible(0), std::logic_error);
        EXPECT_THROW((void)plan->commitVisible(25), std::logic_error);
        {
            auto borrow = plan->stagedSection(PhysicalPagePool::FrameSection{0});
            EXPECT_THROW((void)plan->commitVisible(visible), std::logic_error) << "a staged borrow is live";
        }
        auto page = plan->commitVisible(visible);
        ASSERT_EQ(page.tokens(), static_cast<int>(visible));
        EXPECT_EQ(std::memcmp(page.read().data(), bytes.data(), visible), 0);
        // The next exclusive tail append starts at the visible extent and
        // overwrites the unpublished bytes.
        if (visible < 24)
        {
            auto tail = grant.prepareExclusiveTail(frame, page, 8);
            ASSERT_TRUE(tail);
            const auto next = pattern(8, 200);
            tail->copyFrom(next);
            auto extended = tail->commit();
            ASSERT_EQ(extended.tokens(), static_cast<int>(visible) + 8);
            EXPECT_EQ(std::memcmp(extended.read().data(), bytes.data(), visible), 0);
            EXPECT_EQ(std::memcmp(extended.read().data() + visible, next.data(), 8), 0);
        }
    }
}

/** @test A copy-on-write publishes the copied source plus a visible prefix of its fresh rows. */
TEST(PhysicalPagePoolVisibleCommit, CopyOnWritePublishesSourcePlusVisibleFresh)
{
    VisibleFixture fx(4);
    auto owner = *fx.pool->tryAdmit(1);
    const auto source_bytes = pattern(16, 10);
    const auto frame = owner.assignFrame();
    auto write = owner.prepareFreshWrite(frame, 16);
    ASSERT_TRUE(write);
    write->copyFrom(source_bytes);
    auto source = write->commit();
    auto shared = source.share();
    auto writer = *fx.pool->tryAdmit(1);
    auto cow = writer.prepareCOW(shared, 12);
    ASSERT_TRUE(cow);
    cow->copySource();
    EXPECT_THROW((void)cow->commitVisible(4), std::logic_error) << "fresh rows are incomplete";
    const auto fresh = pattern(12, 100);
    cow->copyNext(fresh);
    EXPECT_THROW((void)cow->commitVisible(0), std::logic_error);
    EXPECT_THROW((void)cow->commitVisible(13), std::logic_error);
    {
        auto borrow = cow->stagedSection(PhysicalPagePool::FrameSection{0});
        EXPECT_THROW((void)cow->commitVisible(4), std::logic_error) << "a staged borrow is live";
    }
    auto page = cow->commitVisible(4);
    ASSERT_EQ(page.tokens(), 20);
    EXPECT_EQ(std::memcmp(page.read().data(), source_bytes.data(), 16), 0);
    EXPECT_EQ(std::memcmp(page.read().data() + 16, fresh.data(), 4), 0);
    EXPECT_EQ(std::memcmp(shared.read().data(), source_bytes.data(), 16), 0) << "the shared source is unchanged";
}

/** @test Unassigned promises return at once, exactly once, and never under a deferred discard. */
TEST(PhysicalPagePoolVisibleCommit, ReturnUnassignedIsExactAndIdempotent)
{
    VisibleFixture fx(4);
    const auto initial = fx.pool->unprotectedFrames();
    {
        auto grant = *fx.pool->tryAdmit(3);
        EXPECT_EQ(fx.pool->unprotectedFrames(), initial - 3);
        EXPECT_FALSE(fx.pool->tryAdmit(2).has_value());
        const auto frame = grant.assignFrame();
        grant.returnUnassigned();
        EXPECT_EQ(grant.remainingCommitment(), 0u);
        EXPECT_EQ(grant.assignedFrames().size(), 1u) << "assigned frames are untouched";
        EXPECT_EQ(fx.pool->unprotectedFrames(), initial - 1);
        grant.returnUnassigned(); // idempotent: nothing more is returned
        EXPECT_EQ(fx.pool->unprotectedFrames(), initial - 1);
        auto peer = fx.pool->tryAdmit(3);
        EXPECT_TRUE(peer.has_value()) << "the returned promises are admissible at once";
        peer.reset();
        (void)frame;
    }
    EXPECT_EQ(fx.pool->unprotectedFrames(), initial) << "grant retirement returns the assigned frame";

    // A discard deferred behind a borrower would restore its promise later.
    {
        auto grant = *fx.pool->tryAdmit(2);
        const auto frame = grant.assignFrame();
        auto pin = grant.pinFrame(frame);
        grant.discardFrame(frame); // deferred: the pin is still live
        EXPECT_THROW(grant.returnUnassigned(), std::logic_error);
        pin = PhysicalPagePool::FramePin();
        EXPECT_EQ(grant.remainingCommitment(), 2u) << "the completed discard restored its promise";
        grant.returnUnassigned();
        EXPECT_EQ(fx.pool->unprotectedFrames(), initial);
    }
    EXPECT_EQ(fx.pool->unprotectedFrames(), initial);
    PhysicalPagePool::Grant empty;
    EXPECT_THROW(empty.returnUnassigned(), std::logic_error);
}
