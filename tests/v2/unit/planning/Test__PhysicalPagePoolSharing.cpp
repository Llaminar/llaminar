/**
 * @file Test__PhysicalPagePoolSharing.cpp
 * @brief Contracts of immutable shared pages.
 *
 * Constructed lifecycle/geometry tests, not recorded replay. They verify peer
 * references, exact bytes, old-source immutability and last-reference retirement.
 */
#include "planning/PhysicalPagePool.h"
#include "kernels/cpu/attention/CPUFP32PagedKVTable.h"
#include "../../utils/PagedKVTestPools.h"
#include <gtest/gtest.h>
#include <cstring>
#include <limits>

using namespace llaminar2;
namespace
{
/** @brief Exact PMA backing with two request records and bounded frames. */
struct ShareFixture
{
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::shared_ptr<PhysicalPagePool> pool;
    explicit ShareFixture(std::size_t frames, std::size_t frame_bytes = 64,
        std::size_t max_pages = 2)
    {
        const auto device = DeviceId::cpu();
        const auto geometry = test::testPool(frames, test::bytePage(frame_bytes), 3, max_pages);
        const auto bytes = PhysicalPagePool::physicalBytes(geometry, device);
        PhysicalMemoryPlanBuilder plan;
        plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
            PhysicalMemoryOwner::KVCache, bytes);
        authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        pool = authority->createCPUPagePool(device, geometry, CPUStoragePlacement::local());
    }
};

/** @brief Write exactly one complete private page and return its publication. */
PhysicalPagePool::CommittedPage writePage(PhysicalPagePool::Grant &grant, std::span<const std::byte> bytes, int tokens = 0)
{
    auto frame = grant.assignFrame();
    auto plan = grant.prepareFreshWrite(frame, tokens ? tokens : static_cast<int>(bytes.size()));
    EXPECT_TRUE(plan);
    plan->copyFrom(bytes);
    return plan->commit();
}

}

/** @test A shared immutable page gets peers without copying and retires exactly on the last reference. */
TEST(PhysicalPagePoolSharing, SharedImmutablePageGetsPeersAndRetiresOnce)
{
    ShareFixture fx(2);
    std::byte bytes[16];
    for (std::size_t i = 0; i < 16; ++i) bytes[i] = static_cast<std::byte>(i + 1);
    auto first_grant = *fx.pool->tryAdmit(1);
    {
        auto page = writePage(first_grant, bytes);
        ASSERT_EQ(std::memcmp(page.read().data(), bytes, 16), 0);

        // A peer adds a logical reference, never a second physical frame.
        auto second_grant = *fx.pool->tryAdmit(1);
        auto shared = page.share();
        std::optional peer(shared.cloneForBorrow());
        EXPECT_EQ(std::memcmp(peer->read().data(), bytes, 16), 0);
        EXPECT_EQ(peer->issuer(), fx.authority.get());
        EXPECT_EQ(second_grant.remainingCommitment(), 1u); // No frame consumed.

        // Original private grant retirement cannot free the shared frame.
        first_grant = PhysicalPagePool::Grant();
        EXPECT_EQ(std::memcmp(shared.read().data(), bytes, 16), 0);
        EXPECT_EQ(std::memcmp(peer->read().data(), bytes, 16), 0);

        peer.reset();
        EXPECT_EQ(std::memcmp(shared.read().data(), bytes, 16), 0);
        shared = PhysicalPagePool::SharedPage();
        page = PhysicalPagePool::CommittedPage(); // Original publication pin retires last.
        (void)page;
    }
    // Last shared reference and its origins retired: exact capacity returns.
    auto third_grant = *fx.pool->tryAdmit(1);
    auto frame = third_grant.assignFrame();
    EXPECT_EQ(third_grant.remainingCommitment(), 0u);
    auto plan = third_grant.prepareFreshWrite(frame, 16);
    EXPECT_TRUE(plan);
    plan->copyFrom(bytes);
    (void)plan->commit();
}

/** @test A shared prefix enters an operation snapshot and peers read the same bytes. */
TEST(PhysicalPagePoolSharing, SharedPrefixEntersOperationSnapshotAndPeersRemainImmutable)
{
    // One shared token, K and V of one FP32 coordinate each, borrowed by two
    // request tables.
    // Pool + two tables share one PMA authority so attachment authentication holds.
    std::byte prefix[8];
    for (std::size_t i = 0; i < 8; ++i) prefix[i] = static_cast<std::byte>(0x20 + i);
    const auto device = DeviceId::cpu();
    const auto pool_geometry = test::testPool(3, test::kvPage(16, 1, 1), 3, 2);
    const CPUFP32PagedKVTableGeometry table_geometry{2, 8, 2, 8, 3};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        2 * CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table_a = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    auto table_b = CPUFP32PagedKVTable::create(authority, device, table_geometry);

    auto exporter = *pool->tryAdmit(1);
    auto shared = writePage(exporter, prefix, 1).share();

    {
        auto update_a = table_a->tryBeginUpdate();
        ASSERT_TRUE(update_a);
        update_a->appendShared(shared.cloneForBorrow(), 1, 1);
        auto snapshot_a = update_a->commit();
        auto view_a = snapshot_a.view();
        ASSERT_EQ(view_a.rows(), 1);
        const auto *row = view_a.key(0, 0);
        ASSERT_NE(row, nullptr);
        EXPECT_EQ(std::memcmp(row, prefix, 8), 0);
    }
    {
        auto update_b = table_b->tryBeginUpdate();
        ASSERT_TRUE(update_b);
        update_b->appendShared(shared.cloneForBorrow(), 1, 1);
        auto snapshot_b = update_b->commit();
        auto view_b = snapshot_b.view();
        EXPECT_EQ(std::memcmp(view_b.key(0, 0), prefix, 8), 0);
    }

    {
        auto update_a2 = table_a->tryBeginUpdate();
        ASSERT_TRUE(update_a2);
        update_a2->appendShared(shared.cloneForBorrow(), 1, 1);
        auto snapshot_a2 = update_a2->commit();
        EXPECT_EQ(std::memcmp(snapshot_a2.view().key(0, 0), prefix, 8), 0);
    }
}

/** @test One frame writes and retires exact layer slices, preserving the old extent. */
TEST(PhysicalPagePoolSharing, AllLayerFramePublishesExactSlicesAsOneVersion)
{
    const auto device = DeviceId::cpu();
    const auto geometry = test::testPool(2, test::bytePage(3 * 16, 3), 2, 1);
    const auto bytes = PhysicalPagePool::physicalBytes(geometry, device);
    PhysicalMemoryPlanBuilder memory;
    memory.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(memory.build()), 0);
    auto pool = authority->createCPUPagePool(device, geometry, CPUStoragePlacement::local());
    EXPECT_EQ(authority->claimedBytes(device, PhysicalMemoryOwner::KVCache,
        PhysicalMemoryMaterializationKind::NewAllocation), bytes);

    using Section = PhysicalPagePool::FrameSection;
    const std::byte first[3][3]{{std::byte{11}}, {std::byte{22}}, {std::byte{33}}};
    const std::byte fresh[2]{std::byte{12}, std::byte{13}};
    auto grant = pool->tryAdmit(1);
    ASSERT_TRUE(grant);
    const auto frame = grant->assignFrame();
    ASSERT_EQ(grant->assignedFrames().size(), 1u);
    EXPECT_THROW(grant->prepareFreshWrite(frame, 17), std::invalid_argument);
    auto write = grant->prepareFreshWrite(frame, sizeof first[0]);
    ASSERT_TRUE(write);
    EXPECT_THROW(write->copyNext(first[0]), std::logic_error);
    EXPECT_THROW(write->copyNext(Section{1}, first[1]), std::logic_error);
    write->copyNext(Section{0}, std::span(first[0]).first(1));
    EXPECT_THROW(write->stagedSection(Section{0}), std::logic_error);
    write->copyNext(Section{0}, std::span(first[0]).subspan(1));
    ASSERT_EQ(write->stagedSection(Section{0}).bytes().size(), sizeof first[0]);
    EXPECT_THROW(write->commit(), std::logic_error);
    EXPECT_THROW(write->copyNext(Section{0}, first[0]), std::logic_error);
    write->copyNext(Section{1}, first[1]);
    write->copyNext(Section{2}, first[2]);
    auto old = write->commit();
    EXPECT_EQ(old.frameIdentity(), frame);
    EXPECT_THROW(old.read(), std::logic_error);
    EXPECT_THROW(old.readSection(Section{3}), std::out_of_range);
    for (std::size_t i = 0; i < geometry.page.sections.size(); ++i)
    {
        const auto extent = old.readSection(Section{i});
        EXPECT_EQ(extent.size(), sizeof first[0]);
        EXPECT_EQ(extent.data() - old.readSection(Section{0}).data(),
            static_cast<std::ptrdiff_t>(i * static_cast<std::size_t>(geometry.page.tokens)));
        EXPECT_EQ(std::memcmp(extent.data(), first[i], extent.size()), 0);
    }

    auto borrower = grant->pinFrame(frame);
    EXPECT_FALSE(grant->prepareExclusiveTail(frame, old, sizeof fresh));
    borrower = {};
    auto cancelled = grant->prepareExclusiveTail(frame, old, sizeof fresh);
    ASSERT_TRUE(cancelled);
    cancelled->copyNext(Section{0}, fresh);
    cancelled.reset();
    EXPECT_EQ(old.readSection(Section{0}).size(), sizeof first[0]);

    auto extension = grant->prepareExclusiveTail(frame, old, sizeof fresh);
    ASSERT_TRUE(extension);
    for (std::size_t i = 0; i < geometry.page.sections.size(); ++i)
        extension->copyNext(Section{i}, fresh);
    auto current = extension->commit();
    EXPECT_EQ(current.frameIdentity(), old.frameIdentity());
    EXPECT_GT(current.version(), old.version());
    EXPECT_EQ(old.readSection(Section{2}).size(), sizeof first[0]);
    EXPECT_EQ(current.readSection(Section{2})[sizeof first[0]], fresh[0]);
    EXPECT_THROW(old.share(), std::logic_error);
}

/** @test Aborted layered work does not recycle a staged slice before its borrower retires. */
TEST(PhysicalPagePoolSharing, StagedSectionPinsItsFrameThroughWriterCancellation)
{
    const auto device = DeviceId::cpu();
    const auto geometry = test::testPool(1, test::bytePage(2 * 16, 2), 1, 1);
    const auto bytes = PhysicalPagePool::physicalBytes(geometry, device);
    PhysicalMemoryPlanBuilder memory;
    memory.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(memory.build()), 0);
    auto pool = authority->createCPUPagePool(device, geometry, CPUStoragePlacement::local());
    auto grant = pool->tryAdmit(1);
    ASSERT_TRUE(grant);
    auto frame = grant->assignFrame();
    const std::byte data[4]{std::byte{7}, std::byte{8}, std::byte{9}, std::byte{10}};
    auto writer = grant->prepareFreshWrite(frame, sizeof data);
    ASSERT_TRUE(writer);
    writer->copyNext({0}, data);
    auto borrow = writer->stagedSection({0});
    auto moved = std::move(borrow);
    EXPECT_TRUE(borrow.bytes().empty());
    writer.reset();
    EXPECT_FALSE(grant->prepareFreshWrite(frame, sizeof data));
    grant.reset();
    EXPECT_FALSE(pool->tryAdmit(1));
    EXPECT_EQ(std::memcmp(moved.bytes().data(), data, sizeof data), 0);
    moved = {};
    auto replacement = pool->tryAdmit(1);
    ASSERT_TRUE(replacement);
    const auto reused = replacement->assignFrame();
    EXPECT_EQ(reused.index, frame.index);
    EXPECT_GT(reused.generation, frame.generation);
}

/** @test A retained immutable pin can share without reopening a retired grant. */
TEST(PhysicalPagePoolSharing, RetiredGrantPublicationSharesOnePhysicalFrame)
{
    ShareFixture fx(1, /*frame_bytes=*/64, /*max_pages=*/1);
    const std::byte bytes[8]{std::byte{12}};
    auto grant = fx.pool->tryAdmit(1);
    ASSERT_TRUE(grant);
    auto page = writePage(*grant, bytes);
    grant.reset();

    // Drop the new group while the publication still pins the bytes, then
    // re-form it. Neither transition acquires a second physical frame.
    for (int cycle = 0; cycle != 2; ++cycle)
    {
        auto shared = page.share();
        auto peer = shared.cloneForBorrow();
        EXPECT_EQ(shared.frameIdentity(), page.frameIdentity());
        EXPECT_EQ(peer.frameIdentity(), page.frameIdentity());
        EXPECT_FALSE(fx.pool->tryAdmit(1));
        EXPECT_EQ(std::memcmp(peer.read().data(), bytes, sizeof(bytes)), 0);
    }

    auto last = page.share();
    page = {};
    EXPECT_FALSE(fx.pool->tryAdmit(1));
    last = {};
    EXPECT_TRUE(fx.pool->tryAdmit(1));
}

/** @test An explicit discard ends sharing; its promise returns only after the last borrower. */
TEST(PhysicalPagePoolSharing, DiscardCannotBeReopenedByAPinnedPublication)
{
    ShareFixture fx(1, /*frame_bytes=*/64, /*max_pages=*/1);
    const std::byte bytes[8]{std::byte{21}};
    auto grant = fx.pool->tryAdmit(1);
    ASSERT_TRUE(grant);
    auto page = writePage(*grant, bytes);
    auto borrower = grant->pinFrame(page.frameIdentity());
    grant->discardFrame(page.frameIdentity());
    EXPECT_THROW(page.share(), std::logic_error);
    EXPECT_EQ(grant->remainingCommitment(), 0u);
    EXPECT_EQ(std::memcmp(page.read().data(), bytes, sizeof(bytes)), 0);

    page = {};
    EXPECT_EQ(grant->remainingCommitment(), 0u);
    borrower = {};
    EXPECT_EQ(grant->remainingCommitment(), 1u);
    EXPECT_FALSE(fx.pool->tryAdmit(1)); // The live grant owns the returned promise.
    grant.reset();
    EXPECT_TRUE(fx.pool->tryAdmit(1));
}

/** @test A retired shared frame that is still pinned is never assigned again. */
TEST(PhysicalPagePoolSharing, PinnedRetiringSharedFrameIsNeverReassigned)
{
    ShareFixture fx(3, 128, 2);
    const std::byte bytes[8]{std::byte{0x10}, std::byte{0x11}};
    auto exporter = *fx.pool->tryAdmit(1);
    auto page = writePage(exporter, bytes);
    const auto retiring = page.frameIdentity();
    auto borrower = exporter.pinFrame(retiring);
    auto shared = page.share();
    shared = {};
    page = {}; // Only the borrower is left: neither owned nor shared.

    auto writer = *fx.pool->tryAdmit(2);
    EXPECT_NE(writer.assignFrame().index, retiring.index);
    EXPECT_NE(writer.assignFrame().index, retiring.index);
    EXPECT_FALSE(fx.pool->tryAdmit(1));
    borrower = {};
    auto next = fx.pool->tryAdmit(1);
    ASSERT_TRUE(next);
    EXPECT_EQ(next->assignFrame().index, retiring.index);
}

/** @test A same-frame append is refused while a borrower pins it, and resumes after that. */
TEST(PhysicalPagePoolSharing, SameFrameAppendWaitsForItsBorrower)
{
    ShareFixture fx(2, 128, 2);
    std::vector<std::byte> write(32, std::byte{0x11});
    auto grant = *fx.pool->tryAdmit(1);
    auto frame = grant.assignFrame();
    auto plan = grant.prepareFreshWrite(frame, write.size());
    ASSERT_TRUE(plan);
    plan->copyFrom(write);
    auto page = plan->commit();
    EXPECT_THROW(grant.prepareFreshWrite(frame, 32), std::logic_error) << "the frame holds a prefix";
    auto borrower = grant.pinFrame(frame);
    page = PhysicalPagePool::CommittedPage();
    EXPECT_FALSE(grant.prepareAppend(frame, 32));
    borrower = {};
    // The prefix still exists: the append extends it without rewriting its bytes.
    auto next = grant.prepareAppend(frame, 32);
    ASSERT_TRUE(next);
    std::vector<std::byte> next_bytes(32, std::byte{0x22});
    next->copyFrom(next_bytes);
    auto next_page = next->commit();
    ASSERT_EQ(std::memcmp(next_page.read().data(), write.data(), write.size()), 0);
    ASSERT_EQ(std::memcmp(next_page.read().data() + write.size(), next_bytes.data(), next_bytes.size()), 0);
}
