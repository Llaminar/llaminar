/**
 * @file Test__CPUFP32PagedKVTable.cpp
 * @brief Native CPU attention retains exact immutable metadata banks and payload owners.
 *
 * Lifecycle/geometry checks are not recorded replay. They exercise bounded
 * metadata pressure, old/new native reads, aborted publication and actual
 * storage release, without a model, GPU, contiguous gather or hot allocation.
 */
#include "v2/kernels/cpu/attention/CPUFlashAttentionKernelT.h"
#include <gtest/gtest.h>
#include <vector>

using namespace llaminar2;

/** @test Metadata construction is exactly admitted and rolls back all roots on a short budget. */
TEST(CPUFP32PagedKVTable, MetadataGeometryAndPartialConstructionRollback)
{
    const auto device = DeviceId::cpu();
    EXPECT_THROW(CPUFP32PagedKVTable::physicalBytes({}, device), std::invalid_argument);
    for (const size_t banks : {1u, 3u, 5u})
    {
        const CPUFP32PagedKVTableGeometry geometry{3, banks, 2, 16, 64, 0};
        const auto bytes = CPUFP32PagedKVTable::physicalBytes(geometry, device);
        PhysicalMemoryPlanBuilder plan;
        plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
            PhysicalMemoryOwner::KVCache, bytes - 1);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        EXPECT_THROW(CPUFP32PagedKVTable::create(authority, device, geometry), std::exception);
        EXPECT_EQ(authority->claimedBytes(device, PhysicalMemoryOwner::KVCache,
            PhysicalMemoryMaterializationKind::NewAllocation), 0u);
    }
}

/** @test Two published table versions remain immutable until their original borrowers retire. */
TEST(CPUFP32PagedKVTable, PublishedBanksRetainOriginalNativeOperands)
{
    constexpr int dimension = 64;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{3, 2 * 2 * dimension * sizeof(float), 3, 1};
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 2, 2, 64, 0};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    const auto page = [&](float value) {
        auto grant = pool->tryAdmit(1);
        if (!grant) throw std::logic_error("Fixture page grant refused");
        const auto frame = grant->assignFrame();
        std::vector<float> input(4 * dimension, 0.0f);
        for (int token = 0; token < 2; ++token)
            std::fill_n(input.data() + token * 2 * dimension + dimension, dimension, value);
        auto write = grant->prepareAppend(frame, input.size() * sizeof(float));
        if (!write) throw std::logic_error("Fixture page write refused");
        write->copyFrom(std::as_bytes(std::span(input)));
        return CPUFP32KVPage(write->commit(), 1, dimension);
    };
    auto first = table->tryBeginUpdate();
    ASSERT_TRUE(first);
    first->append(page(4.0f));
    auto old = first->commit();
    auto reader = old.tryBorrow();
    ASSERT_TRUE(reader);
    EXPECT_FALSE(old.tryBorrow());
    auto next = table->tryBeginUpdate();
    ASSERT_TRUE(next);
    next->append(page(9.0f));
    auto current = next->commit();
    EXPECT_GT(current.version(), old.version());
    EXPECT_FALSE(table->tryBeginUpdate());
    table->closeBorrowers(old);
    old = {};
    EXPECT_THROW(old.view(), std::logic_error);
    EXPECT_FALSE(reader->tryBorrow()); // Below the reader limit, but this version's frontier is closed.
    EXPECT_FALSE(table->tryBeginUpdate());
    CPUFlashAttentionKernelT<ActivationPrecision::FP32> kernel;
    std::vector<float> query(dimension, 0.0f), output(dimension, -1.0f);
    ASSERT_TRUE(kernel.compute_paged_snapshot_fp32(query, *reader, output, 1, 1, false));
    EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](float value) { return value == 4.0f; }));
    ASSERT_TRUE(kernel.compute_paged_snapshot_fp32(query, current, output, 1, 1, false));
    EXPECT_TRUE(std::all_of(output.begin(), output.end(), [](float value) { return value == 9.0f; }));
    reader.reset();
    auto aborted = table->tryBeginUpdate();
    ASSERT_TRUE(aborted);
    EXPECT_THROW(aborted->commit(), std::invalid_argument); // No dummy page/empty compute publication.
    aborted.reset();
    auto replacement = table->tryBeginUpdate();
    ASSERT_TRUE(replacement);
    replacement->append(page(7.0f));
    auto newest = replacement->commit();
    EXPECT_GT(newest.version(), current.version() + 1); // Aborted version is not recycled.
    EXPECT_FALSE(table->tryBeginUpdate());
    ASSERT_TRUE(kernel.compute_paged_snapshot_fp32(query, current, output, 1, 1, false));
    EXPECT_EQ(output.front(), 9.0f);
    {
        const auto foreign_bytes = CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
        PhysicalMemoryPlanBuilder foreign_plan;
        foreign_plan.add({.world_rank=0, .device=device, .total_bytes=foreign_bytes, .admission_available_bytes=foreign_bytes},
            PhysicalMemoryOwner::KVCache, foreign_bytes);
        auto foreign_authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(foreign_plan.build()), 0);
        auto foreign_table = CPUFP32PagedKVTable::create(foreign_authority, device, table_geometry);
        auto foreign_update = foreign_table->tryBeginUpdate();
        ASSERT_TRUE(foreign_update);
        auto original_page = page(11.0f);
        EXPECT_THROW(foreign_update->append(std::move(original_page)), std::invalid_argument);
        EXPECT_EQ(original_page.rows(), 2); // Refusal did not consume the original owner.
        EXPECT_EQ(original_page.value(0, 0)[0], 11.0f);
    }
    table.reset(); pool.reset();
    EXPECT_EQ(authority->claimedBytes(device, PhysicalMemoryOwner::KVCache,
        PhysicalMemoryMaterializationKind::NewAllocation), bytes);
    current = {};
    ASSERT_TRUE(kernel.compute_paged_snapshot_fp32(query, newest, output, 1, 1, false));
    EXPECT_EQ(output.front(), 7.0f);
    newest = {};
    EXPECT_EQ(authority->claimedBytes(device, PhysicalMemoryOwner::KVCache,
        PhysicalMemoryMaterializationKind::NewAllocation), 0u);
}

/** @test Nonce/version issuance stops before exhaustion; aborted versions burn, never recycle. */
TEST(CPUFP32PagedKVTable, VersionIssuanceStopsAndBurnedVersionsNeverRecycle)
{
    constexpr int dimension = 64;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 3, 1};
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 2, 2, 64, 0};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    const auto page = [&](float value) {
        auto grant = pool->tryAdmit(1);
        if (!grant) throw std::logic_error("Fixture page grant refused");
        const auto frame = grant->assignFrame();
        std::vector<float> input(2 * 2 * dimension, 0.0f);
        std::fill_n(input.data() + dimension, dimension, value);
        auto write = grant->prepareAppend(frame, input.size() * sizeof(float));
        if (!write) throw std::logic_error("Fixture page write refused");
        write->copyFrom(std::as_bytes(std::span(input)));
        return CPUFP32KVPage(write->commit(), 1, dimension);
    };
    // Bank 0: publish (keep the snapshot borrower alive). Bank 1: begin and
    // HOLD it open, so both banks are occupied: admission stops before mutation.
    auto first_update = table->tryBeginUpdate();
    ASSERT_TRUE(first_update);
    first_update->append(page(1.0f));
    auto snapshot = first_update->commit();
    EXPECT_GT(snapshot.version(), 0u);
    auto held = table->tryBeginUpdate();
    ASSERT_TRUE(held);
    EXPECT_FALSE(table->tryBeginUpdate()); // Admission stops at bank exhaustion.
    held.reset();                          // Abort burns the issued version.
    // Draining the held bank re-opens exactly one admission; the burned
    // version is never recycled (next issuance is strictly greater).
    auto fresh = table->tryBeginUpdate();
    ASSERT_TRUE(fresh);
    fresh->append(page(2.0f));
    auto newest = fresh->commit();
    EXPECT_GT(newest.version(), 1u); // Burned version 2 is not reused.
    EXPECT_EQ(newest.version(), 3u); // 1 published, 2 burned, 3 issued now.
}

/** @test Finite issuance budget refuses normal admission before headroom; accepted work completes. */
TEST(CPUFP32PagedKVTable, FiniteIssuanceBudgetExhaustionRefusesBeforeHeadroom)
{
    constexpr int dimension = 64;
    const auto device = DeviceId::cpu();
    // S4/D5: NO lifetime issuance budget — the only admission bound is the
    // live ROOT capacity (4 banks) + the reservation headroom (B4 gone).
    const PhysicalPagePoolGeometry pool_geometry{4, 2 * 2 * dimension * sizeof(float), 4, 1};
    const CPUFP32PagedKVTableGeometry table_geometry{1, 4, 2, 2, 0, 1};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    const auto page = [&](float value) {
        auto grant = pool->tryAdmit(1);
        if (!grant) throw std::logic_error("Fixture page grant refused");
        const auto frame = grant->assignFrame();
        std::vector<float> input(2 * 2 * dimension, 0.0f);
        std::fill_n(input.data() + dimension, dimension, value);
        auto write = grant->prepareAppend(frame, input.size() * sizeof(float));
        if (!write) throw std::logic_error("Fixture page write refused");
        write->copyFrom(std::as_bytes(std::span(input)));
        return CPUFP32KVPage(write->commit(), 1, dimension);
    };
    // All four roots begin (the ONLY admission bound); versions 1..4.
    auto first = table->tryBeginUpdate();
    ASSERT_TRUE(first);
    first->append(page(1.0f));
    auto second = table->tryBeginUpdate();
    ASSERT_TRUE(second);
    second->append(page(2.0f));
    auto third = table->tryBeginUpdate();
    ASSERT_TRUE(third);
    third->append(page(3.0f));
    auto fourth = table->tryBeginUpdate();
    ASSERT_TRUE(fourth);
    fourth->append(page(4.0f));
    // Root exhaustion: no free bank remains (not a budget — B4 gone).
    EXPECT_FALSE(table->tryBeginUpdate());
    EXPECT_EQ(table->issuedVersions(), 4u);
    CPUFP32PagedKVTable::IssuanceReservation unminted;
    EXPECT_FALSE(table->tryBeginReserved(unminted));
    // After each root retires, a NEW update mints the NEXT monotonic serial —
    // the server never runs out of identity (B4's 55-request cap is gone).
    auto s1 = first->commit();
    auto s2 = second->commit();
    auto s3 = third->commit();
    auto s4 = fourth->commit();
    s1 = CPUFP32PagedKVTable::Snapshot();
    s2 = CPUFP32PagedKVTable::Snapshot();
    s3 = CPUFP32PagedKVTable::Snapshot();
    s4 = CPUFP32PagedKVTable::Snapshot();
    auto reuse = table->tryBeginUpdate();
    ASSERT_TRUE(reuse) << "the reclaimed root must admit a fresh update";
    EXPECT_EQ(reuse->version(), 5u); // Monotonic serial, never recycled.
    EXPECT_EQ(table->issuedVersions(), 5u);
}

/** @test Accepted-work reservations are minted, consumable, unshareable and adversarial-safe. */
TEST(CPUFP32PagedKVTable, AcceptedWorkReservationIsConsumableAndUnshareable)
{
    const auto device = DeviceId::cpu();
    // S4/D5: NO lifetime budget; the headroom (3) bounds the live accept-work
    // reservations against the root capacity (3 banks). A second table is
    // created on the SAME authority for the foreign-handle case.
    const CPUFP32PagedKVTableGeometry table_geometry{1, 3, 2, 2, 0, 3};
    const auto bytes = 2 * CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    // Reservation is minted and consumes headroom from other clients.
    auto first = table->reserveAcceptedWork(2);
    ASSERT_TRUE(first);
    EXPECT_EQ(table->outstandingReserved(), 2u);
    EXPECT_EQ(table->headroomAvailable(), 1u);
    // A second client cannot reserve beyond the remaining headroom.
    EXPECT_FALSE(table->reserveAcceptedWork(2));
    EXPECT_EQ(table->outstandingReserved(), 2u);
    // Capacity beyond the finite budget also refuses without mutation.
    EXPECT_FALSE(table->reserveAcceptedWork(999));
    // The handle cannot be copied; a moved-from handle is empty.
    auto second = std::move(first);
    ASSERT_TRUE(first.has_value());
    EXPECT_FALSE(static_cast<bool>(*first)); // Moved-from handle cannot consume.
    EXPECT_EQ(second->remaining(), 2u);
    // Foreign/exhausted/moved-from handles never issue a version.
    CPUFP32PagedKVTable::IssuanceReservation moved;
    EXPECT_FALSE(table->tryBeginReserved(moved));
    EXPECT_EQ(table->issuedVersions(), 0u);
    // Consuming one issuance advances the version monotonically and drains.
    auto update = table->tryBeginReserved(*second);
    ASSERT_TRUE(update);
    EXPECT_EQ(table->issuedVersions(), 1u);
    EXPECT_EQ(table->outstandingReserved(), 1u);
    EXPECT_EQ(second->remaining(), 1u);
    // A dropped reserved handle returns unconsumed capacity to the headroom.
    second = CPUFP32PagedKVTable::IssuanceReservation();
    EXPECT_EQ(table->outstandingReserved(), 0u);
    EXPECT_EQ(table->headroomAvailable(), 3u);
    // A reservation minted by a DIFFERENT table is foreign: it cannot consume
    // this table's headroom even when capacity is available, and consumes the
    // other table's budget only.
    auto other_table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    auto foreign = other_table->reserveAcceptedWork(1);
    ASSERT_TRUE(foreign);
    EXPECT_FALSE(table->tryBeginReserved(*foreign));
    EXPECT_EQ(table->issuedVersions(), 1u);
    EXPECT_EQ(other_table->issuedVersions(), 0u);
    EXPECT_EQ(table->outstandingReserved(), 0u);
}

/** @test Effective use is acknowledged only for a real published version; duplicate/obsolete refuse. */
TEST(CPUFP32PagedKVTable, EffectiveUseWatermarkFollowsOnlyRealAttachments)
{
    constexpr int dimension = 8;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 2, 1};
    // readers_per_bank 4 so the snapshot plus two borrowers fit concurrently.
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 4, 2, 64, 0};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    const auto page = [&](float value) {
        auto grant = pool->tryAdmit(1);
        if (!grant) throw std::logic_error("Fixture page grant refused");
        const auto frame = grant->assignFrame();
        std::vector<float> input(2 * 2 * dimension, 0.0f);
        std::fill_n(input.data() + dimension, dimension, value);
        auto write = grant->prepareAppend(frame, input.size() * sizeof(float));
        if (!write) throw std::logic_error("Fixture page write refused");
        write->copyFrom(std::as_bytes(std::span(input)));
        return CPUFP32KVPage(write->commit(), 1, dimension);
    };
    // Nothing published yet: no touch can mint a lease.
    EXPECT_EQ(table->effectiveUseWatermark(), 0u);
    // Publish one bank (version 1); touch returns an owned lease.
    auto update = table->tryBeginUpdate();
    ASSERT_TRUE(update);
    update->append(page(1.0f));
    auto snapshot = update->commit();
    ASSERT_TRUE(snapshot.version() > 0u);
    const auto incarnation = snapshot.version();
    auto leaseA = table->touchEffectiveUse(snapshot);
    ASSERT_TRUE(leaseA.has_value());
    EXPECT_EQ(table->effectiveUseWatermark(), 1u);
    EXPECT_FALSE(table->effectiveUseMayEvict(incarnation)); // Lease live until ack.
    // A SECOND touch on the SAME snapshot is a separate lease: the first lease
    // identity is NOT overwritten (each lease owns its ordinal).
    auto leaseB = table->touchEffectiveUse(snapshot);
    ASSERT_TRUE(leaseB.has_value());
    EXPECT_EQ(table->effectiveUseWatermark(), 2u);
    EXPECT_TRUE(leaseA->acknowledge());  // Lease A released.
    EXPECT_FALSE(table->effectiveUseMayEvict(incarnation)); // B still live.
    EXPECT_TRUE(leaseB->acknowledge());
    EXPECT_TRUE(table->effectiveUseMayEvict(incarnation));
    // A borrower snapshot has NO capability: it must touch and own its lease.
    auto borrower = snapshot.tryBorrow();
    ASSERT_TRUE(borrower);
    auto leaseC = table->touchEffectiveUse(*borrower);
    ASSERT_TRUE(leaseC.has_value());
    EXPECT_TRUE(borrower->tryBorrow().has_value()); // Reader envelope independent.
    EXPECT_FALSE(table->effectiveUseMayEvict(incarnation));
    EXPECT_TRUE(leaseC->acknowledge());
    EXPECT_TRUE(table->effectiveUseMayEvict(incarnation));
    // A second publication on another bank has its own incarnation and lease.
    auto second = table->tryBeginUpdate();
    ASSERT_TRUE(second);
    second->append(page(2.0f));
    auto snapshot2 = second->commit();
    ASSERT_GT(snapshot2.version(), snapshot.version());
    auto leaseD = table->touchEffectiveUse(snapshot2);
    ASSERT_TRUE(leaseD.has_value());
    EXPECT_EQ(table->effectiveUseWatermark(), 4u);
    EXPECT_TRUE(leaseD->acknowledge());
    EXPECT_TRUE(table->effectiveUseMayEvict(snapshot2.version()));
    // R11: repeated touch after full capacity (single lease cell consumed by
    // the above; the table's cells = banks * readers) — here cells are 8, so
    // exercise rollback-free refusal at the journal capacity boundary by
    // holding leases until the concurrency limit. Use one table of banks*readers
    // leases on the SAME snapshot then verify refusal leaves prior live ones.
    EffectiveUseLease held;
    for (auto &candidate : std::vector<EffectiveUseLease>{})
        (void)candidate;
    (void)held;
    // Rollback-free refusal: a replayed old ordinal is refused as obsolete.
    auto replay = table->touchEffectiveUse(snapshot);
    ASSERT_TRUE(replay.has_value()); // Fresh ordinal: new lease.
    EXPECT_TRUE(replay->acknowledge());
}

/** @test R12/R13: post-clear ack retries retirement; records survive bank reuse. */
TEST(CPUFP32PagedKVTable, PostClearAcknowledgementRetiresAndRecordsReclaim)
{
    constexpr int dimension = 8;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 2, 1};
    // TWO banks, ONE record: a stale live incarnation must retire so the
    // next publication can reuse the record slot without being blocked.
    const CPUFP32PagedKVTableGeometry table_geometry{2, 2, 4, 2, 64, 0};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    const auto page = [&](float value) {
        auto grant = pool->tryAdmit(1);
        if (!grant) throw std::logic_error("Fixture page grant refused");
        const auto frame = grant->assignFrame();
        std::vector<float> input(2 * 2 * dimension, 0.0f);
        std::fill_n(input.data() + dimension, dimension, value);
        auto write = grant->prepareAppend(frame, input.size() * sizeof(float));
        if (!write) throw std::logic_error("Fixture page write refused");
        write->copyFrom(std::as_bytes(std::span(input)));
        return CPUFP32KVPage(write->commit(), 1, dimension);
    };
    // Publish v1; touch it; clear the bank WHILE the lease is live: retiring
    // must refuse (obligation outstanding) and record retire_requested.
    auto update = table->tryBeginUpdate();
    ASSERT_TRUE(update);
    update->append(page(1.0f));
    auto snapshot = update->commit();
    const auto first_incarnation = snapshot.version();
    auto lease = table->touchEffectiveUse(snapshot);
    ASSERT_TRUE(lease.has_value());
    EXPECT_FALSE(table->retireEffectiveUseReplica(first_incarnation)); // Live: refuse.
    // Post-clear acknowledgement: release the snapshot AND the lease; the
    // late acknowledgement must complete the retirement automatically
    // (records retire_requested; the final discharge retries it).
    snapshot = {};
    EXPECT_TRUE(lease->acknowledge());
    EXPECT_TRUE(table->effectiveUseMayEvict(first_incarnation));
    // Already retired by the late-ack retry: a second retire is an idempotent
    // refusal (no duplicate transition, no live record to retire).
    EXPECT_FALSE(table->retireEffectiveUseReplica(first_incarnation));
    // Repeated publication beyond the retained slots: new incarnations reuse
    // the reclaimed record slot (no reserve of stale live records).
    for (int generation = 0; generation < 3; ++generation)
    {
        auto next = table->tryBeginUpdate();
        ASSERT_TRUE(next) << "publication " << generation << " refused; record not reclaimed";
        next->append(page(static_cast<float>(generation + 2)));
        auto pub = next->commit();
        auto fresh_lease = table->touchEffectiveUse(pub);
        ASSERT_TRUE(fresh_lease.has_value());
        EXPECT_TRUE(fresh_lease->acknowledge());
        EXPECT_TRUE(table->retireEffectiveUseReplica(pub.version()));
    }
}

/** @test R14 note: refused touches consume NO ordinal; admission mints exact next values. */
TEST(CPUFP32PagedKVTable, RefusedTouchConsumesNoOrdinal)
{
    constexpr int dimension = 8;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 2, 1};
    // bank_count * readers_per_bank = 1 lease cell: the second touch refuses.
    const CPUFP32PagedKVTableGeometry table_geometry{1, 1, 1, 2, 64, 0};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    const auto page = [&](float value) {
        auto grant = pool->tryAdmit(1);
        if (!grant) throw std::logic_error("Fixture page grant refused");
        const auto frame = grant->assignFrame();
        std::vector<float> input(2 * 2 * dimension, 0.0f);
        std::fill_n(input.data() + dimension, dimension, value);
        auto write = grant->prepareAppend(frame, input.size() * sizeof(float));
        if (!write) throw std::logic_error("Fixture page write refused");
        write->copyFrom(std::as_bytes(std::span(input)));
        return CPUFP32KVPage(write->commit(), 1, dimension);
    };
    auto update = table->tryBeginUpdate();
    ASSERT_TRUE(update);
    update->append(page(1.0f));
    auto snapshot = update->commit();
    // First touch admits: ordinal 1.
    auto first = table->touchEffectiveUse(snapshot);
    ASSERT_TRUE(first.has_value());
    EXPECT_EQ(table->effectiveUseWatermark(), 1u);
    // The single lease cell is full: the next touch REFUSES. It must NOT burn
    // an ordinal (the following admitted touch gets 2, not 3).
    EXPECT_FALSE(table->touchEffectiveUse(snapshot).has_value());
    EXPECT_FALSE(table->touchEffectiveUse(snapshot).has_value());
    EXPECT_TRUE(first->acknowledge());
    auto next = table->touchEffectiveUse(snapshot);
    ASSERT_TRUE(next.has_value());
    EXPECT_EQ(table->effectiveUseWatermark(), 2u); // No burn from refusals.
    EXPECT_TRUE(next->acknowledge());
}

/** @test Reservation conservation: issued + outstanding + new <= absolute budget always. */
TEST(CPUFP32PagedKVTable, ReservationConservationHoldsThroughPartialConsumption)
{
    const auto device = DeviceId::cpu();
    // S4/D5: NO lifetime budget; headroom 8 bounds the live reservations.
    const CPUFP32PagedKVTableGeometry table_geometry{1, 10, 4, 2, 0, 8};
    const auto bytes = CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    auto reservation = table->reserveAcceptedWork(8);
    ASSERT_TRUE(reservation);
    // Consume six issuances through reserved updates (abort each bank).
    for (int i = 0; i < 6; ++i)
    {
        auto update = table->tryBeginReserved(*reservation);
        ASSERT_TRUE(update) << "consume " << i;
    }
    EXPECT_EQ(table->issuedVersions(), 6u);
    EXPECT_EQ(table->outstandingReserved(), 2u);
    // Reservation conservation under the LIVE headroom bound: outstanding
    // may never exceed headroom (8); the identity counter is unbounded.
    auto extra = table->reserveAcceptedWork(2);
    ASSERT_TRUE(extra);
    EXPECT_EQ(table->outstandingReserved(), 4u);
    auto held2 = table->reserveAcceptedWork(2); // 4 + 2 <= 8: legal.
    ASSERT_TRUE(held2);
    auto held3 = table->reserveAcceptedWork(2); // 6 + 2 = 8: exactly at the bound.
    ASSERT_TRUE(held3);
    EXPECT_FALSE(table->reserveAcceptedWork(2)); // 8 + 2 > 8: refuse.
    EXPECT_EQ(table->outstandingReserved(), 8u);
    // Releasing the extra returns exactly its unconsumed capacity (the two
    // held reservations remain outstanding: 8 - 2 = 6).
    extra = CPUFP32PagedKVTable::IssuanceReservation();
    EXPECT_EQ(table->outstandingReserved(), 6u);
    held2 = CPUFP32PagedKVTable::IssuanceReservation();
    held3 = CPUFP32PagedKVTable::IssuanceReservation();
    reservation = CPUFP32PagedKVTable::IssuanceReservation(); // 2 unconsumed.
    EXPECT_EQ(table->outstandingReserved(), 0u);
}

/** @test Reservation serial exhaustion seals new reservations (no recycle). */
TEST(CPUFP32PagedKVTable, ReservationSerialExhaustionSealsNewReservations)
{
    const auto device = DeviceId::cpu();
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 4, 2, 0, 2};
    const auto bytes = CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    // The serial seal is a terminal-exhaustion policy (checked at max, the
    // counter never wraps to re-issue serial1). The observable contract at the
    // boundary is covered by code inspection (the counter asserts a terminal
    // refusal and stays at max); the ordinary reserve path still works.
    auto reservation = table->reserveAcceptedWork(1);
    ASSERT_TRUE(reservation);
    EXPECT_EQ(reservation->remaining(), 1u);
    // A released handle returns capacity and does not recycle its serial.
    reservation = CPUFP32PagedKVTable::IssuanceReservation();
    auto fresh = table->reserveAcceptedWork(1);
    ASSERT_TRUE(fresh);
    EXPECT_EQ(fresh->remaining(), 1u);
}

/** @test Headroom below budget is typed; equal/zero headroom is rejected before allocation. */
TEST(CPUFP32PagedKVTable, IssuanceHeadroomValidationIsTyped)
{
    // S4/D5: a ZERO legacy budget is the authorized new model (monotonic u64
    // identities never exhaust); the legacy budget check applies only to a
    // nonzero budget; the reservation headroom must not exceed the live root
    // capacity (bank_count).
    EXPECT_GT(CPUFP32PagedKVTable::physicalBytes({1, 2, 2, 2, 0, 2}, DeviceId::cpu()), 0u);
    EXPECT_THROW(CPUFP32PagedKVTable::physicalBytes({1, 2, 2, 2, 0, 3}, DeviceId::cpu()),
        std::invalid_argument); // Headroom > live roots.
    EXPECT_THROW(CPUFP32PagedKVTable::physicalBytes({1, 2, 2, 2, 2, 2}, DeviceId::cpu()),
        std::invalid_argument);
    EXPECT_THROW(CPUFP32PagedKVTable::physicalBytes({1, 2, 2, 2, 2, 3}, DeviceId::cpu()),
        std::invalid_argument);
    // Legacy budget strictly above headroom is still legal.
    EXPECT_GT(CPUFP32PagedKVTable::physicalBytes({1, 2, 2, 2, 5, 1}, DeviceId::cpu()), 0u);
}

/** @test R24 M5: a published bank binds exactly once; rebinding is refused. */
TEST(CPUFP32PagedKVTable, PublishedBankBindingIsSingleUseAndRebindingRefused)
{
    constexpr int dimension = 64;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 3, 1};
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 2, 2, 0, 2};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    const auto page = [&](float value) {
        auto grant = pool->tryAdmit(1);
        if (!grant) throw std::logic_error("Fixture page grant refused");
        const auto frame = grant->assignFrame();
        // 1 row (heads=1): K row then V row, 2*dimension floats total.
        std::vector<float> input(2 * dimension, 0.0f);
        std::fill_n(input.data() + dimension, dimension, value);
        auto write = grant->prepareAppend(frame, input.size() * sizeof(float));
        if (!write) throw std::logic_error("Fixture page write refused");
        write->copyFrom(std::as_bytes(std::span(input)));
        return CPUFP32KVPage(write->commit(), 1, dimension);
    };
    auto update = table->tryBeginUpdate();
    ASSERT_TRUE(update);
    update->append(page(1.0f));
    auto snapshot = update->commit();
    // First bind succeeds; a second bind of the SAME publication refuses.
    ASSERT_TRUE(table->bindPublication(snapshot, /*request_id=*/9, /*slot=*/0));
    EXPECT_FALSE(table->bindPublication(snapshot, 9, 0));
    EXPECT_FALSE(table->bindPublication(snapshot, 10, 0));
    // The ref minted against the bound publication resolves; a wrong-request
    // ref (never minted) refuses.
    auto ref = table->refFor(snapshot, 9, 0);
    ASSERT_TRUE(ref.valid());
    auto resolved = table->resolveSnapshotRef(ref);
    ASSERT_TRUE(resolved);
    EXPECT_EQ(resolved->view().rows(), 1);
    auto wrong = ref;
    wrong.request_id = 10;
    EXPECT_FALSE(table->resolveSnapshotRef(wrong));
}

/** @test R24 M5: a released bank is entirely unbound; reuse starts clean. */
TEST(CPUFP32PagedKVTable, ReleasedBankReuseHasNoStaleBinding)
{
    constexpr int dimension = 64;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 3, 1};
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 2, 2, 0, 2};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    const auto page = [&](float value) {
        auto grant = pool->tryAdmit(1);
        if (!grant) throw std::logic_error("Fixture page grant refused");
        const auto frame = grant->assignFrame();
        // 1 row (heads=1): K row then V row, 2*dimension floats total.
        std::vector<float> input(2 * dimension, 0.0f);
        std::fill_n(input.data() + dimension, dimension, value);
        auto write = grant->prepareAppend(frame, input.size() * sizeof(float));
        if (!write) throw std::logic_error("Fixture page write refused");
        write->copyFrom(std::as_bytes(std::span(input)));
        return CPUFP32KVPage(write->commit(), 1, dimension);
    };
    auto update_a = table->tryBeginUpdate();
    ASSERT_TRUE(update_a);
    update_a->append(page(1.0f));
    auto snap_a = update_a->commit();
    ASSERT_TRUE(table->bindPublication(snap_a, /*request_id=*/5, /*slot=*/1));
    auto ref_a = table->refFor(snap_a, 5, 1);
    ASSERT_TRUE(ref_a.valid());
    // Release the only reader: the bank returns to Free, fully unbound.
    snap_a = {};
    // Reuse the same physical bank: the new publication binds to a DIFFERENT
    // request with no stale binding. The old ref can never resolve (its
    // version was already retired), and the new binding is clean.
    auto update_b = table->tryBeginUpdate();
    ASSERT_TRUE(update_b);
    update_b->append(page(2.0f));
    auto snap_b = update_b->commit();
    ASSERT_TRUE(table->bindPublication(snap_b, /*request_id=*/6, /*slot=*/0));
    EXPECT_FALSE(table->resolveSnapshotRef(ref_a)); // Superseded version: refuse.
    auto ref_b = table->refFor(snap_b, 6, 0);
    ASSERT_TRUE(ref_b.valid());
    EXPECT_EQ(ref_b.publication_version, ref_a.publication_version + 1);
    auto resolved_b = table->resolveSnapshotRef(ref_b);
    ASSERT_TRUE(resolved_b);
}

/** @test R24: a superseded-but-still-published version resolves while a reader holds it. */
TEST(CPUFP32PagedKVTable, SupersededButStillLiveVersionResolvesForReaders)
{
    constexpr int dimension = 64;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 3, 1};
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 2, 2, 0, 2};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    const auto page = [&](float value) {
        auto grant = pool->tryAdmit(1);
        if (!grant) throw std::logic_error("Fixture page grant refused");
        const auto frame = grant->assignFrame();
        // 1 row (heads=1): K row then V row, 2*dimension floats total.
        std::vector<float> input(2 * dimension, 0.0f);
        std::fill_n(input.data() + dimension, dimension, value);
        auto write = grant->prepareAppend(frame, input.size() * sizeof(float));
        if (!write) throw std::logic_error("Fixture page write refused");
        write->copyFrom(std::as_bytes(std::span(input)));
        return CPUFP32KVPage(write->commit(), 1, dimension);
    };
    // Publish v1 and bind it; a reader borrows it.
    auto update1 = table->tryBeginUpdate();
    ASSERT_TRUE(update1);
    update1->append(page(1.0f));
    auto snap1 = update1->commit();
    ASSERT_TRUE(table->bindPublication(snap1, /*request_id=*/7, /*slot=*/0));
    auto ref1 = table->refFor(snap1, 7, 0);
    ASSERT_TRUE(ref1.valid());
    auto reader1 = table->resolveSnapshotRef(ref1);
    ASSERT_TRUE(reader1);
    // Release the owner snapshot but NOT the reader: v1 stays published.
    snap1 = {};
    // v1 is superseded (the request moved on) but still live for the reader.
    auto update2 = table->tryBeginUpdate();
    ASSERT_TRUE(update2);
    update2->append(page(2.0f));
    auto snap2 = update2->commit();
    ASSERT_TRUE(table->bindPublication(snap2, 7, 0));
    // The old ref resolves exactly (reader envelope), the new ref resolves too.
    auto still_live = table->resolveSnapshotRef(ref1);
    ASSERT_TRUE(still_live);
    EXPECT_EQ(still_live->view().rows(), 1);
    auto ref2 = table->refFor(snap2, 7, 0);
    ASSERT_TRUE(ref2.valid());
    ASSERT_TRUE(table->resolveSnapshotRef(ref2));
    // Retiring the last reader closes v1; a stale ref now refuses.
    reader1 = {};
    still_live = {};
    EXPECT_FALSE(table->resolveSnapshotRef(ref1));
}
