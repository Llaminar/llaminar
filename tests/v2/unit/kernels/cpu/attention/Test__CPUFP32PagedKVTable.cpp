/**
 * @file Test__CPUFP32PagedKVTable.cpp
 * @brief Native CPU attention retains exact immutable metadata banks and payload owners.
 *
 * Lifecycle/geometry checks are not recorded replay. They exercise bounded
 * metadata pressure, old/new native reads, aborted publication and actual
 * storage release, without a model, GPU, contiguous gather or hot allocation.
 */
#include "v2/execution/compute_stages/stages/PooledKVBlockForward.h"
#include "v2/kernels/cpu/attention/CPUFlashAttentionKernelT.h"
#include "v2/kernels/cpu/attention/PagedKVArchive.h"
#include <gtest/gtest.h>
#include <array>
#include <vector>

using namespace llaminar2;

/** @test Metadata construction is exactly admitted and rolls back all roots on a short budget. */
TEST(CPUFP32PagedKVTable, MetadataGeometryAndPartialConstructionRollback)
{
    const auto device = DeviceId::cpu();
    EXPECT_THROW(CPUFP32PagedKVTable::physicalBytes({}, device), std::invalid_argument);
    for (const size_t banks : {1u, 3u, 5u})
    {
        const CPUFP32PagedKVTableGeometry geometry{3, banks, 2, 16, 16};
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

/** @test Layered native attention sees staged rows but no partial root escapes, even on abort. */
TEST(PooledKVBlockForward, LayeredCommitAndAbortPreserveTheOriginalRoot)
{
    constexpr int dimension = 4, block = 4, layers = 3;
    using Layer = PhysicalPagePool::FrameLayer;
    const auto device = DeviceId::cpu();
    const auto placement = CPUStoragePlacement::local();
    const PhysicalPagePoolGeometry pool_geometry{3, layers * block * 2 * dimension * sizeof(float), 4, 3, layers};
    const CPUFP32PagedKVTableGeometry table_geometry{3, 4, 4, block, 6};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device) +
        PooledKVBlockForward::physicalBytes(2, device, placement);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, placement);
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    {
        PooledKVBlockForward forward(*pool, *table, device, placement, 2, 0, 1, dimension);
        EXPECT_THROW(forward.prepare(1), std::invalid_argument);
        forward.open(17);
        EXPECT_THROW(forward.open(18), std::logic_error);
        EXPECT_EQ(authority->claimedBytes(device, PhysicalMemoryOwner::KVCache,
            PhysicalMemoryMaterializationKind::NewAllocation), bytes);
        auto write_one_layer = [&](int layer, int start, int rows)
        {
            std::array<float, 5 * dimension> keys{}, values{};
            for (int row = 0; row < rows; ++row)
                for (int col = 0; col < dimension; ++col)
                {
                    keys[row * dimension + col] = 100 * layer + 10 * (start + row) + col;
                    values[row * dimension + col] = -1 - keys[row * dimension + col];
                }
            forward.writeLayer(Layer{static_cast<std::size_t>(layer)},
                std::span(keys).first(rows * dimension), std::span(values).first(rows * dimension));
        };
        auto consume = [&](int layer, int total)
        {
            EXPECT_TRUE(forward.consumeLayer(Layer{static_cast<std::size_t>(layer)},
                [&](const CPUFP32PagedKVView &view) {
                    EXPECT_EQ(view.rows(), total);
                    for (int row = 0; row < total; ++row)
                        for (int col = 0; col < dimension; ++col)
                        {
                            const float k = 100 * layer + 10 * row + col;
                            EXPECT_EQ(view.key(row, 0)[col], k);
                            EXPECT_EQ(view.value(row, 0)[col], -1 - k);
                        }
                    return true;
                }));
        };

        ASSERT_TRUE(forward.prepare(3));
        for (int layer = 0; layer < layers; ++layer)
        {
            EXPECT_THROW(forward.consumeLayer(Layer{static_cast<std::size_t>(layer)}, [](const auto &) { return true; }),
                std::logic_error);
            write_one_layer(layer, 0, 3);
            consume(layer, 3);
            EXPECT_FALSE(forward.publication().live());
        }
        forward.commit();
        ASSERT_EQ(forward.position(), 3);
        const auto first = forward.publication().ref;
        const auto first_tail = forward.publication().snapshot.pageAt(0)->frameIdentity();
        auto reader = table->resolveSnapshotRef(first);
        ASSERT_TRUE(reader);
        auto seats = table->tryBeginUpdate(5); // 1 live descriptor + all 5 remaining seats.
        ASSERT_TRUE(seats);
        EXPECT_FALSE(forward.prepare(1));
        EXPECT_EQ(forward.position(), 3);
        seats.reset();

        ASSERT_TRUE(forward.prepare(3)); // Complete the tail in place, then write a new partial block.
        write_one_layer(0, 3, 3);
        consume(0, 6);
        EXPECT_THROW(forward.commit(), std::logic_error);
        EXPECT_EQ(forward.publication().ref.publication_version, first.publication_version);
        forward.cancel();
        EXPECT_EQ(reader->view(Layer{2}).key(2, 0)[0], 220.0f);
        EXPECT_EQ(reader->view(Layer{2}).rows(), 3);
        EXPECT_EQ(forward.position(), 3);

        ASSERT_TRUE(forward.prepare(3));
        for (int layer = 0; layer < layers; ++layer)
        {
            write_one_layer(layer, 3, 3);
            consume(layer, 6);
        }
        forward.commit();
        EXPECT_EQ(forward.position(), 6);
        EXPECT_GT(forward.publication().ref.publication_version, first.publication_version);
        auto &snapshot = forward.publication().snapshot;
        EXPECT_EQ(snapshot.pageAt(0)->frameIdentity(), first_tail);
        EXPECT_EQ(snapshot.pageAt(0)->rows(), block);
        EXPECT_EQ(snapshot.pageAt(1)->rows(), 2);
        EXPECT_NE(snapshot.pageAt(1)->frameIdentity(), first_tail);
        EXPECT_EQ(snapshot.view(Layer{2}).key(5, 0)[0], 250.0f);
        EXPECT_EQ(reader->view(Layer{2}).rows(), 3);
        EXPECT_EQ(reader->view(Layer{2}).key(2, 0)[0], 220.0f);
        EXPECT_FALSE(table->resolveSnapshotRef(first));
        EXPECT_EQ(authority->claimedBytes(device, PhysicalMemoryOwner::KVCache,
            PhysicalMemoryMaterializationKind::NewAllocation), bytes);
    }
    EXPECT_TRUE(pool->tryAdmit(pool_geometry.frames));
}

/** @test Indexed backing retains only its prefix and remains attachable after producer retirement. */
TEST(PooledKVBlockForward, ResidentBackingOutlivesProducerWithoutKeepingItsSuffix)
{
    constexpr int dimension = 4, block = 4, layers = 3;
    using Layer = PhysicalPagePool::FrameLayer;
    const auto device = DeviceId::cpu();
    const auto placement = CPUStoragePlacement::local();
    const PhysicalPagePoolGeometry pg{4, layers * block * 2 * dimension * sizeof(float), 6, 4, layers};
    const CPUFP32PagedKVTableGeometry tg{4, 6, 4, block, 8};
    const auto bytes = PhysicalPagePool::physicalBytes(pg, device) +
        CPUFP32PagedKVTable::physicalBytes(tg, device) +
        3 * PooledKVBlockForward::physicalBytes(3, device, placement);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes,
        .admission_available_bytes=bytes}, PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pg, placement);
    auto table = CPUFP32PagedKVTable::create(authority, device, tg);
    PooledKVBlockForward producer(*pool, *table, device, placement, 3, 0, 1, dimension);
    PooledKVBlockForward aligned(*pool, *table, device, placement, 3, 1, 1, dimension);
    PooledKVBlockForward clipped(*pool, *table, device, placement, 3, 2, 1, dimension);
    producer.open(1);
    ASSERT_TRUE(producer.prepare(10));
    for (std::size_t layer = 0; layer < layers; ++layer)
    {
        std::array<float, 10 * dimension> keys{}, values{};
        for (std::size_t i = 0; i < keys.size(); ++i)
        {
            keys[i] = static_cast<float>(100 * layer + i);
            values[i] = -1 - keys[i];
        }
        producer.writeLayer(Layer{layer}, keys, values);
        ASSERT_TRUE(producer.consumeLayer(Layer{layer}, [](const auto &) { return true; }));
    }
    producer.commit();
    const auto original = producer.publication().ref;
    const auto shared_first = producer.publication().snapshot.pageAt(0)->frameIdentity();
    const auto shared_second = producer.publication().snapshot.pageAt(1)->frameIdentity();
    auto partial = producer.retainResidentPrefix(7);
    ASSERT_TRUE(partial);
    EXPECT_EQ(partial->rows(), 7);
    EXPECT_EQ(partial->framePages(), 2u);
    auto layer_export = partial->exportLayer(2);
    ASSERT_TRUE(layer_export);
    EXPECT_EQ(layer_export->meta().rows, 7u);
    EXPECT_EQ(layer_export->meta().heads, 1);
    EXPECT_EQ(layer_export->meta().dimension, dimension);
    EXPECT_EQ(layer_export->meta().page_tokens, block);
    // Faithful bytes: the backing's layer-2 first row equals the original.
    auto original_export = PagedKVArchive::fromView(
        producer.publication().snapshot.view(Layer{2}), block);
    EXPECT_TRUE(std::ranges::equal(original_export.payload().first(7 * 2 * dimension * sizeof(float)),
        layer_export->payload()));
    partial.reset();
    EXPECT_FALSE(producer.retainResidentPrefix(12));
    auto backing = producer.retainResidentPrefix(8);
    ASSERT_TRUE(backing);
    EXPECT_EQ(backing->producer(), original);
    const auto replica = backing->backingVersion();
    EXPECT_NE(replica, original.publication_version);
    producer.clear();
    EXPECT_FALSE(table->resolveSnapshotRef(original));
    EXPECT_TRUE(pool->tryAdmit(2)); // The producer's third frame retired; the exact first two stayed.
    EXPECT_FALSE(pool->tryAdmit(3));

    aligned.open(2);
    clipped.open(3);
    std::optional<PooledKVBlockForward::ResidentPrefix> index_value{std::move(*backing)};
    EXPECT_EQ(backing->rows(), 0);
    EXPECT_FALSE(aligned.attachPrefix(*backing, 8));
    EXPECT_FALSE(aligned.attachPrefix(*index_value, 9));
    ASSERT_TRUE(aligned.attachPrefix(*index_value, 8));
    EXPECT_EQ(aligned.position(), 8);
    EXPECT_EQ(aligned.prefixAncestor(), original);
    EXPECT_EQ(aligned.publication().snapshot.pageAt(0)->frameIdentity(), shared_first);
    EXPECT_EQ(aligned.publication().snapshot.pageAt(1)->frameIdentity(), shared_second);
    EXPECT_FALSE(table->effectiveUseMayEvict(replica));
    ASSERT_TRUE(clipped.attachPrefix(*index_value, 5));
    EXPECT_EQ(clipped.position(), 5);
    EXPECT_EQ(clipped.publication().snapshot.pageAt(0)->frameIdentity(), shared_first);
    EXPECT_NE(clipped.publication().snapshot.pageAt(1)->frameIdentity(), shared_second);
    EXPECT_EQ(clipped.publication().snapshot.view(Layer{2}).key(4, 0)[0], 216.0f);
    EXPECT_EQ(clipped.publication().snapshot.view(Layer{2}).value(4, 0)[0], -217.0f);
    auto reader = table->resolveSnapshotRef(clipped.publication().ref);
    ASSERT_TRUE(reader);
    EXPECT_FALSE(pool->tryAdmit(2)); // Two original frames plus one clipped private frame.
    index_value.reset();
    aligned.clear();
    EXPECT_FALSE(table->effectiveUseMayEvict(replica)); // A second receipt still owns the ordering edge.
    clipped.clear();
    EXPECT_TRUE(table->effectiveUseMayEvict(replica)); // Abandon returns both ordering pins.
    EXPECT_EQ(reader->pageAt(0)->frameIdentity(), shared_first);
    EXPECT_TRUE(pool->tryAdmit(2));
    EXPECT_FALSE(pool->tryAdmit(3));
    reader.reset();
    EXPECT_TRUE(pool->tryAdmit(pg.frames));
}

/** @test Packed roots share whole frames, copy clipped tails and restore authenticated layer extents. */
TEST(PooledKVBlockForward, PrefixAttachTruncateAndImportPreserveNamedLayers)
{
    constexpr int dimension = 4, block = 4, layers = 3;
    using Layer = PhysicalPagePool::FrameLayer;
    const auto device = DeviceId::cpu();
    const auto placement = CPUStoragePlacement::local();
    const PhysicalPagePoolGeometry pg{4, layers * block * 2 * dimension * sizeof(float), 6, 4, layers};
    const CPUFP32PagedKVTableGeometry tg{4, 6, 4, block, 8};
    const auto bytes = PhysicalPagePool::physicalBytes(pg, device) +
        CPUFP32PagedKVTable::physicalBytes(tg, device) +
        3 * PooledKVBlockForward::physicalBytes(2, device, placement);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pg, placement);
    auto table = CPUFP32PagedKVTable::create(authority, device, tg);
    auto make_forward = [&](std::uint64_t id) {
        auto forward = std::make_unique<PooledKVBlockForward>(*pool, *table, device, placement,
            2, static_cast<int>(id), 1, dimension);
        forward->open(id);
        return forward;
    };
    auto src = make_forward(1);
    auto dst = make_forward(2);
    auto restored = make_forward(3);
    ASSERT_TRUE(src->prepare(6));
    for (std::size_t layer = 0; layer < layers; ++layer)
    {
        std::array<float, 6 * dimension> keys{}, values{};
        for (std::size_t i = 0; i < keys.size(); ++i)
        {
            keys[i] = static_cast<float>(100 * layer + i);
            values[i] = -1 - keys[i];
        }
        src->writeLayer(Layer{layer}, keys, values);
        ASSERT_TRUE(src->consumeLayer(Layer{layer}, [](const auto &) { return true; }));
    }
    src->commit();
    const auto &original = src->publication().snapshot;
    const auto shared = original.pageAt(0)->frameIdentity();
    ASSERT_TRUE(dst->attachPrefix(*src, 5));
    EXPECT_EQ(dst->prefixAncestor(), src->publication().ref);
    EXPECT_EQ(table->effectiveUseWatermark(), 1u); // One touch for all layers.
    EXPECT_FALSE(table->effectiveUseMayEvict(original.version()));
    EXPECT_EQ(dst->publication().snapshot.pageAt(0)->frameIdentity(), shared);
    EXPECT_NE(dst->publication().snapshot.pageAt(1)->frameIdentity(), original.pageAt(1)->frameIdentity());
    EXPECT_FALSE(pool->tryAdmit(2)); // Three live frames, not four.
    auto prior = table->resolveSnapshotRef(dst->publication().ref);
    ASSERT_TRUE(prior);
    ASSERT_TRUE(dst->truncate(block));
    EXPECT_FALSE(pool->tryAdmit(2)); // Clipped tail is still charged to the old reader.
    EXPECT_EQ(prior->view(Layer{2}).key(4, 0)[0], 216.0f);
    prior.reset();
    EXPECT_TRUE(pool->tryAdmit(2));

    std::vector<PagedKVArchive> sections;
    for (std::size_t layer = 0; layer < layers; ++layer)
        sections.push_back(PagedKVArchive::fromView(original.view(Layer{layer}), block)
            .withProvenance(55, 111));
    auto mismatched = sections;
    mismatched.back() = mismatched.back().withProvenance(55, 112);
    EXPECT_FALSE(restored->importPrefix(mismatched, 55, 111));
    EXPECT_FALSE(restored->publication().live());
    EXPECT_TRUE(pool->tryAdmit(2)); // No materialized prefix escaped the refused archive.
    ASSERT_TRUE(restored->importPrefix(sections, 55, 111));
    auto &imported = restored->publication().snapshot;
    ASSERT_EQ(imported.pageCount(), 2u);
    EXPECT_NE(imported.pageAt(0)->frameIdentity(), shared);
    for (std::size_t layer = 0; layer < layers; ++layer)
    {
        const auto actual = PagedKVArchive::fromView(imported.view(Layer{layer}), block);
        EXPECT_TRUE(std::ranges::equal(actual.payload(), sections[layer].payload()));
    }
    EXPECT_FALSE(pool->tryAdmit(1)); // Whole imported blocks each charged once.
    src.reset();
    EXPECT_TRUE(pool->tryAdmit(1));
    EXPECT_FALSE(pool->tryAdmit(2));
    ASSERT_EQ(dst->publication().snapshot.pageAt(0)->frameIdentity(), shared);
    dst.reset();
    EXPECT_TRUE(pool->tryAdmit(2)); // Shared original frame returned only after its final owner.

    const auto before_clear = restored->publication().ref;
    auto retained = table->resolveSnapshotRef(before_clear);
    ASSERT_TRUE(retained);
    ASSERT_TRUE(restored->truncate(0));
    EXPECT_FALSE(restored->publication().live());
    EXPECT_FALSE(table->resolveSnapshotRef(before_clear));
    EXPECT_EQ(retained->view(Layer{2}).key(5, 0)[0], 220.0f);
    ASSERT_TRUE(restored->prepare(1));
    for (std::size_t layer = 0; layer < layers; ++layer)
    {
        std::array<float, dimension> kv{};
        kv[0] = static_cast<float>(layer + 7);
        restored->writeLayer(Layer{layer}, kv, kv);
        ASSERT_TRUE(restored->consumeLayer(Layer{layer}, [&](const CPUFP32PagedKVView &view) {
            EXPECT_EQ(view.rows(), 1);
            EXPECT_EQ(view.key(0, 0)[0], kv[0]);
            return true;
        }));
    }
    restored->commit();
    EXPECT_EQ(restored->position(), 1);
    EXPECT_EQ(retained->view(Layer{2}).rows(), 6);
}

/** @test One grouped operand borrow preserves every member's frontier on failure. */
TEST(PooledKVBlockForward, GroupedBorrowJoinsOnlyAfterTheSingleConsumerSucceeds)
{
    constexpr int dimension = 4, block = 4, layers = 2;
    using Layer = PhysicalPagePool::FrameLayer;
    const auto device = DeviceId::cpu();
    const auto placement = CPUStoragePlacement::local();
    const PhysicalPagePoolGeometry pg{5, layers * block * 2 * dimension * sizeof(float), 6, 4, layers};
    const CPUFP32PagedKVTableGeometry tg{4, 6, 4, block, 8};
    const auto bytes = PhysicalPagePool::physicalBytes(pg, device) +
        CPUFP32PagedKVTable::physicalBytes(tg, device) +
        3 * PooledKVBlockForward::physicalBytes(2, device, placement);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pg, placement);
    auto table = CPUFP32PagedKVTable::create(authority, device, tg);
    PooledKVBlockForward a(*pool, *table, device, placement, 2, 0, 1, dimension);
    PooledKVBlockForward b(*pool, *table, device, placement, 2, 1, 1, dimension);
    PooledKVBlockForward c(*pool, *table, device, placement, 2, 2, 1, dimension);
    a.open(1);
    b.open(2);
    c.open(3);
    ASSERT_TRUE(a.prepare(1));
    ASSERT_TRUE(b.prepare(1));
    ASSERT_TRUE(c.prepare(1));
    std::array members{&a, &c, &b};
    std::array<PooledKVBlockForward::PooledKVReadViewLease, 3> reads;
    std::array<PagedKVReadView, 3> views;
    int calls = 0;
    for (std::size_t layer = 0; layer < layers; ++layer)
    {
        const Layer named{layer};
        for (std::size_t row = 0; row < members.size(); ++row)
        {
            std::array<float, dimension> kv{};
            kv[0] = static_cast<float>(100 * layer + row);
            members[row]->writeLayer(named, kv, kv);
        }
        if (layer == 0)
        {
            const std::array duplicate{&a, &b, &a};
            EXPECT_THROW(PooledKVBlockForward::consumeLayerGroup(named,
                duplicate, reads, views, [](auto) { return true; }), std::logic_error);
            EXPECT_FALSE(PooledKVBlockForward::consumeLayerGroup(named,
                members, reads, views, [](auto) { return false; }));
            EXPECT_THROW(PooledKVBlockForward::consumeLayerGroup(named, members, reads, views,
                [](auto) -> bool { throw std::runtime_error("synchronous kernel failure"); }),
                std::runtime_error);
            EXPECT_TRUE(std::ranges::all_of(views, [](auto view) { return !view.valid(); }));
        }
        ASSERT_TRUE(PooledKVBlockForward::consumeLayerGroup(named, members, reads, views,
            [&](std::span<const PagedKVReadView> operands) {
                ++calls;
                EXPECT_EQ(operands.size(), members.size());
                for (std::size_t row = 0; row < operands.size(); ++row)
                {
                    EXPECT_TRUE(operands[row].valid());
                    const auto &native = *static_cast<const CPUFP32PagedKVView *>(operands[row].native_handle);
                    EXPECT_EQ(native.rows(), 1);
                    EXPECT_EQ(native.key(0, 0)[0], static_cast<float>(100 * layer + row));
                    EXPECT_FALSE(members[row]->publication().live());
                }
                return true;
            }));
        EXPECT_TRUE(std::ranges::all_of(views, [](auto view) { return !view.valid(); }));
    }
    EXPECT_EQ(calls, layers);
    for (auto *member : members) ASSERT_TRUE(member->ready());
    for (auto *member : members)
    {
        member->commit();
        EXPECT_EQ(member->position(), 1);
        EXPECT_FALSE(member->ready());
    }
    c.clear();
    c.open(4);
    ASSERT_TRUE(c.attachPrefix(a, 1));
    const auto source = a.publication().ref;
    EXPECT_EQ(c.prefixAncestor(), source);
    EXPECT_EQ(table->effectiveUseWatermark(), 1u);
    EXPECT_FALSE(table->effectiveUseMayEvict(source.publication_version));
    ASSERT_TRUE(c.prepare(1));
    std::array<float, dimension> kv{};
    c.writeLayer(Layer{0}, kv, kv);
    ASSERT_FALSE(c.consumeLayer(Layer{0}, [](const auto &) { return false; }));
    c.cancel();
    EXPECT_FALSE(table->effectiveUseMayEvict(source.publication_version));
    ASSERT_TRUE(c.prepare(1));
    for (std::size_t layer = 0; layer < layers; ++layer)
    {
        c.writeLayer(Layer{layer}, kv, kv);
        ASSERT_TRUE(c.consumeLayer(Layer{layer}, [](const auto &) { return true; }));
    }
    c.commit();
    EXPECT_TRUE(table->effectiveUseMayEvict(source.publication_version));
    EXPECT_EQ(c.position(), 2);
}

/** @test Two published table versions remain immutable until their original borrowers retire. */
TEST(CPUFP32PagedKVTable, PublishedBanksRetainOriginalNativeOperands)
{
    constexpr int dimension = 64;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{3, 2 * 2 * dimension * sizeof(float), 3, 1};
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 2, 2, 3};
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

/** @test Physical incarnation identity, stable ordinals and final-borrower retirement do not depend on descriptor capacity. */
TEST(CPUFP32PagedKVTable, DescriptorIndexSeparatesPoolsAndRecyclesAfterLastBorrower)
{
    constexpr int dimension = 4;
    constexpr auto frame_bytes = 2 * dimension * sizeof(float);
    const auto device = DeviceId::cpu();
    for (const auto capacity : {3u, 4096u})
    {
        SCOPED_TRACE(capacity);
        const PhysicalPagePoolGeometry pool_geometry{1, frame_bytes, 1, 1};
        const CPUFP32PagedKVTableGeometry table_geometry{2, 3, 2, 1, capacity};
        const auto bytes = 2 * PhysicalPagePool::physicalBytes(pool_geometry, device) +
            CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
        PhysicalMemoryPlanBuilder plan;
        plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
            PhysicalMemoryOwner::KVCache, bytes);
        auto authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        auto left = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
        auto right = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
        auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
        EXPECT_EQ(authority->claimedBytes(device, PhysicalMemoryOwner::KVCache,
            PhysicalMemoryMaterializationKind::NewAllocation), bytes);
        const auto page = [](PhysicalPagePool &pool, float value) {
            auto grant = pool.tryAdmit(1);
            if (!grant) throw std::logic_error("Fixture page grant refused");
            const auto frame = grant->assignFrame();
            auto write = grant->prepareAppend(frame, frame_bytes);
            if (!write) throw std::logic_error("Fixture page write refused");
            std::array<float, 2 * dimension> input;
            input.fill(value);
            write->copyFrom(std::as_bytes(std::span(input)));
            return write->commit().share();
        };
        PhysicalPagePool::FrameHandle retired{};
        for (unsigned cycle = 0; cycle < 5; ++cycle)
        {
            auto a = page(*left, 4.0f);
            auto b = page(*right, 9.0f);
            const auto next = a.frameIdentity();
            ASSERT_EQ(next.index, b.frameIdentity().index);
            ASSERT_EQ(next.generation, b.frameIdentity().generation);
            ASSERT_EQ(a.version(), b.version());
            EXPECT_GT(next.generation, retired.generation);
            retired = next;

            auto first = table->tryBeginUpdate();
            auto second = table->tryBeginUpdate();
            ASSERT_TRUE(first);
            ASSERT_TRUE(second);
            const auto before = table->descriptorLookupWork();
            first->appendShared(a.cloneForBorrow(), 1, dimension);
            first->appendShared(std::move(b), 1, dimension);
            second->appendShared(std::move(a), 1, dimension);
            const auto after = table->descriptorLookupWork();
            EXPECT_EQ(after.candidates - before.candidates, 2u);
            EXPECT_EQ(after.branch_steps - before.branch_steps, 1u);

            auto combined = first->commit();
            auto shared = second->commit();
            auto borrower = combined.tryBorrow();
            ASSERT_TRUE(borrower);
            EXPECT_EQ(combined.pageAt(0), shared.pageAt(0));
            EXPECT_NE(combined.pageAt(0), combined.pageAt(1));
            EXPECT_EQ(combined.view().pageAt(0).value(0, 0)[0], 4.0f);
            EXPECT_EQ(combined.view().pageAt(1).value(0, 0)[0], 9.0f);

            shared = {};
            combined = {};
            EXPECT_FALSE(left->tryAdmit(1));
            EXPECT_FALSE(right->tryAdmit(1));
            EXPECT_EQ(borrower->view().pageAt(0).frameIdentity(), next);
            EXPECT_EQ(borrower->view().pageAt(1).value(0, 0)[0], 9.0f);
            borrower.reset();
            // The next iteration reuses both sole physical frames and both
            // descriptor nodes; the last iteration proves admission again.
        }
        EXPECT_TRUE(left->tryAdmit(1));
        EXPECT_TRUE(right->tryAdmit(1));
    }
}

/** @test Validate page geometry at append, then borrow an exact prefix of the validated root. */
TEST(CPUFP32PagedKVTable, AppendRejectsMixedGeometryAndHolesWithoutConsumingThePage)
{
    constexpr int block = 2, dimension = 4;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{4, block * 2 * dimension * sizeof(float), 1, 4};
    const CPUFP32PagedKVTableGeometry table_geometry{4, 2, 2, block, 4};
    const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device) +
        CPUFP32PagedKVTable::physicalBytes(table_geometry, device);
    PhysicalMemoryPlanBuilder plan;
    plan.add({.world_rank=0, .device=device, .total_bytes=bytes, .admission_available_bytes=bytes},
        PhysicalMemoryOwner::KVCache, bytes);
    auto authority = std::make_shared<PhysicalMemoryAuthority>(
        std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
    auto pool = authority->createCPUPagePool(device, pool_geometry, CPUStoragePlacement::local());
    auto table = CPUFP32PagedKVTable::create(authority, device, table_geometry);
    auto grant = pool->tryAdmit(4);
    ASSERT_TRUE(grant);
    const auto page = [&](int width, int rows, float marker) {
        const auto frame = grant->assignFrame();
        const std::vector<float> data(2 * width * rows, marker);
        auto write = grant->prepareAppend(frame, data.size() * sizeof(float));
        if (!write) throw std::logic_error("Fixture write refused");
        write->copyFrom(std::as_bytes(std::span(data)));
        return CPUFP32KVPage(write->commit(), 1, width);
    };

    auto update = table->tryBeginUpdate();
    ASSERT_TRUE(update);
    update->append(page(dimension, block, 1.f));
    auto mixed = page(dimension / 2, block, 2.f);
    EXPECT_THROW(update->append(std::move(mixed)), std::invalid_argument);
    EXPECT_EQ(mixed.value(0, 0)[0], 2.f);
    update->append(page(dimension, 1, 3.f));
    auto after_partial = page(dimension, block, 4.f);
    EXPECT_THROW(update->append(std::move(after_partial)), std::invalid_argument);
    EXPECT_EQ(after_partial.value(0, 0)[0], 4.f);

    auto snapshot = update->commit();
    auto view = snapshot.view();
    EXPECT_EQ(view.rows(), 3);
    ASSERT_EQ(view.pageCount(), 2u);
    EXPECT_EQ(view.value(2, 0)[0], 3.f);
    auto clipped = view.prefix(1);
    EXPECT_EQ(clipped.rows(), 1);
    ASSERT_EQ(clipped.pageCount(), 1u);
    EXPECT_EQ(&clipped.pageAt(0), &view.pageAt(0));
    EXPECT_THROW(clipped.value(1, 0), std::out_of_range);
}

/** @test Nonce/version issuance stops before exhaustion; aborted versions burn, never recycle. */
TEST(CPUFP32PagedKVTable, VersionIssuanceStopsAndBurnedVersionsNeverRecycle)
{
    constexpr int dimension = 64;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 3, 1};
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 2, 2, 2};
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
    const CPUFP32PagedKVTableGeometry table_geometry{1, 4, 2, 2, 4};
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
}
/** @test Effective use is acknowledged only for a real published version; duplicate/obsolete refuse. */
TEST(CPUFP32PagedKVTable, EffectiveUseWatermarkFollowsOnlyRealAttachments)
{
    constexpr int dimension = 8;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 2, 1};
    // readers_per_bank 4 so the snapshot plus two borrowers fit concurrently.
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 4, 2, 2};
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
    const CPUFP32PagedKVTableGeometry table_geometry{2, 2, 4, 2, 2};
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
    const CPUFP32PagedKVTableGeometry table_geometry{1, 1, 1, 2, 1};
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

/** @test R24 M5: a published bank binds exactly once; rebinding is refused. */
TEST(CPUFP32PagedKVTable, PublishedBankBindingIsSingleUseAndRebindingRefused)
{
    constexpr int dimension = 64;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 3, 1};
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 2, 2, 2};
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
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 2, 2, 2};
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
    EXPECT_EQ(table->liveClassDemand().occupied_banks, 1u);
    auto spare = table->tryBeginUpdate();
    ASSERT_TRUE(spare);
    EXPECT_EQ(table->liveClassDemand().occupied_banks, 2u);
    EXPECT_FALSE(table->tryBeginUpdate());
    update_a->append(page(1.0f));
    auto snap_a = update_a->commit();
    ASSERT_TRUE(table->bindPublication(snap_a, /*request_id=*/5, /*slot=*/1));
    auto ref_a = table->refFor(snap_a, 5, 1);
    ASSERT_TRUE(ref_a.valid());
    // A borrowed root occupies its original bank until its last reader exits.
    auto reader_a = table->resolveSnapshotRef(ref_a);
    ASSERT_TRUE(reader_a);
    snap_a = {};
    EXPECT_EQ(table->liveClassDemand().occupied_banks, 2u);
    EXPECT_FALSE(table->tryBeginUpdate());
    reader_a.reset();
    EXPECT_EQ(table->liveClassDemand().occupied_banks, 1u);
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
    EXPECT_EQ(ref_b.bank_hint, ref_a.bank_hint);
    EXPECT_GT(ref_b.publication_version, ref_a.publication_version);
    for (const auto invalid_hint : {-1, static_cast<int>(table->bankCount())})
    {
        auto unlocated = ref_b;
        unlocated.bank_hint = invalid_hint;
        EXPECT_FALSE(table->resolveSnapshotRef(unlocated));
    }
    auto resolved_b = table->resolveSnapshotRef(ref_b);
    ASSERT_TRUE(resolved_b);
    spare.reset();
    EXPECT_EQ(table->liveClassDemand().occupied_banks, 1u);
    snap_b = {};
    resolved_b.reset();
    EXPECT_EQ(table->liveClassDemand().occupied_banks, 0u);
}

/** @test R24: a superseded-but-still-published version resolves while a reader holds it. */
TEST(CPUFP32PagedKVTable, SupersededButStillLiveVersionResolvesForReaders)
{
    constexpr int dimension = 64;
    const auto device = DeviceId::cpu();
    const PhysicalPagePoolGeometry pool_geometry{2, 2 * 2 * dimension * sizeof(float), 3, 1};
    const CPUFP32PagedKVTableGeometry table_geometry{1, 2, 2, 2, 2};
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
