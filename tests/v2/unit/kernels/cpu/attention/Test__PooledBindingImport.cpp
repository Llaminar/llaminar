/**
 * @file Test__PooledBindingImport.cpp
 * @brief Authenticate stored layer sections before publishing one packed root.
 *
 * Import and truncate are tested through the production transaction. A refusal
 * cannot advance the request cursor or replace its original publication.
 */
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "kernels/cpu/attention/PagedKVArchive.h"
#include "planning/PhysicalMemoryAuthority.h"

#include <array>
#include <gtest/gtest.h>

namespace llaminar2
{
namespace
{
struct ImportFixture
{
    static constexpr int kBlock = 8;
    static constexpr int kHeads = 1;
    static constexpr int kDimension = 8;
    using Layer = PhysicalPagePool::FrameLayer;
    std::shared_ptr<PhysicalMemoryAuthority> authority;
    std::shared_ptr<PhysicalPagePool> pool;
    std::shared_ptr<CPUFP32PagedKVTable> table;
    std::unique_ptr<PooledKVBlockForward> forward;

    /** @brief Materialize one packed seat for the requested native layer geometry. */
    explicit ImportFixture(std::size_t layers = 1, int dimension = kDimension)
    {
        const auto device = DeviceId::cpu();
        const auto placement = CPUStoragePlacement::local();
        const PhysicalPagePoolGeometry pool_geometry{12,
            layers * kBlock * 2 * kHeads * dimension * sizeof(float), 4, 4, layers};
        const CPUFP32PagedKVTableGeometry table_geometry{4, 4, 4, kBlock, 12};
        const auto bytes = PhysicalPagePool::physicalBytes(pool_geometry, device, placement) +
            CPUFP32PagedKVTable::physicalBytes(table_geometry, device, placement) +
            PooledKVBlockForward::physicalBytes(4, device, placement);
        PhysicalMemoryPlanBuilder plan;
        plan.add({.world_rank=0, .device=device, .total_bytes=bytes,
            .admission_available_bytes=bytes}, PhysicalMemoryOwner::KVCache, bytes);
        authority = std::make_shared<PhysicalMemoryAuthority>(
            std::make_shared<PhysicalMemoryPlanAdmissionCertificate>(plan.build()), 0);
        pool = authority->createCPUPagePool(device, pool_geometry, placement);
        table = CPUFP32PagedKVTable::create(authority, device, table_geometry, placement);
        forward = std::make_unique<PooledKVBlockForward>(*pool, *table, device, placement,
            4, 0, kHeads, dimension);
        forward->open(701);
    }
};

/** @brief Record one independently produced layer with canonical disk-route provenance. */
PagedKVArchive publishArchive(int rows, int seed)
{
    ImportFixture source;
    constexpr auto dimension = ImportFixture::kDimension;
    std::vector<float> keys(rows * dimension), values(keys.size());
    for (std::size_t i = 0; i < keys.size(); ++i)
    {
        keys[i] = float((static_cast<int>(i) + seed) % 13 - 6) * 0.5f;
        values[i] = 1 - keys[i];
    }
    auto &forward = *source.forward;
    if (!forward.prepare(rows)) throw std::logic_error("Import source admission refused");
    forward.writeLayer({0}, keys, values);
    if (!forward.consumeLayer({0}, [](const auto &) { return true; }))
        throw std::logic_error("Import source consumption refused");
    forward.commit();
    return PagedKVArchive::fromView(forward.publication().snapshot.view({0}),
        ImportFixture::kBlock).withProvenance(41, 23);
}

/** @brief Compare the production export after reapplying the route's authenticated metadata. */
void expectExport(const PooledKVBlockForward &forward, int layer, const PagedKVArchive &expected)
{
    const auto actual = forward.exportLayer(layer);
    ASSERT_TRUE(actual);
    EXPECT_EQ(actual->withProvenance(expected.meta().trust_domain,
        expected.meta().ancestry_id).serialize(), expected.serialize());
}
} // namespace

TEST(PooledBindingImport, StoredSectionImportsByteExact)
{
    const std::array sections{publishArchive(12, 3)};
    ImportFixture fixture;
    auto &forward = *fixture.forward;
    const auto epoch = forward.cursorEpoch();
    ASSERT_TRUE(forward.importPrefix(sections, 41, 23));
    ASSERT_TRUE(forward.publication().live());
    EXPECT_EQ(forward.cursorEpoch(), epoch + 1);
    EXPECT_EQ(forward.position(), 12);
    expectExport(forward, 0, sections[0]);
}

TEST(PooledBindingImport, PartialTailImportExact)
{
    const std::array sections{publishArchive(11, 5)};
    ImportFixture fixture;
    auto &forward = *fixture.forward;
    ASSERT_TRUE(forward.importPrefix(sections, 41, 23));
    EXPECT_EQ(forward.position(), 11);
    expectExport(forward, 0, sections[0]);
}

TEST(PooledBindingImport, MultiLayerSkewRefusesAndExactSucceeds)
{
    const std::array skew{publishArchive(12, 1), publishArchive(9, 2)};
    ImportFixture fixture(2);
    auto &forward = *fixture.forward;
    EXPECT_FALSE(forward.importPrefix(std::span(skew).first(1), 41, 23));
    EXPECT_FALSE(forward.publication().live());
    EXPECT_FALSE(forward.importPrefix(skew, 41, 23));
    EXPECT_FALSE(forward.publication().live());
    const std::array exact{skew[0], publishArchive(12, 8)};
    ASSERT_TRUE(forward.importPrefix(exact, 41, 23));
    ASSERT_TRUE(forward.publication().live());
    EXPECT_EQ(forward.position(), 12);
    expectExport(forward, 0, exact[0]);
    expectExport(forward, 1, exact[1]);
}

TEST(PooledBindingImport, GateNegativesRefuseWithoutMutation)
{
    const std::array sections{publishArchive(12, 1)};
    ImportFixture fixture;
    auto &forward = *fixture.forward;
    ASSERT_TRUE(forward.importPrefix(sections, 41, 23));
    const auto epoch = forward.cursorEpoch();
    const auto root = forward.publication().ref;
    EXPECT_FALSE(forward.importPrefix(sections, 41, 23));
    EXPECT_EQ(forward.cursorEpoch(), epoch);
    EXPECT_EQ(forward.publication().ref, root);
    ImportFixture wide(1, 16);
    EXPECT_FALSE(wide.forward->importPrefix(sections, 41, 23));
    EXPECT_FALSE(wide.forward->publication().live());
    forward.clear();
    EXPECT_FALSE(forward.importPrefix(sections, 41, 23));
    EXPECT_FALSE(forward.publication().live());
}

TEST(PooledBindingImport, AtomicTruncatePrecheckRefusesWithoutMutation)
{
    const std::array sections{publishArchive(12, 1), publishArchive(12, 2)};
    ImportFixture fixture(2);
    auto &forward = *fixture.forward;
    ASSERT_TRUE(forward.importPrefix(sections, 41, 23));
    ASSERT_TRUE(forward.truncate(8));
    const auto epoch = forward.cursorEpoch();
    const auto root = forward.publication().ref;
    EXPECT_FALSE(forward.truncate(10));
    EXPECT_EQ(forward.publication().ref, root);
    EXPECT_EQ(forward.cursorEpoch(), epoch);
    for (int layer = 0; layer < 2; ++layer)
        EXPECT_EQ(forward.publication().snapshot.view({static_cast<std::size_t>(layer)}).rows(), 8);
    ASSERT_TRUE(forward.truncate(4));
    for (int layer = 0; layer < 2; ++layer)
        EXPECT_EQ(forward.publication().snapshot.view({static_cast<std::size_t>(layer)}).rows(), 4);
}

TEST(PooledBindingImport, PrimitiveRefusesMismatchedTrustAndAncestry)
{
    const std::array sections{publishArchive(8, 1)};
    ImportFixture fixture;
    auto &forward = *fixture.forward;
    const auto epoch = forward.cursorEpoch();
    EXPECT_FALSE(forward.importPrefix(sections, 42, 23));
    EXPECT_FALSE(forward.importPrefix(sections, 41, 24));
    EXPECT_FALSE(forward.publication().live());
    EXPECT_EQ(forward.cursorEpoch(), epoch);
    ASSERT_TRUE(forward.importPrefix(sections, 41, 23));
    expectExport(forward, 0, sections[0]);
}
} // namespace llaminar2
