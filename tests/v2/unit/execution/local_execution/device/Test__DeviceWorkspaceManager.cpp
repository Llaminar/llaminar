/**
 * @file Test__DeviceWorkspaceManager.cpp
 * @brief Unit tests for DeviceWorkspaceManager
 *
 * Tests the GPU workspace buffer management system using CPU backend
 * (no actual GPU required for unit tests).
 *
 * @author David Sanftenberg
 * @date January 2026
 */

#include <gtest/gtest.h>
#include <algorithm>
#include <cstdlib>
#include <set>
#include <cstring>
#include <map>

#include "execution/local_execution/device/DeviceWorkspaceManager.h"
#include "kernels/deepseek4/DeepSeekV4PrefillScratchRegions.h"
#include "execution/local_execution/device/AlignedWorkspaceSlices.h"
#include "execution/moe/MoERuntimePointerWorkspaceOwners.h"
#include "backends/BackendManager.h"
#include "backends/NativeAllocationCaptureLease.h"
#include "kernels/common/DeviceResidentRouterGateCache.h"
#include "kernels/deepseek4/DeepSeekV4PrefillScratchRegions.h"
#include "utils/DebugEnv.h"
#include "utils/PerfStatsCollector.h"

using namespace llaminar2;

/** @brief Exercise all stream counts against non-divisible merged envelopes. */
TEST(Test__AlignedWorkspaceSlices, MergedCapacityPreservesAlignmentAndIsolation)
{
    alignas(256) std::byte storage[8192];
    for (size_t alignment : {size_t{4}, size_t{16}, size_t{256}})
        for (size_t count = 1; count <= 8; ++count)
            for (size_t bytes = 2048; bytes <= sizeof(storage); bytes += 17)
            {
                AlignedWorkspaceSlices slices(bytes, count, alignment);
                EXPECT_EQ(slices.strideBytes() % alignment, 0u);
                EXPECT_LE(slices.strideBytes() * count, bytes);
                EXPECT_LT(bytes - slices.strideBytes() * count, count * alignment);
                for (size_t index = 0; index < count; ++index)
                {
                    const auto view = slices.slice(storage, index, 1u);
                    EXPECT_EQ(view.data(), storage + index * slices.strideBytes());
                    EXPECT_EQ(view.size(), slices.strideBytes());
                    EXPECT_EQ(reinterpret_cast<uintptr_t>(view.data()) % alignment, 0u);
                }
            }
}

/** @brief Reject invalid geometry without allocation or wraparound arithmetic. */
TEST(Test__AlignedWorkspaceSlices, RejectsInvalidGeometryAndPayload)
{
    alignas(256) std::byte storage[4096];
    EXPECT_THROW((AlignedWorkspaceSlices{4096, 0, 4}), std::invalid_argument);
    EXPECT_THROW((AlignedWorkspaceSlices{4096, 3, 0}), std::invalid_argument);
    EXPECT_THROW((AlignedWorkspaceSlices{4096, 3, 3}), std::invalid_argument);
    EXPECT_THROW((AlignedWorkspaceSlices{3, 3, 4}), std::invalid_argument);
    const AlignedWorkspaceSlices slices(sizeof(storage), 3, alignof(float));
    EXPECT_THROW(slices.slice(nullptr, 0, 4), std::invalid_argument);
    EXPECT_THROW(slices.slice(storage + 1, 0, 4), std::invalid_argument);
    EXPECT_THROW(slices.slice(storage, 3, 4), std::invalid_argument);
    EXPECT_THROW(slices.slice(storage, 0, 0), std::invalid_argument);
    EXPECT_THROW(slices.slice(storage, 0, slices.strideBytes() + 1), std::invalid_argument);
    const AlignedWorkspaceSlices enormous(SIZE_MAX, SIZE_MAX / 256, 256);
    EXPECT_EQ(enormous.strideBytes(), 256u);
}

namespace
{
    /** @brief Build one rank-local CPU workspace admission for focused tests. */
    std::shared_ptr<PhysicalMemoryAuthority> workspaceAuthority(
        size_t workspace_bytes,
        PhysicalMemoryOwner owner =
            PhysicalMemoryOwner::ExecutionWorkspace)
    {
        PhysicalMemoryPlanBuilder builder;
        builder.add(
            PhysicalMemoryResource{
                .world_rank = 0,
                .device = DeviceId::cpu(),
                .total_bytes = 16u * 1024u * 1024u,
                .admission_available_bytes = 16u * 1024u * 1024u,
            },
            owner,
            workspace_bytes);
        const auto admission = std::make_shared<
            const PhysicalMemoryPlanAdmissionCertificate>(
            builder.build());
        return std::make_shared<PhysicalMemoryAuthority>(
            admission, 0);
    }

    class ScopedEnv
    {
    public:
        ScopedEnv(const char *name, const char *value)
            : name_(name)
        {
            const char *old = std::getenv(name);
            if (old)
            {
                had_old_ = true;
                old_value_ = old;
            }
            if (value)
                setenv(name, value, 1);
            else
                unsetenv(name);
            mutableDebugEnv().reload();
        }

        ~ScopedEnv()
        {
            if (had_old_)
                setenv(name_.c_str(), old_value_.c_str(), 1);
            else
                unsetenv(name_.c_str());
            mutableDebugEnv().reload();
        }

    private:
        std::string name_;
        bool had_old_ = false;
        std::string old_value_;
    };

    const PerfStatRecord *findMemoryCounter(
        const std::vector<PerfStatRecord> &records,
        const std::string &name,
        const std::string &tag_name = {},
        const std::string &tag_value = {})
    {
        auto it = std::find_if(records.begin(), records.end(), [&](const PerfStatRecord &record)
                               {
                                   if (record.kind != PerfStatRecord::Kind::Counter ||
                                       record.domain != "memory" ||
                                       record.name != name)
                                   {
                                       return false;
                                   }
                                   if (tag_name.empty())
                                       return true;
                                   auto tag_it = record.tags.find(tag_name);
                                   return tag_it != record.tags.end() && tag_it->second == tag_value;
                               });
        return it == records.end() ? nullptr : &(*it);
    }
}

/**
 * @brief Test fixture for DeviceWorkspaceManager tests
 *
 * Uses CPU device so tests run without GPU hardware.
 */
class Test__DeviceWorkspaceManager : public ::testing::Test
{
protected:
    // Use CPU device for unit tests (no GPU required)
    DeviceId device = DeviceId::cpu();
    size_t budget = 1024 * 1024; // 1MB

    void SetUp() override
    {
        // Ensure CPU backend is initialized
        if (!hasCPUBackend())
        {
            initCPUBackend(-1); // System-wide memory (no NUMA binding)
        }
    }
};

// ============================================================================
// Construction Tests
// ============================================================================

TEST_F(Test__DeviceWorkspaceManager, ConstructionSetsDevice)
{
    DeviceWorkspaceManager mgr(device, budget);
    EXPECT_EQ(mgr.device(), device);
    EXPECT_EQ(mgr.budget(), budget);
    EXPECT_FALSE(mgr.isAllocated());
    EXPECT_EQ(mgr.used(), 0);
    EXPECT_EQ(mgr.remaining(), budget);
    EXPECT_EQ(mgr.bufferCount(), 0);
}

TEST_F(Test__DeviceWorkspaceManager, ConstructionWithZeroBudget)
{
    DeviceWorkspaceManager mgr(device, 0);
    EXPECT_EQ(mgr.budget(), 0);
    EXPECT_EQ(mgr.remaining(), 0);
    EXPECT_FALSE(mgr.isAllocated());
}

TEST_F(Test__DeviceWorkspaceManager, ManagerIdsAreUniqueAcrossInstances)
{
    DeviceWorkspaceManager first(device, budget);
    DeviceWorkspaceManager second(device, budget);

    EXPECT_NE(first.id(), 0u);
    EXPECT_NE(second.id(), 0u);
    EXPECT_NE(first.id(), second.id())
        << "Kernel workspace scratch caches depend on manager identity, not just host pointer equality";
}

TEST_F(Test__DeviceWorkspaceManager,
       CanonicalAuthorityTracksPrimaryBlockThroughReusableSealAndFree)
{
    constexpr size_t kWorkspaceBytes = 4096u;
    auto authority = workspaceAuthority(kWorkspaceBytes);
    DeviceWorkspaceManager manager(
        device, kWorkspaceBytes, authority);
    WorkspaceRequirements requirements;
    requirements.buffers.push_back(
        {"authority_owned", kWorkspaceBytes, 256u, true});

    ASSERT_TRUE(manager.allocate(requirements));
    EXPECT_EQ(
        authority->claimedBytes(
            device,
            PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation),
        kWorkspaceBytes);
    EXPECT_EQ(
        authority->remainingAdmittedNewAllocationBytes(
            device, PhysicalMemoryOwner::ExecutionWorkspace),
        0u);

    std::string seal_error;
    ASSERT_TRUE(manager.sealPrimaryBlockForReuse(&seal_error))
        << seal_error;
    EXPECT_EQ(
        authority->claimedBytes(
            device,
            PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation),
        kWorkspaceBytes)
        << "Sealing retires graph names, not the retained physical block";

    manager.release();
    EXPECT_EQ(
        authority->claimedBytes(
            device,
            PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation),
        0u);
    EXPECT_EQ(
        authority->remainingAdmittedNewAllocationBytes(
            device, PhysicalMemoryOwner::ExecutionWorkspace),
        kWorkspaceBytes);
}

TEST_F(Test__DeviceWorkspaceManager,
       IndependentManagersCannotOvercommitOneWorkspaceOwnerLine)
{
    auto authority = workspaceAuthority(1024u);
    DeviceWorkspaceManager first(device, 1024u, authority);
    DeviceWorkspaceManager second(device, 1024u, authority);
    WorkspaceRequirements first_requirements;
    first_requirements.buffers.push_back(
        {"first", 768u, 1u, true});
    WorkspaceRequirements second_requirements;
    second_requirements.buffers.push_back(
        {"second", 512u, 1u, true});

    ASSERT_TRUE(first.allocate(first_requirements));
    EXPECT_FALSE(second.allocate(second_requirements));
    EXPECT_FALSE(second.isAllocated());
    EXPECT_EQ(
        authority->claimedBytes(
            device,
            PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation),
        768u);

    first.release();
    ASSERT_TRUE(second.allocate(second_requirements));
    EXPECT_EQ(
        authority->claimedBytes(
            device,
            PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation),
        512u);
}

/** @test A tiny retained region keeps its complete original PMA charge live. */
TEST_F(Test__DeviceWorkspaceManager, RetainedBufferSurvivesManagerWithoutDuplicatingItsClaim)
{
    constexpr size_t bytes = 4096;
    auto authority = workspaceAuthority(bytes);
    std::shared_ptr<const WorkspaceBufferLease> region;
    {
        DeviceWorkspaceManager manager(device, bytes, authority);
        WorkspaceRequirements reqs;
        reqs.buffers.push_back({"metadata", bytes, 1, true});
        ASSERT_TRUE(manager.allocate(reqs));
        region = manager.retainBuffer("metadata", 256, 17);
        EXPECT_EQ(region->data(), static_cast<unsigned char *>(manager.getBuffer("metadata")) + 256);
        EXPECT_EQ(region->device(), device);
        EXPECT_EQ(region->backend(), getBackendFor(device));
        EXPECT_EQ(region->sizeBytes(), 17u);
        std::memset(region->data(), 0x5d, 17);
        manager.release();
        EXPECT_FALSE(manager.isAllocated());
        EXPECT_EQ(manager.getBuffer("metadata"), nullptr);
    }
    const auto claimed = [&] { return authority->claimedBytes(device,
        PhysicalMemoryOwner::ExecutionWorkspace, PhysicalMemoryMaterializationKind::NewAllocation); };
    EXPECT_EQ(claimed(), bytes);
    EXPECT_EQ(static_cast<unsigned char *>(region->data())[16], 0x5d);
    DeviceWorkspaceManager next(device, bytes, authority);
    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"new_layout", bytes, 1, true});
    EXPECT_FALSE(next.allocate(reqs)) << "Retired names are not free physical capacity";
    region.reset();
    EXPECT_EQ(claimed(), 0u);
    ASSERT_TRUE(next.allocate(reqs));
    EXPECT_EQ(claimed(), bytes);
}

/** @test Reuse fails before mutating the current namespace while any region is live. */
TEST_F(Test__DeviceWorkspaceManager, RetainedBufferRejectsReuseWithoutDamagingCurrentLayout)
{
    DeviceWorkspaceManager manager(device, budget);
    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"metadata", 64, 1, true});
    ASSERT_TRUE(manager.allocate(reqs));
    auto region = manager.retainBuffer("metadata", 1, 4);
    auto duplicate = manager.retainBuffer("metadata", 2, 4);
    void *const original = manager.getBuffer("metadata");
    std::string error;
    EXPECT_FALSE(manager.sealPrimaryBlockForReuse(&error));
    EXPECT_NE(error.find("retained buffer"), std::string::npos);
    EXPECT_EQ(manager.getBuffer("metadata"), original);
    EXPECT_EQ(manager.used(), 64u);
    region.reset();
    EXPECT_FALSE(manager.sealPrimaryBlockForReuse(&error));
    duplicate.reset();
    ASSERT_TRUE(manager.sealPrimaryBlockForReuse(&error)) << error;
    EXPECT_EQ(manager.getBuffer("metadata"), nullptr);
    EXPECT_THROW((void)manager.retainBuffer("metadata", 0, 1), std::invalid_argument);
}

/** @test Growth cannot redirect an older lease, including superseded extension blocks. */
TEST_F(Test__DeviceWorkspaceManager, RetainedBufferPinsSupersededExtensionsUntilFinalConsumer)
{
    auto authority = workspaceAuthority(1024);
    DeviceWorkspaceManager manager(device, 1024, authority);
    const auto requirements = [](size_t bytes) {
        WorkspaceRequirements reqs;
        reqs.buffers.push_back({"metadata", bytes, 1, true});
        return reqs;
    };
    ASSERT_TRUE(manager.allocate(requirements(128)));
    ASSERT_TRUE(manager.extend(requirements(256)));
    auto old = manager.retainBuffer("metadata", 2, 4);
    std::memset(old->data(), 0x35, 4);
    ASSERT_TRUE(manager.extend(requirements(512)));
    auto current = manager.retainBuffer("metadata", 2, 4);
    EXPECT_NE(old->data(), current->data());
    std::memset(current->data(), 0x71, 4);
    manager.release();
    const auto claimed = [&] { return authority->claimedBytes(device,
        PhysicalMemoryOwner::ExecutionWorkspace, PhysicalMemoryMaterializationKind::NewAllocation); };
    EXPECT_EQ(claimed(), 256u + 512u);
    EXPECT_EQ(static_cast<unsigned char *>(old->data())[3], 0x35);
    EXPECT_EQ(static_cast<unsigned char *>(current->data())[3], 0x71);
    old.reset();
    EXPECT_EQ(claimed(), 512u);
    current.reset();
    EXPECT_EQ(claimed(), 0u);
}

/** @test Named and leased bounds reject overflow and access to adjacent workspace buffers. */
TEST_F(Test__DeviceWorkspaceManager, RetainedBufferBoundsAreNamedRegionRelative)
{
    DeviceWorkspaceManager manager(device, budget);
    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"metadata", 17, 1, true});
    reqs.buffers.push_back({"neighbor", 1024, 1, true});
    ASSERT_TRUE(manager.allocate(reqs));
    EXPECT_THROW((void)manager.retainBuffer("missing", 0, 1), std::invalid_argument);
    EXPECT_THROW((void)manager.retainBuffer("metadata", 0, 0), std::invalid_argument);
    EXPECT_THROW((void)manager.retainBuffer("metadata", 17, 1), std::out_of_range);
    EXPECT_THROW((void)manager.retainBuffer("metadata", SIZE_MAX, 1), std::out_of_range);
    EXPECT_THROW((void)manager.retainBuffer("metadata", 1, SIZE_MAX), std::out_of_range);
    auto region = manager.retainBuffer("metadata", 1, 16);
    EXPECT_TRUE(region->contains(0, 16));
    EXPECT_TRUE(region->contains(15, 1));
    EXPECT_FALSE(region->contains(0, 0));
    EXPECT_FALSE(region->contains(16, 1));
    EXPECT_FALSE(region->contains(SIZE_MAX, 1));
    EXPECT_FALSE(region->contains(1, SIZE_MAX));
    EXPECT_EQ(region->data(16), static_cast<unsigned char *>(region->data()) + 16);
    EXPECT_THROW((void)region->data(17), std::out_of_range);
}

TEST_F(Test__DeviceWorkspaceManager,
       StableArenaCanChargeItsExactNonWorkspaceOwner)
{
    constexpr size_t kStateBytes = 2048u;
    auto authority = workspaceAuthority(
        kStateBytes, PhysicalMemoryOwner::RecurrentLiveState);
    DeviceWorkspaceManager manager(
        device,
        kStateBytes,
        authority,
        PhysicalMemoryOwner::RecurrentLiveState);
    WorkspaceRequirements requirements;
    requirements.buffers.push_back(
        {"recurrent_state", kStateBytes, 256u, true});

    ASSERT_TRUE(manager.allocate(requirements));
    EXPECT_EQ(
        manager.physicalMemoryOwner(),
        PhysicalMemoryOwner::RecurrentLiveState);
    EXPECT_EQ(
        authority->claimedBytes(
            device,
            PhysicalMemoryOwner::RecurrentLiveState,
            PhysicalMemoryMaterializationKind::NewAllocation),
        kStateBytes);
    EXPECT_EQ(
        authority->claimedBytes(
            device,
            PhysicalMemoryOwner::ExecutionWorkspace,
            PhysicalMemoryMaterializationKind::NewAllocation),
        0u);
}

// ============================================================================
// Simple Allocation Tests
// ============================================================================

TEST_F(Test__DeviceWorkspaceManager, AllocateSimpleBuffer)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"test_buffer", 4096, 256, true});

    ASSERT_TRUE(mgr.allocate(reqs));
    EXPECT_TRUE(mgr.isAllocated());
    EXPECT_TRUE(mgr.hasBuffer("test_buffer"));
    EXPECT_EQ(mgr.bufferCount(), 1);

    void *ptr = mgr.getBuffer("test_buffer");
    ASSERT_NE(ptr, nullptr);
    EXPECT_EQ(mgr.getBufferSize("test_buffer"), 4096);

    // Verify buffer is usable by writing to it
    std::memset(ptr, 0xAB, 4096);
}

TEST_F(Test__DeviceWorkspaceManager, AllocateMultipleBuffers)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"buffer_a", 1024, 256, true});
    reqs.buffers.push_back({"buffer_b", 2048, 256, true});
    reqs.buffers.push_back({"buffer_c", 4096, 256, true});

    ASSERT_TRUE(mgr.allocate(reqs));
    EXPECT_EQ(mgr.bufferCount(), 3);

    void *a = mgr.getBuffer("buffer_a");
    void *b = mgr.getBuffer("buffer_b");
    void *c = mgr.getBuffer("buffer_c");

    ASSERT_NE(a, nullptr);
    ASSERT_NE(b, nullptr);
    ASSERT_NE(c, nullptr);

    // Verify buffers don't overlap
    EXPECT_NE(a, b);
    EXPECT_NE(b, c);
    EXPECT_NE(a, c);

    // Verify sizes
    EXPECT_EQ(mgr.getBufferSize("buffer_a"), 1024);
    EXPECT_EQ(mgr.getBufferSize("buffer_b"), 2048);
    EXPECT_EQ(mgr.getBufferSize("buffer_c"), 4096);
}

/**
 * @brief Joint family planning removes order-dependent insertion fragmentation.
 *
 * Incremental placement of the prefill participant below leaves two 300-byte
 * holes around the common 400-byte interval. The later 600-byte verifier bank
 * cannot fit either hole even though both complete participants require exactly
 * 1000 bytes. A pre-capture family plan moves the common interval behind the
 * mutually exclusive banks and publishes all four stable names at once.
 */
TEST_F(
    Test__DeviceWorkspaceManager,
    SerialFamilyPlannerOverlaysSplitPrefillAndVerifierIntervals)
{
    WorkspaceRequirements prefill;
    prefill.buffers = {
        {"prefill_left", 300, 1, true,
         WorkspaceExecutionRegime::PrefillOnly},
        {"common", 400, 1, true, WorkspaceExecutionRegime::Any},
        {"prefill_right", 300, 1, true,
         WorkspaceExecutionRegime::PrefillOnly},
    };
    WorkspaceRequirements verifier;
    verifier.buffers = {
        {"common", 400, 1, true, WorkspaceExecutionRegime::Any},
        {"grouped_kpar", 600, 1, true,
         WorkspaceExecutionRegime::CompactDecodeOnly},
    };

    const SerialWorkspaceFamilyPlan plan =
        DeviceWorkspaceManager::planSerialFamily({prefill, verifier});
    ASSERT_TRUE(plan.valid()) << plan.error;
    ASSERT_EQ(plan.total_bytes, 1000u)
        << "The family should need the common interval plus the larger of the "
           "mutually exclusive prefill and verifier banks.";

    const auto intervalFor =
        [&](const char *name) -> std::pair<size_t, size_t>
    {
        const auto *placement = plan.find(name);
        EXPECT_NE(placement, nullptr) << name;
        if (!placement)
            return {};
        return {
            placement->offset,
            placement->offset + placement->descriptor.size_bytes};
    };
    const auto overlaps =
        [](const std::pair<size_t, size_t> &lhs,
           const std::pair<size_t, size_t> &rhs)
    {
        return lhs.first < rhs.second && rhs.first < lhs.second;
    };

    const auto common = intervalFor("common");
    const auto grouped = intervalFor("grouped_kpar");
    const auto prefill_left = intervalFor("prefill_left");
    const auto prefill_right = intervalFor("prefill_right");
    EXPECT_FALSE(overlaps(common, grouped));
    EXPECT_FALSE(overlaps(common, prefill_left));
    EXPECT_FALSE(overlaps(common, prefill_right));
    EXPECT_FALSE(overlaps(prefill_left, prefill_right));
    EXPECT_TRUE(
        overlaps(grouped, prefill_left) ||
        overlaps(grouped, prefill_right))
        << "The verifier bank must reuse bytes owned only by prefill.";

    DeviceWorkspaceManager manager(device, plan.total_bytes);
    ASSERT_TRUE(manager.allocateSerialFamily(plan));
    EXPECT_EQ(manager.primaryBlockSize(), 1000u);
    EXPECT_EQ(manager.used(), 1000u);
    EXPECT_EQ(manager.getBufferSize("grouped_kpar"), 600u);
    EXPECT_TRUE(manager.bindSerialParticipant(prefill));
    EXPECT_TRUE(manager.bindSerialParticipant(verifier));
}

/**
 * @brief A retired graph family can republish names over the same allocation.
 *
 * Sealing removes every graph-visible name but retains exactly one physical
 * block. The next family must reuse that address, while an oversized family is
 * rejected without allocating around the model-context capacity contract.
 */
TEST_F(
    Test__DeviceWorkspaceManager,
    SealedPrimaryBlockReplansInPlaceAndRejectsGrowth)
{
    WorkspaceRequirements first_requirements;
    first_requirements.buffers = {
        {"first_family", 4096, 256, true},
    };
    const SerialWorkspaceFamilyPlan first_plan =
        DeviceWorkspaceManager::planSerialFamily({first_requirements});
    ASSERT_TRUE(first_plan.valid()) << first_plan.error;

    DeviceWorkspaceManager manager(device, 8192);
    ASSERT_TRUE(manager.allocateSerialFamily(first_plan));
    void *const original_pointer = manager.getBuffer("first_family");
    ASSERT_NE(original_pointer, nullptr);
    const size_t original_block_bytes = manager.primaryBlockSize();
    ASSERT_EQ(original_block_bytes, 4096u);

    std::string seal_error;
    ASSERT_TRUE(manager.sealPrimaryBlockForReuse(&seal_error)) << seal_error;
    EXPECT_TRUE(manager.hasReusablePrimaryBlock());
    EXPECT_TRUE(manager.isAllocated());
    EXPECT_EQ(manager.used(), 0u);
    EXPECT_EQ(manager.bufferCount(), 0u);
    EXPECT_FALSE(manager.hasBuffer("first_family"));
    EXPECT_EQ(manager.primaryBlockSize(), original_block_bytes);

    WorkspaceRequirements second_requirements;
    second_requirements.buffers = {
        {"second_family", 2048, 256, true},
    };
    const SerialWorkspaceFamilyPlan second_plan =
        DeviceWorkspaceManager::planSerialFamily({second_requirements});
    ASSERT_TRUE(second_plan.valid()) << second_plan.error;
    ASSERT_TRUE(manager.reusePrimaryBlockForSerialFamily(second_plan));
    EXPECT_FALSE(manager.hasReusablePrimaryBlock());
    EXPECT_EQ(manager.getBuffer("second_family"), original_pointer)
        << "A reusable lease must preserve the physical allocation address";
    EXPECT_EQ(manager.primaryBlockSize(), original_block_bytes);

    ASSERT_TRUE(manager.sealPrimaryBlockForReuse(&seal_error)) << seal_error;
    WorkspaceRequirements oversized_requirements;
    oversized_requirements.buffers = {
        {"oversized_family", original_block_bytes + 256u, 256, true},
    };
    const SerialWorkspaceFamilyPlan oversized_plan =
        DeviceWorkspaceManager::planSerialFamily({oversized_requirements});
    ASSERT_TRUE(oversized_plan.valid()) << oversized_plan.error;
    EXPECT_FALSE(manager.reusePrimaryBlockForSerialFamily(oversized_plan));
    EXPECT_TRUE(manager.hasReusablePrimaryBlock());
    EXPECT_EQ(manager.bufferCount(), 0u);
    EXPECT_EQ(manager.primaryBlockSize(), original_block_bytes);
}

/**
 * @brief Family planning is deterministic and publishes maximum name capacity.
 */
TEST_F(
    Test__DeviceWorkspaceManager,
    SerialFamilyPlannerIsOrderIndependentAndPromotesSharedNames)
{
    WorkspaceRequirements first;
    first.buffers = {
        {"shared", 128, 64, true},
        {"first_only", 256, 64, true},
    };
    WorkspaceRequirements second;
    second.buffers = {
        {"second_only", 384, 64, true},
        {"shared", 512, 64, true},
    };

    const SerialWorkspaceFamilyPlan forward =
        DeviceWorkspaceManager::planSerialFamily({first, second});
    const SerialWorkspaceFamilyPlan reverse =
        DeviceWorkspaceManager::planSerialFamily({second, first});
    ASSERT_TRUE(forward.valid()) << forward.error;
    ASSERT_TRUE(reverse.valid()) << reverse.error;
    ASSERT_EQ(forward.total_bytes, reverse.total_bytes);
    ASSERT_EQ(forward.placements.size(), reverse.placements.size());

    for (const auto &placement : forward.placements)
    {
        const auto *other =
            reverse.find(placement.descriptor.name);
        ASSERT_NE(other, nullptr);
        EXPECT_EQ(other->offset, placement.offset);
        EXPECT_EQ(
            other->descriptor.size_bytes,
            placement.descriptor.size_bytes);
    }
    ASSERT_NE(forward.find("shared"), nullptr);
    EXPECT_EQ(forward.find("shared")->descriptor.size_bytes, 512u);
}

/**
 * @brief Initialize-once contents cannot be overlaid by another serial graph.
 *
 * Captured kernels retain stable pointers, but an immutable lookup table also
 * retains live bytes after its own participant completes. A participant that
 * does not mention the table must therefore be unable to reuse its interval.
 */
TEST_F(
    Test__DeviceWorkspaceManager,
    SerialFamilyPlannerPreservesPersistentContentAcrossParticipants)
{
    WorkspaceRequirements first;
    first.buffers = {
        {"immutable_table",
         128,
         1,
         true,
         WorkspaceExecutionRegime::Any,
         WorkspaceContentLifetime::SerialGraphFamily},
        {"first_scratch", 256, 1, true},
    };
    WorkspaceRequirements second;
    second.buffers = {
        {"second_scratch", 384, 1, true},
    };

    const SerialWorkspaceFamilyPlan plan =
        DeviceWorkspaceManager::planSerialFamily({first, second});
    ASSERT_TRUE(plan.valid()) << plan.error;
    ASSERT_EQ(plan.total_bytes, 512u)
        << "Persistent bytes should coexist with the larger mutually exclusive scratch interval";

    const auto *table = plan.find("immutable_table");
    const auto *first_scratch = plan.find("first_scratch");
    const auto *second_scratch = plan.find("second_scratch");
    ASSERT_NE(table, nullptr);
    ASSERT_NE(first_scratch, nullptr);
    ASSERT_NE(second_scratch, nullptr);
    EXPECT_EQ(
        table->descriptor.content_lifetime,
        WorkspaceContentLifetime::SerialGraphFamily);

    const auto overlaps = [](const SerialWorkspaceBufferPlacement &lhs,
                             const SerialWorkspaceBufferPlacement &rhs)
    {
        const size_t lhs_end = lhs.offset + lhs.descriptor.size_bytes;
        const size_t rhs_end = rhs.offset + rhs.descriptor.size_bytes;
        return lhs.offset < rhs_end && rhs.offset < lhs_end;
    };
    EXPECT_FALSE(overlaps(*table, *first_scratch));
    EXPECT_FALSE(overlaps(*table, *second_scratch));
    EXPECT_TRUE(overlaps(*first_scratch, *second_scratch))
        << "Ordinary participant-local scratch should remain overlayable";
}

TEST_F(Test__DeviceWorkspaceManager, EmitsStructuredMemoryCountersForWorkspaceLayout)
{
    ScopedEnv enable("LLAMINAR_PERF_STATS_JSON", "1");
    PerfStatsCollector::reset();

    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"alpha_visible", 1024, 256, true});
    reqs.buffers.push_back({"beta_visible", 2048, 512, false});

    ASSERT_TRUE(mgr.allocate(reqs));
    mgr.release();

    const auto records = PerfStatsCollector::snapshot({"memory"});
    const auto *block = findMemoryCounter(records, "workspace_block_bytes");
    ASSERT_NE(block, nullptr);
    EXPECT_EQ(block->device, device.to_string());
    EXPECT_GE(block->value, 1024.0 + 2048.0);
    EXPECT_EQ(block->tags.at("buffer_count"), "2");

    const auto *alpha = findMemoryCounter(records, "workspace_suballoc_bytes", "name", "alpha_visible");
    ASSERT_NE(alpha, nullptr);
    EXPECT_DOUBLE_EQ(alpha->value, 1024.0);
    EXPECT_EQ(alpha->tags.at("required"), "true");
    EXPECT_EQ(alpha->tags.at("alignment"), "256");

    const auto *beta = findMemoryCounter(records, "workspace_suballoc_bytes", "name", "beta_visible");
    ASSERT_NE(beta, nullptr);
    EXPECT_DOUBLE_EQ(beta->value, 2048.0);
    EXPECT_EQ(beta->tags.at("required"), "false");
    EXPECT_EQ(beta->tags.at("alignment"), "512");

    const auto *release = findMemoryCounter(records, "workspace_release_bytes");
    ASSERT_NE(release, nullptr);
    EXPECT_EQ(release->tags.at("buffer_count"), "2");
}

// ============================================================================
// Budget Tests
// ============================================================================

TEST_F(Test__DeviceWorkspaceManager, BudgetExceededFailsForRequired)
{
    size_t small_budget = 1024; // 1KB
    DeviceWorkspaceManager mgr(device, small_budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"too_big", 10000, 256, true}); // Required, too big

    EXPECT_FALSE(mgr.allocate(reqs));
    EXPECT_FALSE(mgr.isAllocated());
}

TEST_F(Test__DeviceWorkspaceManager, OptionalBufferSkippedWhenOverBudget)
{
    size_t small_budget = 1024; // 1KB
    DeviceWorkspaceManager mgr(device, small_budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"small_required", 256, 256, true});
    reqs.buffers.push_back({"big_optional", 10000, 256, false}); // Optional, too big

    ASSERT_TRUE(mgr.allocate(reqs)); // Should succeed (optional skipped)
    EXPECT_TRUE(mgr.isAllocated());
    EXPECT_TRUE(mgr.hasBuffer("small_required"));
    EXPECT_FALSE(mgr.hasBuffer("big_optional")); // Skipped
    EXPECT_EQ(mgr.bufferCount(), 1);
}

TEST_F(Test__DeviceWorkspaceManager, ZeroBudgetRejectsAllocation)
{
    DeviceWorkspaceManager mgr(device, 0); // Zero budget

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"tiny", 1, 1, true});

    EXPECT_FALSE(mgr.allocate(reqs));
}

TEST_F(Test__DeviceWorkspaceManager, UsedBytesTracked)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"buf1", 1024, 256, true});
    reqs.buffers.push_back({"buf2", 2048, 256, true});

    ASSERT_TRUE(mgr.allocate(reqs));

    // Used should be >= sum of buffers (may be more due to alignment)
    EXPECT_GE(mgr.used(), 1024 + 2048);
    EXPECT_LE(mgr.used(), mgr.budget());
    EXPECT_GT(mgr.remaining(), 0);
}

// ============================================================================
// Alignment Tests
// ============================================================================

TEST_F(Test__DeviceWorkspaceManager, AlignmentRespected)
{
    DeviceWorkspaceManager mgr(device, budget);

    // Note: CPUBackend allocates with 64-byte base alignment, so we test
    // alignments up to 64 bytes. GPU backends provide higher alignment.
    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"aligned_16", 100, 16, true});
    reqs.buffers.push_back({"aligned_64", 100, 64, true});

    ASSERT_TRUE(mgr.allocate(reqs));

    void *ptr16 = mgr.getBuffer("aligned_16");
    void *ptr64 = mgr.getBuffer("aligned_64");

    EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr16) % 16, 0);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr64) % 64, 0);
}

TEST_F(Test__DeviceWorkspaceManager, DifferentAlignments)
{
    DeviceWorkspaceManager mgr(device, budget);

    // Note: CPUBackend allocates with 64-byte base alignment, so we can only
    // guarantee alignments up to 64 bytes in suballocated buffers.
    // GPU backends (CUDA/ROCm) typically provide much higher base alignment.
    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"align_1", 17, 1, true});    // Minimal alignment
    reqs.buffers.push_back({"align_16", 33, 16, true});  // 16-byte alignment
    reqs.buffers.push_back({"align_64", 100, 64, true}); // 64-byte alignment (max for CPU)

    ASSERT_TRUE(mgr.allocate(reqs));

    void *ptr1 = mgr.getBuffer("align_1");
    void *ptr16 = mgr.getBuffer("align_16");
    void *ptr64 = mgr.getBuffer("align_64");

    ASSERT_NE(ptr1, nullptr);
    ASSERT_NE(ptr16, nullptr);
    ASSERT_NE(ptr64, nullptr);

    EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr16) % 16, 0);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(ptr64) % 64, 0);
}

// ============================================================================
// Release Tests
// ============================================================================

TEST_F(Test__DeviceWorkspaceManager, ReleaseFreesMemory)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"test", 4096, 256, true});

    ASSERT_TRUE(mgr.allocate(reqs));
    EXPECT_TRUE(mgr.isAllocated());

    mgr.release();

    EXPECT_FALSE(mgr.isAllocated());
    EXPECT_EQ(mgr.bufferCount(), 0);
    EXPECT_EQ(mgr.getBuffer("test"), nullptr);
    EXPECT_EQ(mgr.used(), 0);
}

TEST_F(Test__DeviceWorkspaceManager, DoubleReleaseIsSafe)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"test", 4096, 256, true});

    ASSERT_TRUE(mgr.allocate(reqs));

    mgr.release();
    mgr.release(); // Should not crash
    mgr.release(); // Should not crash

    EXPECT_FALSE(mgr.isAllocated());
}

TEST_F(Test__DeviceWorkspaceManager, ReallocateAfterRelease)
{
    DeviceWorkspaceManager mgr(device, budget);

    // First allocation
    WorkspaceRequirements reqs1;
    reqs1.buffers.push_back({"first", 1024, 256, true});
    ASSERT_TRUE(mgr.allocate(reqs1));
    EXPECT_TRUE(mgr.hasBuffer("first"));

    mgr.release();

    // Second allocation with different buffers
    WorkspaceRequirements reqs2;
    reqs2.buffers.push_back({"second_a", 2048, 256, true});
    reqs2.buffers.push_back({"second_b", 4096, 256, true});
    ASSERT_TRUE(mgr.allocate(reqs2));

    EXPECT_FALSE(mgr.hasBuffer("first")); // Old buffer gone
    EXPECT_TRUE(mgr.hasBuffer("second_a"));
    EXPECT_TRUE(mgr.hasBuffer("second_b"));
    EXPECT_EQ(mgr.bufferCount(), 2);
}

// ============================================================================
// Buffer Access Tests
// ============================================================================

TEST_F(Test__DeviceWorkspaceManager, GetNonexistentBufferReturnsNull)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"exists", 1024, 256, true});

    ASSERT_TRUE(mgr.allocate(reqs));

    EXPECT_EQ(mgr.getBuffer("nonexistent"), nullptr);
    EXPECT_EQ(mgr.getBufferSize("nonexistent"), 0);
    EXPECT_FALSE(mgr.hasBuffer("nonexistent"));
}

TEST_F(Test__DeviceWorkspaceManager, BufferNamesReturned)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"alpha", 1024, 256, true});
    reqs.buffers.push_back({"beta", 1024, 256, true});
    reqs.buffers.push_back({"gamma", 1024, 256, true});

    ASSERT_TRUE(mgr.allocate(reqs));

    auto names = mgr.bufferNames();
    EXPECT_EQ(names.size(), 3);

    // Check all names present (order may vary)
    std::set<std::string> name_set(names.begin(), names.end());
    EXPECT_TRUE(name_set.count("alpha"));
    EXPECT_TRUE(name_set.count("beta"));
    EXPECT_TRUE(name_set.count("gamma"));
}

TEST_F(Test__DeviceWorkspaceManager, BufferNamesEmptyWhenNotAllocated)
{
    DeviceWorkspaceManager mgr(device, budget);
    auto names = mgr.bufferNames();
    EXPECT_TRUE(names.empty());
}

// ============================================================================
// Edge Case Tests
// ============================================================================

TEST_F(Test__DeviceWorkspaceManager, EmptyRequirementsSucceeds)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs; // Empty

    EXPECT_TRUE(mgr.allocate(reqs));
    EXPECT_TRUE(mgr.isAllocated());
    EXPECT_EQ(mgr.bufferCount(), 0);
    EXPECT_EQ(mgr.used(), 0);
}

TEST_F(Test__DeviceWorkspaceManager, SingleByteBuffer)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"tiny", 1, 1, true});

    ASSERT_TRUE(mgr.allocate(reqs));
    EXPECT_TRUE(mgr.hasBuffer("tiny"));
    EXPECT_EQ(mgr.getBufferSize("tiny"), 1);

    // Should be writable
    char *ptr = static_cast<char *>(mgr.getBuffer("tiny"));
    ASSERT_NE(ptr, nullptr);
    *ptr = 'X';
}

TEST_F(Test__DeviceWorkspaceManager, LargeBuffer)
{
    size_t large_budget = 100 * 1024 * 1024; // 100MB
    DeviceWorkspaceManager mgr(device, large_budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"large", 64 * 1024 * 1024, 256, true}); // 64MB

    ASSERT_TRUE(mgr.allocate(reqs));
    EXPECT_TRUE(mgr.hasBuffer("large"));
    EXPECT_EQ(mgr.getBufferSize("large"), 64 * 1024 * 1024);

    void *ptr = mgr.getBuffer("large");
    ASSERT_NE(ptr, nullptr);
}

TEST_F(Test__DeviceWorkspaceManager, ExactBudgetAllocation)
{
    size_t exact_budget = 4096;
    DeviceWorkspaceManager mgr(device, exact_budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"exact", 4096, 1, true}); // Exactly budget size

    ASSERT_TRUE(mgr.allocate(reqs));
    EXPECT_TRUE(mgr.hasBuffer("exact"));
    EXPECT_EQ(mgr.used(), 4096);
    EXPECT_EQ(mgr.remaining(), 0);
}

TEST_F(Test__DeviceWorkspaceManager, OneBytesOverBudget)
{
    size_t exact_budget = 4096;
    DeviceWorkspaceManager mgr(device, exact_budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"over", 4097, 1, true}); // One byte over

    EXPECT_FALSE(mgr.allocate(reqs));
}

TEST_F(Test__DeviceWorkspaceManager, AllOptionalBuffers)
{
    size_t small_budget = 100;
    DeviceWorkspaceManager mgr(device, small_budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"opt1", 1000, 1, false}); // Optional, too big
    reqs.buffers.push_back({"opt2", 2000, 1, false}); // Optional, too big

    // Should succeed with no buffers allocated
    ASSERT_TRUE(mgr.allocate(reqs));
    EXPECT_TRUE(mgr.isAllocated());
    EXPECT_EQ(mgr.bufferCount(), 0);
    EXPECT_FALSE(mgr.hasBuffer("opt1"));
    EXPECT_FALSE(mgr.hasBuffer("opt2"));
}

TEST_F(Test__DeviceWorkspaceManager, MixedRequiredOptional)
{
    size_t budget = 2048;
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"req1", 512, 256, true});    // Required, fits
    reqs.buffers.push_back({"opt1", 512, 256, false});   // Optional, fits
    reqs.buffers.push_back({"req2", 256, 256, true});    // Required, fits
    reqs.buffers.push_back({"opt2", 10000, 256, false}); // Optional, too big

    ASSERT_TRUE(mgr.allocate(reqs));
    EXPECT_TRUE(mgr.hasBuffer("req1"));
    EXPECT_TRUE(mgr.hasBuffer("opt1"));
    EXPECT_TRUE(mgr.hasBuffer("req2"));
    EXPECT_FALSE(mgr.hasBuffer("opt2")); // Skipped
    EXPECT_EQ(mgr.bufferCount(), 3);
}

TEST_F(Test__DeviceWorkspaceManager, DoubleAllocateWithoutReleaseFails)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"first", 1024, 256, true});

    ASSERT_TRUE(mgr.allocate(reqs));

    // Second allocate without release should fail
    WorkspaceRequirements reqs2;
    reqs2.buffers.push_back({"second", 2048, 256, true});

    EXPECT_FALSE(mgr.allocate(reqs2));

    // Original allocation should still be intact
    EXPECT_TRUE(mgr.hasBuffer("first"));
    EXPECT_FALSE(mgr.hasBuffer("second"));
}

/**
 * @brief Append-only growth preserves every address a captured graph can own.
 */
TEST_F(Test__DeviceWorkspaceManager, ExtendRetainsOldStorageAndStableNames)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements initial;
    initial.buffers.push_back({"growing", 1024, 64, true});
    initial.buffers.push_back({"stable", 1024, 64, true});
    ASSERT_TRUE(mgr.allocate(initial));

    auto *old_growing =
        static_cast<unsigned char *>(mgr.getBuffer("growing"));
    auto *old_stable =
        static_cast<unsigned char *>(mgr.getBuffer("stable"));
    ASSERT_NE(old_growing, nullptr);
    ASSERT_NE(old_stable, nullptr);
    old_growing[0] = 0x5a;
    old_stable[0] = 0xa5;

    WorkspaceRequirements extension;
    extension.buffers.push_back({"growing", 4096, 64, true});
    extension.buffers.push_back({"stable", 1024, 64, true});
    extension.buffers.push_back({"new_name", 2048, 64, true});
    ASSERT_TRUE(mgr.extend(extension));

    EXPECT_NE(mgr.getBuffer("growing"), old_growing);
    EXPECT_EQ(mgr.getBufferSize("growing"), 4096u);
    EXPECT_EQ(mgr.getBuffer("stable"), old_stable);
    EXPECT_EQ(mgr.getBufferSize("stable"), 1024u);
    EXPECT_NE(mgr.getBuffer("new_name"), nullptr);
    EXPECT_EQ(old_growing[0], 0x5a)
        << "Superseded storage must remain live for captured graph executables";
    EXPECT_EQ(old_stable[0], 0xa5);
}

TEST_F(Test__DeviceWorkspaceManager, ExtendFailsClosedWhenRequiredGrowthExceedsBudget)
{
    DeviceWorkspaceManager mgr(device, 4096);

    WorkspaceRequirements initial;
    initial.buffers.push_back({"initial", 3072, 64, true});
    ASSERT_TRUE(mgr.allocate(initial));
    void *initial_address = mgr.getBuffer("initial");

    WorkspaceRequirements extension;
    extension.buffers.push_back({"required_growth", 2048, 64, true});
    EXPECT_FALSE(mgr.extend(extension));
    EXPECT_EQ(mgr.getBuffer("initial"), initial_address);
    EXPECT_FALSE(mgr.hasBuffer("required_growth"));
}

// ============================================================================
// Buffer Content Tests
// ============================================================================

TEST_F(Test__DeviceWorkspaceManager, BuffersAreIndependent)
{
    DeviceWorkspaceManager mgr(device, budget);

    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"buf_a", 256, 256, true});
    reqs.buffers.push_back({"buf_b", 256, 256, true});

    ASSERT_TRUE(mgr.allocate(reqs));

    char *a = static_cast<char *>(mgr.getBuffer("buf_a"));
    char *b = static_cast<char *>(mgr.getBuffer("buf_b"));

    // Fill buffers with different patterns
    std::memset(a, 0xAA, 256);
    std::memset(b, 0xBB, 256);

    // Verify patterns are independent
    for (int i = 0; i < 256; i++)
    {
        EXPECT_EQ(static_cast<unsigned char>(a[i]), 0xAA);
        EXPECT_EQ(static_cast<unsigned char>(b[i]), 0xBB);
    }
}

// ============================================================================
// Persistent Graph Metadata Slot Tests
// ============================================================================

TEST_F(Test__DeviceWorkspaceManager, PersistentMetadataLeasesAreExclusiveAndReusable)
{
    DeviceWorkspaceManager mgr(device, budget);

    auto first = mgr.acquirePersistentSlot("moe_gateup_descriptors", 2);
    auto second = mgr.acquirePersistentSlot("moe_gateup_descriptors", 2);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);
    EXPECT_EQ(first->slot(), 0u);
    EXPECT_EQ(second->slot(), 1u);
    EXPECT_EQ(
        mgr.acquirePersistentSlot("moe_gateup_descriptors", 2),
        nullptr)
        << "A full graph-metadata domain must fail closed instead of aliasing "
           "an address already captured by another kernel";

    first.reset();
    auto replacement = mgr.acquirePersistentSlot("moe_gateup_descriptors", 2);
    ASSERT_NE(replacement, nullptr);
    EXPECT_EQ(replacement->slot(), 0u)
        << "Destroying an owner must return its immutable metadata slot";

    auto independent_domain =
        mgr.acquirePersistentSlot("moe_down_descriptors", 2);
    ASSERT_NE(independent_domain, nullptr);
    EXPECT_EQ(independent_domain->slot(), 0u)
        << "Separate physical descriptor tables have separate ownership domains";
}

/**
 * @brief Mutable pointer tables remain exclusive when weight descriptors are shared.
 *
 * Two captured graph owners may adopt the same immutable descriptor identity,
 * but their gate/up scratch arrays must resolve to different physical slots.
 * Capture is lookup-only and cannot silently acquire an unprepared owner slot.
 */
TEST_F(Test__DeviceWorkspaceManager, RuntimePointerOwnersDoNotAliasSharedDescriptors)
{
    DeviceWorkspaceManager mgr(device, budget);
    MoERuntimePointerWorkspaceOwners first_graph;
    MoERuntimePointerWorkspaceOwners second_graph;
    MoERuntimePointerWorkspaceOwners cold_graph;

    constexpr std::size_t shared_descriptor_slot = 17;
    constexpr std::size_t table_decode_scope = 0;
    const auto first_slot = first_graph.resolve(
        &mgr,
        MoERuntimePointerArrayRole::GateUp,
        shared_descriptor_slot,
        table_decode_scope,
        MoERuntimePointerWorkspaceAccess::WarmupMayAcquire,
        "first graph gate/up");
    const auto first_slot_again = first_graph.resolve(
        &mgr,
        MoERuntimePointerArrayRole::GateUp,
        shared_descriptor_slot,
        table_decode_scope,
        MoERuntimePointerWorkspaceAccess::CaptureExistingOnly,
        "first graph gate/up capture");
    const auto second_slot = second_graph.resolve(
        &mgr,
        MoERuntimePointerArrayRole::GateUp,
        shared_descriptor_slot,
        table_decode_scope,
        MoERuntimePointerWorkspaceAccess::WarmupMayAcquire,
        "second graph gate/up");

    ASSERT_TRUE(first_slot.has_value());
    ASSERT_TRUE(first_slot_again.has_value());
    ASSERT_TRUE(second_slot.has_value());
    EXPECT_EQ(*first_slot_again, *first_slot);
    EXPECT_NE(*second_slot, *first_slot)
        << "A descriptor publication slot is not mutable pointer-array ownership";

    EXPECT_FALSE(cold_graph.resolve(
        &mgr,
        MoERuntimePointerArrayRole::GateUp,
        shared_descriptor_slot,
        table_decode_scope,
        MoERuntimePointerWorkspaceAccess::CaptureExistingOnly,
        "cold graph capture").has_value())
        << "Capture must fail closed when warmup did not reserve its exact slot";

    // Gate/up and down have distinct physical buffers and ownership domains.
    const auto down_slot = first_graph.resolve(
        &mgr,
        MoERuntimePointerArrayRole::Down,
        shared_descriptor_slot,
        table_decode_scope,
        MoERuntimePointerWorkspaceAccess::WarmupMayAcquire,
        "first graph down");
    ASSERT_TRUE(down_slot.has_value());

    first_graph.reset();
    const auto replacement_slot = cold_graph.resolve(
        &mgr,
        MoERuntimePointerArrayRole::GateUp,
        shared_descriptor_slot,
        table_decode_scope,
        MoERuntimePointerWorkspaceAccess::WarmupMayAcquire,
        "replacement graph gate/up");
    ASSERT_TRUE(replacement_slot.has_value());
    EXPECT_EQ(*replacement_slot, *first_slot)
        << "Retiring a graph must return its pointer slot to the RAII registry";
}

TEST_F(Test__DeviceWorkspaceManager, PersistentSlotAddressesUseTheDeclaredTableStride)
{
    DeviceWorkspaceManager mgr(device, budget);
    WorkspaceRequirements reqs;
    reqs.buffers.push_back({"persistent_router_table", 1024, 256, true});
    ASSERT_TRUE(mgr.allocate(reqs));

    auto first = mgr.acquirePersistentSlot("router_gate", 2);
    auto second = mgr.acquirePersistentSlot("router_gate", 2);
    ASSERT_NE(first, nullptr);
    ASSERT_NE(second, nullptr);

    void *small_payload = mgr.getPersistentSlotBuffer(
        "persistent_router_table",
        /*slot_capacity=*/2,
        first->slot(),
        /*payload_bytes=*/64);
    void *large_payload = mgr.getPersistentSlotBuffer(
        "persistent_router_table",
        /*slot_capacity=*/2,
        second->slot(),
        /*payload_bytes=*/384);
    ASSERT_NE(small_payload, nullptr);
    ASSERT_NE(large_payload, nullptr);

    const auto byte_distance =
        static_cast<char *>(large_payload) -
        static_cast<char *>(small_payload);
    EXPECT_EQ(byte_distance, 512)
        << "Different payload sizes must not change the common slot stride";
    EXPECT_EQ(
        mgr.getPersistentSlotBuffer(
            "persistent_router_table",
            /*slot_capacity=*/2,
            second->slot(),
            /*payload_bytes=*/513),
        nullptr)
        << "A payload wider than its fixed slot must fail before publication";
}

TEST_F(Test__DeviceWorkspaceManager, RouterGateIdentityIgnoresRequestLocalTensorWrappers)
{
    constexpr std::uint64_t kWorkspaceGeneration = 37;
    const void *const device_weight =
        reinterpret_cast<const void *>(std::uintptr_t{0x100000});
    const auto expected = DeviceResidentRouterGateCacheKey::make(
        kWorkspaceGeneration,
        device_weight,
        /*model_width=*/2048,
        /*expert_count=*/256);

    EXPECT_NE(expected, DeviceResidentRouterGateCacheKey::make(
        kWorkspaceGeneration, device_weight, 2048, 256, RouterQ8Basis::SignedHadamard32));

    /*
     * Rebuilt graph views may have arbitrary host addresses. Simulate many
     * requests and prove none of those wrapper identities can alter the
     * prepared device-weight key.
     */
    for (int request = 0; request < 256; ++request)
    {
        int request_local_tensor_wrapper = request;
        (void)request_local_tensor_wrapper;
        EXPECT_EQ(
            DeviceResidentRouterGateCacheKey::make(
                kWorkspaceGeneration,
                device_weight,
                /*model_width=*/2048,
                /*expert_count=*/256),
            expected);
    }

    EXPECT_NE(
        DeviceResidentRouterGateCacheKey::make(
            kWorkspaceGeneration + 1,
            device_weight,
            /*model_width=*/2048,
            /*expert_count=*/256),
        expected);
    EXPECT_NE(
        DeviceResidentRouterGateCacheKey::make(
            kWorkspaceGeneration,
            reinterpret_cast<const void *>(std::uintptr_t{0x200000}),
            /*model_width=*/2048,
            /*expert_count=*/256),
        expected);
    EXPECT_NE(
        DeviceResidentRouterGateCacheKey::make(
            kWorkspaceGeneration,
            device_weight,
            /*model_width=*/4096,
            /*expert_count=*/256),
        expected);
}

TEST_F(Test__DeviceWorkspaceManager, ImmutablePublicationIsSharedAcrossGraphLocalOwners)
{
    DeviceWorkspaceManager mgr(device, budget);
    const PersistentWorkspacePublicationKey router_gate{
        .word0 = mgr.id(),
        .word1 = 0x100000,
        .word2 = 2048,
        .word3 = 256,
    };
    int factory_calls = 0;

    /*
     * A long-context server run constructs many graph-local routed-pipeline
     * kernel owners. All of them consume the same immutable router conversion;
     * ownership must therefore converge on one workspace publication rather
     * than exhausting one slot per graph object.
     */
    std::shared_ptr<void> expected_publication;
    for (int graph_owner = 0; graph_owner < 256; ++graph_owner)
    {
        const auto result = mgr.getOrCreatePersistentPublication(
            "rocm_moe_router_q8_gate_cache",
            router_gate,
            /*slot_capacity=*/2,
            [&](size_t slot) -> std::shared_ptr<void>
            {
                ++factory_calls;
                EXPECT_EQ(slot, 0u);
                return std::make_shared<int>(17);
            });
        ASSERT_TRUE(result);
        EXPECT_EQ(result.slot, 0u);
        EXPECT_EQ(result.created, graph_owner == 0);
        if (!expected_publication)
            expected_publication = result.publication;
        EXPECT_EQ(result.publication, expected_publication);
    }
    EXPECT_EQ(factory_calls, 1)
        << "The immutable device bytes must be published once, not once per graph-local kernel";

    const auto second = mgr.getOrCreatePersistentPublication(
        "rocm_moe_router_q8_gate_cache",
        PersistentWorkspacePublicationKey{
            .word0 = mgr.id(),
            .word1 = 0x200000,
            .word2 = 2048,
            .word3 = 256,
        },
        /*slot_capacity=*/2,
        [](size_t slot) -> std::shared_ptr<void>
        {
            EXPECT_EQ(slot, 1u);
            return std::make_shared<int>(23);
        });
    ASSERT_TRUE(second);
    EXPECT_TRUE(second.created);
    EXPECT_EQ(second.slot, 1u);

    EXPECT_FALSE(mgr.getOrCreatePersistentPublication(
        "rocm_moe_router_q8_gate_cache",
        PersistentWorkspacePublicationKey{
            .word0 = mgr.id(),
            .word1 = 0x300000,
            .word2 = 2048,
            .word3 = 256,
        },
        /*slot_capacity=*/2,
        [](size_t) -> std::shared_ptr<void>
        {
            return std::make_shared<int>(29);
        }))
        << "A genuinely distinct immutable weight must still fail closed when "
           "the physical table is full";
}

TEST_F(Test__DeviceWorkspaceManager, FailedImmutablePublicationRollsBackItsSlot)
{
    DeviceWorkspaceManager mgr(device, budget);
    const PersistentWorkspacePublicationKey key{
        .word0 = mgr.id(),
        .word1 = 0x100000,
        .word2 = 2048,
        .word3 = 256,
    };

    EXPECT_FALSE(mgr.getOrCreatePersistentPublication(
        "cuda_moe_router_q8_gate_cache",
        key,
        /*slot_capacity=*/1,
        [](size_t) -> std::shared_ptr<void>
        {
            return {};
        }));

    const auto retry = mgr.getOrCreatePersistentPublication(
        "cuda_moe_router_q8_gate_cache",
        key,
        /*slot_capacity=*/1,
        [](size_t slot) -> std::shared_ptr<void>
        {
            EXPECT_EQ(slot, 0u);
            return std::make_shared<int>(31);
        });
    ASSERT_TRUE(retry);
    EXPECT_TRUE(retry.created);
    EXPECT_EQ(retry.slot, 0u)
        << "A failed event or conversion setup must not poison the immutable publication namespace";
}

/**
 * @brief Variable-width publication identity remains collision-free.
 *
 * MoE descriptor tables share matrix geometry across model layers. Their
 * complete per-expert device-pointer records therefore live in the key's exact
 * identity tail; a fixed four-word prefix or digest cannot distinguish them
 * safely.
 */
TEST_F(Test__DeviceWorkspaceManager, ImmutablePublicationComparesExactIdentityTail)
{
    DeviceWorkspaceManager mgr(device, budget);
    const PersistentWorkspacePublicationKey first_key{
        .word0 = 256,
        .word1 = 2048,
        .word2 = 512,
        .word3 = 2,
        .identity_words = {11, 12, 13, 14},
    };
    const PersistentWorkspacePublicationKey second_key{
        .word0 = 256,
        .word1 = 2048,
        .word2 = 512,
        .word3 = 2,
        .identity_words = {11, 12, 13, 15},
    };

    const auto first = mgr.getOrCreatePersistentPublication(
        "exact_descriptor_identity",
        first_key,
        /*slot_capacity=*/2,
        [](size_t slot) -> std::shared_ptr<void>
        {
            EXPECT_EQ(slot, 0u);
            return std::make_shared<int>(11);
        });
    ASSERT_TRUE(first);
    EXPECT_TRUE(first.created);

    const auto adopted = mgr.getOrCreatePersistentPublication(
        "exact_descriptor_identity",
        first_key,
        /*slot_capacity=*/2,
        [](size_t) -> std::shared_ptr<void>
        {
            ADD_FAILURE()
                << "An exact identity must adopt the existing publication";
            return {};
        });
    ASSERT_TRUE(adopted);
    EXPECT_FALSE(adopted.created);
    EXPECT_EQ(adopted.slot, first.slot);

    const auto distinct = mgr.getOrCreatePersistentPublication(
        "exact_descriptor_identity",
        second_key,
        /*slot_capacity=*/2,
        [](size_t slot) -> std::shared_ptr<void>
        {
            EXPECT_EQ(slot, 1u);
            return std::make_shared<int>(15);
        });
    ASSERT_TRUE(distinct);
    EXPECT_TRUE(distinct.created);
    EXPECT_NE(distinct.slot, first.slot);
}

/**
 * @brief Proves graph-family cardinality cannot consume descriptor capacity.
 *
 * Dynamic MTP materializes many graph-local MoE kernel owners for verifier
 * depths and prefill buckets. Those owners all reference the same immutable
 * prepared-weight descriptor bytes. Descriptor capacity therefore scales with
 * unique tables, never with the number of captured graph objects.
 */
TEST_F(
    Test__DeviceWorkspaceManager,
    ExactDescriptorPublicationDoesNotScaleWithGraphOwnerCount)
{
    DeviceWorkspaceManager mgr(device, budget);
    const PersistentWorkspacePublicationKey descriptor_key{
        .word0 = 256,
        .word1 = 2048,
        .word2 = 512,
        .word3 = 2,
        .identity_words = {100, 200, 300, 400, 500, 600},
    };

    constexpr int kGraphOwnerCount = 2048;
    int factory_calls = 0;
    std::shared_ptr<void> canonical_publication;
    for (int graph_owner = 0; graph_owner < kGraphOwnerCount; ++graph_owner)
    {
        const auto result = mgr.getOrCreatePersistentPublication(
            "cuda_moe_grouped_gateup_descriptors",
            descriptor_key,
            /*slot_capacity=*/1,
            [&](size_t slot) -> std::shared_ptr<void>
            {
                EXPECT_EQ(slot, 0u);
                ++factory_calls;
                return std::make_shared<int>(graph_owner);
            });
        ASSERT_TRUE(result);
        EXPECT_EQ(result.slot, 0u);
        if (!canonical_publication)
        {
            EXPECT_TRUE(result.created);
            canonical_publication = result.publication;
        }
        else
        {
            EXPECT_FALSE(result.created);
            EXPECT_EQ(result.publication, canonical_publication);
        }
    }

    EXPECT_EQ(factory_calls, 1)
        << "Only the first graph owner may publish immutable descriptor bytes";
}

/**
 * @brief Ordered mutation removes the obsolete exact identity.
 *
 * Dynamic expert descriptors keep their captured address while transfer-slot
 * contents change. A graph requesting the old descriptor identity afterward
 * must receive fresh storage, while the replacement identity adopts the
 * re-recorded publication.
 */
TEST_F(Test__DeviceWorkspaceManager, OrderedPublicationWriteReindexesExactIdentity)
{
    DeviceWorkspaceManager mgr(device, budget);
    const PersistentWorkspacePublicationKey before{
        .word0 = 40,
        .identity_words = {100, 200},
    };
    const PersistentWorkspacePublicationKey after{
        .word0 = 40,
        .identity_words = {100, 300},
    };

    const auto original = mgr.getOrCreatePersistentPublication(
        "dynamic_descriptor_table",
        before,
        /*slot_capacity=*/2,
        [](size_t slot) -> std::shared_ptr<void>
        {
            EXPECT_EQ(slot, 0u);
            return std::make_shared<int>(1);
        });
    ASSERT_TRUE(original);
    int rewrite_calls = 0;
    ASSERT_TRUE(mgr.rewritePersistentPublication(
        "dynamic_descriptor_table",
        after,
        original.publication,
        original.slot,
        /*slot_capacity=*/2,
        [&]()
        {
            ++rewrite_calls;
            return true;
        }));
    EXPECT_EQ(rewrite_calls, 1);

    const auto adopted_after = mgr.getOrCreatePersistentPublication(
        "dynamic_descriptor_table",
        after,
        /*slot_capacity=*/2,
        [](size_t) -> std::shared_ptr<void>
        {
            ADD_FAILURE()
                << "Replacement identity must adopt the ordered publication";
            return {};
        });
    ASSERT_TRUE(adopted_after);
    EXPECT_FALSE(adopted_after.created);
    EXPECT_EQ(adopted_after.publication, original.publication);

    const auto recreated_before = mgr.getOrCreatePersistentPublication(
        "dynamic_descriptor_table",
        before,
        /*slot_capacity=*/2,
        [](size_t slot) -> std::shared_ptr<void>
        {
            EXPECT_EQ(slot, 1u);
            return std::make_shared<int>(2);
        });
    ASSERT_TRUE(recreated_before);
    EXPECT_TRUE(recreated_before.created);
    EXPECT_NE(recreated_before.publication, original.publication);
}

TEST_F(Test__DeviceWorkspaceManager, ReleaseInvalidatesOldMetadataLeaseNamespace)
{
    DeviceWorkspaceManager mgr(device, budget);

    auto old_lease = mgr.acquirePersistentSlot("moe_expert_masks", 1);
    ASSERT_NE(old_lease, nullptr);
    EXPECT_EQ(old_lease->slot(), 0u);

    mgr.release();

    auto new_lease = mgr.acquirePersistentSlot("moe_expert_masks", 1);
    ASSERT_NE(new_lease, nullptr);
    EXPECT_EQ(new_lease->slot(), 0u)
        << "A replacement device allocation must not inherit occupied slots "
           "from graph owners tied to the released allocation";

    old_lease.reset();
    EXPECT_EQ(
        mgr.acquirePersistentSlot("moe_expert_masks", 1),
        nullptr)
        << "Destroying an obsolete lease must not release a slot in the new namespace";
}

// ============================================================================
// Device Tests
// ============================================================================

TEST_F(Test__DeviceWorkspaceManager, DeviceReturnsCorrectValue)
{
    {
        DeviceWorkspaceManager mgr(DeviceId::cpu(), budget);
        EXPECT_TRUE(mgr.device().is_cpu());
    }

    // Note: CUDA/ROCm device tests would require actual GPU
    // These test just the DeviceId storage, not actual allocation
    {
        DeviceWorkspaceManager mgr(DeviceId::cuda(0), budget);
        EXPECT_TRUE(mgr.device().is_cuda());
        EXPECT_EQ(mgr.device().ordinal, 0);
    }

    {
        DeviceWorkspaceManager mgr(DeviceId::rocm(1), budget);
        EXPECT_TRUE(mgr.device().is_rocm());
        EXPECT_EQ(mgr.device().ordinal, 1);
    }
}

/** @test Retained storage spans reject foreign/empty/overflowed geometry without a device. */
TEST(Test__CapturedNativeAllocation, SpanAdmissionAndRetirement) {
    alignas(256) std::byte bytes[256];
    auto identity=std::make_shared<const NativeAllocationCaptureIdentity>();
    const auto device=DeviceId::cuda(0);
    EXPECT_NO_THROW(NativeAllocationCaptureLease::requireUnborrowed(identity));
    {
        auto lease=NativeAllocationCaptureLease::acquire(identity,bytes,sizeof(bytes),device,bytes+32,64,device);
        auto second=NativeAllocationCaptureLease::acquire(identity,bytes,sizeof(bytes),device,bytes+32,64,device);
        EXPECT_TRUE(lease.sameStorage(second));
        EXPECT_THROW(NativeAllocationCaptureLease::requireUnborrowed(identity),std::logic_error);
        EXPECT_THROW(NativeAllocationCaptureLease::acquire(identity,bytes,sizeof(bytes),device,bytes,257,device),std::invalid_argument);
        EXPECT_THROW(NativeAllocationCaptureLease::acquire(identity,bytes,sizeof(bytes),device,bytes,0,device),std::invalid_argument);
        EXPECT_THROW(NativeAllocationCaptureLease::acquire(identity,bytes,sizeof(bytes),device,bytes,1,DeviceId::cuda(1)),std::invalid_argument);
        EXPECT_THROW(NativeAllocationCaptureLease::acquire(identity,bytes,sizeof(bytes),device,bytes+256,1,device),std::invalid_argument);
    }
    EXPECT_NO_THROW(NativeAllocationCaptureLease::requireUnborrowed(identity));
}
/** @test Same-address record replacement cannot impersonate the original physical allocation. */
TEST(Test__CapturedNativeAllocation, SameAddressReuseHasDistinctIdentity) {
    alignas(256) std::byte bytes[256];
    auto original=std::make_shared<const NativeAllocationCaptureIdentity>();
    auto successor=std::make_shared<const NativeAllocationCaptureIdentity>();
    const auto device=DeviceId::rocm(0);
    auto stale=NativeAllocationCaptureLease::acquire(original,bytes,sizeof(bytes),device,bytes,32,device);
    auto fresh=NativeAllocationCaptureLease::acquire(successor,bytes,sizeof(bytes),device,bytes,32,device);
    EXPECT_FALSE(stale.sameStorage(fresh));
    EXPECT_THROW(NativeAllocationCaptureLease::requireUnborrowed(original),std::logic_error);
    EXPECT_THROW(NativeAllocationCaptureLease::requireUnborrowed(successor),std::logic_error);
}

// ============================================================================
// Typed launch-scratch alias region (rule 15, proven-disjoint intervals)
// ============================================================================

namespace
{
    /** @brief Complete DSV4 counted-prefill plane alias set, same names as production. */
    std::vector<std::string> dsv4LaunchScratchAliases()
    {
        return {"moe_prefill_gate", "dsv4_prefill_ingress_split_bf16", "dsv4.prefill.decoded_kv",
                "dsv4_prefill_output_split_bf16", "dsv4_prefill_post_rounded_bf16"};
    }

    WorkspaceDescriptor dsv4Plane(const char *name, size_t bytes)
    {
        WorkspaceDescriptor descriptor{name, bytes, 256, true, WorkspaceExecutionRegime::PrefillOnly};
        descriptor.alias_with = dsv4LaunchScratchAliases();
        return descriptor;
    }
}

/**
 * @brief A proven-disjoint launch-scratch region is priced at its largest member.
 *
 * Mirrors the DeepSeek-V4 counted prefill planes at C=1,048,576, M=4096: the
 * FP32 MoE gate anchor (402,653,184 B) plus the four chunk-local planes
 * (ingress split 135,266,304; decoded KV 272,760,832; Wo split 134,217,728;
 * post rounded 33,554,432) live in four separate counted launches on one exact
 * capture stream. The requirements accounting and the family planner must both
 * charge 402,653,184 B, not the 978,452,480 B sum, and the decode participant
 * (which keeps the common gate alive) must still fit beside the prefill
 * interval in one family block.
 */
TEST_F(
    Test__DeviceWorkspaceManager,
    LaunchScratchRegionOverlaysPlanesOnGateAnchor)
{
    constexpr size_t kGate = 402653184u, kIngress = 135266304u, kWo = 134217728u,
        kRounded = 33554432u, kDecoded = 272760832u;
    WorkspaceRequirements prefill;
    prefill.buffers.push_back({"moe_prefill_gate", kGate, 256, true});
    prefill.buffers.push_back(dsv4Plane("dsv4_prefill_ingress_split_bf16", kIngress));
    prefill.buffers.push_back(dsv4Plane("dsv4.prefill.decoded_kv", kDecoded));
    prefill.buffers.push_back(dsv4Plane("dsv4_prefill_output_split_bf16", kWo));
    prefill.buffers.push_back(dsv4Plane("dsv4_prefill_post_rounded_bf16", kRounded));
    WorkspaceRequirements decode;
    decode.buffers.push_back({"moe_prefill_gate", kGate, 256, true});
    decode.buffers.push_back({"decode_extra", 65536, 256, true});

    // Admission accounting prices the alias component once, at the largest member.
    EXPECT_EQ(prefill.named_bytes_with_alignment(), kGate)
        << "Four planes plus gate must collapse to the gate interval, not the sum";

    const SerialWorkspaceFamilyPlan plan =
        DeviceWorkspaceManager::planSerialFamily({prefill, decode});
    ASSERT_TRUE(plan.valid()) << plan.error;
    ASSERT_EQ(plan.total_bytes, kGate + 65536u)
        << "Prefill planes reuse the gate interval; decode needs the gate plus its own bank";

    const auto *gate = plan.find("moe_prefill_gate");
    const auto *ingress = plan.find("dsv4_prefill_ingress_split_bf16");
    const auto *decoded = plan.find("dsv4.prefill.decoded_kv");
    const auto *wo = plan.find("dsv4_prefill_output_split_bf16");
    const auto *rounded = plan.find("dsv4_prefill_post_rounded_bf16");
    const auto *decode_extra = plan.find("decode_extra");
    ASSERT_NE(gate, nullptr);
    ASSERT_NE(ingress, nullptr);
    ASSERT_NE(decoded, nullptr);
    ASSERT_NE(wo, nullptr);
    ASSERT_NE(rounded, nullptr);
    ASSERT_NE(decode_extra, nullptr);
    EXPECT_EQ(ingress->offset, gate->offset);
    EXPECT_EQ(decoded->offset, gate->offset);
    EXPECT_EQ(wo->offset, gate->offset);
    EXPECT_EQ(rounded->offset, gate->offset);
    EXPECT_FALSE(gate->offset < decode_extra->offset + decode_extra->descriptor.size_bytes &&
                 decode_extra->offset < gate->offset + kGate)
        << "The common gate name must not overlap the decode-only bank";

    DeviceWorkspaceManager manager(device, plan.total_bytes);
    ASSERT_TRUE(manager.allocateSerialFamily(plan));
    EXPECT_EQ(manager.primaryBlockSize(), kGate + 65536u);
    EXPECT_TRUE(manager.bindSerialParticipant(prefill));
    EXPECT_TRUE(manager.bindSerialParticipant(decode));
    EXPECT_EQ(manager.getBuffer("dsv4.prefill.decoded_kv"),
              manager.getBuffer("moe_prefill_gate"));
}

/** @test The grouped post needs both canonical banks, with no additional physical bytes. */
TEST_F(Test__DeviceWorkspaceManager, GroupedPostMiddleReusesOnlyCanonicalUp)
{
    using namespace llaminar2::deepseek4;
    for (const std::size_t decodedBytes : {12'779'520u, 272'760'832u}) // C33024, C1048576
    for (const std::size_t intermediate : {768u, 1024u, 1280u}) // unequal original intervals, and hot TP2
    {
        constexpr int rows = 4096;
        constexpr std::size_t width = 4096, slots = rows * 6u;
        SCOPED_TRACE(decodedBytes);
        SCOPED_TRACE(intermediate);
        WorkspaceRequirements main;
        main.buffers = {{kPrefillGateAnchor, slots * width * sizeof(float), 256, true},
            {MoEWorkspaceBuffers::PREFILL_UP, slots * intermediate * sizeof(float), 256, true},
            dsv4Plane("dsv4_prefill_ingress_split_bf16", 135'266'304u),
            dsv4Plane("dsv4.prefill.decoded_kv", decodedBytes),
            dsv4Plane("dsv4_prefill_output_split_bf16", 134'217'728u),
            dsv4Plane(kPrefillPostRoundedBank, countedPrefillPostRoundedBytes(rows, width))};
        WorkspaceRequirements floating;
        // Floating decode consumes both original planes; neither is allowed to
        // alias the other when this member runs first or last in the roster.
        floating.buffers = {{kPrefillGateAnchor, 6u * intermediate * sizeof(float), 256, true},
            {MoEWorkspaceBuffers::PREFILL_UP, 6u * intermediate * sizeof(float), 256, true}};
        const auto base = DeviceWorkspaceManager::planSerialFamily({main, floating});
        ASSERT_TRUE(base.valid()) << base.error;
        auto activation = dsv4Plane(kPrefillRoutedActivationBank, countedPrefillRoutedBytes(rows, 6, width));
        WorkspaceDescriptor middle{kPrefillRoutedMiddleBank, countedPrefillRoutedBytes(rows, 6, intermediate),
            256, true, WorkspaceExecutionRegime::PrefillOnly};
        describeGroupedPostScratchLifetime(activation);
        describeGroupedPostScratchLifetime(middle);
        main.buffers.push_back(std::move(activation));
        main.buffers.push_back(std::move(middle));
        for (const auto &roster : {std::vector{main, floating}, std::vector{floating, main}})
        {
            const auto plan = DeviceWorkspaceManager::planSerialFamily(roster);
            ASSERT_TRUE(plan.valid()) << plan.error;
            ASSERT_EQ(plan.total_bytes, base.total_bytes);
            const auto *const a = plan.find(kPrefillRoutedActivationBank);
            const auto *const m = plan.find(kPrefillRoutedMiddleBank);
            const auto *const gate = plan.find(kPrefillGateAnchor);
            const auto *const up = plan.find(MoEWorkspaceBuffers::PREFILL_UP);
            ASSERT_TRUE(a && m && gate && up);
            EXPECT_EQ(a->offset, gate->offset);
            EXPECT_EQ(m->offset, up->offset);
            EXPECT_GE(up->descriptor.size_bytes, m->descriptor.size_bytes);
            const auto disjoint = [](const auto &lhs, const auto &rhs) {
                return lhs.offset + lhs.descriptor.size_bytes <= rhs.offset ||
                       rhs.offset + rhs.descriptor.size_bytes <= lhs.offset;
            };
            EXPECT_TRUE(disjoint(*a, *m));    // GateUp reads input and writes middle.
            EXPECT_TRUE(disjoint(*gate, *m)); // Down reads middle and writes Gate.
        }
    }
}

/**
 * @brief Simultaneous region members are summed, never aliased with each other.
 *
 * The grouped BF16 activation and middle coexist during WGMMA. The middle
 * and gate coexist during Down. The maximum simultaneous set is gate plus
 * middle, so the region must hold 452,984,832 B.
 */
TEST_F(
    Test__DeviceWorkspaceManager,
    SimultaneousRegionMembersAreSummedNotAliased)
{
    constexpr size_t kGate = 402653184u, kActivation = 201326592u, kMiddle = 50331648u;
    WorkspaceRequirements prefill;
    WorkspaceDescriptor gate{"moe_prefill_gate", kGate, 256, true};
    gate.simultaneous_with = {"dsv4_prefill_routed_middle_bf16"};
    prefill.buffers.push_back(gate);
    prefill.buffers.push_back(dsv4Plane("dsv4_prefill_ingress_split_bf16", 135266304u));
    prefill.buffers.push_back(dsv4Plane("dsv4.prefill.decoded_kv", 272760832u));
    prefill.buffers.push_back(dsv4Plane("dsv4_prefill_output_split_bf16", 134217728u));
    prefill.buffers.push_back(dsv4Plane("dsv4_prefill_post_rounded_bf16", 33554432u));
    auto activation = dsv4Plane("dsv4_prefill_routed_activation_bf16", kActivation);
    activation.simultaneous_with.push_back("dsv4_prefill_routed_middle_bf16");
    auto middle = dsv4Plane("dsv4_prefill_routed_middle_bf16", kMiddle);
    middle.simultaneous_with.push_back("dsv4_prefill_routed_activation_bf16");
    // The compact-Down/gate is written while Down still reads middle (ds-10).
    middle.simultaneous_with.push_back("moe_prefill_gate");
    prefill.buffers.push_back(activation);
    prefill.buffers.push_back(middle);

    const SerialWorkspaceFamilyPlan plan =
        DeviceWorkspaceManager::planSerialFamily({prefill});
    ASSERT_TRUE(plan.valid()) << plan.error;
    ASSERT_EQ(plan.total_bytes, kGate + kMiddle)
        << "Middle coexists with the gate during Down: 452,984,832 B, not the gate alone";

    const auto *act = plan.find("dsv4_prefill_routed_activation_bf16");
    const auto *mid = plan.find("dsv4_prefill_routed_middle_bf16");
    const auto *gate_plan = plan.find("moe_prefill_gate");
    ASSERT_NE(act, nullptr);
    ASSERT_NE(mid, nullptr);
    ASSERT_NE(gate_plan, nullptr);
    EXPECT_TRUE(act->offset + kActivation <= mid->offset ||
                mid->offset + kMiddle <= act->offset)
        << "Simultaneous members must not overlap inside the region";
    EXPECT_TRUE(mid->offset + kMiddle <= gate_plan->offset ||
                gate_plan->offset + kGate <= mid->offset)
        << "Middle and the gate (compact-Down) are live together during Down";
}

/** @test An alias chain is not permission for its endpoints to share bytes. */
TEST_F(Test__DeviceWorkspaceManager, AliasChainQuoteKeepsUnrelatedEndpointsSeparate)
{
    WorkspaceRequirements requirement;
    requirement.buffers = {{"a", 256, 256, true}, {"b", 256, 256, true}, {"c", 256, 256, true}};
    requirement.buffers[0].alias_with = {"b"};
    requirement.buffers[1].alias_with = {"c"};
    const auto plan = DeviceWorkspaceManager::planSerialFamily({requirement});
    ASSERT_TRUE(plan.valid()) << plan.error;
    EXPECT_EQ(plan.total_bytes, 512u);
    EXPECT_EQ(requirement.named_bytes_with_alignment(), plan.total_bytes);
    EXPECT_NE(plan.find("a")->offset, plan.find("c")->offset);
}

/** @test An odd coexistence cycle needs more contiguous storage than its largest clique. */
TEST_F(Test__DeviceWorkspaceManager, OddCoexistenceCycleQuoteMatchesLayout)
{
    const std::vector<std::string> names{"a", "b", "c", "d", "e"};
    WorkspaceRequirements requirement;
    for (size_t i = 0; i < names.size(); ++i)
    {
        WorkspaceDescriptor member{names[i], 256, 256, true};
        member.alias_with = names;
        member.simultaneous_with = {names[(i + 1) % names.size()], names[(i + 4) % names.size()]};
        requirement.buffers.push_back(std::move(member));
    }
    const auto plan = DeviceWorkspaceManager::planSerialFamily({requirement});
    ASSERT_TRUE(plan.valid()) << plan.error;
    EXPECT_EQ(plan.total_bytes, 768u);
    EXPECT_EQ(requirement.named_bytes_with_alignment(), plan.total_bytes);
}

/** @test Same nominal scratch shape, relocated by coexistence, changes the stage identity. */
TEST_F(Test__DeviceWorkspaceManager, DeepSeekV4ScratchPlacementChangesCaptureIdentity)
{
    WorkspaceRequirements serial;
    serial.buffers.push_back({"moe_prefill_gate", 512, 256, true});
    serial.buffers.push_back(dsv4Plane("dsv4_prefill_output_split_bf16", 256));
    auto concurrent = serial;
    concurrent.buffers[0].simultaneous_with = {concurrent.buffers[1].name};
    concurrent.buffers[1].simultaneous_with = {concurrent.buffers[0].name};
    const auto original = DeviceWorkspaceManager::planSerialFamily({serial});
    const auto relocated = DeviceWorkspaceManager::planSerialFamily({concurrent});
    ASSERT_TRUE(original.valid()) << original.error;
    ASSERT_TRUE(relocated.valid()) << relocated.error;
    const auto &name = serial.buffers[1].name;
    const auto *old_slot = original.find(name);
    const auto *new_slot = relocated.find(name);
    ASSERT_NE(old_slot, nullptr);
    ASSERT_NE(new_slot, nullptr);
    ASSERT_EQ(old_slot->descriptor.size_bytes, new_slot->descriptor.size_bytes);
    ASSERT_NE(old_slot->offset, new_slot->offset);
    alignas(256) std::byte slab[768]{};
    using llaminar2::deepseek4::mixPrefillScratchAddress;
    EXPECT_NE(mixPrefillScratchAddress(42, slab + old_slot->offset),
              mixPrefillScratchAddress(42, slab + new_slot->offset));
}

/**
 * @brief Unsymmetric simultaneity fails the family plan; a partial alias set is legal.
 */
TEST_F(
    Test__DeviceWorkspaceManager,
    AsymmetricSimultaneityFailsTheFamilyPlan)
{
    WorkspaceRequirements prefill;
    prefill.buffers.push_back({"moe_prefill_gate", 4096, 256, true});
    auto a = dsv4Plane("plane_a", 1024);
    a.simultaneous_with.push_back("plane_b");
    prefill.buffers.push_back(a);
    prefill.buffers.push_back(dsv4Plane("plane_b", 512));

    const SerialWorkspaceFamilyPlan plan =
        DeviceWorkspaceManager::planSerialFamily({prefill});
    ASSERT_FALSE(plan.valid());
    EXPECT_NE(plan.error.find("symmetric"), std::string::npos) << plan.error;

    // A family that selects part of the region (e.g. another architecture)
    // keeps the declared member; missing alias targets are no-op edges.
    WorkspaceRequirements partial;
    partial.buffers.push_back({"moe_prefill_gate", 4096, 256, true});
    partial.buffers.push_back(dsv4Plane("dsv4_prefill_post_rounded_bf16", 512));
    const SerialWorkspaceFamilyPlan partial_plan =
        DeviceWorkspaceManager::planSerialFamily({partial});
    ASSERT_TRUE(partial_plan.valid()) << partial_plan.error;
    EXPECT_EQ(partial_plan.total_bytes, 4096u)
        << "The selected plane overlays the present gate anchor";
}
