/**
 * @file Test__CPUServingMTPState.cpp
 * @brief Pending main hidden rows of pooled serving MTP seats: exact PMA claim and seat lifecycle.
 *
 * The bank claims exactly its priced `RecurrentCheckpointState` bytes before
 * allocating and returns them when destroyed; a seat holds at most the
 * verifier rows, keeps a prefix on settlement, and a retired seat never
 * hands its rows to the next request. Device-free.
 */
#include "execution/serving/CPUServingMTPState.h"

#include <gtest/gtest.h>

#include <memory>
#include <vector>

namespace llaminar2
{
namespace
{
constexpr CPUServingMTPGeometry kGeometry{.seats = 3, .verifier_rows = 4, .residual_width = 8};

std::shared_ptr<PhysicalMemoryAuthority> makeAuthority(std::size_t bytes)
{
    PhysicalMemoryBOMBuilder cpu({.world_rank = 0, .device = DeviceId::cpu(),
                                  .total_bytes = bytes, .admission_available_bytes = bytes});
    cpu.add(PhysicalMemoryOwner::RecurrentCheckpointState, bytes);
    PhysicalMemoryPlanBuilder builder;
    auto plan = builder.add(cpu.build()).build();
    auto admission = std::make_shared<const PhysicalMemoryPlanAdmissionCertificate>(std::move(plan));
    return std::make_shared<PhysicalMemoryAuthority>(admission, 0);
}

std::size_t claimed(const PhysicalMemoryAuthority &authority)
{
    return authority.claimedBytes(DeviceId::cpu(), PhysicalMemoryOwner::RecurrentCheckpointState,
                                  PhysicalMemoryMaterializationKind::NewAllocation);
}

std::vector<float> rows(int count, float base)
{
    std::vector<float> result(static_cast<std::size_t>(count) * kGeometry.residual_width);
    for (std::size_t i = 0; i < result.size(); ++i) result[i] = base + static_cast<float>(i);
    return result;
}
} // namespace

/** @test The claim is exactly the priced line and is returned with the bank. */
TEST(CPUServingMTPState, ClaimsExactlyItsPricedLine)
{
    const auto bytes = kGeometry.physicalBytes();
    EXPECT_EQ(bytes, 3u * 4u * 8u * sizeof(float));
    auto authority = makeAuthority(bytes);
    {
        CPUServingMTPState state(kGeometry, DeviceId::cpu(), *authority);
        EXPECT_EQ(claimed(*authority), bytes);
    }
    EXPECT_EQ(claimed(*authority), 0u);
    auto small = makeAuthority(bytes - 1);
    EXPECT_ANY_THROW((CPUServingMTPState(kGeometry, DeviceId::cpu(), *small)));
}

/** @test Pending rows are per seat, bounded, trimmed on settlement and dropped at retirement. */
TEST(CPUServingMTPState, SeatLifecycle)
{
    auto authority = makeAuthority(kGeometry.physicalBytes());
    CPUServingMTPState state(kGeometry, DeviceId::cpu(), *authority);
    EXPECT_EQ(state.pendingRows(0), 0);
    const auto verifier = rows(4, 100.0f);
    state.setPending(1, verifier);
    EXPECT_EQ(state.pendingRows(1), 4);
    EXPECT_EQ(state.pendingRows(0), 0) << "seats never share rows";
    state.keepPending(1, 2);
    ASSERT_EQ(state.pending(1).size(), 2u * 8u);
    EXPECT_EQ(state.pending(1)[9], verifier[9]);
    // Settlement keeps the last accepted row, read from the same storage.
    const auto last = state.pending(1).subspan(8, 8);
    state.setPending(1, last);
    ASSERT_EQ(state.pendingRows(1), 1);
    EXPECT_EQ(state.pending(1)[0], verifier[8]);
    EXPECT_THROW(state.keepPending(1, 2), std::invalid_argument);
    EXPECT_THROW(state.setPending(0, rows(5, 0.0f)), std::invalid_argument);
    EXPECT_THROW(state.setPending(0, std::vector<float>(7, 0.0f)), std::invalid_argument);
    EXPECT_THROW(state.setPending(3, rows(1, 0.0f)), std::invalid_argument);
    state.resetSeat(1);
    EXPECT_EQ(state.pendingRows(1), 0);
    EXPECT_TRUE(state.pending(1).empty());
}
} // namespace llaminar2
