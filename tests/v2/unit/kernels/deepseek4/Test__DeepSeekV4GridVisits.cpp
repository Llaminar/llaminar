/** @file Test__DeepSeekV4GridVisits.cpp
 * @brief Replay the production visit state machine and controller lifetime without a GPU.
 * Real work-kernel observations are checked by the CUDA pre-sum and post replay suites.
 */
#include "kernels/common/SamplingMath.h"
#include "kernels/deepseek4/DeepSeekV4GridVisits.h"
#include <gtest/gtest.h>
#include <array>

namespace llaminar2::deepseek4
{
namespace
{
    using namespace sampling_math;
    using Row = std::array<int, kDeviceGenerationControlCount>;
    constexpr auto prefill = GridPhase::Prefill, decode = GridPhase::Decode;

    /** @brief One chunk or one M1 transaction over an odd number of local layers. */
    void sweep(Row &row, GridPhase phase, int live)
    {
        for (int layer = 0; layer < 3; ++layer)
        {
            GridVisit v{row.data() + GridVisit::offset(phase), layer, 3};
            v.observe<GridRegion::PreSum>(live, 40 + layer);
            v.observe<GridRegion::Post>(live, 3 + layer);
        }
    }
}

TEST(DeepSeekV4GridVisits, AdmissionKeepsPartialPrefillAndContinuationDoesNotDoubleCount)
{
    Row row{};
    row[GridVisit::begin - 1] = 123;
    row[GridVisit::end] = 456;
    sweep(row, prefill, 4096);
    sweep(row, prefill, 1);
    EXPECT_EQ(row[GridVisit::begin - 1], 123);
    EXPECT_EQ(row[GridVisit::end], 456);
    DeviceGenerationInitialization initial;
    initial.forward_failure_policy = DeviceGenerationForwardFailurePolicy::PreserveUntilRequestReset;
    const auto admit = [&](const auto &init) {
        return initialize_device_generation_control(4, 4, DeviceGenerationPolicy::ordinary(), row.data(),
            DeviceGenerationLeadingRowDisposition::PendingResponse, init);
    };
    ASSERT_TRUE(admit(initial));
    GridTotals out{};
    ASSERT_TRUE(GridVisit::read(row.data(), prefill, 3, out));
    EXPECT_EQ(out.forwards, 2);
    EXPECT_EQ(out.rows, 4097);
    EXPECT_EQ(out.pre, 6u);
    EXPECT_EQ(out.post, 6u);
    EXPECT_EQ(out.preBlocks, 246u);
    EXPECT_EQ(out.postBlocks, 24u);
    ASSERT_TRUE(GridVisit::read(row.data(), decode, 3, out));
    EXPECT_EQ(out.rows, 0);
    for (int i = 0; i < 3; ++i) sweep(row, decode, 1);
    ASSERT_TRUE(GridVisit::read(row.data(), decode, 3, out));
    EXPECT_EQ(out.rows, 3);
    EXPECT_EQ(out.pre, 9u);
    EXPECT_EQ(out.post, 9u);
    row[kDeviceGenerationControlRequestComplete] = 1;
    row[kDeviceGenerationControlRemainingTokenCount] = 0;
    row[kDeviceGenerationControlTransactionCount] = 4;
    row[kDeviceGenerationControlTransactionCommitBudget] = 0;
    DeviceGenerationDispatchTicket ticket{};
    ASSERT_TRUE(initialize_device_generation_dispatch_ticket(17, 41, &ticket));
    DeviceGenerationInitialization next{DeviceGenerationAdmissionKind::ContinueResponse, 17, 41, &ticket};
    next.forward_failure_policy = initial.forward_failure_policy;
    ASSERT_TRUE(admit(next));
    for (auto phase : {prefill, decode})
    {
        ASSERT_TRUE(GridVisit::read(row.data(), phase, 3, out));
        EXPECT_EQ(out.rows, 0);
        EXPECT_EQ(out.preBlocks, 0u);
        EXPECT_EQ(out.postBlocks, 0u);
    }
}

TEST(DeepSeekV4GridVisits, RejectsPartialDuplicatedReorderedAndNonliveGrids)
{
    GridTotals out{};
    for (int fault = 0; fault < 8; ++fault)
    {
        SCOPED_TRACE(fault);
        Row row{};
        GridVisit v{row.data() + GridVisit::begin, 0, 3};
        v.observe<GridRegion::PreSum>(7, 4);
        EXPECT_FALSE(GridVisit::read(row.data(), prefill, 3, out));
        switch (fault)
        {
        case 0: v.observe<GridRegion::PreSum>(7, 4); break;
        case 1: v.layer = 1; v.observe<GridRegion::Post>(7, 4); break;
        case 2: v.layers = 2; v.observe<GridRegion::Post>(7, 4); break;
        case 3: v.observe<GridRegion::Post>(1, 4); break;
        case 4: v.observe<GridRegion::Post>(7, 0); break;
        case 5: v.observe<GridRegion::Post>(0, 4); break;
        case 6: v.observe<GridRegion::Post>(7, 4); v.observe<GridRegion::Post>(7, 4); break;
        case 7: v.observe<GridRegion::Post>(7, 4); v.layer = 2; v.observe<GridRegion::PreSum>(7, 4); break;
        }
        EXPECT_NE(v.words[GridVisit::Fault], 0);
        sweep(row, prefill, 7);
        EXPECT_FALSE(GridVisit::read(row.data(), prefill, 3, out));
        row.fill(0);
        sweep(row, prefill, 7);
        ASSERT_TRUE(GridVisit::read(row.data(), prefill, 3, out));
        EXPECT_FALSE(GridVisit::read(row.data(), prefill, 2, out));
        ++v.words[GridVisit::Post];
        EXPECT_FALSE(GridVisit::read(row.data(), prefill, 3, out));
    }
}

TEST(DeepSeekV4GridVisits, OnlyTheDeclaredLastPostRunsOnTheTerminalRow)
{
    // The chunk's rows are counted, not the one row behind the last attention.
    const auto run = [](Row &row, int declared, int postRows) {
        for (int layer = 0; layer < 3; ++layer)
        {
            GridVisit v{row.data() + GridVisit::offset(prefill), layer, 3, layer == declared};
            v.observe<GridRegion::PreSum>(4096, 40);
            v.observe<GridRegion::Post>(layer == 2 ? postRows : 4096, 3);
        }
    };
    GridTotals out{};
    Row row{};
    run(row, 2, 1);
    run(row, 2, 1);
    ASSERT_TRUE(GridVisit::read(row.data(), prefill, 3, out));
    EXPECT_EQ(out.forwards, 2);
    EXPECT_EQ(out.rows, 8192);
    EXPECT_EQ(out.pre, 6u);
    EXPECT_EQ(out.post, 6u);
    for (const auto &[declared, postRows] : {std::pair{-1, 1}, std::pair{2, 4096}, std::pair{2, 2}, std::pair{1, 4096}})
    {
        SCOPED_TRACE(::testing::Message() << "declared=" << declared << " rows=" << postRows);
        row.fill(0);
        run(row, declared, postRows);
        EXPECT_FALSE(GridVisit::read(row.data(), prefill, 3, out));
    }
}

TEST(DeepSeekV4GridVisits, UnalignedBlockCarryDecodeWidthAndOverflow)
{
    GridTotals out{};
    Row row{};
    GridVisit v{row.data() + GridVisit::offset(decode), 0, 1};
    v.words[GridVisit::PostBlocks] = -1;
    v.observe<GridRegion::PreSum>(1, 22);
    v.observe<GridRegion::Post>(1, 2);
    ASSERT_TRUE(GridVisit::read(row.data(), decode, 1, out));
    EXPECT_EQ(out.postBlocks, (1ull << 32) + 1);
    v.words[GridVisit::PostBlocks] = v.words[GridVisit::PostBlocksHigh] = -1;
    v.observe<GridRegion::PreSum>(1, 22);
    v.observe<GridRegion::Post>(1, 2);
    EXPECT_FALSE(GridVisit::read(row.data(), decode, 1, out));
    row.fill(0);
    sweep(row, decode, 2);
    EXPECT_FALSE(GridVisit::read(row.data(), decode, 3, out));
    row.fill(0);
    sweep(row, prefill, INT_MAX);
    sweep(row, prefill, 1);
    EXPECT_FALSE(GridVisit::read(row.data(), prefill, 3, out));
}
}
