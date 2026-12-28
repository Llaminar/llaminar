/**
 * @file Test__HostedServingTicketPoller.cpp
 * @brief Contract tests for non-blocking hosted ticket polling in GPU serving windows.
 */
#include "execution/serving/HostedServingTicketPoller.h"

#include <gtest/gtest.h>

#include <string>

namespace
{
using namespace llaminar2;

TEST(Test__HostedServingTicketPoller, EmptyPollerIsHealthyNoOp)
{
    HostedServingTicketPoller poller;
    EXPECT_TRUE(poller.empty());
    std::string error;
    EXPECT_TRUE(poller.poll(error));
    EXPECT_TRUE(error.empty());
    EXPECT_EQ(poller.servicedCount(), 0u);
}

TEST(Test__HostedServingTicketPoller, RejectsNullTicketOrService)
{
    HostedServingTicketPoller poller;
    EXPECT_THROW(poller.add(nullptr, [](std::string &) { return true; }), std::invalid_argument);
    MoEOverlayDispatchTicketStorage ticket;
    EXPECT_THROW(poller.add(&ticket, {}), std::invalid_argument);
}

TEST(Test__HostedServingTicketPoller, UnboundTicketReportsErrorAndAbortsPoll)
{
    HostedServingTicketPoller poller;
    MoEOverlayDispatchTicketStorage unbound;
    bool called = false;
    poller.add(&unbound, [&](std::string &) {
        called = true;
        return true;
    });
    std::string error;
    EXPECT_FALSE(poller.poll(error));
    EXPECT_FALSE(error.empty());
    EXPECT_FALSE(called);
    EXPECT_EQ(poller.servicedCount(), 0u);
}

TEST(Test__HostedServingTicketPoller, CpuTicketDispatchesAndPropagatesServiceFailure)
{
    HostedServingTicketPoller poller;
    MoEOverlayDispatchTicketStorage ticket;
    ticket.bindFixedCapacity(
        /*layer_idx=*/0,
        /*bucket_rows=*/1,
        /*top_k=*/6,
        /*d_model=*/64,
        DeviceId::cpu(),
        /*workspace_generation=*/1);
    ASSERT_TRUE(ticket.isBound());
    int calls = 0;
    poller.add(&ticket, [&](std::string &err) {
        if (++calls == 2)
        {
            err = "simulated cpu expert failure";
            return false;
        }
        return true;
    });

    std::string error;
    EXPECT_TRUE(poller.poll(error));
    EXPECT_EQ(poller.servicedCount(), 1u);
    EXPECT_TRUE(error.empty());

    EXPECT_FALSE(poller.poll(error));
    EXPECT_EQ(error, "simulated cpu expert failure");
    EXPECT_EQ(poller.servicedCount(), 1u);
}

} // namespace
