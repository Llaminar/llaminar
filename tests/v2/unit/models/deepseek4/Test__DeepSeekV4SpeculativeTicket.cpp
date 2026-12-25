/**
 * @file Test__DeepSeekV4SpeculativeTicket.cpp
 * @brief Replay the ticket stream of a speculative window with a CPU expert service.
 */
#include "models/deepseek4/DeepSeekV4SpeculativeTicket.h"

#include <gtest/gtest.h>

#include <vector>

namespace llaminar2::deepseek4
{
namespace
{
using Ticket = SpeculativeTicket;
constexpr int kRetained = 4;
} // namespace

/** @test Every width and every accepted prefix advances; a window resumes from the previous totals. */
TEST(DeepSeekV4SpeculativeTicket, AllWidthsAndPrefixesAdvance)
{
    int transactions = 0, committed = 0;
    for (int width = 1; width <= kRetained; ++width)
        for (int rows = 1; rows <= width; ++rows)
        {
            SpeculativeTicketCursor cursor(kRetained, transactions, committed);
            EXPECT_EQ(cursor.accept({true, false, transactions, committed, width}), width);
            EXPECT_EQ(cursor.accept({true, false, transactions + 1, committed + rows, 1}), 1);
            EXPECT_EQ(cursor.accept({true, true, transactions + 2, committed + rows + 1, 0}), 0);
            EXPECT_TRUE(cursor.ended());
            EXPECT_EQ(cursor.windowTransactions(), 2);
            EXPECT_EQ(cursor.windowRows(), rows + 1);
            transactions = cursor.transactions();
            committed = cursor.committedRows();
        }
    EXPECT_EQ(transactions, 2 * 10);
}

/** @test No corrupt first ticket selects a forward. */
TEST(DeepSeekV4SpeculativeTicket, FirstTicketMustSelectAForward)
{
    for (const Ticket bad : {Ticket{false, false, 3, 9, 2}, {true, true, 3, 9, 0}, {true, false, 3, 9, 0},
             {true, false, 3, 9, kRetained + 1}, {true, false, 4, 9, 2}, {true, false, 3, 10, 2}, {true, true, 3, 9, 2}})
        EXPECT_THROW((void)SpeculativeTicketCursor(kRetained, 3, 9).accept(bad), std::runtime_error);
}

/** @test A repeated, skipped, over-committed or late ticket is fatal, not a reason to launch again. */
TEST(DeepSeekV4SpeculativeTicket, LaterTicketsMustMatchTheLaunchedForward)
{
    for (const Ticket bad : {Ticket{true, false, 0, 0, 3}, {true, false, 2, 2, 3}, {true, false, 1, 0, 3},
             {true, false, 1, 4, 3}, {true, true, 1, 2, 3}, {false, true, 1, 2, 0}, {true, false, 1, 2, 0}})
    {
        SpeculativeTicketCursor cursor(kRetained, 0, 0);
        ASSERT_EQ(cursor.accept({true, false, 0, 0, 3}), 3);
        EXPECT_THROW((void)cursor.accept(bad), std::runtime_error);
    }
    SpeculativeTicketCursor ended(kRetained, 0, 0);
    ASSERT_EQ(ended.accept({true, false, 0, 0, 1}), 1);
    ASSERT_EQ(ended.accept({true, true, 1, 1, 0}), 0);
    EXPECT_THROW((void)ended.accept({true, true, 1, 1, 0}), std::runtime_error);
    EXPECT_THROW(SpeculativeTicketCursor(0, 0, 0), std::runtime_error);
}
} // namespace llaminar2::deepseek4
