/**
 * @file Test__PagedKVFeasibilityRules.cpp
 * @brief The rules that the native page pool proof runs inside a captured graph, on the host.
 */
#include "../../../integration/backends/PagedKVTicket.h"
#include "../../../integration/backends/PagedKVTraffic.h"

#include <cstring>

using namespace llaminar2::test::paged_kv;

/** @test Long random traffic: no frame is lost, shared or reused under a reader, and every case occurs. */
TEST(PagedKVFeasibilityRules, FramesHaveOneOwnerUnderRandomTraffic)
{
    int held = 0, waited = 0, empty = 0, deferred = 0, widest = 0;
    for (unsigned seed = 1; seed <= 200; ++seed)
    {
        SCOPED_TRACE(seed);
        State state;
        startPool(state, seed);
        Traffic traffic(seed);
        for (int step = 0; step < 200; ++step)
        {
            const State before = state;
            apply(state, traffic.next(before));
            plan(state);
            commit(state);
            ASSERT_NO_FATAL_FAILURE(traffic.check(before, state)) << "step " << step;
        }
        held += traffic.held; waited += traffic.waited; empty += traffic.empty; deferred += traffic.deferred;
        widest = std::max(widest, traffic.widest);
    }
    EXPECT_GT(held, 100);
    EXPECT_GT(waited, 100);
    EXPECT_GT(empty, 100);
    EXPECT_GT(deferred, 100);
    EXPECT_GT(widest, kRowTasks / 2);
}

/** @test Late and foreign names change nothing. */
TEST(PagedKVFeasibilityRules, StaleCommandsAreRefused)
{
    State state;
    startPool(state, 0);
    apply(state, {2, {{Kind::Admit, 0, 0, 0}, {Kind::Append, 0, 5, 0}}});
    plan(state);
    commit(state);
    const int frame = state.records[0].pages[0];
    const auto generation = state.generation[frame];
    apply(state, {2, {{Kind::ReaderBegin, 0, 0, 0}, {Kind::Finish, 0, 0, 0}}});
    EXPECT_EQ(state.free_count, kFrames - 1) << "the reader keeps its frame";
    apply(state, {1, {{Kind::ReaderEnd, -1, frame, generation}}});
    EXPECT_EQ(state.free_count, kFrames);
    EXPECT_EQ(state.refused, 0u);
    apply(state, {5, {{Kind::ReaderEnd, -1, frame, generation}, {Kind::Finish, 0, 0, 0}, {Kind::StorageDone, -1, 0, 9},
                         {Kind::Append, 0, 1, 0}, {Kind::Admit, kRecords, 0, 0}}});
    EXPECT_EQ(state.refused, 5u);
    EXPECT_EQ(state.free_count, kFrames);
}

/** @test A request that does not fit keeps younger ones from taking the frames it waits for. */
TEST(PagedKVFeasibilityRules, YoungerRequestsDoNotOvertake)
{
    State state;
    startPool(state, 0);
    state.free_count = 1;
    apply(state, {4, {{Kind::Admit, 3, 0, 0}, {Kind::Admit, 1, 0, 0}, {Kind::Append, 3, 7, 0}, {Kind::Append, 1, 1, 0}}});
    plan(state);
    EXPECT_EQ(state.held, 1);
    EXPECT_EQ(state.row_count, 0);
    EXPECT_EQ(state.free_count, 1);
}

/** @test Every step has a retained graph, and only that graph runs, once. */
TEST(PagedKVFeasibilityRules, TicketsNameOneRetainedGraphOnce)
{
    const auto shapes = catalogue();
    EXPECT_EQ(shapes.size(), 328u);
    std::set<Shape> used;
    for (unsigned seed = 1; seed <= 50; ++seed)
    {
        SCOPED_TRACE(seed);
        State state;
        startPool(state, seed);
        Traffic traffic(seed);
        Gate gate{.generation = seed, .step = 0, .open = 0, .accepted = 0, .refused = 0};
        for (std::uint32_t step = 1; step <= 200; ++step)
        {
            Ticket ticket{}, second{};
            const Ingress commands = traffic.next(state);
            ASSERT_TRUE(choose(state, commands, gate, ticket));
            ASSERT_EQ(ticket.generation, seed);
            ASSERT_EQ(ticket.step, step);
            ASSERT_TRUE(std::binary_search(shapes.begin(), shapes.end(), ticket.shape));
            used.insert(ticket.shape);
            const State planned = state;
            ASSERT_FALSE(choose(state, commands, gate, second)) << "a planned step has to run first";
            ASSERT_EQ(second.magic, 0u);
            enter(state, gate, {ticket.shape.appends, ticket.shape.rows + 1});
            ASSERT_FALSE(gate.accepted);
            ASSERT_EQ(std::memcmp(&planned, &state, sizeof(state)), 0);
            enter(state, gate, ticket.shape);
            ASSERT_TRUE(gate.accepted);
            commit(state);
            enter(state, gate, ticket.shape);
            ASSERT_FALSE(gate.accepted) << "the same graph again";
            ASSERT_EQ(gate.refused, step * 3);
        }
    }
    EXPECT_GT(used.size(), shapes.size() / 3);
}
