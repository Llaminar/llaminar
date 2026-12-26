/**
 * @file PagedKVTicket.h
 * @brief How a step runs where a graph cannot change its own launches (HIP).
 *
 * The device plans the step and publishes a ticket. It names one retained
 * graph by its numbers of blocks, and nothing else about the pool. The host
 * submits that graph. The gate on the device lets it work once: another graph,
 * or the same one again, changes nothing.
 */
#pragma once
#include "PagedKVFeasibility.h"

#include <set>
#include <vector>

namespace llaminar2::test::paged_kv
{
struct Shape
{
    std::int32_t appends, rows; ///< Blocks of the two kernels.
    bool operator==(const Shape &other) const { return appends == other.appends && rows == other.rows; }
    bool operator<(const Shape &other) const { return appends != other.appends ? appends < other.appends : rows < other.rows; }
};
struct Ticket
{
    static constexpr std::uint32_t kMagic = 0x504B5654u;
    std::uint32_t magic, generation, step;
    Shape shape;
};
struct Gate
{
    std::uint32_t generation, step;
    std::uint32_t open;     ///< A step is planned and has not run.
    std::uint32_t accepted; ///< The graph that runs now may work.
    std::uint32_t refused;
};

/** @brief Plan the next step. @return Whether @p ticket names it; a planned step has to run first. */
PAGED_KV_RULE bool choose(State &s, const Ingress &in, Gate &gate, Ticket &ticket)
{
    if (gate.open) { ++gate.refused; return false; }
    apply(s, in);
    plan(s);
    gate.open = 1;
    ++gate.step;
    ticket.magic = Ticket::kMagic;
    ticket.generation = gate.generation;
    ticket.step = gate.step;
    ticket.shape.appends = s.append_count;
    ticket.shape.rows = s.row_count;
    return true;
}

/** @brief First work of every retained graph: does it have the shape of the planned step? */
PAGED_KV_RULE void enter(const State &s, Gate &gate, Shape shape)
{
    gate.accepted = gate.open && shape.appends == s.append_count && shape.rows == s.row_count;
    if (gate.accepted) gate.open = 0;
    else ++gate.refused;
}

/** @return Every shape a step can have; one graph is retained for each. */
inline std::vector<Shape> catalogue()
{
    std::set<Shape> one{{0, 0}}, all{{0, 0}};
    for (int first = 0; first < kPageRows; ++first)
        for (int rows = 1; rows <= kMaxAppend; ++rows) one.insert({(first + rows + kPageRows - 1) / kPageRows, rows});
    for (int record = 0; record < kRecords; ++record)
    {
        std::set<Shape> more;
        for (const auto &a : all)
            for (const auto &b : one) more.insert({a.appends + b.appends, a.rows + b.rows});
        all = std::move(more);
    }
    return {all.begin(), all.end()};
}
} // namespace llaminar2::test::paged_kv
