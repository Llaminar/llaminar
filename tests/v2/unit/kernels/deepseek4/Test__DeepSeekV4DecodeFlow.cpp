/** @file Test__DeepSeekV4DecodeFlow.cpp
 * @brief Device-free proofs of the block schedules and the persistent memory of the decode dataflow kernels.
 *
 * A block without a job, or a job without a block, would leave an event incomplete, and the kernel would wait until it traps. These tests
 * check the division of the grid for every size, not only for the cards of the development host.
 */
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include <algorithm>
#include <gtest/gtest.h>
#include <utility>
#include <vector>

namespace llaminar2::deepseek4::decode_flow
{
/** @test Every block gets exactly one number, whatever the number of SMs, and block zero keeps its own. */
TEST(DeepSeekV4DecodeFlow, LogicalOrderIsAPermutationForEveryGrid)
{
    for (unsigned grid = 1; grid <= 3u * 200u; ++grid)
    {
        std::vector<unsigned> seen(grid);
        for (unsigned b = 0; b < grid; ++b)
        {
            const unsigned l = logicalBlock(b, grid);
            ASSERT_LT(l, grid) << "grid " << grid << " block " << b;
            ++seen[l];
        }
        ASSERT_TRUE(std::all_of(seen.begin(), seen.end(), [](unsigned n) { return n == 1u; })) << "grid " << grid;
        EXPECT_EQ(logicalBlock(0u, grid), 0u);
    }
}

/** @test On a full grid, blocks with neighbouring numbers run on different SMs: the hardware fills eight SMs first. */
TEST(DeepSeekV4DecodeFlow, NeighboursInLogicalOrderRunOnDifferentSMs)
{
    for (const unsigned sms : {114u, 128u, 132u, 148u})
    {
        const unsigned grid = sms * kResidents;
        std::vector<unsigned> sm(grid);
        for (unsigned b = 0; b < grid; ++b)
            sm[logicalBlock(b, grid)] = b < 8u * kResidents ? b % 8u : 8u + (b - 8u * kResidents) % (sms - 8u);
        for (unsigned first = 0; first + sms <= grid; first += sms)
        {
            std::vector<unsigned> row(sm.begin() + first, sm.begin() + first + sms);
            std::sort(row.begin(), row.end());
            EXPECT_EQ(std::unique(row.begin(), row.end()), row.end()) << sms << " SMs, blocks from " << first;
        }
    }
}

/** @test The ranges of the pre-attention flow cover the grid once, and admission is monotonic in the grid. */
TEST(DeepSeekV4DecodeFlow, PreAttentionRangesCoverTheGrid)
{
    using Schedule = PreAttentionSchedule;
    for (const unsigned indexHeads : {0u, 64u})
    {
        bool admitted = false;
        for (unsigned grid = 0; grid <= 512u; ++grid)
        {
            const auto s = Schedule::of(grid, indexHeads, 1024u);
            const bool now = s.admits(32u);
            EXPECT_TRUE(now || !admitted) << "a larger grid was refused: " << grid;
            admitted = now;
            if (!now) continue;
            EXPECT_GE(grid, Schedule::kMinimumGrid);
            EXPECT_EQ(s.early + s.row + s.query + 1u, grid);
            EXPECT_EQ(s.attention + Schedule::kOutputBlocks, grid);
            EXPECT_GE(s.early, kResidualWorkers);
            EXPECT_GE(s.early, indexHeads + 1u);
            EXPECT_GE(s.row * Schedule::kRowColumns, 1024u) << "query A must be held completely";
            EXPECT_LT(64u, s.keyBlocks()) << "two merge blocks per head, and one key block that has nothing to merge";
            EXPECT_GE(s.attention, s.early) << "an early block must not own output columns: it would load them too late";
        }
        EXPECT_TRUE(admitted);
        EXPECT_FALSE(Schedule::of(3u * 114u, indexHeads, 1024u).admits(32u)) << "114 SMs use the general program";
        EXPECT_TRUE(Schedule::of(3u * 132u, indexHeads, 1024u).admits(32u));
    }
}

/** @test Neighbouring shares cover every column once, whatever the numbers, and differ by one column at most. */
TEST(DeepSeekV4DecodeFlow, OwnersShareColumnsEvenly)
{
    for (const auto &[owners, columns] : {std::pair{256u, 1024u}, {256u, 64u}, {792u, 4096u}, {2128u, 16384u}, {1616u, 8192u}, {1616u, 16384u}, {7u, 3u}})
    {
        unsigned next = 0, least = ~0u, most = 0;
        for (unsigned owner = 0; owner < owners; ++owner)
        {
            const ColumnRange own = ownColumns(owner, owners, columns);
            ASSERT_EQ(own.first, next);
            next += own.count;
            least = std::min(least, own.count);
            most = std::max(most, own.count);
        }
        EXPECT_EQ(next, columns);
        EXPECT_LE(most - least, 1u);
    }
}

/** Matrices of the normalized row in the order of the flow. Exact ones take one unit of 4 KB per column, the others two. */
struct RowList
{
    struct Entry { unsigned columns; bool exact; unsigned group; };
    std::vector<Entry> entries;
    unsigned count() const { return unsigned(entries.size()); }
    unsigned columns(unsigned m) const { return entries[m].columns; }
    bool isExact(unsigned m) const { return entries[m].exact; }
    unsigned group(unsigned m) const { return entries[m].group; }
};

/** @test The lists of all teams name every column and every unit of its weights exactly once, in order, and fit the shared memory of a block. */
TEST(DeepSeekV4DecodeFlow, TeamsProjectEveryColumnOnce)
{
    const RowList window{{{1024, true, 0}, {512, true, 2}}};
    const RowList exhaustive{{{1024, true, 0}, {512, true, 2}, {512, false, 3}, {512, false, 3}}};
    const RowList selected{{{1024, true, 0}, {256, false, 1}, {256, false, 1}, {64, false, 1}, {512, true, 2}, {1024, false, 3}, {1024, false, 3}}};
    const RowList output{{{4096, true, 0}}};
    for (const auto &[list, owners] : {std::pair{&window, 256u}, {&exhaustive, 256u}, {&selected, 256u}, {&output, 2u * 396u}, {&output, 2u * 387u}})
    {
        std::vector<std::vector<unsigned>> columns(list->count()), units(list->count());
        for (unsigned m = 0; m < list->count(); ++m)
        {
            columns[m].resize(list->columns(m));
            units[m].resize(std::size_t(list->columns(m)) * 2u);
        }
        for (unsigned owner = 0; owner < owners; ++owner)
        {
            unsigned column = 0, unit = 0;
            for (unsigned at = 0; at < 128u; ++at)
            {
                const TeamEntry e = TeamEntry::of(*list, owner, owners, at);
                ASSERT_TRUE(e.fits);
                if (e.column != TeamEntry::kNone)
                {
                    ASSERT_EQ(at, column++) << "a gap in the list";
                    const unsigned m = e.column & 15u, first = e.column >> 4 & 31u;
                    ++columns[m][e.column >> 16];
                    // The units of a column follow each other and name the same column.
                    for (unsigned h = 0; h < (list->isExact(m) ? 1u : 2u); ++h)
                        ASSERT_EQ(TeamEntry::of(*list, owner, owners, first + h).unit, m | h << 4 | (e.column >> 16) << 8);
                }
                if (e.unit != TeamEntry::kNone)
                {
                    ASSERT_EQ(at, unit++) << "a gap in the units";
                    ++units[e.unit & 15u][(e.unit >> 8) * 2u + (e.unit >> 4 & 1u)];
                }
            }
            // A group ends behind its last column. Empty groups end where the one before them does.
            unsigned end = 0;
            for (unsigned g = 0; g < TeamEntry::kGroups; ++g)
            {
                for (unsigned m = 0; m < list->count(); ++m)
                    if (list->group(m) == g) end += ownColumns(owner, owners, list->columns(m)).count;
                ASSERT_EQ(TeamEntry::of(*list, owner, owners, g).end, end);
            }
            ASSERT_EQ(end, column);
        }
        for (unsigned m = 0; m < list->count(); ++m)
        {
            EXPECT_TRUE(std::all_of(columns[m].begin(), columns[m].end(), [](unsigned n) { return n == 1u; })) << "matrix " << m;
            for (std::size_t u = 0; u < units[m].size(); ++u) ASSERT_EQ(units[m][u], list->isExact(m) && u % 2u ? 0u : 1u) << "matrix " << m << " unit " << u;
        }
    }
}

/** @test Loader, admission and graph ask the same question: SM90 with a block for every job. */
TEST(DeepSeekV4DecodeFlow, AdmitsDevicesWithEnoughProcessors)
{
    for (int sms : {-1, 0, 1, 114, 128}) EXPECT_FALSE(admitsDevice(9, 0, sms)) << sms;
    for (int sms : {129, 132, 148}) EXPECT_TRUE(admitsDevice(9, 0, sms)) << sms;
    for (int major : {8, 10, 12}) EXPECT_FALSE(admitsDevice(major, 0, 132));
    EXPECT_FALSE(admitsDevice(9, 1, 132));
}

/** @test Holder numbers are unique: two blocks with the same number would project the same columns and leave others out. */
TEST(DeepSeekV4DecodeFlow, EveryQueryHolderHasItsOwnNumber)
{
    for (const unsigned indexHeads : {0u, 64u})
    {
        const auto s = PreAttentionSchedule::of(396u, indexHeads, 1024u);
        std::vector<unsigned> seen(s.holders());
        for (unsigned worker = 0; worker < s.query; ++worker) ++seen[worker];
        if (!s.shortlist)
            for (unsigned b = 0; b < s.early; ++b)
                if (b != 1u) // finishes the raw row
                {
                    ASSERT_LT(s.holder(b), seen.size());
                    ++seen[s.holder(b)];
                }
        EXPECT_TRUE(std::all_of(seen.begin(), seen.end(), [](unsigned n) { return n == 1u; })) << indexHeads << " index heads";
    }
}

/** @test Every router row, half tile and stripe has one block, and single jobs do not meet on a block that is on the critical path. */
TEST(DeepSeekV4DecodeFlow, PostAttentionBlocksCoverEveryJob)
{
    using S = PostAttentionSchedule;
    EXPECT_EQ(S::kGrid, 396u);
    EXPECT_GE(S::kRouters * S::kRowsPerRouter, S::kExperts);
    EXPECT_LT((S::kRouters - 1u) * S::kRowsPerRouter, S::kExperts) << "a router without a row";
    std::vector<unsigned> half(2u * S::kTiles);
    for (unsigned b = S::kFirstHalf; b < S::kGrid; ++b) ++half[b - S::kFirstHalf];
    EXPECT_TRUE(std::all_of(half.begin(), half.end(), [](unsigned n) { return n == 1u; }));
    EXPECT_EQ(S::kStripes * 16u, 4096u);
    EXPECT_GT(S::kFirstWorker, S::kRanker) << "the ranker must not carry residual streams";
    EXPECT_FALSE(S::admits(S::kGrid - 1u));
    EXPECT_TRUE(S::admits(S::kGrid));
}

/** @test Tags alternate their parity and are never zero, also where the 32-bit number wraps: a server reaches that point after some days. */
TEST(DeepSeekV4DecodeFlow, LaunchTagsSurviveTheWrap)
{
    for (std::uint32_t finished : {0u, 0xfffffff0u})
    {
        std::uint32_t previous = 0;
        for (int launch = 0; launch < 40; ++launch)
        {
            const std::uint32_t tag = tagOf(finished);
            ASSERT_NE(tag, 0u);
            if (launch) ASSERT_NE(tag & 1u, previous & 1u) << "two launches in a row would share a bank of counters";
            ASSERT_NE(tag, previous);
            previous = tag;
            finished = finishedAfter(tag);
        }
    }
}

/** @test Packets are read with 64-bit loads and counters must not share a line: the layout is part of the protocol. */
TEST(DeepSeekV4DecodeFlow, PersistentBanksKeepTheirAlignment)
{
    EXPECT_EQ(alignof(PreAttentionBank), 128u);
    EXPECT_EQ(alignof(PostAttentionBank), 128u);
    EXPECT_EQ(sizeof(Counter), 128u);
    EXPECT_EQ(offsetof(PreAttentionBank, residual) % sizeof(Packet), 0u);
    EXPECT_EQ(offsetof(PreAttentionBank, shortlist) % sizeof(Packet), 0u);
    EXPECT_EQ(offsetof(PostAttentionBank, gate) % sizeof(Packet), 0u);
    // Both banks together are a few hundred kilobytes per participant.
    EXPECT_LT(sizeof(PreAttentionBank) + sizeof(PostAttentionBank), std::size_t{256} << 10);
}
}
