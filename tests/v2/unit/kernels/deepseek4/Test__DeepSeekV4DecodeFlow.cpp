/** @file Test__DeepSeekV4DecodeFlow.cpp
 * @brief Device-free proofs of the block schedules and the persistent memory of the decode dataflow kernels.
 *
 * A block without a job, or a job without a block, would leave an event incomplete, and the kernel would wait until it traps. These tests
 * check the division of the grid for every size, not only for the cards of the development host.
 */
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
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
            const auto s = Schedule::of(grid, indexHeads);
            const bool now = s.admits(32u);
            EXPECT_TRUE(now || !admitted) << "a larger grid was refused: " << grid;
            admitted = now;
            if (!now) continue;
            EXPECT_GE(grid, Schedule::kMinimumGrid);
            EXPECT_EQ(s.early + Schedule::kRowBlocks + s.query, grid);
            EXPECT_EQ(s.attention + Schedule::kOutputBlocks, grid);
            EXPECT_GE(s.early, kResidualWorkers);
            EXPECT_GE(s.early, indexHeads + 1u);
            EXPECT_LT(64u, s.keyBlocks()) << "two merge blocks per head, and one key block that has nothing to merge";
            // Every panel of both query matrices has one owner.
            std::vector<unsigned> panels(s.panels());
            for (unsigned b = s.early + Schedule::kRowBlocks; b < grid; ++b)
                for (unsigned n = s.holder(b); n < s.panels(); n += s.query) ++panels[n];
            EXPECT_TRUE(std::all_of(panels.begin(), panels.end(), [](unsigned n) { return n == 1u; })) << grid;
            // Every column of the output projection has one owner, in order, and no share crosses a block of 128 weights, which has one factor.
            unsigned next = 0;
            for (unsigned b = 0; b < grid; ++b)
                if (const ColumnRange own = s.outputColumns(b); own.count)
                {
                    ASSERT_EQ(own.first, next) << grid << " block " << b;
                    EXPECT_EQ(own.first / 128u, (own.first + own.count - 1u) / 128u);
                    next += own.count;
                }
            EXPECT_EQ(next, 4096u) << grid;
            // Side jobs run on output blocks behind the row blocks, and never on a block that finishes a query head.
            EXPECT_GE(s.firstJob(), s.attention);
            EXPECT_GE(s.firstJob(), s.early + Schedule::kRowBlocks);
            if (!indexHeads)
            {
                // Without a shortlist the blocks behind the side jobs project the state, and an idle row block publishes the late results.
                EXPECT_EQ(s.firstJob() + Schedule::kJobs + Schedule::kStateBlocks, grid);
                EXPECT_GE(s.lateBlock(), s.early);
                EXPECT_LT(s.lateBlock(), std::min(s.keyBlocks(), s.early + Schedule::kRowBlocks));
            }
            EXPECT_GE(s.holder(s.firstJob() + Schedule::kJobs - 1u), 32u);
        }
        EXPECT_TRUE(admitted);
        EXPECT_FALSE(Schedule::of(3u * 114u, indexHeads).admits(32u)) << "114 SMs use the general program";
        EXPECT_TRUE(Schedule::of(3u * 132u, indexHeads).admits(32u));
    }
}

/** @test The swap for the shortlist is a permutation of the attention blocks, and no value block shares the SM of block zero, which selects the shortlist. */
TEST(DeepSeekV4DecodeFlow, ValueBlocksStayAwayFromTheShortlistLeader)
{
    for (unsigned grid = PreAttentionSchedule::kMinimumGrid; grid <= 3u * 200u; ++grid)
        for (const unsigned indexHeads : {0u, 32u, 64u})
        {
            const auto s = PreAttentionSchedule::of(grid, indexHeads);
            if (!s.admits(32u)) continue;
            std::vector<unsigned> seen(grid);
            for (unsigned b = 0; b < grid; ++b)
            {
                const unsigned n = s.attentionBlock(b);
                ASSERT_LT(n, grid);
                ++seen[n];
                EXPECT_EQ(n < s.attention, b < s.attention) << "grid " << grid << " block " << b;
                if (!indexHeads || b >= s.attention) EXPECT_EQ(n, b);
            }
            ASSERT_TRUE(std::all_of(seen.begin(), seen.end(), [](unsigned n) { return n == 1u; })) << "grid " << grid;
            EXPECT_EQ(s.attentionBlock(0u), 0u);
            const unsigned sms = grid / kResidents;
            if (!indexHeads || grid % kResidents || sms <= 8u) continue;
            for (const unsigned b : {sms, 2u * sms})
            {
                const unsigned n = s.attentionBlock(b);
                EXPECT_TRUE(n < s.keyBlocks() || n >= s.attention) << "grid " << grid << " block " << b << " computes values beside the leader";
            }
        }
}

/** @test Neighbouring shares cover every column once, whatever the numbers, and differ by one column at most. */
TEST(DeepSeekV4DecodeFlow, OwnersShareColumnsEvenly)
{
    for (const auto &[owners, columns] : {std::pair{192u, 1024u}, {192u, 512u}, {192u, 64u}, {7u, 3u}})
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

/** Matrices of the normalized row that exist as BF16 only, in the order of the flow. */
struct RowList
{
    struct Entry { unsigned columns; unsigned group; };
    std::vector<Entry> entries;
    unsigned count() const { return unsigned(entries.size()); }
    unsigned columns(unsigned m) const { return entries[m].columns; }
    unsigned group(unsigned m) const { return entries[m].group; }
};

/** @test The lists of all teams name every column and every unit of its weights exactly once, in order, and fit the shared memory of a block. */
TEST(DeepSeekV4DecodeFlow, TeamsProjectEveryColumnOnce)
{
    const RowList exhaustive{{{512, 2}, {512, 2}}};
    const RowList selected{{{64, 0}, {256, 1}, {256, 1}, {1024, 2}, {1024, 2}}};
    for (const auto &[list, owners] : {std::pair{&exhaustive, 192u}, {&selected, 192u}})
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
                    const unsigned m = e.column & 15u;
                    ++columns[m][e.column >> 16];
                    // The units of a column follow each other and name the same column.
                    for (unsigned h = 0; h < 2u; ++h)
                        ASSERT_EQ(TeamEntry::of(*list, owner, owners, 2u * at + h).unit, m | h << 4 | (e.column >> 16) << 8);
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
            for (std::size_t u = 0; u < units[m].size(); ++u) ASSERT_EQ(units[m][u], 1u) << "matrix " << m << " unit " << u;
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

/** @test Holders of a panel wait for the rounded inputs of every row. A row without a producer would stop the grid, and two producers would write the same bytes. */
TEST(DeepSeekV4DecodeFlow, EveryRowOfTheOutputProjectionHasOneProducer)
{
    using Rows = PreAttentionRowsSchedule;
    for (unsigned multiprocessors = 1; multiprocessors <= 200u; ++multiprocessors)
        for (const unsigned indexHeads : {0u, 64u})
        {
            const auto s = PreAttentionSchedule::of(kResidents * multiprocessors, indexHeads);
            if (!s.admits(32u)) continue;
            std::vector<unsigned> producers(32u * Rows::kMaxRows, 0u);
            for (unsigned b = 0; b < s.grid; ++b)
            {
                const auto own = s.outputColumns(b);
                if (!own.count) continue;
                ASSERT_EQ(own.first / 128u, (own.first + own.count - 1u) / 128u) << "a panel has one row of weight factors";
                if (const unsigned r = Rows::outputProducer(s, b); r < Rows::kMaxRows) ++producers[own.first / 128u * Rows::kMaxRows + r];
            }
            EXPECT_TRUE(std::all_of(producers.begin(), producers.end(), [](unsigned n) { return n == 1u; })) << s.grid << " blocks, " << indexHeads << " index heads";
        }
    // The other matrices have whole groups of holders.
    EXPECT_EQ(PreAttentionSchedule::kQueryAPanels, Rows::kHolders * (PreAttentionRowInputs::kRawKV - PreAttentionRowInputs::kQueryA));
    EXPECT_EQ(PreAttentionSchedule::kRawPanels, Rows::kHolders * (PreAttentionRowInputs::kOutputA - PreAttentionRowInputs::kRawKV));
    EXPECT_EQ(PreAttentionSchedule::kOutputBlocks, Rows::kHolders * (PreAttentionRowInputs::kOutputB - PreAttentionRowInputs::kOutputA));
    EXPECT_EQ(PreAttentionRowInputs::kBlocks - PreAttentionRowInputs::kOutputB, 32u);
}

/**
 * @test The grid for several rows leaves no key, value or merge task without a block, whichever blocks are busy with the compressor states.
 *
 * The same holds for the shares of the compressor states. Busy blocks are no workers, but they still own merges. A kernel that skipped both waited for these merges until it trapped.
 */
TEST(DeepSeekV4DecodeFlow, AttentionOfSeveralRowsHasOneOwnerPerTask)
{
    using Rows = PreAttentionRowsSchedule;
    constexpr unsigned halves = 64u;
    unsigned grids = 0u;
    for (unsigned grid = PreAttentionSchedule::kMinimumGrid; grid <= 3u * 200u; ++grid)
        for (const unsigned indexHeads : {0u, 64u})
        {
            const auto s = PreAttentionSchedule::of(grid, indexHeads);
            if (!s.admits(halves / 2u)) continue;
            ++grids;
            for (const auto &[states, scoring] : {std::pair{false, false}, std::pair{true, false}, std::pair{true, true}})
            {
                if (indexHeads ? !states : scoring) continue; // A shortlist has states, and only a shortlist is scored.
                SCOPED_TRACE(::testing::Message() << grid << " blocks, " << indexHeads << " index heads, states " << states << ", scoring " << scoring);
                const auto busy = Rows::busyBlocks(s, states, scoring);
                const auto projecting = Rows::stateBlocks(s, scoring);
                std::vector<unsigned> workers(Rows::workers(s, busy), 0u), units(projecting.count, 0u), merges(halves * Rows::kMaxRows, 0u);
                unsigned mergesOfBusyBlocks = 0u;
                // Panels of query B and the index query. A forward without scores computes query B in one round if the grid is large enough, and no index query.
                std::vector<unsigned> panels(s.panels(), 0u);
                const unsigned lent = Rows::lentBlocks(s, scoring);
                ASSERT_LT(1u + lent + Rows::kMaxRows, s.early); // The raw rows follow the lent blocks.
                for (unsigned b = 0; b < grid; ++b)
                    for (unsigned turn = 0, n = Rows::queryPanel(s, scoring, b, Rows::kNone); n != Rows::kNone; n = Rows::queryPanel(s, scoring, b, n), ++turn)
                    {
                        ASSERT_LT(n, panels.size()) << "block " << b;
                        ++panels[n];
                        if (b - 1u < lent) EXPECT_EQ(b - projecting.first < projecting.count, false) << "block " << b;
                        if (grid >= 396u && !scoring && n < PreAttentionSchedule::kQueryPanels) EXPECT_EQ(turn, 0u) << "panel " << n;
                    }
                for (unsigned n = 0; n < panels.size(); ++n)
                    EXPECT_EQ(panels[n], n < PreAttentionSchedule::kQueryPanels || scoring ? 1u : 0u) << "panel " << n;
                for (unsigned b = 0; b < grid; ++b)
                {
                    const bool takesNone = b - busy.first < busy.count || b - s.firstJob() < Rows::kReservedJobs;
                    const unsigned n = Rows::worker(s, busy, b), unit = Rows::stateUnit(s, scoring, b);
                    ASSERT_EQ(unit != Rows::kNone, b - projecting.first < projecting.count) << "block " << b;
                    if (unit != Rows::kNone)
                    {
                        ASSERT_LT(unit, units.size()) << "block " << b;
                        ++units[unit];
                    }
                    ASSERT_EQ(n == Rows::kNone, takesNone) << "block " << b;
                    if (!takesNone)
                    {
                        ASSERT_LT(n, workers.size()) << "block " << b;
                        ++workers[n];
                    }
                    if (b >= s.attention) continue;
                    for (unsigned row = 0; row < Rows::kMaxRows; ++row)
                        if (const unsigned task = Rows::mergeTask(s, b, row, halves); task < halves)
                        {
                            ++merges[row * halves + task];
                            mergesOfBusyBlocks += b - busy.first < busy.count;
                        }
                }
                EXPECT_TRUE(std::all_of(units.begin(), units.end(), [](unsigned n) { return n == 1u; }));
                EXPECT_TRUE(std::all_of(workers.begin(), workers.end(), [](unsigned n) { return n == 1u; }));
                EXPECT_TRUE(std::all_of(merges.begin(), merges.end(), [](unsigned n) { return n == 1u; }));
                EXPECT_EQ(mergesOfBusyBlocks != 0u, states && !scoring);
                // One block per row writes the raw ring behind its low-rank panel. On the grid of an H100 none of them has output columns to compute.
                std::vector<unsigned> rings(Rows::kMaxRows, 0u);
                for (unsigned b = 0; b < grid; ++b)
                    if (const unsigned row = Rows::ringRow(s, b); row < Rows::kMaxRows)
                    {
                        ++rings[row];
                        EXPECT_GE(b, s.attention);
                        if (grid >= 396u) EXPECT_EQ(s.outputColumns(b).count, 0u) << "block " << b;
                    }
                EXPECT_TRUE(std::all_of(rings.begin(), rings.end(), [](unsigned n) { return n == 1u; }));
                // Further such blocks commit the state of the index if sharesLateIndex(): one the entries, one per row the carried state.
                std::vector<unsigned> late(1u + Rows::kMaxRows, 0u);
                for (unsigned b = 0; b < grid; ++b)
                    if (const unsigned job = Rows::lateIndexJob(s, b); job < late.size())
                    {
                        ++late[job];
                        EXPECT_GE(b, s.attention);
                        EXPECT_GE(Rows::ringRow(s, b), Rows::kMaxRows);
                        if (grid >= 396u) EXPECT_EQ(s.outputColumns(b).count, 0u) << "block " << b;
                    }
                EXPECT_TRUE(std::all_of(late.begin(), late.end(), [](unsigned n) { return n == 1u; }));
            }
        }
    EXPECT_GT(grids, 0u);
}

/** @test The jobs of routed Down name every sixteen columns of every row once, and later jobs never belong to an earlier row: a block waits for later half tiles only. */
TEST(DeepSeekV4DecodeFlow, DownJobsCoverEveryColumnInTheOrderOfTheRows)
{
    using Rows = PostAttentionRowsSchedule;
    for (unsigned rows = 1; rows <= Rows::kMaxRows; ++rows)
    {
        std::vector<unsigned> columns(rows * 4096u, 0u);
        for (unsigned job = 0, last = 0; job < rows * Rows::kDownJobsPerRow; ++job)
        {
            const unsigned row = Rows::downRow(job), first = Rows::downColumn(job);
            ASSERT_LT(row, rows);
            ASSERT_LE(first + 16u, 4096u);
            EXPECT_GE(row, last);
            last = row;
            for (unsigned c = 0; c < 16u; ++c) ++columns[row * 4096u + first + c];
        }
        EXPECT_TRUE(std::all_of(columns.begin(), columns.end(), [](unsigned n) { return n == 1u; })) << rows << " rows";
    }
}

/** @test Every row has arrivals and scratch of its own, and kPreRowBytes per row holds all of it. An arrival inside the scratch of another row would report data that is not there. */
TEST(DeepSeekV4DecodeFlow, PreAttentionRowStorageKeepsRowsApart)
{
    constexpr std::uintptr_t origin = 4096; // Only addresses are compared.
    for (const std::size_t capacity : {1u, 2u, 6u, 8u, 40u})
    {
        SCOPED_TRACE(capacity);
        const auto storage = PreAttentionRowStorage::at(reinterpret_cast<void *>(origin), capacity);
        EXPECT_TRUE(storage.rows.valid());
        const auto offset = [](const auto *p) { return reinterpret_cast<std::uintptr_t>(p) - origin; };
        std::size_t end = 0;
        const auto follows = [&](const auto *array, std::size_t row) {
            EXPECT_EQ(offset(array) + row * sizeof(*array), end) << "row " << row;
            end += sizeof(*array);
        };
        for (std::size_t r = 0; r < capacity; ++r) follows(storage.banks, r);
        for (std::size_t r = 0; r < capacity; ++r) follows(storage.rows.arrivals, r);
        for (std::size_t r = 0; r < capacity; ++r) follows(storage.rows.scratch, r);
        EXPECT_EQ(end, capacity * kPreRowBytes);
    }
    PreAttentionRowMemory memory = PreAttentionRowStorage::at(reinterpret_cast<void *>(origin), 2).rows;
    ASSERT_TRUE(memory.valid());
    memory.scratch = nullptr;
    EXPECT_FALSE(memory.valid());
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
    // Both banks together are about half a megabyte per participant: the 8-row
    // dataflow tile keeps one overflow slot per value job (extraKept).
    EXPECT_LT(sizeof(PreAttentionBank) + sizeof(PostAttentionBank), std::size_t{1} << 20);
}
}
