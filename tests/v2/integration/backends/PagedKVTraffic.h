/**
 * @file PagedKVTraffic.h
 * @brief Random clients of the small page pool, and what must hold after every step.
 */
#pragma once
#include "PagedKVFeasibility.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <numeric>
#include <random>
#include <vector>

namespace llaminar2::test::paged_kv
{
/** @brief Issues commands as a host does: from what it submitted, not from free frames. */
class Traffic
{
public:
    explicit Traffic(unsigned seed) : random_(seed) {}
    int held = 0, waited = 0, empty = 0, deferred = 0, widest = 0;

    /** @param s State after the last step, only to know which commands are legal. */
    Ingress next(const State &s)
    {
        Ingress in{};
        const auto add = [&](Command c) { if (in.count < kCommands) in.commands[in.count++] = c; };
        if (pick(12) == 0) return in; // A step without any new work.
        for (std::size_t i = readers_.size(); i-- > 0;)
            if (pick(4) == 0)
            {
                add(readers_[i]);
                readers_.erase(readers_.begin() + static_cast<std::ptrdiff_t>(i));
            }
        for (std::size_t i = storage_.size(); i-- > 0;)
            if (pick(3) == 0)
            {
                add({Kind::StorageDone, -1, 0, storage_[i]});
                storage_.erase(storage_.begin() + static_cast<std::ptrdiff_t>(i));
            }
        for (int i = 0; i < kRecords; ++i)
        {
            const auto &r = s.records[i];
            if (!r.request) { if (pick(3) == 0) add({Kind::Admit, i, 0, 0}); continue; }
            const int room = kContext - r.rows;
            if (pick(14) == 0 || (!room && !r.append))
            {
                if (r.awaits) std::erase(storage_, r.awaits);
                add({Kind::Finish, i, 0, 0});
                continue;
            }
            if (r.rows && pick(8) == 0 && readers_.size() < 6 && in.count < kCommands)
            {
                const int page = pick((r.rows + kPageRows - 1) / kPageRows), frame = r.pages[page];
                add({Kind::ReaderBegin, i, page, 0});
                readers_.push_back({Kind::ReaderEnd, -1, frame, s.generation[frame]});
            }
            if (!r.awaits && pick(10) == 0 && in.count < kCommands)
            {
                add({Kind::AwaitStorage, i, 0, ++operation_});
                storage_.push_back(operation_);
            }
            if (!r.append && room) add({Kind::Append, i, 1 + pick(std::min(room, kMaxAppend)), 0});
        }
        return in;
    }

    /** @brief Every frame has one owner or is free, and the step did what it had room for. */
    void check(const State &before, const State &after)
    {
        std::vector<int> owners(kFrames);
        for (int i = 0; i < after.free_count; ++i) ++owners[static_cast<std::size_t>(after.free_frames[i])];
        for (const auto &r : after.records)
            for (int page = 0; r.request && page * kPageRows < r.rows; ++page) ++owners[static_cast<std::size_t>(r.pages[page])];
        for (int frame = 0; frame < kFrames; ++frame)
        {
            const bool kept = after.retiring[frame];
            ASSERT_EQ(owners[static_cast<std::size_t>(frame)] + kept, 1) << "frame " << frame;
            deferred += kept;
            ASSERT_TRUE(!kept || after.readers[frame] > 0);
        }
        for (int i = 0; i < kRecords; ++i)
        {
            const auto &r = after.records[i];
            const bool ran = std::any_of(after.row_tasks, after.row_tasks + after.row_count, [&](const RowTask &t) { return t.record == i; });
            if (r.awaits) { ASSERT_FALSE(ran) << "it waits for storage"; ++waited; }
            ASSERT_TRUE(!ran || !r.append);
        }
        ASSERT_EQ(after.refused, before.refused);
        held += after.held;
        empty += !after.row_count;
        widest = std::max(widest, after.row_count);
    }

private:
    int pick(int count) { return static_cast<int>(random_() % static_cast<unsigned>(count)); }
    std::mt19937 random_;
    std::vector<Command> readers_;
    std::vector<std::uint32_t> storage_;
    std::uint32_t operation_ = 0;
};

/** @brief Free frames in a random order, or in their natural one for seed zero. */
inline void startPool(State &s, unsigned seed)
{
    int order[kFrames];
    std::iota(order, order + kFrames, 0);
    std::mt19937 random(seed);
    if (seed) std::shuffle(order, order + kFrames, random);
    reset(s, order);
}
} // namespace llaminar2::test::paged_kv
