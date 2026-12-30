/**
 * @file Test__ServingPageRulesReplay.cpp
 * @brief Random traffic on the page rules of a GPU pool, replayed on host memory against a simple model.
 *
 * The model keeps every history as a plain list of rows. After each operation the page tables, frame
 * contents and the free list must agree with it.
 */
#include "kernels/common/ServingPageRules.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <random>
#include <set>
#include <vector>

namespace
{
using namespace llaminar2::serving_pages;

class PageTraffic
{
public:
    static constexpr std::uint32_t kFrames = 24, kRequests = 6, kPages = 8, kRows = 4;
    struct Seen { long held, shared, written_behind_shared, truncated, refused; } seen{};

    explicit PageTraffic(unsigned seed) : random_(seed)
    {
        std::iota(free_.begin(), free_.end(), 0u);
        std::shuffle(free_.begin(), free_.end(), random_);
    }

    void step()
    {
        const std::uint32_t request = pick(kRequests);
        switch (pick(5))
        {
        case 0:
        case 1: append(request, 1 + pick(7)); break;
        case 2: share(request, pick(kRequests)); break;
        case 3: reject(request); break;
        case 4: shareTail(request); break;
        }
    }

    void finish()
    {
        for (std::uint32_t request = 0; request < kRequests; ++request) shorten(request, 0);
        ASSERT_EQ(pool_.free_count, kFrames) << "a frame is lost";
    }

    void check()
    {
        std::vector<std::uint32_t> holders(kFrames);
        for (std::uint32_t request = 0; request < kRequests; ++request)
        {
            const auto &history = histories_[request];
            ASSERT_EQ(rows_[request], history.size());
            for (std::uint32_t row = 0; row < history.size(); ++row)
                ASSERT_EQ(content_[entryOf(pool_, request, row / kRows).index()][row % kRows], history[row]);
            for (std::uint32_t page = 0; page < kPages; ++page)
            {
                const PageEntry entry = entryOf(pool_, request, page);
                ASSERT_EQ(entry.readable(), page < pagesFor(pool_, rows_[request]));
                if (entry.readable()) ++holders[entry.index()];
            }
        }
        const std::set<std::uint32_t> free(free_.begin(), free_.begin() + pool_.free_count);
        ASSERT_EQ(free.size(), pool_.free_count) << "a frame is free twice";
        for (std::uint32_t frame = 0; frame < kFrames; ++frame)
        {
            ASSERT_EQ(frames_[frame].holders, holders[frame]);
            ASSERT_EQ(frames_[frame].assigned != 0, holders[frame] != 0);
            ASSERT_EQ(free.contains(frame), !frames_[frame].assigned);
        }
    }

private:
    std::uint32_t pick(std::size_t n) { return static_cast<std::uint32_t>(random_() % n); }

    void append(std::uint32_t request, std::uint32_t count)
    {
        const std::uint32_t have = rows_[request], free = pool_.free_count;
        if (!grantAppend(pool_, request, count))
        {
            ++seen.held;
            ASSERT_EQ(pool_.free_count, free) << "a refused append took a frame";
            ASSERT_EQ(rows_[request], have);
            return;
        }
        ASSERT_EQ(rows_[request], have) << "rows are visible before the commit";
        for (std::uint32_t page = 0; page < have / kRows; ++page) seen.written_behind_shared += frames_[entryOf(pool_, request, page).index()].holders > 1u;
        for (std::uint32_t row = have; row < have + count; ++row)
        {
            const PageEntry entry = entryOf(pool_, request, row / kRows);
            ASSERT_TRUE(entry.readable());
            ASSERT_EQ(frames_[entry.index()].holders, 1u) << "an append writes into a shared page";
            content_[entry.index()][row % kRows] = next_row_;
            histories_[request].push_back(next_row_++);
        }
        commitAppend(pool_, request, count);
    }
    /** @brief Start a request with whole pages of another one, as a prefix hit does. */
    void share(std::uint32_t request, std::uint32_t source)
    {
        const std::uint32_t whole = histories_[source].size() / kRows;
        if (request == source || !whole) return;
        shorten(request, 0);
        const std::uint32_t pages = 1 + pick(whole);
        for (std::uint32_t page = 0; page < pages; ++page)
        {
            const PageEntry entry = entryOf(pool_, source, page);
            entryOf(pool_, request, page) = entry;
            addHolder(pool_, entry.index());
        }
        rows_[request] = pages * kRows;
        histories_[request].assign(histories_[source].begin(), histories_[source].begin() + pages * kRows);
        ++seen.shared;
    }
    /** @brief Give the page under the next append a second holder, against the rules: the append must change nothing but the count. */
    void shareTail(std::uint32_t request)
    {
        const std::uint32_t have = rows_[request], free = pool_.free_count, refused = pool_.refused;
        if (!(have % kRows) || have + 1 > kPages * kRows) return;
        const std::uint32_t frame = entryOf(pool_, request, have / kRows).index();
        addHolder(pool_, frame);
        ASSERT_FALSE(grantAppend(pool_, request, 1 + pick(kPages * kRows - have))) << "an append may write into a shared page";
        ASSERT_EQ(pool_.refused, refused + 1);
        ASSERT_EQ(pool_.free_count, free);
        dropHolder(pool_, frame);
        ++seen.refused;
    }
    /** @brief Forget some of the last rows, but never a part of a page that others hold. */
    void reject(std::uint32_t request)
    {
        std::uint32_t count = pick(histories_[request].size() + 1);
        if (count % kRows && frames_[entryOf(pool_, request, count / kRows).index()].holders > 1u) count -= count % kRows;
        shorten(request, count);
    }
    void shorten(std::uint32_t request, std::uint32_t count)
    {
        seen.truncated += count < histories_[request].size();
        truncate(pool_, request, count);
        histories_[request].resize(count);
    }

    std::mt19937 random_;
    std::vector<FrameRecord> frames_ = std::vector<FrameRecord>(kFrames);
    std::vector<std::uint32_t> free_ = std::vector<std::uint32_t>(kFrames), rows_ = std::vector<std::uint32_t>(kRequests);
    std::vector<PageEntry> table_ = std::vector<PageEntry>(kRequests * kPages);
    PagePool pool_{frames_.data(), free_.data(), table_.data(), rows_.data(), kFrames, kRequests, kPages, kRows, kFrames, 0, 0};
    std::vector<std::vector<int>> content_ = std::vector<std::vector<int>>(kFrames, std::vector<int>(kRows, -1));
    std::vector<std::vector<int>> histories_ = std::vector<std::vector<int>>(kRequests);
    int next_row_ = 0;
};

TEST(Test__ServingPageRulesReplay, RandomTrafficKeepsEveryHistoryAndFrame)
{
    PageTraffic::Seen total{};
    for (unsigned seed = 1; seed <= 40; ++seed)
    {
        SCOPED_TRACE("seed " + std::to_string(seed));
        PageTraffic traffic(seed);
        for (int step = 0; step < 2000; ++step)
        {
            ASSERT_NO_FATAL_FAILURE(traffic.step()) << "step " << step;
            ASSERT_NO_FATAL_FAILURE(traffic.check()) << "step " << step;
        }
        ASSERT_NO_FATAL_FAILURE(traffic.finish());
        const auto &s = traffic.seen;
        total = {total.held + s.held, total.shared + s.shared, total.written_behind_shared + s.written_behind_shared, total.truncated + s.truncated,
            total.refused + s.refused};
    }
    // The traffic is only worth something if it reaches every rule.
    EXPECT_GT(total.held, 100);
    EXPECT_GT(total.shared, 100);
    EXPECT_GT(total.written_behind_shared, 100);
    EXPECT_GT(total.truncated, 100);
    EXPECT_GT(total.refused, 100);
}

TEST(Test__ServingPageRulesReplay, ZeroedMemoryNamesNoFrame)
{
    PageEntry entry{};
    EXPECT_EQ(entry.place(), PagePlace::Absent);
    EXPECT_FALSE(entry.readable());
    const auto largest = PageEntry::make(PagePlace::Disk, PageEntry::kIndexMask);
    EXPECT_EQ(largest.place(), PagePlace::Disk);
    EXPECT_EQ(largest.index(), PageEntry::kIndexMask);
    EXPECT_FALSE(largest.readable());
}
} // namespace
