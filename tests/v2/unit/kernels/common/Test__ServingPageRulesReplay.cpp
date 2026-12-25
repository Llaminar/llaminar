/**
 * @file Test__ServingPageRulesReplay.cpp
 * @brief Random traffic on the page rules of a GPU pool, replayed on host memory against a simple model.
 *
 * The model keeps every history as a plain list of rows. After each operation the page tables, frame
 * contents, registered readers and the free list must agree with it.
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
    struct Seen { long copies, copies_under_reader, held, shared, truncated, freed_by_reader, stale; } seen{};

    explicit PageTraffic(unsigned seed) : random_(seed)
    {
        std::iota(free_.begin(), free_.end(), 0u);
        std::shuffle(free_.begin(), free_.end(), random_);
    }

    void step()
    {
        const std::uint32_t request = pick(kRequests);
        switch (pick(6))
        {
        case 0:
        case 1: append(request, 1 + pick(7)); break;
        case 2: share(request, pick(kRequests)); break;
        case 3: shorten(request, histories_[request].empty() ? 0 : pick(histories_[request].size() + 1)); break;
        case 4: read(request); break;
        case 5: finishRead(); break;
        }
    }

    void finish()
    {
        for (const auto &reader : readers_) ASSERT_TRUE(endRead(pool_, reader.name));
        readers_.clear();
        for (std::uint32_t request = 0; request < kRequests; ++request) shorten(request, 0);
        ASSERT_EQ(pool_.free_count, kFrames) << "a frame is lost";
    }

    void check()
    {
        std::vector<std::uint32_t> holders(kFrames), readers(kFrames);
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
        for (const auto &reader : readers_)
        {
            ASSERT_TRUE(names(pool_, reader.name));
            ++readers[reader.name.frame];
            for (std::size_t row = 0; row < reader.rows.size(); ++row)
                ASSERT_EQ(content_[reader.name.frame][row], reader.rows[row]) << "a registered reader lost its bytes";
        }
        const std::set<std::uint32_t> free(free_.begin(), free_.begin() + pool_.free_count);
        ASSERT_EQ(free.size(), pool_.free_count) << "a frame is free twice";
        for (std::uint32_t frame = 0; frame < kFrames; ++frame)
        {
            ASSERT_EQ(frames_[frame].holders, holders[frame]);
            ASSERT_EQ(frames_[frame].readers, readers[frame]);
            ASSERT_EQ(frames_[frame].assigned != 0, holders[frame] || readers[frame]);
            ASSERT_EQ(free.contains(frame), !frames_[frame].assigned);
        }
    }

private:
    struct Reader { FrameName name; std::vector<int> rows; };

    std::uint32_t pick(std::size_t n) { return static_cast<std::uint32_t>(random_() % n); }

    void append(std::uint32_t request, std::uint32_t count)
    {
        const std::uint32_t have = rows_[request], free = pool_.free_count;
        PageCopy copy;
        if (!grantAppend(pool_, request, count, copy))
        {
            ++seen.held;
            ASSERT_EQ(pool_.free_count, free) << "a refused append took a frame";
            ASSERT_EQ(rows_[request], have);
            return;
        }
        ASSERT_EQ(rows_[request], have) << "rows are visible before the commit";
        if (copy.rows)
        {
            ++seen.copies;
            seen.copies_under_reader += frames_[copy.from].readers != 0;
            ASSERT_NE(copy.from, copy.to);
            std::copy_n(content_[copy.from].begin(), copy.rows, content_[copy.to].begin());
        }
        for (std::uint32_t row = have; row < have + count; ++row)
        {
            const PageEntry entry = entryOf(pool_, request, row / kRows);
            ASSERT_TRUE(entry.readable());
            ASSERT_EQ(frames_[entry.index()].holders, 1u) << "an append writes into a shared page";
            ASSERT_EQ(frames_[entry.index()].readers, 0u) << "an append writes under a registered reader";
            content_[entry.index()][row % kRows] = next_row_;
            histories_[request].push_back(next_row_++);
        }
        commitAppend(pool_, request, count, copy);
    }
    void share(std::uint32_t request, std::uint32_t source)
    {
        if (request == source || histories_[source].empty()) return;
        shorten(request, 0);
        const std::uint32_t count = 1 + pick(histories_[source].size());
        ASSERT_TRUE(attachPrefix(pool_, request, &entryOf(pool_, source, 0), count));
        histories_[request].assign(histories_[source].begin(), histories_[source].begin() + count);
        ++seen.shared;
    }
    void shorten(std::uint32_t request, std::uint32_t count)
    {
        seen.truncated += count < histories_[request].size();
        truncate(pool_, request, count);
        histories_[request].resize(count);
    }
    void read(std::uint32_t request)
    {
        const auto &history = histories_[request];
        if (history.empty()) return;
        const std::uint32_t page = pick(pagesFor(pool_, rows_[request]));
        const auto end = std::min<std::size_t>(history.size(), (page + 1) * kRows);
        readers_.push_back({nameOf(pool_, entryOf(pool_, request, page).index()), {history.begin() + page * kRows, history.begin() + end}});
        ASSERT_TRUE(beginRead(pool_, readers_.back().name));
    }
    void finishRead()
    {
        if (!retired_.empty())
            if (const FrameName name = retired_[pick(retired_.size())]; !names(pool_, name))
            {
                const auto refused = pool_.refused;
                ASSERT_FALSE(beginRead(pool_, name)) << "an old incarnation of a frame was accepted";
                ASSERT_EQ(pool_.refused, refused + 1);
                ++seen.stale;
            }
        if (readers_.empty()) return;
        const auto reader = readers_.begin() + pick(readers_.size());
        seen.freed_by_reader += frames_[reader->name.frame].holders == 0;
        ASSERT_TRUE(endRead(pool_, reader->name));
        retired_.push_back(reader->name);
        readers_.erase(reader);
    }

    std::mt19937 random_;
    std::vector<FrameRecord> frames_ = std::vector<FrameRecord>(kFrames);
    std::vector<std::uint32_t> free_ = std::vector<std::uint32_t>(kFrames), rows_ = std::vector<std::uint32_t>(kRequests);
    std::vector<PageEntry> table_ = std::vector<PageEntry>(kRequests * kPages);
    PagePool pool_{frames_.data(), free_.data(), table_.data(), rows_.data(), kFrames, kRequests, kPages, kRows, kFrames, 0, 0};
    std::vector<std::vector<int>> content_ = std::vector<std::vector<int>>(kFrames, std::vector<int>(kRows, -1));
    std::vector<std::vector<int>> histories_ = std::vector<std::vector<int>>(kRequests);
    std::vector<Reader> readers_;
    std::vector<FrameName> retired_;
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
        total = {total.copies + s.copies, total.copies_under_reader + s.copies_under_reader, total.held + s.held, total.shared + s.shared,
            total.truncated + s.truncated, total.freed_by_reader + s.freed_by_reader, total.stale + s.stale};
    }
    // The traffic is only worth something if it reaches every rule.
    EXPECT_GT(total.copies, 100);
    EXPECT_GT(total.copies_under_reader, 100);
    EXPECT_GT(total.held, 100);
    EXPECT_GT(total.shared, 100);
    EXPECT_GT(total.truncated, 100);
    EXPECT_GT(total.freed_by_reader, 100);
    EXPECT_GT(total.stale, 100);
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
