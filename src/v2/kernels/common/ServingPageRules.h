/**
 * @file ServingPageRules.h
 * @brief Rules of a page pool that a GPU owns, written once for the device and for host replay.
 *
 * A frame holds one page of every attention layer. One table per page class maps
 * the pages of each request to frames. The controller of a captured step runs
 * these rules on device memory. A test runs the same code on host memory and
 * compares the state byte for byte.
 *
 * A frame returns to the free list when its last holder is gone. Requests share whole pages only: the prefix index
 * keeps full pages of a prompt, and nothing cuts a request inside a page that others hold. So the page under an append
 * always belongs to one request, and nothing is ever copied. An append that finds it otherwise is refused.
 */
#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define SERVING_PAGE_RULE __host__ __device__ inline
#else
#define SERVING_PAGE_RULE inline
#endif

namespace llaminar2::serving_pages
{
/** @brief Where the bytes of a page are. Zeroed memory means Absent. */
enum class PagePlace : std::uint32_t { Absent = 0, Resident = 1, InTransfer = 2, Ram = 3, Disk = 4 };

/** @brief One table entry: the place in the upper bits, and what it names there in the lower 29. */
struct PageEntry
{
    std::uint32_t bits;
    static constexpr std::uint32_t kIndexBits = 29, kIndexMask = (1u << kIndexBits) - 1u;
    SERVING_PAGE_RULE static PageEntry make(PagePlace place, std::uint32_t index)
    {
        return {(static_cast<std::uint32_t>(place) << kIndexBits) | (index & kIndexMask)};
    }
    SERVING_PAGE_RULE PagePlace place() const { return static_cast<PagePlace>(bits >> kIndexBits); }
    SERVING_PAGE_RULE std::uint32_t index() const { return bits & kIndexMask; }
    /** @return Whether a kernel may read the entry. */
    SERVING_PAGE_RULE bool readable() const { return place() == PagePlace::Resident; }
};
static_assert(sizeof(PageEntry) == 4);

struct FrameRecord
{
    std::uint32_t holders;  ///< Requests and kept prefixes that refer to the frame.
    std::uint32_t assigned; ///< The frame is not on the free list.
    std::uint32_t kept;     ///< The prefix index is one of the holders.
};

/** @brief Device addresses and sizes of one page class. All arrays exist before capture. */
struct PagePool
{
    FrameRecord *frames;
    std::uint32_t *free_frames; ///< A stack; the first @c free_count are free.
    PageEntry *table;           ///< requests x pages_per_request.
    std::uint32_t *rows;        ///< Visible rows by request.
    std::uint32_t frame_count, requests, pages_per_request, page_rows;
    std::uint32_t free_count;
    std::uint32_t refused;      ///< Operations against these rules; none of them changed anything else. The window ends as failed.
    std::uint32_t idle;         ///< Frames that only the prefix index holds. They can be freed at any time.
    std::uint32_t reserved;
};

SERVING_PAGE_RULE PageEntry &entryOf(PagePool &p, std::uint32_t request, std::uint32_t page)
{
    return p.table[static_cast<std::uint64_t>(request) * p.pages_per_request + page];
}
SERVING_PAGE_RULE std::uint32_t pagesFor(const PagePool &p, std::uint32_t rows) { return (rows + p.page_rows - 1u) / p.page_rows; }

SERVING_PAGE_RULE void freeIfUnused(PagePool &p, std::uint32_t frame)
{
    FrameRecord &f = p.frames[frame];
    if (!f.assigned || f.holders) return;
    f.assigned = 0;
    p.free_frames[p.free_count++] = frame;
}

/** @brief Take a free frame for one holder. The caller has checked free_count. */
SERVING_PAGE_RULE std::uint32_t assignFrame(PagePool &p)
{
    const std::uint32_t frame = p.free_frames[--p.free_count];
    p.frames[frame] = {1u, 1u, 0u};
    return frame;
}
SERVING_PAGE_RULE void addHolder(PagePool &p, std::uint32_t frame)
{
    FrameRecord &f = p.frames[frame];
    if (f.kept && f.holders == 1u) --p.idle;
    ++f.holders;
}
SERVING_PAGE_RULE void dropHolder(PagePool &p, std::uint32_t frame)
{
    FrameRecord &f = p.frames[frame];
    --f.holders;
    if (f.kept && f.holders == 1u) ++p.idle;
    freeIfUnused(p, frame);
}

/** @brief What an append of @p rows rows needs. */
struct AppendNeed
{
    std::uint32_t frames;
    bool shared; ///< Somebody else holds the page that it would write to. The rules never lead there.
    bool fits;
};
SERVING_PAGE_RULE AppendNeed appendNeed(PagePool &p, std::uint32_t request, std::uint32_t rows)
{
    const std::uint32_t have = p.rows[request], pages = pagesFor(p, have);
    AppendNeed need{0u, false, false};
    if (!rows || have + rows < have || have + rows > p.pages_per_request * p.page_rows) return need;
    need.frames = pagesFor(p, have + rows) - pages;
    if (have % p.page_rows)
    {
        const PageEntry tail = entryOf(p, request, pages - 1u);
        if (!tail.readable()) return need;
        need.shared = p.frames[tail.index()].holders > 1u;
    }
    need.fits = !need.shared && need.frames <= p.free_count;
    return need;
}

/** @brief Grant all frames of an append or none. The rows become visible with commitAppend(). */
SERVING_PAGE_RULE bool grantAppend(PagePool &p, std::uint32_t request, std::uint32_t rows)
{
    const AppendNeed need = appendNeed(p, request, rows);
    p.refused += need.shared;
    if (!need.fits) return false;
    const std::uint32_t have = p.rows[request];
    for (std::uint32_t page = pagesFor(p, have); page < pagesFor(p, have + rows); ++page)
        entryOf(p, request, page) = PageEntry::make(PagePlace::Resident, assignFrame(p));
    return true;
}
SERVING_PAGE_RULE void commitAppend(PagePool &p, std::uint32_t request, std::uint32_t rows) { p.rows[request] += rows; }

/** @brief Forget the rows after @p rows, for rejected drafts and at the end of a request. */
SERVING_PAGE_RULE void truncate(PagePool &p, std::uint32_t request, std::uint32_t rows)
{
    if (rows >= p.rows[request]) return;
    for (std::uint32_t page = pagesFor(p, rows); page < pagesFor(p, p.rows[request]); ++page)
    {
        PageEntry &entry = entryOf(p, request, page);
        if (entry.readable()) dropHolder(p, entry.index());
        entry = {0u};
    }
    p.rows[request] = rows;
}
} // namespace llaminar2::serving_pages
