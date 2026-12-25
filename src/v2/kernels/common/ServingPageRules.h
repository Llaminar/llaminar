/**
 * @file ServingPageRules.h
 * @brief Rules of a page pool that a GPU owns, written once for the device and for host replay.
 *
 * A frame holds one page of every attention layer. One table per page class maps
 * the pages of each request to frames. The controller of a captured step runs
 * these rules on device memory. A test runs the same code on host memory and
 * compares the state byte for byte.
 *
 * A frame returns to the free list when its last reference and its last reader
 * are gone. A reader that outlives a step holds the frame itself, by index and
 * serial, never a table position. Copy on write can therefore replace a table
 * entry while an older reader still uses the old frame.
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

/** @brief One incarnation of a frame. Serials only grow and are never reused. */
struct FrameName
{
    std::uint64_t serial;
    std::uint32_t frame;
    std::uint32_t reserved;
};

struct FrameRecord
{
    std::uint64_t serial;   ///< Incarnation; zero before the first use.
    std::uint32_t holders;  ///< Requests and kept prefixes that refer to the frame.
    std::uint32_t readers;  ///< Registered readers that outlive a step.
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
    std::uint32_t refused;      ///< Stale or malformed operations; none of them changed anything else.
    std::uint64_t next_serial;
    std::uint32_t idle;         ///< Frames that only the prefix index holds. They can be freed at any time.
    std::uint32_t reserved;
};

/** @brief A copy that has to run before the writer appends. */
struct PageCopy { std::uint32_t from, to, rows; };

SERVING_PAGE_RULE PageEntry &entryOf(PagePool &p, std::uint32_t request, std::uint32_t page)
{
    return p.table[static_cast<std::uint64_t>(request) * p.pages_per_request + page];
}
SERVING_PAGE_RULE std::uint32_t pagesFor(const PagePool &p, std::uint32_t rows) { return (rows + p.page_rows - 1u) / p.page_rows; }

SERVING_PAGE_RULE void freeIfUnused(PagePool &p, std::uint32_t frame)
{
    FrameRecord &f = p.frames[frame];
    if (!f.assigned || f.holders || f.readers) return;
    f.assigned = 0;
    p.free_frames[p.free_count++] = frame;
}

/** @brief Take a free frame for one holder. The caller has checked free_count. */
SERVING_PAGE_RULE std::uint32_t assignFrame(PagePool &p)
{
    const std::uint32_t frame = p.free_frames[--p.free_count];
    p.frames[frame] = {++p.next_serial, 1u, 0u, 1u, 0u};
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
SERVING_PAGE_RULE FrameName nameOf(const PagePool &p, std::uint32_t frame) { return {p.frames[frame].serial, frame, 0u}; }
SERVING_PAGE_RULE bool names(const PagePool &p, FrameName n)
{
    return n.frame < p.frame_count && n.serial && p.frames[n.frame].assigned && p.frames[n.frame].serial == n.serial;
}

/** @brief Register a reader that outlives the step. @return False for another incarnation. */
SERVING_PAGE_RULE bool beginRead(PagePool &p, FrameName n)
{
    if (!names(p, n)) { ++p.refused; return false; }
    ++p.frames[n.frame].readers;
    return true;
}
SERVING_PAGE_RULE bool endRead(PagePool &p, FrameName n)
{
    if (!names(p, n) || !p.frames[n.frame].readers) { ++p.refused; return false; }
    --p.frames[n.frame].readers;
    freeIfUnused(p, n.frame);
    return true;
}

/** @brief What an append of @p rows rows needs: new frames, one of them for a copy of a shared tail. */
struct AppendNeed { std::uint32_t frames; bool copies_tail, fits; };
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
        const FrameRecord &f = p.frames[tail.index()];
        need.copies_tail = f.holders > 1u || f.readers; // Another holder or a reader keeps the original.
        need.frames += need.copies_tail;
    }
    need.fits = need.frames <= p.free_count;
    return need;
}

/** @brief Grant all frames of an append or none. The rows become visible with commitAppend(). */
SERVING_PAGE_RULE bool grantAppend(PagePool &p, std::uint32_t request, std::uint32_t rows, PageCopy &copy)
{
    copy = {0u, 0u, 0u};
    const AppendNeed need = appendNeed(p, request, rows);
    if (!need.fits) return false;
    const std::uint32_t have = p.rows[request], pages = pagesFor(p, have);
    if (need.copies_tail)
    {
        PageEntry &tail = entryOf(p, request, pages - 1u);
        copy = {tail.index(), assignFrame(p), have % p.page_rows};
        tail = PageEntry::make(PagePlace::Resident, copy.to);
        // The source keeps its holder until the copy has run: commitAppend() drops it.
    }
    for (std::uint32_t page = pages; page < pagesFor(p, have + rows); ++page)
        entryOf(p, request, page) = PageEntry::make(PagePlace::Resident, assignFrame(p));
    return true;
}
SERVING_PAGE_RULE void commitAppend(PagePool &p, std::uint32_t request, std::uint32_t rows, const PageCopy &copy)
{
    if (copy.rows) dropHolder(p, copy.from);
    p.rows[request] += rows;
}

/** @brief Let an empty request start with the first @p rows rows of another history. Copies nothing. */
SERVING_PAGE_RULE bool attachPrefix(PagePool &p, std::uint32_t request, const PageEntry *pages, std::uint32_t rows)
{
    const std::uint32_t count = pagesFor(p, rows);
    if (p.rows[request] || count > p.pages_per_request) { ++p.refused; return false; }
    for (std::uint32_t page = 0; page < count; ++page)
        if (!pages[page].readable()) { ++p.refused; return false; }
    for (std::uint32_t page = 0; page < count; ++page)
    {
        entryOf(p, request, page) = pages[page];
        addHolder(p, pages[page].index());
    }
    p.rows[request] = rows;
    return true;
}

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
