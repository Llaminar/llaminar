/**
 * @file ServingPrefixRules.h
 * @brief The prefix index of a GPU page pool: which pages stay after their request, who finds them, what leaves first.
 *
 * The index has one entry for each frame, so it cannot grow beyond the pool. An entry describes a full page of a prompt:
 * its tokens, the entry of the page before it, and what separates it from equal tokens of another trust domain. A kept
 * page has the index as one of its holders. Entries form trees; a page is found from the first page on, and it is given
 * up only after all pages behind it.
 *
 * Keys are chained hashes that the host computes with the prompt. They only find candidates: a page is shared
 * after its tokens, its domain and its parent were compared.
 */
#pragma once

#include "kernels/common/ServingPageRules.h"

#include <cstdint>

namespace llaminar2::serving_pages
{
inline constexpr std::uint32_t kNoEntry = 0u; ///< Entries are named by frame + 1, so zeroed memory is an empty index.

struct KeptPage
{
    std::uint64_t key, domain;
    std::uint64_t used;        ///< Clock of the last request that attached the page or kept it.
    std::uint32_t parent;      ///< Entry of the page before, or kNoEntry for the first one.
    std::uint32_t children;    ///< Kept pages behind this one.
    std::uint32_t next;        ///< In the bucket.
    std::uint32_t depth;       ///< Number of the page in its prompts.
    std::uint32_t checkpoint;  ///< Slot + 1 of the recurrent state after this page, or zero.
    std::uint32_t reserved;
    std::uint64_t restored;    ///< Clock when the checkpoint was saved or last used. Longer prefixes pass by without using it.
};
struct PrefixIndex
{
    KeptPage *page;            ///< frame_count entries.
    std::int32_t *tokens;      ///< frame_count x page_rows.
    std::uint32_t *bucket;     ///< Entry at the head of each chain.
    std::uint32_t buckets;     ///< A power of two; zero turns reuse off.
    std::uint32_t kept;
    std::uint64_t clock;
    /**
     * Recurrent state cannot be computed from pages. A model that has it can start a prompt only where a complete
     * state was saved. Each slot of the checkpoint bank belongs to one entry.
     */
    std::uint32_t *slot;       ///< Entry of each slot, or kNoEntry.
    std::uint32_t slots;
    bool needs_checkpoint;
};
/** @brief The chained key of a page. The host uses the same function for prompts. */
SERVING_PAGE_RULE std::uint64_t pageKey(std::uint64_t before, const std::int32_t *tokens, std::uint32_t count)
{
    std::uint64_t h = before ^ 0x9e3779b97f4a7c15ull;
    for (std::uint32_t i = 0; i < count; ++i)
    {
        h = (h ^ static_cast<std::uint32_t>(tokens[i])) * 0xff51afd7ed558ccdull;
        h ^= h >> 32;
    }
    return h;
}

/** @return The entry of a page, or kNoEntry. */
SERVING_PAGE_RULE std::uint32_t findPage(const PagePool &p, const PrefixIndex &x, std::uint64_t domain, std::uint32_t parent, std::uint64_t key, const std::int32_t *tokens)
{
    if (!x.buckets) return kNoEntry;
    for (std::uint32_t entry = x.bucket[key & (x.buckets - 1u)]; entry; entry = x.page[entry - 1u].next)
    {
        const KeptPage &page = x.page[entry - 1u];
        if (page.key != key || page.domain != domain || page.parent != parent) continue;
        const std::int32_t *known = x.tokens + static_cast<std::uint64_t>(entry - 1u) * p.page_rows;
        std::uint32_t same = 0u;
        while (same < p.page_rows && known[same] == tokens[same]) ++same;
        if (same == p.page_rows) return entry;
    }
    return kNoEntry;
}
/**
 * @brief Keep a full page that a request has just computed.
 * @param parent Entry of the page before it in this prompt.
 * @return The entry for this page: an equal one that was kept before, or the new one.
 */
SERVING_PAGE_RULE std::uint32_t keepPage(PagePool &p, PrefixIndex &x, std::uint64_t domain, std::uint32_t parent, std::uint64_t key, const std::int32_t *tokens, std::uint32_t frame)
{
    if (!x.buckets) return kNoEntry;
    if (const std::uint32_t known = findPage(p, x, domain, parent, key, tokens)) { x.page[known - 1u].used = ++x.clock; return known; }
    if (p.frames[frame].kept) { ++p.refused; return kNoEntry; } // A frame has one content for its whole life.
    std::uint32_t &head = x.bucket[key & (x.buckets - 1u)];
    x.page[frame] = {key, domain, ++x.clock, parent, 0u, head, parent ? x.page[parent - 1u].depth + 1u : 0u, 0u, 0u, 0u};
    head = frame + 1u;
    if (parent) ++x.page[parent - 1u].children;
    for (std::uint32_t i = 0; i < p.page_rows; ++i) x.tokens[static_cast<std::uint64_t>(frame) * p.page_rows + i] = tokens[i];
    addHolder(p, frame);
    p.frames[frame].kept = 1u;
    ++x.kept;
    return frame + 1u;
}
/** @brief Take a page that nobody but the index holds out of it; its frame becomes free. */
SERVING_PAGE_RULE bool forgetPage(PagePool &p, PrefixIndex &x, std::uint32_t frame)
{
    KeptPage &page = x.page[frame];
    if (!p.frames[frame].kept || p.frames[frame].holders != 1u || p.frames[frame].readers || page.children) { ++p.refused; return false; }
    std::uint32_t *link = &x.bucket[page.key & (x.buckets - 1u)];
    while (*link != frame + 1u) link = &x.page[*link - 1u].next;
    *link = page.next;
    if (page.parent) --x.page[page.parent - 1u].children;
    if (page.checkpoint) x.slot[page.checkpoint - 1u] = kNoEntry;
    --p.idle;
    p.frames[frame].kept = 0u;
    page = KeptPage{};
    --x.kept;
    dropHolder(p, frame);
    return true;
}
/**
 * @brief Free kept pages until @p frames are free.
 *
 * The page that was used longest ago goes first, and of equally old ones the deepest, so a prefix loses its end first.
 * Pages of running requests are never touched: their requests hold them, and with them every page before.
 */
SERVING_PAGE_RULE bool reclaim(PagePool &p, PrefixIndex &x, std::uint32_t frames)
{
    while (p.free_count < frames && p.idle)
    {
        std::uint32_t oldest = p.frame_count;
        for (std::uint32_t frame = 0; frame < p.frame_count; ++frame)
        {
            const FrameRecord &f = p.frames[frame];
            if (!f.kept || f.holders != 1u || f.readers || x.page[frame].children) continue;
            if (oldest == p.frame_count || x.page[frame].used < x.page[oldest].used ||
                (x.page[frame].used == x.page[oldest].used && x.page[frame].depth > x.page[oldest].depth)) oldest = frame;
        }
        if (oldest == p.frame_count || !forgetPage(p, x, oldest)) return false; // Readers hold the rest for now.
    }
    return p.free_count >= frames;
}
/**
 * @brief Take a slot for the state after a kept page.
 * @return Slot + 1, or zero if the page has a checkpoint already or no slot exists. The one used longest ago is given up.
 */
SERVING_PAGE_RULE std::uint32_t takeCheckpoint(PrefixIndex &x, std::uint32_t entry)
{
    KeptPage &page = x.page[entry - 1u];
    if (page.checkpoint || !x.slots) return 0u;
    std::uint32_t best = 0u;
    for (std::uint32_t slot = 0; slot < x.slots; ++slot)
    {
        if (!x.slot[slot]) { best = slot; break; }
        if (x.page[x.slot[slot] - 1u].restored < x.page[x.slot[best] - 1u].restored) best = slot;
    }
    if (x.slot[best]) x.page[x.slot[best] - 1u].checkpoint = 0u;
    x.slot[best] = entry;
    page.restored = x.clock;
    return page.checkpoint = best + 1u;
}
/** @brief Mark a page as used and hold it for a request that starts with it. The first page comes first. */
SERVING_PAGE_RULE bool attachPage(PagePool &p, PrefixIndex &x, std::uint32_t request, std::uint32_t entry)
{
    const std::uint32_t frame = entry - 1u, page = p.rows[request] / p.page_rows;
    if (!entry || p.rows[request] % p.page_rows || page >= p.pages_per_request || x.page[frame].depth != page) { ++p.refused; return false; }
    x.page[frame].used = x.clock;
    entryOf(p, request, page) = PageEntry::make(PagePlace::Resident, frame);
    addHolder(p, frame);
    p.rows[request] += p.page_rows;
    return true;
}
} // namespace llaminar2::serving_pages
