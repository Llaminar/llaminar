/**
 * @file DeepSeekV4PagedEntries.h
 * @brief Where a compressed row or an index key of a serving request lies.
 *
 * The pool of a layer grows with the context, so a request keeps it in pages. A kernel asks for entry k of a seat and gets
 * its address through the page table of the session. State with a fixed size (raw window, compressor carry) has a bank with
 * a place for each seat and needs the seat only.
 *
 * Which seat a row belongs to is device data: one captured body serves whatever requests the window has planned.
 */
#pragma once

#include "kernels/common/ServingPageRules.h"

#include <bit>
#include <cstddef>
#include <cstdint>

namespace llaminar2::deepseek4
{
/** @brief One section of the pages of a session: the compressed rows of one layer, or its index keys. */
struct PagedEntries
{
    std::uint8_t *section = nullptr;               ///< Of frame zero.
    const serving_pages::PageEntry *table = nullptr; ///< seats x pages_per_request.
    std::uint64_t frame_bytes = 0;
    std::uint32_t pages_per_request = 0;
    std::uint32_t entry_bytes = 0;
    std::uint32_t shift = 0;                       ///< A page has 2^shift entries.

    /**
     * @param page_tokens Tokens of a page. @param ratio Tokens of one entry.
     * @return The binding, or one without a table if a page would not have a power of two of entries.
     */
    static PagedEntries of(std::uint8_t *frames, std::uint64_t section_offset, std::uint64_t frame_bytes, const serving_pages::PageEntry *table,
                           std::uint32_t pages_per_request, std::uint32_t entry_bytes, std::uint32_t page_tokens, std::uint32_t ratio)
    {
        if (!frames || !table || !frame_bytes || !pages_per_request || !entry_bytes || !ratio || page_tokens % ratio || !std::has_single_bit(page_tokens / ratio)) return {};
        return {frames + section_offset, table, frame_bytes, pages_per_request, entry_bytes, static_cast<std::uint32_t>(std::countr_zero(page_tokens / ratio))};
    }
    /** @return Whether the entry has a frame on this card. */
    SERVING_PAGE_RULE bool readable(std::uint32_t seat, std::uint32_t entry) const
    {
        const std::uint32_t page = entry >> shift;
        return page < pages_per_request && table[std::size_t(seat) * pages_per_request + page].readable();
    }
    /** @return Address of an entry that is readable(). */
    SERVING_PAGE_RULE std::uint8_t *at(std::uint32_t seat, std::uint32_t entry) const
    {
        const auto frame = table[std::size_t(seat) * pages_per_request + (entry >> shift)].index();
        return section + std::size_t(frame) * frame_bytes + std::size_t(entry & ((1u << shift) - 1u)) * entry_bytes;
    }
    /** @return Address of an entry, loading its page-table record once and trapping if unmapped. */
    SERVING_PAGE_RULE std::uint8_t *atChecked(std::uint32_t seat, std::uint32_t entry) const
    {
        const std::uint32_t page = entry >> shift;
#if defined(__CUDA_ARCH__)
        // Single-basic-block predicated PTX traps preserve straight-line register allocation
        // inside 128-reg Hopper fused-Wo kernels while trapping before any out-of-range read.
        asm volatile("{ .reg .pred p; setp.ge.u32 p, %0, %1; @p trap; }" :: "r"(page), "r"(pages_per_request));
        const std::uint32_t raw = table[std::size_t(seat) * pages_per_request + page].bits;
        asm volatile("{ .reg .pred p; setp.ne.u32 p, %0, %1; @p trap; }"
            :: "r"(raw >> serving_pages::PageEntry::kIndexBits),
               "n"(static_cast<std::uint32_t>(serving_pages::PagePlace::Resident)));
        const std::uint32_t frame = raw & serving_pages::PageEntry::kIndexMask;
        return section + std::size_t(frame) * frame_bytes + std::size_t(entry & ((1u << shift) - 1u)) * entry_bytes;
#else
        const serving_pages::PageEntry e =
            page < pages_per_request ? table[std::size_t(seat) * pages_per_request + page] : serving_pages::PageEntry{};
        if (!e.readable())
        {
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_trap();
#endif
        }
        return section + std::size_t(e.index()) * frame_bytes + std::size_t(entry & ((1u << shift) - 1u)) * entry_bytes;
#endif
    }
};

/**
 * @brief State of the one request whose prompt piece a kernel computes, or nothing.
 *
 * Without a seat the pointers beside it name the state of the only request, as one block. With a seat they name a bank with a place for each
 * seat, and the pool lies in pages. The seat is device data, so a captured kernel serves whichever request the window has planned.
 */
struct PieceSeat
{
    const std::uint32_t *seat = nullptr;
    PagedEntries entries{};
    /** @return Address of pool entry @p k. @param pool, bytes The pool in one block and its entry size. */
    template <class Byte> SERVING_PAGE_RULE Byte *entry(Byte *pool, std::uint32_t k, std::size_t bytes) const
    {
        return seat ? static_cast<Byte *>(entries.atChecked(*seat, k)) : pool + std::size_t(k) * bytes;
    }
    /** @return Address of pool entry @p k after the caller validated every page in range upfront. */
    template <class Byte> SERVING_PAGE_RULE Byte *entryValidated(Byte *pool, std::uint32_t k, std::size_t bytes) const
    {
        return seat ? static_cast<Byte *>(entries.at(*seat, k)) : pool + std::size_t(k) * bytes;
    }
    /** @return Elements in front of the place of the request in a bank with @p each elements for a seat. */
    SERVING_PAGE_RULE std::size_t skip(std::size_t each) const { return seat ? std::size_t(*seat) * each : 0u; }
};

/** @brief State of the requests of a serving session, for one layer on one card. Which seat a row computes is device data. */
struct PreAttentionSeats
{
    /** @brief One compressor: its carry with a place for each seat, and its entries in the pages. */
    struct Compressor
    {
        float *kv = nullptr, *score = nullptr;
        PagedEntries entries{};
    };
    const std::uint32_t *seat = nullptr;   ///< Of each request (indexed by row / width).
    std::uint8_t *ring = nullptr;          ///< seats x window x entry.
    Compressor attention{}, indexer{};     ///< Unused ones are empty.

    /** @brief The view of a prompt kernel. Its rows belong to one request, so @c seat has one word. */
    PieceSeat piece(const Compressor &of) const { return {seat, of.entries}; }
    PieceSeat pieceRing() const { return {seat, {}}; }
    /** @brief Give every address and size that a captured kernel embeds to @p mix. */
    template <class Mix> void identify(const Mix &mix) const
    {
        const auto address = [&](const void *p) { mix(static_cast<std::uint64_t>(reinterpret_cast<std::uintptr_t>(p))); };
        address(seat); address(ring);
        for (const auto *c : {&attention, &indexer})
        {
            address(c->kv); address(c->score); address(c->entries.section); address(c->entries.table);
            mix(c->entries.frame_bytes); mix(c->entries.pages_per_request); mix(c->entries.entry_bytes); mix(c->entries.shift);
        }
    }
};
} // namespace llaminar2::deepseek4
