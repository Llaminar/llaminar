/**
 * @file PooledPages.h
 * @brief The KV pages of requests and prompts across the page classes of a pool.
 *
 * Without MTP there is one class, the main history. With MTP the predictor
 * reads a second one, the shifted history: its row i pairs the main hidden
 * state of token i with token i + 1. A request or a prompt has page p of both or
 * of neither, so everything outside this file counts, shares, moves and drops
 * one kind of page.
 *
 * Rows. At rest a request with M main rows has M - 1 shifted rows; the hidden
 * state of its last token waits for the next one. A prompt of R tokens keeps R
 * and R - 1. A prefix of B rows taken from either has B of both, which needs
 * token B to be equal too: its last pair contains that token. No hidden state
 * waits then, because every pair up to there exists.
 *
 * A model whose predictor also sees a pair of a zero hidden state and token 0
 * pairs token i with the state before it: row i needs token i only. Then every
 * history has as many shifted as main rows, and the hidden state that waits is
 * saved with the other fixed-size state of the seat, because such a model is
 * reusable only where that state was saved.
 *
 * Sharing. A page can be shared once it is full in both classes. Its shifted
 * half ends with the first token of the next page, so two histories that differ
 * exactly there share the main half only.
 *
 * Frames. The shifted pool has at least as many frames as the main pool, and
 * spare ones for halves that are not shared although the main half is. Room in
 * the main pool is therefore room for both.
 */
#pragma once

#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "planning/PagedKVInstance.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace llaminar2
{
/** @brief Rows of one history in each page class. */
struct PooledRows
{
    int main = 0;
    int shifted = 0; ///< Zero without MTP.
    bool operator==(const PooledRows &) const = default;
};

/** @brief The frames of one page. */
struct PooledFrame
{
    PhysicalPagePool::FrameHandle main;
    PhysicalPagePool::FrameHandle shifted; ///< Empty when the page has no shifted rows.
    bool operator==(const PooledFrame &) const = default;
};

/** @brief Immutable pages of one history. They outlive the request that wrote them. */
class PooledPages final
{
public:
    using Resident = PooledKVBlockForward::ResidentPrefix;
    PooledPages(Resident main, std::optional<Resident> shifted) : main_(std::move(main)), shifted_(std::move(shifted)) {}

    PooledRows rows() const noexcept { return {main_.rows(), shifted_ ? shifted_->rows() : 0}; }
    /** @return Pages that hold any row. */
    std::size_t framePages() const noexcept { return main_.framePages(); }
    PooledFrame frame(std::size_t page) const;
    /** @return The bytes of one page up to @p rows: main layers, then shifted layers. */
    std::vector<std::span<const std::byte>> pageBytes(std::size_t page, PooledRows rows) const;
    /** @return The first @p pages whole pages as a backing of their own, or empty without a free root. */
    std::optional<PooledPages> firstPages(std::size_t pages) const;

private:
    friend class PooledHistories;
    friend class PooledPagesImport;
    Resident main_;
    std::optional<Resident> shifted_;
};

/** @brief Unpublished pages behind a resident head, filled by another thread. */
class PooledPagesImport final
{
public:
    std::size_t firstPage() const noexcept { return first_page_; }
    std::size_t endPage() const noexcept { return end_page_; }
    /** @return Memory for one page, in the order of PooledPages::pageBytes(). */
    std::vector<std::span<std::byte>> pageTarget(std::size_t page);
    /** @brief Publish head and pages after every page was filled. @return Empty without a free root. */
    std::optional<PooledPages> commit();

private:
    friend class PooledHistories;
    std::shared_ptr<const PooledPages> head_;
    std::size_t first_page_ = 0, end_page_ = 0;
    std::optional<PooledKVBlockForward::ResidentImport> main_;
    std::optional<PooledKVBlockForward::ResidentImport> shifted_; ///< Absent when the head has every shifted row.
};

/** @brief The seats of a pool in every page class. Slot s names the same request in each. */
class PooledHistories final
{
public:
    /** @param shifted The MTP-shifted instance, or null without MTP. */
    PooledHistories(PagedKVInstance &main, PagedKVInstance *shifted) : main_(main), shifted_(shifted) {}

    bool mtp() const noexcept { return shifted_ != nullptr; }
    PagedKVInstance &main() const noexcept { return main_; }
    std::size_t seats() const noexcept { return main_.forwardSeatCount(); }
    PooledKVBlockForward &seat(std::size_t slot) const { return main_.forwardSeat(slot); }
    /** @return The predictor's seat, or null without MTP. */
    PooledKVBlockForward *shiftedSeat(std::size_t slot) const { return shifted_ ? &shifted_->forwardSeat(slot) : nullptr; }

    /** @brief The shifted row of a token does not need the next token. Set before the first request. */
    void setZeroStart() noexcept { zero_start_ = true; }
    /** @return Whether the last pair of a prefix contains the token behind the prefix. */
    bool pairsNeedSuccessor() const noexcept { return shifted_ && !zero_start_; }

    /** @return What a complete prompt of @p tokens tokens keeps. */
    PooledRows promptRows(int tokens) const noexcept { return {tokens, shifted_ ? tokens - !zero_start_ : 0}; }
    /** @return What a prefix of @p rows rows takes from a longer history. */
    PooledRows prefixRows(int rows) const noexcept { return {rows, shifted_ ? rows : 0}; }
    /** @return Committed rows of a seat. */
    PooledRows rows(std::size_t slot) const;
    /** @return The frames of one committed page of a seat. */
    PooledFrame frame(std::size_t slot, std::size_t page) const;
    /** @return Leading pages of a history with @p rows that are full in every class. Only they can be shared. */
    std::size_t wholePages(PooledRows rows) const noexcept;
    /** @return Bytes of one page of a history with @p rows. */
    std::size_t pageBytes(std::size_t page, PooledRows rows) const noexcept;
    /** @return Bytes of a full page. */
    std::size_t frameBytes() const noexcept;

    void open(std::size_t slot, std::uint64_t request);
    void clear(std::size_t slot) noexcept;
    /** @brief Keep rows of a seat beside the request. A partly used last page is copied. */
    std::optional<PooledPages> retain(std::size_t slot, PooledRows rows) const;
    /** @brief Move all rows out of a seat. The request stays open with none. */
    PooledPages detach(std::size_t slot);
    /** @brief Give an empty seat rows of a backing or of another seat. A partly used last page is copied.
     * @return False when a frame or a root is missing; the seat is then empty. */
    bool attach(std::size_t slot, const PooledPages &source, PooledRows rows);
    bool attach(std::size_t slot, std::size_t peer, PooledRows rows);
    /** @brief Take frames for the pages that follow @p head up to @p rows. @return Empty without room. */
    std::optional<PooledPagesImport> import(std::shared_ptr<const PooledPages> head, PooledRows rows) const;

private:
    bool attached(std::size_t slot, bool main, PooledRows rows, const auto &attach_shifted);

    PagedKVInstance &main_;
    PagedKVInstance *const shifted_;
    bool zero_start_ = false;
};
} // namespace llaminar2
