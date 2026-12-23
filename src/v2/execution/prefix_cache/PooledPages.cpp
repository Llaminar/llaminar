/**
 * @file PooledPages.cpp
 * @brief Pages that exist in every page class of a pool or in none.
 */
#include "execution/prefix_cache/PooledPages.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
/** @return Rows of a history that lie in one page. */
std::size_t rowsIn(std::size_t page, int rows, int page_tokens) noexcept
{
    const auto first = page * static_cast<std::size_t>(page_tokens);
    return std::min(static_cast<std::size_t>(rows) - std::min(first, static_cast<std::size_t>(rows)),
        static_cast<std::size_t>(page_tokens));
}

std::size_t bytesIn(const PagedKVInstance &instance, std::size_t page, int rows) noexcept
{
    const int page_tokens = instance.table().tableGeometry().page_tokens;
    return instance.pool().geometry().frame_bytes / static_cast<std::size_t>(page_tokens) * rowsIn(page, rows, page_tokens);
}

template <typename Byte> void append(std::vector<std::span<Byte>> &pieces, std::vector<std::span<Byte>> more)
{
    pieces.insert(pieces.end(), more.begin(), more.end());
}
} // namespace

// ---------------------------------------------------------------------------
// Pages
// ---------------------------------------------------------------------------

PooledFrame PooledPages::frame(std::size_t page) const
{
    return {main_.frame(page), shifted_ && page < shifted_->framePages() ? shifted_->frame(page) : PhysicalPagePool::FrameHandle{}};
}

std::vector<std::span<const std::byte>> PooledPages::pageBytes(std::size_t page, PooledRows rows) const
{
    const int page_tokens = main_.pageTokens();
    auto pieces = main_.pageBytes(page, static_cast<int>(rowsIn(page, rows.main, page_tokens)));
    if (const auto shifted = rowsIn(page, rows.shifted, page_tokens))
        append(pieces, shifted_.value().pageBytes(page, static_cast<int>(shifted)));
    return pieces;
}

std::optional<PooledPages> PooledPages::firstPages(std::size_t pages) const
{
    auto main = main_.firstPages(pages);
    if (!main) return std::nullopt;
    if (!shifted_) return PooledPages(std::move(*main), std::nullopt);
    auto shifted = shifted_->firstPages(pages);
    if (!shifted) return std::nullopt;
    return PooledPages(std::move(*main), std::move(shifted));
}

std::vector<std::span<std::byte>> PooledPagesImport::pageTarget(std::size_t page)
{
    auto pieces = main_->pageTarget(page);
    if (shifted_ && page < shifted_->endPage()) append(pieces, shifted_->pageTarget(page));
    return pieces;
}

std::optional<PooledPages> PooledPagesImport::commit()
{
    auto main = main_->commit();
    if (!main) return std::nullopt;
    if (!shifted_ && (!head_ || !head_->shifted_)) return PooledPages(std::move(*main), std::nullopt);
    auto shifted = shifted_ ? shifted_->commit() : head_->shifted_->firstPages(first_page_);
    if (!shifted) return std::nullopt;
    return PooledPages(std::move(*main), std::move(shifted));
}

// ---------------------------------------------------------------------------
// Seats
// ---------------------------------------------------------------------------

PooledRows PooledHistories::rows(std::size_t slot) const
{
    return {seat(slot).position(), shifted_ ? shiftedSeat(slot)->position() : 0};
}

PooledFrame PooledHistories::frame(std::size_t slot, std::size_t page) const
{
    const auto &main = seat(slot).publication().snapshot;
    PooledFrame frame{main.pageAt(page)->frameIdentity(), {}};
    if (const auto *other = shiftedSeat(slot); other && other->publication().live() && page < other->publication().snapshot.pageCount())
        frame.shifted = other->publication().snapshot.pageAt(page)->frameIdentity();
    return frame;
}

std::size_t PooledHistories::wholePages(PooledRows rows) const noexcept
{
    const int full = shifted_ ? std::min(rows.main, rows.shifted) : rows.main;
    return static_cast<std::size_t>(full / main_.table().tableGeometry().page_tokens);
}

std::size_t PooledHistories::pageBytes(std::size_t page, PooledRows rows) const noexcept
{
    return bytesIn(main_, page, rows.main) + (shifted_ ? bytesIn(*shifted_, page, rows.shifted) : 0);
}

std::size_t PooledHistories::frameBytes() const noexcept
{
    return main_.pool().geometry().frame_bytes + (shifted_ ? shifted_->pool().geometry().frame_bytes : 0);
}

void PooledHistories::open(std::size_t slot, std::uint64_t request)
{
    seat(slot).open(request);
    if (shifted_) shiftedSeat(slot)->open(request);
}

void PooledHistories::clear(std::size_t slot) noexcept
{
    seat(slot).clear();
    if (shifted_) shiftedSeat(slot)->clear();
}

std::optional<PooledPages> PooledHistories::retain(std::size_t slot, PooledRows rows) const
{
    auto main = seat(slot).retainResidentPrefix(rows.main);
    if (!main) return std::nullopt;
    if (!rows.shifted) return PooledPages(std::move(*main), std::nullopt);
    auto shifted = shiftedSeat(slot)->retainResidentPrefix(rows.shifted);
    if (!shifted) return std::nullopt;
    return PooledPages(std::move(*main), std::move(shifted));
}

PooledPages PooledHistories::detach(std::size_t slot)
{
    auto main = seat(slot).detach();
    if (!shifted_ || !shiftedSeat(slot)->position()) return PooledPages(std::move(main), std::nullopt);
    return PooledPages(std::move(main), shiftedSeat(slot)->detach());
}

bool PooledHistories::attached(std::size_t slot, bool main, PooledRows rows, const auto &attach_shifted)
{
    if (main && (!rows.shifted || attach_shifted())) return true;
    // A request never keeps one half of its history.
    const auto request = seat(slot).requestId();
    clear(slot);
    open(slot, request);
    return false;
}

bool PooledHistories::attach(std::size_t slot, const PooledPages &source, PooledRows rows)
{
    return attached(slot, seat(slot).attachPrefix(source.main_, rows.main), rows,
        [&] { return source.shifted_ && shiftedSeat(slot)->attachPrefix(*source.shifted_, rows.shifted); });
}

bool PooledHistories::attach(std::size_t slot, std::size_t peer, PooledRows rows)
{
    return attached(slot, seat(slot).attachPrefix(seat(peer), rows.main), rows,
        [&] { return shiftedSeat(slot)->attachPrefix(*shiftedSeat(peer), rows.shifted); });
}

std::optional<PooledPagesImport> PooledHistories::import(std::shared_ptr<const PooledPages> head, PooledRows rows) const
{
    // The parts of a head live as long as the head itself.
    const auto part = [&](const PooledPages::Resident *resident) {
        return resident ? std::shared_ptr<const PooledPages::Resident>(head, resident) : nullptr;
    };
    PooledPagesImport import;
    import.main_ = seat(0).importResident(part(head ? &head->main_ : nullptr), rows.main);
    if (!import.main_) return std::nullopt;
    import.first_page_ = import.main_->firstPage();
    import.end_page_ = import.main_->endPage();
    const auto *resident = head && head->shifted_ ? &*head->shifted_ : nullptr;
    if (rows.shifted > (resident ? resident->rows() : 0))
    {
        import.shifted_ = shiftedSeat(0)->importResident(part(resident), rows.shifted);
        if (!import.shifted_) return std::nullopt;
    }
    import.head_ = std::move(head);
    return import;
}
} // namespace llaminar2
