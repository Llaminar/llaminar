/**
 * @file CPUFP32PagedKVView.h
 * @brief Direct FP32 page operands for the first native pooled-attention witness.
 *
 * Each immutable page retains its PMA byte publication. Logical token order is
 * given by the borrowed page table, never a physical frame stride. A token
 * stores its complete local K row followed by its local V row; page padding is
 * not readable payload. No contiguous history is allocated or reconstructed.
 * This private CPU operand seam is not a common GPU/quantized ABI or a serving
 * capability. Callers must retain the page table through the native operation.
 */
#pragma once
#include "planning/PhysicalPagePool.h"
#include "kernels/kvcache/KVStorageLayout.h"
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
/** @brief One immutable native FP32 K/V page and its exact live token extent. */
class CPUFP32KVPage final
{
public:
    /**
     * @brief Adopt completed bytes as native FP32 token-major K/V operands.
     * @param publication Exact retained PMA content/version, not an arbitrary pointer.
     * @param heads Actual local KV head count.
     * @param dimension Coordinates per head.
     * @throws std::invalid_argument For padding/non-token extents or misalignment.
     */
    CPUFP32KVPage(PhysicalPagePool::CommittedPage publication, int heads, int dimension)
        : kind_(Kind::Private), publication_(std::move(publication)), heads_(heads), dimension_(dimension)
    {
        adoptRows(publication_.read());
        // The retained immutable publication prevents mutation/reuse. Cache
        // these checked addresses once; a dot-product never reopens ownership.
    }
    /** @brief Transfer the publication and revoke every moved-from pointer/extent. */
    CPUFP32KVPage(CPUFP32KVPage &&other) noexcept
        : kind_(std::exchange(other.kind_, Kind::Empty)),
          publication_(std::move(other.publication_)), shared_(std::move(other.shared_)),
          data_(std::exchange(other.data_, nullptr)),
          row_width_(std::exchange(other.row_width_, 0)), heads_(std::exchange(other.heads_, 0)),
          dimension_(std::exchange(other.dimension_, 0)), rows_(std::exchange(other.rows_, 0)) {}
    /** @brief Retire the previous publication before adopting a new page owner. */
    CPUFP32KVPage &operator=(CPUFP32KVPage &&other) noexcept
    {
        if (this != &other)
        {
            publication_ = std::move(other.publication_);
            shared_ = std::move(other.shared_);
            kind_ = std::exchange(other.kind_, Kind::Empty);
            data_ = std::exchange(other.data_, nullptr);
            row_width_ = std::exchange(other.row_width_, 0);
            heads_ = std::exchange(other.heads_, 0);
            dimension_ = std::exchange(other.dimension_, 0);
            rows_ = std::exchange(other.rows_, 0);
        }
        return *this;
    }
    /**
     * @brief Adopt one immutable shared page reference as native FP32 operands.
     * @param shared Exact retained shared content/version, not a raw pointer.
     * @param heads Actual local KV head count.
     * @param dimension Coordinates per head.
     * @throws std::invalid_argument For padding/non-token extents or misalignment.
     */
    CPUFP32KVPage(PhysicalPagePool::SharedPage shared, int heads, int dimension)
        : kind_(Kind::Shared), shared_(std::move(shared)), heads_(heads), dimension_(dimension)
    {
        adoptRows(shared_.read());
    }
    /** @return Whether this entry backs an immutable shared page rather than a private publication. */
    bool sharedBacked() const noexcept { return kind_ == Kind::Shared; }
    /** @return The EXACT immutable content version of the publication — the
     * D4 descriptor key pairs (frame index, content version): an in-place tail
     * extension changes the content version while keeping the frame
     * incarnation, so the descriptor must refresh (never drop the appended
     * rows). */
    std::uint64_t contentVersion() const noexcept
    {
        return kind_ == Kind::Shared ? shared_.version() : publication_.version();
    }
    /** @return The EXACT frame incarnation owning this page (pool identity +
     * index + generation) — the D4 descriptor key; one descriptor per live
     * frame, publication roots reference the ordinal. */
    PhysicalPagePool::FrameHandle frameIdentity() const noexcept
    {
        return kind_ == Kind::Shared ? shared_.frameIdentity() : publication_.frameIdentity();
    }
    /**
     * @return The PRIVATE publication backing this entry, or null when the
     * entry is shared or empty. The caller must own the frame to extend it in
     * place; the returned page is its prior committed tail publication.
     */
    const PhysicalPagePool::CommittedPage *privatePublication() const noexcept
    {
        return kind_ == Kind::Private ? &publication_ : nullptr;
    }
    /**
     * @brief Borrow this page's immutable content as a shared reference.
     * @return A new logical reference; the caller retains it as long as needed.
     * @throws std::logic_error For a moved-from page.
     */
    PhysicalPagePool::SharedPage share() const
    {
        if (!data_) throw std::logic_error("Shared borrow uses an empty page");
        return kind_ == Kind::Shared ? shared_.cloneForBorrow() : publication_.share();
    }
    CPUFP32KVPage(const CPUFP32KVPage &) = delete;
    CPUFP32KVPage &operator=(const CPUFP32KVPage &) = delete;
    /** @return Original PMA issuer; table publication rejects foreign instance ownership. */
    const PhysicalMemoryAuthority *issuer() const noexcept
    {
        return kind_ == Kind::Shared ? shared_.issuer() : publication_.issuer();
    }
    /** @return Exact interleaved K/V byte bank for whole-invocation bounds/alias admission. */
    std::span<const std::byte> storage() const noexcept
    {
        return {reinterpret_cast<const std::byte *>(data_), static_cast<size_t>(rows_) * 2 * row_width_ * sizeof(float)};
    }
    /** @return Actual byte stride between native interleaved token rows. */
    size_t tokenStrideBytes() const noexcept { return 2 * row_width_ * sizeof(float); }
    /** @return Exact native geometry, independent of pool frame position. */
    int rows() const noexcept { return rows_; }
    /** @return Actual local KV heads. */
    int heads() const noexcept { return heads_; }
    /** @return Coordinates per native head. */
    int dimension() const noexcept { return dimension_; }
    /** @return A checked immutable key row inside this retained page. */
    const float *key(int row, int head) const
    {
        require(row, head);
        return data_ + static_cast<size_t>(row) * 2 * row_width_ + static_cast<size_t>(head) * dimension_;
    }
    /** @return A checked immutable value row inside this retained page. */
    const float *value(int row, int head) const
    {
        return key(row, head) + row_width_;
    }
private:
    friend class CPUFP32PagedKVTable;
    enum class Kind : std::uint8_t { Empty, Private, Shared };
    /** @brief Shared construction validates the exact native row geometry and alignment. */
    void adoptRows(std::span<const std::byte> bytes)
    {
        const auto layout = KVNativeStorageLayout::resolve(KVCacheFamily::AttentionOnly,
            heads_, dimension_, "fp32", DeviceId::cpu());
        const auto pair = layout.pagePayload(1);
        const auto stride = pair.totalBytes();
        if (!bytes.size() || bytes.size() % stride ||
            reinterpret_cast<std::uintptr_t>(bytes.data()) % alignof(float) ||
            bytes.size() / stride > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("Native FP32 shared page must expose exact aligned live K/V token rows");
        rows_ = static_cast<int>(bytes.size() / stride);
        data_ = reinterpret_cast<const float *>(bytes.data());
        row_width_ = pair.k_bytes / sizeof(float);
    }
    /** @brief Empty metadata cell, constructible only by the bounded page-table owner. */
    CPUFP32KVPage() noexcept = default;
    /** @brief Reject attempts to address another request, page padding or invalid head. */
    void require(int row, int head) const
    {
        if (!data_ || row < 0 || row >= rows_ || head < 0 || head >= heads_)
            throw std::out_of_range("Native FP32 page access exceeds its live token/head extent");
    }
    Kind kind_ = Kind::Empty;
    PhysicalPagePool::CommittedPage publication_;
    PhysicalPagePool::SharedPage shared_;
    const float *data_ = nullptr;
    size_t row_width_ = 0;
    int heads_ = 0, dimension_ = 0, rows_ = 0;
};

/** @brief Operation-borrowed logical page order; no payload copy or table allocation. */
class CPUFP32PagedKVView final
{
public:
    /**
     * @brief Validate complete pages plus one optional partial tail before native execution.
     * @param pages Retained immutable page-table entries in logical order.
     * @param page_tokens Native logical block size, independent of request capacity.
     */
    CPUFP32PagedKVView(std::span<const CPUFP32KVPage> pages, int page_tokens)
        : pages_(pages), page_tokens_(page_tokens)
    {
        if (pages.empty() || page_tokens <= 0)
            throw std::invalid_argument("Native paged FP32 view requires nonempty live pages and positive block geometry");
        for (size_t page = 0; page < pages.size(); ++page)
        {
            const auto &entry = pages[page];
            if (entry.heads() != pages.front().heads() || entry.dimension() != pages.front().dimension() ||
                entry.rows() <= 0 || entry.rows() > page_tokens || (page + 1 < pages.size() && entry.rows() != page_tokens) ||
                entry.rows() > std::numeric_limits<int>::max() - rows_)
                throw std::invalid_argument("Native paged FP32 view has holes, mixed geometry or overflowing live rows");
            rows_ += entry.rows();
        }
    }
    /** @brief S4/D4 ordinal view: the logical page list is a permutation of
     * the frame descriptor array (publications append-only share descriptors;
     * the per-token full-page-map copy no longer exists). The frame storage is
     * a raw byte root with the descriptor stride — pages are accessed at
     * storage + ordinal * stride, never materialized. */
    CPUFP32PagedKVView(std::span<const std::uint32_t> ordinals,
        std::span<const std::byte> frame_storage, std::size_t frame_stride,
        int page_tokens)
        : ordinals_(ordinals), frame_storage_(frame_storage),
          frame_stride_(frame_stride), page_tokens_(page_tokens)
    {
        if (ordinals.empty() || page_tokens <= 0 || frame_storage.empty() ||
            frame_stride == 0 || frame_stride > frame_storage.size())
            throw std::invalid_argument("Native paged ordinal FP32 view requires nonempty live pages and positive block geometry");
        const CPUFP32KVPage &base = resolve(ordinals.front());
        for (std::size_t i = 0; i < ordinals.size(); ++i)
        {
            const auto &entry = resolve(ordinals[i]);
            if (entry.heads() != base.heads() || entry.dimension() != base.dimension() ||
                entry.rows() <= 0 || entry.rows() > page_tokens ||
                (i + 1 < ordinals.size() && entry.rows() != page_tokens) ||
                entry.rows() > std::numeric_limits<int>::max() - rows_)
                throw std::invalid_argument("Native paged ordinal FP32 view has holes, mixed geometry or overflowing live rows");
            rows_ += entry.rows();
        }
    }
    /** @brief Resolve one frame ordinal to its descriptor page (no copy). */
    const CPUFP32KVPage &resolve(std::uint32_t ordinal) const
    {
        return *reinterpret_cast<const CPUFP32KVPage *>(
            frame_storage_.data() + static_cast<std::size_t>(ordinal) * frame_stride_);
    }
    /** @return Actual retained page banks (CONTIGUOUS form only; the ordinal
     * form uses pageAt/pageCount — no materialized history exists). */
    std::span<const CPUFP32KVPage> pages() const noexcept
    {
        if (!ordinals_.empty())
            throw std::logic_error("Ordinal publication views expose pages via pageAt only");
        return pages_;
    }
    /**
     * @brief A shorter logical view over the same retained pages (truncate).
     * @param visible_rows New visible live token count; never enlarges the source.
     * @return A view borrowing the same page referents with the shortened extent.
     * @throws std::invalid_argument If the prefix exceeds the source rows or is empty.
     */
    CPUFP32PagedKVView prefix(std::size_t visible_rows) const
    {
        if (!visible_rows || visible_rows > static_cast<std::size_t>(rows_))
            throw std::invalid_argument("Native paged view prefix requires an exact nonempty visible extent");
        if (!ordinals_.empty())
        {
            // D4 ordinal form: keep the pages up to the one containing the
            // visible extent (mid-page truncation keeps the page, the VIEW's
            // visible rows bound the kernel — the contiguous semantics), so
            // the truncated publication shares the same immutable frames.
            std::size_t keep = 0, seen = 0;
            while (keep < ordinals_.size() && seen < visible_rows)
            {
                seen += resolve(ordinals_[keep]).rows();
                ++keep;
            }
            CPUFP32PagedKVView clipped(ordinals_.first(keep), frame_storage_,
                frame_stride_, page_tokens_);
            clipped.rows_ = static_cast<int>(visible_rows);
            return clipped;
        }
        CPUFP32PagedKVView clipped(pages_, page_tokens_);
        clipped.rows_ = static_cast<int>(visible_rows);
        return clipped;
    }
    /** @return Total live tokens, excluding every physical frame's padding. */
    int rows() const noexcept { return rows_; }
    /** @return Participant-local KV heads. */
    int heads() const noexcept { return page(0).heads(); }
    /** @return Coordinates per head. */
    int dimension() const noexcept { return page(0).dimension(); }
    /** @return Original immutable native key address for a logical token/head. */
    const float *key(int logical_row, int head) const
    {
        return page(logical_row).key(logical_row % page_tokens_, head);
    }
    /** @return Original immutable native value address for a logical token/head. */
    const float *value(int logical_row, int head) const
    {
        return page(logical_row).value(logical_row % page_tokens_, head);
    }
    /** @brief One logical page by index (both forms; the ordinal form is
     * the D4 publication-root resolution — never allocates/reconstructs). */
    const CPUFP32KVPage &pageAt(std::size_t index) const
    {
        if (index >= pageCount())
            throw std::out_of_range("Native paged FP32 page index exceeds the live extent");
        if (!ordinals_.empty())
            return resolve(ordinals_[index]);
        return pages_[index];
    }
    /** @return Logically ordered page count of this view. */
    std::size_t pageCount() const noexcept
    {
        return !ordinals_.empty() ? ordinals_.size() : pages_.size();
    }
private:
    /** @brief Locate a logical token without converting/reconstructing its retained history. */
    const CPUFP32KVPage &page(int logical_row) const
    {
        if (logical_row < 0 || logical_row >= rows_)
            throw std::out_of_range("Native paged FP32 access exceeds live history");
        if (!ordinals_.empty())
        {
            const auto ordinal = ordinals_[static_cast<size_t>(logical_row / page_tokens_)];
            return resolve(ordinal);
        }
        return pages_[static_cast<size_t>(logical_row / page_tokens_)];
    }
    std::span<const CPUFP32KVPage> pages_;
    std::span<const std::uint32_t> ordinals_;
    std::span<const std::byte> frame_storage_;
    std::size_t frame_stride_ = 0;
    int page_tokens_ = 0;
    int rows_ = 0;
};
}
