/**
 * @file CPUFP32PagedKVView.h
 * @brief Original CPU native page publications and logical-order operand views.
 *
 * Each page retains its PMA byte publication. The common page walk is independent
 * of the codec. A section with K and V holds one complete local K row followed by
 * one V row for every token, in the table's admitted format, after a copy of the
 * key basis if the codec has one. A page can have sections of other content; this
 * view does not interpret them. Typed FP32 access is only available to FP32
 * consumers. No operand may read padding or outlive the owning snapshot.
 */
#pragma once
#include "planning/PhysicalPagePool.h"
#include "kernels/kvcache/KVStorageLayout.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
class TurboQuantContext;

/** @brief One native K/V publication, tagged before entry into its admitted table. */
class CPUNativeKVPage final
{
public:
    using FrameSection = PhysicalPagePool::FrameSection;
    /**
     * @brief Adopt completed tokens.
     * @param publication Exact retained PMA content/version, not an arbitrary pointer.
     * @param heads Actual local KV head count, or zero for pages without K and V.
     * @param dimension Coordinates per head.
     * @throws std::invalid_argument When no section holds K and V of this geometry, or on misalignment.
     */
    CPUNativeKVPage(PhysicalPagePool::CommittedPage publication, int heads, int dimension,
        KVStorageFormat format = KVStorageFormat::FP32)
        : kind_(Kind::Private), publication_(std::move(publication)), heads_(heads), dimension_(dimension), format_(format)
    {
        adopt(publication_.readSection(FrameSection{0}).data(), publication_.tokens(), publication_.sections());
        // The retained immutable publication prevents mutation/reuse. Cache
        // these checked addresses once; a dot-product never reopens ownership.
    }
    /** @brief Transfer the publication and revoke every moved-from pointer/extent. */
    CPUNativeKVPage(CPUNativeKVPage &&other) noexcept
        : kind_(std::exchange(other.kind_, Kind::Empty)),
          publication_(std::move(other.publication_)), shared_(std::move(other.shared_)),
          data_(std::exchange(other.data_, nullptr)),
          layout_(std::exchange(other.layout_, {})), sections_(std::exchange(other.sections_, {})),
          heads_(std::exchange(other.heads_, 0)),
          dimension_(std::exchange(other.dimension_, 0)), rows_(std::exchange(other.rows_, 0)),
          format_(other.format_) {}
    /** @brief Retire the previous publication before adopting a new page owner. */
    CPUNativeKVPage &operator=(CPUNativeKVPage &&other) noexcept
    {
        if (this != &other)
        {
            publication_ = std::move(other.publication_);
            shared_ = std::move(other.shared_);
            kind_ = std::exchange(other.kind_, Kind::Empty);
            data_ = std::exchange(other.data_, nullptr);
            layout_ = std::exchange(other.layout_, {});
            sections_ = std::exchange(other.sections_, {});
            heads_ = std::exchange(other.heads_, 0);
            dimension_ = std::exchange(other.dimension_, 0);
            rows_ = std::exchange(other.rows_, 0);
            format_ = other.format_;
        }
        return *this;
    }
    /**
     * @brief Adopt one immutable shared page reference.
     * @param shared Exact retained shared content/version, not a raw pointer.
     * @param heads Actual local KV head count, or zero for pages without K and V.
     * @param dimension Coordinates per head.
     * @throws std::invalid_argument When no section holds K and V of this geometry, or on misalignment.
     */
    CPUNativeKVPage(PhysicalPagePool::SharedPage shared, int heads, int dimension,
        KVStorageFormat format = KVStorageFormat::FP32)
        : kind_(Kind::Shared), shared_(std::move(shared)), heads_(heads), dimension_(dimension), format_(format)
    {
        adopt(shared_.readSection(FrameSection{0}).data(), shared_.tokens(), shared_.sections());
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
    CPUNativeKVPage(const CPUNativeKVPage &) = delete;
    CPUNativeKVPage &operator=(const CPUNativeKVPage &) = delete;
    /** @return Native format of the authenticated bytes, never inferred from their length. */
    KVStorageFormat format() const noexcept { return format_; }
    /** @return Original PMA issuer; table publication rejects foreign instance ownership. */
    const PhysicalMemoryAuthority *issuer() const noexcept
    {
        return kind_ == Kind::Shared ? shared_.issuer() : publication_.issuer();
    }
    /** @return The bytes of a page of one section; others need a named section. */
    std::span<const std::byte> storage() const
    {
        return storage(onlySection());
    }
    /** @return Exact live bytes of the named section, never adjacent sections or padding. */
    std::span<const std::byte> storage(FrameSection section) const { return storage(section, rows_); }
    /** @return The bytes of the named section that the first @p tokens tokens fill. */
    std::span<const std::byte> storage(FrameSection section, int tokens) const
    {
        if (tokens < 0 || tokens > rows_)
            throw std::out_of_range("Native KV page has fewer live rows");
        const auto *data = sectionData(section);
        return {data, sections_.layouts[section.index].bytes(tokens)};
    }
    /** @return Sections of this page. */
    std::size_t sectionCount() const noexcept { return sections_.layouts.size(); }
    /** @return Whether a section holds K and V of this page's geometry. */
    bool holdsKV(FrameSection section) const noexcept
    {
        return heads_ && section.index < sectionCount() && sections_.layouts[section.index] == layout_.section();
    }
    /** @return How a section with K and V keeps them. */
    const KVPageLayout &layout() const noexcept { return layout_; }
    /** @return Tokens stored in every section, independent of the pool frame position. */
    int rows() const noexcept { return rows_; }
    /** @return Actual local KV heads. */
    int heads() const noexcept { return heads_; }
    /** @return Coordinates per native head. */
    int dimension() const noexcept { return dimension_; }
    /** @return A checked immutable key row inside this retained page. */
    const float *key(int row, int head) const
    {
        return key(onlySection(), row, head);
    }
    /** @return A checked immutable key row inside the named section. */
    const float *key(FrameSection section, int row, int head) const
    {
        require(row, head);
        if (format_ != KVStorageFormat::FP32)
            throw std::logic_error("Typed FP32 reads require an FP32 native page");
        const auto *data = sectionData(section);
        if (!holdsKV(section))
            throw std::logic_error("This page section holds no K and V");
        return reinterpret_cast<const float *>(data + layout_.section().offset(row)) +
            static_cast<size_t>(head) * dimension_;
    }
    /** @return A checked immutable value row inside a page of one section. */
    const float *value(int row, int head) const
    {
        return value(onlySection(), row, head);
    }
    /** @return A checked immutable value row inside the named section. */
    const float *value(FrameSection section, int row, int head) const
    {
        return key(section, row, head) + layout_.key_bytes / sizeof(float);
    }
private:
    friend class CPUFP32PagedKVTable;
    enum class Kind : std::uint8_t { Empty, Private, Shared };
    /** @brief Take the frame of a publication after checking its extent, content and alignment. */
    void adopt(const std::byte *data, int tokens, PhysicalPagePool::FrameSections sections)
    {
        const auto aligned = [&](std::size_t offset) {
            return (reinterpret_cast<std::uintptr_t>(data) + offset) % alignof(float) == 0;
        };
        if (heads_)
            layout_ = KVNativeStorageLayout::forCPUPages(format_, heads_, dimension_).page();
        if (!data || tokens <= 0 || !std::all_of(sections.offsets.begin(), sections.offsets.end(), aligned) ||
            (heads_ && std::find(sections.layouts.begin(), sections.layouts.end(), layout_.section()) == sections.layouts.end()))
            throw std::invalid_argument("Native CPU page must expose live tokens in aligned sections of its own K/V geometry");
        rows_ = tokens;
        data_ = data;
        sections_ = sections;
    }
    /** @return Section zero only when it is the sole one. */
    FrameSection onlySection() const
    {
        if (!sectionCount())
            throw std::out_of_range("Native page has no live content");
        if (sectionCount() != 1)
            throw std::logic_error("Native page access requires a named section");
        return FrameSection{0};
    }
    /** @return The named section of the original stable frame, without re-opening its lifetime. */
    const std::byte *sectionData(FrameSection section) const
    {
        if (section.index >= sectionCount())
            throw std::out_of_range("Native page section exceeds its admitted membership");
        return data_ + sections_.offsets[section.index];
    }
    /** @brief Empty metadata cell, constructible only by the bounded page-table owner. */
    CPUNativeKVPage() noexcept = default;
    /** @brief Reject attempts to address another request, page padding or invalid head. */
    void require(int row, int head) const
    {
        if (!data_ || row < 0 || row >= rows_ || head < 0 || head >= heads_)
            throw std::out_of_range("Native FP32 page access exceeds its live token/head extent");
    }
    Kind kind_ = Kind::Empty;
    PhysicalPagePool::CommittedPage publication_;
    PhysicalPagePool::SharedPage shared_;
    const std::byte *data_ = nullptr;
    KVPageLayout layout_; ///< How a section with K and V keeps them.
    PhysicalPagePool::FrameSections sections_;
    int heads_ = 0, dimension_ = 0, rows_ = 0;
    KVStorageFormat format_ = KVStorageFormat::FP32;
};

/** @brief FP32 append publications use the common retained-page authority. */
using CPUFP32KVPage = CPUNativeKVPage;

/** @brief One PMA-backed radix chunk of a paged history.
 *
 * At height zero entries are immutable descriptor ordinals; otherwise they
 * are child chunk ordinals. Only the CPU table updates ownership, while an
 * attention view borrows a const span for the lifetime of its snapshot.
 */
struct CPUFP32KVPageMapChunk
{
    static constexpr unsigned kBits = 4;
    static constexpr std::size_t kFanout = std::size_t{1} << kBits;
    static constexpr auto kEmpty = std::numeric_limits<std::uint32_t>::max();

    std::array<std::uint32_t, kFanout> entries;
    std::uint32_t owners; ///< A free chunk threads its successor through entries[0].

    /** @return The radix digit for a logical page at this chunk height. */
    static std::size_t digit(std::size_t page, unsigned height) noexcept
    {
        return (page >> (height * kBits)) & (kFanout - 1);
    }
};

class CPUPagedKVRows;

/** @brief Operation-borrowed logical page order; no payload copy or table allocation. */
class CPUNativePagedKVView final
{
public:
    using FrameSection = PhysicalPagePool::FrameSection;
    /** @brief Exactly one visible layer-local operand within a retained physical block. */
    struct Operand
    {
        std::span<const std::byte> storage;
        int rows;
        std::size_t token_stride_bytes;
    };
    /**
     * @brief Validate complete pages plus one optional partial tail before native execution.
     * @param pages Retained immutable page-table entries in logical order.
     * @param page_tokens Native logical block size, independent of request capacity.
     */
    CPUNativePagedKVView(std::span<const CPUNativeKVPage> pages, int page_tokens)
        : pages_(pages), page_tokens_(page_tokens)
    {
        if (pages.empty() || page_tokens <= 0)
            throw std::invalid_argument("Native paged FP32 view requires nonempty live pages and positive block geometry");
        for (size_t page = 0; page < pages.size(); ++page)
        {
            const auto &entry = pages[page];
            if (entry.heads() != pages.front().heads() || entry.dimension() != pages.front().dimension() ||
                entry.format() != pages.front().format() || entry.sectionCount() != 1 || entry.rows() <= 0 || entry.rows() > page_tokens || (page + 1 < pages.size() && entry.rows() != page_tokens) ||
                entry.rows() > std::numeric_limits<int>::max() - rows_)
                throw std::invalid_argument("Native paged FP32 view has holes, mixed geometry or overflowing live rows");
            rows_ += entry.rows();
        }
        heads_ = pages.front().heads();
        dimension_ = pages.front().dimension();
        format_ = pages.front().format();
        layout_ = pages.front().layout();
        kv_ = layout_.section();
    }
    /**
     * @brief A shorter logical view over the same retained pages (truncate).
     * @param visible_rows New visible live token count; never enlarges the source.
     * @return A view borrowing the same page referents with the shortened extent.
     * @throws std::invalid_argument If the prefix exceeds the source rows or is empty.
     */
    CPUNativePagedKVView prefix(std::size_t visible_rows) const
    {
        if (!visible_rows || visible_rows > static_cast<std::size_t>(rows_))
            throw std::invalid_argument("Native paged view prefix requires an exact nonempty visible extent");
        auto clipped = *this;
        const auto keep = 1 + (visible_rows - 1) / static_cast<std::size_t>(page_tokens_);
        if (chunks_.empty())
            clipped.pages_ = pages_.first(keep);
        clipped.rows_ = static_cast<int>(visible_rows);
        return clipped;
    }
    /** @return Total live tokens, excluding every physical frame's padding. */
    int rows() const noexcept { return rows_; }
    /** @return Participant-local KV heads. */
    int heads() const noexcept { return heads_; }
    /** @return Coordinates per head. */
    int dimension() const noexcept { return dimension_; }
    /** @return True for a synchronous step view, never a persistable publication. */
    bool hasStagedRows() const noexcept { return !staged_.empty(); }
    /** @return The table's physical encoding. */
    KVStorageFormat format() const noexcept { return format_; }
    /** @return The codec-independent logical rows per page. */
    int pageTokens() const noexcept { return page_tokens_; }
    /** @return Where the rows lie inside each page. */
    const KVPageLayout &layout() const noexcept { return layout_; }
    /** @return Original immutable native key address for a logical token/head. */
    const float *key(int logical_row, int head) const { return tokenHead(logical_row, head, false); }
    /** @return Original immutable native value address for a logical token/head. */
    const float *value(int logical_row, int head) const { return tokenHead(logical_row, head, true); }
    /** @return Addresses of one head's keys, or of its values, in token order. */
    CPUPagedKVRows rowsOf(int head, bool value) const;
    /** @return The key basis of one head, or null for a codec without one. */
    const float *basis(int head) const
    {
        return layout_.basis_bytes
            ? reinterpret_cast<const float *>(pageBank(0).data()) + static_cast<std::size_t>(head) * dimension_
            : nullptr;
    }
    /** @brief Name the rotations that a tq4 or tq layer stored its values with. */
    void bindValueRotations(const TurboQuantContext *rotations) noexcept { value_rotations_ = rotations; }
    /** @return The rotations of this layer's values, or null for codecs without them. */
    const TurboQuantContext *valueRotations() const noexcept { return value_rotations_; }
    /** @return One native page borrowed by logical ordinal. */
    const CPUFP32KVPage &pageAt(std::size_t index) const
    {
        if (index >= pageCount())
            throw std::out_of_range("Native paged FP32 page index exceeds the live extent");
        if (!staged_.empty() && index >= committed_pages_)
            throw std::logic_error("A staged page has no committed block descriptor");
        if (chunks_.empty())
            return pages_[index];
        return resolve(chunkOrdinal(chunks_, root_, height_, index));
    }
    /** @return Exact bank and live rows of one page for kernel alias and bounds checking. */
    Operand operandAt(std::size_t index) const
    {
        if (index >= pageCount())
            throw std::out_of_range("Native paged FP32 operand index exceeds its live extent");
        const auto remaining = static_cast<std::size_t>(rows_) - index * page_tokens_;
        const auto live = static_cast<int>(std::min(static_cast<std::size_t>(page_tokens_), remaining));
        return {pageBank(index).first(kv_.bytes(live)), live, kv_.row_bytes};
    }
    /** @return Number of pages intersecting the exact visible row extent. */
    std::size_t pageCount() const noexcept
    {
        return 1 + (static_cast<std::size_t>(rows_) - 1) / static_cast<std::size_t>(page_tokens_);
    }
private:
    friend class CPUFP32PagedKVTable;
    friend class CPUPagedKVRows;
    using Chunk = CPUFP32KVPageMapChunk;

    /** @brief Borrow a validated nonempty chunk root from its table. */
    CPUNativePagedKVView(std::span<const Chunk> chunks, std::uint32_t root, unsigned height,
        std::span<const std::byte> frame_storage, std::size_t frame_stride,
        int page_tokens, int rows, FrameSection section, int heads, int dimension,
        KVStorageFormat format, const KVPageLayout &layout, std::size_t committed_pages = 0,
        std::span<const PhysicalPagePool::StagedSection> staged = {}) noexcept
        : chunks_(chunks), root_(root), height_(height), frame_storage_(frame_storage),
          frame_stride_(frame_stride), committed_pages_(committed_pages), staged_(staged),
          page_tokens_(page_tokens), rows_(rows), section_(section), heads_(heads), dimension_(dimension),
          format_(format), layout_(layout), kv_(layout.section()) {}

    /** @return Exact original section bytes of an admitted logical page. */
    std::span<const std::byte> pageBank(std::size_t index) const
    {
        return !staged_.empty() && index >= committed_pages_
            ? staged_[index - committed_pages_].bytes() : pageAt(index).storage(section_);
    }

    /** @return Native descriptor ordinal at a table-authenticated logical page index. */
    static std::uint32_t chunkOrdinal(std::span<const Chunk> chunks, std::uint32_t root,
        unsigned height, std::size_t page) noexcept
    {
        while (height != 0)
        {
            root = chunks[root].entries[Chunk::digit(page, height)];
            --height;
        }
        return chunks[root].entries[Chunk::digit(page, 0)];
    }

    /** @return The immutable descriptor at one table-authenticated ordinal. */
    const CPUFP32KVPage &resolve(std::uint32_t ordinal) const noexcept
    {
        return *reinterpret_cast<const CPUFP32KVPage *>(
            frame_storage_.data() + static_cast<std::size_t>(ordinal) * frame_stride_);
    }

    /** @return A native token/head address inside the selected section, committed or staged. */
    const float *tokenHead(int logical_row, int head, bool value) const
    {
        if (format_ != KVStorageFormat::FP32)
            throw std::logic_error("Typed FP32 operands require an FP32 native view");
        if (logical_row < 0 || logical_row >= rows_ || head < 0 || head >= heads_)
            throw std::out_of_range("Native paged FP32 access exceeds live token/head geometry");
        const auto bank = pageBank(static_cast<std::size_t>(logical_row / page_tokens_));
        return reinterpret_cast<const float *>(bank.data() + kv_.offset(logical_row % page_tokens_) +
            (value ? layout_.key_bytes : 0)) + static_cast<std::size_t>(head) * dimension_;
    }
    std::span<const CPUFP32KVPage> pages_;
    std::span<const Chunk> chunks_;
    std::uint32_t root_ = Chunk::kEmpty;
    unsigned height_ = 0;
    std::span<const std::byte> frame_storage_;
    std::size_t frame_stride_ = 0;
    std::size_t committed_pages_ = 0;
    std::span<const PhysicalPagePool::StagedSection> staged_;
    int page_tokens_ = 0;
    int rows_ = 0;
    FrameSection section_{0};
    int heads_ = 0, dimension_ = 0;
    KVStorageFormat format_ = KVStorageFormat::FP32;
    KVPageLayout layout_;
    KVPageSection kv_; ///< The rows of layout_.
    const TurboQuantContext *value_rotations_ = nullptr;
};

/**
 * @brief The stored keys or values of one head, addressed by token.
 *
 * Rows of a page lie at a fixed distance, so a page is looked up when the
 * reader enters it and not for each row. Every thread needs its own object;
 * an address stays valid as long as the view.
 */
class CPUPagedKVRows final
{
public:
    /** @return Address of the head's codes for one live token. */
    const std::byte *operator()(int row)
    {
        auto local = static_cast<unsigned>(row - first_);
        if (local >= page_tokens_) [[unlikely]]
        {
            enter(row);
            local = static_cast<unsigned>(row - first_);
        }
        return rows_ + local * stride_;
    }
private:
    friend class CPUNativePagedKVView;
    CPUPagedKVRows(const CPUNativePagedKVView &pages, std::size_t offset) noexcept
        : pages_(&pages), offset_(offset), stride_(pages.layout().rowBytes()),
          page_tokens_(static_cast<unsigned>(pages.pageTokens())), first_(-pages.pageTokens()) {}
    /** @brief Look up the page of @p row. */
    void enter(int row)
    {
        if (row < 0 || row >= pages_->rows())
            throw std::out_of_range("Paged KV access exceeds the live token extent");
        const auto page = row / static_cast<int>(page_tokens_);
        first_ = page * static_cast<int>(page_tokens_);
        rows_ = pages_->pageBank(static_cast<std::size_t>(page)).data() + offset_;
    }
    const CPUNativePagedKVView *pages_;
    std::size_t offset_; ///< Of the head's first row inside a page.
    std::size_t stride_;
    unsigned page_tokens_;
    int first_; ///< First token of the page at rows_.
    const std::byte *rows_ = nullptr;
};

inline CPUPagedKVRows CPUNativePagedKVView::rowsOf(int head, bool value) const
{
    if (head < 0 || head >= heads_)
        throw std::out_of_range("Paged KV access exceeds the head geometry");
    const auto bank = value ? layout_.value_bytes : layout_.key_bytes;
    return {*this, layout_.basis_bytes + (value ? layout_.key_bytes : 0) +
        static_cast<std::size_t>(head) * (bank / static_cast<std::size_t>(heads_))};
}

/** @brief The FP32 consumer borrows and checks the common native view. */
using CPUFP32PagedKVView = CPUNativePagedKVView;
}
