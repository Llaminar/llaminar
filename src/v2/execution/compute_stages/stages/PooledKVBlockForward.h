/**
 * @file PooledKVBlockForward.h
 * @brief One request's CPU block-root publication and layered forward transaction.
 *
 * The committed root never names an incomplete layer. During a forward, each
 * layer writes the same admitted block destinations and attention borrows those
 * completed slices synchronously. The old root remains the request's authority
 * until all layers are consumed and one new root commits. Operation storage is
 * materialized once from PMA; neither a layer nor a token allocates scratch.
 *
 * Speculation (MTP). Two typed operations keep proposed tokens out of history:
 *  - commit(visible_rows) publishes only the accepted prefix of a staged
 *    verifier transaction. The rows beyond it were readable only by that
 *    forward's attention; they are never published, wholly invisible fresh
 *    frames return to the pool, and the next append starts at the visible
 *    extent and overwrites any invisible bytes of a partly visible private
 *    tail. Every pool codec keeps no append state besides that cursor, so
 *    the result equals appending only the accepted rows.
 *  - A SpeculationScope covers a chain of proposal forwards that must read
 *    each other's rows. It retains the opening root; roots committed inside
 *    it admit no borrower and cannot be retained, exported or attached. Its
 *    close reinstalls exactly the opening root without a copy and releases
 *    every frame acquired inside the scope.
 */
#pragma once
#include "kernels/cpu/attention/CPUFP32PagedKVTable.h"
#include "kernels/cpu/attention/CPUPagedRows.h"
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace llaminar2
{
class ActivationRotation;
class TurboQuantContext;

class PooledKVBlockForward final
{
public:
    /** @brief Bind an admitted serving seat and materialize its largest live suffix workspace. */
    PooledKVBlockForward(PhysicalPagePool &pool, CPUFP32PagedKVTable &table,
        DeviceId device, CPUStoragePlacement placement, std::size_t max_suffix_blocks,
        int slot, int heads, int dimension);
    /** @brief Start a new request in the original idle seat without allocating. */
    void open(std::uint64_t request);
    ~PooledKVBlockForward();
    PooledKVBlockForward(const PooledKVBlockForward &) = delete;
    PooledKVBlockForward &operator=(const PooledKVBlockForward &) = delete;

    /**
     * @return Exact physical workspace BOM for the same constructor geometry.
     * @param blocks Most pages that one step touches.
     * @param mapped_pages Pages whose frames openRows() addresses; zero when every section holds K and V.
     */
    static std::size_t physicalBytes(std::size_t blocks, std::size_t mapped_pages, DeviceId device,
        CPUStoragePlacement placement);
    /** @brief Protect and prepare the complete suffix before any section is written; false on pressure. */
    bool prepare(int rows);
    /**
     * @brief Fresh pool frames prepare(@p rows) would protect, without mutating.
     *
     * The same suffix plan prepare() executes: every logical block the rows
     * touch, less an exclusive private tail that is extended in place. A
     * scheduler reclaims idle retained frames against this demand before it
     * submits the step. Returns 0 when prepare() would refuse for a reason
     * other than frame pressure (no live request, a write in flight, or an
     * unrepresentable extent).
     */
    std::size_t freshFramesFor(int rows) const;
    /**
     * @brief Fresh frames this request still needs to grow to @p target_rows KV rows.
     *
     * The suffix plan of one step covering every remaining row: an upper
     * bound for any split into steps, since each later step extends its own
     * private tail in place. Zero when no request is live or the target is
     * already reached.
     */
    std::size_t growthFramesTo(int target_rows) const;
    /**
     * @brief Append the exact projected token rows of one layer.
     * @param section The next section; it holds K and V of that layer.
     * @param keys Exact FP32 K projection bank.
     * @param values Exact FP32 V projection bank.
     * @param rotation Original Q16_1 graph basis; null for an unrotated cache.
     * @param value_rotations The model's rotations of tq4 and tq values; null for other codecs.
     */
    void writeLayer(PhysicalPagePool::FrameSection section, std::span<const float> keys,
        std::span<const float> values, const ActivationRotation *rotation = nullptr,
        const TurboQuantContext *value_rotations = nullptr);
    /**
     * @brief Rows of a section without K and V, for a kernel that writes the new ones itself.
     *
     * The rows that precede the step are in place, also those of a copied last
     * page. Several sections can be open together.
     * @throws std::logic_error When the section is complete or holds K and V.
     */
    CPUPagedRows openRows(PhysicalPagePool::FrameSection section);
    /** @brief Accept the rows that a kernel wrote. Sections complete in their declared order. */
    void completeRows(PhysicalPagePool::FrameSection section);
    /** @return The section with K and V of the @p layer-th attention layer in the pages; past the end if there is none. */
    PhysicalPagePool::FrameSection kvSection(int layer) const noexcept;
    /** @return The key basis of a completed section with K and V, for codecs that have one. */
    const float *keyBasis(PhysicalPagePool::FrameSection section) const;
    /** @return The rows of a completed section, to be read until the step ends. */
    CPUPagedRows readRows(PhysicalPagePool::FrameSection section) const;
    /**
     * @brief Non-copyable synchronous borrow cell, constructed empty in graph storage.
     *
     * Only this transaction can open or complete the borrow; clearing a cell
     * abandons it without advancing the section. It owns no independent bytes.
     */
    class PooledKVReadViewLease final
    {
    public:
        PooledKVReadViewLease() = default;
        ~PooledKVReadViewLease();
        PooledKVReadViewLease(PooledKVReadViewLease &&other) noexcept;
        PooledKVReadViewLease &operator=(PooledKVReadViewLease &&other) noexcept;
        PooledKVReadViewLease(const PooledKVReadViewLease &) = delete;
        PooledKVReadViewLease &operator=(const PooledKVReadViewLease &) = delete;
    private:
        friend class PooledKVBlockForward;
        /** @brief Take the one active borrower slot of a completed staged section. */
        PooledKVReadViewLease(PooledKVBlockForward &owner, PhysicalPagePool::FrameSection section);
        /** @brief Mark the section consumed and allow the next section's write. */
        void finish() noexcept;
        /** @brief Return the borrower slot without advancing the section. */
        void release() noexcept;
        PooledKVBlockForward *owner_ = nullptr;
    };

    /** @brief Consume K and V of one completed layer once, without publishing a ref of its own. */
    template <typename Consumer>
    bool consumeLayer(PhysicalPagePool::FrameSection section, Consumer &&consumer)
    {
        PooledKVReadViewLease read(*this, section);
        const bool consumed = std::forward<Consumer>(consumer)(*native_view_);
        if (consumed) read.finish();
        return consumed;
    }
    /**
     * @brief Invoke one grouped kernel with simultaneous staged operands of one layer.
     * @param section The section with K and V of that layer.
     * @param members Exactly the live forwards in projection order.
     * @param reads Preconstructed graph-local lease cells, one per member.
     * @param views Preconstructed graph-local kernel view cells, one per member.
     * @param consume Synchronous consumer; the view cells are invalidated before return.
     * @return The kernel result. False or an exception preserves all members' section frontiers.
     */
    template <typename Consumer>
    static bool consumeLayerGroup(PhysicalPagePool::FrameSection section,
        std::span<PooledKVBlockForward *const> members, std::span<PooledKVReadViewLease> reads,
        std::span<PagedKVReadView> views, Consumer &&consume)
    {
        if (members.empty() || members.size() != reads.size() || members.size() != views.size() ||
            !members.front())
            throw std::invalid_argument("Grouped pooled attention requires one prepared operand per member");
        struct ClearOperands
        {
            std::span<PooledKVReadViewLease> reads;
            std::span<PagedKVReadView> views;
            ~ClearOperands()
            {
                for (auto &view : views) view = {};
                for (auto &read : reads) read = {};
            }
        } clear{reads, views};
        const auto &first = *members.front();
        for (std::size_t row = 0; row < members.size(); ++row)
        {
            auto *member = members[row];
            if (!member || &member->table_ != &first.table_ || &member->pool_ != &first.pool_ ||
                member->heads_ != first.heads_ || member->dimension_ != first.dimension_ ||
                member->step_rows_ != first.step_rows_)
                throw std::invalid_argument("Grouped pooled attention requires peers with the same number of new rows");
            reads[row] = PooledKVReadViewLease(*member, section);
            views[row] = {.native_handle = &*member->native_view_, .rows = member->native_view_->rows(),
                .heads = member->heads_, .dimension = member->dimension_, .page_tokens = member->block_,
                .format = member->format()};
        }
        if (!std::forward<Consumer>(consume)(std::span<const PagedKVReadView>(views))) return false;
        // Invalidate the public opaque handles before releasing the pins.
        for (auto &view : views) view = {};
        for (auto &read : reads) read.finish();
        return true;
    }
    /** @brief Committed KV publication work, excluding all attention reads. */
    struct PublicationWork
    {
        std::size_t projection_bytes = 0; ///< Native bytes of the new rows of every section.
        std::size_t copied_prefix_bytes = 0; ///< Previously committed tail bytes copied on divergence.
        std::size_t fresh_frames = 0; ///< New physical destinations, excluding in-place tail extension.
        std::size_t block_entries = 0; ///< Installed logical entries, excluding retained prefix chunks.
    };
    /** @return Exact work of the last successful forward in this request. */
    const PublicationWork &lastPublicationWork() const noexcept { return published_work_; }

    /** @return True only while one complete unpublished transaction is ready to commit. */
    bool ready() const noexcept;
    /** @brief Publish one new root only after every section has completed. */
    void commit();

    /**
     * @brief Publish only the first @p visible_rows rows of the staged transaction.
     *
     * Zero retires the transaction like cancel(). Otherwise the new root ends
     * at position() + visible_rows; staged rows beyond it are never
     * published, fresh frames holding no visible row return to the pool
     * unpublished, and PublicationWork reports the visible rows only.
     * @throws std::logic_error Before every section completed or for more rows than staged.
     */
    void commit(int visible_rows);
    /** @return Rows staged by the current transaction (zero when none). */
    int stagedRows() const noexcept { return update_ ? step_rows_ : 0; }

    /**
     * @brief RAII speculation scope over one seat (see the file header).
     *
     * Closing (explicitly or by destruction) reinstalls the opening root,
     * releases every frame acquired inside the scope and resets the append
     * cursor to the opening rows. A scope cannot close while a transaction is
     * staged; that is a lifecycle defect and terminates.
     */
    class SpeculationScope final
    {
    public:
        SpeculationScope(SpeculationScope &&other) noexcept : owner_(std::exchange(other.owner_, nullptr)) {}
        SpeculationScope &operator=(SpeculationScope &&) = delete;
        SpeculationScope(const SpeculationScope &) = delete;
        SpeculationScope &operator=(const SpeculationScope &) = delete;
        ~SpeculationScope() { close(); }
        /** @brief Withdraw to the opening root now; idempotent. */
        void close() noexcept;
    private:
        friend class PooledKVBlockForward;
        explicit SpeculationScope(PooledKVBlockForward &owner) noexcept : owner_(&owner) {}
        PooledKVBlockForward *owner_ = nullptr;
    };
    /**
     * @brief Open a speculation scope at the committed root.
     * @return The scope, or empty when the opening root cannot be retained
     *         (its reader envelope is exhausted); nothing changed then.
     * @throws std::logic_error Without a live idle request or with a scope already open.
     */
    [[nodiscard]] std::optional<SpeculationScope> speculate();
    /** @return Whether a speculation scope is open. */
    bool speculating() const noexcept { return speculation_.open; }
    /** @brief Retire unpublished work without changing the committed root. */
    void cancel() noexcept;
    /** @brief Retire the request and its root, retaining only the seat's allocated workspace. */
    void clear() noexcept;
    /**
     * @brief Attach an exact resident prefix of a live peer to an empty request.
     * @return False on incompatible identity/shape or publication/frame pressure.
     */
    bool attachPrefix(const PooledKVBlockForward &source, int rows);

    /**
     * @brief Cache-owned, immutable backing of one exact whole-block boundary.
     *
     * The bounded table root owns the original PMA frame references, not a
     * producer seat or a copy of its KV bytes. An index must prove compatible
     * token ancestry and trust before lending this backing to an attachment.
     */
    class ResidentPrefix final
    {
    public:
        ResidentPrefix(ResidentPrefix &&) noexcept = default;
        ResidentPrefix &operator=(ResidentPrefix &&) noexcept = default;
        /** @return The visible row boundary, or zero after custody has moved. */
        int rows() const noexcept { return snapshot_.valid() ? rows_ : 0; }
        /** @return The original immutable snapshot authority (never empty when rows() > 0). */
        const CPUFP32PagedKVTable::Snapshot &snapshot() const noexcept { return snapshot_; }
        /** @return Native tokens per packed block of the retained frames. */
        int pageTokens() const noexcept { return rows() ? block_ : 0; }
        /** @return Original retained native codec, including for RAM-only attachments. */
        KVStorageFormat format() const noexcept { return format_; }
        /** @return Page class of the retained history; attaches only to a seat of the same role. */
        PagedKVPageRole role() const noexcept { return role_; }
        /** @return Number of block-granular frames this backing retains (rows rounded up). */
        std::size_t framePages() const noexcept
        {
            return rows() ? (static_cast<std::size_t>(rows_) + block_ - 1) / static_cast<std::size_t>(block_) : 0;
        }
        /** @return The pool frame that holds one page. */
        PhysicalPagePool::FrameHandle frame(std::size_t page) const { return snapshot_.pageAt(page)->frameIdentity(); }
        /** @return The first @p rows rows of one page, section by section; a full page is one span. */
        std::vector<std::span<const std::byte>> pageBytes(std::size_t page, int rows) const;
        /** @return The first @p pages whole pages as a backing of their own, or empty without a free root. */
        std::optional<ResidentPrefix> firstPages(std::size_t pages) const;
    private:
        friend class PooledKVBlockForward;
        ResidentPrefix(const PooledKVBlockForward &owner,
            CPUFP32PagedKVTable::Snapshot snapshot, int rows);
        /** @brief Another root with the geometry of @p like. */
        ResidentPrefix(const ResidentPrefix &like, CPUFP32PagedKVTable::Snapshot snapshot, int rows);
        CPUFP32PagedKVTable::Snapshot snapshot_;
        CPUFP32PagedKVTable *table_;
        const PhysicalPagePool *pool_;
        int rows_, heads_, dimension_, block_;
        KVStorageFormat format_;
        PagedKVPageRole role_;
    };
    /**
     * @brief Unpublished pages that extend a resident head, filled by another thread.
     *
     * The frames are private until commit() publishes the head and the new
     * pages as one backing. Dropping the import returns them. It must outlive
     * every transfer into pageTarget().
     */
    class ResidentImport final
    {
    public:
        /** @return First page this import brings. */
        std::size_t firstPage() const noexcept { return first_page_; }
        /** @return Pages of the finished backing. */
        std::size_t endPage() const noexcept { return first_page_ + writes_.size(); }
        /** @return Memory for the valid bytes of one new page, section by section. */
        std::vector<std::span<std::byte>> pageTarget(std::size_t page);
        /** @brief Publish after every page was filled. @return Empty without a free root. */
        std::optional<ResidentPrefix> commit();
    private:
        friend class PooledKVBlockForward;
        ResidentImport() = default;
        const PooledKVBlockForward *geometry_ = nullptr; ///< Any admitted seat; only its fixed geometry is read.
        std::shared_ptr<const ResidentPrefix> head_;
        std::size_t first_page_ = 0;
        int rows_ = 0;
        std::optional<PhysicalPagePool::Grant> grant_;
        std::vector<PhysicalPagePool::AppendPlan> writes_; ///< Declared last: every write retires before its grant.
    };
    /**
     * @brief Take the frames that extend @p head to @p rows rows.
     * @param head Whole resident pages, or null to start at the first row.
     * @return Empty when the frames are not free; nothing changed then.
     */
    std::optional<ResidentImport> importResident(std::shared_ptr<const ResidentPrefix> head, int rows) const;
    /**
     * @brief Retain exactly @p rows of completed whole blocks, excluding all suffix frames.
     * @return An owned backing, or empty on invalid shape or root pressure; the seat is unchanged.
     */
    std::optional<ResidentPrefix> retainResidentPrefix(int rows) const;
    /**
     * @brief Move all committed rows out of the seat. The request stays open, with no rows.
     *
     * No frame is copied, not even a partly used last page.
     * @throws std::logic_error Without committed rows, or while a transaction or speculation is open.
     */
    ResidentPrefix detach();
    /**
     * @brief Attach a proven resident extent to an empty seat, with private COW for a clipped block.
     * @param source Original cache-owned backing, which may outlive the producer.
     * @param rows Requested positive prefix extent, not greater than the backing boundary.
     * @return False on incompatible authorities, geometry or admitted resource pressure.
     */
    bool attachPrefix(const ResidentPrefix &source, int rows);
    /**
     * @brief Replace the current root with its exact prefix, preserving old readers.
     * @return False if the extent is invalid or the replacement cannot be admitted.
     */
    bool truncate(int rows);
    /** @brief One authenticated root paired with its original retaining snapshot. */
    struct Publication
    {
        PagedKVSnapshotRef ref;
        CPUFP32PagedKVTable::Snapshot snapshot;
        /** @return Whether this seat has a committed root. */
        bool live() const noexcept { return ref.valid(); }
    };
    /** @return The original live publication, empty before the first successful forward. */
    const Publication &publication() const noexcept { return current_; }
    /** @return The original pool used for cross-seat graph admission. */
    PhysicalPagePool *pool() const noexcept { return &pool_; }
    /** @return The original publication authority. */
    CPUFP32PagedKVTable *table() const noexcept { return &table_; }
    /** @return What every page holds. */
    const PageFrameLayout &pageLayout() const noexcept { return pool_.geometry().page; }
    /** @return Native local KV head count. */
    int kvHeads() const noexcept { return heads_; }
    /** @return Native coordinates per KV head. */
    int headDim() const noexcept { return dimension_; }
    /** @return Native tokens per packed block. */
    int pageTokens() const noexcept { return block_; }
    /** @return Bytes that the first @p rows rows of one page take, over all sections. */
    std::size_t pageBytes(int rows) const noexcept { return pageLayout().bytes(rows); }
    /** @return Codec fixed by the admitted table; no per-request precision substitution. */
    KVStorageFormat format() const noexcept { return table_.tableGeometry().format; }
    /** @return Page class fixed by the admitted table (main or MTP-shifted history). */
    PagedKVPageRole role() const noexcept { return table_.tableGeometry().role; }
    /** @return Current request identity, or zero for an idle admitted seat. */
    std::uint64_t requestId() const noexcept { return request_; }
    /** @return Stable admitted serving seat identity (not a publication bank). */
    int slot() const noexcept { return slot_; }
    /** @return Monotonic generation of out-of-forward cursor changes, including seat reuse. */
    std::uint64_t cursorEpoch() const noexcept { return cursor_epoch_; }
    /** @return Absolute next append position from the committed root. */
    int position() const noexcept { return position_; }

private:
    struct WriteCell
    {
        std::optional<PhysicalPagePool::AppendPlan> plan;
        int fresh_rows = 0;
        int prefix_rows = 0; ///< Copied committed rows before the fresh rows (a copied tail).
        std::optional<PhysicalPagePool::FrameHandle> fresh_frame; ///< Frame assigned from the step's fresh grant.
        std::byte *target = nullptr; ///< Where writeLayer() stores the first fresh row.
    };
    /** @brief The suffix plan shared by prepare() and freshFramesFor(). */
    struct SuffixPlan
    {
        std::size_t prior_full = 0;           ///< Complete committed blocks before the suffix.
        int prefix_tail = 0;                  ///< Rows already in the partial tail block.
        std::size_t suffix = 0;               ///< Logical blocks the new rows touch.
        const CPUNativeKVPage *tail = nullptr; ///< Partial committed tail block, if any.
        bool extend = false;                  ///< Tail is this request's exclusive private frame.
        /** @return Fresh frames the step protects. */
        std::size_t fresh() const noexcept { return suffix - static_cast<std::size_t>(extend); }
    };
    /** @brief Plan the suffix of @p rows from the committed root (no mutation). */
    SuffixPlan planSuffix(int rows) const;
    /** @brief Validate and clear the operation-local borrowed pins before releasing any writers. */
    void dropBorrows() noexcept;
    /** @brief Stage one ordered write with a known extent from an admitted grant. */
    void addWrite(PhysicalPagePool::AppendPlan write, int rows, int prefix_rows,
        std::optional<PhysicalPagePool::FrameHandle> fresh_frame);
    /** @brief Attach complete existing chunks, copying at most one clipped private block. */
    bool replaceFrom(const CPUFP32PagedKVTable::Snapshot &source, int rows);
    /** @brief Notify graph cursor consumers of an out-of-forward positional change. */
    void advanceCursorEpoch() noexcept;
    /** @brief Publish the complete root and retire the old admission frontier. */
    void install(CPUFP32PagedKVTable::Snapshot next, int rows);
    /** @brief Address the rows of a section; those from token @p fresh_from on may be written. */
    CPUPagedRows rowsOf(PhysicalPagePool::FrameSection section, int fresh_from) const;
    /** @brief Address the frames of all pages, those of the prepared step included. */
    void mapFrames();
    /** @brief Require the next section, open or not yet written. */
    void requireNext(PhysicalPagePool::FrameSection section, bool with_kv) const;
    /** @brief Retire every plan and transient grant in dependency order. */
    void retireWrites() noexcept;

    PhysicalPagePool &pool_;
    CPUFP32PagedKVTable &table_;
    const std::size_t max_suffix_blocks_;
    std::uint64_t request_ = 0; ///< Zero means no request has custody of this admitted seat.
    const int slot_, heads_, dimension_, block_;
    const std::size_t row_width_; ///< FP32 projection coordinates per operand, not packed bytes.
    const KVPageLayout page_;     ///< How a section with K and V keeps them.
    std::vector<const TurboQuantContext *> head_rotations_; ///< Of the layer being written, for tq4 and tq values.
    AlignedVector<std::byte> write_storage_, borrow_storage_;
    WriteCell *cells_ = nullptr;
    PhysicalPagePool::StagedSection *borrows_ = nullptr;
    AlignedVector<std::byte *> frame_map_; ///< Address of every page's frame, for openRows(); else empty.
    std::size_t mapped_pages_ = 0;         ///< Leading entries that name whole committed pages.
    Publication current_;
    std::uint64_t cursor_epoch_ = 0;
    std::optional<PhysicalPagePool::Grant> private_tail_grant_;
    std::optional<PhysicalPagePool::Grant> fresh_grant_;
    std::optional<CPUFP32PagedKVTable::Update> update_;
    const CPUNativeKVPage *copied_tail_ = nullptr;
    bool extended_tail_ = false;
    std::optional<CPUNativePagedKVView> native_view_; ///< Exact staged operands, live while the pins remain.
    bool borrowed_ = false; ///< A synchronous consumer holds the staged view.
    int position_ = 0, step_rows_ = 0;
    std::size_t writes_ = 0, next_section_ = 0;
    PublicationWork staged_work_;
    PublicationWork published_work_;
    /** @brief The opening state a speculation scope reinstalls. */
    struct SpeculationOrigin
    {
        bool open = false;
        Publication root; ///< Borrowed opening root (its own reader of the opening bank).
        int rows = 0;     ///< Committed rows at opening.
        /// Opening private-tail ownership, held aside so no in-scope write extends the opening tail.
        std::optional<PhysicalPagePool::Grant> tail_grant;
    } speculation_;
    /** @brief Reinstall the opening root and release in-scope frames (SpeculationScope::close). */
    void endSpeculation() noexcept;
};
} // namespace llaminar2
