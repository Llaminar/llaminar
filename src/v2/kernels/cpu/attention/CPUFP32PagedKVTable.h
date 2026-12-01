/**
 * @file CPUFP32PagedKVTable.h
 * @brief PMA-backed immutable CPU page-table banks with bounded version borrowers.
 *
 * Metadata is materialized before work. A prepared bank is inaccessible to
 * consumers; commit validates complete native page geometry and transfers its
 * ownership to an immutable snapshot. Old banks retain every page publication
 * until their last borrower retires. No update allocates, rebinds live storage,
 * copies retained KV payload or overwrites a pinned bank. This CPU-only witness
 * is not a GPU table controller or complete request-history/pressure authority.
 */
#pragma once
#include "CPUFP32PagedKVView.h"
#include "EffectiveUseOrdering.h"
#include "PagedKVArchive.h"
#include "kernels/PagedKVSnapshotRef.h"
#include "kernels/kvcache/PagedKVPageRole.h"
#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <utility>

namespace llaminar2
{
class PooledKVBlockForward;
/** @brief Explicit admitted table metadata and concurrent snapshot envelope. */
struct CPUFP32PagedKVTableGeometry
{
    static constexpr std::size_t kMaximumDescriptorCapacity = std::size_t{1} << 31;
    size_t page_capacity = 0;   ///< Root page-list capacity (max pages per publication).
    size_t bank_count = 0;      ///< Concurrent publication/reader root capacity.
    size_t readers_per_bank = 0;
    int page_tokens = 0;
    /** @brief Maximum simultaneous descriptors, including retained versions
     * of the same frame. Independent of lifetime publication count. */
    size_t frame_capacity = 0;
    KVStorageFormat format = KVStorageFormat::FP32; ///< Exact payload codec for all publications in this table.
    PagedKVPageRole role = PagedKVPageRole::Main;   ///< Page class of every history in this table.
    /** @brief Reject empty, overflowing or unrepresentable metadata geometry before allocation. */
    void validate() const;
};

/** @brief Single CPU runner-thread metadata authority shared by admitted CPU codecs. */
class CPUFP32PagedKVTable final : public std::enable_shared_from_this<CPUFP32PagedKVTable>
{
public:
    /** @brief Immutable operation snapshot retaining actual page owners. */
    class Snapshot final
    {
    public:
        Snapshot() = default;
        ~Snapshot();
        Snapshot(Snapshot &&other) noexcept;
        Snapshot &operator=(Snapshot &&other) noexcept;
        Snapshot(const Snapshot &) = delete;
        Snapshot &operator=(const Snapshot &) = delete;
        /** @return Native borrow for a single-layer publication; a block requires an explicit layer. */
        CPUNativePagedKVView view() const;
        /** @return Native borrow of one named layer over the original all-layer history. */
        CPUNativePagedKVView view(PhysicalPagePool::FrameLayer layer) const;
        /** @return One immutable page of the exact retained publication. */
        const CPUNativeKVPage *pageAt(std::size_t index) const;
        /** @return Number of retained pages of this bank. */
        std::size_t pageCount() const;
        /** @return A new bounded borrower, or empty when the declared reader envelope is exhausted. */
        std::optional<Snapshot> tryBorrow() const;
        /** @return Whether this snapshot still holds its original bank. */
        bool valid() const noexcept { return table_ != nullptr; }
        /** @return Non-reused bank incarnation for identity checks and evidence. */
        std::uint64_t version() const noexcept { return version_; }
    private:
        friend class CPUFP32PagedKVTable;
        Snapshot(std::shared_ptr<CPUFP32PagedKVTable> table, size_t bank, std::uint64_t version);
        void release() noexcept;
        std::shared_ptr<CPUFP32PagedKVTable> table_;
        size_t bank_ = 0;
        std::uint64_t version_ = 0;
        // NOTE: a snapshot carries NO touch identity. Every successful touch
        // returns a move-only lease that owns its acknowledgement authority;
        // borrowing a snapshot obtains no capability and copies no ordinal
        // (R11: independent borrowers must touch and own their own lease).
    };
    /** @brief Exclusive unpublished bank preparation; abandonment retires its original page owners. */
    class Update final
    {
    public:
        Update() = default;
        ~Update();
        /** @return The monotonic u64 serial of this update's publication root. */
        std::uint64_t version() const noexcept { return version_; }
        Update(Update &&other) noexcept;
        Update &operator=(Update &&other) noexcept;
        Update(const Update &) = delete;
        Update &operator=(const Update &) = delete;
        /**
         * @brief Start an empty update from complete pages of an original snapshot.
         * @param source Exact same-table published snapshot, retained by the caller.
         * @param full_pages Number of complete logical pages to retain, excluding a partial tail.
         * @throws std::invalid_argument On foreign source or an incomplete prefix.
         */
        void retainFullPrefix(const Snapshot &source, std::size_t full_pages);
        /**
         * @brief Execute a synchronous operation over the retained prefix and completed staged layers.
         * @param layer The exact physical layer of every input.
         * @param suffix Ordered live suffix borrows held by the calling transaction.
         * @param heads Local KV heads in the native block.
         * @param dimension Coordinates per local head.
         * @param consume Synchronous callback; neither this view nor its addresses may be retained.
         * @return The exact callback result. No publication is minted.
         */
        template <typename Consumer>
        bool consumeStagedLayer(PhysicalPagePool::FrameLayer layer,
            std::span<const PhysicalPagePool::StagedLayer> suffix, int heads, int dimension,
            Consumer &&consume) const
        {
            const auto view = stagedView(layer, suffix, heads, dimension);
            return std::forward<Consumer>(consume)(view);
        }
        /** @brief Transfer one immutable page publication into the next logical table position. */
        void append(CPUNativeKVPage &&page);
        /** @brief Adopt one shared immutable page reference into the next logical table position. */
        void appendShared(PhysicalPagePool::SharedPage &&shared, int heads, int dimension);
        /**
         * @brief Attach a validated archived prefix into fresh private pages.
         * @param archive Authenticated FP32 attention section (provenance checked).
         * @param grant Caller request with protected growth for every page.
         * @param page_tokens Native block size for page slicing.
         * @param trust_domain Required authenticated isolation domain; any other
         * value refuses before a single byte is staged.
         * @param ancestry_id Required exact ancestry proof identity; a mismatch
         * refuses as an incompatible section, never an interpretation.
         * @note The prefix is materialized privately; no sampler/RNG/history or
         * domain-wide placement state is restored, and the attachment is fully
         * gated by the archive provenance before any byte is copied.
         */
        void attachArchivedPrefix(const PagedKVArchive &archive, PhysicalPagePool::Grant &grant, int page_tokens,
            std::uint64_t trust_domain = 0, std::uint64_t ancestry_id = 0);
        /** @brief Validate and publish a complete nonempty operation bank, without an unowned interval. */
        Snapshot commit();
    private:
        friend class CPUFP32PagedKVTable;
        friend class PooledKVBlockForward;
        Update(std::shared_ptr<CPUFP32PagedKVTable> table, size_t bank, std::uint64_t version);
        /** @return An operation-only view after authenticating every newly staged extent. */
        CPUNativePagedKVView stagedView(PhysicalPagePool::FrameLayer layer,
            std::span<const PhysicalPagePool::StagedLayer> suffix, int heads, int dimension) const;
        void release() noexcept;
        std::shared_ptr<CPUFP32PagedKVTable> table_;
        size_t bank_ = 0;
        std::uint64_t version_ = 0;
    };
    /** @brief Price actual bounded object cells and bank metadata through CPUStorageRoot. */
    static size_t physicalBytes(CPUFP32PagedKVTableGeometry geometry, DeviceId device,
        CPUStoragePlacement placement = CPUStoragePlacement::local());
    /** @brief Materialize the declared metadata once under its original PMA allocator. */
    static std::shared_ptr<CPUFP32PagedKVTable> create(std::shared_ptr<PhysicalMemoryAuthority> authority,
        DeviceId device, CPUFP32PagedKVTableGeometry geometry,
        CPUStoragePlacement placement = CPUStoragePlacement::local());
    ~CPUFP32PagedKVTable();
    /** @brief Admit a live root and optionally seat its exact new-descriptor demand until commit or abort. */
    std::optional<Update> tryBeginUpdate(std::size_t new_descriptors = 0);
    /**
     * @brief Mint the exact typed reference of one live publication (owner only).
     * @param snapshot A live Snapshot of THIS table (the owner holds it; the
     * ref is minted from the publication, never hand-assembled).
     * @param request_id Request identity that owns the slot binding.
     * @param slot Request slot (identity metadata, never a bank).
     * @return A typed ref naming this table's UNIQUE incarnation id, the
     * snapshot's exact monotonic version and the request binding. A caller can
     * never forge a ref for a different table or a different version.
     */
    PagedKVSnapshotRef refFor(Snapshot &snapshot, std::uint64_t request_id, int slot)
    {
        // L2: refs are minted from a LIVE, BOUND publication of THIS table (the
        // owner recorded the binding). A foreign table's snapshot must never
        // mint this table's id with another table's version.
        if (snapshot.table_.get() != this)
            return {}; // Foreign snapshot: no ref (empty = invalid).
        auto &state = require(snapshot.bank_, snapshot.version_, Phase::Published);
        if (state.request_id != request_id || state.slot != slot)
            return {}; // Unbound or mismatched publication: no ref.
        PagedKVSnapshotRef ref;
        ref.authority_id = authority_identity_;
        ref.publication_version = snapshot.version();
        ref.request_id = request_id;
        ref.slot = slot;
        ref.bank_hint = static_cast<int>(snapshot.bank_);
        return ref;
    }

    /**
     * @brief Resolve an exact typed pooled reference (P2 stage pool, J3/K1).
     * @param ref Owner-minted reference naming THIS table's UNIQUE incarnation
     * id and a MONOTONIC publication version (never a bank index) plus the
     * request binding.
     * @return A borrowed snapshot whose version AND request binding match
     * @p ref exactly, or empty when the reference is foreign, superseded,
     * retired, request-mismatched, or the reader envelope is exhausted. The
     * stage then fails; it never silently reads a different bank's (or
     * version's, or request's) history.
     */
    std::optional<Snapshot> resolveSnapshotRef(const PagedKVSnapshotRef &ref);

    /**
     * @brief Record the request binding of one published bank (owner only).
     * @param snapshot Live published snapshot of THIS table.
     * @param request_id Request identity that owns the publication.
     * @param slot Request slot (identity metadata, never a bank).
     * @return False when the snapshot is foreign or not published (L2: binding
     * is recorded before any ref is minted; an unbound bank never resolves).
     */
    bool bindPublication(Snapshot &snapshot, std::uint64_t request_id, int slot);
    /** @brief Freeze new borrows of an exact published version before joining its existing readers. */
    void closeBorrowers(const Snapshot &snapshot);
    /** @return Original PMA instance identity for same-authority admission checks. */
    const PhysicalMemoryAuthority *issuerForAdmission() const noexcept { return authority_.get(); }
    /** @return Authenticated pooled authority identity (J3 ref validation). */
    std::uint64_t authorityIdentity() const noexcept { return authority_identity_; }

    /**
     * @brief Touch one successful attachment (§8.2 effective use).
     * @param snapshot EXACT published snapshot the touch adopted (the table
     * authenticates its bank, version and incarnation against live state;
     * a burned/unpublished version or foreign table refuses).
     * @return A move-only lease owning this touch's acknowledgement authority,
     * or empty with NO state change on rollback-free refusal (duplicate,
     * obsolete, journal full, sealed). The snapshot is never mutated and
     * carries no touch identity; borrowing a snapshot obtains no capability
     * (independent consumers touch and own their own lease).
     */
    std::optional<EffectiveUseLease> touchEffectiveUse(const Snapshot &snapshot);
    /** @return Highest accepted retention watermark (§8.2 ordering point). */
    std::uint64_t effectiveUseWatermark() const noexcept { return effective_use_.watermark(); }
    /** @return Whether @p incarnation may be evicted (all touches acked). */
    bool effectiveUseMayEvict(std::uint64_t incarnation) const noexcept
    {
        return effective_use_.mayEvict(incarnation);
    }
    /** @brief Explicit retirement of one retained replica (refuses while live). */
    bool retireEffectiveUseReplica(std::uint64_t incarnation) noexcept
    {
        return effective_use_.retireReplica(incarnation);
    }
    /** @return Read-only table geometry (page tokens for ref resolution). */
    const CPUFP32PagedKVTableGeometry &tableGeometry() const noexcept { return geometry_; }
    /** @return Admitted bank count (witness class maximum). */
    std::size_t bankCount() const noexcept { return banks_.size(); }
    /** @return Admitted effective-use lease-cell count (witness class maximum). */
    std::size_t leaseCellCount() const noexcept { return effective_use_.leaseCapacity(); }
    /** @brief REAL live class demand (occupied banks and live lease cells). */
    struct LiveClassDemand
    {
        std::size_t occupied_banks = 0; ///< Every non-Free bank (Preparing + Published + readers).
        std::size_t live_leases = 0;    ///< Live effective-use lease cells right now.
    };
    /**
     * @return Observed live class demand; never a hard-coded per-request 1.
     * C4: Preparing banks (open updates/COW) hold REAL banks, so every
     * non-Free phase is counted — a witness must not admit a bank need that
     * exceeds what the table actually has free.
     */
    LiveClassDemand liveClassDemand() const noexcept
    {
        return {occupied_banks_, effective_use_.pendingCount()};
    }
    /** @brief Append-index work, separate from attention and root-list traversal. */
    struct DescriptorLookupWork
    {
        std::uint64_t branch_steps = 0; ///< Critical-bit nodes visited during insertion.
        std::uint64_t candidates = 0;   ///< Existing descriptors compared for an exact key.
        std::uint64_t page_entries_installed = 0; ///< New logical entries, never inherited subtrees.
        std::uint64_t map_chunk_copies = 0; ///< Shared chunks copied by path mutation.
    };
    /** @return Cumulative work done by descriptor insertion or matching on this table. */
    DescriptorLookupWork descriptorLookupWork() const noexcept { return descriptor_lookup_work_; }

private:
    enum class Phase : std::uint8_t { Free, Preparing, Published };
    using Chunk = CPUFP32KVPageMapChunk;
    using ChunkLink = std::uint32_t;
    /** @brief Exact CPU ownership state within the charged metadata root. */
    struct Bank
    {
        std::uint64_t version = 0;
        size_t pages = 0;
        ChunkLink root = Chunk::kEmpty;
        int rows = 0; ///< Exact live shape, validated as pages enter the root.
        size_t readers = 0;
        std::size_t descriptor_seat = 0; ///< Live-slot commitment of this unpublished update only.
        Phase phase = Phase::Free;
        bool accepting_readers = false;
        std::uint64_t request_id = 0; ///< Published request binding (L2: resolve checks it).
        int slot = -1;                ///< Published request slot binding.
        int next_free = -1;           ///< Intrusive free list; valid only in Phase::Free.
    };
    using DescriptorLink = std::uint32_t;
    static constexpr DescriptorLink kBranchTag = DescriptorLink{1} << 31;
    static constexpr DescriptorLink kNoLink = std::numeric_limits<DescriptorLink>::max();
    using DescriptorKey = std::array<std::uint64_t, 4>;

    /** @brief One exact page incarnation, retained until the last root releases it. */
    struct FrameDescriptor
    {
        // First member: the native ordinal view accesses each page at stride * slot.
        CPUNativeKVPage page;
        std::size_t references = 0;
        DescriptorLink next_free = kNoLink;
    };
    /** @brief Compressed binary index over complete descriptor keys.
     *
     * Branches test strictly increasing bit offsets. Internal nodes carry no
     * page owners: N live descriptors need at most N-1 branches, and lookup
     * cannot become a scan of admitted capacity or of hash collisions.
     */
    struct DescriptorBranch
    {
        DescriptorLink children[2];
        unsigned bit;
    };
    CPUFP32PagedKVTable(std::shared_ptr<PhysicalMemoryAuthority> authority, DeviceId device,
        CPUFP32PagedKVTableGeometry geometry, CPUStoragePlacement placement);
    /** @return The complete pool/index/generation/content identity of a live page. */
    static DescriptorKey descriptorKey(const CPUNativeKVPage &page) noexcept;
    /** @return The requested key bit, numbered most-significant first. */
    static unsigned keyBit(const DescriptorKey &key, unsigned bit) noexcept;
    /** @return True only for a tagged internal tree link, never the empty sentinel. */
    static bool isBranch(DescriptorLink link) noexcept { return link != kNoLink && (link & kBranchTag); }
    /** @return An internal branch at the index encoded in the link. */
    DescriptorBranch &branch(DescriptorLink link) noexcept { return descriptor_branches_[link & ~kBranchTag]; }
    /** @brief Intern or retain one exact descriptor and return its stable ordinal. */
    DescriptorLink frameOrdinal(CPUNativeKVPage &&page, bool seated);
    /** @brief Release an update's unconverted live descriptor commitments. */
    void releaseDescriptorSeat(Bank &bank) noexcept;
    /** @brief Release one root reference; unlink and recycle the last owner. */
    void releaseOrdinal(DescriptorLink ordinal) noexcept;
    /** @return One descriptor slot in the stable placement-constructed root. */
    FrameDescriptor &descriptor(std::size_t ordinal) noexcept;
    /** @return Worst-case total chunks for distinct full roots in the admitted bank geometry. */
    static std::size_t chunkCapacity(const CPUFP32PagedKVTableGeometry &geometry);
    /** @return Admitted radix height (a one-chunk history has height zero). */
    static unsigned chunkHeight(std::size_t page_capacity) noexcept;
    /** @return A fresh empty chunk, owned by exactly one root or parent link. */
    ChunkLink acquireChunk() noexcept;
    /** @brief Retain one root or child reference; empty links have no owner. */
    void retainChunk(ChunkLink link) noexcept;
    /** @brief Retire a reference, releasing children only when the chunk loses its last owner. */
    void releaseChunk(ChunkLink link, unsigned height) noexcept;
    /** @brief Authenticate exclusive mutation by cloning a referenced chunk once when shared. */
    Chunk &writableChunk(ChunkLink &link, unsigned height) noexcept;
    /** @brief Insert an already retained descriptor at the end of an unpublished map. */
    void appendOrdinal(Bank &bank, DescriptorLink ordinal) noexcept;
    /** @brief Trim an owned unpublished path without altering any old reader. */
    void trimChunks(ChunkLink &root, unsigned height, std::size_t last_page) noexcept;
    /** @brief Fork a validated run of complete same-table pages into an empty bank. */
    void retainFullPrefix(Bank &destination, const Snapshot &source, std::size_t pages);
    /** @return One descriptor ordinal in a validated map. */
    DescriptorLink pageOrdinal(const Bank &bank, std::size_t page) const noexcept;
    /** @brief Authenticate an original bank incarnation and lifecycle phase. */
    Bank &require(size_t bank, std::uint64_t version, Phase phase);
    /** @brief Retire page referents and free one original bank, never its physical storage. */
    void clear(size_t bank) noexcept;
    /** @brief Release a published bank only after its final borrower retires. */
    void releaseSnapshot(size_t bank, std::uint64_t version) noexcept;
    std::shared_ptr<PhysicalMemoryAuthority> authority_; ///< Original instance identity, not a separate budget.
    std::uint64_t authority_identity_ = 0; ///< UNIQUE per-table incarnation id (process atomic, K1).
    CPUFP32PagedKVTableGeometry geometry_;
    std::uint64_t next_version_ = 0; ///< Monotonic across every bank, including aborted preparations.
    std::uint64_t effective_use_sequence_ = 0; ///< Fresh touch ordinal (§8.2).
    // Stable ordinal payloads and a separately priced, fixed-node exact index.
    AlignedVector<std::byte> frames_bytes_;
    AlignedVector<DescriptorBranch> descriptor_branches_;
    DescriptorLink descriptor_root_ = kNoLink;
    DescriptorLink free_descriptor_ = kNoLink;
    DescriptorLink free_branch_ = kNoLink;
    std::size_t free_descriptor_count_ = 0;
    std::size_t seated_descriptors_ = 0;
    DescriptorLookupWork descriptor_lookup_work_;
    AlignedVector<Chunk> chunks_;
    ChunkLink free_chunk_ = Chunk::kEmpty;
    unsigned chunk_height_ = 0;
    AlignedVector<Bank> banks_;
    std::size_t occupied_banks_ = 0;
    int free_bank_ = -1;
    AlignedVector<EffectiveUseJournal::LeaseCell> use_cells_; ///< PMA-admitted lease cells.
    AlignedVector<EffectiveUseJournal::ReplicaRecord> use_records_; ///< PMA-admitted replica records.
    EffectiveUseJournal effective_use_;       ///< Lease + replica-record journal (non-owning).
};
}
