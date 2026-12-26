/**
 * @file PhysicalPagePool.h
 * @brief PMA-issued CPU page backing and bounded unpublished growth grants.
 *
 * Private append plans and completed CPU byte publications are distinct.
 * These are not yet logical KV-table or operation-readable native views;
 * no kernel/transfer may consume them as such. Physical bytes are claimed by the
 * existing CPUStorageRoot path, not by a second free-byte ledger. Logical
 * commitments protect completion growth without assigning private frame ranges.
 */
#pragma once
#include "kernels/kvcache/KVStorageLayout.h"
#include "memory/CPUStorageRoot.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

namespace llaminar2
{
/** @brief What one frame holds: the same tokens in every section, the sections one after the other. */
struct PageFrameLayout
{
    int tokens = 0;                      ///< Tokens of a full page.
    std::vector<KVPageSection> sections; ///< In the order of their writes.
    /** @return Bytes in use with @p stored tokens, over all sections. */
    std::size_t bytes(int stored) const noexcept
    {
        std::size_t total = 0;
        for (const auto &section : sections) total += section.bytes(stored);
        return total;
    }
    /** @return Bytes of a whole frame. */
    std::size_t bytes() const noexcept { return bytes(tokens); }
    /** @brief Reject a frame that holds nothing, ends inside a row or has no representable size. */
    void validate() const;
    bool operator==(const PageFrameLayout &) const = default;
};

/** @brief Exact immutable pool dimensions. */
struct PhysicalPagePoolGeometry
{
    std::size_t frames = 0;
    std::size_t request_records = 0;
    std::size_t max_pages_per_request = 0;
    PageFrameLayout page;
    /** @brief Reject empty, overflowing or internally inconsistent declarations. */
    void validate() const;
};

/**
 * @brief Single-thread CPU suballocation authority issued only by PMA.
 *
 * Host CPU ownership is intentional. This is not the GPU free-list authority:
 * a future GPU adapter retains immutable host geometry and moves all mutable
 * ownership below to device storage. No CPU mirror may drive GPU decisions.
 */
class PhysicalPagePool final : public std::enable_shared_from_this<PhysicalPagePool>
{
    /** @brief Progress of one uncommitted write, section by section. */
    struct WriteFrontier
    {
        std::size_t section = 0; ///< The first section that is not complete.
        std::size_t copied = 0;  ///< Bytes that were copied into it.
    };

public:
    /** @brief Ordinal of a section within one PMA-owned frame, never a raw byte offset. */
    struct FrameSection { std::size_t index; };
    /** @brief Where the sections of a retained frame lie. */
    struct FrameSections
    {
        std::span<const KVPageSection> layouts;
        std::span<const std::size_t> offsets; ///< Of the first byte of each section in its frame.
    };
    /** @return Original PMA instance this pool was issued from (same authority as the table). */
    [[nodiscard]] const std::shared_ptr<PhysicalMemoryAuthority> &admissionAuthority() const noexcept
    {
        return authority_;
    }
    /** @brief Non-reused incarnation of one privately granted frame. */
    struct FrameHandle
    {
        std::uint64_t pool_identity = 0;
        std::size_t index = 0;
        std::uint64_t generation = 0;
        bool operator==(const FrameHandle &) const = default;
    };
    /** @brief Retain an assigned private incarnation through a bounded setup borrower; no readability implied. */
    class FramePin final
    {
    public:
        FramePin() = default;
        ~FramePin();
        FramePin(FramePin &&other) noexcept;
        FramePin &operator=(FramePin &&other) noexcept;
        FramePin(const FramePin &) = delete;
        FramePin &operator=(const FramePin &) = delete;
        /** @return Exact pinned incarnation; not a native readable view. */
        FrameHandle identity() const noexcept { return handle_; }
    private:
        friend class PhysicalPagePool;
        FramePin(std::shared_ptr<PhysicalPagePool> pool, FrameHandle handle);
        void release() noexcept;
        std::shared_ptr<PhysicalPagePool> pool_;
        FrameHandle handle_;
    };

    /** @brief A finished section of an unpublished write, pinned for one CPU operation.
     *
     * Cancellation cannot recycle the borrowed bytes. This token does not
     * create a committed version or grant a table the right to retain them.
     */
    class StagedSection final
    {
    public:
        StagedSection() = default;
        StagedSection(StagedSection &&other) noexcept;
        StagedSection &operator=(StagedSection &&other) noexcept;
        StagedSection(const StagedSection &) = delete;
        StagedSection &operator=(const StagedSection &) = delete;
        /** @return Exact native bytes of this completed section while the borrow is live. */
        std::span<const std::byte> bytes() const noexcept { return bytes_; }
        /** @return Tokens of the page that the finished write covers. */
        int tokens() const noexcept { return tokens_; }
        /** @return Named section authenticated by the original producer. */
        FrameSection section() const noexcept { return section_; }
        /** @return Original PMA issuer, never a free-capacity observation. */
        const PhysicalMemoryAuthority *issuer() const noexcept { return issuer_; }
    private:
        friend class PhysicalPagePool;
        StagedSection(FramePin pin, FrameSection section, std::span<const std::byte> bytes, int tokens,
            const PhysicalMemoryAuthority *issuer) noexcept;
        FramePin pin_;
        FrameSection section_{0};
        std::span<const std::byte> bytes_;
        int tokens_ = 0;
        const PhysicalMemoryAuthority *issuer_ = nullptr;
    };

    /** @brief Registered synchronous CPU consumer; registration itself pins the old content. */
    class ReadAccess final
    {
    public:
        ReadAccess() = default;
        ~ReadAccess();
        ReadAccess(ReadAccess &&other) noexcept;
        ReadAccess &operator=(ReadAccess &&other) noexcept;
        ReadAccess(const ReadAccess &) = delete;
        ReadAccess &operator=(const ReadAccess &) = delete;
        /** @brief Start the original CPU access to a frame of one section; it must complete before destruction. */
        std::span<const std::byte> beginCPU();
        /** @brief Start the original lease on one explicit section of its retained frame. */
        std::span<const std::byte> beginCPU(FrameSection section);
        /** @brief Retire an actually completed synchronous CPU consumer, never a queued GPU operation. */
        void completeCPU();
    private:
        friend class PhysicalPagePool;
        enum class Phase : std::uint8_t { Registered, Executing, Completed };
        ReadAccess(std::shared_ptr<PhysicalPagePool> pool, FrameHandle handle,
            std::uint64_t version, int tokens);
        void release() noexcept;
        std::shared_ptr<PhysicalPagePool> pool_;
        FrameHandle handle_;
        std::uint64_t version_ = 0;
        int tokens_ = 0;
        Phase phase_ = Phase::Registered;
    };

    class SharedPage;
    class COWPlan;
    /** @brief Immutable completed CPU byte publication, retaining its exact frame incarnation. */
    class CommittedPage final
    {
    public:
        CommittedPage() = default;
        ~CommittedPage();
        CommittedPage(CommittedPage &&other) noexcept;
        CommittedPage &operator=(CommittedPage &&other) noexcept;
        CommittedPage(const CommittedPage &) = delete;
        CommittedPage &operator=(const CommittedPage &) = delete;
        /** @return Completed bytes of a frame of one section; others require a named section. */
        std::span<const std::byte> read() const;
        /** @return Completed immutable extent of one original section. */
        std::span<const std::byte> readSection(FrameSection section) const;
        /** @return The sections of this original pin, or none. */
        FrameSections sections() const noexcept { return pool_ ? pool_->sections() : FrameSections{}; }
        /** @return Original allocation/suballocation issuer identity, never a free-capacity observation. */
        const PhysicalMemoryAuthority *issuer() const noexcept;
        /** @return The EXACT frame incarnation (pool identity + frame index +
         * generation) — the D4 descriptor key: one descriptor per live frame,
         * publication roots reference the ordinal. */
        FrameHandle frameIdentity() const noexcept { return handle_; }
        /** @brief Register one new consumer before view closure or request retirement. */
        ReadAccess registerRead() const;
        /**
         * @brief Publish an immutable shared reference from this exact retained pin.
         * @return One reference in the shared group, with no additional frame charge.
         * @throws std::logic_error If the content is closed, discarded, under
         * mutation, or stale. A retired grant alone does not invalidate its pin.
         */
        SharedPage share() const;
        /** @return The immutable content version; aborted write versions are never reused. */
        std::uint64_t version() const noexcept { return version_; }
        /** @return Tokens that this publication holds in every section. */
        int tokens() const noexcept { return tokens_; }
    private:
        friend class PhysicalPagePool;
        CommittedPage(std::shared_ptr<PhysicalPagePool> pool, FrameHandle handle,
            std::uint64_t version, int tokens);
        void release() noexcept;
        std::shared_ptr<PhysicalPagePool> pool_;
        FrameHandle handle_;
        std::uint64_t version_ = 0;
        int tokens_ = 0;
    };

    /** @brief One immutable shared content reference; the frame retires with its last reference. */
    class SharedPage final
    {
    public:
        SharedPage() = default;
        ~SharedPage();
        SharedPage(SharedPage &&other) noexcept;
        SharedPage &operator=(SharedPage &&other) noexcept;
        SharedPage(const SharedPage &) = delete;
        SharedPage &operator=(const SharedPage &) = delete;
        /** @return Shared bytes of a frame of one section; others require a named section. */
        std::span<const std::byte> read() const;
        /** @return Shared immutable live extent of the named section. */
        std::span<const std::byte> readSection(FrameSection section) const;
        /** @return The sections of this retained shared reference, or none. */
        FrameSections sections() const noexcept { return pool_ ? pool_->sections() : FrameSections{}; }
        /** @return Original physical issuer, never a second capacity ledger. */
        const PhysicalMemoryAuthority *issuer() const noexcept;
        /** @return The EXACT shared frame incarnation (the D4 descriptor key). */
        FrameHandle frameIdentity() const noexcept { return handle_; }
        /** @brief Register one consumer of the shared content before any closure or retirement. */
        ReadAccess registerRead() const;
        /** @return Immutable shared content version. */
        std::uint64_t version() const noexcept { return version_; }
        /** @return Tokens that this reference shares in every section. */
        int tokens() const noexcept { return tokens_; }
        /** @return Another logical reference to the same immutable shared content. */
        SharedPage cloneForBorrow() const;
    private:
        friend class PhysicalPagePool;
        SharedPage(std::shared_ptr<PhysicalPagePool> pool, FrameHandle handle,
            std::uint64_t version, int tokens);
        void release() noexcept;
        std::shared_ptr<PhysicalPagePool> pool_;
        FrameHandle handle_;
        std::uint64_t version_ = 0;
        int tokens_ = 0;
    };

    /** @brief Copy-on-write destination: exact shared tokens first, then fresh private ones. */
    class COWPlan final
    {
    public:
        COWPlan() = default;
        ~COWPlan();
        COWPlan(COWPlan &&other) noexcept;
        COWPlan &operator=(COWPlan &&other) noexcept;
        COWPlan(const COWPlan &) = delete;
        COWPlan &operator=(const COWPlan &) = delete;
        /** @brief Copy the shared source's complete valid extent into the new empty destination. */
        void copySource();
        /** @brief Copy fresh rows of a destination of one section. */
        void copyNext(std::span<const std::byte> source);
        /** @brief Copy the next fresh fragment of the current section after its retained prefix. */
        void copyNext(FrameSection section, std::span<const std::byte> source);
        /** @return A finished section pinned for a synchronous consumer, not a publication. */
        StagedSection stagedSection(FrameSection section) const;
        /** @return Whether fresh rows alias any byte of the exclusive destination. */
        bool overlaps(std::span<const std::byte> source) const;
        /** @brief Publish the completed copy-on-write page as this writer's private publication. */
        CommittedPage commit();
        /**
         * @brief Publish the copied source and only the first @p visible_fresh of the fresh tokens.
         *
         * The publication holds the tokens of the source plus the visible fresh
         * ones. The others stay physically present but are unreadable through
         * any publication, and the next exclusive tail append of the frame
         * overwrites them.
         * @throws std::logic_error Before every section completed, while a staged
         *         borrow of this plan is live, or unless 0 < visible_fresh <= fresh tokens.
         */
        CommittedPage commitVisible(int visible_fresh);
    private:
        friend class PhysicalPagePool;
        COWPlan(std::shared_ptr<PhysicalPagePool> pool, FrameHandle destination,
            FrameHandle source, std::uint64_t destination_version,
            std::uint64_t source_version, int source_tokens, int fresh_tokens);
        void release() noexcept;
        std::shared_ptr<PhysicalPagePool> pool_;
        FrameHandle destination_;
        FrameHandle source_;
        std::uint64_t destination_version_ = 0;
        std::uint64_t source_version_ = 0;
        int source_tokens_ = 0;
        int fresh_tokens_ = 0;
        WriteFrontier frontier_; ///< Fresh progress; copied prefixes are independently authenticated.
        bool source_copied_ = false; ///< Typed phase: fresh fragments require the authenticated source first.
    };
    /** @brief Exclusive CPU append destination; not a readable page or committed history. */
    class AppendPlan final
    {
    public:
        AppendPlan() = default;
        ~AppendPlan();
        AppendPlan(AppendPlan &&other) noexcept;
        AppendPlan &operator=(AppendPlan &&other) noexcept;
        AppendPlan(const AppendPlan &) = delete;
        AppendPlan &operator=(const AppendPlan &) = delete;
        /** @brief Copy exactly the granted new extent of a frame of one section; committed bytes are never overwritten. */
        void copyFrom(std::span<const std::byte> source);
        /** @brief Copy the next fragment of the write extent of a frame of one section. */
        void copyNext(std::span<const std::byte> source);
        /** @brief Copy the next exact fragment of the current named section, rejecting holes and repeats. */
        void copyNext(FrameSection section, std::span<const std::byte> source);
        /**
         * @brief Memory of one section's complete write extent, to be filled in place.
         *
         * The plan keeps the frame exclusive, so it must outlive every writer,
         * also one on another thread. The extent is empty when these tokens
         * complete no row of the section.
         * @throws std::logic_error When the section is complete or a part of it was already copied.
         */
        std::span<std::byte> target(FrameSection section);
        /** @brief Accept the bytes written into target(). Sections complete in their declared order. */
        void complete(FrameSection section);
        /** @brief Accept the bytes that a transfer wrote into target() of every section. */
        void completeAll();
        /** @return A finished section pinned for a synchronous consumer, not a publication. */
        StagedSection stagedSection(FrameSection section) const;
        /** @return Whether source aliases any byte of this original exclusive write extent. */
        bool overlaps(std::span<const std::byte> source) const;
        /** @return Whether the original CPU destination satisfies the producer's positive byte alignment. */
        bool destinationAligned(std::size_t alignment) const;
        /** @brief Publish only after the exact CPU copy completed; cancellation cannot publish. */
        CommittedPage commit();
        /**
         * @brief Publish only the first @p visible tokens of the completed write.
         *
         * The others stay physically present but are unreadable: every
         * publication, view, read and share uses the published extent, and the
         * next exclusive tail append of this frame starts there and overwrites
         * them. No visible token is not a publication: the caller cancels the
         * plan instead.
         * @throws std::logic_error Before every section completed, while a staged
         *         borrow of this plan is live, or unless 0 < visible <= written tokens.
         */
        CommittedPage commitVisible(int visible);
    private:
        friend class PhysicalPagePool;
        AppendPlan(std::shared_ptr<PhysicalPagePool> pool, FrameHandle handle,
            std::uint64_t version, int start, int count,
            bool readers_were_closed, std::size_t open_pins);
        void release() noexcept;
        std::shared_ptr<PhysicalPagePool> pool_;
        FrameHandle handle_;
        std::uint64_t version_ = 0;
        int start_ = 0; ///< Tokens of the page before this write.
        int count_ = 0; ///< Tokens that it adds.
        WriteFrontier frontier_; ///< Monotonic writes of the original append extent, section by section.
        bool readers_were_closed_ = false; ///< Restore only on transaction cancellation.
        std::size_t open_pins_ = 0; ///< Frame pins when the plan opened; more means a live staged borrow.
    };

    /** @brief Move-only unpublished request commitment; destruction rolls it back. */
    class Grant final
    {
    public:
        Grant() = default;
        ~Grant();
        Grant(Grant &&other) noexcept;
        Grant &operator=(Grant &&other) noexcept;
        Grant(const Grant &) = delete;
        Grant &operator=(const Grant &) = delete;
        /** @return False for a moved-from or refused grant. */
        bool valid() const noexcept { return pool_ != nullptr; }
        /** @brief Convert protected growth into one private frame without a physical allocation. */
        FrameHandle assignFrame();
        /** @brief Retire one private frame, restoring protected growth only after its last borrower completes. */
        void discardFrame(FrameHandle handle);
        /** @brief Adopt one more immutable shared reference into this request's logical view. */
        std::optional<SharedPage> adoptShared(const SharedPage &source);
        /** @brief Prepare a copy-on-write destination, or empty before mutation when it cannot fit. */
        std::optional<COWPlan> prepareCOW(const SharedPage &source, int fresh_tokens);
        /** @brief Retain an original private frame without exposing payload or readiness. */
        FramePin pinFrame(FrameHandle handle);
        /** @brief Prepare an exact private append, or defer while an existing borrower pins the frame. */
        std::optional<AppendPlan> prepareAppend(FrameHandle handle, int tokens);
        /**
         * @brief Extend ONE exclusively owned tail publication in place.
         *
         * The writer's own prior `CommittedPage` must hold the only pin.
         * The plan acquires a new pin and writes strictly beyond the old
         * extent in each section. Old retained views keep their original rows;
         * only the newest complete version can open new leases or share.
         * Cancel restores the original admission frontier.
         * @param handle Frame already owned by THIS request record.
         * @param prior The caller's own previous committed tail.
         * @param tokens Fresh tokens appended after the prior extent.
         * @return A plan appending after `prior.tokens()`, or empty when the
         * frame is shared, retiring, foreign, not exclusively pinned by
         * @p prior, or the new extent exceeds the frame.
         */
        std::optional<AppendPlan> prepareExclusiveTail(FrameHandle handle,
            const CommittedPage &prior, int tokens);
        /** @brief Prepare a write only in an empty original private frame; never reinterpret older data. */
        std::optional<AppendPlan> prepareFreshWrite(FrameHandle handle, int tokens);
        /** @return Original physical issuer identity, not another capacity ledger. */
        const PhysicalMemoryAuthority *issuer() const noexcept;
        /** @brief Freeze admission of new readers before joining the existing access frontier. */
        void closeReaders(FrameHandle handle);
        /** @return Current private frame grants in issuance order, not a request's logical KV table. */
        std::span<const FrameHandle> assignedFrames() const;
        /** @return Remaining guaranteed private growth for this unpublished request. */
        std::size_t remainingCommitment() const;
        /**
         * @brief Return every unassigned promise of this grant to the pool.
         *
         * Used when a staged transaction publishes fewer frames than it
         * protected (an MTP verifier whose rejected rows were never
         * published): the request keeps only what it occupies. The protected
         * count drops by exactly remainingCommitment(); assigned frames are
         * unchanged; a second call returns nothing more.
         * @throws std::logic_error For an empty grant, or while a discarded
         *         frame of this grant still waits for its last borrower (that
         *         discard would otherwise restore a promise after the return).
         */
        void returnUnassigned();
    private:
        friend class PhysicalPagePool;
        Grant(std::shared_ptr<PhysicalPagePool> pool, std::size_t record, std::uint64_t generation);
        /** @brief Release exactly this unpublished incarnation, once. */
        void release() noexcept;
        std::shared_ptr<PhysicalPagePool> pool_;
        std::size_t record_ = 0;
        std::uint64_t generation_ = 0;
    };
    /** @return Exact materialized physical BOM for this geometry and placement. */
    static std::size_t physicalBytes(PhysicalPagePoolGeometry geometry, DeviceId device,
        CPUStoragePlacement placement = CPUStoragePlacement::local());
    /**
     * @brief Atomically protect maximum private growth without assigning frames.
     * @param pages Complete declared maximum, including caller-declared transients.
     * @return Empty on ordinary request-record or commitment pressure; no mutation.
     * @throws std::invalid_argument For zero/excess authored demand.
     */
    std::optional<Grant> tryAdmit(std::size_t pages);
    /** @return Immutable dimensions; not an observation of device state. */
    const PhysicalPagePoolGeometry &geometry() const noexcept { return geometry_; }
    /**
     * @return Frames no live request commitment or retained shared page
     * protects: the headroom tryAdmit() can grant now. A shared frame stays
     * protected until its last reader retires.
     */
    std::size_t unprotectedFrames() const noexcept { return geometry_.frames - protected_pages_; }
    /** @return Original PMA instance identity for same-authority admission checks. */
    const PhysicalMemoryAuthority *issuerForAdmission() const noexcept { return authority_.get(); }
    /**
     * @brief Whether one frame of a live grant is this request's exclusive
     * private tail (not shared, not retiring, no foreign pins).
     */
    bool tailFrameExclusive(const Grant &grant, const FrameHandle &handle) noexcept
    {
        try
        {
            (void)require(grant);
            const auto &frame = requireFrame(handle);
            return frame.owned && !frame.shared && !frame.retiring && !frame.writer &&
                frame.record == grant.record_ && frame.request_generation == grant.generation_ &&
                frame.pins == (frame.valid_tokens ? 1u : 0u) &&
                frame.valid_tokens < geometry_.page.tokens;
        }
        catch (...)
        {
            return false;
        }
    }

private:
    friend class PhysicalMemoryAuthority;
    /** @brief One CPU frame owner; no public raw transition or payload pointer. */
    struct Frame
    {
        std::uint64_t generation = 0;
        std::size_t record = 0;
        std::uint64_t request_generation = 0;
        bool return_commitment = false;
        std::size_t pins = 0;
        std::uint64_t next_content_version = 0;
        std::uint64_t committed_version = 0;
        int valid_tokens = 0; ///< The live extent of every section of the committed frame.
        bool writer = false;
        bool readers_closed = false;
        bool owned = false;
        bool retiring = false;
        bool shared = false;
        std::size_t shared_references = 0;
    };
    /** @brief One bounded request commitment, distinct from physical frame capacity. */
    struct Request
    {
        std::uint64_t generation = 0;
        std::size_t remaining = 0;     ///< Unconverted finite-operation grant (G).
        std::size_t assigned = 0;      ///< Occupied frames (O contribution).
        bool live = false;
    };
    PhysicalPagePool(std::shared_ptr<PhysicalMemoryAuthority> authority, DeviceId device,
        PhysicalPagePoolGeometry geometry, CPUStoragePlacement placement, std::uint64_t pool_identity);
    /** @brief Canonical assignability predicate shared by every frame-acquisition path. */
    bool assignable(const Frame &frame) const noexcept
    {
        return !frame.owned && !frame.shared && !frame.retiring && !frame.pins && !frame.writer;
    }
    /** @brief Validate one original grant incarnation before observing its metadata. */
    const Request &require(const Grant &grant) const;
    /** @brief Retire only unpublished private ownership; no native access API exists yet. */
    void release(const Grant &grant) noexcept;
    FrameHandle assign(const Grant &grant);
    FramePin pin(const Grant &grant, FrameHandle handle);
    void unpin(FrameHandle handle) noexcept;
    /** @brief Return one actually retired frame to its original live request's fungible growth, or to free capacity. */
    void reclaim(Frame &frame) noexcept;
    void discard(const Grant &grant, FrameHandle handle);
    std::optional<AppendPlan> prepareAppend(const Grant &grant, FrameHandle handle, int tokens);
    std::optional<AppendPlan> prepareExclusiveTail(const Grant &grant, FrameHandle handle,
        const CommittedPage &prior, int tokens);
    /** @return One exact live or retiring-but-pinned frame, never a reused incarnation. */
    Frame &requireFrame(FrameHandle handle);
    /** @return Where the sections of every frame lie. */
    FrameSections sections() const noexcept { return {geometry_.page.sections, section_offsets_}; }
    /** @return The bytes of a named section that tokens [first, end) fill, after typed bounds validation. */
    std::span<std::byte> extent(FrameHandle frame, FrameSection section, int first, int end);
    /** @brief Move a write past the sections in which tokens [first, end) complete no row. */
    void skipEmpty(WriteFrontier &frontier, int first, int end) const noexcept;
    /** @brief Copy one fragment into the current section of a write of tokens [first, end). */
    void copyFragment(WriteFrontier &frontier, FrameHandle frame, FrameSection section, int first, int end,
        std::span<const std::byte> source);
    /** @return Whether @p source aliases the current section of a write of tokens [first, end). */
    bool aliases(const WriteFrontier &frontier, FrameHandle frame, int first, int end,
        std::span<const std::byte> source);
    /** @brief Authenticate the current live write before touching its exact physical window. */
    Frame &requireWriter(FrameHandle frame, std::uint64_t version);
    /** @brief Pin a producer-validated completed section for one synchronous operation. */
    StagedSection borrowStagedSection(FrameHandle frame, std::uint64_t version, FrameSection section, int tokens);
    ReadAccess registerRead(const CommittedPage &page);
    SharedPage share(const CommittedPage &page);
    std::optional<SharedPage> adoptShared(const Grant &grant, const SharedPage &source);
    std::optional<COWPlan> prepareCOW(const Grant &grant, const SharedPage &source, int fresh_tokens);
    void unshare(FrameHandle handle) noexcept;
    std::shared_ptr<PhysicalMemoryAuthority> authority_; ///< Exact issuer, never an independent capacity observation.
    const std::uint64_t pool_identity_; ///< Non-reused process incarnation, issued at setup only.
    const PhysicalPagePoolGeometry geometry_;
    const std::size_t frame_bytes_;
    const std::vector<std::size_t> section_offsets_; ///< Of each section's first byte in a frame.
    AlignedVector<std::byte> backing_;
    AlignedVector<Frame> frames_;
    AlignedVector<Request> requests_;
    AlignedVector<FrameHandle> request_frames_;
    std::size_t protected_pages_ = 0; ///< Assigned plus remaining commitments, not physical bytes.
};
}
