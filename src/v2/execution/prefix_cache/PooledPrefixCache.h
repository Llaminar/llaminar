/**
 * @file PooledPrefixCache.h
 * @brief Cached prompts of the paged KV pool: index, retention and tiers.
 *
 * Content. An entry is one finished prompt: its exact tokens and KV pages and,
 * optionally, the unsampled logits of its last token and complete recurrent
 * states at saved boundaries (hybrid models). Lookup compares tokens, never
 * hashes, and finds the longest usable boundary.
 *
 * Tiers. RAM holds the leading pages of an entry. They are immutable and shared
 * with running requests and with other entries. Disk holds complete entries.
 * Nothing moves while the pool has room. Under pressure the lowest-ranked
 * entries give up exactly the missing pages, last page first. With a disk tier
 * an entry is written once, as a whole, before its first page leaves RAM.
 * Later pages then leave without I/O, and a page that is on disk for another
 * entry is not written again. Without a disk tier the last pages are dropped
 * and the entry stays usable up to where it now ends.
 *
 * Other servers. Prompts that a server with the same model and settings has on
 * disk are entries here too. They are read like stored ones and need no copy of
 * their own, but the other server decides how long they exist. When one is gone
 * the entry keeps what RAM holds, or leaves.
 *
 * Waiting. Disk work never runs on the calling thread. makeRoom(), imageRoom()
 * and load() start it and report that the caller has to wait. poll() installs
 * what has finished. An entry that is being written or read keeps its place;
 * a pinned entry also keeps its pages.
 *
 * Every method belongs to the thread that drives the serving session.
 */
#pragma once

#include "execution/prefix_cache/PooledPages.h"
#include "execution/prefix_cache/PooledPrefixStore.h"
#include "execution/prefix_cache/PrefixCacheTelemetry.h"
#include "execution/prefix_cache/RetentionOwner.h"
#include "execution/serving/PooledRecurrentCheckpoints.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
/** @brief What a prompt offers to later requests besides its KV pages. */
struct PrefixContent
{
    /** @brief Complete recurrent state after the first @p tokens tokens. */
    struct Checkpoint
    {
        int tokens = 0;
        PooledRecurrentCheckpointBank::Image image; ///< In RAM, or null.
        bool stored = false;                        ///< On disk with the rest of its entry.
    };
    std::vector<std::int32_t> tokens;
    std::shared_ptr<const std::size_t> terminal; ///< Row with what follows the last token (PromptEnd), or null.
    std::vector<Checkpoint> checkpoints;         ///< In increasing token order (hybrid models only).
    RetentionIntent intent;
    std::uint64_t used_seconds = 0;              ///< Wall time from which the retention priority runs.
};

/** @brief What a forward of the last prompt token leaves for the first decision. */
struct PromptEnd
{
    std::span<const float> logits; ///< Unsampled.
    std::span<const float> hidden; ///< With MTP: the hidden state that waits for the next token.
};

/** @brief How much of a cached or running prompt a new request can use. */
struct PrefixMatch
{
    std::size_t rows = 0;
    bool end = false;   ///< The whole other prompt, with its PromptEnd.
    bool exact = false; ///< That is also the whole new prompt, so no token has to be computed.
};

class PooledPrefixCache final
{
public:
    using Clock = std::function<std::uint64_t()>;
    static std::uint64_t wallSeconds() noexcept;

    /** @brief Whether space exists now, after disk work in progress, or not at all. */
    enum class Room { Ready, Waiting, None };

    /** @brief One read from disk. Every request that needs the entry waits for the same one. */
    struct Load
    {
        bool finished = false;
        bool gone = false;  ///< Another server removed the prompt first. Look for another match.
        std::string error;  ///< Why the stored prompt is unusable; empty on success.
    };

    struct Entry
    {
        std::uint64_t id = 0;
        PrefixContent content;
        std::shared_ptr<const PooledPages> ram; ///< Whole leading pages or the complete prompt; null when all left.
        std::optional<std::uint32_t> stored;       ///< Entry of the store while the complete prompt is on disk.
        SharedPromptRef shared;                    ///< The same prompt in another server's file, or null.
        std::shared_ptr<Load> load;                ///< The read in flight that extends `ram`.
        int pins = 0;                              ///< Requests that are about to attach this entry.
        bool saving = false;                       ///< A write is in flight.
        bool unsavable = false;                    ///< The last write failed.
        bool fresh_copy = false;                   ///< The disk copy was written for the pages that leave next.

        PooledRows residentRows() const noexcept { return ram ? ram->rows() : PooledRows{}; }
        std::size_t residentPages() const noexcept { return ram ? ram->framePages() : 0; }
        bool onDisk() const noexcept { return stored || shared; }
    };

    /**
     * @brief The rows of a suspended request.
     *
     * Its pages count as idle, but they leave RAM after every cached prompt,
     * last page first, and each only after it has a copy in the disk space that
     * reserveDisk() has set aside. Nothing else removes them until the request
     * continues or ends.
     */
    struct Suspended
    {
        std::uint64_t age = 0;                     ///< Admission order. The youngest yields first.
        PooledRows rows;
        int page_tokens = 0;
        std::shared_ptr<const PooledPages> ram; ///< All rows, or whole leading pages; null when all left.
        std::vector<StoredExtentRef> copies;       ///< By page; null where none exists.
        std::size_t saving = 0;                    ///< Pages whose write is in flight. They have their place already.
        bool returning = false;                    ///< The request gets its pages back, so they are held.
        std::shared_ptr<Load> load;                ///< The read that completes `ram`, until the request attaches it.
        std::string error;                         ///< Why the request cannot continue; empty while it can.

        std::size_t residentPages() const noexcept { return ram ? ram->framePages() : 0; }
        std::size_t missingPages() const noexcept { return copies.size() - residentPages(); }
        /** @return Pages that still need a place on disk before they can leave. */
        std::size_t unsavedPages() const noexcept
        {
            return static_cast<std::size_t>(std::count(copies.begin(), copies.end(), nullptr)) - saving;
        }
    };

    /**
     * @param histories The pool's page classes; their instances must outlive the cache.
     * @param capacity Admitted number of prompts, running and cached together.
     */
    PooledPrefixCache(PooledHistories histories, std::size_t capacity, Clock clock = wallSeconds);
    /** @brief See PooledHistories::setZeroStart(). */
    void setZeroStart() noexcept { histories_.setZeroStart(); }
    /** @brief Finish writes in flight. RAM content ends here; stored prompts stay. */
    ~PooledPrefixCache();
    PooledPrefixCache(const PooledPrefixCache &) = delete;
    PooledPrefixCache &operator=(const PooledPrefixCache &) = delete;

    // ----- Setup: once each, before the first request -----

    /** @brief Keep prompt ends in @p rows admitted rows, at least one per seat.
     * @param hidden Width of the hidden state that MTP needs besides the logits; zero without MTP. */
    void bindTerminalRows(int vocab, int hidden, std::size_t rows, DeviceId device,
        std::shared_ptr<PhysicalMemoryAuthority> authority);
    /** @brief Require a recurrent state at every reused boundary. Zero images reuse nothing. */
    void bindRecurrent(IServingSeatState &seats, std::size_t images, DeviceId device,
        std::shared_ptr<PhysicalMemoryAuthority> authority);
    void bindTelemetry(std::shared_ptr<PrefixCacheTierTelemetry> ram, std::shared_ptr<PrefixCacheTierTelemetry> disk);
    /**
     * @brief Add the disk tier and take over the prompts an earlier server left. Call last.
     * @param producer prefixProducerIdentity(); 0 is refused before the directory is touched.
     * @param wakeup Called on another thread when poll() has something to do; may be empty.
     * @param look_interval Shortest time between two looks at the files of other servers.
     * @param ranks The ranks with the other shards of the same prompts, or null without any.
     * @throws std::invalid_argument When the program has no identity, or the directory or the quota cannot be used, on any rank.
     */
    void bindDisk(const PooledDiskTier &tier, std::uint64_t producer, std::function<void()> wakeup,
        std::chrono::milliseconds look_interval = std::chrono::seconds(1), IPrefixRanks *ranks = nullptr);

    // ----- Content of running prompts -----

    bool terminalEnabled() const noexcept { return vocab_ != 0; }
    /** @brief Copy a prompt end into a kept row. @return Null when every row is in use. */
    std::shared_ptr<const std::size_t> keepTerminal(PromptEnd end);
    /** @return The kept prompt end; valid while @p row is held. */
    PromptEnd terminalRow(const std::shared_ptr<const std::size_t> &row) const noexcept;
    /** @return The recurrent images of a hybrid model, else null. */
    PooledRecurrentCheckpointBank *recurrent() const noexcept { return recurrent_.get(); }
    /** @brief Save the committed recurrent state of a seat after @p tokens tokens of its prompt.
     * @return False when no image was free; the boundary is then not reusable. */
    bool capture(PrefixContent &content, int tokens, int seat);
    /** @brief Start writing idle prompts so that @p wanted images can be taken without losing one. */
    void expectImages(std::size_t wanted);

    // ----- Index -----

    /**
     * @brief The longest boundary of @p content that @p prompt can start from.
     * @param available Rows of @p content that exist.
     * @param terminal Whether its PromptEnd exists.
     * @param resident_only Ignore recurrent states that are only on disk.
     */
    PrefixMatch match(const PrefixContent &content, PooledRows available, bool terminal,
        std::span<const std::int32_t> prompt, bool resident_only) const;
    /**
     * @brief The entry that covers most of @p prompt; content in RAM wins a tie.
     * @param resident_only Consider only what is in RAM now.
     */
    Entry *find(std::span<const std::int32_t> prompt, PrefixMatch &best, bool resident_only);
    /** @return Whether an attach of @p match needs nothing from disk. */
    bool resident(const Entry &entry, PrefixMatch match) const;
    /** @return The entry, or null once it is gone. */
    Entry *entry(std::uint64_t id);
    /** @brief Ask the disk tier for prompts that other servers have published. poll() brings them. */
    void lookAround() { if (store_) store_->lookAround(); }
    /** @brief A request attached the entry: renew its priority and keep the longer one. */
    void use(Entry &entry, std::uint64_t start_seconds, RetentionIntent requested);
    /** @brief Protect an entry until a request has attached it. */
    void pin(Entry &entry);
    void unpin(std::uint64_t id);
    /** @brief Remove the lowest-ranked entries until @p running requests fit beside the rest.
     * @return False when too many entries are pinned or moving. */
    bool reserve(std::size_t running);
    /** @brief Keep the prompt of a seat. What does not fit is not kept; nothing fails. */
    void retain(PrefixContent content, std::size_t slot);
    /** @brief The same for pages that belong to no seat. If they have fewer rows than the prompt, its beginning is kept. */
    void retain(PrefixContent content, std::shared_ptr<const PooledPages> pages);

    // ----- Movement -----

    /**
     * @brief Give idle pages back until the pool has @p frames free frames.
     * @param suspended Whether suspended requests yield too when the cached prompts are not enough.
     */
    Room makeRoom(std::size_t frames, bool suspended = true);
    /** @return Frames that makeRoom() could give back in total. */
    std::size_t idleFrames() const;
    /** @brief Make the recurrent image free that load() needs for @p match, if it needs one. */
    Room imageRoom(const Entry &entry, PrefixMatch match);
    /** @return Frames that load() takes from the pool. */
    std::size_t missingPages(const Entry &entry, PrefixMatch match) const noexcept;
    /**
     * @brief Read what @p match needs back into the entry, or join the read in flight.
     * @return Null when a frame or an image is not free after all.
     */
    std::shared_ptr<Load> load(Entry &entry, PrefixMatch match);

    /**
     * @brief Write the prompts that are only in RAM, because the server ends normally.
     *
     * Blocks until that is done. The highest-ranked prompts go first, so none
     * of them takes the place of a stored one that ranks higher.
     */
    void persist();

    // ----- Suspended requests -----

    /**
     * @brief Take over the rows of a request that stops for now.
     * @param age Its admission order.
     * @param copies Disk copies of its first full pages that are still valid; may be empty.
     */
    std::shared_ptr<Suspended> suspend(PooledPages rows, std::uint64_t age, std::vector<StoredExtentRef> copies);
    /** @return The suspended requests, youngest first. */
    std::vector<std::shared_ptr<Suspended>> suspended() const;
    /** @brief Read the missing pages of a returning request. Its `load` ends when all rows are in RAM.
     * @return False when the frames are not free after all. */
    bool load(const std::shared_ptr<Suspended> &request);
    /** @brief Use pages that are in RAM for somebody else instead of reading them again. */
    void shareResident(Suspended &request) const;
    /** @return Frames the request takes from those that are free or idle now, to have all rows in RAM. */
    std::size_t framesToReturn(const Suspended &request) const;
    /** @return Whether running requests could move @p pages pages to disk, at the cost of cached prompts. */
    bool canReserveDisk(std::size_t pages);
    /** @brief Set that space aside instead of the earlier amount. @return False when it does not exist. */
    bool reserveDisk(std::size_t pages);

    /** @brief Install finished disk work. @return Whether there was any. */
    bool poll() { return poll(finished()); }
    /** @return The numbers of finished transfers, in the order in which they ended. */
    std::vector<std::uint64_t> finished() const { return store_ ? store_->finished() : std::vector<std::uint64_t>{}; }
    /** @brief Wait for these transfers and install them in this order. */
    bool poll(const std::vector<std::uint64_t> &transfers);
    bool ready() const { return store_ && store_->ready(); }
    bool busy() const { return store_ && store_->busy(); }
    /** @brief Block until ready() or until nothing is in flight. */
    void wait() const { if (store_) store_->wait(); }

    /** @brief Publish the bytes and prompts each tier holds. */
    void publishOccupancy();
    std::uint64_t now() const noexcept { return clock_(); }
    std::size_t size() const noexcept { return entries_.size(); }
    std::size_t capacity() const noexcept { return capacity_; }
    const std::map<std::uint64_t, Entry> &entries() const noexcept { return entries_; }
    const PooledPrefixStore *disk() const noexcept { return store_.get(); }

private:
    /** @brief The frame of a running request or a pinned entry; it cannot be given back. */
    static constexpr std::uint32_t kHeld = UINT32_MAX;
    /** @return Per pool frame, how many releasable entries read it, or kHeld. */
    std::vector<std::uint32_t> frameReaders() const;
    /** @return Entries that may yield, first to go first. Invalid once one of them is removed. */
    std::vector<Entry *> victims();
    /** @brief Visit victims() until @p visit returns true. It may remove entries: those are skipped. */
    template <typename Visit> bool visitVictims(Visit &&visit);

    std::size_t pagesFor(std::size_t rows) const noexcept { return (rows + page_tokens_ - 1) / page_tokens_; }

    /** @brief Remove RAM pages from @p pages on. Content without a disk copy ends there. */
    void cut(Entry &entry, std::size_t pages);
    /** @brief Shorten an entry to what RAM still holds, or remove it when nothing is usable. */
    void truncate(Entry &entry);
    /** @brief Remove this server's disk copy. Without another one the entry keeps what RAM holds. */
    void dropStored(Entry &entry);
    /** @brief No disk copy is left: end the entry where RAM ends. */
    void leaveDisk(Entry &entry);
    /** @brief Follow the prompts in the files of other servers. */
    void syncShared();
    void remove(Entry &entry);

    /** @brief Start writing a complete entry, or wait for a write that brings some of its pages.
     * @return False when the disk tier has no place for it. */
    bool save(Entry &entry);
    /** @return Whether somebody besides @p self is writing the page in this frame now. */
    bool beingWritten(const PooledFrame &frame, std::size_t page, const Suspended *self) const;
    /** @brief Evict stored prompts until @p slots are free, or none at all.
     * @param entry Only those that rank below it; null for any. */
    bool makeDiskRoom(std::size_t slots, const Entry *entry);
    /** @brief See that the pages from @p first on get a copy. @return False when all have one already. */
    bool save(const std::shared_ptr<Suspended> &request, std::size_t first);
    void adopt(PooledPrefixStore::Found found);
    /** @brief Keep of what the ranks have found only the prompts that all of them have, in one order. */
    void keepCommon(std::vector<PooledPrefixStore::Found> &found, IPrefixRanks &ranks);
    /** @return Whether pages, logits and states have the sizes this server uses. */
    bool fits(std::size_t tokens, const StoredPrompt &prompt) const;
    /** @return What an entry has on disk, in this server's file when it is there. */
    const StoredPrompt &stored(const Entry &entry) const
    {
        return entry.stored ? store_->prompt(*entry.stored) : entry.shared->parts;
    }
    /** @return Whether the logits after the last token are on disk, in the size this server uses. */
    bool storedTerminal(const Entry &entry) const
    {
        return entry.onDisk() && vocab_ && stored(entry).terminal && stored(entry).terminal->bytes == terminalFloats() * sizeof(float);
    }
    /** @return Bytes of an entry's pages, logits and recurrent states on disk. */
    std::size_t storedBytes(const Entry &entry) const;
    /** @return The recurrent state of a stored entry at one boundary. */
    const StoredExtentRef &storedState(const Entry &entry, int tokens) const;

    std::shared_ptr<const std::size_t> takeTerminalRow();
    /** @brief Drop the image an idle entry can best do without. @param clean Only one with a disk copy. */
    bool dropImage(bool clean, bool for_prompt_end);

    /** @return The disk copy of a full page in this frame, or null. */
    StoredExtentRef copyOf(const PooledFrame &frame) const;
    /** @brief Remember which disk extents hold the pages of @p ram.
     * @param rows Rows that @p pages hold. Only pages that are full there are copies for others too. */
    void noteCopies(const PooledPages &ram, const std::vector<StoredExtentRef> &pages, PooledRows rows);
    std::size_t terminalFloats() const noexcept { return vocab_ + hidden_; }

    void observeRam(PrefixTierEvent event, std::size_t bytes) const;
    void observeDisk(PrefixTierEvent event, std::size_t bytes) const;

    /** @return The pool whose frames decide about room. */
    PhysicalPagePool &pool() const noexcept { return histories_.main().pool(); }

    PooledHistories histories_;
    const std::size_t capacity_;
    const std::size_t page_tokens_;
    const Clock clock_;
    RetentionOwner owner_;
    std::uint64_t next_id_ = 1;
    /** @brief By main frame: a full page that starts there, and its disk copy. */
    std::vector<std::pair<PooledFrame, std::weak_ptr<const StoredExtent>>> copies_;
    std::shared_ptr<PrefixCacheTierTelemetry> ram_telemetry_, disk_telemetry_;

    // Rows, images and pages are released by their last reference, so their
    // owners are declared before everything that can hold one.
    std::size_t vocab_ = 0, hidden_ = 0;
    AlignedVector<float> terminal_rows_;
    std::vector<std::size_t> free_terminal_rows_;
    std::unique_ptr<PooledRecurrentCheckpointBank> recurrent_;
    std::vector<std::weak_ptr<Suspended>> suspended_; ///< Each belongs only to the seat of its request.
    /**
     * @brief Memory for pages that are read from disk, or nothing while too many such reads are under way.
     *
     * A cancelled request leaves its read behind and frees its seat, so the seats do not bound them. Each one holds a
     * record of the page pool, and the requests that run need theirs.
     */
    std::optional<PooledPagesImport> beginImport(std::shared_ptr<const PooledPages> head, PooledRows rows);
    std::size_t imports_ = 0; ///< Those under way.
    /**
     * @brief Writes of suspended requests under way.
     *
     * Such a request can go on or be cancelled before its write ends, and then start the next one. Each write holds a
     * root of the page table, so their number is limited like that of the reads.
     */
    std::size_t suspended_writes_ = 0;
    std::map<std::uint64_t, Entry> entries_;
    std::uint64_t shared_revision_ = 0;
    std::unique_ptr<PooledPrefixStore> store_; ///< Destroyed first: its transfers hold rows, images and pages.
};
} // namespace llaminar2
