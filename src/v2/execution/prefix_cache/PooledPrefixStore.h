/**
 * @file PooledPrefixStore.h
 * @brief Disk tier of the pooled prefix cache: one file of fixed-size slots.
 *
 * File. The quota is divided once into a header, a table of prompt entries and
 * slots of one KV page each. Every piece of content (a page, a logits row, a
 * recurrent state, the manifest of a prompt) occupies whole slots. The file can
 * therefore never grow past the quota, whatever is written or evicted. Slots
 * are reference counted in memory: prompts that share leading pages share
 * their slots, and a page that is already on disk is never written again.
 *
 * Crash safety. A prompt becomes visible by one sector write into the entry
 * table, after its content and its manifest are synced. An entry is cleared and
 * synced before a slot it used is written again. A crash leaves either a
 * complete prompt or none. Every extent has its own digest, checked on each read.
 *
 * Ownership. The store holds the extents of every visible prompt until erase().
 * A caller can therefore not free a slot that the file still names.
 *
 * Threads. One worker thread does all I/O, directly between the caller's memory
 * and the file, so there is no staging buffer to charge. Everything else,
 * including the release of an extent, belongs to the thread that owns the
 * store. Writes and removals run in submission order. Reads may overtake them:
 * a read only names content whose write has finished, and its references keep
 * the slots from being reused.
 *
 * Several servers. Each running server writes one file, which it keeps locked.
 * It also reads the files of the others: lookAround() lists their prompts, and a
 * read checks digests as always. Another server may remove a prompt at any time,
 * so such a read can end with the prompt gone, which is not an error. A file that
 * a stopped server left behind counts against this server's quota. It is taken
 * over at the next start, or removed when its space is needed.
 *
 * Several ranks. The ranks of one server have a file each, and their transfers
 * have the same numbers. One rank says which transfers have finished. The others
 * wait for theirs, and a transfer that failed on one rank has failed on all. Such
 * a server neither reads the files of others nor leaves the ones it finds.
 */
#pragma once

#include "execution/prefix_cache/IPrefixRanks.h"
#include "execution/prefix_cache/RetentionOwner.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace llaminar2
{
/** @brief An open file of page slots. */
struct PrefixStoreFile;

/** @brief Immutable bytes on disk. Dropping the last reference frees the slots of this store. */
struct StoredExtent
{
    std::vector<std::uint32_t> slots;
    std::uint64_t bytes = 0;
    std::uint64_t digest = 0; ///< Valid once the write that fills the extent has finished.
    std::shared_ptr<const PrefixStoreFile> file; ///< Another server's file, or null for this store's own.
};
using StoredExtentRef = std::shared_ptr<const StoredExtent>;

/** @brief One cached prompt with every part it has on disk. */
struct StoredPrompt
{
    /** @brief Complete recurrent state after the first @p tokens tokens. */
    struct Checkpoint
    {
        int tokens = 0;
        StoredExtentRef state;
    };
    std::vector<std::int32_t> tokens;    ///< Exact ancestry of everything below.
    std::vector<StoredExtentRef> pages;  ///< KV pages in order; the last one may be partly filled.
    StoredExtentRef terminal;            ///< Unsampled logits of the last token, or null.
    std::vector<Checkpoint> checkpoints; ///< In increasing token order (hybrid models only).
    RetentionIntent intent;
    std::uint64_t used_seconds = 0;      ///< Wall time from which the retention priority runs.
};

/** @brief A prompt in the file of another server. It can disappear at any time. */
struct SharedPrompt
{
    std::vector<std::int32_t> tokens;
    StoredPrompt parts; ///< Without tokens, as PooledPrefixStore::prompt().
    std::shared_ptr<const PrefixStoreFile> file;
    std::uint32_t entry = 0;
    std::uint64_t manifest_digest = 0; ///< Tells this prompt from a later one in the same entry.
};
using SharedPromptRef = std::shared_ptr<const SharedPrompt>;

/**
 * @brief Identity of the program that computed the cached bytes: its GNU build ID and the instruction set.
 * @param arithmetic Whatever else decides about the bytes, for example the kernels of a GPU.
 * @return 0 when the linker wrote no build ID, or on a platform without one. PooledPrefixStore refuses it.
 */
std::uint64_t prefixProducerIdentity(std::uint64_t arithmetic = 0);

class PooledPrefixStore final
{
public:
    struct Config
    {
        std::string directory;        ///< Engine-owned directory; created when missing.
        std::size_t quota = 0;        ///< Largest size of the file.
        std::size_t page_bytes = 0;   ///< Bytes of one full KV page; the slot size is this, rounded up.
        std::uint64_t producer = 0;   ///< prefixProducerIdentity(); 0 is refused.
        std::uint64_t layout = 0;     ///< Everything else the bytes depend on.
        std::function<void()> wakeup; ///< Called on the worker thread after each finished write or read.
        std::chrono::milliseconds look_interval{1000}; ///< Shortest time between two looks at other files.
        IPrefixRanks *ranks = nullptr; ///< The ranks of this server, or null for a server of one.
    };
    /** @brief A prompt that an earlier server left. prompt() has its parts. */
    struct Found
    {
        std::uint32_t entry = 0;
        std::vector<std::int32_t> tokens;
    };
    /** @brief One new extent and the pieces of memory that hold its bytes. */
    struct Write
    {
        std::shared_ptr<StoredExtent> extent;
        std::vector<std::span<const std::byte>> source;
    };
    /** @brief One finished extent and the pieces of memory that receive it. */
    struct Read
    {
        StoredExtentRef extent;
        std::vector<std::span<std::byte>> destination;
    };
    /** @brief How a transfer ended. */
    struct Outcome
    {
        std::string error; ///< Empty on success and when the prompt is gone.
        bool gone = false; ///< The other server removed the prompt; nothing was read.
        bool ok() const noexcept { return error.empty() && !gone; }
    };
    /** @brief Runs in poll(). Owns the memory of the transfer. */
    using Done = std::function<void(const Outcome &outcome)>;

    /** @return Slots a quota provides, or 0 when it cannot hold one page and its manifest. */
    static std::size_t slotCount(std::size_t quota, std::size_t page_bytes) noexcept;

    /**
     * @brief Open and lock the file, and read the prompts an earlier server left in it.
     * @throws std::invalid_argument When the directory, the lock or the quota cannot be used.
     */
    explicit PooledPrefixStore(Config config);
    /** @brief Finish accepted work, then release the file. Published prompts stay. */
    ~PooledPrefixStore();
    PooledPrefixStore(const PooledPrefixStore &) = delete;
    PooledPrefixStore &operator=(const PooledPrefixStore &) = delete;

    /** @return The complete prompts found at startup, least recently used first. Call once. */
    std::vector<Found> takeFound() { return std::move(found_); }

    /** @return Slots that hold @p bytes. */
    std::size_t slotsFor(std::size_t bytes) const noexcept { return (bytes + slot_bytes_ - 1) / slot_bytes_; }
    /** @return Bytes of a manifest with these counts; @p slots is the total over its extents. */
    static std::size_t manifestBytes(std::size_t tokens, std::size_t checkpoints, std::size_t extents,
        std::size_t slots) noexcept;
    /**
     * @brief Set @p slots free slots aside for running requests, instead of the earlier number.
     * @return False, with nothing changed, when so many are not free.
     */
    bool reserve(std::size_t slots);
    /** @return Slots that are set aside and not used yet. */
    std::size_t reserved() const noexcept { return reserved_; }
    /** @return Most slots reserve() can set aside when @p entries are erased and abandoned files go. */
    std::size_t reservable(std::span<const std::uint32_t> entries) const { return free_slots_->size() + slotsFreedBy(entries); }
    /** @return Slots for new content, or empty when they are not free.
     * @param reserved Take them from those that reserve() has set aside. */
    std::shared_ptr<StoredExtent> allocate(std::size_t bytes, bool reserved = false);
    /**
     * @brief Write new extents, then make the prompt that uses them visible.
     *
     * The prompt is visible under the returned entry once @p done has run
     * without an error. After an error nothing of it remains.
     * @param prompt Every extent it names is finished or part of @p writes.
     * @return Empty, with nothing accepted, when no entry or no slot for the
     *         manifest is free.
     */
    std::optional<std::uint32_t> write(std::vector<Write> writes, StoredPrompt prompt, Done done);
    /** @brief Write new extents that belong to a running request. They last as long as their references. */
    void write(std::vector<Write> writes, Done done);
    /** @return What a visible prompt has on disk. Its tokens are not kept here. */
    const StoredPrompt &prompt(std::uint32_t entry) const { return published_.at(entry).prompt; }
    /** @return Slots that return when exactly these prompts are erased. */
    std::size_t slotsFreedBy(std::span<const std::uint32_t> entries) const;
    /**
     * @brief Read finished extents and check their digests.
     * @param shared The prompt they belong to when it is another server's, else null.
     */
    void read(std::vector<Read> reads, SharedPromptRef shared, Done done);
    /** @brief Remove a prompt. The slots that no other prompt and no running read uses are free at once. */
    void erase(std::uint32_t entry);
    /** @brief Update when a stored prompt was last used, so that its rank survives a restart. */
    void touch(std::uint32_t entry, RetentionIntent intent, std::uint64_t used_seconds);

    /** @brief Look for prompts of other servers, at most once per second. poll() installs the result. */
    void lookAround();
    /** @return Whether the result of a look is still to come. */
    bool looking() const noexcept { return looking_; }
    /** @return The prompts in other files, as last seen, most recently used first. */
    const std::vector<SharedPromptRef> &shared() const noexcept { return shared_; }
    /** @return Changes with every result that poll() installs. */
    std::uint64_t sharedRevision() const noexcept { return shared_revision_; }
    /** @brief Give up the file of a stopped server to free its space. @return False when there is none. */
    bool dropAbandonedFile();

    /** @brief Run the handler of every finished transfer. @return How many ran. Never blocks. */
    std::size_t poll() { return poll(finished()); }
    /** @return The numbers of the finished transfers, in the order in which they ended. */
    std::vector<std::uint64_t> finished() const;
    /** @brief Wait for these transfers and run their handlers in this order. */
    std::size_t poll(const std::vector<std::uint64_t> &transfers);
    /** @brief Wait for all transfers and run their handlers in the order of their submission. */
    void settle() { (void)poll({pending_.begin(), pending_.end()}); }
    /** @return Whether poll() has a handler to run. */
    bool ready() const;
    /** @return Whether a transfer was accepted whose handler has not run. */
    bool busy() const;
    /** @brief Block until ready(), or return at once when nothing is in flight. */
    void wait() const;

    std::size_t slots() const noexcept { return slots_; }
    /** @return Slots that prompts may use now. Space of abandoned files is not free. */
    std::size_t freeSlots() const noexcept
    {
        return free_slots_->size() - std::min(free_slots_->size(), abandonedSlots() + reserved_);
    }
    std::size_t usedBytes() const noexcept { return (slots_ - free_slots_->size()) * slot_bytes_; }
    std::size_t slotBytes() const noexcept { return slot_bytes_; }
    const std::string &path() const noexcept { return path_; }
    /** @return Position of one slot in the file. */
    std::uint64_t offsetOf(std::uint32_t slot) const noexcept;

private:
    struct FileEntry;
    struct Job;
    struct Neighbour;
    /** @brief A file without a running server. */
    struct Abandoned
    {
        std::string path;
        std::size_t slots = 0;
        std::uint64_t used_seconds = 0;
    };
    using File = std::shared_ptr<const PrefixStoreFile>;
    struct Published
    {
        StoredPrompt prompt;
        StoredExtentRef manifest;
    };

    void chooseFile();
    void adopt();
    /** @brief Turns slot numbers of a manifest into an extent, or null when they cannot be right. */
    using Claim = std::function<StoredExtentRef(std::vector<std::uint32_t> slots, std::uint64_t bytes, std::uint64_t digest)>;
    std::optional<Published> readPrompt(const PrefixStoreFile &file, const FileEntry &entry, const Claim &claim) const;
    void inspectNeighbours();
    void installNeighbours();
    std::size_t abandonedSlots() const noexcept;
    std::vector<std::byte> serialize(const StoredPrompt &prompt) const;

    void submit(std::unique_ptr<Job> job);
    void run();
    bool put(const StoredExtent &extent, const std::vector<std::span<const std::byte>> &parts) const;
    std::string writeExtents(Job &job);
    std::string writePrompt(Job &job);
    void readExtents(Job &job) const;
    void removeAbandoned(const std::string &path);
    bool writeEntry(std::uint32_t index, const FileEntry &entry);
    bool sync();
    template <typename Byte, typename Transfer>
    bool transfer(const StoredExtent &extent, const std::vector<std::span<Byte>> &parts, Transfer &&move) const;

    const std::string directory_;
    const std::uint64_t producer_, layout_;
    std::size_t slot_bytes_ = 0;
    std::size_t slots_ = 0;
    std::string path_;
    File file_;
    /** @brief Shared with every extent, so an extent may outlive the store. */
    std::shared_ptr<std::vector<std::uint32_t>> free_slots_;
    std::size_t reserved_ = 0;
    std::vector<std::uint32_t> free_entries_;
    std::vector<Found> found_;
    const std::function<void()> wakeup_;
    std::vector<SharedPromptRef> shared_;
    std::vector<Abandoned> abandoned_;
    std::uint64_t shared_revision_ = 0;
    std::chrono::steady_clock::time_point looked_{};
    const std::chrono::milliseconds look_interval_;
    bool looking_ = false;
    IPrefixRanks *const ranks_;
    std::uint64_t next_transfer_ = 0;
    std::set<std::uint64_t> pending_; ///< Transfers whose handler has not run.
    std::vector<Published> published_; ///< Visible prompts by entry; the authority over their slots.

    std::vector<FileEntry> table_; ///< Worker thread: the entries as they are on disk.
    bool unsynced_removal_ = false; ///< Worker thread: a cleared entry is not durable yet.
    std::map<std::string, Neighbour> neighbours_; ///< Worker thread: the other files as last seen.
    std::vector<SharedPromptRef> found_shared_;   ///< Result of the last look (mutex_).
    std::vector<Abandoned> found_abandoned_;      ///< Result of the last look (mutex_).
    bool look_finished_ = false;                  ///< poll() still has to install it (mutex_).

    mutable std::mutex mutex_;
    mutable std::condition_variable changed_;
    std::deque<std::unique_ptr<Job>> writes_; ///< Writes, removals and touches, in order.
    std::deque<std::unique_ptr<Job>> reads_;
    std::deque<std::unique_ptr<Job>> finished_;
    std::size_t in_flight_ = 0; ///< Transfers accepted and not yet finished.
    bool stopping_ = false;
    std::thread worker_; ///< Declared last: it uses everything above.
};
} // namespace llaminar2
