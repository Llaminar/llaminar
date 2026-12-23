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
 * Several servers. The file is locked for the life of the store. Another live
 * server with the same directory uses its own numbered file.
 */
#pragma once

#include "execution/prefix_cache/RetentionOwner.h"

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace llaminar2
{
/** @brief Immutable bytes on disk. Dropping the last reference frees the slots. */
struct StoredExtent
{
    std::vector<std::uint32_t> slots;
    std::uint64_t bytes = 0;
    std::uint64_t digest = 0; ///< Valid once the write that fills the extent has finished.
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

/** @return Identity of the program that computed the cached bytes, or 0 when it cannot be proved. */
std::uint64_t prefixProducerIdentity();

class PooledPrefixStore final
{
public:
    struct Config
    {
        std::string directory;        ///< Engine-owned directory; created when missing.
        std::size_t quota = 0;        ///< Largest size of the file.
        std::size_t page_bytes = 0;   ///< Bytes of one full KV page; the slot size is this, rounded up.
        std::uint64_t producer = 0;   ///< prefixProducerIdentity(); 0 adopts nothing.
        std::uint64_t layout = 0;     ///< Everything else the bytes depend on.
        std::function<void()> wakeup; ///< Called on the worker thread after each finished write or read.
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
    /** @brief Runs in poll(). Owns the memory of the transfer; the text is empty on success. */
    using Done = std::function<void(const std::string &error)>;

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
    /** @return Slots for new content, or empty when they are not free. */
    std::shared_ptr<StoredExtent> allocate(std::size_t bytes);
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
    /** @return What a visible prompt has on disk. Its tokens are not kept here. */
    const StoredPrompt &prompt(std::uint32_t entry) const { return published_.at(entry).prompt; }
    /** @return Slots that return when exactly these prompts are erased. */
    std::size_t slotsFreedBy(std::span<const std::uint32_t> entries) const;
    /** @brief Read finished extents and check their digests. */
    void read(std::vector<Read> reads, Done done);
    /** @brief Remove a prompt. The slots that no other prompt and no running read uses are free at once. */
    void erase(std::uint32_t entry);
    /** @brief Update when a stored prompt was last used, so that its rank survives a restart. */
    void touch(std::uint32_t entry, RetentionIntent intent, std::uint64_t used_seconds);

    /** @brief Run the handler of every finished transfer. @return How many ran. Never blocks. */
    std::size_t poll();
    /** @return Whether poll() has a handler to run. */
    bool ready() const;
    /** @return Whether a transfer was accepted whose handler has not run. */
    bool busy() const;
    /** @brief Block until ready(), or return at once when nothing is in flight. */
    void wait() const;

    std::size_t slots() const noexcept { return slots_; }
    std::size_t freeSlots() const noexcept { return free_slots_->size(); }
    std::size_t usedBytes() const noexcept { return (slots_ - freeSlots()) * slot_bytes_; }
    std::size_t slotBytes() const noexcept { return slot_bytes_; }
    const std::string &path() const noexcept { return path_; }
    /** @return Position of one slot in the file. */
    std::uint64_t offsetOf(std::uint32_t slot) const noexcept;

private:
    struct FileEntry;
    struct Job;
    struct Published
    {
        StoredPrompt prompt;
        StoredExtentRef manifest;
    };
    struct CloseFile { void operator()(int *fd) const noexcept; };

    void lockFile(const std::string &directory);
    void adopt(std::uint64_t producer, std::uint64_t layout);
    std::optional<Published> readPrompt(const FileEntry &entry, std::vector<std::weak_ptr<const StoredExtent>> &by_slot);
    StoredExtentRef claim(std::vector<std::uint32_t> slots, std::uint64_t bytes, std::uint64_t digest,
        std::vector<std::weak_ptr<const StoredExtent>> &by_slot);
    std::vector<std::byte> serialize(const StoredPrompt &prompt) const;

    void submit(std::unique_ptr<Job> job);
    void run();
    std::string writePrompt(Job &job);
    std::string readExtents(const Job &job) const;
    bool writeEntry(std::uint32_t index, const FileEntry &entry);
    bool sync();
    template <typename Byte, typename Transfer>
    bool transfer(const StoredExtent &extent, const std::vector<std::span<Byte>> &parts, Transfer &&move) const;

    std::size_t slot_bytes_ = 0;
    std::size_t slots_ = 0;
    std::string path_;
    std::unique_ptr<int, CloseFile> file_;
    /** @brief Shared with every extent, so an extent may outlive the store. */
    std::shared_ptr<std::vector<std::uint32_t>> free_slots_;
    std::vector<std::uint32_t> free_entries_;
    std::vector<Found> found_;
    const std::function<void()> wakeup_;
    std::vector<Published> published_; ///< Visible prompts by entry; the authority over their slots.

    std::vector<FileEntry> table_; ///< Worker thread: the entries as they are on disk.
    bool unsynced_removal_ = false; ///< Worker thread: a cleared entry is not durable yet.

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
