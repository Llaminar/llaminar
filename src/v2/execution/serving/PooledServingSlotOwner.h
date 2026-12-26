/**
 * @file PooledServingSlotOwner.h
 * @brief Seats of the paged KV pool and the cached prompts they start from.
 *
 * Every running request owns one seat, a private view of the shared pool, from
 * open() until retire() or releaseSlot(). It starts from the longest cached or
 * running prompt with the same first tokens. Pages in RAM are attached without
 * a copy. Pages on disk are read first; the seat waits and the other requests
 * keep running. On retirement the prompt goes to the cache. Generated tokens
 * stay private.
 *
 * All requests share one trust partition, because the server authenticates no
 * caller. A client's prompt_cache_key is an accounting label and never
 * separates or joins prefixes.
 *
 * Pressure. A request starts, a step runs and a stored prompt is loaded only
 * while some order exists in which every running request can still finish
 * (PooledCompletionPlan). Idle cached pages count as available, because the
 * cache gives them back on demand. A waiting seat holds no frames, so waiting
 * requests can never block each other.
 *
 * Suspension. With a disk tier the plan may also count on moving requests out:
 * the youngest ones, never the oldest, and only as far as disk space is set
 * aside for their pages. That lets requests run together whose longest possible
 * answers would not fit in the pool together. When an older request really
 * needs a page and no cached prompt can yield, the youngest request stops and
 * its last pages move to disk, exactly as many as are missing. It keeps its
 * seat, its recurrent state and everything the session knows about it. The
 * oldest suspended request continues first, once its rows and the next pages of
 * all running requests fit. Until then no later request takes a frame.
 */
#pragma once
#include "execution/prefix_cache/PooledPages.h"
#include "execution/prefix_cache/PooledPrefixCache.h"
#include "execution/serving/CPUServingMTPState.h"
#include "execution/serving/PooledCompletionPlan.h"

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llaminar2
{
/** @brief What a request reused, as it really happened. */
struct PooledServingObservation
{
    bool lookup_enabled = false;     ///< Prefix reuse is on; also true for a miss.
    bool hit = false;
    int restored_rows = 0;           ///< Prompt tokens that need no prefill.
    int matched_blocks = 0;          ///< The same in cache pages, a partly used one included.
    std::string source_tier = "-";   ///< "ram", "disk" when any part was read from there, "-" for a miss.
    bool recurrent_restored = false; ///< The hit also restored a complete recurrent state.
    std::span<const float> terminal_logits; ///< Set for an exact repeat; valid until the seat closes.
};

/** @brief Whether a queued request may enter the pool now. */
enum class PooledAdmission
{
    Admit,  ///< A completion order exists with the request added.
    Wait,   ///< Not now; it can fit once running requests finish.
    Refuse, ///< It can never fit in this pool.
};

/** @brief Whether finished prompts stay reusable. */
enum class PooledPrefixReuse
{
    Enabled,  ///< Keep, share and restore prefixes (`--prefix-cache`).
    Disabled, ///< Every request starts fresh; nothing is kept (`--no-prefix-cache`).
};

/** @brief Where an opened seat stands. */
enum class PooledSeatState
{
    Ready,   ///< The seat holds its prefix; the rest of the prompt can be computed.
    Waiting, ///< Cached pages come from disk, or wait for frames. Ask again with resume().
    Refused, ///< The request cannot start, for the reported reason. The seat is closed.
};

/** @brief One request that asks for a seat. */
struct PooledSeatRequest
{
    int slot = -1;
    std::uint64_t request_id = 0;
    std::string_view retention;           ///< The client's prompt_cache_retention or TTL; may be empty.
    std::span<const std::int32_t> prompt; ///< What identifies the prompt, token by token.
    std::span<const std::pair<int, int>> whole = {}; ///< Prompt ranges that one step computes together.
    int peak_rows = 0;                    ///< Most KV rows the request can reach.
};

/** @brief Requests that are suspended now, and suspensions so far. */
struct PooledSuspensions
{
    int now = 0;
    std::uint64_t total = 0;
};

/** @brief What the serving session asks of a pool of seats. Owned by the session's thread. */
class IPooledServingSeats
{
public:
    virtual ~IPooledServingSeats() = default;

    /**
     * @brief Decide whether a queued request may start.
     *
     * Its whole peak counts as growth; a prefix hit only lowers it. Nothing is
     * reserved: running requests protect only what their next step needs.
     * @param prompt_rows Rows it needs before it answers.
     * @param peak_rows Most rows it can reach.
     * @param reason Set for Wait and Refuse.
     */
    virtual PooledAdmission admissionVerdict(int prompt_rows, int peak_rows, std::string &reason) = 0;
    /** @brief Open a seat and give it the longest reusable prefix. */
    virtual PooledSeatState open(const PooledSeatRequest &request, PooledServingObservation &seen, std::string &error) = 0;
    /** @brief Continue a waiting seat after the pool or the disk has moved on. */
    virtual PooledSeatState resume(int slot, PooledServingObservation &seen, std::string &error) = 0;
    /**
     * @brief Choose the rows of a step that may run now, and make room for them.
     *
     * Rows are left out while they would break the completion plan, while
     * their frames are still being freed, and while their request is
     * suspended. The plan lets the request with the least remaining growth go
     * first.
     * @return Indices into @p slots, in input order.
     */
    virtual std::vector<std::size_t> planStep(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) = 0;
    /** @return @p chunk, shortened so that a prefill step ends where recurrent state must be saved. */
    virtual std::size_t prefillChunk(int slot, std::size_t consumed, std::size_t chunk) const = 0;
    /** @brief Keep the logits after the last prompt token, before decode overwrites them. */
    virtual void publishTerminal(int slot, std::span<const float> logits) = 0;
    /** @brief Cache the prompt of a completed request and close its seat. */
    virtual bool retire(int slot, std::string &error) = 0;
    /** @return Why the request in a seat cannot continue; empty while it can. */
    virtual std::string failure(int slot) const = 0;
    virtual PooledSuspensions suspensions() const = 0;

    /** @brief Install finished disk work. */
    virtual void poll() = 0;
    /** @return Whether poll() has something to install. */
    virtual bool ready() const = 0;
    /** @return Whether disk work is in progress. */
    virtual bool busy() const = 0;
    /** @brief Block until ready() or until no disk work is in progress. */
    virtual void wait() const = 0;
};

class PooledServingSlotOwner final : public IPooledServingSeats
{
public:
    /**
     * @param instance Pool, table and seats; must outlive the owner.
     * @param slots Requests served at the same time.
     * @param prompts Admitted number of prompts, running and cached together.
     * @param shifted The MTP-shifted history when MTP runs on the pool, else
     *        null. bindMTP() then follows, before the first request.
     */
    PooledServingSlotOwner(PagedKVInstance &instance, int slots, std::size_t prompts,
        PooledPrefixReuse reuse = PooledPrefixReuse::Enabled, PagedKVInstance *shifted = nullptr,
        PooledPrefixCache::Clock clock = PooledPrefixCache::wallSeconds);

    /** @brief Bind the hidden states that wait for their next token, one seat each. */
    void bindMTP(CPUServingMTPState &state);
    /**
     * @brief Bind the recurrent seats of a hybrid model, before the first request.
     *
     * A hit then restores pages and recurrent state at one saved boundary, and
     * prefill stops at each boundary to save it.
     */
    void bindRecurrent(IServingSeatState &seats, std::size_t images, DeviceId device,
        std::shared_ptr<PhysicalMemoryAuthority> authority);

    PooledAdmission admissionVerdict(int prompt_rows, int peak_rows, std::string &reason) override;
    PooledSeatState open(const PooledSeatRequest &request, PooledServingObservation &seen, std::string &error) override;
    PooledSeatState resume(int slot, PooledServingObservation &seen, std::string &error) override;
    std::vector<std::size_t> planStep(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) override;
    std::size_t prefillChunk(int slot, std::size_t consumed, std::size_t chunk) const override;
    void publishTerminal(int slot, std::span<const float> logits) override;
    bool retire(int slot, std::string &error) override;
    std::string failure(int slot) const override;
    PooledSuspensions suspensions() const override;
    void poll() override { (void)cache_->poll(); }
    bool ready() const override { return cache_->ready(); }
    bool busy() const override { return cache_->busy(); }
    void wait() const override { cache_->wait(); }

    /** @brief Close a seat without keeping anything (cancellation, failure). */
    void releaseSlot(int slot);
    /** @brief Save the seat's recurrent state if its committed rows end at a planned boundary. */
    void captureBoundary(int slot);
    /** @return Whether the frames of a planned step are free. @param error Set when they are not. */
    bool hasRoom(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows, std::string &error) const;

    /** @return A digest of what later decisions depend on: free frames, seats and kept prompts. */
    std::uint64_t fingerprint() const;

    /** @return Requests served at the same time. */
    int slots() const noexcept { return slots_; }
    /** @return The slot's open seat, else null. */
    PooledKVBlockForward *bindingFor(int slot) const noexcept;
    /** @return Whether the request in a seat is suspended. */
    bool suspended(int slot) const { return seats_.at(static_cast<std::size_t>(slot)).suspended != nullptr; }
    /** @return The slot's open MTP-shifted seat, else null. */
    PooledKVBlockForward *shiftedBindingFor(int slot) const noexcept;
    PooledPrefixCache &cache() noexcept { return *cache_; }
    const PooledPrefixCache &cache() const noexcept { return *cache_; }

private:
    /** @brief A running request, as the cache and the completion plan see it. */
    struct Seat
    {
        PrefixContent content;        ///< The prompt, and what later requests can reuse of it.
        int peak_rows = 0;
        std::uint64_t age = 0;        ///< Admission order; larger is younger.
        std::vector<int> boundaries;  ///< Recurrent states the prefill still has to save.
        std::vector<std::pair<int, int>> whole; ///< Prompt ranges without a boundary inside.
        bool reserved = false;        ///< The cache holds few enough prompts for this one to run.
        bool from_disk = false;       ///< A part of its prefix was read for this request.
        std::shared_ptr<PooledPrefixCache::Load> load; ///< The read this seat waits for.
        std::uint64_t source = 0;     ///< The entry it pins meanwhile.
        std::size_t loading_pages = 0; ///< Pages the seat will share once the read has finished.
        std::size_t loading_frames = 0; ///< Those of them that this seat's read took from the pool.
        std::shared_ptr<PooledPrefixCache::Suspended> suspended; ///< Its rows while it is suspended.
        std::vector<StoredExtentRef> copies; ///< By full page, what is on disk since its last suspension; may be null.
    };
    using Frame = std::pair<std::size_t, std::uint64_t>; ///< Index and incarnation of a pool frame.
    /** @brief A request that holds or will hold frames. */
    struct Running
    {
        int slot = -1;
        std::uint64_t age = 0;
        std::size_t growth = 0;    ///< Frames it still needs to reach its peak.
        std::size_t arriving = 0;  ///< Frames that a read is filling for it.
        std::size_t unsaved = 0;   ///< Pages that need a place on disk before it can be suspended.
        std::vector<Frame> frames; ///< Frames it reads now.
    };
    /** @brief The pool as the completion plan sees it. */
    struct PoolState
    {
        std::vector<Running> running;  ///< Oldest first.
        std::map<Frame, int> readers;  ///< Running requests per frame.
        std::size_t available = 0;     ///< Frames that are free, or idle and can be given back.
        std::size_t unsaved = 0;       ///< Pages of suspended requests that still need a place on disk.
    };
    /** @brief What a request takes next. */
    struct Take
    {
        int slot = -1;
        std::size_t frames = 0;  ///< Frames that leave the pool.
        std::size_t covered = 0; ///< Pages of its growth that this covers.
        std::size_t unsaved = 0; ///< Pages it holds then in addition that have no disk copy.
    };
    struct CompletionPlan
    {
        std::size_t suspends = 0;   ///< Youngest requests that may have to be suspended.
        std::size_t disk_pages = 0; ///< Disk space to set aside for them.
    };
    PoolState poolState() const;
    /** @return A way in which every request can still finish after @p takes, or empty without one. */
    std::optional<CompletionPlan> completionPlan(const PoolState &state, std::span<const Take> takes) const;
    /** @brief Set the disk space aside that a request needs before it takes @p take. @return False when it has to wait. */
    bool mayTake(const Take &take);
    /** @brief Free frames for a request. Suspends younger ones, as its completion plan allows. */
    PooledPrefixCache::Room makeRoom(std::size_t frames, int slot);
    /** @return Frames a request needs to finish its prompt and for its next page. */
    std::size_t nextFrames(int slot) const;
    /** @return Whether a seat holds pages, or gets some from a read. */
    bool holdsPages(int slot) const;
    /** @return The suspended request that was admitted first, or -1. */
    int oldestSuspended() const;
    /** @return Whether an earlier request is suspended. It gets its pages back first. */
    bool waitsBehindSuspended(int slot) const;
    void suspend(int slot);
    /** @brief Give up the disk copies that running requests kept. @return Whether there were any. */
    bool dropCopies();
    /** @brief Bring suspended requests back, oldest first, as far as there is room. */
    void returnSuspended();
    PooledSeatState attach(int slot, PooledServingObservation &seen, std::string &error);
    PooledCheckpointPolicy checkpointPolicy() const noexcept;
    void close(int slot) noexcept;

    PhysicalPagePool &pool() const noexcept { return histories_.main().pool(); }

    PooledHistories histories_;
    CPUServingMTPState *mtp_state_ = nullptr;
    const int slots_;
    const std::size_t page_tokens_;
    const PooledPrefixReuse reuse_;
    IServingSeatState *recurrent_ = nullptr;
    std::unique_ptr<PooledPrefixCache> cache_;
    std::uint64_t admissions_ = 0;
    std::uint64_t suspensions_ = 0;
    std::vector<Seat> seats_; ///< Destroyed before the cache that owns their rows and images.
};
} // namespace llaminar2
