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
 */
#pragma once
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/prefix_cache/PooledPrefixCache.h"
#include "execution/serving/PooledCompletionPlan.h"
#include "planning/PagedKVInstance.h"

#include <cstdint>
#include <memory>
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
    std::span<const std::int32_t> prompt;
    int peak_rows = 0;                    ///< Most KV rows the request can reach.
};

/** @brief What the serving session asks of a pool of seats. Owned by the session's thread. */
class IPooledServingSeats
{
public:
    virtual ~IPooledServingSeats() = default;

    /**
     * @brief Decide whether a queued request that can reach @p peak_rows rows may start.
     *
     * Its whole peak counts as growth; a prefix hit only lowers it. Nothing is
     * reserved: running requests protect only what their next step needs.
     * @param reason Set for Wait and Refuse.
     */
    virtual PooledAdmission admissionVerdict(int peak_rows, std::string &reason) const = 0;
    /** @brief Open a seat and give it the longest reusable prefix. */
    virtual PooledSeatState open(const PooledSeatRequest &request, PooledServingObservation &seen, std::string &error) = 0;
    /** @brief Continue a waiting seat after the pool or the disk has moved on. */
    virtual PooledSeatState resume(int slot, PooledServingObservation &seen, std::string &error) = 0;
    /**
     * @brief Choose the rows of a step that may run now, and make room for them.
     *
     * Rows are left out while they would break the completion plan, or while
     * their frames are still being freed. The plan lets the request with the
     * least remaining growth go first.
     * @return Indices into @p slots, in input order.
     */
    virtual std::vector<std::size_t> planStep(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) = 0;
    /** @return @p chunk, shortened so that a prefill step ends where recurrent state must be saved. */
    virtual std::size_t prefillChunk(int slot, std::size_t consumed, std::size_t chunk) const = 0;
    /** @brief Keep the logits after the last prompt token, before decode overwrites them. */
    virtual void publishTerminal(int slot, std::span<const float> logits) = 0;
    /** @brief Cache the prompt of a completed request and close its seat. */
    virtual bool retire(int slot, std::string &error) = 0;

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
     * @param shifted The MTP-shifted history when MTP runs on the pool, else null.
     *        Its seat `s` belongs to the request on slot `s`; both open and
     *        close together. MTP runs with prefix reuse disabled.
     */
    PooledServingSlotOwner(PagedKVInstance &instance, int slots, std::size_t prompts,
        PooledPrefixReuse reuse = PooledPrefixReuse::Enabled, PagedKVInstance *shifted = nullptr,
        PooledPrefixCache::Clock clock = PooledPrefixCache::wallSeconds);

    /**
     * @brief Bind the recurrent seats of a hybrid model, before the first request.
     *
     * A hit then restores pages and recurrent state at one saved boundary, and
     * prefill stops at each boundary to save it.
     */
    void bindRecurrent(CPUServingRecurrentStateBank &seats, std::size_t images, DeviceId device,
        std::shared_ptr<PhysicalMemoryAuthority> authority);

    PooledAdmission admissionVerdict(int peak_rows, std::string &reason) const override;
    PooledSeatState open(const PooledSeatRequest &request, PooledServingObservation &seen, std::string &error) override;
    PooledSeatState resume(int slot, PooledServingObservation &seen, std::string &error) override;
    std::vector<std::size_t> planStep(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows) override;
    std::size_t prefillChunk(int slot, std::size_t consumed, std::size_t chunk) const override;
    void publishTerminal(int slot, std::span<const float> logits) override;
    bool retire(int slot, std::string &error) override;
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

    /** @return Requests served at the same time. */
    int slots() const noexcept { return slots_; }
    /** @return The slot's open seat, else null. */
    PooledKVBlockForward *bindingFor(int slot) const noexcept;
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
        std::vector<int> boundaries;  ///< Recurrent states the prefill still has to save.
        bool reserved = false;        ///< The cache holds few enough prompts for this one to run.
        bool from_disk = false;       ///< A part of its prefix was read for this request.
        std::shared_ptr<PooledPrefixCache::Load> load; ///< The read this seat waits for.
        std::uint64_t source = 0;     ///< The entry it pins meanwhile.
        std::size_t loading_pages = 0; ///< Pages the seat will share once the read has finished.
        std::size_t loading_frames = 0; ///< Those of them that this seat's read took from the pool.
    };
    /** @brief Plan entries of the running seats, and the frames that are free without the cache. */
    struct PlanState
    {
        std::vector<PooledPlanEntry> entries;
        std::size_t available = 0;
    };
    PlanState planState() const;
    /**
     * @brief Whether every request can still finish after @p slot takes frames for a prefix.
     * @param taken Frames that leave the pool now.
     * @param covered Pages of the request the prefix then covers.
     */
    bool planAllows(int slot, std::size_t taken, std::size_t covered) const;
    PooledSeatState attach(int slot, PooledServingObservation &seen, std::string &error);
    PooledCheckpointPolicy checkpointPolicy() const noexcept;
    void close(int slot) noexcept;

    PagedKVInstance &instance_;
    PagedKVInstance *const shifted_;
    const int slots_;
    const std::size_t page_tokens_;
    const PooledPrefixReuse reuse_;
    CPUServingRecurrentStateBank *recurrent_ = nullptr;
    std::unique_ptr<PooledPrefixCache> cache_;
    std::vector<Seat> seats_; ///< Destroyed before the cache that owns their rows and images.
};
} // namespace llaminar2
