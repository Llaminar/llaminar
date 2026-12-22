/**
 * @file PooledServingSlotOwner.h
 * @brief R52 serving-side pooled slot lifecycle owner (P5-boundary wiring).
 *
 * ONE composed paged-KV instance + ONE prefix flow serve every resident
 * serving slot: each admitted seat owns one packed block root for the lifetime of
 * its request (created at slot admission over the instance's pool/table with
 * the pooled request policy), and the flow owns admission/restore/demotion
 * around it.
 *
 * The typed identity policy is the WIRING's single authority (byte identity
 * only — trust isolation is the outer HTTP layer's job, exactly as the
 * RetentionIntentResolver documents):
 *   namespace_id = the trust partition. The server authenticates no caller,
 *                  so every request shares partition 0. A client's
 *                  prompt_cache_key is an accounting label and never
 *                  separates or joins prefixes (design 7.3);
 *   prefix_id    = hash(prompt token bytes) — the content identity; a later
 *                  request with the same prompt bytes restores the stored
 *                  prefix. A divergent prompt inherits only matching rows and
 *                  retains its own completed boundary under its own identity.
 *
 * Lifecycle (all-or-nothing per slot):
 *   admitSlot  — miss: flow.admit (record admitted, live=true, no restore);
 *                hit:  flow.restore into the slot's FRESH binding (live=true,
 *                restored_tokens = the attachment's row count; the remaining
 *                prompt prefills through the pooled single row-batch);
 *                a restored attach is required to be fresh — the previous
 *                request's binding is RELEASED at retirement, so a reused slot
 *                always starts fresh.
 *   demoteSlot — publish only the immutable prompt boundary to the request's
 *                record, then drop its holder. A live or retained source is
 *                not the owner of a divergent suffix. Disk writes are driven
 *                by retention pressure, not request retirement.
 *
 * The owner performs NO page/byte accounting: the instance's pool, table and
 * disk store and the flow's retention owner remain the physical/typed owners
 * (exactly the composed-instance authority of P3 M11).
 */
#pragma once
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/prefix_cache/PooledKVPrefixFlow.h"
#include "execution/serving/PooledCompletionPlan.h"
#include "planning/PagedKVInstance.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace llaminar2
{
/** @brief §8.3 pooled observation of one admission (the real values, never
 * inferred from capacities): hit/miss, restored rows, matched logical blocks
 * at the pooled page granularity, and the source tier(s) the restore read
 * ("disk" — every retired prefix is fully store-resident; "ram" is reserved
 * for a resident attach that needs no store read; "-" on a miss). */
struct PooledServingObservation
{
    bool hit = false;
    int restored_rows = 0;
    int matched_blocks = 0;
    std::string source_tier;
    bool recurrent_restored = false; ///< The hit also restored a complete recurrent checkpoint.
    bool lookup_enabled = false; ///< Includes misses, excludes --no-prefix-cache.
    std::span<const float> terminal_logits; ///< Borrowed until the seat releases its exact record.
};

/** @brief Whether a queued request may enter the pool now. */
enum class PooledAdmission
{
    Admit,  ///< A completion order exists with the request added.
    Wait,   ///< Not now; it can fit once running requests finish.
    Refuse, ///< It can never fit in this pool.
};

/** @brief Whether retired prompts stay reusable as shared prefixes. */
enum class PooledPrefixReuse
{
    Enabled,  ///< Retain, share and restore prefixes (`--prefix-cache`).
    Disabled, ///< Every request starts fresh; nothing is retained (`--no-prefix-cache`).
};

/** @brief R52 serving-side pooled slot owner. */
class PooledServingSlotOwner final
{
public:
    /**
     * @param instance The composed instance (pool + table + optional disk
     *        route; disk-off serves RAM-only custody).
     * @param slots Resident serving slots (one binding per slot at a time).
     * @param trust_domain The local route's authenticated trust domain
     *        (stamped at demotion, enforced at restore; never 0).
     * @param metadata_capacity/retention_capacity Bounded flow membership.
     * @param ram_capacity Retained-backing frame cap (0 = retention capacity).
     * @param reuse Whether retired prompts stay reusable; disabled admits
     *        every request fresh and retains nothing.
     * @param shifted The MTP-shifted history instance when MTP runs on the
     *        pool (role Shifted, the same seat count), else null. Its seat
     *        `s` belongs to the request on slot `s`: admission opens both
     *        seats and every retirement path clears both, together. MTP
     *        runs with prefix reuse disabled, so no shifted prefix is retained.
     */
    PooledServingSlotOwner(PagedKVInstance &instance, int slots,
        std::uint64_t trust_domain,
        std::size_t metadata_capacity, std::size_t retention_capacity,
        std::size_t ram_capacity = 0, PooledPrefixReuse reuse = PooledPrefixReuse::Enabled,
        PagedKVInstance *shifted = nullptr,
        PooledKVPrefixFlow::Clock clock = PooledKVPrefixFlow::wallSeconds);

    /** @brief Admit one request on @p slot (miss or restored hit); see the
     * file header for the identity policy. @p restored_tokens is the restored
     * prefix row count on a hit, 0 on a miss. */
    bool admitSlot(int slot, std::uint64_t request_id,
        std::string_view retention,
        const std::vector<int32_t> &prompt, int &restored_tokens,
        std::string &error, PooledServingObservation *observation = nullptr);

    /**
     * @brief Bind the recurrent seats of a hybrid model, before the first admission.
     *
     * Every prefix hit then restores attention pages and recurrent state at
     * one saved boundary, and prefill stops at each boundary to save it.
     */
    void bindRecurrent(CPUServingRecurrentStateBank &seats, std::size_t images, DeviceId device,
        std::shared_ptr<PhysicalMemoryAuthority> authority);

    /** @return @p chunk, shortened so the next prefill step ends at the next checkpoint boundary. */
    std::size_t prefillChunk(int slot, std::size_t consumed, std::size_t chunk) const noexcept;

    /** @brief Save the seat's recurrent state if its committed rows end at a planned boundary. */
    void captureBoundary(int slot);

    /** @brief Capture the prompt's unsampled output before decode can overwrite it. */
    bool publishTerminal(int slot, std::span<const float> logits);

    /** @brief Retain the completed prompt and release the seat on success. */
    bool demoteSlot(int slot, std::string &error);

    /** @brief Drop the slot binding without demotion (cancellation path). */
    void releaseSlot(int slot);

    /**
     * @brief Make room in the pool for one serving step before it is submitted.
     *
     * Sums the fresh frames every seat of the step will protect (a prefill
     * step is one seat with all its rows; a decode step is one row per seat)
     * and, when the pool is short, has the flow release idle retained
     * prefixes in retention order. Live seats are never touched.
     * @param slots Seats of the step, in row order.
     * @param rows Token rows per seat, as the session submits them.
     * @param error Set when the pool still lacks room after every idle
     *        prefix that may yield has yielded.
     * @return True when the step's frames can be protected.
     */
    bool reclaimForStep(const std::vector<int> &slots,
        const std::vector<std::vector<int>> &rows, std::string &error);

    /**
     * @brief Decide whether a queued request whose KV can reach @p peak_rows may start.
     *
     * The proposed request needs its whole peak as growth (an upper bound:
     * a prefix hit only lowers it). It is admitted when a completion order
     * exists for every running request plus it, counting free frames and
     * the frames idle retained prefixes would give back. Nothing is
     * reserved: running requests protect only what their next step needs.
     * @param reason Set for Wait and Refuse.
     */
    PooledAdmission admissionVerdict(int peak_rows, std::string &reason) const;

    /** @brief Record the peak KV rows of the request admitted on @p slot. */
    void setPeakRows(int slot, int peak_rows);

    /**
     * @brief Choose which rows of a step may run without breaking the completion plan.
     *
     * When every row can run and a completion order still exists afterwards,
     * all run. Otherwise rows are added in plan order (smallest remaining
     * growth first) while the plan holds, so the request the plan finishes
     * first grows and the others wait for a later step.
     * @return Indices into @p slots of the rows that may run, in input order.
     */
    std::vector<std::size_t> planStep(const std::vector<int> &slots,
        const std::vector<std::vector<int>> &rows) const;

    /** @return The slot's live binding (nullptr after release). */
    PooledKVBlockForward *bindingFor(int slot) const noexcept;

    /** @return The slot's live MTP-shifted binding; nullptr without MTP or after release. */
    PooledKVBlockForward *shiftedBindingFor(int slot) const noexcept;

    /** @return The owned prefix flow (the one typed retention path). */
    PooledKVPrefixFlow &flow() noexcept { return *flow_; }
    const PooledKVPrefixFlow &flow() const noexcept { return *flow_; }

    /** @return Sampled level count (no-op raw accounting; the flow owns the
     * record semantics). */
    int slots() const noexcept { return slots_; }

    /** @brief Phase classification for one serving forward call shape (the
     * DGO contract): true = pooled GROUP decode batch (every row one token);
     * false = pooled SINGLE prefill row-batch (exactly one row-batch). */
    static bool isDecodePhase(const std::vector<std::vector<int>> &rows) noexcept
    {
        return rows.size() > 1 ||
            (rows.size() == 1 && rows[0].size() == 1);
    }

private:
    PagedKVInstance &instance_;
    PagedKVInstance *const shifted_; ///< MTP-shifted history instance; null without pooled MTP.
    const int slots_;
    const int page_tokens_;
    const std::uint64_t trust_domain_;
    const PooledPrefixReuse reuse_;
    /** @brief R55 (architecture-review finding 3): the PROMPT token ancestry
     * per slot (admission identity). Retirement archives the prompt boundary
     * ONLY — generated suffix rows are request-private and never stored
     * under the prompt's identity. The tokens are the EXACT ancestry used by
     * stem matching (a hash is only an accelerator). */
    std::vector<std::vector<int32_t>> prompt_tokens_;
    std::vector<std::pair<std::uint64_t, std::uint64_t>> identities_;
    /** @brief Peak KV rows of each seat's request (0 when no request is admitted). */
    std::vector<int> peak_rows_;
    /** @brief Recurrent boundaries each seat's prefill still has to save (hybrid models only). */
    std::vector<std::vector<int>> checkpoint_plans_;
    CPUServingRecurrentStateBank *recurrent_ = nullptr;
    /** @brief Plan entries of the running seats and the frames available to them. */
    struct PlanState
    {
        std::vector<PooledPlanEntry> entries;
        std::size_t available = 0;
    };
    /** @brief Measure the running seats' growth and release and the available frames. */
    PlanState planState() const;
    /** @brief Close a seat without record operations (holder already dropped). */
    void clearSeat(int slot) noexcept;

    std::unique_ptr<PooledKVPrefixFlow> flow_;
};
} // namespace llaminar2
