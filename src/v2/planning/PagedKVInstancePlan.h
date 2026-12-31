/**
 * @file PagedKVInstancePlan.h
 * @brief One checked pooled-KV candidate: pool frames + table metadata + size.
 *
 * Design §4.2/§4.3: the resident pool and its table metadata are one admitted
 * instance whose complete BOM must be checked and validated together before
 * PMA admission. This bundler combines the tier intent (optional disk tier),
 * the exact page geometry and the typed table geometry into a single
 * candidate and prices it overflow-checked. It performs NO accounting: PMA
 * remains the sole physical authority, and the caller re-validates the
 * produced geometry through the authority before construction. Metadata is
 * never inferred from a remaining budget; the caller supplies the exact
 * geometric policy (bank count, reader envelope, page token size) and the
 * bundler refuses an unrepresentable combination.
 */
#pragma once
#include "planning/ServingPoolShape.h"
#include "execution/config/RuntimeConfig.h"
#include "execution/serving/CPUServingMTPState.h"
#include "kernels/cpu/attention/CPUFP32PagedKVTable.h"
#include "planning/PagedKVPoolGeometry.h"
#include "planning/PhysicalPagePool.h"
#include <cstddef>
#include <optional>

namespace llaminar2
{
/** @brief Where cached prompts go below RAM. */
struct PooledDiskTier
{
    std::string directory;       ///< Engine-owned; one per model artifact, codec and KV geometry.
    std::size_t quota_bytes = 0; ///< Largest size of everything the server keeps there.
};

/** @brief Startup-owned block-transaction seats for a CPU serving instance. */
struct PagedKVForwardWorkspacePlan
{
    std::size_t seats; ///< Number of concurrently installed serving seats.
    int max_rows;      ///< Largest per-request forward chunk (before compact grouping).
    int heads;         ///< Participant-local native KV head count, or zero for pages without K and V.
    int dimension;     ///< Coordinates per native head.

    /** @return Worst intersected blocks including a possible partial predecessor. */
    std::size_t maxSuffixBlocks(int page_tokens) const;
    /** @return Exact allocator-rounded BOM, including the persistent transaction objects. */
    std::size_t physicalBytes(const PageFrameLayout &page, const CPUFP32PagedKVTableGeometry &table,
        DeviceId device, CPUStoragePlacement placement) const;
    /** @return The section that holds K and V of one layer, for these heads. */
    KVPageSection attentionSection(KVStorageFormat format) const;
    /** @brief Authenticate the page content and workspace against the admitted instance. */
    void validate(const PhysicalPagePoolGeometry &pool, const CPUFP32PagedKVTableGeometry &table,
        DeviceId device) const;
};

/** @brief Exact page/table policy inputs for one pooled-KV instance. */
struct PagedKVInstancePolicy
{
    int page_tokens = 0;              ///< Native logical block size per page.
    std::size_t bank_count = 0;       ///< Concurrent metadata banks (nameable by owner policy).
    std::size_t readers_per_bank = 0; ///< Bounded reader envelope per published bank.
    std::size_t request_records = 0;  ///< Concurrent request record slots.
    std::optional<PagedKVForwardWorkspacePlan> forward_workspaces; ///< Present for serving, absent for storage-only users.
    KVStorageFormat format = KVStorageFormat::FP32; ///< Native codec of every physical layer in the table.
    PagedKVPageRole role = PagedKVPageRole::Main;   ///< Page class of every history in the instance.
    std::size_t max_frames = 0; ///< Most frames, however large the budget is; zero sets no such limit.
};

/** @brief Bundled candidate; both geometries are consistent or none exists. */
struct PagedKVInstancePlan
{
    PhysicalPagePoolGeometry pool_geometry;
    CPUFP32PagedKVTableGeometry table_geometry;
    std::size_t total_bytes = 0; ///< Pool, table and enabled forward storage physical BOM.
    std::optional<PagedKVForwardWorkspacePlan> forward_workspaces; ///< Sealed serving workspace geometry.
    /** @brief The disk tier, present exactly when one is configured. Its quota holds at least one page. */
    std::optional<PooledDiskTier> disk;
    /** @brief Complete-seat recurrent images priced beside the pool on the
     * PrefixHostTier line (hybrid prefix reuse only). Zero is valid: every
     * request then prefills fresh. */
    std::size_t recurrent_checkpoint_images = 0;
    std::size_t recurrent_image_bytes = 0; ///< Size of one image; 0 when the model has no such state.
    /** @brief Idle prompts this instance can retain besides one per seat. */
    std::size_t idle_prefixes = 0;
    /** @brief FP32 vocabulary rows priced for retained prompts (at least one per seat when enabled). */
    std::size_t terminal_rows = 0;
    /** @brief Hidden rows that wait for their successor token; in the plan of a shifted history. */
    std::optional<CPUServingMTPGeometry> mtp_state;
    /** @brief Terminal rows and recurrent images priced beside the pool for retained prefixes. */
    std::size_t retained_state_bytes = 0;

    ServingPoolShape shape() const noexcept
    {
        return {pool_geometry.frames, idle_prefixes, terminal_rows, recurrent_checkpoint_images};
    }
};

/**
 * @brief Bundle one candidate from the typed tier intent and exact policy.
 * @param config Authoring tier intents (optional disk tier).
 * @param remaining PRef-resolved remaining budget (pool bytes after non-pool
 *        BOM; `capped` bounds it for planner-owned geometry tests).
 * @param policy Exact geometric policy for frames/table/banks.
 * @param device CPU device whose storage root prices the tables.
 * @param placement Original placement (typically local).
 * @return The complete candidate, or empty when the remaining budget cannot
 * hold even one frame plus the typed table metadata; no partial plan exists.
 * @throws std::invalid_argument For an invalid tier intent, policy geometry
 * or a table metadata size that exceeds the remaining budget.
 */
std::optional<PagedKVInstancePlan> planPagedKVInstance(
    const PagedKVTierLimits &config, const PagedKVPoolBudget &remaining,
    const PagedKVInstancePolicy &policy, DeviceId device,
    CPUStoragePlacement placement = CPUStoragePlacement::local());
/** @brief What the pages of a CPU server hold for every request. */
struct ServingPageContent
{
    std::vector<KVPageSection> main;
    std::vector<KVPageSection> shifted; ///< The history of the MTP predictor; empty without MTP.
    int heads = 0, dimension = 0;       ///< Of the sections with K and V; zero when there are none.
    int shifted_heads = 0;              ///< Those of the predictor: all heads on every rank when it is not sharded.
    KVStorageFormat format = KVStorageFormat::FP32; ///< Their codec.

    /**
     * @return K and V of the main attention layers and of the predictor's.
     * @param shifted_heads Heads of the predictor; zero for as many as the main layers have.
     * @param index What every main attention layer keeps after its K and V, if anything.
     */
    static ServingPageContent attention(int layers, int shifted_layers, int heads, int dimension, KVStorageFormat format,
        std::optional<KVPageSection> index = std::nullopt, int shifted_heads = 0);
};

/**
 * @return Pages the shifted pool has beyond those of the main pool.
 *
 * A main page can be shared although its shifted half is not, because that half
 * ends with the first token of the next page. This costs one page per request
 * that starts from a prompt which ends at a page boundary, and one per kept
 * prompt, or two while a newer copy replaces one that is still being written.
 * The drafts of a request need two more: they never change the last page of
 * their request, and they can reach the next one. All seats draft together.
 * @param seats Requests that run together.
 * @param idle Cached prompts that no request runs.
 */
constexpr std::size_t pooledShiftedSpareFrames(std::size_t seats, std::size_t idle) noexcept
{
    return 2 * (seats + idle) + 2 * seats;
}

/** @brief The main and MTP-shifted pool instances of one CPU serving participant. */
struct PackedCPUServingRolePlans
{
    PagedKVInstancePlan main; ///< Main history (role Main), with the optional disk tier of both.
    std::optional<PagedKVInstancePlan> shifted; ///< MTP predictor history (role Shifted), with MTP only.
};

/**
 * @brief Price the pool of a CPU server in the allocator's uncommitted bytes.
 *
 * With MTP the main and the shifted history are page classes and instances of
 * their own. The budget is split between them by their frame bytes: the main
 * instance gets the largest share for which the shifted one, priced in the
 * rest, has as many frames and pooledShiftedSpareFrames() more. Each holds at
 * least one full-context request, and the two together never exceed the budget.
 * @param mandatory Fully merged non-KV demand for the original CPU allocator.
 * @param config Resolved limits: a positive pool cap is the exact complete
 *        bound and must fit the remaining bytes (never clamped); zero takes all
 *        remaining bytes. Optional disk tier.
 * @param geometry Page and prompt chunk sizes.
 * @param seats Number of admitted serving seats.
 * @param context Maximum context rows per seat.
 * @param content What every page holds.
 * @param max_frames Most pages of the main history; zero sets no such limit.
 * @return The plans, or empty if the minimum complete layout cannot fit.
 */
std::optional<PackedCPUServingRolePlans> planPackedCPUServing(
    const PhysicalMemoryBOM &mandatory, const PagedKVTierLimits &config, const ServingGeometry &geometry,
    int seats, int context, const ServingPageContent &content,
    CPUStoragePlacement placement = CPUStoragePlacement::local(), std::size_t max_frames = 0);
} // namespace llaminar2
