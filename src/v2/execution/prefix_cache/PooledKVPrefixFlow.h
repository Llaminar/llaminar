/**
 * @file PooledKVPrefixFlow.h
 * @brief One typed prefix flow over a composed instance (P3 M11).
 *
 * The prefix-flow WIRING: request admission (standard retention fields via
 * the §8.4 resolver) -> retention-owner record
 * (bounded admitted metadata) -> demotion run (PagedKVRetentionDemotion plan
 * + PagedKVDemotionExecutor over REAL binding exports, RAM-side retirement =
 * the binding truncate at the call boundary) -> restore run (real
 * trust/ancestry expectations from the ROUTE, not the archive's own record:
 * the flow stamps withProvenance at write so the table-level authenticated
 * attach enforces for real).
 *
 * ONE composed instance owns everything: the RAM pool, the table, and the
 * optional disk store (route-validated, quota-admitted). Without a disk
 * route (disk-off), retained prefixes live only as immutable RAM backing
 * bounded by the typed frame cap: pressure RELEASES the lowest-ranked idle
 * backing with its record (a later request misses) and every archive,
 * demotion or restore operation refuses precisely. All prefix records are
 * bounded admitted metadata (refuse beyond; no unbounded key map). The flow
 * performs NO page/byte accounting itself: PMA, the pool and the store remain
 * the physical owners; the flow composes the existing authorities.
 *
 * Boundary: the DGO/runner still owns request lifecycle (create bindings,
 * drive steps); the flow owns prefix retention, demotion and restore around
 * them. Live/protected prefixes are never demoted (the retention owner's
 * rule); storePrefix is meaningful only for fps ended (idle) requests.
 */
#pragma once
#include "execution/compute_stages/stages/PooledKVBlockForward.h"
#include "execution/prefix_cache/PagedKVDemotionExecutor.h"
#include "execution/prefix_cache/PrefixCacheTelemetry.h"
#include "execution/prefix_cache/RetentionIntentResolver.h"
#include "execution/prefix_cache/RetentionOwner.h"
#include "execution/serving/PooledRecurrentCheckpoints.h"
#include "planning/PagedKVInstance.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace llaminar2
{
/**
 * @brief One reusable recurrent boundary of a hybrid prefix record.
 *
 * It exists in RAM (image), in the record's disk extents (stored), or both.
 * A boundary with neither is erased, never kept as a promise.
 */
struct PooledRecurrentCheckpoint
{
    int tokens = 0;
    PooledRecurrentCheckpointBank::Image image;
    bool stored = false;
};

/** @brief One bounded prefix record: resident head + stamped tail extents. */
struct PooledPrefixRecord
{
    std::uint64_t namespace_id = 0;
    std::uint64_t prefix_id = 0;
    RetentionEntryKey owner_key;
    /** @brief The unsampled logits of the prompt's last row, one cell of the
     * flow's PMA-owned slab. Optional: under pressure an idle prompt gives it
     * up and its last token is computed again. */
    std::shared_ptr<const std::size_t> terminal;
    /** @brief Recurrent boundaries in increasing token order (hybrid models only). */
    std::vector<PooledRecurrentCheckpoint> checkpoints;
    /** @brief Rows still resident in the RAM tier (the hybrid head). */
    int resident_head_rows = 0;
    /** @brief Total store-resident rows of the demoted prefix (head+tail
     * extents together cover exactly this many rows; 0 = not stored). */
    int stored_rows = 0;
    /** @brief Stamped head extents in the disk tier (at demotion the
     * complete prefix becomes store-resident: head + tail per layer). */
    std::vector<PagedKVArchiveExtentKey> head_extents;
    /** @brief Stamped tail extents in the disk tier (with trust/ancestry). */
    std::vector<PagedKVArchiveExtentKey> tail_extents;
    /** @brief Extents whose RETIRE failed (a real filesystem remove error —
     * NOT the missing-file healing, which reports success). They stay OWNED
     * and admitted by this record (never anonymous unowned disk quota); the
     * flow re-attempts them on the next demotion/restore of the record that
     * reaches the record lookup (before any refusal gate of the operation —
     * a live/not-resident/whole-prefix refusal still heals them). */
    std::vector<PagedKVArchiveExtentKey> pending_retire;
    /** @brief D1 RAM tier: cache-owned immutable backing of the complete
     * prompt boundary (whole blocks shared, one private clipped block).
     * The backing owns its frame references independently of any seat, so a
     * retired prefix remains attachable with zero store reads and zero
     * writes. It is written to disk only when the RAM cap is reached
     * (pressure), never eagerly. */
    std::shared_ptr<const PooledKVBlockForward::ResidentPrefix> ram;
    /** @brief D1 exact token ancestry of the record's content boundary
     * (any class). Used by the canonical stem index and by disk-restore
     * identity verification; a hash is only an accelerator. */
    std::vector<int32_t> record_tokens;
    /** @return True while the record holds a cache-owned immutable backing. */
    bool ramResident() const noexcept { return ram != nullptr; }
    int ram_rows = 0;
    /** @brief D1 holder count: the record is protected (live) while ANY
     * holder remains, regardless of which slot retired first. */
    int holders = 0;
    /** @brief The authenticated route values stamped at write time; the
     * restore passes THE SAME values as the expectation parameters. */
    std::uint64_t trust_domain = 0;
    std::uint64_t ancestry_id = 0;
    /** @brief Identity of the participant layer map the record's sections
     * belong to (pagedKVLayerMapIdentity); a restore into a participant with
     * another map refuses. */
    std::uint64_t layer_map_identity = 0;
    /** @brief Recurrent layers whose state sections a complete boundary needs (0 for attention-only models). */
    int expected_recurrent_layers = 0;
    bool live = false;
};

/** @brief Frames idle retained prefixes gave back to a running request. */
struct PooledFrameReclaim
{
    std::size_t frames_demoted = 0; ///< Freed after the backing reached the disk tier.
    std::size_t frames_dropped = 0; ///< Freed by releasing the backing with its record.
    std::size_t records = 0;        ///< Idle records whose backing was released.
    bool satisfied = false;         ///< The pool has the requested headroom now.
    /** @return Every frame returned to the pool. */
    std::size_t frames() const noexcept { return frames_demoted + frames_dropped; }
};

/** @brief The outcome of one demotion run on one prefix. */
struct PooledPrefixDemotionOutcome
{
    std::vector<PagedDemotionMove> moved; ///< Real planned+executed moves.
    int head_rows = 0;                    ///< New RAM-resident row count.
    std::string refusal;                  ///< Nonempty = nothing moved/truncated.
    bool ok() const noexcept { return refusal.empty(); }
};

/** @brief D1 canonical live-stem index entry (one authority for live sharing). */
struct PooledLiveStem
{
    std::uint64_t namespace_id = 0;
    std::uint64_t prefix_id = 0;
    int slot = -1;
    std::vector<int32_t> tokens;
};

class PooledKVPrefixFlow final
{
public:
    /** @brief Wall seconds, injectable for deterministic expiry replay. */
    using Clock = std::uint64_t (*)() noexcept;
    static std::uint64_t wallSeconds() noexcept;
    std::uint64_t now() const noexcept { return clock_(); }

    /** @brief Commit an effective use after attach, never during lookup. */
    void recordUse(RetentionEntryKey source, std::uint64_t start_seconds,
        RetentionIntent requested = {});

    /**
     * @param instance The composed instance (RAM pool + table + optional
     *        disk route; disk-off keeps RAM-only custody).
     * @param metadata_capacity Bounded prefix-record membership (typed, > 0).
     * @param retention_capacity Bounded retention-owner membership (typed).
     * @param trust_domain The authenticated route trust domain (never 0).
     * @param ram_capacity Retained-backing frame cap (0 = retention capacity).
     * @throws std::invalid_argument on zero metadata capacity or trust domain.
     */
    PooledKVPrefixFlow(PagedKVInstance &instance,
        std::size_t metadata_capacity, std::size_t retention_capacity,
        std::uint64_t trust_domain, std::size_t ram_capacity, Clock clock = wallSeconds);
    /** @overload RAM cap defaults to the retention capacity. */
    [[maybe_unused]]
    PooledKVPrefixFlow(PagedKVInstance &instance,
        std::size_t metadata_capacity, std::size_t retention_capacity,
        std::uint64_t trust_domain);
    /** @brief Nothing stays retained once the session closes. */
    ~PooledKVPrefixFlow();

    /**
     * @brief Admit one request's retention intent (standard fields).
     * @return The typed record identity on success, or a precise refusal
     * (unsupported retention value, full metadata).
     */
    std::optional<PooledPrefixRecord> admit(std::uint64_t namespace_id,
        std::uint64_t prefix_id, std::string_view cache_retention,
        std::optional<std::uint64_t> start_seconds = std::nullopt);

    /** @brief Materialize the terminal row slab once before admission.
     * @param rows Admitted rows; at least one per serving seat. */
    void bindTerminalRows(int vocab, std::size_t rows, DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> authority);
    bool terminalEnabled() const noexcept { return vocab_ != 0; }
    /** @brief Publish only the final prompt logits. Decode never writes this bank. */
    bool publishTerminal(RetentionEntryKey key, std::span<const float> logits);
    /** @brief Borrow until holder release. Empty for off/unpublished rows. */
    std::span<const float> terminalRow(const PooledPrefixRecord &record) const;

    /**
     * @brief Require a recurrent checkpoint at every reuse boundary of this flow.
     *
     * Called once, before the first admission, when the participant has
     * recurrent layers. The flow then reuses a prefix only at a boundary
     * with a complete saved state, and its layer map names those layers.
     * @param images Admitted image count; zero serves every request fresh.
     */
    void bindRecurrent(CPUServingRecurrentStateBank &seats, std::size_t images, DeviceId device,
        std::shared_ptr<PhysicalMemoryAuthority> authority);
    /** @return The checkpoint bank of a hybrid participant, else null. */
    const PooledRecurrentCheckpointBank *recurrent() const noexcept { return recurrent_.get(); }
    /** @return Largest reusable boundary of @p record at or below @p matched rows (0 = none). */
    std::size_t reusableRows(const PooledPrefixRecord &record, std::size_t matched) const noexcept;
    /** @brief Save the committed state of @p seat as the record's boundary at @p tokens.
     * Under image pressure idle records yield first, in retention order.
     * @return False when no image could be freed; the boundary is then not reusable. */
    bool captureCheckpoint(RetentionEntryKey key, int tokens, int seat);
    /** @brief Restore the complete recurrent state of one boundary, from RAM or disk.
     * @return False with the seat unchanged when any section is missing or incompatible. */
    bool restoreCheckpoint(RetentionEntryKey key, int tokens, int seat, std::string *refusal);
    /** @brief Give a new branch the resident boundaries it shares with its source. */
    bool adoptCheckpoints(RetentionEntryKey key, std::vector<PooledRecurrentCheckpoint> inherited);

    /** @brief Publish this flow's tiers through passive observers (null = unobserved). */
    void bindTelemetry(std::shared_ptr<PrefixCacheTierTelemetry> ram,
        std::shared_ptr<PrefixCacheTierTelemetry> disk);
    /** @brief Publish retained bytes and entries after a serving-boundary mutation.
     * A frame shared by several records counts once; frames only a running
     * request holds are not retained prefixes and are not counted. */
    void publishOccupancy();
    /** @brief Retained bytes of one record's pages, terminal row and recurrent images. */
    std::size_t residentBytes(const PooledPrefixRecord &record) const;
    /** @brief Record one completed tier operation. */
    void observeRam(PrefixTierEvent event, std::size_t bytes) const;
    void observeDisk(PrefixTierEvent event, std::size_t bytes) const;

    /**
     * @brief Rebuild the records an earlier server left on disk.
     *
     * Called once, after every bind and before the first admission. A record
     * is adopted only when its manifest names this producer, layer map and
     * trust domain and every extent it lists is present. All other extents
     * are removed, so nothing on disk is charged without an owner.
     * @param producer Identity of this numerical program; 0 adopts nothing.
     * @return Adopted records.
     */
    std::size_t adoptStored(std::uint64_t producer);

    /** @return Whether an exact repeat of @p record can start from its terminal logits, in RAM or on disk. */
    bool hasTerminal(const PooledPrefixRecord &record) const noexcept;

    /** @brief Mark a prefix live (protected) or idle (victimizable/demotable). */
    bool setLive(std::uint64_t namespace_id, std::uint64_t prefix_id, bool live);
    /** @brief R55 (finding 4): admit-time eviction — when bounded metadata is
     * full, retire the lowest-value IDLE record exactly (extents + owner + slot)
     * so a retention cache never becomes a fixed lifetime admission quota.
     * Live/protected records are never candidates. @return True when room was
     * made (or nothing needed evicting); false = precise refusal, intact. */
    bool evictIdleForAdmission();

    /**
     * @brief Give idle retained frames back until the pool has @p needed_frames headroom.
     *
     * Idle state yields to running work. Victims come in the retention
     * owner's order: expired entries first, then unexpired ones from the
     * lowest class up. A running TTL ranks an entry; it never locks it. Only
     * records with a live holder are skipped. With a disk tier each backing is
     * written to disk before release; without one (or when that write fails
     * on a record that owns no extents) the backing is released with its
     * record. Frames are counted from the pool itself, so a frame shared with
     * a live reader is counted only when its last reader retires.
     * @return What was released and whether the headroom now exists.
     */
    PooledFrameReclaim reclaimIdleFrames(std::size_t needed_frames);

    /**
     * @brief Append the frames of every idle retained backing reclaimIdleFrames() could release.
     *
     * The same eligibility: RAM-backed records with no live holder. Frames
     * may repeat when idle backings share pages; callers count them once.
     */
    void appendIdleBackingFrames(std::vector<PhysicalPagePool::FrameHandle> &out) const;

    /**
     * @brief Demote the TAIL pages of one idle prefix to the disk tier.
     * @param namespace_id/prefix_id Record identity.
     * @param binding The binding whose live publication holds the prefix
     * (the flow exports its pages — the R23 seam — stamps them with the
     * route's trust/ancestry, plans tail-first deficit demotion, executes
     * through the composed store, and on success TRUNCATES the binding to
     * the resident head (RAM-side retirement at the call boundary).
     * @param deficit_pages Page-rounded deficit to demote.
     * @return The executed moves + new head rows, or a refusal with NOTHING
     * moved and NO truncation (all-or-none). On success the COMPLETE prefix
     * is store-resident (head + tail per layer, both stamped with the
     * route's trust/ancestry) and the binding is truncated to the resident
     * head (RAM-side retirement at the call boundary).
     */
    PooledPrefixDemotionOutcome demoteTail(std::uint64_t namespace_id,
        std::uint64_t prefix_id, PooledKVBlockForward &binding,
        std::size_t deficit_pages);

    /**
     * @brief Store the COMPLETE prefix as one store-resident head extent
     * (tail empty): the single-page serving-retirement form. Failure keeps
     * the record untouched. @return The stored row count.
     */
    bool storeFullPrefix(std::uint64_t namespace_id,
        std::uint64_t prefix_id, PooledKVBlockForward &binding,
        std::string *refusal = nullptr);

    /**
     * @brief Restore a hybrid prefix into a FRESH binding.
     * @param namespace_id/prefix_id Record identity.
     * @param binding Fresh destination binding (same pool/table authority).
     * @param max_visible_rows Optional head interval limit, applied after full provenance verification.
     * @return True on success: every stamped head+tail extent reads back
     * through the store, concat-merges into one full per-layer section, and
     * imports into the packed block root with the route's real
     * trust/ancestry expectations (the authenticated attach enforces; a
     * tampered or wrong-domain extent refuses). The record's extents are
     * cleared only after the complete import succeeded. Then the demoted
     * extents are RETIRED (move-between-tiers credits the source after
     * preservation): a real retire failure keeps that extent in the record's
     * pending_retire (owned, still admitted) and is reported in the refusal
     * string — the return value stays true (the restore itself succeeded).
     */
    bool restore(std::uint64_t namespace_id, std::uint64_t prefix_id,
        PooledKVBlockForward &binding, std::string *refusal = nullptr,
        std::optional<std::size_t> max_visible_rows = std::nullopt,
        std::size_t *sections_read = nullptr,
        std::optional<std::uint64_t> start_seconds = std::nullopt, RetentionIntent requested = {});

    /** @brief Pure retention resolution — no mutation, no record. The
     * serving boundary validates on EVERY path (miss, disk hit, RAM stem hit)
     * before any seat/record/storage mutation. */
    RetentionIntentResolution resolveIntent(std::string_view cache_retention) const;
    /** @brief Take one live holder of an admitted record (miss / restore /
     * RAM stem attach). @return False when no record exists. */
    bool takeHolder(std::uint64_t namespace_id, std::uint64_t prefix_id);
    /** @brief Drop one holder; the record is idle exactly when the last holder retires. */
    bool dropHolder(std::uint64_t namespace_id, std::uint64_t prefix_id);
    /**
     * @brief D1 RAM custody: retain the binding's prompt boundary as a
     * cache-owned immutable backing. On RAM-cap pressure the OLDEST backing
     * is written to disk exactly once (storeFromRam) before the new one is
     * retained. @return False when the backing cannot be retained (no
     * publishable front, cap write failed) — the caller then stores to disk
     * (durable path); the record is untouched on false.
     */
    bool retainRam(std::uint64_t namespace_id, std::uint64_t prefix_id,
        const std::vector<int32_t> &tokens, PooledKVBlockForward &binding,
        int rows);
    /**
     * @brief D1 canonical longest-compatible stem index (ONE authority for
     * RAM, disk and live sharing).
     * @return The record whose content shares the LONGEST exact-token prefix
     * with the request (collision-resolved by byte compare; hashes only
     * accelerate record lookup), plus the shared row count capped by the
     * record's content rows. The namespace is the trust partition; a request's
     * prompt_cache_key never enters it. A request with
     * a LONGER different suffix shares the common stem and prefills the rest
     * fresh; no partial-prefix alias ever shares beyond the common prefix.
     */
    PooledPrefixRecord *findSharedStem(std::uint64_t namespace_id, const std::vector<int32_t> &prompt,
        std::size_t &shared_rows);
    /** @brief Register the exact token ancestry of a live seat (canonical
     * live-stem index). */
    void registerLiveStem(std::uint64_t namespace_id, std::uint64_t prefix_id,
        int slot, const std::vector<int32_t> &tokens);
    /** @brief Retire a live-stem index entry (seat closed). */
    void unregisterLiveStem(std::uint64_t namespace_id, std::uint64_t prefix_id,
        int slot);
    /** @brief Canonical live-stem lookup: longest exact-token prefix over
     * registered live seats in the namespace. @return slot + shared rows. */
    const std::vector<PooledLiveStem> &liveStems() const noexcept { return live_stems_; }
    /** @brief Set the record's exact token ancestry (caller-authoritative
     * at admission/demotion time). Records without tokens refuse shared
     * attaches (fail closed). */
    bool setRecordTokens(std::uint64_t namespace_id, std::uint64_t prefix_id,
        const std::vector<int32_t> &tokens);

    /** @brief Bounded record access (no unbounded map on the hot path). */
    const PooledPrefixRecord *record(std::uint64_t namespace_id,
        std::uint64_t prefix_id) const;
    /** @brief R54e F1: re-attempt the record's pending retires (R51
     * contract) at the serving boundary.
     *
     * @return True when the record has NO pending retires afterwards
     * (either it had none, or every retry succeeded). A false return means
     * the record still owns admitted quota and must NEVER be treated as
     * content-less (a silent removal would strand unowned quota). */
    bool retryPendingRetires(std::uint64_t namespace_id,
                             std::uint64_t prefix_id);

    /** @brief Remove one record (the §8.4 cascade's exact discard): the
     * bounded metadata slot is freed (count_--, erase) — a later same-prefix
     * request re-admits fresh instead of duplicate-refusing on a zombie. */
    bool removeRecord(std::uint64_t namespace_id, std::uint64_t prefix_id);
    /**
     * @brief Drop a record's disk copy, and the record itself when no RAM
     *        backing and no holder keeps it.
     * @return False when an extent could not be removed. The record then has no
     *         disk content but still owns that extent (pending retirement).
     */
    bool discardStored(RetentionEntryKey key);
    /** @brief Mutable record access for the flow's own cascade/discard
     * paths (exact retire + owner remove — never a caller public surface). */
    PooledPrefixRecord *mutableRecord(std::uint64_t namespace_id,
        std::uint64_t prefix_id);

    /** @return Identity of this participant's layer map, stamped on every record. */
    std::uint64_t layerMapIdentity() const noexcept { return layer_map_identity_; }

    /** @return Admitted record count. */
    std::size_t count() const noexcept { return count_; }
    /** @return Sum of every record's admitted disk bytes (head+tail+pending).
     * Must equal the store quota exactly at any quiescent point — a
     * relocation/cascade bug shows up as an orphan difference. */
    std::size_t diskOwnedBytes() const;
    /** @return Admitted record membership. */
    std::size_t capacity() const noexcept { return records_.size(); }

private:
    PooledPrefixRecord *findRecord(std::uint64_t namespace_id, std::uint64_t prefix_id);
    /** @brief Write the record's RAM backing to disk (per-layer typed
     * extents, provenance stamped by the route), then release the backing.
     * Identity-based: the record may relocate across a cascade compaction,
     * so ownership transfer always re-locates before mutation. @return False
     * with the backing INTACT (never discarded) when any step fails. */
    bool storeRamBacking(std::uint64_t ns, std::uint64_t prefix);
    /**
     * @brief Free one image from the lowest-ranked idle record that uniquely holds one.
     *
     * A disk tier takes the whole prefix, so nothing is lost. Otherwise
     * prompt-end images go first: they serve only an exact repeat, which the
     * page boundary before them also serves for less than one page of prefill.
     * @param for_prompt_end The free image will hold a prompt end, which must
     *        not displace a page boundary of another prefix.
     */
    bool reclaimCheckpointImage(bool for_prompt_end);
    /** @brief Would the distinct retained frames including this prompt fit? */
    bool backingFits(const PooledKVBlockForward &binding, int rows) const;
    /** @param replacement Equal-exact backing already present (strict identity). */
    bool hasRamFor(PooledPrefixRecord &rec, std::size_t rows) const noexcept;
    PagedKVInstance &instance_;
    RetentionOwner owner_;
    Clock clock_;
    RetentionIntentResolver resolver_;
    std::uint64_t trust_domain_ = 0;
    std::uint64_t producer_ = 0; ///< Stamped into every manifest; set by adoptStored().
    /** @brief Layer map of this participant: every pool layer is an attention
     * layer of the main role, in pool order. */
    std::uint64_t layer_map_identity_ = 0;
    const std::size_t ram_capacity_; ///< D1 RAM backing FRAME cap (typed physical deficit).
    /** @brief Take a free terminal row, from the lowest-ranked idle prompt if need be. */
    std::shared_ptr<const std::size_t> takeTerminalRow();
    AlignedVector<float> terminal_rows_;
    std::vector<std::size_t> free_terminal_rows_;
    std::size_t vocab_ = 0;
    std::shared_ptr<PrefixCacheTierTelemetry> ram_telemetry_, disk_telemetry_;
    /** @brief Declared before records_: every image reference dies first. */
    std::unique_ptr<PooledRecurrentCheckpointBank> recurrent_;
    std::vector<PooledLiveStem> live_stems_;
    std::vector<PooledPrefixRecord> records_;
    std::size_t count_ = 0;
};
} // namespace llaminar2
