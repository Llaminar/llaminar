/**
 * @file PooledKVPrefixFlow.h
 * @brief One typed prefix flow over a composed instance (P3 M11).
 *
 * The prefix-flow WIRING: request admission (standard retention fields via
 * the §8.4 resolver with the operator ceiling) -> retention-owner record
 * (bounded admitted metadata) -> demotion run (PagedKVRetentionDemotion plan
 * + PagedKVDemotionExecutor over REAL binding exports, RAM-side retirement =
 * the binding truncate at the call boundary) -> restore run (real
 * trust/ancestry expectations from the ROUTE, not the archive's own record:
 * the flow stamps withProvenance at write so the table-level authenticated
 * attach enforces for real).
 *
 * ONE composed instance owns everything: the RAM pool, the table, and the
 * disk store (route-validated, quota-admitted). All prefix records are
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
#include "execution/prefix_cache/RetentionIntentResolver.h"
#include "execution/prefix_cache/RetentionOwner.h"
#include "planning/PagedKVInstance.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace llaminar2
{
/** @brief One bounded prefix record: resident head + stamped tail extents. */
struct PooledPrefixRecord
{
    std::uint64_t namespace_id = 0;
    std::uint64_t prefix_id = 0;
    RetentionEntryKey owner_key;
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
    /** @brief The authenticated route values stamped at write time; the
     * restore passes THE SAME values as the expectation parameters. */
    std::uint64_t trust_domain = 0;
    std::uint64_t ancestry_id = 0;
    bool live = false;
};

/** @brief The outcome of one demotion run on one prefix. */
struct PooledPrefixDemotionOutcome
{
    std::vector<PagedDemotionMove> moved; ///< Real planned+executed moves.
    int head_rows = 0;                    ///< New RAM-resident row count.
    std::string refusal;                  ///< Nonempty = nothing moved/truncated.
    bool ok() const noexcept { return refusal.empty(); }
};

class PooledKVPrefixFlow final
{
public:
    /**
     * @param instance The composed instance (RAM pool + table + disk route).
     * @param metadata_capacity Bounded prefix-record membership (typed, > 0).
     * @param retention_capacity Bounded retention-owner membership (typed).
     * @param ceiling Optional operator retention-class ceiling.
     * @param trust_domain The authenticated route trust domain (never 0).
     */
    PooledKVPrefixFlow(PagedKVInstance &instance,
        std::size_t metadata_capacity, std::size_t retention_capacity,
        std::optional<RetentionClass> ceiling, std::uint64_t trust_domain);

    /**
     * @brief Admit one request's retention intent (standard fields).
     * @return The typed record identity on success, or a precise refusal
     * (unsupported retention value, above ceiling, full metadata).
     */
    std::optional<PooledPrefixRecord> admit(std::uint64_t namespace_id,
        std::uint64_t prefix_id, std::string_view cache_retention,
        std::string_view cache_key);

    /** @brief Mark a prefix live (protected) or idle (victimizable/demotable). */
    bool setLive(std::uint64_t namespace_id, std::uint64_t prefix_id, bool live);
    /** @brief R55 (finding 4): admit-time eviction — when bounded metadata is
     * full, retire the lowest-value IDLE record exactly (extents + owner + slot)
     * so a retention cache never becomes a fixed lifetime admission quota.
     * Live/protected records are never candidates. @return True when room was
     * made (or nothing needed evicting); false = precise refusal, intact. */
    bool evictIdleForAdmission();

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
        std::optional<std::size_t> max_visible_rows = std::nullopt);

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
    /** @brief Mutable record access for the flow's own cascade/discard
     * paths (exact retire + owner remove — never a caller public surface). */
    PooledPrefixRecord *mutableRecord(std::uint64_t namespace_id,
        std::uint64_t prefix_id);

    /** @return Admitted record count. */
    std::size_t count() const noexcept { return count_; }
    /** @return Admitted record membership. */
    std::size_t capacity() const noexcept { return records_.size(); }

private:
    PooledPrefixRecord *findRecord(std::uint64_t namespace_id, std::uint64_t prefix_id);
    /** @brief §8.4 ordinal clock: monotonic, caller-owned by the flow (no
     * wall clock; deterministic replay). */
    std::uint64_t ordinal() noexcept { return ++ordinal_; }
    PagedKVInstance &instance_;
    RetentionOwner owner_;
    std::uint64_t ordinal_ = 0;
    RetentionIntentResolver resolver_;
    std::uint64_t trust_domain_ = 0;
    std::vector<PooledPrefixRecord> records_;
    std::size_t count_ = 0;
};
} // namespace llaminar2
