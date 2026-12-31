/**
 * @file RetentionOwner.h
 * @brief §8.4 client retention intent and tier ordering (one authority).
 *
 * Design §8.4 + plan P3: "Implement the design §8.4 tier ordering in the
 * same retention owner: typed intent (namespace, class, expiry) in bounded
 * admitted metadata; unexpired class, then value, then stable tie-break;
 * expiry refreshed only by effective use; shared pages at the highest
 * referencing class and moved once; tail-first, deficit-only demotion that
 * cascades only on real overflow and discards only from the lowest enabled
 * tier. Live state and protected continuations outrank every class."
 *
 * THIS ownership unit covers the RETENTION ORDERING authority: typed class
 * map (code-owned, one source), bounded admitted per-entry intent metadata,
 * priority expiry (minimum lifetime measured from the request start that wrote
 * or last effectively used the entry), effective-use-only refresh, the
 * three-level victim order (unexpired class longest first, then the §8.2
 * value score, then the stable older-effective-use sequence tie-break),
 * deficit-only selection restricted to idle entries (live/protected state
 * outrank every class and are never selected), and the shared-page class
 * aggregation (highest unexpired class of every referencing entry).
 *
 * The owner performs NO movement, NO page/byte accounting and NO quota: the
 * tier driver (composed route, later M) consumes the ordered victims and
 * applies tail-first/deficit-only cascade semantics; PMA and the store remain
 * the physical owners. Victim ordering is deterministic and device-free.
 */
#pragma once
#include "RetentionTypes.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace llaminar2
{
/** @brief §8.2 value score in one typed, totally-ordered struct.
 *
 * The documented total order used for victim ranking: higher score = more
 * valuable. Comparison is lexicographic on (recency, frequency, reuse
 * likelihood, avoided compute, footprint asc, restore cost ASC) — a larger
 * footprint reduces value, a smaller measured restore cost increases it. */
struct RetentionValueScore
{
    std::uint64_t recency = 0;
    std::uint64_t frequency = 0;
    std::uint64_t reuse_likelihood = 0;
    std::uint64_t avoided_compute = 0;
    std::uint64_t footprint = 0;
    std::uint64_t restore_cost = 0;
    bool operator<(const RetentionValueScore &o) const noexcept
    {
        if (recency != o.recency) return recency < o.recency;
        if (frequency != o.frequency) return frequency < o.frequency;
        if (reuse_likelihood != o.reuse_likelihood) return reuse_likelihood < o.reuse_likelihood;
        if (avoided_compute != o.avoided_compute) return avoided_compute < o.avoided_compute;
        if (footprint != o.footprint) return footprint < o.footprint;
        return restore_cost < o.restore_cost;
    }
    bool operator==(const RetentionValueScore &o) const noexcept = default;
};

/** @brief One §8.4 typed retention intent (class + minimum lifetime). */
struct RetentionIntent
{
    RetentionClass cls = RetentionClass::Default;
    /** @brief Minimum lifetime in seconds from the writing request start;
     * zero = "no strong retention promise" (value-score governed only). */
    std::uint64_t priority_seconds = 0;
};

/** @brief One entry's identity within a retention namespace. */
struct RetentionEntryKey
{
    std::uint64_t namespace_id = 0;
    std::uint64_t entry_id = 0;
    bool operator==(const RetentionEntryKey &) const = default;
};

/**
 * @brief Code-owned standard-value-to-class map (§8.4/P0 baseline).
 *
 * One source for the accepted values and their classes/lifetimes. A
 * recognized field with an unsupported value is REFUSED with a precise
 * diagnostic (never silently mapped); an absent value selects the code-owned
 * default class. No vendor extension is interpreted.
 */
class RetentionClassMap final
{
public:
    /**
     * @return The typed intent for a standard request value (absent == empty
     * string) or empty with a precise diagnostic for an unsupported value.
     */
    static std::optional<RetentionIntent> forValue(std::string_view value,
        std::string *refusal = nullptr);
};

/**
 * @brief Bounded admitted §8.4 retention metadata + deterministic victim order.
 *
 * The metadata is bounded admitted state (capacity, refuse beyond — never an
 * unbounded key map) priced by the caller in the BOM. Entries are either
 * protected/live (running requests, protected live continuations) or idle;
 * the owner NEVER selects a protected entry as a victim. Expiry uses
 * caller-supplied wall time in seconds: priority expires at
 * start_seconds + priority_seconds; an expired entry keeps its value score but
 * loses its class. Refresh happens ONLY on effective use (§8.2 ordered
 * receipt); a provisional peek never refreshes.
 */
class RetentionOwner final
{
public:
    /**
     * @param metadata_capacity Admitted entry-record membership (bounded).
     * @throws std::invalid_argument For a zero capacity (unrepresentable).
     */
    explicit RetentionOwner(std::size_t metadata_capacity);

    /**
     * @brief Admit one entry's typed retention intent as bounded metadata.
     * @param key Exact namespace/entry identity (no duplicate admission).
     * @param intent Typed class + minimum lifetime.
     * @param start_seconds Wall time at the writing request start.
     * @param value Value score (kept past expiry).
     * @param live Start-protected (running request writes are live).
     * @return True when admitted; false without mutation when the identity is
     * duplicate or the bounded metadata is full.
     */
    bool admit(RetentionEntryKey key, RetentionIntent intent,
        std::uint64_t start_seconds, RetentionValueScore value,
        bool live = true);

    /** @brief §8.2 effective use: refresh the expiry under the same ordered
     * receipt (moves start_seconds to the use time). No-op for a
     * never-admitted key. @return True when the entry exists and refreshed. */
    bool refresh(RetentionEntryKey key, std::uint64_t use_seconds,
        RetentionIntent requested = {});

    /** @brief Provisional inspection: NEVER refreshes; fetches the owner's
     * intent/score state without changing any memory. */
    std::optional<RetentionIntent> peek(RetentionEntryKey key,
        RetentionValueScore *score = nullptr) const;

    /** @return Wall time from which the entry's priority runs, or empty for an unknown key. */
    std::optional<std::uint64_t> prioritySince(RetentionEntryKey key) const;

    /** @brief Whether the entry is expired at the current time (class is
     * lost when expired; the value score is retained). */
    bool expired(RetentionEntryKey key, std::uint64_t now) const;

    /** @brief Mark an entry live (protected) or idle (victimizable). */
    bool setLive(RetentionEntryKey key, bool live);

    /** @brief Remove one entry when the tier driver discards it. */
    bool remove(RetentionEntryKey key);

    /**
     * @brief Select at most `deficit` victims by the §8.4 order.
     *
     * Deficit-only: never more than the requested deficit; fewer only when
     * the idle set is smaller. Victim rank: (0) idle before protected (never
     * selected), (1) expired entries first (class lost, value kept), then
     * UNEXPIRED lowest class rank first (InMemory before Default before
     * TieredDay), (2) within one class lower value score first, (3) stable
     * tie-break OLDER effective-use sequence first. Live/protected entries
     * are never in the result.
     */
    std::vector<RetentionEntryKey> selectVictims(std::uint64_t now,
        std::size_t deficit) const;

    /**
     * @brief Shared-page class aggregation: the highest UNEXPIRED class of
     * every referencing entry (an expired reference never raises the class),
     * i.e. the class the shared page keeps while any reference holds it.
     */
    std::optional<RetentionClass> sharedClass(
        const std::vector<RetentionEntryKey> &referencing,
        std::uint64_t now) const;

    /** @return Admitted entry count (bounded metadata occupancy). */
    std::size_t count() const noexcept { return count_; }
    /** @return Admitted metadata capacity (typed membership, not a constant). */
    std::size_t capacity() const noexcept { return entries_.size(); }

private:
    struct Entry
    {
        RetentionEntryKey key;
        RetentionIntent intent;
        std::uint64_t start_seconds = 0;
        std::uint64_t effective_use_seq = 0;
        RetentionValueScore value;
        bool live = true;

        /** @brief Compare elapsed seconds without overflowing a deadline. */
        bool expiredAt(std::uint64_t now) const noexcept
        {
            return intent.priority_seconds == 0 ||
                (now >= start_seconds && now - start_seconds >= intent.priority_seconds);
        }
    };
    std::vector<Entry> entries_; ///< Admitted-membership-sized metadata.
    std::size_t count_ = 0;
    std::uint64_t next_use_seq_ = 0;
};
} // namespace llaminar2
