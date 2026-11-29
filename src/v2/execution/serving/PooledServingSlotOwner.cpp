/**
 * @file PooledServingSlotOwner.cpp
 * @brief R52 serving-side pooled slot lifecycle owner implementation.
 */
#include "execution/serving/PooledServingSlotOwner.h"
#include "execution/prefix_cache/BlockHash.h"

#include <algorithm>
#include <utility>

namespace llaminar2
{
namespace
{
std::uint64_t contentHash(const void *data, std::size_t bytes)
{
    return hashPrefixBytes(data, bytes);
}
} // namespace

PooledServingSlotOwner::PooledServingSlotOwner(PagedKVInstance &instance,
    int slots, int kv_heads, int head_dim, int layers, int page_tokens,
    int admitted_issuances, int readers_per_bank,
    std::optional<RetentionClass> ceiling, std::uint64_t trust_domain,
    std::size_t metadata_capacity, std::size_t retention_capacity)
    : instance_(instance),
      kv_heads_(kv_heads), head_dim_(head_dim), layers_(layers),
      page_tokens_(page_tokens), admitted_issuances_(admitted_issuances),
      readers_per_bank_(readers_per_bank), trust_domain_(trust_domain),
      bindings_(static_cast<std::size_t>(std::max(0, slots))),
      identities_(static_cast<std::size_t>(std::max(0, slots))),
      prompt_rows_(static_cast<std::size_t>(std::max(0, slots)), 0)
{
    flow_ = std::make_unique<PooledKVPrefixFlow>(instance_,
        metadata_capacity, retention_capacity, ceiling, trust_domain_);
}

bool PooledServingSlotOwner::admitSlot(int slot, std::uint64_t request_id,
    std::string_view retention, std::string_view key,
    const std::vector<int32_t> &prompt, int &restored_tokens,
    std::string &error, PooledServingObservation *observation)
{
    restored_tokens = 0;
    error.clear();
    if (observation) *observation = PooledServingObservation{};
    if (slot < 0 || static_cast<std::size_t>(slot) >= bindings_.size())
    {
        error = "pooled slot out of range: " + std::to_string(slot);
        return false;
    }
    if (prompt.empty())
    {
        error = "pooled slot admission requires a nonempty prompt";
        return false;
    }
    if (bindings_[static_cast<std::size_t>(slot)])
    {
        error = "pooled slot is already live (release before re-admit)";
        return false;
    }
    prompt_rows_[static_cast<std::size_t>(slot)] = static_cast<int>(prompt.size());
    bindings_[static_cast<std::size_t>(slot)] =
        std::make_unique<PooledKVDecodeBinding>(&instance_.pool(),
            &instance_.table(), request_id, slot, kv_heads_, head_dim_,
            page_tokens_, layers_, admitted_issuances_);
    auto *binding = bindings_[static_cast<std::size_t>(slot)].get();

    // Typed identity policy (byte identity only — the outer layer owns trust
    // isolation): namespace = explicit key hash (0 = unkeyed domain);
    // prefix = prompt content hash.
    const std::uint64_t ns = key.empty()
        ? 0
        : contentHash(key.data(), key.size());
    const auto prefix = contentHash(prompt.data(),
        prompt.size() * sizeof(int32_t));

    // HIT: a record with store-resident extents restores into the fresh
    // binding (route trust/ancestry enforced by the authenticated attach).
    const auto *rec = flow_->record(ns, prefix);
    // A content-LESS record (a demotion/admission that failed before any
    // store write) is never a hit and must not block the fresh admission —
    // retire the empty record so the same prefix re-admits (the zombie class
    // is closed at the serving boundary too).
    if (rec && rec->head_extents.empty() && rec->stored_rows == 0)
    {
        // R55 (finding 4): a LIVE record with no extents is a live COLD
        // request (admitted, awaiting its first prefill) — NEVER content-less.
        // A concurrent identical prompt must not remove or alias it; the
        // admission refuses precisely (one mutable record, one owner).
        if (rec->live)
        {
            error = "pooled prefix is in active use by another slot "
                    "(concurrent identical prompt)";
            bindings_[static_cast<std::size_t>(slot)].reset();
            return false;
        }
        // R54e F1: pending_retire means the record OWNS admitted quota (a
        // real retire failed — e.g. an R51-style transient directory
        // failure on the restore or rollback path; both clear the head/tail
        // and move the failed keys into pending). Such a record is NOT
        // content-less: silently removing it would strand owned quota.
        // Re-attempt the retries FIRST (the R51 healing contract); remove
        // only when they fully succeed, otherwise refuse precisely and keep
        // the record (owned + admitted) — never a silent drop.
        if (!rec->pending_retire.empty())
        {
            if (!flow_->retryPendingRetires(ns, prefix))
            {
                error = "pooled prefix has admitted quota pending retirement "
                        "(a prior retire failed); same-prefix admission is "
                        "refused until the pending retires succeed";
                bindings_[static_cast<std::size_t>(slot)].reset();
                return false;
            }
            rec = flow_->record(ns, prefix);
        }
        if (rec != nullptr && rec->pending_retire.empty() &&
            rec->head_extents.empty() && rec->stored_rows == 0)
        {
            (void)flow_->removeRecord(ns, prefix);
            rec = nullptr;
        }
    }
    // A HIT is any store-resident record: head+tail (multi-page demotion) or
    // head-only with the stored row count (single-page whole store, F1(a)).
    if (rec && !rec->head_extents.empty() &&
        (!rec->tail_extents.empty() || rec->stored_rows > 0))
    {
        if (!flow_->restore(ns, prefix, *binding, &error))
        {
            bindings_[static_cast<std::size_t>(slot)].reset();
            return false;
        }
        if (!flow_->setLive(ns, prefix, true))
        {
            error = "pooled restored prefix could not be marked live";
            bindings_[static_cast<std::size_t>(slot)].reset();
            return false;
        }
        identities_[static_cast<std::size_t>(slot)] = {ns, prefix};
        // Fable §I (aligned duplicate): a FULL hit restored P rows (the whole
        // prompt boundary); the session must consume only P-1 — its terminal
        // prefill writes the LAST prompt row at position P-1 — otherwise the
        // last prompt token appears twice and the first decision is one
        // position late (never equal to cold). Truncate the restored binding
        // to P-1 rows (atomic, all-or-none) and report P-1 restored.
        restored_tokens = binding->nextPosition();
        if (restored_tokens > 0 &&
            restored_tokens == static_cast<int>(prompt.size()))
        {
            if (!binding->truncateAllLayers(restored_tokens - 1))
            {
                error = "pooled full-hit restore cannot seat the terminal prompt row";
                bindings_[static_cast<std::size_t>(slot)].reset();
                return false;
            }
            --restored_tokens;
        }
        if (observation)
        {
            observation->hit = true;
            observation->restored_rows = restored_tokens;
            observation->matched_blocks =
                (restored_tokens + page_tokens_ - 1) / page_tokens_;
            // Section 8.3: every retired prefix is fully store-resident; the
            // restore reads the disk extents (head [+ tail]). A resident
            // attach needing no store read would report "ram".
            observation->source_tier = "disk";
        }
        return true;
    }
    // MISS: admit the retention intent (resolver + operator ceiling + typed
    // refusals), mark live.
    auto admitted = flow_->admit(ns, prefix, retention, key);
    if (!admitted)
    {
        error = "pooled retention admission refused (unsupported value, "
                "above the operator ceiling, duplicate or full metadata)";
        bindings_[static_cast<std::size_t>(slot)].reset();
        return false;
    }
    if (!flow_->setLive(ns, prefix, true))
    {
        error = "pooled prefix could not be marked live";
        bindings_[static_cast<std::size_t>(slot)].reset();
        return false;
    }
    identities_[static_cast<std::size_t>(slot)] = {ns, prefix};
    if (observation)
    {
        observation->hit = false;
        observation->restored_rows = 0;
        observation->matched_blocks = 0;
        observation->source_tier = "-";
    }
    return true;
}

bool PooledServingSlotOwner::demoteSlot(int slot, std::string &error)
{
    error.clear();
    if (slot < 0 || static_cast<std::size_t>(slot) >= bindings_.size())
    {
        error = "pooled slot out of range: " + std::to_string(slot);
        return false;
    }
    auto &binding = bindings_[static_cast<std::size_t>(slot)];
    if (!binding)
        return true; // Nothing to demote (already released).
    const int rows = binding->hasLivePublication()
        ? binding->priorFor(0)->snapshot.view().rows()
        : 0;
    const auto [ns, prefix] = identities_[static_cast<std::size_t>(slot)];
    // R55 (finding 3): the archive stores the PROMPT boundary ONLY. The
    // binding's publication includes request-private generated suffix rows;
    // truncate to the admitted prompt length BEFORE any store write (the
    // atomic truncate is all-or-none; a refusal means NOTHING is stored and
    // the binding keeps its rows — the demotion fails precisely, no partial
    // prompt content ever lands under a foreign identity).
    const int prompt_rows = prompt_rows_[static_cast<std::size_t>(slot)];
    if (prompt_rows <= 0 || prompt_rows > rows)
    {
        error = "pooled demotion has no valid prompt boundary (" +
                std::to_string(prompt_rows) + " of " + std::to_string(rows) + " rows)";
        return false;
    }
    if (prompt_rows < rows && !binding->truncateAllLayers(prompt_rows))
    {
        error = "pooled demotion cannot truncate to the prompt boundary";
        (void)flow_->setLive(ns, prefix, false); // Request retired: idle metadata.
        return false;
    }
    const int stored_rows = prompt_rows;
    if (stored_rows <= 0)
    {
        // Empty request: release, nothing to preserve.
        releaseSlot(slot);
        return true;
    }
    // Tail-first deficit: demote every page except the final resident one
    // (the R49 tail-first semantics at the serving boundary). A SINGLE-page
    // prefix is stored WHOLE (storeFullPrefix — head-only store-resident
    // extents; F1(a): no zombie record — the follow-up request restores it),
    // then the slot releases its binding (the store owns the prefix).
    const int total_pages = (stored_rows + page_tokens_ - 1) / page_tokens_;
    if (total_pages == 1)
    {
        if (!flow_->setLive(ns, prefix, false))
        {
            error = "pooled prefix could not be marked idle";
            return false;
        }
        if (!flow_->storeFullPrefix(ns, prefix, *binding, &error))
        {
            (void)flow_->setLive(ns, prefix, false); // Already idle; keep it.
            return false;
        }
    }
    else if (total_pages > 1)
    {
        if (!flow_->setLive(ns, prefix, false))
        {
            error = "pooled prefix could not be marked idle for demotion";
            return false;
        }
        auto outcome = flow_->demoteTail(ns, prefix, *binding,
            static_cast<std::size_t>(total_pages - 1));
        if (!outcome.ok())
        {
            error = "pooled demotion refused: " + outcome.refusal;
            return false;
        }
    }
    releaseSlot(slot);
    return true;
}

void PooledServingSlotOwner::releaseSlot(int slot)
{
    if (slot < 0 || static_cast<std::size_t>(slot) >= bindings_.size())
        return;
    // A released slot's request has retired: its pooled record becomes IDLE
    // metadata (live-cold protection applies only while A REQUEST is in
    // flight; a released request can never alias later admissions).
    const auto [ns, prefix] = identities_[static_cast<std::size_t>(slot)];
    if (ns != 0 || prefix != 0)
        (void)flow_->setLive(ns, prefix, false);
    bindings_[static_cast<std::size_t>(slot)].reset();
    identities_[static_cast<std::size_t>(slot)] = {0, 0};
    prompt_rows_[static_cast<std::size_t>(slot)] = 0;
}
} // namespace llaminar2
