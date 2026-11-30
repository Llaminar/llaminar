/**
 * @file PooledServingSlotOwner.cpp
 * @brief R52 serving-side pooled slot lifecycle owner implementation.
 */
#include "execution/serving/PooledServingSlotOwner.h"
#include "execution/prefix_cache/BlockHash.h"

#include <algorithm>
#include <limits>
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
    int slots, std::optional<RetentionClass> ceiling, std::uint64_t trust_domain,
    std::size_t metadata_capacity, std::size_t retention_capacity,
    std::size_t ram_capacity)
    : instance_(instance), slots_(slots),
      page_tokens_(instance.table().tableGeometry().page_tokens), trust_domain_(trust_domain)
{
    if (slots_ <= 0 || static_cast<std::size_t>(slots_) > instance_.forwardSeatCount())
        throw std::invalid_argument("Pooled serving requires its original instance's complete admitted seats");
    identities_.resize(static_cast<std::size_t>(slots_));
    prompt_tokens_.resize(static_cast<std::size_t>(slots_));
    retention_.resize(static_cast<std::size_t>(slots_));
    key_.resize(static_cast<std::size_t>(slots_));
    flow_record_.resize(static_cast<std::size_t>(slots_));
    intent_cls_.resize(static_cast<std::size_t>(slots_));
    flow_ = std::make_unique<PooledKVPrefixFlow>(instance_,
        metadata_capacity, retention_capacity, ceiling, trust_domain_,
        ram_capacity);
}

bool PooledServingSlotOwner::stemMatches(const std::vector<int32_t> &candidate,
    const std::vector<int32_t> &boundary, std::size_t need) noexcept
{
    if (need == 0 || candidate.size() < need || boundary.size() < need)
        return false;
    // EXACT token ancestry (collision-resolving): equal byte stem only. The
    // prefix hash is an accelerator for record lookup, never the key.
    return std::equal(boundary.begin(),
        boundary.begin() + static_cast<std::ptrdiff_t>(need), candidate.begin());
}

PooledKVBlockForward *PooledServingSlotOwner::bindingFor(int slot) const noexcept
{
    if (slot < 0 || slot >= slots_) return nullptr;
    auto &seat = instance_.forwardSeat(static_cast<std::size_t>(slot));
    return seat.requestId() ? &seat : nullptr;
}

void PooledServingSlotOwner::finishRamAdmission(int slot,
    std::uint64_t ns, std::uint64_t prefix, std::uint64_t record_ns,
    std::uint64_t record_prefix, const std::vector<int32_t> &prompt,
    std::string_view retention, std::string_view key, RetentionClass intent_cls,
    int restored_rows, PooledServingObservation *observation)
{
    identities_[static_cast<std::size_t>(slot)] = {ns, prefix};
    prompt_tokens_[static_cast<std::size_t>(slot)] = prompt;
    flow_record_[static_cast<std::size_t>(slot)] = {record_ns, record_prefix};
    retention_[static_cast<std::size_t>(slot)] = retention;
    key_[static_cast<std::size_t>(slot)] = key;
    intent_cls_[static_cast<std::size_t>(slot)] = intent_cls;
    if (observation)
    {
        observation->hit = true;
        observation->restored_rows = restored_rows;
        observation->matched_blocks =
            (restored_rows + page_tokens_ - 1) / page_tokens_;
        observation->source_tier = "ram";
    }
}

bool PooledServingSlotOwner::admitSlot(int slot, std::uint64_t request_id,
    std::string_view retention, std::string_view key,
    const std::vector<int32_t> &prompt, int &restored_tokens,
    std::string &error, PooledServingObservation *observation)
{
    restored_tokens = 0;
    error.clear();
    if (observation) *observation = PooledServingObservation{};
    if (slot < 0 || slot >= slots_ || !request_id)
    {
        error = "pooled seat or request identity is invalid";
        return false;
    }
    // D1 correction: retention intent resolves BEFORE any mutation — the
    // resolver/ceiling gate applies to misses, disk hits AND ram stem hits.
    const auto resolution = flow_->resolveIntent(retention, key);
    if (!resolution.ok())
    {
        error = resolution.refusal;
        return false;
    }
    const auto intent_cls = resolution.intent->cls;
    if (prompt.empty() || prompt.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        error = "pooled slot admission requires a representable nonempty prompt";
        return false;
    }
    auto *binding = &instance_.forwardSeat(static_cast<std::size_t>(slot));
    if (binding->requestId())
    {
        error = "pooled slot is already live (release before re-admit)";
        return false;
    }
    binding->open(request_id);
    struct PendingSeat
    {
        PooledKVBlockForward *binding;
        ~PendingSeat() { if (binding) binding->clear(); }
    } pending{binding};

    // Typed identity policy: namespace = the resolver's key namespace (single
    // authority); prefix = prompt content hash. STEAM/ANCESTRY is proven by
    // exact token bytes, never by these hashes alone.
    const std::uint64_t ns = resolution.namespace_id.value_or(0);
    const auto prefix = contentHash(prompt.data(),
        prompt.size() * sizeof(int32_t));
    const auto prefix_rows = prompt.size() - 1; // Terminal prompt row stays outstanding.

    // D1 RAM custody hit: a cache-owned immutable backing proves exact token
    // ancestry and reaches the longest compatible stem. No store read, no
    // eager write. The record is protected by its own holder count.
    if (prefix_rows > 0)
    {
        std::size_t shared_rows = 0;
        auto *stem = flow_->ramStemMatch(ns, prompt, shared_rows);
        if (stem && static_cast<std::size_t>(stem->ram_rows) >= prefix_rows &&
            binding->attachPrefix(*stem->ram, static_cast<int>(prefix_rows)))
        {
            if (!flow_->takeHolder(stem->namespace_id, stem->prefix_id))
            {
                error = "pooled RAM record disappeared during stem attach";
                return false;
            }
            pending.binding = nullptr;
            restored_tokens = static_cast<int>(prefix_rows);
            finishRamAdmission(slot, ns, prefix,
                stem->namespace_id, stem->prefix_id, prompt,
                retention, key, intent_cls,
                static_cast<int>(prefix_rows), observation);
            return true;
        }
    }
    // D1 LIVE stem share: an overlapping live request with a byte-equal stem
    // adopts the live immutable frames (whole blocks shared, one private
    // clipped boundary). The loop covers the exact-identical case too.
    if (prefix_rows > 0)
    {
        for (int s = 0; s < slots_; ++s)
        {
            if (s == slot) continue;
            const auto &peer_ids = identities_[static_cast<std::size_t>(s)];
            if (peer_ids.first != ns) continue;
            const auto &peer_tokens = prompt_tokens_[static_cast<std::size_t>(s)];
            if (!stemMatches(peer_tokens, prompt, prefix_rows))
                continue;
            auto *peer = bindingFor(s);
            if (!peer || peer->position() < static_cast<int>(prefix_rows))
                continue;
            if (!binding->attachPrefix(*peer, static_cast<int>(prefix_rows)))
                continue;
            // Holder accounting on the peer's record: exact-identical peers
            // share THEIR record; stem peers share the peer's flow record.
            auto peer_rec = flow_record_[static_cast<std::size_t>(s)];
            if (peer_rec.first == 0 && peer_rec.second == 0)
            {
                peer_rec = {peer_ids.first, peer_ids.second};
                if (flow_->record(peer_rec.first, peer_rec.second) == nullptr)
                    continue; // peer not record-backed (cannot happen; be safe).
            }
            if (!flow_->takeHolder(peer_rec.first, peer_rec.second))
                continue;
            pending.binding = nullptr;
            restored_tokens = static_cast<int>(prefix_rows);
            finishRamAdmission(slot, ns, prefix,
                peer_rec.first, peer_rec.second, prompt,
                retention, key, intent_cls,
                static_cast<int>(prefix_rows), observation);
            return true;
        }
    }
    // HIT: a record with store-resident extents restores into the fresh
    // binding (route trust/ancestry enforced by the authenticated attach).
    const auto *rec = flow_->record(ns, prefix);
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
        // Restore only P-1 from a full hit in the same admitted transaction.
        // No second root or tail frame is needed, and disk custody remains
        // with the source until that exact destination prefix is preserved.
        if (!flow_->restore(ns, prefix, *binding, &error, prompt.size() - 1))
            return false;
        restored_tokens = binding->position();
        if (!flow_->takeHolder(ns, prefix))
        {
            error = "pooled restored prefix could not take a holder";
            return false;
        }
        identities_[static_cast<std::size_t>(slot)] = {ns, prefix};
        prompt_tokens_[static_cast<std::size_t>(slot)] = prompt;
        retention_[static_cast<std::size_t>(slot)] = retention;
        key_[static_cast<std::size_t>(slot)] = key;
        flow_record_[static_cast<std::size_t>(slot)] = {ns, prefix};
        intent_cls_[static_cast<std::size_t>(slot)] = intent_cls;
        pending.binding = nullptr;
        if (observation)
        {
            observation->hit = true;
            observation->restored_rows = restored_tokens;
            observation->matched_blocks =
                (restored_tokens + page_tokens_ - 1) / page_tokens_;
            observation->source_tier = "disk";
        }
        return true;
    }
    // MISS: admit the resolved retention intent (typed refusals), take the
    // first holder.
    auto admitted = flow_->admit(ns, prefix, retention, key);
    if (!admitted)
    {
        error = "pooled retention admission refused (unsupported value, "
                "above the operator ceiling, duplicate or full metadata)";
        return false;
    }
    if (!flow_->takeHolder(ns, prefix))
    {
        error = "pooled prefix could not be marked live";
        return false;
    }
    identities_[static_cast<std::size_t>(slot)] = {ns, prefix};
    prompt_tokens_[static_cast<std::size_t>(slot)] = prompt;
    retention_[static_cast<std::size_t>(slot)] = retention;
    key_[static_cast<std::size_t>(slot)] = key;
    flow_record_[static_cast<std::size_t>(slot)] = {ns, prefix};
    intent_cls_[static_cast<std::size_t>(slot)] = intent_cls;
    pending.binding = nullptr;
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
    if (slot < 0 || slot >= slots_)
    {
        error = "pooled slot out of range: " + std::to_string(slot);
        return false;
    }
    auto *binding = bindingFor(slot);
    if (!binding) return true;
    const int rows = binding->position();
    const auto [ns, prefix] = identities_[static_cast<std::size_t>(slot)];
    const auto [record_ns, record_prefix] = flow_record_[static_cast<std::size_t>(slot)];
    // R55 (finding 3): the archive stores the PROMPT boundary ONLY. The
    // binding's publication includes request-private generated suffix rows;
    // truncate to the admitted prompt length BEFORE any store write (the
    // atomic truncate is all-or-none; a refusal means NOTHING is stored and
    // the binding keeps its rows — the demotion fails precisely, no partial
    // prompt content ever lands under a foreign identity).
    const int prompt_rows = static_cast<int>(prompt_tokens_[static_cast<std::size_t>(slot)].size());
    if (prompt_rows <= 0 || prompt_rows > rows)
    {
        error = "pooled demotion has no valid prompt boundary (" +
                std::to_string(prompt_rows) + " of " + std::to_string(rows) + " rows)";
        return false;
    }
    if (prompt_rows < rows && !binding->truncate(prompt_rows))
    {
        error = "pooled demotion cannot truncate to the prompt boundary";
        return false;
    }
    // D1 holder discipline: the record stays PROTECTED while ANY holder
    // remains. The durable custody transfer (RAM backing or disk store)
    // happens when the LAST holder retires, so an owner-first retirement can
    // never discard content still referenced by a co-holder.
    // Only the RECORD OWNER (the holder whose identity equals the record
    // identity) may transfer content: it is the sole holder of the complete
    // prompt boundary. Shared-stem holders carry a prefix of it and never
    // decide storage.
    const bool owner_record = (ns == record_ns && prefix == record_prefix);
    auto *rec = (record_ns || record_prefix) ? flow_->record(record_ns, record_prefix) : nullptr;
    if (rec != nullptr)
    {
        (void)flow_->dropHolder(record_ns, record_prefix);
        rec = flow_->record(record_ns, record_prefix);
        if (rec == nullptr)
        {
            clearSeat(slot);
            return true;
        }
        if (!owner_record)
        {
            clearSeat(slot);
            return true; // Stem holder: content custody stays with the owner.
        }
        if (rec->holders > 0)
        {
            // D1: value-governed classes retain the immutable backing AT the
            // owner's retirement (zero eager writes; backing frames protect
            // the content while co-holders remain). A durable class stores
            // only when the LAST holder retires (exact co-holders are
            // content-equivalent and can transfer then).
            if (intent_cls_[static_cast<std::size_t>(slot)] != RetentionClass::TieredDay)
                (void)flow_->retainRam(record_ns, record_prefix,
                    prompt_tokens_[static_cast<std::size_t>(slot)], *binding, prompt_rows);
            clearSeat(slot);
            return true;
        }
        // Record owner AND last holder retired. D1 custody: a durable class
        // stores to disk; value-governed classes retain the immutable
        // backing (zero eager writes) and reach disk only when the RAM cap
        // forces an eviction (real pressure). A backing that cannot be
        // retained falls back to the durable store (fail closed).
        if (intent_cls_[static_cast<std::size_t>(slot)] != RetentionClass::TieredDay)
        {
            if (flow_->retainRam(record_ns, record_prefix,
                    prompt_tokens_[static_cast<std::size_t>(slot)], *binding, prompt_rows))
            {
                clearSeat(slot);
                return true;
            }
        }
        // TieredDay (24h durable contract) or RAM-custody fallback: store.
        const int total_pages = (prompt_rows + page_tokens_ - 1) / page_tokens_;
        bool stored = false;
        if (total_pages == 1)
            stored = flow_->storeFullPrefix(record_ns, record_prefix, *binding, &error);
        else if (total_pages > 1)
        {
            auto outcome = flow_->demoteTail(record_ns, record_prefix, *binding,
                static_cast<std::size_t>(total_pages - 1));
            if (outcome.ok())
                stored = true;
            else
                error = "pooled demotion refused: " + outcome.refusal;
        }
        if (!stored)
        {
            // Keep the record's custody (idle, unchanged) for a retry after
            // the refusal; the seat is released either way.
            clearSeat(slot);
            return false;
        }
        clearSeat(slot);
        return true;
    }
    // No record: a cold identity whose record was already discarded. Nothing
    // to preserve; drop the seat. (Only the shared-stem case lacks a record,
    // and its content lives in the stem record's custody.)
    clearSeat(slot);
    return true;
}

void PooledServingSlotOwner::clearSeat(int slot) noexcept
{
    instance_.forwardSeat(static_cast<std::size_t>(slot)).clear();
    identities_[static_cast<std::size_t>(slot)] = {0, 0};
    prompt_tokens_[static_cast<std::size_t>(slot)].clear();
    retention_[static_cast<std::size_t>(slot)].clear();
    key_[static_cast<std::size_t>(slot)].clear();
    flow_record_[static_cast<std::size_t>(slot)] = {0, 0};
    intent_cls_[static_cast<std::size_t>(slot)] = RetentionClass::Default;
}

void PooledServingSlotOwner::releaseSlot(int slot)
{
    if (slot < 0 || slot >= slots_)
        return;
    // Cancellation path: drop exactly this slot's holder (the record stays
    // protected while co-holders remain) and close the seat.
    const auto [record_ns, record_prefix] = flow_record_[static_cast<std::size_t>(slot)];
    if (record_ns || record_prefix)
    {
        auto *rec = flow_->record(record_ns, record_prefix);
        if (rec != nullptr)
        {
            (void)flow_->dropHolder(record_ns, record_prefix);
            rec = flow_->record(record_ns, record_prefix);
            // A cold record with no content and no holders is a zombie: close
            // it so the same prefix re-admits fresh (never a duplicate
            // refusal on retired metadata).
            if (rec != nullptr && rec->holders == 0 && rec->head_extents.empty() &&
                rec->tail_extents.empty() && rec->pending_retire.empty() &&
                rec->stored_rows == 0 && !rec->ram)
                (void)flow_->removeRecord(record_ns, record_prefix);
        }
    }
    clearSeat(slot);
}
} // namespace llaminar2
