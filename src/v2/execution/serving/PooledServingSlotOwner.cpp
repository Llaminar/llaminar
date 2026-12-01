/**
 * @file PooledServingSlotOwner.cpp
 * @brief R52 serving-side pooled slot lifecycle owner implementation.
 */
#include "execution/serving/PooledServingSlotOwner.h"
#include "execution/prefix_cache/BlockHash.h"
#include "utils/PerfStatsCollector.h"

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
    int slots, std::uint64_t trust_domain,
    std::size_t metadata_capacity, std::size_t retention_capacity,
    std::size_t ram_capacity, PooledPrefixReuse reuse)
    : instance_(instance), slots_(slots),
      page_tokens_(instance.table().tableGeometry().page_tokens), trust_domain_(trust_domain),
      reuse_(reuse)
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
        metadata_capacity, retention_capacity, trust_domain_,
        ram_capacity);
}

bool PooledServingSlotOwner::reclaimForStep(const std::vector<int> &slots,
    const std::vector<std::vector<int>> &rows, std::string &error)
{
    if (slots.size() != rows.size())
    {
        error = "pooled step has a different number of seats and row lists";
        return false;
    }
    std::size_t needed = 0;
    for (std::size_t i = 0; i < slots.size(); ++i)
    {
        const auto *seat = bindingFor(slots[i]);
        // A missing seat or an empty row list is refused by the forward
        // itself; it has no frame demand to reclaim for.
        if (seat == nullptr || rows[i].empty())
            continue;
        needed += seat->freshFramesFor(static_cast<int>(rows[i].size()));
    }
    const auto reclaim = flow_->reclaimIdleFrames(needed);
    if (reclaim.satisfied)
        return true;
    error = "pooled KV pool is out of frames for this step: it needs " + std::to_string(needed) +
        " fresh frames and " + std::to_string(instance_.pool().unprotectedFrames()) +
        " are free after releasing " + std::to_string(reclaim.records) +
        " idle retained prefixes; the rest are held by running requests";
    return false;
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
    // resolver gate applies to misses, disk hits AND ram stem hits.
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

    if (reuse_ == PooledPrefixReuse::Disabled)
    {
        // Prefix caching is off: every request starts fresh and retires
        // without retention. No record, holder or stem is ever created.
        identities_[static_cast<std::size_t>(slot)] = {0, 0};
        prompt_tokens_[static_cast<std::size_t>(slot)] = prompt;
        flow_record_[static_cast<std::size_t>(slot)] = {0, 0};
        intent_cls_[static_cast<std::size_t>(slot)] = intent_cls;
        pending.binding = nullptr;
        if (observation)
            observation->source_tier = "-";
        return true;
    }

    // Typed identity policy: namespace = the resolver's key namespace (single
    // authority); prefix = prompt content hash. STEAM/ANCESTRY is proven by
    // exact token bytes, never by these hashes alone.
    const std::uint64_t ns = resolution.namespace_id.value_or(0);
    const auto prefix = contentHash(prompt.data(),
        prompt.size() * sizeof(int32_t));
    const auto prefix_rows = prompt.size() - 1; // Terminal prompt row stays outstanding.

    // Content-less record bookkeeping (LIVE refusal / pending quarantine)
    // runs BEFORE the canonical stem path: a record that owns an unhealed
    // quarantine is refused precisely and never served or removed silently.
    const auto *rec = flow_->record(ns, prefix);
    if (rec && rec->head_extents.empty() && rec->tail_extents.empty() &&
        rec->stored_rows == 0 && rec->ram == nullptr)
    {
        if (rec->live)
        {
            // A LIVE seed has no resident record content yet (its rows live
            // in the seat root); the LIVE-stem path below may still share it.
            // Refusal happens only after that path fails to attach.
            rec = nullptr; // Defer the live refusal post-stem.
        }
        else if (!rec->pending_retire.empty())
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
        if (rec != nullptr && !rec->live && rec->pending_retire.empty() &&
            rec->head_extents.empty() && rec->tail_extents.empty() &&
            rec->stored_rows == 0 && rec->ram == nullptr)
        {
            (void)flow_->removeRecord(ns, prefix);
            rec = nullptr;
        }
    }

    // D1 canonical longest-compatible stem index (ONE flow authority over
    // RAM-backed records, disk-backed records and live seats; exact cache-key
    // bytes AND exact token bytes resolve ancestry — hashes only
    // partition/accelerate). A request with a LONGER changed suffix shares
    // the common stem and prefills the remaining rows fresh; a divergent
    // request never aliases. Live candidates are capped by the seat's
    // COMMITTED position, so an unavailable longer stem never masks a
    // compatible shorter one.
    std::size_t shared_rows = 0;
    auto *stem = flow_->findSharedStem(ns, key, prompt, shared_rows);
    int live_slot = -1;
    std::size_t live_rows = 0;
    for (const auto &entry : flow_->liveStems())
    {
        if (entry.namespace_id != ns || entry.cache_key != key)
            continue;
        auto *peer = bindingFor(entry.slot);
        if (peer == nullptr || peer->position() <= 0) continue;
        const auto n = std::min(entry.tokens.size(), prompt.size());
        std::size_t k = 0;
        while (k < n && entry.tokens[k] == prompt[k]) ++k;
        k = std::min(k, static_cast<std::size_t>(peer->position()));
        if (k > live_rows)
        {
            live_rows = k;
            live_slot = entry.slot;
        }
    }
    if (live_rows > shared_rows)
        shared_rows = live_rows;
    const std::size_t need = prompt.size() - 1; // Terminal prompt row stays outstanding.
    if (shared_rows > 0)
    {
        const std::size_t attach_rows = std::min(shared_rows, need);
        bool attached = false;
        std::string tier;
        std::uint64_t holder_ns = 0, holder_prefix = 0;
        // Prefer the LIVE source (freshest immutable frames), then the record.
        if (!attached && live_slot >= 0 && attach_rows > 0 && live_slot != slot)
        {
            auto *peer = bindingFor(live_slot);
            if (peer && peer->position() >= static_cast<int>(attach_rows) &&
                binding->attachPrefix(*peer, static_cast<int>(attach_rows)))
            {
                auto peer_rec = flow_record_[static_cast<std::size_t>(live_slot)];
                if (peer_rec.first == 0 && peer_rec.second == 0)
                    peer_rec = identities_[static_cast<std::size_t>(live_slot)];
                if ((peer_rec.first || peer_rec.second) &&
                    flow_->takeHolder(peer_rec.first, peer_rec.second))
                {
                    holder_ns = peer_rec.first;
                    holder_prefix = peer_rec.second;
                    attached = true;
                    tier = "ram";
                }
            }
        }
        if (!attached && stem != nullptr && attach_rows > 0)
        {
            if (stem->ram != nullptr)
            {
                if (binding->attachPrefix(*stem->ram,
                        static_cast<int>(attach_rows)))
                {
                    if (flow_->takeHolder(stem->namespace_id, stem->prefix_id))
                    {
                        holder_ns = stem->namespace_id;
                        holder_prefix = stem->prefix_id;
                        attached = true;
                        tier = "ram";
                    }
                }
            }
            else if (!stem->head_extents.empty() &&
                (stem->stored_rows > 0 || !stem->tail_extents.empty()))
            {
                // A disk restore materializes the attached pages: idle
                // retained prefixes yield their frames first, as for a step.
                // Releasing a record can relocate the record array, so the
                // stem is addressed by identity from here on.
                const auto stem_ns = stem->namespace_id;
                const auto stem_prefix = stem->prefix_id;
                stem = nullptr;
                (void)flow_->reclaimIdleFrames(
                    (attach_rows + static_cast<std::size_t>(page_tokens_) - 1) /
                    static_cast<std::size_t>(page_tokens_));
                if (flow_->restore(stem_ns, stem_prefix,
                        *binding, &error, attach_rows))
                {
                    if (flow_->takeHolder(stem_ns, stem_prefix))
                    {
                        holder_ns = stem_ns;
                        holder_prefix = stem_prefix;
                        attached = true;
                        tier = "disk";
                    }
                }
            }
        }
        if (attached)
        {
            pending.binding = nullptr;
            restored_tokens = static_cast<int>(attach_rows);
            identities_[static_cast<std::size_t>(slot)] = {ns, prefix};
            prompt_tokens_[static_cast<std::size_t>(slot)] = prompt;
            retention_[static_cast<std::size_t>(slot)] = retention;
            key_[static_cast<std::size_t>(slot)] = key;
            flow_record_[static_cast<std::size_t>(slot)] = {holder_ns, holder_prefix};
            intent_cls_[static_cast<std::size_t>(slot)] = intent_cls;
            flow_->registerLiveStem(ns, prefix, slot, key, prompt);
            PerfStatsCollector::addCounter("prefix_kv",
                tier == "ram" ? "pooled_hits_ram" : "pooled_hits_disk",
                1.0, "pooled_prefix", "cpu");
            if (observation)
            {
                observation->hit = true;
                observation->restored_rows = restored_tokens;
                observation->matched_blocks =
                    (restored_tokens + page_tokens_ - 1) / page_tokens_;
                observation->source_tier = tier;
            }
            return true;
        }
    }
    // A LIVE record whose rows could not be shared (cold seed, no stem
    // match) refuses precisely: never alias or remove a live peer's record.
    rec = flow_->record(ns, prefix);
    if (rec != nullptr && rec->live && rec->head_extents.empty() &&
        rec->tail_extents.empty() && rec->stored_rows == 0 &&
        rec->ram == nullptr)
    {
        error = "pooled prefix is in active use by another slot "
                "(concurrent identical prompt)";
        return false;
    }
    // One-token exact disk hit, checked only AFTER the canonical stem path
    // (a multi-token record is never served through the hash-only branch).
    if (rec && !rec->head_extents.empty() &&
        (!rec->tail_extents.empty() || rec->stored_rows > 0) && need == 0)
    {
        if (!std::equal(prompt.begin(), prompt.end(), rec->record_tokens.begin(),
                rec->record_tokens.end()))
        {
            error = "pooled disk record token identity does not match the request";
            return false;
        }
        (void)flow_->reclaimIdleFrames(
            (static_cast<std::size_t>(rec->stored_rows) + page_tokens_ - 1) /
            static_cast<std::size_t>(page_tokens_));
        if (!flow_->restore(ns, prefix, *binding, &error, 0))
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
        flow_->registerLiveStem(ns, prefix, slot, key, prompt);
        pending.binding = nullptr;
        if (observation)
        {
            observation->hit = true;
            observation->restored_rows = restored_tokens;
            observation->matched_blocks = 0;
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
                "duplicate or full metadata)";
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
    (void)flow_->setRecordTokens(ns, prefix, prompt, key);
    flow_->registerLiveStem(ns, prefix, slot, key, prompt);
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
    // D1 custody: ONLY the RECORD OWNER (identity equals the record) may
    // transfer content — it is the sole holder of the complete prompt
    // boundary; shared-stem holders carry a prefix and never decide storage.
    // Every class retains the immutable backing AT the owner retirement
    // (24h is a minimum lifetime, NOT a mandatory write-through): disk bytes
    // move only when the backing frame deficit truly overflows (pressure
    // eviction). A backing that cannot be retained refuses PRECISELY and
    // preserves the seat + record — there is NO automatic disk fallback.
    const bool owner_record = (ns == record_ns && prefix == record_prefix);
    auto *rec = (record_ns || record_prefix) ? flow_->record(record_ns, record_prefix) : nullptr;
    if (rec != nullptr)
    {
        if (!owner_record)
        {
            // Stem holder: content custody stays with the owner. Its holder
            // is dropped exactly once here.
            (void)flow_->dropHolder(record_ns, record_prefix);
            clearSeat(slot);
            return true;
        }
        // TRANSACTIONAL transfer: retain the backing FIRST while this
        // request still holds the record, so a refusal leaves the holder
        // intact (the session's reset then calls releaseSlot exactly once —
        // never a double release that could strip a peer's protection).
        if (!flow_->retainRam(record_ns, record_prefix,
                prompt_tokens_[static_cast<std::size_t>(slot)], *binding, prompt_rows))
        {
            error = "pooled RAM custody could not be established (protected "
                    "victims or backing deficit; no disk fallback; holder "
                    "not released)";
            return false;
        }
        (void)flow_->dropHolder(record_ns, record_prefix);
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
    const auto [live_ns, live_prefix] = identities_[static_cast<std::size_t>(slot)];
    if (live_ns || live_prefix)
        flow_->unregisterLiveStem(live_ns, live_prefix, slot);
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
