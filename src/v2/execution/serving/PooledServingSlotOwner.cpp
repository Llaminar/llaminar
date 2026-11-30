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

    // D1 canonical longest-compatible stem index (ONE flow authority over
    // RAM-backed records, disk-backed records and live seats). Exact token
    // bytes resolve ancestry (hashes only partition/accelerate); a request
    // with a LONGER changed suffix shares the common stem and prefills the
    // remaining rows fresh; a divergent request never aliases.
    std::size_t shared_rows = 0;
    auto *stem = flow_->findSharedStem(ns, prompt, shared_rows);
    const auto live = flow_->findLiveSharedStem(ns, prompt);
    if (live.has_value() && live->second > shared_rows)
        shared_rows = live->second;
    const std::size_t need = prompt.size() - 1; // Terminal prompt row stays outstanding.
    if (shared_rows > 0)
    {
        const std::size_t attach_rows = std::min(shared_rows, need);
        bool attached = false;
        std::string tier;
        std::uint64_t holder_ns = 0, holder_prefix = 0;
        // Prefer the LIVE source (freshest immutable frames), then the record.
        if (!attached && live.has_value() && attach_rows > 0 &&
            live->second >= attach_rows && live->first != slot)
        {
            auto *peer = bindingFor(live->first);
            if (peer && peer->position() >= static_cast<int>(attach_rows) &&
                binding->attachPrefix(*peer, static_cast<int>(attach_rows)))
            {
                auto peer_rec = flow_record_[static_cast<std::size_t>(live->first)];
                if (peer_rec.first == 0 && peer_rec.second == 0)
                    peer_rec = identities_[static_cast<std::size_t>(live->first)];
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
                if (flow_->restore(stem->namespace_id, stem->prefix_id,
                        *binding, &error, attach_rows))
                {
                    if (flow_->takeHolder(stem->namespace_id, stem->prefix_id))
                    {
                        holder_ns = stem->namespace_id;
                        holder_prefix = stem->prefix_id;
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
            flow_->registerLiveStem(ns, prefix, slot, prompt);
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
    // EXACT identity path (content-less record bookkeeping + the one-token
    // full hit, whose zero-row attachment needs no frames). Collision-proof:
    // a record without exact token ancestry refuses to serve this request.
    const auto *rec = flow_->record(ns, prefix);
    if (rec && rec->head_extents.empty() && rec->stored_rows == 0)
    {
        if (rec->live)
        {
            error = "pooled prefix is in active use by another slot "
                    "(concurrent identical prompt)";
            return false;
        }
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
    if (rec && !rec->head_extents.empty() &&
        (!rec->tail_extents.empty() || rec->stored_rows > 0))
    {
        // One-token full hit: authenticate without reserving a root. Token
        // ancestry MUST match (collision-resolved); otherwise refuse.
        if (need == 0)
        {
            if (rec->record_tokens.size() != 1 || rec->record_tokens[0] != prompt[0])
            {
                error = "pooled disk record token identity does not match the request";
                return false;
            }
        }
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
        flow_->registerLiveStem(ns, prefix, slot, prompt);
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
    (void)flow_->setRecordTokens(ns, prefix, prompt);
    flow_->registerLiveStem(ns, prefix, slot, prompt);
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
        if (!flow_->retainRam(record_ns, record_prefix,
                prompt_tokens_[static_cast<std::size_t>(slot)], *binding, prompt_rows))
        {
            // Fail closed: no write-through fallback. The seat and its
            // publication stay alive so the retirement can be retried after
            // pressure relief; nothing was discarded or partially stored.
            error = "pooled RAM custody could not be established (protected "
                    "victims or backing deficit; no disk fallback)";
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
