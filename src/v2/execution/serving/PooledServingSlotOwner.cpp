/**
 * @file PooledServingSlotOwner.cpp
 * @brief R52 serving-side pooled slot lifecycle owner implementation.
 */
#include "execution/serving/PooledServingSlotOwner.h"
#include "execution/prefix_cache/BlockHash.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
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
    std::size_t ram_capacity, PooledPrefixReuse reuse, PagedKVInstance *shifted,
    PooledKVPrefixFlow::Clock clock)
    : instance_(instance), shifted_(shifted), slots_(slots),
      page_tokens_(instance.table().tableGeometry().page_tokens), trust_domain_(trust_domain),
      reuse_(reuse)
{
    if (slots_ <= 0 || static_cast<std::size_t>(slots_) > instance_.forwardSeatCount())
        throw std::invalid_argument("Pooled serving requires its original instance's complete admitted seats");
    if (instance_.table().tableGeometry().role != PagedKVPageRole::Main ||
        (shifted_ && (static_cast<std::size_t>(slots_) > shifted_->forwardSeatCount() ||
                      shifted_->table().tableGeometry().role != PagedKVPageRole::Shifted ||
                      shifted_->table().tableGeometry().format != instance_.table().tableGeometry().format ||
                      shifted_->table().tableGeometry().page_tokens != page_tokens_ ||
                      reuse != PooledPrefixReuse::Disabled)))
        throw std::invalid_argument("Pooled serving roles require a main instance and, for MTP, a shifted "
                                    "instance of the same codec, page size and seats without prefix reuse");
    identities_.resize(static_cast<std::size_t>(slots_));
    prompt_tokens_.resize(static_cast<std::size_t>(slots_));
    peak_rows_.assign(static_cast<std::size_t>(slots_), 0);
    checkpoint_plans_.resize(static_cast<std::size_t>(slots_));
    flow_ = std::make_unique<PooledKVPrefixFlow>(instance_,
        metadata_capacity, retention_capacity, trust_domain_,
        ram_capacity, clock);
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
    if (reclaim.records) flow_->publishOccupancy();
    if (reclaim.satisfied)
        return true;
    error = "pooled KV pool is out of frames for this step: it needs " + std::to_string(needed) +
        " fresh frames and " + std::to_string(instance_.pool().unprotectedFrames()) +
        " are free after releasing " + std::to_string(reclaim.records) +
        " idle retained prefixes; the rest are held by running requests";
    return false;
}

namespace
{
/** @brief One frame identity within a single pool (index and incarnation). */
using FrameKey = std::pair<std::size_t, std::uint64_t>;

FrameKey frameKey(const PhysicalPagePool::FrameHandle &handle) noexcept
{
    return {handle.index, handle.generation};
}

/** @brief Distinct frames of one committed seat publication. */
std::vector<FrameKey> seatFrames(const PooledKVBlockForward &seat)
{
    std::vector<FrameKey> frames;
    const auto &snapshot = seat.publication().snapshot;
    if (!seat.publication().live() || !snapshot.valid())
        return frames;
    frames.reserve(snapshot.pageCount());
    for (std::size_t page = 0; page < snapshot.pageCount(); ++page)
        frames.push_back(frameKey(snapshot.pageAt(page)->frameIdentity()));
    std::sort(frames.begin(), frames.end());
    frames.erase(std::unique(frames.begin(), frames.end()), frames.end());
    return frames;
}
} // namespace

PooledServingSlotOwner::PlanState PooledServingSlotOwner::planState() const
{
    PlanState state;
    // How many running seats reference each frame: a frame is a seat's
    // release only when no other running seat still reads it.
    std::vector<std::vector<FrameKey>> frames(static_cast<std::size_t>(slots_));
    std::map<FrameKey, int> readers;
    for (int slot = 0; slot < slots_; ++slot)
    {
        const auto *seat = bindingFor(slot);
        if (seat == nullptr || peak_rows_[static_cast<std::size_t>(slot)] <= 0)
            continue;
        frames[static_cast<std::size_t>(slot)] = seatFrames(*seat);
        for (const auto &frame : frames[static_cast<std::size_t>(slot)])
            ++readers[frame];
    }
    for (int slot = 0; slot < slots_; ++slot)
    {
        const auto *seat = bindingFor(slot);
        const int peak = peak_rows_[static_cast<std::size_t>(slot)];
        if (seat == nullptr || peak <= 0)
            continue;
        PooledPlanEntry entry;
        entry.slot = slot;
        entry.growth = seat->growthFramesTo(peak);
        for (const auto &frame : frames[static_cast<std::size_t>(slot)])
            if (readers[frame] == 1)
                ++entry.release;
        state.entries.push_back(entry);
    }
    // Idle retained frames no running seat reads are available too: the
    // reclaim before each step gives them back on demand.
    std::vector<PhysicalPagePool::FrameHandle> idle;
    flow_->appendIdleBackingFrames(idle);
    std::vector<FrameKey> idle_keys;
    idle_keys.reserve(idle.size());
    for (const auto &handle : idle)
        if (!readers.count(frameKey(handle)))
            idle_keys.push_back(frameKey(handle));
    std::sort(idle_keys.begin(), idle_keys.end());
    idle_keys.erase(std::unique(idle_keys.begin(), idle_keys.end()), idle_keys.end());
    state.available = instance_.pool().unprotectedFrames() + idle_keys.size();
    return state;
}

PooledAdmission PooledServingSlotOwner::admissionVerdict(int peak_rows, std::string &reason) const
{
    reason.clear();
    if (peak_rows <= 0)
    {
        reason = "pooled admission requires a positive peak";
        return PooledAdmission::Refuse;
    }
    // Upper bound of the request's own growth: every block of its peak plus
    // one copied tail block after a prefix attach.
    const auto page = static_cast<std::size_t>(page_tokens_);
    const std::size_t growth = (static_cast<std::size_t>(peak_rows) + page - 1) / page + 1;
    const auto &geometry = instance_.pool().geometry();
    if (growth > geometry.frames)
    {
        reason = "the request can reach " + std::to_string(peak_rows) + " KV rows (" +
            std::to_string(growth) + " pages), more than the whole pool of " +
            std::to_string(geometry.frames) + " pages";
        return PooledAdmission::Refuse;
    }
    auto state = planState();
    state.entries.push_back({-1, growth, 0});
    const auto required = pooledPlanRequiredFrames(state.entries);
    if (required <= state.available)
        return PooledAdmission::Admit;
    reason = "the pool cannot finish every running request with this one added: it needs " +
        std::to_string(required) + " pages available and has " + std::to_string(state.available);
    return PooledAdmission::Wait;
}

void PooledServingSlotOwner::setPeakRows(int slot, int peak_rows)
{
    if (slot < 0 || slot >= slots_)
        throw std::out_of_range("pooled peak for a seat outside the admitted range");
    peak_rows_[static_cast<std::size_t>(slot)] = std::max(0, peak_rows);
}

std::vector<std::size_t> PooledServingSlotOwner::planStep(const std::vector<int> &slots,
    const std::vector<std::vector<int>> &rows) const
{
    std::vector<std::size_t> all(slots.size());
    for (std::size_t i = 0; i < all.size(); ++i)
        all[i] = i;
    if (slots.size() != rows.size())
        return all; // The forward refuses the malformed step itself.
    const auto state = planState();
    // The state after a candidate subset of the step runs: its fresh frames
    // leave the available pool, move from growth to held, and return when
    // that request finishes.
    struct Step
    {
        std::size_t index;
        int slot;
        std::size_t fresh;
    };
    std::vector<Step> steps;
    for (std::size_t i = 0; i < slots.size(); ++i)
    {
        const auto *seat = bindingFor(slots[i]);
        const auto fresh = seat && !rows[i].empty()
            ? seat->freshFramesFor(static_cast<int>(rows[i].size())) : 0;
        steps.push_back({i, slots[i], fresh});
    }
    const auto feasibleWith = [&](const std::vector<Step> &chosen) {
        auto entries = state.entries;
        std::size_t used = 0;
        for (const auto &step : chosen)
        {
            used += step.fresh;
            for (auto &entry : entries)
                if (entry.slot == step.slot)
                {
                    entry.growth -= std::min(entry.growth, step.fresh);
                    entry.release += step.fresh;
                }
        }
        return used <= state.available &&
            pooledPlanRequiredFrames(entries) <= state.available - used;
    };
    if (feasibleWith(steps))
        return all;
    // Plan order: the request with the least remaining growth finishes first.
    const auto growthOf = [&](int slot) {
        for (const auto &entry : state.entries)
            if (entry.slot == slot) return entry.growth;
        return std::size_t{0};
    };
    std::vector<Step> order = steps;
    std::stable_sort(order.begin(), order.end(),
        [&](const Step &a, const Step &b) { return growthOf(a.slot) < growthOf(b.slot); });
    std::vector<Step> chosen;
    for (const auto &step : order)
    {
        chosen.push_back(step);
        if (!feasibleWith(chosen))
            chosen.pop_back();
    }
    std::vector<std::size_t> allowed;
    for (const auto &step : chosen)
        allowed.push_back(step.index);
    std::sort(allowed.begin(), allowed.end());
    if (allowed.size() < steps.size())
        PerfStatsCollector::addCounter("prefix_kv", "pooled_plan_held_rows",
            static_cast<double>(steps.size() - allowed.size()), "pooled_prefix", "cpu");
    return allowed;
}

PooledKVBlockForward *PooledServingSlotOwner::shiftedBindingFor(int slot) const noexcept
{
    if (!shifted_ || slot < 0 || slot >= slots_) return nullptr;
    auto &seat = shifted_->forwardSeat(static_cast<std::size_t>(slot));
    return seat.requestId() ? &seat : nullptr;
}

PooledKVBlockForward *PooledServingSlotOwner::bindingFor(int slot) const noexcept
{
    if (slot < 0 || slot >= slots_) return nullptr;
    auto &seat = instance_.forwardSeat(static_cast<std::size_t>(slot));
    return seat.requestId() ? &seat : nullptr;
}

bool PooledServingSlotOwner::admitSlot(int slot, std::uint64_t request_id,
    std::string_view retention,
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
    const auto start = flow_->now();
    // D1 correction: retention intent resolves BEFORE any mutation — the
    // resolver gate applies to misses, disk hits AND ram stem hits.
    const auto resolution = flow_->resolveIntent(retention);
    if (!resolution.ok())
    {
        error = resolution.refusal;
        return false;
    }
    if (prompt.empty() || prompt.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    {
        error = "pooled slot admission requires a representable nonempty prompt";
        return false;
    }
    auto *binding = &instance_.forwardSeat(static_cast<std::size_t>(slot));
    auto *shifted = shifted_ ? &shifted_->forwardSeat(static_cast<std::size_t>(slot)) : nullptr;
    if (binding->requestId() || (shifted && shifted->requestId()))
    {
        error = "pooled slot is already live (release before re-admit)";
        return false;
    }
    binding->open(request_id);
    struct PendingSeat
    {
        PooledKVBlockForward *binding;
        CPUServingRecurrentStateBank *recurrent;
        int slot;
        // Neither half of a refused hybrid restore may outlive the refusal.
        ~PendingSeat()
        {
            if (!binding) return;
            binding->clear();
            if (recurrent) (void)recurrent->resetSeat(slot);
        }
    } pending{binding, recurrent_, slot};

    if (reuse_ == PooledPrefixReuse::Disabled)
    {
        // Prefix caching is off: every request starts fresh and retires
        // without retention. No record, holder or stem is ever created.
        identities_[static_cast<std::size_t>(slot)] = {0, 0};
        prompt_tokens_[static_cast<std::size_t>(slot)] = prompt;
        // Both page classes of the request open together; nothing below can fail.
        if (shifted) shifted->open(request_id);
        pending.binding = nullptr;
        if (observation)
            observation->source_tier = "-";
        return true;
    }

    if (observation)
        observation->lookup_enabled = true;

    // Typed identity policy: one trust partition; prefix = prompt content hash. Ancestry is proven by
    // exact token bytes, never by these hashes alone.
    constexpr std::uint64_t ns = 0;
    const auto prefix = contentHash(prompt.data(),
        prompt.size() * sizeof(int32_t));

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

    // Never overwrite a different prompt on a hash collision.
    rec = flow_->record(ns, prefix);
    if (rec && rec->record_tokens != prompt)
    {
        error = "pooled prefix identity conflicts with its recorded ancestry";
        return false;
    }

    // Rank each source by its own matched, committed extent. A live seat
    // deep into decode can share fewer tokens than a shorter idle record.
    // Only the exact prompt owns its first-decision logits. A longer
    // matching entry supplies KV, never the shorter prompt's decision.
    bool exact = rec && flow_->terminalEnabled() &&
        // A row dropped under pressure leaves a KV-only hit. A stored row is
        // read only together with the stored pages of an idle prompt.
        (rec->terminal || (!rec->live && !rec->ram && flow_->hasTerminal(*rec) &&
                              rec->stored_rows == static_cast<int>(prompt.size()))) &&
        flow_->reusableRows(*rec, prompt.size()) == prompt.size();
    const auto need = exact ? prompt.size() : prompt.size() - 1;
    std::size_t stored_rows = 0;
    auto *stem = flow_->findSharedStem(ns, prompt, stored_rows);
    if (exact)
    {
        stem = flow_->mutableRecord(ns, prefix);
        stored_rows = stem->ram ? stem->ram_rows : stem->stored_rows;
    }
    auto attach_rows = std::min(stored_rows, need);
    const PooledKVBlockForward *live = nullptr;
    RetentionEntryKey live_key{};
    for (const auto &entry : flow_->liveStems())
    {
        if (entry.namespace_id != ns || entry.slot == slot)
            continue;
        if (exact && entry.prefix_id != prefix) continue;
        const auto *peer = bindingFor(entry.slot);
        if (!peer || peer->position() <= 0) continue;
        const auto limit = std::min({entry.tokens.size(), need,
            static_cast<std::size_t>(peer->position())});
        std::size_t matched = 0;
        while (matched < limit && entry.tokens[matched] == prompt[matched]) ++matched;
        // A running hybrid peer is reusable only up to a boundary it saved.
        const auto *peer_record = flow_->record(entry.namespace_id, entry.prefix_id);
        matched = peer_record ? flow_->reusableRows(*peer_record, matched) : 0;
        if (matched > 0 && (matched > attach_rows || (!live && matched == attach_rows)))
        {
            live = peer;
            live_key = {entry.namespace_id, entry.prefix_id};
            attach_rows = matched;
        }
    }

    if (exact && (attach_rows != need || !observation))
    {
        error = "pooled terminal checkpoint lacks a complete prompt or decision destination";
        return false;
    }
    // A reclaim can compact the record array or take the source itself as its
    // victim, so a retained source is pinned while frames are found for it.
    struct SourcePin
    {
        PooledKVPrefixFlow &flow;
        const RetentionEntryKey key;
        const bool held;
        SourcePin(PooledKVPrefixFlow &owner, RetentionEntryKey source)
            : flow(owner), key(source), held(owner.takeHolder(source.namespace_id, source.entry_id)) {}
        ~SourcePin() { if (held) (void)flow.dropHolder(key.namespace_id, key.entry_id); }
        SourcePin(const SourcePin &) = delete;
        SourcePin &operator=(const SourcePin &) = delete;
    };
    // A RAM hit shares whole pages and copies a clipped last one into a private
    // frame; a disk hit needs a frame for every page. Idle prompts give those
    // up. When running requests hold the rest, the hit ends earlier and the
    // remaining tokens are computed: a full pool never fails a request.
    const auto page = static_cast<std::size_t>(page_tokens_);
    const bool resident = attach_rows > 0 && (live || stem->ram);
    if (attach_rows > 0 && (!resident || attach_rows % page))
    {
        const auto source = live ? live_key : stem->owner_key;
        const SourcePin pin(*flow_, source);
        const auto frames = resident ? 1 : (attach_rows + page - 1) / page;
        if (!flow_->reclaimIdleFrames(frames).satisfied)
        {
            const auto fits = resident ? attach_rows / page * page
                                       : std::min(attach_rows, instance_.pool().unprotectedFrames() * page);
            attach_rows = flow_->reusableRows(*flow_->record(source.namespace_id, source.entry_id), fits);
            exact = false;
        }
        if (!live) stem = flow_->mutableRecord(source.namespace_id, source.entry_id);
        rec = flow_->record(ns, prefix);
    }
    // Recurrent state is the second half of a hybrid hit: both halves come
    // from one record at one boundary, or the seat stays closed.
    std::vector<PooledRecurrentCheckpoint> inherited;
    const auto restore_recurrent = [&](RetentionEntryKey source) {
        if (!recurrent_) return true;
        const auto boundary = static_cast<int>(attach_rows);
        if (!flow_->restoreCheckpoint(source, boundary, slot, &error)) return false;
        const PooledCheckpointPolicy policy{page_tokens_, flow_->terminalEnabled()};
        for (const auto &checkpoint : flow_->record(source.namespace_id, source.entry_id)->checkpoints)
            if (checkpoint.image && (checkpoint.tokens == boundary ||
                    (checkpoint.tokens < boundary && policy.sparseFrontier(checkpoint.tokens))))
                inherited.push_back(checkpoint);
        return true;
    };
    bool hit = false;
    bool disk = false;
    if (attach_rows > 0 && (live || stem->ram))
    {
        const auto rows = static_cast<int>(attach_rows);
        hit = live ? binding->attachPrefix(*live, rows) : binding->attachPrefix(*stem->ram, rows);
        if (!hit)
        {
            error = "pooled prefix could not attach its matching rows";
            return false;
        }
        const auto source = live ? live_key : stem->owner_key;
        if (!restore_recurrent(source)) return false;
        flow_->recordUse(source, start, *resolution.intent);
    }
    else if (attach_rows > 0 ||
        (!recurrent_ && need == 0 && rec && !rec->head_extents.empty() && !rec->ram))
    {
        // A one-token hit authenticates zero rows.
        const auto source = need ? stem->owner_key : RetentionEntryKey{ns, prefix};
        bool restored = false;
        {
            const SourcePin pin(*flow_, source);
            restored = flow_->restore(source.namespace_id, source.entry_id, *binding, &error, attach_rows,
                           nullptr, start, *resolution.intent) &&
                restore_recurrent(source);
        }
        if (!restored)
        {
            // This request needed the stored copy and reports why it is
            // unusable. It can never become valid again, so it must not fail
            // the next request for the same prompt too.
            LOG_WARN("[PooledServingSlotOwner] Dropped an unreadable cached prompt from disk: " << error);
            PerfStatsCollector::addCounter("prefix_kv", "pooled_damaged_discards", 1.0, "pooled_prefix", "cpu");
            (void)flow_->discardStored(source);
            return false;
        }
        hit = disk = true;
    }
    else if (!recurrent_ && need == 0 && rec && rec->ram)
    {
        flow_->recordUse(rec->owner_key, start, *resolution.intent);
        hit = true;
    }
    // Without a usable source every holder of an identical prompt computes its
    // own rows in its own seat. The record only counts its holders.

    if (exact)
    {
        const auto *attached = flow_->record(ns, prefix);
        if (!attached || flow_->terminalRow(*attached).empty())
        {
            error = "pooled full hit has no published terminal logits";
            return false;
        }
        observation->terminal_logits = flow_->terminalRow(*attached);
    }
    // Attach first: the snapshot owns references to the shared frames.
    // Admission may now evict the idle source even at capacity one. Only
    // identical prompts share a record; each branch owns its own suffix.
    if (!flow_->record(ns, prefix))
    {
        if (!flow_->admit(ns, prefix, retention, start))
        {
            error = "pooled retention admission refused (unsupported value, duplicate or full metadata)";
            return false;
        }
        (void)flow_->setRecordTokens(ns, prefix, prompt);
    }
    if (!flow_->takeHolder(ns, prefix))
    {
        error = "pooled prefix could not be marked live";
        return false;
    }
    if (recurrent_ && flow_->recurrent()->capacity())
    {
        // The new branch shares its source's images. After a disk hit the
        // seat itself holds the restored state, so save it for the next hit.
        const RetentionEntryKey own{ns, prefix};
        if (flow_->record(ns, prefix)->checkpoints.empty())
            (void)flow_->adoptCheckpoints(own, std::move(inherited));
        if (attach_rows > 0)
            (void)flow_->captureCheckpoint(own, static_cast<int>(attach_rows), slot);
        checkpoint_plans_[static_cast<std::size_t>(slot)] =
            PooledCheckpointPolicy{page_tokens_, flow_->terminalEnabled()}
                .boundaries(static_cast<int>(prompt.size()), static_cast<int>(attach_rows));
    }
    identities_[static_cast<std::size_t>(slot)] = {ns, prefix};
    prompt_tokens_[static_cast<std::size_t>(slot)] = prompt;
    flow_->registerLiveStem(ns, prefix, slot, prompt);
    pending.binding = nullptr;
    restored_tokens = static_cast<int>(attach_rows);
    if (hit)
        PerfStatsCollector::addCounter("prefix_kv", disk ? "pooled_hits_disk" : "pooled_hits_ram",
            1.0, "pooled_prefix", "cpu");
    if (observation)
    {
        observation->hit = hit;
        observation->recurrent_restored = hit && recurrent_;
        observation->restored_rows = restored_tokens;
        observation->matched_blocks = static_cast<int>((attach_rows + page_tokens_ - 1) / page_tokens_);
        observation->source_tier = hit ? (disk ? "disk" : "ram") : "-";
    }
    flow_->publishOccupancy(); // Admission may have evicted or restored a prefix.
    return true;
}

void PooledServingSlotOwner::bindRecurrent(CPUServingRecurrentStateBank &seats, std::size_t images,
    DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> authority)
{
    if (reuse_ != PooledPrefixReuse::Enabled || shifted_ || seats.seats() < slots_)
        throw std::invalid_argument("Recurrent prefix reuse requires every serving seat and no MTP history");
    flow_->bindRecurrent(seats, images, device, std::move(authority));
    recurrent_ = &seats;
}

std::size_t PooledServingSlotOwner::prefillChunk(int slot, std::size_t consumed, std::size_t chunk) const noexcept
{
    if (slot >= 0 && slot < slots_)
        for (const int boundary : checkpoint_plans_[static_cast<std::size_t>(slot)])
            if (static_cast<std::size_t>(boundary) > consumed)
                return std::min(chunk, static_cast<std::size_t>(boundary) - consumed);
    return chunk;
}

void PooledServingSlotOwner::captureBoundary(int slot)
{
    if (!recurrent_ || slot < 0 || slot >= slots_) return;
    const auto &plan = checkpoint_plans_[static_cast<std::size_t>(slot)];
    const auto *seat = bindingFor(slot);
    if (!seat || !std::binary_search(plan.begin(), plan.end(), seat->position())) return;
    const auto [ns, prefix] = identities_[static_cast<std::size_t>(slot)];
    (void)flow_->captureCheckpoint({ns, prefix}, seat->position(), slot);
}

bool PooledServingSlotOwner::publishTerminal(int slot, std::span<const float> logits)
{
    if (!flow_->terminalEnabled()) return true;
    const auto *seat = bindingFor(slot);
    if (!seat || seat->position() != static_cast<int>(prompt_tokens_[slot].size())) return false;
    const auto [ns, prefix] = identities_[slot];
    // A prompt whose boundary state was dropped is computed again under the
    // same record. Its immutable terminal row may already exist.
    if (const auto *record = flow_->record(ns, prefix); record && record->terminal)
        return true;
    return flow_->publishTerminal({ns, prefix}, logits);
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
    // Only the PROMPT boundary is retained: retainRam() shares its complete
    // pages and copies a clipped one, so generated rows stay private.
    const int prompt_rows = static_cast<int>(prompt_tokens_[static_cast<std::size_t>(slot)].size());
    if (prompt_rows <= 0 || prompt_rows > rows)
    {
        error = "pooled demotion has no valid prompt boundary (" +
                std::to_string(prompt_rows) + " of " + std::to_string(rows) + " rows)";
        return false;
    }
    if (reuse_ == PooledPrefixReuse::Enabled)
    {
        // A clipped last page needs one frame of its own; an older idle
        // prompt gives it up before this one is lost.
        if (prompt_rows % page_tokens_) (void)flow_->reclaimIdleFrames(1);
        if (!flow_->retainRam(ns, prefix,
                prompt_tokens_[static_cast<std::size_t>(slot)], *binding, prompt_rows))
        {
            // The request itself is complete and correct. Retention is
            // optional: under pressure the prompt is simply not cached.
            PerfStatsCollector::addCounter("prefix_kv", "pooled_retain_skips", 1.0, "pooled_prefix", "cpu");
            releaseSlot(slot);
            return true;
        }
        (void)flow_->dropHolder(ns, prefix);
    }
    clearSeat(slot);
    flow_->publishOccupancy();
    return true;
}

void PooledServingSlotOwner::clearSeat(int slot) noexcept
{
    const auto [live_ns, live_prefix] = identities_[static_cast<std::size_t>(slot)];
    if (live_ns || live_prefix)
        flow_->unregisterLiveStem(live_ns, live_prefix, slot);
    instance_.forwardSeat(static_cast<std::size_t>(slot)).clear();
    if (shifted_) shifted_->forwardSeat(static_cast<std::size_t>(slot)).clear();
    identities_[static_cast<std::size_t>(slot)] = {0, 0};
    prompt_tokens_[static_cast<std::size_t>(slot)].clear();
    peak_rows_[static_cast<std::size_t>(slot)] = 0;
    checkpoint_plans_[static_cast<std::size_t>(slot)].clear();
}

void PooledServingSlotOwner::releaseSlot(int slot)
{
    if (slot < 0 || slot >= slots_)
        return;
    // Cancellation path: drop exactly this slot's holder (the record stays
    // protected while co-holders remain) and close the seat.
    const auto [record_ns, record_prefix] = identities_[static_cast<std::size_t>(slot)];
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
    flow_->publishOccupancy();
}
} // namespace llaminar2
