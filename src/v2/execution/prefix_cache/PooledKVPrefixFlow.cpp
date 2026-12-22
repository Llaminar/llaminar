/**
 * @file PooledKVPrefixFlow.cpp
 * @brief One typed prefix flow over a composed instance.
 */
#include "execution/prefix_cache/PooledKVPrefixFlow.h"
#include "kernels/cpu/attention/PagedKVSection.h"
#include "memory/CPUStorageRoot.h"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include "execution/prefix_cache/BlockHash.h"
#include "execution/prefix_cache/PooledPrefixManifest.h"
#include "utils/Logger.h"

#include <set>
#include <tuple>
#include "utils/PerfStatsCollector.h"

namespace llaminar2
{
// The anonymous-namespace helpers are declared first (the same translation
// unit's anonymous namespace is reopened here, so the later definitions are
// the SAME functions): the public members may be defined before them.
namespace
{
/** @brief Admitted disk bytes of one record's published extents. */
std::size_t total_stored_bytes(const PooledPrefixRecord &record)
{
    std::size_t bytes = 0;
    for (const auto &extent : record.head_extents) bytes += extent.bytes;
    for (const auto &extent : record.tail_extents) bytes += extent.bytes;
    return bytes;
}
void retryPendingRetire(PooledPrefixRecord &rec, PagedKVArchiveStore &store);
bool discardLowestVictim(PooledKVPrefixFlow &flow, RetentionOwner &owner,
    PagedKVArchiveStore &store, std::uint64_t now, std::size_t needed_bytes,
    std::uint64_t skip_ns, std::uint64_t skip_prefix, std::size_t needed_slots = 1);
void rollbackPublishedExtents(PooledKVPrefixFlow &flow,
    PagedKVArchiveStore &store, std::uint64_t ns, std::uint64_t prefix,
    const std::vector<PagedKVArchiveExtentKey> &published);
void retireReplacedExtents(PooledKVPrefixFlow &flow, PooledPrefixRecord &rec,
    PagedKVArchiveStore &store, const std::vector<PagedKVArchiveExtentKey> &heads,
    const std::vector<PagedKVArchiveExtentKey> &tails);
} // namespace

std::uint64_t PooledKVPrefixFlow::wallSeconds() noexcept
{
    using namespace std::chrono;
    return static_cast<std::uint64_t>(duration_cast<seconds>(system_clock::now().time_since_epoch()).count());
}

void PooledKVPrefixFlow::recordUse(RetentionEntryKey source, std::uint64_t start_seconds,
    RetentionIntent requested)
{
    if (!owner_.refresh(source, start_seconds, requested))
        throw std::logic_error("Attached prefix has no retention owner");
    PerfStatsCollector::addCounter("prefix_kv", "pooled_refreshes", 1.0,
        "pooled_prefix", "cpu");
}

PooledKVPrefixFlow::PooledKVPrefixFlow(PagedKVInstance &instance,
    std::size_t metadata_capacity, std::size_t retention_capacity,
    std::uint64_t trust_domain, std::size_t ram_capacity, Clock clock)
    : instance_(instance), owner_(retention_capacity), clock_(clock), trust_domain_(trust_domain),
      ram_capacity_(ram_capacity ? ram_capacity : retention_capacity),
      records_(metadata_capacity)
{
    // A disk route is OPTIONAL: disk-off serving keeps every retained prefix
    // as RAM-resident immutable backing, and pressure releases the
    // lowest-ranked idle backing instead of moving it to a store. Every
    // archive/extent operation refuses precisely when no store exists.
    if (!clock_) throw std::invalid_argument("Prefix retention requires a clock");
    if (metadata_capacity == 0)
        throw std::invalid_argument("prefix flow requires a positive metadata membership");
    // Every layer of an attention-only pool is an attention layer in pool
    // order; a recurrent participant states its own map when its sections
    // are stored.
    std::vector<int> attention(instance_.pool().geometry().layers);
    for (std::size_t layer = 0; layer < attention.size(); ++layer)
        attention[layer] = static_cast<int>(layer);
    layer_map_identity_ = pagedKVLayerMapIdentity(attention, {});
    if (trust_domain == 0)
        throw std::invalid_argument("prefix flow requires a nonzero authenticated route trust domain");
}

PooledKVPrefixFlow::PooledKVPrefixFlow(PagedKVInstance &instance,
    std::size_t metadata_capacity, std::size_t retention_capacity,
    std::uint64_t trust_domain)
    : PooledKVPrefixFlow(instance, metadata_capacity, retention_capacity,
          trust_domain, retention_capacity)
{}

PooledKVPrefixFlow::~PooledKVPrefixFlow()
{
    if (ram_telemetry_) ram_telemetry_->publishUsage(0, 0);
    if (disk_telemetry_) disk_telemetry_->publishUsage(0, 0);
}

void PooledKVPrefixFlow::bindTelemetry(std::shared_ptr<PrefixCacheTierTelemetry> ram,
    std::shared_ptr<PrefixCacheTierTelemetry> disk)
{
    if (count_ || ram_telemetry_ || disk_telemetry_)
        throw std::logic_error("Pooled prefix telemetry binds once, before the first admission");
    ram_telemetry_ = std::move(ram);
    disk_telemetry_ = std::move(disk);
    publishOccupancy();
}

void PooledKVPrefixFlow::observeRam(PrefixTierEvent event, std::size_t bytes) const
{
    if (ram_telemetry_) ram_telemetry_->record(event, bytes);
}

void PooledKVPrefixFlow::observeDisk(PrefixTierEvent event, std::size_t bytes) const
{
    if (disk_telemetry_) disk_telemetry_->record(event, bytes);
}

std::size_t PooledKVPrefixFlow::residentBytes(const PooledPrefixRecord &record) const
{
    const auto &geometry = instance_.pool().geometry();
    std::size_t bytes = record.ram ? record.ram->framePages() * geometry.layerBytes() * geometry.layers : 0;
    if (record.terminal) bytes += vocab_ * sizeof(float);
    for (const auto &checkpoint : record.checkpoints)
        if (checkpoint.image) bytes += recurrent_->seats().seatFloats() * sizeof(float);
    return bytes;
}

void PooledKVPrefixFlow::publishOccupancy()
{
    if (ram_telemetry_)
    {
        const auto &geometry = instance_.pool().geometry();
        std::vector<std::pair<std::size_t, std::uint64_t>> frames;
        std::size_t entries = 0, rows = 0;
        for (std::size_t i = 0; i < count_; ++i)
        {
            rows += records_[i].terminal != nullptr;
            const auto &ram = records_[i].ram;
            if (!ram) continue;
            ++entries;
            for (std::size_t page = 0; page < ram->snapshot().pageCount(); ++page)
            {
                const auto frame = ram->snapshot().pageAt(page)->frameIdentity();
                frames.emplace_back(frame.index, frame.generation);
            }
        }
        std::sort(frames.begin(), frames.end());
        const auto distinct = static_cast<std::size_t>(
            std::unique(frames.begin(), frames.end()) - frames.begin());
        const auto images = recurrent_ ? recurrent_->capacity() - recurrent_->available() : 0;
        ram_telemetry_->publishUsage(distinct * geometry.layerBytes() * geometry.layers +
            rows * vocab_ * sizeof(float) +
            (images ? images * recurrent_->seats().seatFloats() * sizeof(float) : 0), entries);
    }
    if (disk_telemetry_ && instance_.diskStore())
    {
        std::size_t entries = 0;
        for (std::size_t i = 0; i < count_; ++i) entries += !records_[i].head_extents.empty();
        disk_telemetry_->publishUsage(instance_.diskStore()->quota().bytesAdmitted(), entries);
    }
}

void PooledKVPrefixFlow::bindTerminalRows(int vocab, std::size_t rows, DeviceId device,
    std::shared_ptr<PhysicalMemoryAuthority> authority)
{
    if (count_ || vocab_ || vocab <= 0 || !rows || rows > SIZE_MAX / static_cast<std::size_t>(vocab))
        throw std::invalid_argument("Pooled terminal rows require a fresh flow, positive rows and vocabulary");
    terminal_rows_ = CPUStorageRoot<float>(rows * static_cast<std::size_t>(vocab),
        PhysicalMemoryOwner::PrefixHostTier, device).allocate(std::move(authority));
    vocab_ = static_cast<std::size_t>(vocab);
    free_terminal_rows_.reserve(rows);
    for (std::size_t row = rows; row-- > 0;) free_terminal_rows_.push_back(row);
}

std::shared_ptr<const std::size_t> PooledKVPrefixFlow::takeTerminalRow()
{
    if (free_terminal_rows_.empty())
        for (const auto &key : owner_.selectVictims(now(), count_))
            if (auto *rec = findRecord(key.namespace_id, key.entry_id); rec && !rec->holders && rec->terminal)
            {
                rec->terminal.reset();
                PerfStatsCollector::addCounter("prefix_kv", "pooled_terminal_drops", 1.0, "pooled_prefix", "cpu");
                break;
            }
    if (free_terminal_rows_.empty()) return {};
    auto owned = std::make_unique<const std::size_t>(free_terminal_rows_.back());
    free_terminal_rows_.pop_back(); // The deleter owns the cell from here; the list is reserved.
    return {owned.release(), [this](const std::size_t *row) {
        free_terminal_rows_.push_back(*row);
        delete row;
    }};
}

std::size_t PooledKVPrefixFlow::adoptStored(std::uint64_t producer)
{
    if (count_ || producer_) throw std::logic_error("Stored prefixes are adopted once, before the first admission");
    producer_ = producer;
    auto *store = instance_.diskStore();
    if (!store) return 0;
    const auto identity = [](const PagedKVArchiveExtentKey &e) {
        return std::tuple(e.namespace_id, e.generation, e.digest, e.bytes, e.layer, e.part, e.kind, e.role);
    };
    const auto extents = store->extents();
    std::set<decltype(identity(extents.front()))> present, owned;
    for (const auto &extent : extents) present.insert(identity(extent));
    struct Candidate
    {
        PagedKVArchiveExtentKey key;
        PooledPrefixManifest manifest;
    };
    std::vector<Candidate> candidates;
    const auto attention = instance_.pool().geometry().layers;
    const auto recurrent = recurrent_ ? static_cast<std::size_t>(recurrent_->seats().gdnLayers()) : 0;
    for (const auto &key : extents)
    {
        if (!producer || key.kind != PagedKVSectionKind::RecordManifest) continue;
        const auto section = store->getSection(key);
        auto manifest = section ? PooledPrefixManifest::parse(*section) : std::nullopt;
        if (!manifest || manifest->producer != producer || manifest->layer_map_identity != layer_map_identity_ ||
            section->header().trust_domain != trust_domain_ || section->header().ancestry_id != key.generation ||
            hashPrefixBytes(manifest->tokens.data(), manifest->tokens.size() * sizeof(std::int32_t)) != key.generation)
            continue;
        std::size_t pages = 0, states = 0, rows = 0;
        const bool complete = std::all_of(manifest->extents.begin(), manifest->extents.end(), [&](const auto &extent) {
            pages += extent.kind == PagedKVSectionKind::AttentionPages;
            states += extent.kind == PagedKVSectionKind::RecurrentState;
            rows += extent.kind == PagedKVSectionKind::TerminalRow;
            return extent.namespace_id == key.namespace_id && extent.generation == key.generation &&
                present.contains(identity(extent));
        });
        if (complete && pages == attention && rows <= 1 && pages + states + rows == manifest->extents.size() &&
            states == manifest->checkpoints.size() * recurrent && (!recurrent || states))
            candidates.push_back({key, std::move(*manifest)});
    }
    // Keep the most recently written ones, and admit them oldest first so the
    // retention order continues where the earlier server left it.
    std::stable_sort(candidates.begin(), candidates.end(), [](const auto &a, const auto &b) {
        return a.manifest.written_seconds > b.manifest.written_seconds; });
    if (candidates.size() > capacity()) candidates.resize(capacity());
    std::reverse(candidates.begin(), candidates.end());
    for (auto &[key, manifest] : candidates)
    {
        PooledPrefixRecord rec;
        rec.namespace_id = key.namespace_id;
        rec.prefix_id = key.generation;
        rec.owner_key = {key.namespace_id, key.generation};
        if (findRecord(rec.namespace_id, rec.prefix_id) ||
            !owner_.admit(rec.owner_key, manifest.intent, manifest.written_seconds, {}, /*live=*/false))
            continue;
        rec.layer_map_identity = layer_map_identity_;
        rec.expected_recurrent_layers = static_cast<int>(recurrent);
        rec.trust_domain = trust_domain_;
        rec.ancestry_id = key.generation;
        rec.stored_rows = static_cast<int>(manifest.tokens.size());
        rec.record_tokens = std::move(manifest.tokens);
        for (const auto tokens : manifest.checkpoints) rec.checkpoints.push_back({tokens, {}, true});
        rec.head_extents = std::move(manifest.extents);
        rec.head_extents.push_back(key);
        for (const auto &extent : rec.head_extents) owned.insert(identity(extent));
        records_[count_++] = std::move(rec);
    }
    std::size_t residue = 0;
    for (const auto &extent : extents)
        if (!owned.contains(identity(extent)))
        {
            if (!store->retire(extent))
                throw std::runtime_error("Pooled prefix store cannot remove an incomplete record in " + store->directory());
            ++residue;
        }
    if (count_ || residue)
        LOG_INFO("Pooled prefix store: adopted " << count_ << " prompts and removed " << residue
                 << " extents of incomplete or incompatible ones from " << store->directory());
    publishOccupancy();
    return count_;
}

bool PooledKVPrefixFlow::hasTerminal(const PooledPrefixRecord &record) const noexcept
{
    return record.terminal || std::any_of(record.head_extents.begin(), record.head_extents.end(),
        [](const auto &extent) { return extent.kind == PagedKVSectionKind::TerminalRow; });
}

void PooledKVPrefixFlow::bindRecurrent(CPUServingRecurrentStateBank &seats, std::size_t images,
    DeviceId device, std::shared_ptr<PhysicalMemoryAuthority> authority)
{
    if (count_ || recurrent_ ||
        static_cast<std::size_t>(seats.attentionLayers()) != instance_.pool().geometry().layers)
        throw std::invalid_argument("Recurrent checkpoints require a fresh flow with the same attention layers");
    recurrent_ = std::make_unique<PooledRecurrentCheckpointBank>(seats, images, device, std::move(authority));
    layer_map_identity_ = pagedKVLayerMapIdentity(seats.attentionLayerIds(), seats.recurrentLayerIds());
}

std::size_t PooledKVPrefixFlow::reusableRows(const PooledPrefixRecord &record, std::size_t matched) const noexcept
{
    if (!recurrent_) return matched;
    std::size_t rows = 0;
    for (const auto &checkpoint : record.checkpoints)
        if (static_cast<std::size_t>(checkpoint.tokens) <= matched)
            rows = static_cast<std::size_t>(checkpoint.tokens);
    return rows;
}

bool PooledKVPrefixFlow::reclaimCheckpointImage(bool for_prompt_end)
{
    const auto owned = [](const PooledRecurrentCheckpoint &c) { return c.image.use_count() == 1; };
    const auto victims = owner_.selectVictims(now(), count_);
    for (const auto &key : victims)
    {
        auto *rec = findRecord(key.namespace_id, key.entry_id);
        if (!rec || rec->live || rec->holders ||
            std::none_of(rec->checkpoints.begin(), rec->checkpoints.end(), owned))
            continue;
        // A disk tier keeps the whole prefix; its images then leave RAM
        // together with its pages, as one unit.
        if (rec->ram && instance_.diskStore() && storeRamBacking(key.namespace_id, key.entry_id) &&
            recurrent_->available())
            return true;
    }
    for (const bool prompt_end : {true, false})
    {
        if (for_prompt_end && !prompt_end) break;
        for (const auto &key : victims)
        {
            auto *rec = findRecord(key.namespace_id, key.entry_id);
            if (!rec || rec->live || rec->holders) continue;
            // Among page boundaries the shortest saves the least work.
            const auto victim = std::find_if(rec->checkpoints.begin(), rec->checkpoints.end(),
                [&](const PooledRecurrentCheckpoint &c) {
                    return owned(c) && (static_cast<std::size_t>(c.tokens) == rec->record_tokens.size()) == prompt_end;
                });
            if (victim == rec->checkpoints.end()) continue;
            if (victim->stored) victim->image.reset();
            else rec->checkpoints.erase(victim);
            PerfStatsCollector::addCounter("prefix_kv", "pooled_checkpoint_drops", 1.0, "pooled_prefix", "cpu");
            return true;
        }
    }
    return false;
}

bool PooledKVPrefixFlow::captureCheckpoint(RetentionEntryKey key, int tokens, int seat)
{
    auto *rec = findRecord(key.namespace_id, key.entry_id);
    if (!recurrent_ || !recurrent_->capacity() || !rec || !rec->holders || tokens <= 0 ||
        static_cast<std::size_t>(tokens) > rec->record_tokens.size())
        return false;
    const auto at = [&](PooledPrefixRecord &r) {
        return std::lower_bound(r.checkpoints.begin(), r.checkpoints.end(), tokens,
            [](const PooledRecurrentCheckpoint &c, int value) { return c.tokens < value; });
    };
    if (const auto found = at(*rec); found != rec->checkpoints.end() && found->tokens == tokens && found->image)
        return true; // Another holder of the same prompt saved these bytes.
    auto image = recurrent_->capture(seat);
    if (!image && reclaimCheckpointImage(static_cast<std::size_t>(tokens) == rec->record_tokens.size())) image = recurrent_->capture(seat);
    rec = findRecord(key.namespace_id, key.entry_id); // A reclaim may compact the records.
    if (!image && rec && static_cast<std::size_t>(tokens) < rec->record_tokens.size())
    {
        // Every image belongs to running requests. A later page boundary
        // replaces this request's own earlier one; the prompt end never
        // displaces the tail boundary that the next turn needs.
        const auto own = std::find_if(rec->checkpoints.begin(), rec->checkpoints.end(),
            [&](const PooledRecurrentCheckpoint &c) {
                return c.tokens < tokens && !c.stored && c.image.use_count() == 1; });
        if (own != rec->checkpoints.end())
        {
            rec->checkpoints.erase(own);
            image = recurrent_->capture(seat);
        }
    }
    if (!image || !rec)
    {
        PerfStatsCollector::addCounter("prefix_kv", "pooled_checkpoint_skips", 1.0, "pooled_prefix", "cpu");
        return false;
    }
    const auto position = at(*rec);
    if (position != rec->checkpoints.end() && position->tokens == tokens)
        position->image = std::move(image);
    else
        rec->checkpoints.insert(position, {tokens, std::move(image), false});
    PerfStatsCollector::addCounter("prefix_kv", "pooled_checkpoint_captures", 1.0, "pooled_prefix", "cpu");
    return true;
}

bool PooledKVPrefixFlow::adoptCheckpoints(RetentionEntryKey key,
    std::vector<PooledRecurrentCheckpoint> inherited)
{
    auto *rec = findRecord(key.namespace_id, key.entry_id);
    if (!recurrent_ || !rec || !rec->holders || !rec->checkpoints.empty()) return false;
    for (auto &checkpoint : inherited)
    {
        if (!checkpoint.image) return false;
        checkpoint.stored = false; // Disk sections stay bound to their source's ancestry.
    }
    rec->checkpoints = std::move(inherited);
    return true;
}

bool PooledKVPrefixFlow::restoreCheckpoint(RetentionEntryKey key, int tokens, int seat, std::string *refusal)
{
    const auto refuse = [&](const char *why) {
        if (refusal && refusal->empty()) *refusal = why;
        return false;
    };
    if (refusal) refusal->clear();
    const auto *rec = findRecord(key.namespace_id, key.entry_id);
    if (!recurrent_ || !rec) return refuse("pooled recurrent checkpoint has no source record");
    std::size_t ordinal = 0; // Among the stored boundaries, in extent order.
    const PooledRecurrentCheckpoint *source = nullptr;
    for (const auto &checkpoint : rec->checkpoints)
    {
        if (checkpoint.tokens == tokens) { source = &checkpoint; break; }
        ordinal += checkpoint.stored;
    }
    if (!source) return refuse("pooled prefix has no recurrent checkpoint at this boundary");
    if (source->image)
        return recurrent_->restore(seat, source->image) || refuse("pooled recurrent image does not fit its seat");
    auto *store = instance_.diskStore();
    if (!source->stored || !store) return refuse("pooled recurrent checkpoint is in no tier");
    std::vector<const PagedKVArchiveExtentKey *> extents;
    for (const auto &extent : rec->head_extents)
        if (extent.kind == PagedKVSectionKind::RecurrentState) extents.push_back(&extent);
    const auto layers = static_cast<std::size_t>(rec->expected_recurrent_layers);
    if (extents.size() < (ordinal + 1) * layers)
        return refuse("pooled recurrent checkpoint is missing a layer extent");
    std::vector<PagedKVSection> sections;
    sections.reserve(layers);
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < layers; ++i)
    {
        auto section = store->getSection(*extents[ordinal * layers + i], refusal);
        if (!section) return refuse("pooled recurrent checkpoint read-back refused");
        bytes += section->body().size();
        sections.push_back(std::move(*section));
    }
    // The bank validates every layer against the route before it writes one.
    if (!recurrent_->seats().importPrefix(seat,
            {static_cast<std::uint64_t>(tokens), trust_domain_, key.entry_id}, sections))
        return refuse("pooled recurrent checkpoint belongs to another boundary, ancestry or geometry");
    observeDisk(PrefixTierEvent::Read, bytes);
    PerfStatsCollector::addCounter("prefix_kv", "pooled_checkpoint_restore_bytes",
        static_cast<double>(bytes), "pooled_prefix", "cpu");
    return true;
}

bool PooledKVPrefixFlow::publishTerminal(RetentionEntryKey key, std::span<const float> logits)
{
    auto *rec = findRecord(key.namespace_id, key.entry_id);
    if (!vocab_ || logits.size() != vocab_ || !rec || !rec->holders || rec->terminal)
        return false;
    auto row = takeTerminalRow();
    if (!row) return false; // One row per seat is admitted, so a running prompt always finds one.
    std::copy(logits.begin(), logits.end(), terminal_rows_.data() + *row * vocab_);
    rec->terminal = std::move(row);
    return true;
}

std::span<const float> PooledKVPrefixFlow::terminalRow(const PooledPrefixRecord &record) const
{
    if (!record.terminal || !vocab_) return {};
    return {terminal_rows_.data() + *record.terminal * vocab_, vocab_};
}

PooledPrefixRecord *PooledKVPrefixFlow::findRecord(std::uint64_t ns,
    std::uint64_t prefix)
{
    for (std::size_t i = 0; i < count_; ++i)
        if (records_[i].namespace_id == ns && records_[i].prefix_id == prefix)
            return &records_[i];
    return nullptr;
}

std::optional<PooledPrefixRecord> PooledKVPrefixFlow::admit(
    std::uint64_t namespace_id, std::uint64_t prefix_id,
    std::string_view cache_retention,
    std::optional<std::uint64_t> start_seconds)
{
    const auto start = start_seconds ? *start_seconds : now();
    const auto resolution = resolver_.resolve(cache_retention);
    if (!resolution.ok())
        return std::nullopt;
    if (const auto *existing = findRecord(namespace_id, prefix_id); existing != nullptr)
    {
        if (existing->live)
            return std::nullopt; // Same identity in active use: no aliasing.
        // An IDLE duplicate: the previous request retired; its record holds
        // only disk ownership (extents/pending stay owned and are retired by
        // the existing discard path). A fresh admission of an idle record is
        // legal (the store keeps the prefix); remove the empty metadata so
        // the fresh admission re-admits with its OWN live flag.
        // (A stored idle record is NOT removed here — it is a HIT.)
        return std::nullopt; // Caller falls back to restore-or-fresh
    }
    if (count_ == capacity())
    {
        // Bounded metadata full: a retention cache must never become a fixed
        // lifetime admission quota. Evict the lowest-value IDLE record —
        // with its exact disk obligations retired — and retry ONCE. Live or
        // protected records are never evicted; a failed eviction (or a second
        // refusal) leaves every record intact and refuses precisely.
        if (!evictIdleForAdmission())
            return std::nullopt;
    }
    const auto owner_key = RetentionEntryKey{namespace_id, prefix_id};
    RetentionValueScore value;
    value.recency = 0; // Score is owned by the §8.2 observers; fresh = 0.
    if (!owner_.admit(owner_key, *resolution.intent, start,
            value, /*live=*/true))
    {
        // The RETENTION-OWNER membership can be smaller than the flow
        // metadata membership: free one lowest-value idle record (RAM/cold
        // victims release their backing with the record; a disk victim
        // retires its exact extents) and retry ONCE. A failed eviction
        // leaves every record intact and refuses precisely.
        if (!evictIdleForAdmission())
            return std::nullopt;
        if (!owner_.admit(owner_key, *resolution.intent, start,
                value, /*live=*/true))
            return std::nullopt;
    }
    PooledPrefixRecord rec;
    rec.namespace_id = namespace_id;
    rec.prefix_id = prefix_id;
    rec.owner_key = owner_key;
    rec.layer_map_identity = layer_map_identity_;
    rec.expected_recurrent_layers = recurrent_ ? recurrent_->seats().gdnLayers() : 0;
    rec.live = true;
    records_[count_++] = rec;
    return rec;
}

bool PooledKVPrefixFlow::evictIdleForAdmission()
{
    // Metadata is shared by both tiers. Skipping disk entries until RAM
    // is empty would discard a renewed RAM prefix ahead of an expired disk
    // prefix (and inspecting just four entries can miss a legal victim).
    const auto time = now();
    if (auto *store = instance_.diskStore())
        return discardLowestVictim(*this, owner_, *store, time,
            /*needed_bytes=*/0, /*skip_ns=*/0, /*skip_prefix=*/0);
    const auto victims = owner_.selectVictims(time, 1);
    return !victims.empty() && removeRecord(victims.front().namespace_id, victims.front().entry_id);
}

PooledFrameReclaim PooledKVPrefixFlow::reclaimIdleFrames(std::size_t needed_frames)
{
    PooledFrameReclaim out;
    const auto &pool = instance_.pool();
    if (pool.unprotectedFrames() >= needed_frames)
    {
        out.satisfied = true;
        return out;
    }
    // One ranked pass over every idle entry (the owner excludes live ones).
    // Records may relocate during a removal, so each step re-locates by
    // identity.
    const auto victims = owner_.selectVictims(now(), count_);
    for (const auto &key : victims)
    {
        if (pool.unprotectedFrames() >= needed_frames)
            break;
        auto *rec = findRecord(key.namespace_id, key.entry_id);
        if (rec == nullptr || rec->ram == nullptr || rec->live || rec->holders != 0)
            continue;
        const auto before = pool.unprotectedFrames();
        bool demoted = false;
        if (instance_.diskStore() != nullptr)
            demoted = storeRamBacking(key.namespace_id, key.entry_id);
        if (!demoted)
        {
            // Without a disk copy the backing goes with its record. A record
            // that still owns disk extents is kept: dropping it would strand
            // admitted quota.
            rec = findRecord(key.namespace_id, key.entry_id);
            if (rec == nullptr || !rec->head_extents.empty() || !rec->tail_extents.empty() ||
                !rec->pending_retire.empty())
                continue;
            if (!removeRecord(key.namespace_id, key.entry_id))
                continue;
        }
        const auto freed = pool.unprotectedFrames() - before;
        (demoted ? out.frames_demoted : out.frames_dropped) += freed;
        ++out.records;
    }
    out.satisfied = pool.unprotectedFrames() >= needed_frames;
    if (out.frames_demoted)
        PerfStatsCollector::addCounter("prefix_kv", "pooled_reclaim_frames_demoted",
            static_cast<double>(out.frames_demoted), "pooled_prefix", "cpu");
    if (out.frames_dropped)
        PerfStatsCollector::addCounter("prefix_kv", "pooled_reclaim_frames_dropped",
            static_cast<double>(out.frames_dropped), "pooled_prefix", "cpu");
    if (out.records)
        PerfStatsCollector::addCounter("prefix_kv", "pooled_reclaim_records",
            static_cast<double>(out.records), "pooled_prefix", "cpu");
    if (!out.satisfied)
        PerfStatsCollector::addCounter("prefix_kv", "pooled_reclaim_shortfalls", 1.0,
            "pooled_prefix", "cpu");
    return out;
}

void PooledKVPrefixFlow::appendIdleBackingFrames(
    std::vector<PhysicalPagePool::FrameHandle> &out) const
{
    for (std::size_t i = 0; i < count_; ++i)
    {
        const auto &rec = records_[i];
        if (rec.ram == nullptr || rec.live || rec.holders != 0)
            continue;
        const auto &snapshot = rec.ram->snapshot();
        if (!snapshot.valid())
            continue;
        for (std::size_t page = 0; page < snapshot.pageCount(); ++page)
            out.push_back(snapshot.pageAt(page)->frameIdentity());
    }
}

bool PooledKVPrefixFlow::setLive(std::uint64_t ns, std::uint64_t prefix, bool live)
{
    auto *rec = findRecord(ns, prefix);
    if (!rec) return false;
    rec->live = live;
    return owner_.setLive(rec->owner_key, live);
}

RetentionIntentResolution PooledKVPrefixFlow::resolveIntent(
    std::string_view cache_retention) const
{
    return resolver_.resolve(cache_retention);
}

bool PooledKVPrefixFlow::takeHolder(std::uint64_t ns, std::uint64_t prefix)
{
    auto *rec = findRecord(ns, prefix);
    if (!rec) return false;
    ++rec->holders;
    rec->live = true;
    return owner_.setLive(rec->owner_key, true);
}

bool PooledKVPrefixFlow::dropHolder(std::uint64_t ns, std::uint64_t prefix)
{
    auto *rec = findRecord(ns, prefix);
    if (!rec || rec->holders == 0) return false;
    --rec->holders;
    const bool blank = rec->holders == 0;
    rec->live = !blank;
    return owner_.setLive(rec->owner_key, !blank);
}

std::size_t PooledKVPrefixFlow::diskOwnedBytes() const
{
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < count_; ++i)
    {
        for (const auto &e : records_[i].head_extents) bytes += e.bytes;
        for (const auto &e : records_[i].tail_extents) bytes += e.bytes;
        for (const auto &e : records_[i].pending_retire) bytes += e.bytes;
    }
    return bytes;
}

bool PooledKVPrefixFlow::backingFits(const PooledKVBlockForward &binding, int rows) const
{
    // For a whole-pool budget the allocator already enforces the limit.
    // With a smaller retention budget, count each immutable full frame once
    // across parent and branches. A clipped tail always needs a new frame.
    if (ram_capacity_ >= instance_.pool().geometry().frames) return true;
    const auto page = instance_.table().tableGeometry().page_tokens;
    std::vector<std::pair<std::size_t, std::uint64_t>> frames;
    const auto append = [&](const auto &snapshot, std::size_t count) {
        for (std::size_t p = 0; p < count; ++p)
        {
            const auto handle = snapshot.pageAt(p)->frameIdentity();
            frames.emplace_back(handle.index, handle.generation);
        }
    };
    append(binding.publication().snapshot, static_cast<std::size_t>(rows) / page);
    for (std::size_t i = 0; i < count_; ++i)
        if (const auto &ram = records_[i].ram)
            append(ram->snapshot(), ram->snapshot().pageCount());
    std::sort(frames.begin(), frames.end());
    const auto distinct = std::unique(frames.begin(), frames.end()) - frames.begin();
    return static_cast<std::size_t>(distinct) + (rows % page != 0) <= ram_capacity_;
}

bool PooledKVPrefixFlow::hasRamFor(PooledPrefixRecord &rec, std::size_t rows) const noexcept
{
    return rec.ram != nullptr && rec.ram_rows == static_cast<int>(rows) &&
        rec.ram->rows() == static_cast<int>(rows);
}

bool PooledKVPrefixFlow::setRecordTokens(std::uint64_t ns, std::uint64_t prefix,
    const std::vector<int32_t> &tokens)
{
    auto *rec = findRecord(ns, prefix);
    if (!rec) return false;
    rec->record_tokens = tokens;
    return true;
}

bool PooledKVPrefixFlow::storeRamBacking(std::uint64_t ns, std::uint64_t prefix)
{
    // Identity-based custody: the record may be RELOCATED by a cascade
    // compaction (swap-remove), so every mutation re-locates by identity.
    auto *store = instance_.diskStore();
    auto *rec = findRecord(ns, prefix);
    if (rec == nullptr || !rec->ram)
        return true; // Nothing to write; custody already released.
    if (store == nullptr)
        return false; // Disk-off: pressure releases backing, never writes it.
    // A clean disk restore still owns its complete immutable backing.
    // Dropping a reattached RAM copy must not write it a second time.
    if (rec->stored_rows == rec->ram_rows && !rec->head_extents.empty() &&
        rec->pending_retire.empty() && rec->tail_extents.empty())
    {
        observeDisk(PrefixTierEvent::BackingReuse, total_stored_bytes(*rec));
        observeRam(PrefixTierEvent::Eviction, residentBytes(*rec));
        rec->ram.reset();
        rec->ram_rows = 0;
        rec->terminal.reset();
        std::erase_if(rec->checkpoints, [](const auto &c) { return !c.stored; });
        for (auto &checkpoint : rec->checkpoints) checkpoint.image.reset();
        return true;
    }
    // Only resident images can be written. A hybrid prefix without one has
    // no reusable boundary, so its pages are not worth a disk extent.
    std::vector<PooledRecurrentCheckpoint> checkpoints;
    for (const auto &checkpoint : rec->checkpoints)
        if (checkpoint.image) checkpoints.push_back(checkpoint);
    if (recurrent_ && checkpoints.empty()) return false;
    const auto recurrent_layers = static_cast<std::size_t>(rec->expected_recurrent_layers);
    const auto layers = rec->ram->layerCount();
    std::vector<PagedKVArchive> sections;
    for (int layer = 0; layer < layers; ++layer)
    {
        auto section = rec->ram->exportLayer(layer);
        if (!section)
            return false; // Export failure: the backing STAYS (no half-store).
        sections.push_back(section->withProvenance(trust_domain_, prefix));
    }
    std::size_t total_needed = 0;
    for (const auto &section : sections)
        total_needed += pagedKVArchiveExtentBytes(PagedKVSectionHeader::kBytes + section.serialize().size());
    std::optional<PagedKVSection> terminal;
    if (rec->terminal)
    {
        terminal = PagedKVSection::terminal(terminalRow(*rec), rec->ram_rows, trust_domain_, prefix);
        total_needed += pagedKVArchiveExtentBytes(PagedKVSectionHeader::kBytes + terminal->body().size());
    }
    // Prove the complete transaction before the first write. An extra
    // terminal section needs its own journal slot as well as rounded bytes.
    for (const auto &checkpoint : checkpoints)
        for (std::size_t layer = 0; layer < recurrent_layers; ++layer)
            total_needed += pagedKVArchiveExtentBytes(
                recurrent_->sectionBytes(checkpoint.image, static_cast<int>(layer)));
    const auto fixed = sections.size() + (terminal ? 1u : 0u);
    const auto content = fixed + checkpoints.size() * recurrent_layers;
    // The manifest comes last: without it the extents are only residue.
    const auto slots = content + 1;
    total_needed += pagedKVArchiveExtentBytes(PooledPrefixManifest::sectionBytes(
        rec->record_tokens.size(), checkpoints.size(), content));
    PooledPrefixManifest manifest{.producer = producer_, .layer_map_identity = layer_map_identity_,
        .written_seconds = owner_.prioritySince(rec->owner_key).value_or(now()), .intent = owner_.peek(rec->owner_key).value_or(RetentionIntent{}),
        .tokens = rec->record_tokens, .checkpoints = {}, .extents = {}};
    for (const auto &checkpoint : checkpoints) manifest.checkpoints.push_back(checkpoint.tokens);
    if (manifest.tokens.size() != static_cast<std::size_t>(rec->ram_rows)) return false;
    const auto &quota = store->quota();
    if ((total_needed > quota.byteCapacity() - quota.bytesAdmitted() ||
         slots > quota.capacity() - quota.count()) &&
        !discardLowestVictim(*this, owner_, *store, now(), total_needed, ns, prefix, slots))
        return false;
    std::vector<PagedKVArchiveExtentKey> published;
    published.reserve(slots);
    for (std::size_t i = 0; i < slots; ++i)
    {
        std::optional<PagedKVArchiveExtentKey> key;
        if (i < sections.size())
            key = store->put(sections[i], prefix, ns, nullptr, static_cast<int>(i), 0);
        else if (i < fixed)
            key = store->putCheckpoint(*terminal, prefix, ns);
        else if (i == content)
        {
            manifest.extents = published;
            key = store->putCheckpoint(manifest.section(trust_domain_, prefix), prefix, ns);
        }
        else
        {
            // One layer is serialized at a time: the staging copy never
            // reaches the size of a complete image.
            const auto &checkpoint = checkpoints[(i - fixed) / recurrent_layers];
            key = store->putCheckpoint(recurrent_->section(checkpoint.image,
                static_cast<int>((i - fixed) % recurrent_layers),
                {static_cast<std::uint64_t>(checkpoint.tokens), trust_domain_, prefix}), prefix, ns);
        }
        if (!key)
        {
            rollbackPublishedExtents(*this, *store, ns, prefix, published);
            return false;
        }
        published.push_back(*key);
    }
    // A cascade may have compacted the record array: re-locate by identity
    // BEFORE transferring ownership (never write into a vacated cell).
    rec = findRecord(ns, prefix);
    if (rec == nullptr)
    {
        rollbackPublishedExtents(*this, *store, ns, prefix, published);
        return false;
    }
    const auto demoted_bytes = residentBytes(*rec);
    retireReplacedExtents(*this, *rec, *store, published, {});
    for (auto &checkpoint : checkpoints)
    {
        checkpoint.image.reset();
        checkpoint.stored = true;
    }
    observeRam(PrefixTierEvent::Demotion, demoted_bytes);
    observeDisk(PrefixTierEvent::Write, total_stored_bytes(*rec));
    rec->checkpoints = std::move(checkpoints);
    rec->stored_rows = rec->ram_rows;
    rec->trust_domain = trust_domain_;
    rec->ancestry_id = prefix;
    rec->ram.reset();
    rec->terminal.reset();
    rec->ram_rows = 0;
    PerfStatsCollector::addCounter("prefix_kv", "pooled_ram_evictions", 1.0,
        "pooled_prefix", "cpu");
    return true;
}

namespace
{
void retireReplacedExtents(PooledKVPrefixFlow &flow, PooledPrefixRecord &rec,
    PagedKVArchiveStore &store, const std::vector<PagedKVArchiveExtentKey> &heads,
    const std::vector<PagedKVArchiveExtentKey> &tails)
{
    // A successful replacement store leaves the OLD generation extents as
    // admitted residue. They coexist ONLY until the new store is durable,
    // then retire exactly (R51: a failure keeps them OWNED in pending).
    auto replaced = std::move(rec.head_extents);
    auto replaced_tail = std::move(rec.tail_extents);
    rec.head_extents = heads;
    rec.tail_extents = tails;
    std::vector<PagedKVArchiveExtentKey> pending;
    auto isNew = [&](const PagedKVArchiveExtentKey &e) {
        for (const auto &n : heads) if (n == e) return true;
        for (const auto &n : tails) if (n == e) return true;
        return false;
    };
    auto retireOne = [&](const PagedKVArchiveExtentKey &e) {
        if (isNew(e)) return;
        if (!store.retire(e)) pending.push_back(e);
    };
    for (const auto &e : replaced) retireOne(e);
    for (const auto &e : replaced_tail) retireOne(e);
    if (!pending.empty())
        rec.pending_retire.insert(rec.pending_retire.end(),
            pending.begin(), pending.end());
}
} // namespace

bool PooledKVPrefixFlow::retainRam(std::uint64_t ns, std::uint64_t prefix,
    const std::vector<int32_t> &tokens, PooledKVBlockForward &binding, int rows)
{
    auto *rec = findRecord(ns, prefix);
    if (!rec || rows <= 0 || rows > binding.position() || !binding.publication().live())
        return false;
    if (hasRamFor(*rec, static_cast<std::size_t>(rows)))
    {
        rec->record_tokens = tokens; // Refresh the canonical ancestry.
        return true;
    }
    // TYPED physical deficit: retained backing FRAMES bound the RAM tier.
    // A protected (live) backing is never a victim: pick the victim by the
    // retention owner's order among IDLE ram-backed records.
    if (!backingFits(binding, rows))
    {
        // Prove the ACTUAL frame deficit before any admission: evict
        // lowest-ranked eligible IDLE RAM-backed records (owner order, one
        // list pass, unique candidates) until the admitted backing frames
        // plus the candidate fit the cap; only then publish the new backing.
        // A legal victim set that still cannot make room refuses (no write).
        const auto victims = owner_.selectVictims(now(), count_);
        std::size_t made = 0;
        for (const auto &key : victims)
        {
            if (backingFits(binding, rows))
                break;
            auto *victim = findRecord(key.namespace_id, key.entry_id);
            if (victim == nullptr || victim->ram == nullptr || victim->holders != 0)
                continue;
            if (key.namespace_id == ns && key.entry_id == prefix)
                continue;
            if (instance_.diskStore() == nullptr)
            {
                // DISK-OFF pressure: the lowest-ranked idle backing (no
                // holder, no extents by construction) is RELEASED with its
                // record — its frames return to the pool and a later request
                // for that prefix is a fresh miss. Nothing reaches a store.
                if (!removeRecord(key.namespace_id, key.entry_id))
                    continue;
                PerfStatsCollector::addCounter("prefix_kv", "pooled_ram_drops",
                    1.0, "pooled_prefix", "cpu");
                made += 1;
                continue;
            }
            if (!storeRamBacking(key.namespace_id, key.entry_id))
                continue; // Keep it; try the next candidate.
            made += 1;
        }
        if (!backingFits(binding, rows))
            return false; // Deficit not provable: fail closed, no fallback.
    }
    rec = findRecord(ns, prefix); // Re-locate after any compaction.
    if (rec == nullptr) return false;
    auto backing = binding.retainResidentPrefix(rows);
    if (!backing) return false;
    rec->ram = std::make_shared<const PooledKVBlockForward::ResidentPrefix>(
        std::move(*backing));
    rec->ram_rows = rows;
    rec->record_tokens = tokens;
    PerfStatsCollector::addCounter("prefix_kv", "pooled_ram_retains", 1.0,
        "pooled_prefix", "cpu");
    return true;
}

PooledPrefixRecord *PooledKVPrefixFlow::findSharedStem(std::uint64_t ns, const std::vector<int32_t> &prompt,
    std::size_t &shared_rows)
{
    // LP: p0 = p0; p1 = p1; p2 = p2; p3 = p3
    const auto cheapest = [](const std::vector<int32_t> &a,
                              const std::vector<int32_t> &b) {
        const auto n = std::min(a.size(), b.size());
        std::size_t k = 0;
        while (k < n && a[k] == b[k]) ++k;
        return k;
    };
    shared_rows = 0;
    PooledPrefixRecord *best = nullptr;
    for (std::size_t i = 0; i < count_; ++i)
    {
        auto &rec = records_[i];
        if (rec.namespace_id != ns) continue;
        const bool has_content = rec.ram != nullptr ||
            !rec.head_extents.empty() || rec.stored_rows > 0;
        if (!has_content || rec.record_tokens.empty()) continue;
        const auto cap = rec.ram != nullptr ? rec.ram->rows()
            : rec.stored_rows;
        if (cap <= 0) continue;
        const auto common = reusableRows(rec, std::min(cheapest(rec.record_tokens, prompt),
            static_cast<std::size_t>(cap)));
        if (common > shared_rows || (common > 0 && best == nullptr))
        {
            shared_rows = common;
            best = &rec;
        }
    }
    return best;
}

void PooledKVPrefixFlow::registerLiveStem(std::uint64_t ns,
    std::uint64_t prefix, int slot,
    const std::vector<int32_t> &tokens)
{
    for (auto &entry : live_stems_)
        if (entry.namespace_id == ns && entry.prefix_id == prefix &&
            entry.slot == slot)
        {
            entry.tokens = tokens;
            return;
        }
    live_stems_.push_back(PooledLiveStem{ns, prefix, slot, tokens});
}

void PooledKVPrefixFlow::unregisterLiveStem(std::uint64_t ns,
    std::uint64_t prefix, int slot)
{
    for (std::size_t i = 0; i < live_stems_.size(); ++i)
        if (live_stems_[i].namespace_id == ns && live_stems_[i].prefix_id == prefix &&
            live_stems_[i].slot == slot)
        {
            live_stems_[i] = std::move(live_stems_.back());
            live_stems_.pop_back();
            return;
        }
}

bool PooledKVPrefixFlow::removeRecord(std::uint64_t ns, std::uint64_t prefix)
{
    for (std::size_t i = 0; i < count_; ++i)
    {
        if (records_[i].namespace_id == ns && records_[i].prefix_id == prefix)
        {
            // R53b F-owner: ONE removal contract — the bounded flow slot AND
            // the RetentionOwner entry are released together (a duplicate
            // admission could otherwise persist through the owner channel
            // and keep the prefix permanently unservable).
            (void)owner_.remove(records_[i].owner_key);
            if (records_[i].ram) observeRam(PrefixTierEvent::Eviction, residentBytes(records_[i]));
            --count_;
            if (i != count_) records_[i] = std::move(records_[count_]);
            records_[count_] = {}; // Never inherit readiness on reuse.
            return true;
        }
    }
    return false;
}

PooledPrefixRecord *PooledKVPrefixFlow::mutableRecord(
    std::uint64_t ns, std::uint64_t prefix)
{
    return findRecord(ns, prefix);
}

const PooledPrefixRecord *PooledKVPrefixFlow::record(std::uint64_t ns,
    std::uint64_t prefix) const
{
    for (std::size_t i = 0; i < count_; ++i)
        if (records_[i].namespace_id == ns && records_[i].prefix_id == prefix)
            return &records_[i];
    return nullptr;
}

namespace
{

/** @brief R54e: the demotion rollback retires every published section; a
 * REAL retire failure leaves the extent ADMITTED but never unowned — the key
 * moves into the record's pending_retire (owned, retried by every later
 * demotion/restore operation). Successes release quota; failures keep the
 * record as the single owner. */
void rollbackPublishedExtents(PooledKVPrefixFlow &flow, PagedKVArchiveStore &store,
    const std::uint64_t ns, const std::uint64_t prefix,
    const std::vector<PagedKVArchiveExtentKey> &published)
{
    auto *rec = flow.mutableRecord(ns, prefix);
    for (const auto &key : published)
    {
        if (!store.retire(key))
        {
            // Defensive: the rollback runs only after a successful put under
            // this very record's admission, so mutableRecord cannot be null
            // here (unreachable guard; kept fail-closed rather than assumed).
            if (rec != nullptr)
                rec->pending_retire.push_back(key);
        }
    }
}

/** @brief R51 retry: pending retire failures (real remove errors) are
 * re-attempted BEFORE any gate of the operation can refuse — a
 * live/zero-deficit/not-resident/whole-prefix refusal still heals them.
 * Failures stay owned in the record (never anonymous). */
void retryPendingRetire(PooledPrefixRecord &rec, PagedKVArchiveStore &store)
{
    if (rec.pending_retire.empty())
        return;
    std::vector<PagedKVArchiveExtentKey> still;
    for (const auto &key : rec.pending_retire)
        if (!store.retire(key)) still.push_back(key);
    rec.pending_retire = std::move(still);
}
} // namespace
bool PooledKVPrefixFlow::retryPendingRetires(std::uint64_t ns,
                                           std::uint64_t prefix)
{
    auto *rec = mutableRecord(ns, prefix);
    if (rec == nullptr || rec->pending_retire.empty())
        return true;
    auto *store = instance_.diskStore();
    if (store == nullptr)
        return false; // No route: the owned quota cannot be released.
    retryPendingRetire(*rec, *store); // R51 contract, same healing semantics.
    return rec->pending_retire.empty();
}



namespace
{
/** @brief Non-mutating proof: after retiring @p victim_bytes across
 * @p victim_count extent records, the store admits @p needed bytes and
 * @p needed_slots journal entries — exact arithmetic on the quota ledger (R53a: discard
 * is never published without proof; a failed proof leaves every victim
 * intact). */
bool wouldAdmitAfterRetire(const DiskExtentQuota &quota, std::size_t needed,
    std::size_t victim_bytes, std::size_t victim_count, std::size_t needed_slots)
{
    if (!victim_count || victim_count > quota.count() || victim_bytes > quota.bytesAdmitted())
        return false;
    return needed <= quota.byteCapacity() - (quota.bytesAdmitted() - victim_bytes) &&
           needed_slots <= quota.capacity() - (quota.count() - victim_count);
}

/** @brief §8.4 cascade-down (proof-gated): on a REAL store overflow select
 * the lowest-ranked idle victim (never live/protected, never the record
 * itself — a just-demoted record's own put may not discard its replacement
 * in flight), PROVE the store admits after the victim's retirement, and only
 * then retire its extents + remove the record. @return true when one victim
 * was discarded (the store admission is then guaranteed). */
bool discardLowestVictim(PooledKVPrefixFlow &flow, RetentionOwner &owner,
    PagedKVArchiveStore &store, std::uint64_t now, std::size_t needed_bytes,
    std::uint64_t skip_ns, std::uint64_t skip_prefix, std::size_t needed_slots)
{
    const auto victims = owner.selectVictims(now, flow.count());
    for (const auto &key : victims)
    {
        if (needed_bytes && key.namespace_id == skip_ns && key.entry_id == skip_prefix)
            continue; // (a) the demotion's own record is never its victim.
        auto *rec = flow.mutableRecord(key.namespace_id, key.entry_id);
        if (!rec)
            continue;
        std::size_t victim_bytes = 0;
        std::size_t victim_count = 0;
        for (const auto &e : rec->head_extents) { victim_bytes += e.bytes; ++victim_count; }
        for (const auto &e : rec->tail_extents) { victim_bytes += e.bytes; ++victim_count; }
        for (const auto &e : rec->pending_retire) { victim_bytes += e.bytes; ++victim_count; }
        // A free metadata slot needs no new extent. A RAM-only victim can
        // satisfy that request, but cannot help with a disk byte deficit.
        if (!needed_bytes && !victim_count)
            return flow.removeRecord(key.namespace_id, key.entry_id);
        if (needed_bytes && !wouldAdmitAfterRetire(store.quota(), needed_bytes,
                victim_bytes, victim_count, needed_slots))
            continue; // A small victim cannot free enough: next candidate.
        // R55 (finding 5): retire EVERY owned extent; a REAL retire failure
        // keeps the extent OWNED — the failed keys move into the record's
        // pending_retire (R51), successful frees release their quota, and the
        // RECORD IS NOT REMOVED (never unowned quota; a silent clear would
        // strand admitted bytes). Only a complete retire removes the victim.
        bool any_success = false;
        bool any_failure = false;
        std::vector<PagedKVArchiveExtentKey> failed;
        auto attempt = [&](const std::vector<PagedKVArchiveExtentKey> &extents) {
            for (const auto &extent : extents)
            {
                if (store.retire(extent))
                    any_success = true;
                else
                {
                    any_failure = true;
                    failed.push_back(extent);
                }
            }
        };
        attempt(rec->head_extents);
        attempt(rec->tail_extents);
        attempt(rec->pending_retire);
        if (any_failure)
        {
            rec->pending_retire = std::move(failed);
            std::erase_if(rec->checkpoints, [](const auto &c) { return !c.image; });
            for (auto &checkpoint : rec->checkpoints) checkpoint.stored = false;
            rec->head_extents.clear();
            rec->tail_extents.clear();
            rec->stored_rows = 0;
            rec->resident_head_rows = 0;
            continue; // The victim survives (owned pending); next candidate.
        }
        rec->head_extents.clear();
        rec->tail_extents.clear();
        rec->pending_retire.clear();
        rec->stored_rows = 0;
        rec->resident_head_rows = 0;
        const bool any = any_success;
        if (victim_bytes) flow.observeDisk(PrefixTierEvent::Eviction, victim_bytes);
        const bool expired_victim = owner.expired(key, now);
        PerfStatsCollector::addCounter("prefix_kv",
            expired_victim ? "pooled_expired_discards" : "pooled_class_discards",
            1.0, "pooled_prefix", "cpu");
        // R53b F-owner / R53a F1-carried: ONE removal contract — removeRecord
        // releases BOTH the flow slot and the owner entry; a later
        // same-prefix request re-admits fresh (never a zombie duplicate).
        if (!flow.removeRecord(key.namespace_id, key.entry_id))
            return any;
        return any;
    }
    return false;
}
} // namespace

PooledPrefixDemotionOutcome PooledKVPrefixFlow::demoteTail(
    std::uint64_t ns, std::uint64_t prefix, PooledKVBlockForward &binding,
    std::size_t deficit_pages)
{
    PooledPrefixDemotionOutcome outcome;
    auto *rec = findRecord(ns, prefix);
    if (!rec || rec->live)
    {
        outcome.refusal = "demotion requires an idle admitted prefix record";
        return outcome;
    }
    auto *store = instance_.diskStore();
    if (store == nullptr)
    {
        outcome.refusal = "demotion requires a composed disk route (disk-off retains RAM backing only)";
        return outcome;
    }
    if (recurrent_)
    {
        outcome.refusal = "a hybrid prefix is demoted whole, with its recurrent checkpoints";
        return outcome;
    }
    retryPendingRetire(*rec, *store); // Before ANY operation gate.
    if (deficit_pages == 0)
        return outcome; // Zero deficit: nothing to do.
    if (binding.pool() != &instance_.pool())
    {
        outcome.refusal = "demotion requires the composed instance's binding";
        return outcome;
    }
    // Export the CURRENT live publication ONCE per layer (N1: no double
    // export), stamp the ROUTE's trust/ancestry (the same values the restore
    // expects), and slice the HEAD + TAIL pages out as their own per-layer
    // extents. Rows are UNIFORM across layers (the binding's publication
    // invariant); a skew refuses before any byte moves.
    const auto page_tokens = binding.pageTokens();
    const auto layers = binding.layerCount();
    std::vector<PagedKVArchive> heads;
    std::vector<PagedKVArchive> tails;
    int head_rows = 0;
    std::optional<int> rows0;
    for (int layer = 0; layer < layers; ++layer)
    {
        auto section = binding.exportLayer(layer);
        if (!section)
        {
            outcome.refusal = "the binding has no live publication to demote";
            return outcome;
        }
        const auto rows = section->meta().rows;
        if (!rows0.has_value())
            rows0 = static_cast<int>(rows);
        else if (*rows0 != static_cast<int>(rows))
        {
            outcome.refusal = "demotion requires uniform per-layer extents";
            return outcome;
        }
        const auto pages = (rows + static_cast<std::size_t>(page_tokens) - 1) /
            static_cast<std::size_t>(page_tokens);
        if (deficit_pages > pages)
            deficit_pages = pages; // Deficit-only: bounded by the chain
                                   // (hoist: same value for every layer).
        // TAIL-FIRST page arithmetic: the LAST `deficit_pages` pages of the
        // chain are demoted; the final page may be PARTIAL (a mid-page
        // terminal boundary), so the tail row count is the exact sum of the
        // last pages' rows — never deficit*page_tokens blindly.
        std::size_t tail_rows = 0;
        for (std::size_t k = 0; k < deficit_pages; ++k)
        {
            const auto p = pages - 1 - k; // Page ordinal from the start.
            const auto page_first = p * static_cast<std::size_t>(page_tokens);
            const auto rows_of = rows - page_first >=
                    static_cast<std::size_t>(page_tokens)
                ? static_cast<std::size_t>(page_tokens)
                : rows - page_first;
            tail_rows += rows_of;
        }
        if (tail_rows >= rows)
        {
            outcome.refusal = "the tail deficit covers the whole prefix (no resident head remains)";
            return outcome;
        }
        const auto head = rows - tail_rows;
        if (layer == 0)
            head_rows = static_cast<int>(head);
        heads.push_back(section->slice(0, head).withProvenance(trust_domain_, prefix));
        tails.push_back(section->slice(head, rows).withProvenance(trust_domain_, prefix));
    }
    // ALL-or-none against the store: publish the RESIDENT HEAD and the TAIL
    // as separate per-layer extents (the restore path owns the complete
    // prefix in the store — head + tail are both needed because a hijacked
    // restore must be reconstructable without any live binding). A failure
    // retires the already-published ones and truncates NOTHING.

    std::vector<PagedKVArchiveExtentKey> published;
    auto putExtent = [&](const PagedKVArchive &section, std::uint64_t gen,
        int layer, int part) -> std::optional<PagedKVArchiveExtentKey>
    {
        std::string refusal;
        auto key = store->put(section, gen, ns, &refusal, layer, part);
        if (key) return key;
        // §8.4 deficit-only cascade (proof-gated): a REAL store overflow
        // selects the lowest-ranked idle victim (never live/protected, never
        // this record), PROVES the store admits after the victim's exact
        // retirement, and only then discards + retries ONCE. A failed proof
        // or a second refusal leaves every victim intact and fails precisely.
        if (refusal.find("quota") != std::string::npos)
        {
            const auto needed = pagedKVArchiveExtentBytes(
                PagedKVSectionHeader::kBytes + section.serialize().size());
            if (discardLowestVictim(*this, owner_, *store, now(),
                    needed, ns, prefix))
            {
                refusal.clear();
                key = store->put(section, gen, ns, &refusal, layer, part);
                if (key) return key;
            }
        }
        return std::nullopt;
    };
    for (std::size_t layer = 0; layer < heads.size(); ++layer)
    {
        auto key = putExtent(heads[layer], prefix, static_cast<int>(layer), 0);
        if (!key)
        {
            rollbackPublishedExtents(*this, *store, ns, prefix, published);
            outcome.refusal = "head demotion store.put failed at layer " + std::to_string(layer);
            return outcome;
        }
        published.push_back(*key);
    }
    for (std::size_t layer = 0; layer < tails.size(); ++layer)
    {
        auto key = putExtent(tails[layer], prefix, static_cast<int>(layer), 1);
        if (!key)
        {
            rollbackPublishedExtents(*this, *store, ns, prefix, published);
            outcome.refusal = "tail demotion store.put failed at layer " + std::to_string(layer);
            return outcome;
        }
        published.push_back(*key);
    }
    // RAM-side retirement at the call boundary: the binding-level ATOMIC
    // truncate (F1) — every layer prechecked and published all-or-none; a
    // refusal means NOTHING changed (the store is rolled back and no layer
    // lost its rows).
    if (!binding.truncate(head_rows))
    {
        rollbackPublishedExtents(*this, *store, ns, prefix, published);
        outcome.refusal = "binding atomic truncate refused (no layer changed; store rolled back or kept owned pending)";
        return outcome;
    }
    // R55 (finding 4c): a cascade discard COMPACTS the bounded record array
    // (swap/erase). The retained record pointer may now name a vacated cell
    // (the demoting record can be the swapped-from last slot). Re-locate by
    // identity before ANY record mutation — the record is the authority, and
    // a stale pointer would silently update the wrong cell.
    rec = findRecord(ns, prefix);
    if (rec == nullptr)
    {
        rollbackPublishedExtents(*this, *store, ns, prefix, published);
        outcome.refusal = "pooled record lost during demotion compaction (record removed)";
        return outcome;
    }
    rec->resident_head_rows = head_rows;
    rec->stored_rows = *rows0; // FULL store-resident row count (pre-truncate).
    // Split the published extents: the first `layers` are HEAD slices, the
    // rest TAIL. Any PREVIOUS generation extents (replacement store) are
    // retired exactly now that the new store is durable (R51).
    std::vector<PagedKVArchiveExtentKey> head_keys;
    std::vector<PagedKVArchiveExtentKey> tail_keys;
    for (std::size_t layer = 0; layer < static_cast<std::size_t>(layers); ++layer)
        head_keys.push_back(published[layer]);
    for (std::size_t layer = static_cast<std::size_t>(layers);
         layer < published.size(); ++layer)
        tail_keys.push_back(published[layer]);
    retireReplacedExtents(*this, *rec, *store, head_keys, tail_keys);
    rec->trust_domain = trust_domain_;
    rec->ancestry_id = prefix;
    // Record the executed tail-first moves for the caller's accounting.
    for (std::size_t layer = 0; layer < rec->tail_extents.size(); ++layer)
    {
        PagedDemotionMove move;
        move.namespace_id = ns;
        move.prefix_id = prefix;
        move.page_index = layer;
        move.extent = rec->tail_extents[layer];
        outcome.moved.push_back(move);
    }
    outcome.head_rows = head_rows;
    PerfStatsCollector::addCounter("prefix_kv", "pooled_demotions", 1.0,
        "pooled_prefix", "cpu");
    return outcome;
}

bool PooledKVPrefixFlow::storeFullPrefix(std::uint64_t ns,
    std::uint64_t prefix, PooledKVBlockForward &binding,
    std::string *refusal)
{
    if (refusal) refusal->clear();
    auto *rec = findRecord(ns, prefix);
    if (!rec)
    {
        if (refusal) *refusal = "storeFullPrefix requires an admitted prefix record";
        return false;
    }
    if (binding.pool() != &instance_.pool())
    {
        if (refusal) *refusal = "storeFullPrefix requires the composed instance's binding";
        return false;
    }
    auto *store = instance_.diskStore();
    if (store == nullptr)
    {
        if (refusal) *refusal = "storeFullPrefix requires a composed disk route";
        return false;
    }
    if (recurrent_)
    {
        if (refusal) *refusal = "a hybrid prefix is stored from its retained backing, with its recurrent checkpoints";
        return false;
    }
    retryPendingRetire(*rec, *store); // Before ANY gate (R51 contract).
    const auto layers = binding.layerCount();
    std::vector<PagedKVArchive> sections;
    int total_rows = 0;
    std::optional<int> rows0;
    for (int layer = 0; layer < layers; ++layer)
    {
        auto section = binding.exportLayer(layer);
        if (!section)
        {
            if (refusal) *refusal = "storeFullPrefix has no live publication to store";
            return false;
        }
        const auto rows = section->meta().rows;
        if (!rows0.has_value()) rows0 = static_cast<int>(rows);
        else if (*rows0 != static_cast<int>(rows))
        {
            if (refusal) *refusal = "storeFullPrefix requires uniform per-layer extents";
            return false;
        }
        total_rows = static_cast<int>(rows);
        sections.push_back(section->withProvenance(trust_domain_, prefix));
    }
    if (total_rows <= 0)
    {
        if (refusal) *refusal = "storeFullPrefix requires a positive live publication";
        return false;
    }
    // ALL-or-none: every layer's complete section becomes ONE head extent
    // (the tail list stays empty). The cascade gate (b) accounts for the
    // WHOLE prefix's sections up-front — a per-section retry could partially
    // discard without the multi-layer total admitting.
    std::size_t total_needed = 0;
    for (const auto &section : sections)
        total_needed += pagedKVArchiveExtentBytes(PagedKVSectionHeader::kBytes + section.serialize().size());
    std::vector<PagedKVArchiveExtentKey> published;
    for (std::size_t layer = 0; layer < sections.size(); ++layer)
    {
        std::string put_refusal;
        auto key = store->put(sections[layer], prefix, ns, &put_refusal,
            static_cast<int>(layer), 0);
        if (!key && put_refusal.find("quota") != std::string::npos)
        {
            if (discardLowestVictim(*this, owner_, *store, now(),
                    total_needed, ns, prefix))
            {
                put_refusal.clear();
                key = store->put(sections[layer], prefix, ns, &put_refusal,
                    static_cast<int>(layer), 0);
            }
        }
        if (!key)
        {
            rollbackPublishedExtents(*this, *store, ns, prefix, published);
            if (refusal)
                *refusal = "storeFullPrefix store.put failed: " + put_refusal;
            return false;
        }
        published.push_back(*key);
    }
    // R55 (finding 4c): re-locate by identity after any discard compaction.
    rec = findRecord(ns, prefix);
    if (rec == nullptr)
    {
        rollbackPublishedExtents(*this, *store, ns, prefix, published);
        if (refusal) *refusal = "pooled record lost during store compaction (record removed)";
        return false;
    }
    retireReplacedExtents(*this, *rec, *store, published, {});
    rec->resident_head_rows = 0;
    rec->stored_rows = total_rows;
    rec->trust_domain = trust_domain_;
    rec->ancestry_id = prefix;
    PerfStatsCollector::addCounter("prefix_kv", "pooled_full_stores", 1.0,
        "pooled_prefix", "cpu");
    return true;
}

bool PooledKVPrefixFlow::restore(std::uint64_t ns, std::uint64_t prefix,
    PooledKVBlockForward &binding, std::string *refusal,
    std::optional<std::size_t> max_visible_rows, std::size_t *sections_read,
    std::optional<std::uint64_t> start_seconds, RetentionIntent requested)
{
    const auto start = start_seconds ? *start_seconds : now();
    if (sections_read) *sections_read = 0;
    if (refusal) refusal->clear();
    auto *rec = findRecord(ns, prefix);
    if (!rec)
    {
        if (refusal) *refusal = "restore requires an admitted prefix record";
        return false;
    }
    if (instance_.diskStore() == nullptr)
    {
        if (refusal) *refusal = "restore requires a composed disk route";
        return false;
    }
    retryPendingRetire(*rec, *instance_.diskStore()); // Before ANY gate.
    // A record that still owns an unhealed retire quarantine must not be
    // served: the pending bytes are owned and admitted, and a failed retry
    // is a precise refusal (never a served prefix over unhealed custody).
    if (!rec->pending_retire.empty())
    {
        if (refusal)
            *refusal = "pooled prefix has admitted quota pending retirement "
                       "(a prior retire failed); restore is refused until "
                       "the pending retires succeed (owned, never silent)";
        return false;
    }
    if (binding.pool() != &instance_.pool())
    {
        if (refusal) *refusal = "restore requires the composed instance's binding";
        return false;
    }
    if (rec->layer_map_identity != layer_map_identity_ ||
        rec->expected_recurrent_layers != (recurrent_ ? recurrent_->seats().gdnLayers() : 0))
    {
        if (refusal)
            *refusal = "pooled prefix belongs to another layer map or needs recurrent sections "
                       "this participant cannot restore";
        return false;
    }
    if (rec->head_extents.empty())
    {
        if (refusal) *refusal = "the prefix is not store-resident (no head extent)";
        return false;
    }
    if (rec->tail_extents.empty() && rec->stored_rows <= 0)
    {
        if (refusal) *refusal = "the prefix is not fully resident in the store (head-only requires the stored row count)";
        return false;
    }
    // S7: typed layer coverage — the record's extents must name exactly
    // every participant-local layer once (head part 0, tail part 1 when the
    // tail exists). Restore order comes from the typed ordinals, so a
    // swapped, duplicated or truncated record refuses precisely instead of
    // silently concatenating the wrong layer content. Legacy untyped
    // sections (-1) are refused for the same reason (fail closed).
    const auto expected = binding.layerCount();
    std::vector<const PagedKVArchiveExtentKey *> head_by_layer(expected, nullptr);
    std::vector<const PagedKVArchiveExtentKey *> tail_by_layer(expected, nullptr);
    const PagedKVArchiveExtentKey *terminal_key = nullptr;
    auto place = [&](const std::vector<PagedKVArchiveExtentKey> &extents,
        std::vector<const PagedKVArchiveExtentKey *> &slots, int part,
        std::string &why) {
        if (extents.empty()) return true;
        for (const auto &extent : extents)
        {
            if (extent.kind == PagedKVSectionKind::TerminalRow)
            {
                if (part || extent.part || terminal_key || extent.layer != 0 ||
                    extent.role != PagedKVPageRole::Main || extent.namespace_id != ns ||
                    extent.generation != prefix)
                {
                    why = "unexpected or duplicate terminal logits extent";
                    return false;
                }
                terminal_key = &extent;
                continue;
            }
            if (extent.kind == PagedKVSectionKind::RecordManifest && !part &&
                extent.namespace_id == ns && extent.generation == prefix)
                continue; // Read once, when a restarted server adopts the record.
            if (extent.kind == PagedKVSectionKind::RecurrentState && recurrent_ && !part &&
                extent.namespace_id == ns && extent.generation == prefix)
                continue; // restoreCheckpoint() reads and authenticates these.
            if (extent.kind != PagedKVSectionKind::AttentionPages || extent.layer < 0)
            {
                why = "restore requires typed layer extents (legacy untyped section)";
                return false;
            }
            if (extent.layer >= expected || extent.part != part)
            {
                why = "restore refused a segment with an unexpected layer/part identity ("
                    + std::to_string(extent.layer) + "/" + std::to_string(extent.part) + ")";
                return false;
            }
            if (slots[static_cast<std::size_t>(extent.layer)] != nullptr)
            {
                why = "restore refused a duplicate typed layer segment (" +
                    std::to_string(extent.layer) + ")";
                return false;
            }
            slots[static_cast<std::size_t>(extent.layer)] = &extent;
        }
        return true;
    };
    std::string typing_refusal;
    if (!place(rec->head_extents, head_by_layer, 0, typing_refusal) ||
        !place(rec->tail_extents, tail_by_layer, 1, typing_refusal))
    {
        if (refusal) *refusal = typing_refusal;
        return false;
    }
    for (int layer = 0; layer < expected; ++layer)
        if (head_by_layer[static_cast<std::size_t>(layer)] == nullptr)
        {
            if (refusal)
                *refusal = "restore missing typed head layer " + std::to_string(layer);
            return false;
        }
    if (!rec->tail_extents.empty())
        for (int layer = 0; layer < expected; ++layer)
            if (tail_by_layer[static_cast<std::size_t>(layer)] == nullptr)
            {
                if (refusal)
                    *refusal = "restore missing typed tail layer " + std::to_string(layer);
                return false;
            }
    // RESTORE-ON-DEMAND (S7): read only the extents that can contain the
    // requested visible boundary. A boundary inside the resident head rows
    // needs NO tail I/O at all; otherwise the tail is read and the import
    // trims to the visible count. The store verifies identity and digest,
    // and the binding enforces the ROUTE's trust/ancestry expectations
    // BEFORE a single byte is staged.
    std::vector<PagedKVArchive> archives;
    auto *store = instance_.diskStore();
    const std::size_t needed = max_visible_rows.value_or(
        static_cast<std::size_t>(rec->stored_rows));
    const bool skip_tail = !rec->tail_extents.empty() &&
        static_cast<std::size_t>(rec->resident_head_rows) >= needed;
    std::size_t bytes_read = 0;
    std::optional<PagedKVSection> terminal;
    if (vocab_ && terminal_key && needed == static_cast<std::size_t>(rec->stored_rows))
    {
        terminal = store->getSection(*terminal_key, refusal);
        if (!terminal || terminal->header().boundary != needed ||
            terminal->header().trust_domain != trust_domain_ ||
            terminal->header().ancestry_id != prefix || terminal->body().size() != vocab_ * sizeof(float))
        {
            if (refusal && refusal->empty()) *refusal = "missing or incompatible pooled terminal logits";
            return false;
        }
        bytes_read += terminal->body().size();
        if (sections_read) ++(*sections_read);
    }
    for (int layer_index = 0; layer_index < expected; ++layer_index)
    {
        const auto *head_key = head_by_layer[static_cast<std::size_t>(layer_index)];
        const auto *tail_key = rec->tail_extents.empty() ||
            skip_tail ? nullptr : tail_by_layer[static_cast<std::size_t>(layer_index)];
        std::string head_refusal, tail_refusal;
        auto head = store->get(*head_key, &head_refusal);
        if (!head)
        {
            if (refusal)
                *refusal = "head read-back refused at layer " +
                    std::to_string(layer_index) + ": " + head_refusal;
            return false;
        }
        if (sections_read) ++(*sections_read);
        bytes_read += head->payload().size();
        if (tail_key == nullptr)
        {
            // HEAD-ONLY READ for a hybrid (tail skipped on a stem): the head
            // extents must cover the requested visible boundary.
            if (!rec->tail_extents.empty())
            {
                if (static_cast<int>(head->meta().rows) < static_cast<int>(needed))
                {
                    if (refusal)
                        *refusal = "head-only restore boundary exceeds the resident head rows";
                    return false;
                }
            }
            else if (static_cast<int>(head->meta().rows) != rec->stored_rows)
            {
                // Whole-prefix head-only store: validate the stored count.
                if (refusal)
                    *refusal = "head-only restore row count disagrees with the record ("
                        + std::to_string(head->meta().rows) + " vs " +
                        std::to_string(rec->stored_rows) + ")";
                return false;
            }
            archives.push_back(std::move(*head));
            continue;
        }
        auto tail = store->get(*tail_key, &tail_refusal);
        if (!tail)
        {
            if (refusal)
                *refusal = "tail read-back refused at layer " +
                    std::to_string(layer_index) + ": " + tail_refusal;
            return false;
        }
        if (sections_read) ++(*sections_read);
        bytes_read += tail->payload().size();
        try
        {
            // Head + tail carry the SAME stamped provenance (concat refuses a
            // mismatch before merging).
            archives.push_back(head->concat(*tail));
        }
        catch (const std::exception &e)
        {
            if (refusal) *refusal = std::string("head+tail concat refused at layer ") +
                std::to_string(layer_index) + ": " + e.what();
            return false;
        }
    }
    if (!binding.importPrefix(archives, rec->trust_domain, rec->ancestry_id, max_visible_rows))
    {
        if (refusal)
            *refusal = "restored tail import refused (trust/ancestry or provenance gate)";
        return false;
    }
    // Publish only after every layer and the exact terminal row validated.
    if (terminal && !rec->terminal)
        if (auto row = takeTerminalRow())
        {
            std::memcpy(terminal_rows_.data() + *row * vocab_, terminal->body().data(), terminal->body().size());
            rec->terminal = std::move(row);
        }
    // §8.2/§8.4: the successful restore IS effective use — refresh the
    // lifetime receipt under the same ordered path (an expired entry gains
    // its class back; the value score/sequence advance with it).
    recordUse(rec->owner_key, start, requested);
    observeDisk(PrefixTierEvent::Read, bytes_read);
    PerfStatsCollector::addCounter("prefix_kv", "pooled_restore_bytes",
        static_cast<double>(bytes_read), "pooled_prefix", "cpu");
    PerfStatsCollector::addCounter("prefix_kv",
        skip_tail ? "pooled_restore_head_only" : "pooled_restore_full",
        1.0, "pooled_prefix", "cpu");

    // S7 read-only hit custody: the disk extents are the persistent tier.
    // A hit only READS them (zero puts, zero unlinks); the store keeps the
    // durable copy until the record is discarded/evicted by real pressure,
    // so a valid backing can never be unlinked by a serving hit.
    return true;
}
} // namespace llaminar2
