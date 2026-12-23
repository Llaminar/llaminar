/**
 * @file PooledPrefixCache.cpp
 * @brief Matching, release order and tier movement of cached prompts.
 */
#include "execution/prefix_cache/PooledPrefixCache.h"

#include "execution/prefix_cache/BlockHash.h"
#include "memory/CPUStorageRoot.h"
#include "utils/Logger.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <set>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
void count(const char *name, std::size_t value = 1)
{
    if (value) PerfStatsCollector::addCounter("prefix_kv", name, static_cast<double>(value), "pooled_prefix", "cpu");
}

/** @return Length of the common start of two token sequences. */
std::size_t commonPrefix(std::span<const std::int32_t> a, std::span<const std::int32_t> b)
{
    constexpr std::size_t kBlock = 1024;
    const auto size = std::min(a.size(), b.size());
    std::size_t at = 0;
    while (at + kBlock <= size && !std::memcmp(a.data() + at, b.data() + at, kBlock * sizeof(std::int32_t))) at += kBlock;
    while (at < size && a[at] == b[at]) ++at;
    return at;
}

/** @brief Position of the checkpoint at @p tokens, or where it belongs. */
template <typename Checkpoints>
auto checkpointAt(Checkpoints &checkpoints, int tokens)
{
    return std::lower_bound(checkpoints.begin(), checkpoints.end(), tokens,
        [](const auto &checkpoint, int value) { return checkpoint.tokens < value; });
}

RetentionEntryKey keyOf(std::uint64_t id) { return {0, id}; }

} // namespace

std::uint64_t PooledPrefixCache::wallSeconds() noexcept
{
    using namespace std::chrono;
    return static_cast<std::uint64_t>(duration_cast<seconds>(system_clock::now().time_since_epoch()).count());
}

PooledPrefixCache::PooledPrefixCache(PagedKVInstance &instance, std::size_t capacity, Clock clock)
    : instance_(instance), capacity_(capacity),
      page_tokens_(static_cast<std::size_t>(instance.table().tableGeometry().page_tokens)),
      clock_(clock), owner_(capacity), copies_(instance.pool().geometry().frames)
{
    if (!clock_ || !instance_.forwardSeatCount())
        throw std::invalid_argument("The prefix cache needs a clock and an instance with serving seats");
}

PooledPrefixCache::~PooledPrefixCache()
{
    store_.reset();
    if (ram_telemetry_) ram_telemetry_->publishUsage(0, 0);
    if (disk_telemetry_) disk_telemetry_->publishUsage(0, 0);
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

void PooledPrefixCache::bindTerminalRows(int vocab, std::size_t rows, DeviceId device,
    std::shared_ptr<PhysicalMemoryAuthority> authority)
{
    if (!entries_.empty() || store_ || vocab_ || vocab <= 0 || !rows || rows > SIZE_MAX / static_cast<std::size_t>(vocab))
        throw std::invalid_argument("Terminal rows need an unused cache, a vocabulary and at least one row");
    terminal_rows_ = CPUStorageRoot<float>(rows * static_cast<std::size_t>(vocab),
        PhysicalMemoryOwner::PrefixHostTier, device).allocate(std::move(authority));
    vocab_ = static_cast<std::size_t>(vocab);
    free_terminal_rows_.reserve(rows);
    for (std::size_t row = rows; row-- > 0;) free_terminal_rows_.push_back(row);
}

void PooledPrefixCache::bindRecurrent(CPUServingRecurrentStateBank &seats, std::size_t images, DeviceId device,
    std::shared_ptr<PhysicalMemoryAuthority> authority)
{
    if (!entries_.empty() || store_ || recurrent_ ||
        static_cast<std::size_t>(seats.attentionLayers()) != instance_.pool().geometry().layers)
        throw std::invalid_argument("Recurrent checkpoints need an unused cache with the same attention layers");
    recurrent_ = std::make_unique<PooledRecurrentCheckpointBank>(seats, images, device, std::move(authority));
}

void PooledPrefixCache::bindTelemetry(std::shared_ptr<PrefixCacheTierTelemetry> ram,
    std::shared_ptr<PrefixCacheTierTelemetry> disk)
{
    if (!entries_.empty() || store_ || ram_telemetry_ || disk_telemetry_)
        throw std::logic_error("Prefix cache telemetry binds once, before the first prompt");
    ram_telemetry_ = std::move(ram);
    disk_telemetry_ = std::move(disk);
    publishOccupancy();
}

void PooledPrefixCache::bindDisk(const PooledDiskTier &tier, std::uint64_t producer, std::function<void()> wakeup,
    std::chrono::milliseconds look_interval)
{
    if (!entries_.empty() || store_) throw std::logic_error("The disk tier binds once, before the first prompt");
    const auto &pool = instance_.pool().geometry();
    const auto &seat = instance_.forwardSeat(0);
    // Everything besides the program and the model that gives stored bytes their
    // meaning. The model artifact is part of the directory name.
    std::vector<std::uint64_t> layout{static_cast<std::uint64_t>(seat.format()), page_tokens_, pool.layers,
        pool.frame_bytes, static_cast<std::uint64_t>(seat.kvHeads()), static_cast<std::uint64_t>(seat.headDim())};
    if (recurrent_)
    {
        layout.push_back(recurrent_->imageBytes());
        for (const int layer : recurrent_->seats().attentionLayerIds()) layout.push_back(static_cast<std::uint64_t>(layer));
        for (const int layer : recurrent_->seats().recurrentLayerIds()) layout.push_back(static_cast<std::uint64_t>(layer));
    }
    store_ = std::make_unique<PooledPrefixStore>(PooledPrefixStore::Config{
        .directory = tier.directory,
        .quota = tier.quota_bytes,
        .page_bytes = pool.frame_bytes,
        .producer = producer,
        .layout = hashPrefixBytes(layout.data(), layout.size() * sizeof(layout.front())),
        .wakeup = std::move(wakeup),
        .look_interval = look_interval,
    });
    auto found = store_->takeFound();
    // Least recently used first: the retention order continues where the earlier server left it.
    const auto excess = found.size() - std::min(found.size(), capacity_);
    for (std::size_t i = 0; i < found.size(); ++i)
        if (i < excess) store_->erase(found[i].entry);
        else adopt(std::move(found[i]));
    syncShared();
    publishOccupancy();
}

void PooledPrefixCache::adopt(PooledPrefixStore::Found found)
{
    const auto &prompt = store_->prompt(found.entry);
    if (!fits(found.tokens.size(), prompt))
    {
        store_->erase(found.entry);
        return;
    }
    Entry entry;
    entry.id = next_id_++;
    entry.stored = found.entry;
    entry.content.tokens = std::move(found.tokens);
    entry.content.intent = prompt.intent;
    entry.content.used_seconds = prompt.used_seconds;
    for (const auto &checkpoint : prompt.checkpoints) entry.content.checkpoints.push_back({checkpoint.tokens, {}, true});
    if (!owner_.admit(keyOf(entry.id), entry.content.intent, entry.content.used_seconds, {}, /*live=*/false))
        throw std::logic_error("The prefix cache adopted more prompts than it admits");
    entries_.emplace(entry.id, std::move(entry));
}

bool PooledPrefixCache::fits(std::size_t tokens, const StoredPrompt &prompt) const
{
    bool fits = prompt.pages.size() == pagesFor(tokens) && prompt.checkpoints.empty() == !recurrent_ &&
        (!recurrent_ || recurrent_->capacity());
    for (std::size_t page = 0; fits && page < prompt.pages.size(); ++page)
        fits = prompt.pages[page]->bytes == pageBytes(std::min(page_tokens_, tokens - page * page_tokens_));
    for (const auto &checkpoint : prompt.checkpoints)
        fits = fits && checkpoint.state->bytes == recurrent_->imageBytes();
    return fits;
}

void PooledPrefixCache::syncShared()
{
    if (!store_ || shared_revision_ == store_->sharedRevision()) return;
    shared_revision_ = store_->sharedRevision();
    std::set<const SharedPrompt *> present, known;
    for (const auto &prompt : store_->shared()) present.insert(prompt.get());
    for (auto next = entries_.begin(); next != entries_.end();)
    {
        auto &entry = next++->second; // It may leave below.
        if (!entry.shared) continue;
        if (present.contains(entry.shared.get())) known.insert(entry.shared.get());
        else if (!entry.load) // A read in flight finds out by itself.
        {
            entry.shared.reset();
            if (!entry.stored) leaveDisk(entry);
        }
    }
    // They never displace an entry of this server.
    const auto room = capacity_ - std::min(capacity_, instance_.forwardSeatCount());
    for (const auto &prompt : store_->shared())
    {
        if (known.contains(prompt.get()) || !fits(prompt->tokens.size(), prompt->parts)) continue;
        const auto same = std::find_if(entries_.begin(), entries_.end(),
            [&](const auto &item) { return item.second.content.tokens == prompt->tokens; });
        if (same != entries_.end())
        {
            auto &entry = same->second;
            if (entry.onDisk() || entry.saving) continue;
            entry.shared = prompt;
            for (const auto &checkpoint : prompt->parts.checkpoints)
                if (const auto at = checkpointAt(entry.content.checkpoints, checkpoint.tokens);
                    at != entry.content.checkpoints.end() && at->tokens == checkpoint.tokens)
                    at->stored = true;
                else entry.content.checkpoints.insert(at, {checkpoint.tokens, {}, true});
            continue;
        }
        if (entries_.size() >= room) break;
        Entry entry;
        entry.id = next_id_++;
        entry.shared = prompt;
        entry.content.tokens = prompt->tokens;
        entry.content.intent = prompt->parts.intent;
        entry.content.used_seconds = prompt->parts.used_seconds;
        for (const auto &checkpoint : prompt->parts.checkpoints) entry.content.checkpoints.push_back({checkpoint.tokens, {}, true});
        if (!owner_.admit(keyOf(entry.id), entry.content.intent, entry.content.used_seconds, {}, /*live=*/false)) break;
        entries_.emplace(entry.id, std::move(entry));
    }
}

std::size_t PooledPrefixCache::storedBytes(const Entry &entry) const
{
    const auto &prompt = stored(entry);
    std::size_t bytes = prompt.terminal ? prompt.terminal->bytes : 0;
    for (const auto &page : prompt.pages) bytes += page->bytes;
    for (const auto &checkpoint : prompt.checkpoints) bytes += checkpoint.state->bytes;
    return bytes;
}

const StoredExtentRef &PooledPrefixCache::storedState(const Entry &entry, int tokens) const
{
    const auto &states = stored(entry).checkpoints;
    const auto at = checkpointAt(states, tokens);
    if (at == states.end() || at->tokens != tokens) throw std::logic_error("A cached prompt lost a stored recurrent state");
    return at->state;
}

template <typename Visit> bool PooledPrefixCache::visitVictims(Visit &&visit)
{
    for (const auto &key : owner_.selectVictims(now(), entries_.size()))
        if (auto *entry = this->entry(key.entry_id); entry && !entry->load && visit(*entry)) return true;
    return false;
}

std::vector<PooledPrefixCache::Entry *> PooledPrefixCache::victims()
{
    std::vector<Entry *> idle;
    (void)visitVictims([&](Entry &entry) { idle.push_back(&entry); return false; });
    return idle;
}

// ---------------------------------------------------------------------------
// Terminal rows and recurrent images
// ---------------------------------------------------------------------------

std::shared_ptr<const std::size_t> PooledPrefixCache::takeTerminalRow()
{
    if (free_terminal_rows_.empty())
        for (auto *entry : victims())
            if (entry->content.terminal && entry->content.terminal.use_count() == 1)
            {
                entry->content.terminal.reset();
                count("pooled_terminal_drops");
                break;
            }
    if (free_terminal_rows_.empty()) return {};
    auto owned = std::make_unique<const std::size_t>(free_terminal_rows_.back());
    free_terminal_rows_.pop_back(); // The deleter owns the row from here; the list has room for every row.
    return {owned.release(), [this](const std::size_t *row) {
        free_terminal_rows_.push_back(*row);
        delete row;
    }};
}

std::shared_ptr<const std::size_t> PooledPrefixCache::keepTerminal(std::span<const float> logits)
{
    if (!vocab_) return {};
    if (logits.size() != vocab_) throw std::invalid_argument("Terminal logits do not cover the vocabulary");
    auto row = takeTerminalRow();
    if (row) std::copy(logits.begin(), logits.end(), terminal_rows_.data() + *row * vocab_);
    return row;
}

std::span<const float> PooledPrefixCache::terminalRow(const std::shared_ptr<const std::size_t> &row) const noexcept
{
    if (!row) return {};
    return {terminal_rows_.data() + *row * vocab_, vocab_};
}

bool PooledPrefixCache::dropImage(bool clean, bool for_prompt_end)
{
    const auto idle = victims();
    // The state of a prompt end serves only the same prompt again, which the
    // page boundary before it also serves for less than one page of prefill.
    for (const bool prompt_end : {true, false})
    {
        if (!prompt_end && !clean && for_prompt_end) break;
        for (auto *entry : idle)
        {
            auto &checkpoints = entry->content.checkpoints;
            // Among page boundaries the shortest saves the least work.
            const auto victim = std::find_if(checkpoints.begin(), checkpoints.end(), [&](const auto &checkpoint) {
                return checkpoint.image && checkpoint.image.use_count() == 1 && (checkpoint.stored || !clean) &&
                    (static_cast<std::size_t>(checkpoint.tokens) == entry->content.tokens.size()) == prompt_end;
            });
            if (victim == checkpoints.end()) continue;
            if (victim->stored) victim->image.reset();
            else
            {
                checkpoints.erase(victim);
                count("pooled_checkpoint_drops");
                if (!entry->onDisk()) truncate(*entry);
            }
            return true;
        }
    }
    return false;
}

bool PooledPrefixCache::capture(PrefixContent &content, int tokens, int seat)
{
    if (!recurrent_ || !recurrent_->capacity()) return false;
    auto at = checkpointAt(content.checkpoints, tokens);
    if (at != content.checkpoints.end() && at->tokens == tokens && at->image) return true;
    const bool prompt_end = static_cast<std::size_t>(tokens) == content.tokens.size();
    auto image = recurrent_->capture(seat);
    if (!image && (dropImage(true, prompt_end) || dropImage(false, prompt_end))) image = recurrent_->capture(seat);
    if (!image && !prompt_end)
    {
        // Every image belongs to a running request. A later page boundary
        // replaces this request's own earlier one; the prompt end never takes
        // the boundary that the next turn needs.
        const auto own = std::find_if(content.checkpoints.begin(), content.checkpoints.end(), [&](const auto &checkpoint) {
            return checkpoint.tokens < tokens && !checkpoint.stored && checkpoint.image.use_count() == 1;
        });
        if (own != content.checkpoints.end())
        {
            content.checkpoints.erase(own);
            image = recurrent_->capture(seat);
        }
    }
    if (!image)
    {
        count("pooled_checkpoint_skips");
        return false;
    }
    at = checkpointAt(content.checkpoints, tokens);
    if (at != content.checkpoints.end() && at->tokens == tokens) at->image = std::move(image);
    else content.checkpoints.insert(at, {tokens, std::move(image), false});
    count("pooled_checkpoint_captures");
    return true;
}

void PooledPrefixCache::expectImages(std::size_t wanted)
{
    if (!store_ || !recurrent_) return;
    auto free = recurrent_->available();
    (void)visitVictims([&](Entry &entry) {
        if (free >= wanted) return true;
        std::size_t held = 0;
        for (const auto &checkpoint : entry.content.checkpoints)
            held += checkpoint.image && (entry.saving || checkpoint.image.use_count() == 1);
        if (held && (entry.onDisk() || entry.saving || (!entry.unsavable && save(entry)))) free += held;
        return false;
    });
}

PooledPrefixCache::Room PooledPrefixCache::imageRoom(const Entry &entry, PrefixMatch match)
{
    if (!recurrent_ || !match.rows || checkpointAt(entry.content.checkpoints, static_cast<int>(match.rows))->image ||
        recurrent_->available() || dropImage(true, false))
        return Room::Ready;
    if (store_ && visitVictims([&](Entry &idle) {
            const bool held = std::any_of(idle.content.checkpoints.begin(), idle.content.checkpoints.end(),
                [](const auto &checkpoint) { return checkpoint.image != nullptr; });
            return held && !idle.onDisk() && (idle.saving || (!idle.unsavable && save(idle)));
        }))
        return Room::Waiting;
    return dropImage(false, false) ? Room::Ready : Room::None;
}

// ---------------------------------------------------------------------------
// Index
// ---------------------------------------------------------------------------

PrefixMatch PooledPrefixCache::match(const PrefixContent &content, std::size_t available, bool terminal,
    std::span<const std::int32_t> prompt, bool resident_only) const
{
    const auto shared = std::min(commonPrefix(content.tokens, prompt), available);
    const auto boundary = [&](std::size_t limit) {
        if (!recurrent_) return limit;
        std::size_t rows = 0;
        for (const auto &checkpoint : content.checkpoints)
            if (static_cast<std::size_t>(checkpoint.tokens) <= limit && (checkpoint.image || !resident_only))
                rows = static_cast<std::size_t>(checkpoint.tokens);
        return rows;
    };
    if (terminal && shared == prompt.size() && shared == content.tokens.size() && boundary(shared) == shared)
        return {shared, true};
    // Without its logits the last token is computed again.
    return {boundary(std::min(shared, prompt.size() - 1)), false};
}

bool PooledPrefixCache::resident(const Entry &entry, PrefixMatch match) const
{
    if (match.rows > static_cast<std::size_t>(entry.residentRows()) || (match.exact && !entry.content.terminal)) return false;
    if (!recurrent_ || !match.rows) return true;
    const auto at = checkpointAt(entry.content.checkpoints, static_cast<int>(match.rows));
    return at != entry.content.checkpoints.end() && at->tokens == static_cast<int>(match.rows) && at->image;
}

PooledPrefixCache::Entry *PooledPrefixCache::find(std::span<const std::int32_t> prompt, PrefixMatch &best, bool resident_only)
{
    best = {};
    Entry *found = nullptr;
    for (auto &[id, entry] : entries_)
    {
        const auto candidate = resident_only
            ? match(entry.content, static_cast<std::size_t>(entry.residentRows()), entry.content.terminal != nullptr, prompt, true)
            : match(entry.content, entry.content.tokens.size(), entry.content.terminal || storedTerminal(entry), prompt, false);
        if (candidate.rows > best.rows || (found && candidate.rows == best.rows && candidate.rows &&
                                              !resident(*found, best) && resident(entry, candidate)))
        {
            best = candidate;
            found = &entry;
        }
    }
    return found;
}

PooledPrefixCache::Entry *PooledPrefixCache::entry(std::uint64_t id)
{
    const auto found = entries_.find(id);
    return found == entries_.end() ? nullptr : &found->second;
}

void PooledPrefixCache::use(Entry &entry, std::uint64_t start_seconds, RetentionIntent requested)
{
    // Requests end in any order; an older one never shortens a priority.
    start_seconds = std::max(start_seconds, entry.content.used_seconds);
    if (!owner_.refresh(keyOf(entry.id), start_seconds, requested))
        throw std::logic_error("A cached prompt has no retention record");
    entry.content.intent = owner_.peek(keyOf(entry.id)).value();
    entry.content.used_seconds = start_seconds;
    if (entry.stored) store_->touch(*entry.stored, entry.content.intent, start_seconds);
    count("pooled_refreshes");
}

void PooledPrefixCache::pin(Entry &entry)
{
    ++entry.pins;
    (void)owner_.setLive(keyOf(entry.id), true);
}

void PooledPrefixCache::unpin(std::uint64_t id)
{
    auto *entry = this->entry(id);
    if (entry && entry->pins && !--entry->pins) (void)owner_.setLive(keyOf(id), false);
}

bool PooledPrefixCache::reserve(std::size_t running)
{
    while (entries_.size() + running > capacity_)
    {
        const auto idle = victims();
        // An entry that only another server has costs nothing to forget.
        auto victim = std::find_if(idle.begin(), idle.end(),
            [](const Entry *entry) { return entry->shared && !entry->ram && !entry->stored; });
        if (victim == idle.end())
            victim = std::find_if(idle.begin(), idle.end(), [](const Entry *entry) { return !entry->saving; });
        if (victim == idle.end()) return false;
        remove(**victim);
    }
    return true;
}

void PooledPrefixCache::retain(PrefixContent content, const PooledKVBlockForward &seat)
{
    auto rows = content.tokens.size();
    std::optional<ResidentPrefix> backing;
    // The last page still belongs to the request when it is partly filled: it
    // needs a frame for its copy. Without one the prompt ends a page earlier.
    if (rows % page_tokens_ && makeRoom(1, /*suspended=*/false) == Room::Ready) backing = seat.retainResidentPrefix(static_cast<int>(rows));
    if (!backing && (rows -= rows % page_tokens_)) backing = seat.retainResidentPrefix(static_cast<int>(rows));
    if (backing && rows < content.tokens.size())
    {
        content.tokens.resize(rows);
        content.terminal.reset();
        std::erase_if(content.checkpoints, [&](const auto &c) { return static_cast<std::size_t>(c.tokens) > rows; });
    }
    if (!backing || (recurrent_ && content.checkpoints.empty()))
    {
        count("pooled_retain_skips");
        return;
    }
    auto ram = std::make_shared<const ResidentPrefix>(std::move(*backing));
    // The names that server certification looks for on every backend.
    PerfStatsCollector::addCounter("prefix_cache", "harvest_inserts", 1.0, "harvest", "cpu",
        {{"includes_hybrid_state", content.checkpoints.empty() ? "false" : "true"}, {"includes_mtp_state", "false"},
         {"terminal_logits", content.terminal ? "true" : "false"}});
    for (auto &[id, existing] : entries_)
        if (existing.content.tokens == content.tokens)
        {
            if (!existing.load && existing.residentRows() < ram->rows()) existing.ram = std::move(ram);
            if (!existing.content.terminal) existing.content.terminal = std::move(content.terminal);
            auto &known = existing.content.checkpoints;
            for (auto &checkpoint : content.checkpoints)
                if (const auto at = checkpointAt(known, checkpoint.tokens); at == known.end() || at->tokens != checkpoint.tokens)
                    known.insert(at, std::move(checkpoint));
                else if (!at->image)
                    at->image = std::move(checkpoint.image);
            use(existing, content.used_seconds, content.intent);
            return;
        }
    Entry entry;
    entry.id = next_id_++;
    entry.content = std::move(content);
    entry.ram = std::move(ram);
    if (!owner_.admit(keyOf(entry.id), entry.content.intent, entry.content.used_seconds, {}, /*live=*/false))
    {
        count("pooled_retain_skips");
        return;
    }
    entries_.emplace(entry.id, std::move(entry));
}

// ---------------------------------------------------------------------------
// Release
// ---------------------------------------------------------------------------

std::vector<std::uint32_t> PooledPrefixCache::frameReaders() const
{
    std::vector<std::uint32_t> readers(instance_.pool().geometry().frames);
    for (std::size_t slot = 0; slot < instance_.forwardSeatCount(); ++slot)
        if (const auto &live = instance_.forwardSeat(slot).publication(); live.live() && live.snapshot.valid())
            for (std::size_t page = 0; page < live.snapshot.pageCount(); ++page)
                readers[live.snapshot.pageAt(page)->frameIdentity().index] = kHeld;
    const auto read = [&](const ResidentPrefix &ram, bool held) {
        for (std::size_t page = 0; page < ram.framePages(); ++page)
        {
            auto &frame = readers[ram.frame(page).index];
            if (held) frame = kHeld;
            else if (frame != kHeld) ++frame;
        }
    };
    for (const auto &[id, entry] : entries_)
        if (entry.ram) read(*entry.ram, entry.pins || entry.load);
    for (const auto &request : suspended())
        if (request->ram) read(*request->ram, request->returning || !request->error.empty());
    return readers;
}

std::size_t PooledPrefixCache::idleFrames() const
{
    const auto readers = frameReaders();
    return static_cast<std::size_t>(std::count_if(readers.begin(), readers.end(),
        [](std::uint32_t count) { return count && count != kHeld; }));
}

PooledPrefixCache::Room PooledPrefixCache::makeRoom(std::size_t frames, bool suspended)
{
    const auto &pool = instance_.pool();
    if (pool.unprotectedFrames() >= frames) return Room::Ready;
    auto missing = frames - pool.unprotectedFrames();
    const auto readers = frameReaders();
    /** @brief A cached prompt or a suspended request that yields, and the pages it keeps in RAM. */
    struct Release
    {
        std::uint64_t id;
        std::shared_ptr<Suspended> request;
        std::shared_ptr<const ResidentPrefix> ram;
        std::size_t pages;
    };
    std::vector<Release> releases;
    const auto yield = [&](std::uint64_t id, std::shared_ptr<Suspended> request, std::shared_ptr<const ResidentPrefix> ram) {
        if (!missing || !ram) return;
        const auto pages = ram->framePages();
        releases.push_back({id, std::move(request), std::move(ram), pages});
        auto &own = releases.back();
        while (missing && own.pages)
        {
            const auto page = own.pages - 1;
            const auto frame = own.ram->frame(page).index;
            // Entries can share a frame only as the same page of the same prefix.
            const auto reads = [&](const Release &release) {
                return release.pages > page && release.ram->frame(page).index == frame;
            };
            if (static_cast<std::ptrdiff_t>(readers[frame]) != std::count_if(releases.begin(), releases.end(), reads))
                break; // A running request or an entry that ranks higher needs this page and all before it.
            for (auto &release : releases)
                if (reads(release)) release.pages = page;
            --missing;
        }
    };
    for (const auto *victim : victims()) yield(victim->id, nullptr, victim->ram);
    if (suspended)
        for (const auto &request : this->suspended())
            if (!request->returning && request->error.empty()) yield(0, request, request->ram);
    if (missing) return Room::None;
    bool waiting = false, released = false;
    for (auto &[id, request, ram, pages] : releases)
    {
        ram.reset();
        if (request)
        {
            const auto leaving = request->residentPages() - std::min(pages, request->residentPages());
            if (!leaving) continue;
            if (request->saving || save(request, pages))
            {
                waiting = true;
                continue;
            }
            std::optional<ResidentPrefix> head;
            if (pages && !(head = request->ram->firstPages(pages)))
                throw std::logic_error("The page table has no root for a suspended request");
            request->ram = head ? std::make_shared<const ResidentPrefix>(std::move(*head)) : nullptr;
            observeRam(PrefixTierEvent::Demotion, leaving * pool.geometry().frame_bytes);
            count("pooled_suspended_frames_demoted", leaving);
            released = true;
            continue;
        }
        auto *entry = this->entry(id); // Saving one entry can remove another.
        if (!entry || pages >= entry->residentPages()) continue;
        if (store_ && !entry->onDisk() && !entry->unsavable && (entry->saving || save(*entry)))
        {
            waiting = true; // Its pages leave when the caller asks again after the write.
            continue;
        }
        count("pooled_reclaim_records");
        cut(*entry, pages);
        released = true;
    }
    if (released) publishOccupancy();
    if (pool.unprotectedFrames() >= frames) return Room::Ready;
    // A write in flight can still hold frames of a request that went on meanwhile.
    return waiting || busy() ? Room::Waiting : Room::None;
}

void PooledPrefixCache::cut(Entry &entry, std::size_t pages)
{
    const auto &pool = instance_.pool();
    const auto free = pool.unprotectedFrames();
    const auto bytes = (entry.residentPages() - pages) * pool.geometry().frame_bytes;
    std::optional<ResidentPrefix> head;
    if (pages) head = entry.ram->firstPages(pages);
    entry.ram = head ? std::make_shared<const ResidentPrefix>(std::move(*head)) : nullptr;
    const bool stored = entry.onDisk();
    if (stored)
    {
        observeRam(PrefixTierEvent::Demotion, bytes);
        if (!std::exchange(entry.fresh_copy, false)) observeDisk(PrefixTierEvent::BackingReuse, bytes);
    }
    else
    {
        observeRam(PrefixTierEvent::Eviction, bytes);
        truncate(entry);
    }
    count(stored ? "pooled_reclaim_frames_demoted" : "pooled_reclaim_frames_dropped", pool.unprotectedFrames() - free);
}

void PooledPrefixCache::truncate(Entry &entry)
{
    auto &content = entry.content;
    std::size_t rows = static_cast<std::size_t>(entry.residentRows());
    if (recurrent_)
    {
        // Pages behind the last saved state cannot be used again.
        std::erase_if(content.checkpoints, [&](const auto &checkpoint) {
            return !checkpoint.image || static_cast<std::size_t>(checkpoint.tokens) > rows;
        });
        rows = content.checkpoints.empty() ? 0 : static_cast<std::size_t>(content.checkpoints.back().tokens);
        if (rows && pagesFor(rows) < entry.residentPages())
        {
            auto head = entry.ram->firstPages(pagesFor(rows));
            entry.ram = head ? std::make_shared<const ResidentPrefix>(std::move(*head)) : nullptr;
        }
    }
    if (!rows || !entry.ram)
    {
        remove(entry);
        return;
    }
    if (static_cast<std::size_t>(entry.residentRows()) < content.tokens.size())
    {
        content.tokens.resize(static_cast<std::size_t>(entry.residentRows()));
        content.terminal.reset();
    }
}

void PooledPrefixCache::dropStored(Entry &entry)
{
    observeDisk(PrefixTierEvent::Eviction, storedBytes(entry));
    store_->erase(*std::exchange(entry.stored, std::nullopt));
    if (!entry.shared) leaveDisk(entry);
}

void PooledPrefixCache::leaveDisk(Entry &entry)
{
    for (auto &checkpoint : entry.content.checkpoints) checkpoint.stored = false;
    std::erase_if(entry.content.checkpoints, [](const auto &checkpoint) { return !checkpoint.image; });
    truncate(entry);
}

void PooledPrefixCache::remove(Entry &entry)
{
    const auto id = entry.id;
    if (entry.ram) observeRam(PrefixTierEvent::Eviction, entry.residentPages() * instance_.pool().geometry().frame_bytes);
    if (entry.stored)
    {
        observeDisk(PrefixTierEvent::Eviction, storedBytes(entry));
        store_->erase(*entry.stored);
    }
    (void)owner_.remove(keyOf(id));
    entries_.erase(id);
}

// ---------------------------------------------------------------------------
// Disk
// ---------------------------------------------------------------------------

std::size_t PooledPrefixCache::pageBytes(std::size_t rows) const noexcept
{
    return instance_.pool().geometry().frame_bytes / page_tokens_ * rows;
}

StoredExtentRef PooledPrefixCache::copyOf(PhysicalPagePool::FrameHandle frame) const
{
    const auto &[generation, stored] = copies_[frame.index];
    return generation == frame.generation ? stored.lock() : nullptr;
}

void PooledPrefixCache::noteCopies(const ResidentPrefix &ram, const std::vector<StoredExtentRef> &pages)
{
    // A partly filled page is private to its entry, so only full ones are shared.
    for (std::size_t page = 0; page < static_cast<std::size_t>(ram.rows()) / page_tokens_; ++page)
        if (pages[page]) copies_[ram.frame(page).index] = {ram.frame(page).generation, pages[page]};
}

bool PooledPrefixCache::makeDiskRoom(std::size_t slots, const Entry *entry)
{
    // The files of stopped servers go before any prompt of this one.
    while (store_->freeSlots() < slots && store_->dropAbandonedFile()) {}
    const auto free = store_->freeSlots();
    if (free >= slots) return true;
    std::vector<Entry *> evicted;
    std::vector<std::uint32_t> erased;
    bool enough = false;
    for (auto *victim : victims())
    {
        if (enough || victim == entry) break; // Never at the cost of an entry that ranks higher.
        if (!victim->stored) continue;
        evicted.push_back(victim);
        erased.push_back(*victim->stored);
        enough = free + store_->slotsFreedBy(erased) >= slots;
    }
    if (!enough) return false;
    for (auto *victim : evicted) dropStored(*victim);
    count("pooled_disk_evictions", evicted.size());
    return true;
}

bool PooledPrefixCache::beingWritten(PhysicalPagePool::FrameHandle frame, std::size_t page, const Suspended *self) const
{
    const auto writes = [&](const std::shared_ptr<const ResidentPrefix> &ram) {
        return ram && page < ram->framePages() && ram->frame(page) == frame;
    };
    const auto requests = suspended();
    return std::any_of(entries_.begin(), entries_.end(),
               [&](const auto &item) { return item.second.saving && writes(item.second.ram); }) ||
        std::any_of(requests.begin(), requests.end(),
            [&](const auto &request) { return request.get() != self && request->saving && writes(request->ram); });
}

bool PooledPrefixCache::save(Entry &entry)
{
    /** @brief Keeps everything the write reads. */
    struct Saving
    {
        std::uint64_t id;
        PrefixContent content;
        std::shared_ptr<const ResidentPrefix> ram;
        std::uint32_t entry = 0;
        std::size_t bytes = 0;
    };
    auto saving = std::make_shared<Saving>();
    saving->id = entry.id;
    saving->content = entry.content;
    saving->ram = entry.ram;
    auto &content = saving->content;
    std::erase_if(content.checkpoints, [](const auto &checkpoint) { return !checkpoint.image; });
    if (recurrent_ && content.checkpoints.empty()) return false;

    // What is on disk for another entry is used again. Everything else needs slots.
    StoredPrompt prompt;
    prompt.tokens = content.tokens;
    prompt.intent = content.intent;
    prompt.used_seconds = content.used_seconds;
    std::size_t slots = 0, listed = 0;
    const auto need = [&](const StoredExtentRef &known, std::size_t bytes) {
        slots += known ? 0 : store_->slotsFor(bytes);
        listed += store_->slotsFor(bytes);
        saving->bytes += known ? 0 : bytes;
    };
    const auto rowsOf = [&](std::size_t page) { return std::min(page_tokens_, content.tokens.size() - page * page_tokens_); };
    for (std::size_t page = 0; page < saving->ram->framePages(); ++page)
        if (!copyOf(saving->ram->frame(page)) && beingWritten(saving->ram->frame(page), page, nullptr))
            return true; // That write brings a copy for this entry too. Its own turn comes then.
    for (std::size_t page = 0; page < saving->ram->framePages(); ++page)
        need(prompt.pages.emplace_back(copyOf(saving->ram->frame(page))), pageBytes(rowsOf(page)));
    if (content.terminal) need(nullptr, vocab_ * sizeof(float));
    for (const auto &checkpoint : content.checkpoints)
        need(prompt.checkpoints.emplace_back(checkpoint.tokens, checkpoint.image->stored.lock()).state, recurrent_->imageBytes());
    const auto extents = prompt.pages.size() + prompt.checkpoints.size() + (content.terminal ? 1 : 0);
    const auto manifest = PooledPrefixStore::manifestBytes(prompt.tokens.size(), prompt.checkpoints.size(), extents, listed);
    if (!makeDiskRoom(slots + store_->slotsFor(manifest), &entry)) return false;

    std::vector<PooledPrefixStore::Write> writes;
    const auto write = [&](std::vector<std::span<const std::byte>> source, std::size_t bytes) -> StoredExtentRef {
        return writes.emplace_back(store_->allocate(bytes), std::move(source)).extent;
    };
    for (std::size_t page = 0; page < prompt.pages.size(); ++page)
        if (!prompt.pages[page]) prompt.pages[page] = write(saving->ram->pageBytes(page), pageBytes(rowsOf(page)));
    if (content.terminal)
        prompt.terminal = write({std::as_bytes(terminalRow(content.terminal))}, vocab_ * sizeof(float));
    for (std::size_t i = 0; i < prompt.checkpoints.size(); ++i)
        if (auto &state = prompt.checkpoints[i].state; !state)
            state = write({recurrent_->bytes(content.checkpoints[i].image)}, recurrent_->imageBytes());

    const auto stored = store_->write(std::move(writes), std::move(prompt), [this, saving](const PooledPrefixStore::Outcome &outcome) {
        auto &entry = *this->entry(saving->id); // It cannot leave while it is being saved.
        entry.saving = false;
        if (!outcome.ok())
        {
            // The disk is optional. Running requests get the pages, and the
            // prompt is lost only when they really need them.
            entry.unsavable = true;
            LOG_WARN("[PooledPrefixCache] A cached prompt could not move to disk: " << outcome.error);
            count("pooled_disk_write_failures");
            return;
        }
        entry.stored = saving->entry;
        entry.fresh_copy = true;
        for (const auto &checkpoint : saving->content.checkpoints)
        {
            checkpoint.image->stored = storedState(entry, checkpoint.tokens);
            auto &known = entry.content.checkpoints;
            if (const auto at = checkpointAt(known, checkpoint.tokens); at != known.end() && at->tokens == checkpoint.tokens)
                at->stored = true;
            else known.insert(at, {checkpoint.tokens, {}, true}); // Its image left RAM during the write.
        }
        noteCopies(*saving->ram, this->stored(entry).pages);
        observeDisk(PrefixTierEvent::Write, saving->bytes);
        count("pooled_ram_evictions");
    });
    if (!stored) return false;
    saving->entry = *stored;
    entry.saving = true;
    return true;
}

std::size_t PooledPrefixCache::missingPages(const Entry &entry, PrefixMatch match) const noexcept
{
    const auto pages = pagesFor(match.rows);
    return pages - std::min(pages, entry.residentPages());
}

std::shared_ptr<PooledPrefixCache::Load> PooledPrefixCache::load(Entry &entry, PrefixMatch match)
{
    if (entry.load) return entry.load;
    if (!entry.onDisk()) throw std::logic_error("Only a stored prompt can be loaded");
    /** @brief The memory the read fills, invisible until it has finished. */
    struct Incoming
    {
        std::optional<PooledKVBlockForward::ResidentImport> pages;
        std::shared_ptr<const std::size_t> terminal;
        PrefixContent::Checkpoint checkpoint;
        std::size_t bytes = 0;
    };
    auto incoming = std::make_shared<Incoming>();
    std::vector<PooledPrefixStore::Read> reads;
    const auto read = [&](const StoredExtentRef &extent, std::vector<std::span<std::byte>> target) {
        incoming->bytes += extent->bytes;
        reads.push_back({extent, std::move(target)});
    };
    if (missingPages(entry, match))
    {
        const auto rows = std::min(pagesFor(match.rows) * page_tokens_, entry.content.tokens.size());
        incoming->pages = instance_.forwardSeat(0).importResident(entry.ram, static_cast<int>(rows));
        if (!incoming->pages) return {};
        for (auto page = incoming->pages->firstPage(); page < incoming->pages->endPage(); ++page)
            read(stored(entry).pages[page], incoming->pages->pageTarget(page));
    }
    if (match.exact && !entry.content.terminal)
    {
        incoming->terminal = takeTerminalRow();
        if (!incoming->terminal) return {};
        read(stored(entry).terminal, {std::as_writable_bytes(std::span(terminal_rows_.data() + *incoming->terminal * vocab_, vocab_))});
    }
    if (recurrent_ && match.rows)
        if (const auto at = checkpointAt(entry.content.checkpoints, static_cast<int>(match.rows)); !at->image)
        {
            incoming->checkpoint = {at->tokens, recurrent_->allocate(), true};
            if (!incoming->checkpoint.image) return {};
            read(storedState(entry, at->tokens), {recurrent_->target(incoming->checkpoint.image)});
        }
    auto load = std::make_shared<Load>();
    entry.load = load;
    const auto from = entry.stored ? nullptr : entry.shared;
    store_->read(std::move(reads), from, [this, id = entry.id, incoming, load, from](const PooledPrefixStore::Outcome &outcome) {
        load->finished = true;
        auto &entry = *this->entry(id); // It cannot leave while it is being read.
        entry.load.reset();
        if (!outcome.ok())
        {
            // The request that needed a damaged copy reports it. The next one
            // for the same prompt computes it again. A prompt that another
            // server removed was simply cached too long ago.
            load->gone = outcome.gone;
            load->error = outcome.error;
            if (!outcome.gone) LOG_WARN("[PooledPrefixCache] Dropped a cached prompt from disk: " << outcome.error);
            count(outcome.gone ? "pooled_shared_losses" : "pooled_damaged_discards");
            if (!from) return dropStored(entry);
            entry.shared.reset();
            if (!entry.stored) leaveDisk(entry);
            return;
        }
        if (incoming->pages)
        {
            auto ram = incoming->pages->commit();
            if (!ram) throw std::logic_error("The page table has no root for a loaded prompt");
            entry.ram = std::make_shared<const ResidentPrefix>(std::move(*ram));
            if (!from) noteCopies(*entry.ram, stored(entry).pages);
        }
        if (incoming->terminal) entry.content.terminal = std::move(incoming->terminal);
        if (auto &[tokens, image, on_disk] = incoming->checkpoint; image)
        {
            if (!from) image->stored = storedState(entry, tokens);
            checkpointAt(entry.content.checkpoints, tokens)->image = std::move(image);
        }
        observeDisk(PrefixTierEvent::Read, incoming->bytes);
        count("pooled_restore_bytes", incoming->bytes);
    });
    return load;
}

void PooledPrefixCache::persist()
{
    if (!store_) return;
    const auto stored = [&] {
        return std::count_if(entries_.begin(), entries_.end(), [](const auto &item) { return item.second.stored.has_value(); });
    };
    const auto before = stored();
    const auto ranked = owner_.selectVictims(now(), entries_.size());
    for (auto key = ranked.rbegin(); key != ranked.rend(); ++key)
        for (;;)
        {
            auto *entry = this->entry(key->entry_id);
            if (!entry || entry->onDisk() || entry->saving || entry->unsavable || !save(*entry) || entry->saving) break;
            wait(); // Another write brings some of its pages.
            (void)poll();
        }
    while (busy())
    {
        wait();
        (void)poll();
    }
    LOG_INFO("[PooledPrefixCache] " << stored() - before << " of " << entries_.size()
        << " cached prompts were only in RAM and are on disk now");
}

// ---------------------------------------------------------------------------
// Suspended requests
// ---------------------------------------------------------------------------

std::vector<std::shared_ptr<PooledPrefixCache::Suspended>> PooledPrefixCache::suspended() const
{
    std::vector<std::shared_ptr<Suspended>> requests;
    for (const auto &held : suspended_)
        if (auto request = held.lock()) requests.push_back(std::move(request));
    std::sort(requests.begin(), requests.end(), [](const auto &a, const auto &b) { return a->age > b->age; });
    return requests;
}

std::shared_ptr<PooledPrefixCache::Suspended> PooledPrefixCache::suspend(ResidentPrefix rows, std::uint64_t age,
    std::vector<StoredExtentRef> copies)
{
    auto request = std::make_shared<Suspended>();
    request->age = age;
    request->rows = rows.rows();
    request->page_tokens = rows.pageTokens();
    request->copies = std::move(copies);
    request->copies.resize(rows.framePages());
    request->ram = std::make_shared<const ResidentPrefix>(std::move(rows));
    std::erase_if(suspended_, [](const auto &held) { return held.expired(); });
    suspended_.push_back(request);
    return request;
}

bool PooledPrefixCache::save(const std::shared_ptr<Suspended> &request, std::size_t first)
{
    std::vector<PooledPrefixStore::Write> writes;
    std::vector<std::size_t> pages;
    std::size_t bytes = 0;
    bool waiting = false;
    for (std::size_t page = first; page < request->residentPages(); ++page)
    {
        const auto rows = std::min(page_tokens_, static_cast<std::size_t>(request->rows) - page * page_tokens_);
        // A page that somebody else has on disk needs no second copy.
        if (!request->copies[page] && rows == page_tokens_) request->copies[page] = copyOf(request->ram->frame(page));
        if (request->copies[page]) continue;
        if (beingWritten(request->ram->frame(page), page, request.get()))
        {
            waiting = true; // That write brings a copy for this request too.
            continue;
        }
        const auto size = pageBytes(rows);
        auto extent = store_->allocate(size, /*reserved=*/true);
        if (!extent) throw std::logic_error("A suspended request has no reserved disk space");
        writes.push_back({std::move(extent), request->ram->pageBytes(page)});
        pages.push_back(page);
        bytes += size;
    }
    if (writes.empty()) return waiting;
    std::vector<StoredExtentRef> extents;
    for (const auto &write : writes) extents.push_back(write.extent);
    request->saving = pages.size();
    store_->write(std::move(writes), [this, held = std::weak_ptr(request), ram = request->ram, pages = std::move(pages),
                                         extents = std::move(extents), bytes](const PooledPrefixStore::Outcome &outcome) {
        const auto request = held.lock();
        if (!request) return; // It has continued or ended meanwhile.
        request->saving = 0;
        if (!outcome.ok())
        {
            // Older requests need its frames, and there is no other way to free them.
            request->error = "a suspended request could not move to disk: " + outcome.error;
            count("pooled_disk_write_failures");
            return;
        }
        for (std::size_t i = 0; i < pages.size(); ++i)
        {
            request->copies[pages[i]] = extents[i];
            if (const auto frame = ram->frame(pages[i]); (pages[i] + 1) * page_tokens_ <= static_cast<std::size_t>(request->rows))
                copies_[frame.index] = {frame.generation, extents[i]};
        }
        observeDisk(PrefixTierEvent::Write, bytes);
    });
    return true;
}

bool PooledPrefixCache::load(const std::shared_ptr<Suspended> &request)
{
    auto load = std::make_shared<Load>();
    if (!request->missingPages())
    {
        load->finished = true;
        request->load = std::move(load);
        return true;
    }
    auto incoming = instance_.forwardSeat(0).importResident(request->ram, request->rows);
    if (!incoming) return false;
    const auto pages = std::make_shared<PooledKVBlockForward::ResidentImport>(std::move(*incoming));
    std::vector<PooledPrefixStore::Read> reads;
    std::size_t bytes = 0;
    for (auto page = pages->firstPage(); page < pages->endPage(); ++page)
    {
        bytes += request->copies[page]->bytes;
        reads.push_back({request->copies[page], pages->pageTarget(page)});
    }
    request->load = load;
    store_->read(std::move(reads), nullptr, [this, held = std::weak_ptr(request), pages, load, bytes](const PooledPrefixStore::Outcome &outcome) {
        load->finished = true;
        const auto request = held.lock();
        if (!request) return; // It has ended meanwhile.
        if (!outcome.ok())
        {
            request->error = "a suspended request lost its pages on disk: " + outcome.error;
            count("pooled_damaged_discards");
            return;
        }
        auto ram = pages->commit();
        if (!ram) throw std::logic_error("The page table has no root for a returning request");
        request->ram = std::make_shared<const ResidentPrefix>(std::move(*ram));
        noteCopies(*request->ram, request->copies);
        observeDisk(PrefixTierEvent::Read, bytes);
        count("pooled_restore_bytes", bytes);
    });
    return true;
}

void PooledPrefixCache::shareResident(Suspended &request) const
{
    // Equal copies on disk prove equal content. Only full pages are shared,
    // from the first one on.
    const auto full = static_cast<std::size_t>(request.rows) / page_tokens_;
    auto most = request.residentPages();
    std::optional<ResidentPrefix> head;
    const auto consider = [&](std::size_t pages, const auto &frame, const auto &take) {
        std::size_t page = 0;
        while (page < std::min(full, pages) && ((page < request.residentPages() && request.ram->frame(page) == frame(page)) ||
                   (request.copies[page] && copyOf(frame(page)) == request.copies[page])))
            ++page;
        if (page <= most) return;
        if (auto shared = take(page))
        {
            head = std::move(shared);
            most = page;
        }
    };
    const auto from = [&](const std::shared_ptr<const ResidentPrefix> &ram) {
        if (ram) consider(ram->framePages(), [&](auto page) { return ram->frame(page); }, [&](auto pages) { return ram->firstPages(pages); });
    };
    for (const auto &[id, entry] : entries_) from(entry.ram);
    for (const auto &other : suspended())
        if (other.get() != &request) from(other->ram);
    for (std::size_t slot = 0; slot < instance_.forwardSeatCount(); ++slot)
        if (const auto &seat = instance_.forwardSeat(slot); seat.publication().live() && seat.publication().snapshot.valid())
            consider(seat.publication().snapshot.pageCount(),
                [&](auto page) { return seat.publication().snapshot.pageAt(page)->frameIdentity(); },
                [&](auto pages) { return seat.retainResidentPrefix(static_cast<int>(pages * page_tokens_)); });
    if (head) request.ram = std::make_shared<const ResidentPrefix>(std::move(*head));
}

std::size_t PooledPrefixCache::framesToReturn(const Suspended &request) const
{
    const auto readers = frameReaders();
    auto frames = request.missingPages();
    for (std::size_t page = 0; page < request.residentPages(); ++page)
        frames += readers[request.ram->frame(page).index] != kHeld;
    return frames;
}

bool PooledPrefixCache::canReserveDisk(std::size_t pages)
{
    if (!store_) return !pages;
    if (pages <= store_->freeSlots() + store_->reserved()) return true;
    std::vector<std::uint32_t> idle;
    for (const auto *entry : victims())
        if (entry->stored) idle.push_back(*entry->stored);
    return pages <= store_->reservable(idle);
}

bool PooledPrefixCache::reserveDisk(std::size_t pages)
{
    if (!store_) return !pages;
    if (pages > store_->reserved() && !makeDiskRoom(pages - store_->reserved(), nullptr)) return false;
    return store_->reserve(pages);
}

bool PooledPrefixCache::poll()
{
    if (!store_) return false;
    const bool finished = store_->poll();
    syncShared();
    if (!finished) return false;
    publishOccupancy();
    return true;
}

// ---------------------------------------------------------------------------
// Observation
// ---------------------------------------------------------------------------

void PooledPrefixCache::observeRam(PrefixTierEvent event, std::size_t bytes) const
{
    if (ram_telemetry_ && bytes) ram_telemetry_->record(event, bytes);
}

void PooledPrefixCache::observeDisk(PrefixTierEvent event, std::size_t bytes) const
{
    if (disk_telemetry_ && bytes) disk_telemetry_->record(event, bytes);
}

void PooledPrefixCache::publishOccupancy()
{
    if (ram_telemetry_)
    {
        std::vector<bool> cached(instance_.pool().geometry().frames);
        std::size_t prompts = 0;
        for (const auto &[id, entry] : entries_)
        {
            prompts += entry.ram != nullptr;
            for (std::size_t page = 0; page < entry.residentPages(); ++page) cached[entry.ram->frame(page).index] = true;
        }
        const auto pages = static_cast<std::size_t>(std::count(cached.begin(), cached.end(), true));
        const auto rows = vocab_ ? terminal_rows_.size() / vocab_ - free_terminal_rows_.size() : 0;
        const auto images = recurrent_ ? (recurrent_->capacity() - recurrent_->available()) * recurrent_->imageBytes() : 0;
        ram_telemetry_->publishUsage(
            pages * instance_.pool().geometry().frame_bytes + rows * vocab_ * sizeof(float) + images, prompts);
    }
    if (disk_telemetry_ && store_)
        disk_telemetry_->publishUsage(store_->usedBytes(), static_cast<std::size_t>(std::count_if(
            entries_.begin(), entries_.end(), [](const auto &item) { return item.second.stored.has_value(); })));
}
} // namespace llaminar2
