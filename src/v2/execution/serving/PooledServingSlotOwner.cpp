/**
 * @file PooledServingSlotOwner.cpp
 * @brief Seat lifecycle, prefix attachment and the completion plan of pooled serving.
 */
#include "execution/serving/PooledServingSlotOwner.h"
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
/** @brief One frame of the pool: index and incarnation. */
using FrameKey = std::pair<std::size_t, std::uint64_t>;

FrameKey keyOf(PhysicalPagePool::FrameHandle frame) { return {frame.index, frame.generation}; }

std::vector<FrameKey> seatFrames(const PooledKVBlockForward &seat)
{
    std::vector<FrameKey> frames;
    const auto &snapshot = seat.publication().snapshot;
    if (!seat.publication().live() || !snapshot.valid()) return frames;
    frames.reserve(snapshot.pageCount());
    for (std::size_t page = 0; page < snapshot.pageCount(); ++page)
        frames.push_back(keyOf(snapshot.pageAt(page)->frameIdentity()));
    std::sort(frames.begin(), frames.end());
    frames.erase(std::unique(frames.begin(), frames.end()), frames.end());
    return frames;
}

void count(const char *name, std::size_t value = 1)
{
    PerfStatsCollector::addCounter("prefix_kv", name, static_cast<double>(value), "pooled_prefix", "cpu");
}
} // namespace

PooledServingSlotOwner::PooledServingSlotOwner(PagedKVInstance &instance, int slots, std::size_t prompts,
    PooledPrefixReuse reuse, PagedKVInstance *shifted, PooledPrefixCache::Clock clock)
    : histories_(instance, shifted), slots_(slots),
      page_tokens_(static_cast<std::size_t>(instance.table().tableGeometry().page_tokens)), reuse_(reuse)
{
    if (slots_ <= 0 || static_cast<std::size_t>(slots_) > histories_.seats() ||
        prompts < static_cast<std::size_t>(slots_))
        throw std::invalid_argument("Pooled serving needs one admitted seat and prompt per slot");
    const auto &main = instance.table().tableGeometry();
    if (main.role != PagedKVPageRole::Main)
        throw std::invalid_argument("Pooled serving needs an instance for the main history");
    if (shifted)
    {
        const auto &history = shifted->table().tableGeometry();
        if (static_cast<std::size_t>(slots_) > shifted->forwardSeatCount() || history.role != PagedKVPageRole::Shifted ||
            history.format != main.format || history.page_tokens != main.page_tokens ||
            shifted->pool().geometry().frames < instance.pool().geometry().frames)
            throw std::invalid_argument("Pooled MTP needs a shifted instance with the same codec, page size and seats "
                                        "and at least as many pages");
    }
    cache_ = std::make_unique<PooledPrefixCache>(histories_, prompts, clock);
    seats_.resize(static_cast<std::size_t>(slots_));
}

void PooledServingSlotOwner::bindMTP(CPUServingMTPState &state)
{
    if (!histories_.mtp() || state.geometry().seats < slots_)
        throw std::invalid_argument("Waiting hidden states belong to the seats of a pool with a shifted history");
    mtp_state_ = &state;
    if (state.geometry().zeroStart())
    {
        histories_.setZeroStart();
        cache_->setZeroStart();
    }
}

void PooledServingSlotOwner::bindRecurrent(IServingSeatState &seats, std::size_t images, DeviceId device,
    std::shared_ptr<PhysicalMemoryAuthority> authority)
{
    if (reuse_ != PooledPrefixReuse::Enabled || seats.seats() < slots_)
        throw std::invalid_argument("Recurrent prefix reuse needs every serving seat");
    cache_->bindRecurrent(seats, images, device, std::move(authority));
    recurrent_ = &seats;
}

PooledKVBlockForward *PooledServingSlotOwner::bindingFor(int slot) const noexcept
{
    if (slot < 0 || slot >= slots_) return nullptr;
    auto &seat = histories_.seat(static_cast<std::size_t>(slot));
    return seat.requestId() ? &seat : nullptr;
}

PooledKVBlockForward *PooledServingSlotOwner::shiftedBindingFor(int slot) const noexcept
{
    if (!histories_.mtp() || slot < 0 || slot >= slots_) return nullptr;
    auto *seat = histories_.shiftedSeat(static_cast<std::size_t>(slot));
    return seat->requestId() ? seat : nullptr;
}

// ---------------------------------------------------------------------------
// Completion plan
// ---------------------------------------------------------------------------

/** @return Frames that a returning request needs besides its pages: a partly used last page is copied. */
static std::size_t copiesLastPage(const PooledPrefixCache::Suspended &request)
{
    return request.copies.size() * static_cast<std::size_t>(request.page_tokens) != static_cast<std::size_t>(request.rows.main);
}

PooledServingSlotOwner::PoolState PooledServingSlotOwner::poolState() const
{
    PoolState state;
    for (int slot = 0; slot < slots_; ++slot)
    {
        const auto *binding = bindingFor(slot);
        const auto &seat = seats_[static_cast<std::size_t>(slot)];
        if (!binding || seat.peak_rows <= 0) continue;
        const auto &suspended = seat.suspended;
        if (suspended && !suspended->returning)
        {
            if (suspended->error.empty()) state.unsaved += suspended->unsavedPages();
            continue; // It holds nothing that cannot be given back, or it is about to end.
        }
        Running request{.slot = slot, .age = seat.age, .growth = binding->growthFramesTo(seat.peak_rows)};
        if (suspended)
        {
            request.arriving = suspended->load ? suspended->missingPages() : 0;
            request.growth -= std::min(request.growth, suspended->residentPages() + request.arriving);
            request.growth += copiesLastPage(*suspended);
            request.unsaved = suspended->unsavedPages();
            for (std::size_t page = 0; page < suspended->residentPages(); ++page)
                request.frames.push_back(keyOf(suspended->ram->frame(page).main));
        }
        else
        {
            // A prefix that is being read already has its frames.
            request.arriving = seat.loading_frames;
            request.growth -= std::min(request.growth, seat.loading_pages);
            request.frames = seatFrames(*binding);
            const auto saved = seat.copies.size() - static_cast<std::size_t>(std::count(seat.copies.begin(), seat.copies.end(), nullptr));
            request.unsaved = request.frames.size() + seat.loading_pages - saved;
        }
        for (const auto &frame : request.frames) ++state.readers[frame];
        state.running.push_back(std::move(request));
    }
    std::sort(state.running.begin(), state.running.end(), [](const auto &a, const auto &b) { return a.age < b.age; });
    state.available = pool().unprotectedFrames() + cache_->idleFrames();
    return state;
}

std::optional<PooledServingSlotOwner::CompletionPlan> PooledServingSlotOwner::completionPlan(const PoolState &state,
    std::span<const Take> takes) const
{
    auto readers = state.readers;
    auto available = state.available;
    CompletionPlan plan{.disk_pages = state.unsaved};
    std::vector<PooledPlanEntry> entries;
    std::vector<Take> taken(state.running.size());
    std::size_t taking = 0;
    for (std::size_t i = 0; i < state.running.size(); ++i)
    {
        const auto &request = state.running[i];
        for (const auto &take : takes)
            if (take.slot == request.slot)
            {
                taken[i].frames += take.frames;
                taken[i].covered += take.covered;
                taken[i].unsaved += take.unsaved;
            }
        taking += taken[i].frames;
        // A frame returns with a request only when no other running request reads it.
        const auto own = std::count_if(request.frames.begin(), request.frames.end(),
            [&](const Frame &frame) { return readers.at(frame) == 1; });
        entries.push_back({request.slot, request.growth - std::min(request.growth, taken[i].covered),
            static_cast<std::size_t>(own) + request.arriving + taken[i].frames});
    }
    const auto finishes = [&] {
        auto order = entries;
        return taking + pooledPlanRequiredFrames(order) <= available;
    };
    if (finishes()) return plan;
    if (!cache_->disk()) return std::nullopt;
    // The youngest requests can move out, one after another, as far as the disk
    // has room for them. They continue when the older ones have finished. The
    // oldest never moves, so that there is always one that finishes.
    while (entries.size() > 1)
    {
        const auto i = entries.size() - 1;
        for (const auto &frame : state.running[i].frames) available += --readers.at(frame) == 0;
        available += state.running[i].arriving + taken[i].frames;
        plan.disk_pages += state.running[i].unsaved + taken[i].unsaved;
        ++plan.suspends;
        entries.pop_back();
        if (!cache_->canReserveDisk(plan.disk_pages)) return std::nullopt;
        if (finishes()) return plan;
    }
    return std::nullopt;
}

bool PooledServingSlotOwner::mayTake(const Take &take)
{
    const auto plan = completionPlan(poolState(), std::span(&take, 1));
    return plan && (!cache_->disk() || cache_->reserveDisk(plan->disk_pages));
}

std::size_t PooledServingSlotOwner::nextFrames(int slot) const
{
    const auto *binding = bindingFor(slot);
    const auto &seat = seats_[static_cast<std::size_t>(slot)];
    const auto have = seat.suspended ? seat.suspended->copies.size() : seat.loading_pages;
    const auto prompt = binding->growthFramesTo(static_cast<int>(seat.content.tokens.size()));
    return std::min(prompt - std::min(prompt, have) + 1, binding->growthFramesTo(seat.peak_rows));
}

bool PooledServingSlotOwner::holdsPages(int slot) const
{
    const auto *binding = bindingFor(slot);
    const auto &seat = seats_[static_cast<std::size_t>(slot)];
    return binding && (binding->position() || seat.loading_pages || (seat.suspended && seat.suspended->returning));
}

int PooledServingSlotOwner::oldestSuspended() const
{
    int oldest = -1;
    for (int slot = 0; slot < slots_; ++slot)
        if (const auto &seat = seats_[static_cast<std::size_t>(slot)];
            seat.suspended && (oldest < 0 || seat.age < seats_[static_cast<std::size_t>(oldest)].age))
            oldest = slot;
    return oldest;
}

bool PooledServingSlotOwner::waitsBehindSuspended(int slot) const
{
    const int first = oldestSuspended();
    return first >= 0 && seats_[static_cast<std::size_t>(first)].age < seats_[static_cast<std::size_t>(slot)].age;
}

PooledAdmission PooledServingSlotOwner::admissionVerdict(int prompt_rows, int peak_rows, std::string &reason)
{
    reason.clear();
    if (prompt_rows <= 0 || peak_rows < prompt_rows)
    {
        reason = "pooled admission requires a prompt and a peak that covers it";
        return PooledAdmission::Refuse;
    }
    // One private copy of a partly used page can follow a prefix hit.
    const auto pages = [&](int rows) { return (static_cast<std::size_t>(rows) + page_tokens_ - 1) / page_tokens_; };
    const auto growth = pages(peak_rows) + 1;
    const auto frames = pool().geometry().frames;
    if (growth > frames)
    {
        reason = "the request can reach " + std::to_string(peak_rows) + " KV rows (" + std::to_string(growth) +
            " pages), more than the whole pool of " + std::to_string(frames) + " pages";
        return PooledAdmission::Refuse;
    }
    if (oldestSuspended() >= 0)
    {
        reason = "a suspended request continues first";
        return PooledAdmission::Wait;
    }
    auto state = poolState();
    state.running.push_back({.age = admissions_ + 1, .growth = growth});
    const auto prompt = std::min(pages(prompt_rows) + 1, growth);
    const Take take{-1, prompt, prompt, prompt};
    if (const auto plan = completionPlan(state, {}); plan && !plan->suspends) return PooledAdmission::Admit;
    if (completionPlan(state, std::span(&take, 1)))
    {
        // It only runs beside the others while some of them can move out. Start
        // it when that is not needed at once.
        auto soon = prompt;
        for (int slot = 0; slot < slots_; ++slot)
            if (bindingFor(slot)) soon += nextFrames(slot);
        if (soon <= state.available) return PooledAdmission::Admit;
    }
    reason = "the pool cannot finish every running request with this one added: it can reach " + std::to_string(growth) +
        " pages, and " + std::to_string(state.available) + " of " + std::to_string(frames) + " are available";
    return PooledAdmission::Wait;
}

PooledPrefixCache::Room PooledServingSlotOwner::makeRoom(std::size_t frames, int slot)
{
    using Room = PooledPrefixCache::Room;
    for (;;)
    {
        const auto room = cache_->makeRoom(frames);
        if (room != Room::None) return room;
        // Everything idle is not enough. The youngest request yields to an older one.
        int youngest = -1;
        for (int other = 0; other < slots_; ++other)
            if (holdsPages(other) && (youngest < 0 ||
                    seats_[static_cast<std::size_t>(other)].age > seats_[static_cast<std::size_t>(youngest)].age))
                youngest = other;
        if (youngest < 0 || seats_[static_cast<std::size_t>(youngest)].age <= seats_[static_cast<std::size_t>(slot)].age)
        {
            count("pooled_reclaim_shortfalls");
            return Room::None;
        }
        auto &seat = seats_[static_cast<std::size_t>(youngest)];
        if (seat.loading_pages || (seat.suspended && seat.suspended->load && !seat.suspended->load->finished))
            return Room::Waiting; // Its read has to end first.
        if (seat.suspended)
        {
            seat.suspended->returning = false;
            seat.suspended->load.reset();
        }
        else suspend(youngest);
    }
}

void PooledServingSlotOwner::suspend(int slot)
{
    auto &seat = seats_[static_cast<std::size_t>(slot)];
    seat.suspended = cache_->suspend(histories_.detach(static_cast<std::size_t>(slot)), seat.age,
        std::exchange(seat.copies, {}));
    ++suspensions_;
    count("pooled_suspensions");
}

bool PooledServingSlotOwner::dropCopies()
{
    bool dropped = false;
    for (auto &seat : seats_)
    {
        dropped |= std::any_of(seat.copies.begin(), seat.copies.end(), [](const auto &copy) { return copy != nullptr; });
        seat.copies.clear();
    }
    return dropped;
}

void PooledServingSlotOwner::returnSuspended()
{
    for (int slot; (slot = oldestSuspended()) >= 0;)
    {
        auto &seat = seats_[static_cast<std::size_t>(slot)];
        auto &request = *seat.suspended;
        const auto copied = copiesLastPage(request);
        if (!request.error.empty()) return; // The session ends it.
        if (!request.returning) cache_->shareResident(request);
        const auto missing = request.missingPages();
        if (!request.returning)
        {
            // Beside older requests it returns only when all of them can go on
            // for a while. Otherwise it would soon have to leave again.
            auto needed = cache_->framesToReturn(request) + copied;
            bool beside = false;
            for (int other = 0; other < slots_; ++other)
                if (other != slot && holdsPages(other))
                {
                    needed += nextFrames(other);
                    beside = true;
                }
            if (beside) needed += nextFrames(slot);
            if (needed > pool().unprotectedFrames() + cache_->idleFrames()) return;
            request.returning = true;
            if (!mayTake({slot, missing, missing, 0}))
            {
                request.returning = false;
                return;
            }
        }
        // Its pages stay held while the frames for the others are on their way.
        if (!request.load &&
            (cache_->makeRoom(missing + copied) != PooledPrefixCache::Room::Ready || !cache_->load(seat.suspended)))
            return;
        if (!request.load->finished || !request.error.empty()) return;
        if (cache_->makeRoom(copied) != PooledPrefixCache::Room::Ready) return;
        if (!histories_.attach(static_cast<std::size_t>(slot), *request.ram, request.rows))
            throw std::logic_error("A suspended request does not fit its seat");
        // Full pages never change again. Their copies stay valid for the next time.
        seat.copies = std::move(request.copies);
        seat.copies.resize(histories_.wholePages(request.rows));
        seat.suspended.reset();
        count("pooled_returns");
    }
}

std::vector<std::size_t> PooledServingSlotOwner::planStep(const std::vector<int> &slots,
    const std::vector<std::vector<int>> &rows)
{
    std::vector<std::size_t> run;
    std::vector<std::size_t> fresh(slots.size());
    if (slots.size() == rows.size()) returnSuspended();
    for (std::size_t i = 0; i < slots.size(); ++i)
    {
        const auto *binding = bindingFor(slots[i]);
        if (binding && slots.size() == rows.size())
        {
            if (seats_[static_cast<std::size_t>(slots[i])].suspended || waitsBehindSuspended(slots[i])) continue;
            if (!rows[i].empty()) fresh[i] = binding->freshFramesFor(static_cast<int>(rows[i].size()));
        }
        run.push_back(i); // The forward refuses a malformed step itself.
    }
    if (std::all_of(run.begin(), run.end(), [&](std::size_t index) { return !fresh[index]; })) return run;

    auto state = poolState();
    CompletionPlan plan;
    const auto feasible = [&](const std::vector<std::size_t> &chosen) {
        std::vector<Take> takes;
        for (const auto index : chosen) takes.push_back({slots[index], fresh[index], fresh[index], fresh[index]});
        const auto found = completionPlan(state, takes);
        if (found) plan = *found;
        return found.has_value();
    };
    bool all = feasible(run);
    if (!all && dropCopies())
    {
        state = poolState(); // Those copies took disk space from requests that need it more.
        all = feasible(run);
    }
    if (!all)
    {
        const auto growthOf = [&](std::size_t index) {
            for (const auto &request : state.running)
                if (request.slot == slots[index]) return request.growth;
            return std::size_t{0};
        };
        auto order = std::exchange(run, {});
        std::stable_sort(order.begin(), order.end(),
            [&](std::size_t a, std::size_t b) { return growthOf(a) < growthOf(b); });
        for (const auto index : order)
        {
            run.push_back(index);
            if (!feasible(run)) run.pop_back();
        }
        count("pooled_plan_held_rows", order.size() - run.size());
        if (run.empty() || !feasible(run)) return {};
    }
    if (cache_->disk() && !cache_->reserveDisk(plan.disk_pages)) return {}; // Prompts are still moving there.
    if (!plan.suspends) (void)dropCopies(); // Cached prompts can use the space.

    // Older requests go first. What one of them waits for is not given to a younger one.
    std::sort(run.begin(), run.end(), [&](std::size_t a, std::size_t b) {
        const auto age = [&](std::size_t index) { return bindingFor(slots[index]) ? seats_[static_cast<std::size_t>(slots[index])].age : 0; };
        return age(a) < age(b);
    });
    std::vector<std::size_t> ready;
    std::size_t needed = 0;
    bool waiting = false;
    for (const auto index : run)
    {
        if (bindingFor(slots[index]) && suspended(slots[index])) continue; // It has just made room for an older one.
        if (fresh[index])
        {
            waiting = waiting || makeRoom(needed + fresh[index], slots[index]) != PooledPrefixCache::Room::Ready;
            if (waiting) continue;
            needed += fresh[index];
        }
        ready.push_back(index);
    }
    std::sort(ready.begin(), ready.end());
    return ready;
}

bool PooledServingSlotOwner::hasRoom(const std::vector<int> &slots, const std::vector<std::vector<int>> &rows,
    std::string &error) const
{
    std::size_t needed = 0;
    for (std::size_t i = 0; i < std::min(slots.size(), rows.size()); ++i)
        if (const auto *binding = bindingFor(slots[i]); binding && !rows[i].empty())
            needed += binding->freshFramesFor(static_cast<int>(rows[i].size()));
    const auto free = pool().unprotectedFrames();
    if (needed <= free) return true;
    error = "the paged KV pool has " + std::to_string(free) + " free pages for a step that needs " + std::to_string(needed);
    return false;
}

// ---------------------------------------------------------------------------
// Seats
// ---------------------------------------------------------------------------

PooledCheckpointPolicy PooledServingSlotOwner::checkpointPolicy() const noexcept
{
    return {static_cast<int>(page_tokens_), cache_->terminalEnabled(), histories_.pairsNeedSuccessor()};
}

void PooledServingSlotOwner::close(int slot) noexcept
{
    auto &seat = seats_[static_cast<std::size_t>(slot)];
    if (seat.source) cache_->unpin(seat.source);
    histories_.clear(static_cast<std::size_t>(slot));
    seat = {};
    for (int other = 0; other < slots_; ++other)
        if (bindingFor(other)) return;
    (void)cache_->reserveDisk(0); // Nobody is left who could need it.
}

PooledSeatState PooledServingSlotOwner::open(const PooledSeatRequest &request, PooledServingObservation &seen,
    std::string &error)
{
    seen = {};
    error.clear();
    // Nothing changes for a request that is refused here.
    const auto intent = RetentionClassMap::forValue(request.retention, &error);
    if (!intent) return PooledSeatState::Refused;
    if (request.slot < 0 || request.slot >= slots_ || !request.request_id || request.prompt.empty() ||
        request.prompt.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()) || request.peak_rows < 0)
    {
        error = "a pooled seat needs a slot, a request and a prompt";
        return PooledSeatState::Refused;
    }
    const auto slot = static_cast<std::size_t>(request.slot);
    if (bindingFor(request.slot) || shiftedBindingFor(request.slot))
    {
        error = "pooled slot " + std::to_string(request.slot) + " still belongs to another request";
        return PooledSeatState::Refused;
    }
    auto &seat = seats_[slot] = {};
    seat.content.tokens.assign(request.prompt.begin(), request.prompt.end());
    seat.content.intent = *intent;
    seat.content.used_seconds = cache_->now();
    seat.whole.assign(request.whole.begin(), request.whole.end());
    seat.peak_rows = request.peak_rows;
    seat.age = ++admissions_;
    histories_.open(slot, request.request_id);
    return reuse_ == PooledPrefixReuse::Enabled ? attach(request.slot, seen, error) : PooledSeatState::Ready;
}

PooledSeatState PooledServingSlotOwner::resume(int slot, PooledServingObservation &seen, std::string &error)
{
    seen = {};
    error.clear();
    if (!bindingFor(slot) || bindingFor(slot)->position() || seats_[static_cast<std::size_t>(slot)].suspended)
    {
        error = "pooled slot " + std::to_string(slot) + " is not waiting for a prefix";
        return PooledSeatState::Refused;
    }
    return attach(slot, seen, error);
}

PooledSeatState PooledServingSlotOwner::attach(int slot, PooledServingObservation &seen, std::string &error)
{
    using Room = PooledPrefixCache::Room;
    seen.lookup_enabled = true;
    cache_->lookAround();
    auto &seat = seats_[static_cast<std::size_t>(slot)];
    const std::span<const std::int32_t> prompt(seat.content.tokens);
    if (seat.load)
    {
        if (!seat.load->finished) return PooledSeatState::Waiting;
        // The entry stays pinned until its pages are attached below.
        const auto load = std::exchange(seat.load, nullptr);
        error = load->error;
        seat.loading_pages = seat.loading_frames = 0;
        seat.from_disk |= !load->gone;
        if (!error.empty())
        {
            close(slot);
            return PooledSeatState::Refused;
        }
    }
    struct Unpin
    {
        PooledPrefixCache &cache;
        std::uint64_t &source;
        ~Unpin() { if (source) cache.unpin(std::exchange(source, 0)); }
    };

    if (waitsBehindSuspended(slot))
    {
        const Unpin unpin{*cache_, seat.source};
        return PooledSeatState::Waiting;
    }
    if (!seat.reserved)
    {
        std::size_t running = 0;
        for (int other = 0; other < slots_; ++other) running += bindingFor(other) != nullptr;
        seat.reserved = cache_->reserve(running);
        if (!seat.reserved) return PooledSeatState::Waiting; // Every entry is being moved or attached.
    }

    PrefixMatch best;
    PooledPrefixCache::Entry *entry = nullptr;
    int peer = -1;
    for (bool resident_only = false;; resident_only = true)
    {
        entry = cache_->find(prompt, best, resident_only);
        peer = -1;
        // A running request shares what it has committed. It wins a tie against the disk.
        for (int other = 0; other < slots_; ++other)
        {
            const auto *candidate = bindingFor(other);
            if (other == slot || !candidate || !candidate->position()) continue;
            const auto &content = seats_[static_cast<std::size_t>(other)].content;
            const auto match = cache_->match(content, histories_.rows(static_cast<std::size_t>(other)),
                content.terminal != nullptr, prompt, true);
            if (match.rows > best.rows || (match.rows && match.rows == best.rows && peer < 0 && !cache_->resident(*entry, best)))
            {
                best = match;
                peer = other;
            }
        }
        if (!best.rows || peer >= 0 || cache_->resident(*entry, best)) break;

        // The best prefix is at least partly on disk.
        const auto previous = std::exchange(seat.source, entry->id);
        cache_->pin(*entry);
        if (previous) cache_->unpin(previous);
        auto room = Room::Ready;
        if (!entry->load)
        {
            const auto missing = cache_->missingPages(*entry, best);
            // The seat copies a partly used last page, so that takes one more.
            const auto taken = missing + (best.rows % page_tokens_ != 0);
            const auto pages = (best.rows + page_tokens_ - 1) / page_tokens_;
            room = mayTake({slot, taken, pages, pages}) ? makeRoom(taken, slot) : Room::Waiting;
            if (room == Room::None) room = Room::Waiting; // The plan allows it, so the frames will come.
            if (room == Room::Ready) room = cache_->imageRoom(*entry, best);
            if (room == Room::Ready)
            {
                seat.loading_pages = pages;
                seat.loading_frames = missing;
            }
        }
        if (room == Room::Ready && (seat.load = cache_->load(*entry, best))) return PooledSeatState::Waiting;
        seat.loading_pages = seat.loading_frames = 0;
        // A seat that waits for room holds nothing, so that others can use it.
        cache_->unpin(std::exchange(seat.source, 0));
        if (room != Room::None) return PooledSeatState::Waiting;
        // Running requests hold every recurrent image. Do not wait for one of
        // them to end: use what is in RAM and compute the rest.
    }

    const Unpin unpin{*cache_, seat.source};
    const auto &source = peer >= 0 ? seats_[static_cast<std::size_t>(peer)].content
                                   : entry ? entry->content : seat.content;
    if (best.rows % page_tokens_)
    {
        // The seat needs a private copy of a partly used last page.
        const auto pages = (best.rows + page_tokens_ - 1) / page_tokens_;
        if (peer < 0) cache_->pin(*entry);
        const auto room = mayTake({slot, 1, pages, pages}) ? cache_->makeRoom(1) : Room::None;
        if (peer < 0) cache_->unpin(entry->id);
        if (room != Room::Ready)
        {
            // In a full pool the prefix ends at a whole page instead, and the
            // tokens after it are computed. A hybrid boundary before it can
            // again be inside a page, and the next usable one far away. Then it
            // is better to wait for the frame.
            auto shorter = best;
            while (shorter.rows % page_tokens_)
            {
                const int whole = static_cast<int>(shorter.rows / page_tokens_ * page_tokens_);
                shorter = cache_->match(source, histories_.prefixRows(whole), false, prompt, true);
            }
            bool comes = room == Room::Waiting;
            for (int other = 0; other < slots_; ++other) comes |= other != slot && holdsPages(other);
            if (comes && best.rows - shorter.rows > page_tokens_) return PooledSeatState::Waiting;
            best = shorter;
        }
    }
    const int rows = static_cast<int>(best.rows);
    if (rows)
    {
        // A request that may have to be suspended needs disk space for the
        // pages it shares, because the others may give them up.
        const auto pages = static_cast<std::size_t>(seen.matched_blocks = (rows - 1) / static_cast<int>(page_tokens_) + 1);
        if (peer < 0) cache_->pin(*entry);
        const bool allowed = mayTake({slot, rows % static_cast<int>(page_tokens_) != 0, pages, pages});
        if (peer < 0) cache_->unpin(entry->id);
        if (!allowed) return PooledSeatState::Waiting;
        const auto taken = best.end ? histories_.promptRows(rows) : histories_.prefixRows(rows);
        if (!(peer >= 0 ? histories_.attach(static_cast<std::size_t>(slot), static_cast<std::size_t>(peer), taken)
                        : histories_.attach(static_cast<std::size_t>(slot), *entry->ram, taken)))
        {
            error = "the paged KV pool could not attach a cached prefix of " + std::to_string(rows) + " tokens";
            close(slot);
            return PooledSeatState::Refused;
        }
        for (const auto &checkpoint : source.checkpoints)
        {
            if (!recurrent_ || !checkpoint.image || checkpoint.tokens > rows) continue;
            // Both halves of a hybrid hit come from one source at one boundary.
            if (checkpoint.tokens == rows && !cache_->recurrent()->restore(slot, checkpoint.image))
                throw std::logic_error("A recurrent checkpoint does not fit its seat");
            if (checkpoint.tokens == rows || checkpointPolicy().sparseFrontier(checkpoint.tokens))
                seat.content.checkpoints.push_back({checkpoint.tokens, checkpoint.image, false});
        }
        if (mtp_state_ && best.end) mtp_state_->setPending(slot, cache_->terminalRow(source.terminal).hidden);
        if (best.exact) seat.content.terminal = source.terminal;
        if (peer < 0) cache_->use(*entry, seat.content.used_seconds, seat.content.intent);
        else
        {
            // The peer's prompt enters the cache later, with the longer priority.
            auto &shared = seats_[static_cast<std::size_t>(peer)].content;
            if (seat.content.intent.priority_seconds > shared.intent.priority_seconds) shared.intent = seat.content.intent;
            shared.used_seconds = std::max(shared.used_seconds, seat.content.used_seconds);
        }
        PerfStatsCollector::addCounter("prefix_cache", "populate_restores", 1.0, "restore", "cpu",
            {{"includes_hybrid_state", recurrent_ ? "true" : "false"},
             {"includes_mtp_state", histories_.mtp() ? "true" : "false"},
             {"terminal_logits", best.exact ? "true" : "false"},
             {"terminal_hidden", best.end && histories_.mtp() ? "true" : "false"},
             {"storage_tier", seat.from_disk ? "disk" : "ram"}});
    }
    if (recurrent_ && cache_->recurrent()->capacity())
    {
        seat.boundaries = checkpointPolicy().boundaries(static_cast<int>(prompt.size()), rows, seat.whole);
        std::size_t wanted = 0;
        for (int other = 0; other < slots_; ++other)
            if (const auto *running_seat = bindingFor(other))
                for (const int boundary : seats_[static_cast<std::size_t>(other)].boundaries)
                    wanted += boundary > running_seat->position();
        cache_->expectImages(wanted);
    }
    seen.hit = rows > 0;
    seen.restored_rows = rows;
    seen.recurrent_restored = rows && recurrent_;
    if (rows) seen.source_tier = seat.from_disk ? "disk" : "ram";
    if (best.exact) seen.terminal_logits = cache_->terminalRow(seat.content.terminal).logits;
    cache_->publishOccupancy();
    return PooledSeatState::Ready;
}

std::size_t PooledServingSlotOwner::prefillChunk(int slot, std::size_t consumed, std::size_t chunk) const
{
    if (slot >= 0 && slot < slots_)
        for (const int boundary : seats_[static_cast<std::size_t>(slot)].boundaries)
            if (static_cast<std::size_t>(boundary) > consumed)
                return std::min(chunk, static_cast<std::size_t>(boundary) - consumed);
    return chunk;
}

void PooledServingSlotOwner::captureBoundary(int slot)
{
    const auto *binding = bindingFor(slot);
    if (!recurrent_ || !binding) return;
    auto &seat = seats_[static_cast<std::size_t>(slot)];
    if (std::binary_search(seat.boundaries.begin(), seat.boundaries.end(), binding->position()))
        (void)cache_->capture(seat.content, binding->position(), slot);
}

void PooledServingSlotOwner::publishTerminal(int slot, std::span<const float> logits)
{
    const auto *binding = bindingFor(slot);
    if (reuse_ == PooledPrefixReuse::Disabled || !cache_->terminalEnabled()) return;
    auto &content = seats_.at(static_cast<std::size_t>(slot)).content;
    if (!binding || binding->position() != static_cast<int>(content.tokens.size()))
        throw std::logic_error("Terminal logits belong to the last token of a prompt");
    if (!content.terminal)
        content.terminal = cache_->keepTerminal({logits, mtp_state_ ? mtp_state_->pending(slot) : std::span<const float>{}});
}

bool PooledServingSlotOwner::retire(int slot, std::string &error)
{
    error.clear();
    const auto *binding = bindingFor(slot);
    if (!binding) return true;
    if (seats_[static_cast<std::size_t>(slot)].suspended)
    {
        releaseSlot(slot); // It can end on a token it already has. Its prompt is not worth a read.
        return true;
    }
    auto &content = seats_[static_cast<std::size_t>(slot)].content;
    if (content.tokens.size() > static_cast<std::size_t>(binding->position()))
    {
        error = "a completed request holds " + std::to_string(binding->position()) + " of " +
            std::to_string(content.tokens.size()) + " prompt tokens";
        return false;
    }
    if (reuse_ == PooledPrefixReuse::Enabled) cache_->retain(std::move(content), static_cast<std::size_t>(slot));
    close(slot);
    cache_->publishOccupancy();
    return true;
}

std::string PooledServingSlotOwner::failure(int slot) const
{
    const auto &suspended = seats_.at(static_cast<std::size_t>(slot)).suspended;
    return suspended ? suspended->error : std::string{};
}

std::uint64_t PooledServingSlotOwner::fingerprint() const
{
    std::uint64_t digest = 14695981039346656037u;
    const auto add = [&](auto... words) { ((digest = (digest ^ static_cast<std::uint64_t>(words)) * 1099511628211u), ...); };
    add(pool().unprotectedFrames(), admissions_, suspensions_);
    for (int slot = 0; slot < slots_; ++slot)
    {
        const auto &seat = seats_[static_cast<std::size_t>(slot)];
        const auto *binding = bindingFor(slot);
        add(binding ? binding->position() + 1 : 0, seat.age, seat.peak_rows, seat.suspended != nullptr);
    }
    for (const auto &[id, entry] : cache_->entries())
    {
        add(id, entry.residentPages(), entry.pins, entry.content.tokens.size(), entry.content.terminal != nullptr,
            entry.content.used_seconds, entry.stored.has_value(), entry.load != nullptr, entry.saving, entry.unsavable);
        for (const auto &checkpoint : entry.content.checkpoints) add(checkpoint.tokens, checkpoint.image != nullptr, checkpoint.stored);
    }
    for (const auto &request : cache_->suspended())
        add(request->age, request->residentPages(), request->saving, request->returning, request->load != nullptr, request->error.empty());
    if (const auto *disk = cache_->disk()) add(disk->freeSlots(), disk->reserved());
    return digest;
}

PooledSuspensions PooledServingSlotOwner::suspensions() const
{
    const auto now = std::count_if(seats_.begin(), seats_.end(), [](const Seat &seat) { return seat.suspended != nullptr; });
    return {static_cast<int>(now), suspensions_};
}

void PooledServingSlotOwner::releaseSlot(int slot)
{
    if (!bindingFor(slot) && !shiftedBindingFor(slot)) return;
    close(slot);
    cache_->publishOccupancy();
}
} // namespace llaminar2
