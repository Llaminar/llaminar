/**
 * @file GPUServingSession.cpp
 * @brief The host side of a serving session on one GPU.
 */
#include "execution/serving/GPUServingSession.h"

#include <algorithm>
#include <random>
#include <stdexcept>
#include <utility>

namespace llaminar2
{
namespace
{
using serving_step::Command;
using serving_step::Finish;
using serving_step::Phase;

ServingFinishReason reasonOf(Finish finish)
{
    switch (finish)
    {
    case Finish::None: return ServingFinishReason::None;
    case Finish::Stop: return ServingFinishReason::Stop;
    case Finish::Length: return ServingFinishReason::Length;
    case Finish::Cancelled: return ServingFinishReason::Cancelled;
    }
    return ServingFinishReason::Error;
}
} // namespace

GPUServingSession::GPUServingSession(IServingWindowDevice &device, int queue_capacity, std::uint32_t window_steps)
    : device_(device), queue_capacity_(static_cast<std::size_t>(std::max(0, queue_capacity))), window_steps_(window_steps),
      taken_(static_cast<std::size_t>(device.seats()), false)
{
    if (taken_.empty() || !window_steps) throw std::invalid_argument("A GPU serving session needs a seat and a window of at least one step");
}

GPUServingSession::Request *GPUServingSession::find(std::uint64_t id)
{
    const auto it = std::ranges::find_if(requests_, [id](const Request &r) { return r.request.id == id; });
    return it == requests_.end() ? nullptr : &*it;
}

ServingSubmissionOutcome GPUServingSession::submit(ServingBatchRequest request, std::string &error)
{
    if (!failure_.empty())
        error = "Serving session failed: " + failure_;
    else if (request.prompt.empty() || request.max_new_tokens <= 0)
        error = "Serving request requires a prompt and a positive output budget";
    else if (request.prompt.size() > static_cast<std::size_t>(device_.context()))
        error = "Serving request prompt exceeds the admitted context";
    else if (request.stop_tokens.size() > serving_step::kMaxStopTokens)
        error = "A request can have " + std::to_string(serving_step::kMaxStopTokens) + " stop tokens, this one has " +
            std::to_string(request.stop_tokens.size());
    else if (find(request.id))
        error = "Serving request id is already live: " + std::to_string(request.id);
    else if (requests_.size() >= taken_.size() + queue_capacity_)
        error = "Serving queue is full (admitted Q=" + std::to_string(queue_capacity_) + ")";
    else if (error = device_.refuses(request); error.empty())
    {
        const bool direct = requests_.size() < taken_.size();
        // The device draws from the seed and the position alone, so a request without a seed gets its random one here.
        while (!request.sampling.is_greedy() && !request.sampling.seed) request.sampling.seed = std::random_device{}();
        requests_.push_back({.request = std::move(request), .incarnation = ++last_incarnation_});
        return direct ? ServingSubmissionOutcome::Direct : ServingSubmissionOutcome::Queued;
    }
    return ServingSubmissionOutcome::Refused;
}
void GPUServingSession::cancel(std::uint64_t id)
{
    if (auto *request = find(id)) request->cancelled = true;
}
void GPUServingSession::grant(std::uint64_t id, int tokens)
{
    if (auto *request = find(id); request && tokens > 0) request->granted += static_cast<std::uint32_t>(tokens);
}
void GPUServingSession::force(std::uint64_t id, int32_t token)
{
    if (auto *request = find(id)) request->forced.push_back(token);
}

bool GPUServingSession::mayProgress(const Request &r) const
{
    if (r.cancelled) return true;
    if (r.seat < 0) return std::ranges::find(taken_, false) != taken_.end();
    return r.known.phase == Phase::Prompt || r.granted || !r.forced.empty() || r.known.mayProduce();
}
bool GPUServingSession::hasRunnableWork() const
{
    return std::ranges::any_of(requests_, [this](const Request &r) { return mayProgress(r); });
}
ServingBatchOccupancy GPUServingSession::occupancy() const
{
    const int running = static_cast<int>(std::ranges::count(taken_, true));
    return {.resident = running, .queued = static_cast<int>(requests_.size()) - running};
}

ServingBatchEvent GPUServingSession::eventOf(const Request &r) const
{
    ServingBatchEvent event;
    event.id = r.request.id;
    event.started_at = r.started_at;
    event.prompt_ready_at = r.prompt_ready_at;
    event.prompt_tokens = static_cast<int>(r.request.prompt.size());
    event.completion_tokens = r.seat < 0 ? 0 : static_cast<int>(r.known.outputs());
    event.prefix_cache_enabled = device_.reusesPrefixes();
    if (const int cached = static_cast<int>(r.known.cached_tokens))
    {
        event.cached_prompt_tokens = cached;
        event.prefix_matched_blocks = cached / device_.pageTokens();
        event.pooled_hit = true;
        event.pooled_source_tier = "device";
    }
    return event;
}

void GPUServingSession::admit(std::vector<ServingBatchEvent> &events)
{
    for (auto it = requests_.begin(); it != requests_.end();)
    {
        const auto free = std::ranges::find(taken_, false);
        if (free == taken_.end()) return;
        Request &r = *it;
        if (r.seat >= 0) { ++it; continue; }
        const int seat = static_cast<int>(free - taken_.begin());
        std::string error;
        if (!device_.prepareSeat(seat, r.request, error))
        {
            events.push_back(eventOf(r));
            events.back().finish = ServingFinishReason::Error;
            events.back().error = std::move(error);
            it = requests_.erase(it);
            continue;
        }
        r.seat = seat;
        r.started_at = std::chrono::steady_clock::now();
        *free = true;
        Command c{};
        c.kind = Command::Kind::Admit;
        c.seat = static_cast<std::uint32_t>(seat);
        c.id = c.request.id = r.incarnation;
        c.request.order = ++last_order_;
        c.request.prompt_tokens = static_cast<std::uint32_t>(r.request.prompt.size());
        c.request.max_output = static_cast<std::uint32_t>(r.request.max_new_tokens);
        c.request.permitted = r.request.paced ? r.granted : ~0u;
        r.granted = 0;
        c.request.stop_count = static_cast<std::uint32_t>(r.request.stop_tokens.size());
        std::ranges::copy(r.request.stop_tokens, c.request.stop);
        const auto &sampling = r.request.sampling;
        c.request.finds_repeats = sampling.dry_multiplier != 0.0f && sampling.dry_base >= 1.0f && sampling.dry_penalty_last_n != 0;
        c.request.counts_outputs = sampling.has_penalties();
        commands_.push_back(c);
        // What the device will hold after it applied the command.
        r.known = c.request;
        r.known.phase = Phase::Prompt;
        r.known.tokens = r.known.forced_until = c.request.prompt_tokens;
        events.push_back(eventOf(r));
        ++it;
    }
}

void GPUServingSession::command(Request &r)
{
    Command c{};
    c.seat = static_cast<std::uint32_t>(r.seat);
    c.id = r.incarnation;
    if (r.cancelled)
    {
        c.kind = Command::Kind::Cancel;
        commands_.push_back(c);
        return;
    }
    if (!r.forced.empty())
    {
        // Behind what is already there. The request ends when its token list is full, so later ones have no meaning.
        const std::uint32_t first = std::max(r.known.tokens, r.known.forced_until), end = serving_step::tokenStride(static_cast<std::uint32_t>(device_.context()));
        const std::vector<std::int32_t> tokens(r.forced.begin(), r.forced.begin() + std::min<std::size_t>(end - first, r.forced.size()));
        r.forced.clear();
        if (!tokens.empty())
        {
            std::string error;
            if (!device_.writeTokens(r.seat, first, tokens, error)) throw std::runtime_error(error);
            c.kind = Command::Kind::Force;
            c.outputs = first + static_cast<std::uint32_t>(tokens.size());
            commands_.push_back(c);
        }
    }
    if (r.granted && r.request.paced)
    {
        // After a forced token: a first output that waits must not take its place.
        c.kind = Command::Kind::Permit;
        c.outputs = r.granted;
        commands_.push_back(c);
    }
    r.granted = 0;
}

void GPUServingSession::fail(std::string why, std::vector<ServingBatchEvent> &events)
{
    failure_ = why.empty() ? "the serving window failed" : std::move(why);
    for (const auto &r : requests_)
    {
        events.push_back(eventOf(r));
        events.back().finish = ServingFinishReason::Error;
        events.back().error = failure_;
    }
    requests_.clear();
    commands_.clear();
}

std::vector<ServingBatchEvent> GPUServingSession::step()
{
    std::vector<ServingBatchEvent> events;
    for (auto it = requests_.begin(); it != requests_.end();)
    {
        if (!it->cancelled || it->seat >= 0) { ++it; continue; }
        events.push_back(eventOf(*it));
        events.back().finish = ServingFinishReason::Cancelled;
        it = requests_.erase(it);
    }
    if (!failure_.empty() || requests_.empty()) return events;
    try
    {
        const std::size_t before = events.size();
        admit(events);
        // Clients learn that their request has started before its prompt runs, which can take long.
        if (events.size() != before || !hasRunnableWork()) return events;
        for (auto &r : requests_) if (r.seat >= 0) command(r);
        ServingWindowResult result;
        std::string error;
        const bool ran = device_.run(commands_, window_steps_, result, error);
        commands_.clear();
        if (!ran || result.seats.size() != taken_.size() || result.outputs.size() != taken_.size())
        {
            fail(ran ? "The device reported another number of seats" : std::move(error), events);
            return events;
        }
        for (auto it = requests_.begin(); it != requests_.end();)
        {
            Request &r = *it;
            if (r.seat < 0) { ++it; continue; }
            const auto &seat = result.seats[r.seat];
            auto &outputs = result.outputs[r.seat];
            if (seat.id != r.incarnation || seat.outputs() != r.known.outputs() + outputs.size())
            {
                fail("Seat " + std::to_string(r.seat) + " does not hold its request any more", events);
                return events;
            }
            const bool changed = seat.phase != r.known.phase || !outputs.empty();
            r.known = seat;
            // A request that was cancelled in its prompt has never been ready.
            if (!r.prompt_ready_at && (seat.phase == Phase::Ready || seat.phase == Phase::Decode || seat.outputs()))
                r.prompt_ready_at = std::chrono::steady_clock::now();
            if (changed)
            {
                events.push_back(eventOf(r));
                if (!result.logits.empty() && !outputs.empty())
                    for (std::size_t i = 0, size = result.logits[r.seat].size() / outputs.size(); i < outputs.size() && size; ++i)
                        events.back().recordLogits(r.request, std::span(result.logits[r.seat]).subspan(i * size, size));
                events.back().tokens = std::move(outputs);
                events.back().finish = reasonOf(seat.finish);
            }
            if (seat.phase != Phase::Finished) { ++it; continue; }
            Command c{};
            c.kind = Command::Kind::Release;
            c.seat = static_cast<std::uint32_t>(r.seat);
            c.id = r.incarnation;
            commands_.push_back(c); // Before any admission into this seat.
            taken_[r.seat] = false;
            it = requests_.erase(it);
        }
    }
    catch (const std::exception &e)
    {
        fail(e.what(), events);
    }
    return events;
}

void GPUServingSession::end()
{
    for (auto &r : requests_) r.cancelled = true;
    // The pages go back to the pool, which can outlive this session.
    while (!requests_.empty() && failure_.empty()) (void)step();
    if (!commands_.empty() && failure_.empty())
    {
        ServingWindowResult result;
        std::string error;
        if (!device_.run(commands_, 0u, result, error)) failure_ = error;
    }
    requests_.clear();
    commands_.clear();
    std::ranges::fill(taken_, false);
}
} // namespace llaminar2
