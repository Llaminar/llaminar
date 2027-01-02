/**
 * @file GPUServingSession.cpp
 * @brief The host side of a serving session on one GPU.
 */
#include "execution/serving/GPUServingSession.h"

#include "execution/PromptEmbeddingRows.h"

#include "execution/config/RuntimeConfig.h"
#include "execution/mtp/MTPDeviceGenerationPolicy.h"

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
sampling_math::DeviceGenerationPolicy depthPolicy(MTPRuntimeConfig mtp, MTPVerifyMode verify, int most_drafts)
{
    using sampling_math::DeviceGenerationPolicy;
    if (!most_drafts) return DeviceGenerationPolicy::ordinary();
    if (!mtp.enabled)
    {
        if (mtp.depth_policy.mode != MTPDepthPolicyMode::Dynamic)
            return DeviceGenerationPolicy::fixed(most_drafts);
        // External drafters (DSpark / LearnedNextN) leave mtp.enabled false while
        // still honoring --mtp-depth-policy dynamic via the session's depth policy.
        mtp.enabled = true;
        mtp.draft_tokens = std::clamp(mtp.draft_tokens > 0 ? mtp.draft_tokens : most_drafts, 1, most_drafts);
        if (mtp.depth_policy.min_depth < 1) mtp.depth_policy.min_depth = 1;
        if (mtp.depth_policy.max_depth < 1) mtp.depth_policy.max_depth = most_drafts;
    }
    mtp.verify_mode = verify;
    auto policy = resolveMTPDeviceGenerationDepthPolicy(mtp);
    if (!policy.valid()) throw std::invalid_argument("the MTP depth policy cannot run on a GPU; it needs a smallest depth of at least 1");
    policy.maximum_depth = std::min(policy.maximum_depth, most_drafts);
    policy.minimum_depth = std::min(policy.minimum_depth, policy.maximum_depth);
    policy.initial_depth = std::clamp(policy.initial_depth, policy.minimum_depth, policy.maximum_depth);
    policy.enable_per_hop_stopping = false; // The drafts of a step are planned together.
    return policy;
}
} // namespace

GPUServingSession::GPUServingSession(IServingWindowDevice &device, int queue_capacity, std::uint32_t window_steps, IServingLowerTier *tier, const MTPRuntimeConfig &mtp)
    : device_(device), tier_(tier), queue_capacity_(static_cast<std::size_t>(std::max(0, queue_capacity))), window_steps_(window_steps),
      greedy_depth_(depthPolicy(mtp, MTPVerifyMode::Greedy, device.mostDrafts())), sampled_depth_(depthPolicy(mtp, MTPVerifyMode::SpeculativeSampling, device.mostDrafts())),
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
    if (request.prompt_rows) request.prompt_key = promptEmbeddingPrefixKeyTokens(request.prompt, *request.prompt_rows);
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
    // While it is away, windows can only help it when it asks for its rows or has something to produce.
    if (r.opening || r.known.phase == Phase::Leaving || r.known.asks || (tier_ && !r.settled)) return true;
    return r.known.phase == Phase::Prompt || r.granted || !r.forced.empty() || r.known.mayProduce();
}
bool GPUServingSession::hasRunnableWork() const
{
    return std::ranges::any_of(requests_, [this](const Request &r) { return mayProgress(r); });
}
ServingBatchOccupancy GPUServingSession::occupancy() const
{
    const int running = static_cast<int>(std::ranges::count(taken_, true));
    return {.resident = running, .queued = static_cast<int>(requests_.size()) - running,
        .suspended = static_cast<int>(std::ranges::count_if(requests_, [](const Request &r) { return r.known.suspended(); })), .suspensions = suspensions_};
}

ServingBatchEvent GPUServingSession::eventOf(const Request &r) const
{
    ServingBatchEvent event;
    event.id = r.request.id;
    event.started_at = r.started_at;
    event.prompt_ready_at = r.prompt_ready_at;
    event.prompt_tokens = static_cast<int>(r.request.prompt.size());
    event.completion_tokens = r.seat < 0 ? 0 : static_cast<int>(r.known.outputs());
    // A lower tier belongs to the prefix cache, and gives prompts back also where the device has no room to index any.
    event.prefix_cache_enabled = tier_ || device_.reusesPrefixes();
    if (const int cached = static_cast<int>(r.known.cached_tokens))
    {
        event.cached_prompt_tokens = cached;
        event.prefix_matched_blocks = cached / device_.pageTokens();
        event.pooled_hit = true;
        event.pooled_source_tier = r.found.rows && r.known.cached_tokens >= r.found.rows ? r.found.source : "device";
    }
    if (device_.mostDrafts() && r.known.phase == Phase::Finished)
    {
        // The device draws every token with the key of its position, so a sampled draft is compared like a greedy one.
        auto &report = event.mtp.emplace();
        auto &summary = report.summary;
        summary.enabled = true;
        summary.stochastic_verify = !r.request.sampling.is_greedy();
        summary.verify_mode = mtpVerifyModeToString(summary.stochastic_verify ? MTPVerifyMode::SpeculativeSampling : MTPVerifyMode::Greedy);
        const auto &depth = r.request.sampling.is_greedy() ? greedy_depth_ : sampled_depth_;
        using Mode = sampling_math::DeviceGenerationPolicyMode;
        summary.adaptive_depth_enabled = depth.mode != Mode::Fixed;
        summary.depth_policy_mode = mtpDepthPolicyModeToString(depth.mode == Mode::Dynamic ? MTPDepthPolicyMode::Dynamic
            : depth.mode == Mode::Observe ? MTPDepthPolicyMode::Observe : MTPDepthPolicyMode::Fixed);
        summary.current_depth = static_cast<int>(r.known.drafts); // None for a request with DRY.
        summary.min_depth = r.known.finds_repeats ? 0 : depth.minimum_depth;
        summary.max_depth = r.known.finds_repeats ? 0 : depth.maximum_depth;
        summary.depth_policy_updates = r.known.depth_changes;
        summary.draft_steps = r.known.drafted;
        summary.accepted_tokens = r.known.accepted;
        summary.rejected_tokens = r.known.drafted - r.known.accepted;
        summary.acceptance_rate = r.known.drafted ? static_cast<double>(r.known.accepted) / r.known.drafted : 0.0;
        report.verifier_runs = r.known.rounds;
        report.verifier_tokens = std::uint64_t{r.known.rounds} + r.known.drafted;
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
        // Nobody passes it, because requests start in their order.
        if (device_.usesPromptRows(r.request) && std::ranges::any_of(requests_, [this](const Request &other) {
                const bool computes = other.opening || other.known.phase == Phase::Prompt ||
                    ((other.known.phase == Phase::Leaving || other.known.phase == Phase::Away) && other.known.resumes == Phase::Prompt);
                return other.seat >= 0 && computes && device_.usesPromptRows(other.request); }))
            return;
        const int seat = static_cast<int>(free - taken_.begin());
        std::string error;
        r.seat = seat;
        *free = true;
        if (tier_ && !open(r, tier_->open(seat, r.request, r.found, error), error) && r.opening) { ++it; continue; }
        if (!error.empty() || !enter(r, error))
        {
            taken_[seat] = false;
            if (tier_) tier_->close(seat);
            r.seat = -1;
            events.push_back(eventOf(r));
            events.back().finish = ServingFinishReason::Error;
            events.back().error = std::move(error);
            it = requests_.erase(it);
            continue;
        }
        events.push_back(eventOf(r));
        ++it;
    }
}

bool GPUServingSession::open(Request &r, IServingLowerTier::Opening state, std::string &error)
{
    r.opening = state == IServingLowerTier::Opening::Waiting;
    if (state == IServingLowerTier::Opening::Refused && error.empty()) error = "a stored prompt cannot be read";
    return state == IServingLowerTier::Opening::Ready;
}

bool GPUServingSession::enter(Request &r, std::string &error)
{
        const auto &depth = r.request.sampling.is_greedy() ? greedy_depth_ : sampled_depth_;
        std::vector<std::int32_t> policy(device_.mostDrafts() ? sampling_math::kDeviceGenerationControlCount : 0);
        if (!policy.empty() && !sampling_math::initialize_device_generation_control(r.request.max_new_tokens, r.request.max_new_tokens, depth, policy.data()))
            throw std::logic_error("the depth policy of a request was not accepted");
        if (!device_.prepareSeat(r.seat, r.request, policy, error)) return false;
        r.started_at = std::chrono::steady_clock::now();
        Command c{};
        c.kind = Command::Kind::Admit;
        c.seat = static_cast<std::uint32_t>(r.seat);
        c.id = c.request.id = r.incarnation;
        c.request.order = ++last_order_;
        c.request.prompt_tokens = static_cast<std::uint32_t>(r.request.prompt.size());
        c.request.max_output = static_cast<std::uint32_t>(r.request.max_new_tokens);
        // With a lower tier the first output waits until the end of the prompt is stored, see exchange().
        c.request.permitted = tier_ ? 0u : r.request.paced ? r.granted : ~0u;
        if (!tier_) r.granted = 0;
        c.request.stop_count = static_cast<std::uint32_t>(r.request.stop_tokens.size());
        std::ranges::copy(r.request.stop_tokens, c.request.stop);
        const auto &sampling = r.request.sampling;
        c.request.finds_repeats = sampling.dry_multiplier != 0.0f && sampling.dry_base >= 1.0f && sampling.dry_penalty_last_n != 0;
        c.request.counts_outputs = sampling.has_penalties();
        // DRY compares whole texts after each output, so nothing can be drafted. Other penalties count the drafts of a row.
        c.request.drafts = c.request.finds_repeats ? 0u : static_cast<std::uint32_t>(depth.initial_depth);
        c.request.loadable = r.found.rows;
        r.copied = r.found.rows;
        r.whole = r.found.whole;
        r.settled = false;
        commands_.push_back(c);
        // What the device will hold after it applied the command.
        r.known = c.request;
        r.known.phase = Phase::Prompt;
        r.known.tokens = r.known.forced_until = c.request.prompt_tokens;
        return true;
}

void GPUServingSession::copyDown(Request &r, std::uint32_t end)
{
    const std::uint32_t page = static_cast<std::uint32_t>(device_.pageTokens());
    if (tier_->rows(r.seat) >= end) return;
    std::string error;
    // A page that the slot has in part comes again as a whole.
    for (std::uint32_t first = tier_->rows(r.seat) / page * page; first < end;)
    {
        const std::uint32_t rows = std::min<std::uint32_t>(end - first, static_cast<std::uint32_t>(device_.staging().capacity()) * page);
        const auto *from = device_.collect(r.seat, first / page, rows, ServingStateSource::None, false, error);
        if (!from || !tier_->write(r.seat, first, rows, *from, error)) throw std::runtime_error(error);
        first += rows;
    }
}

void GPUServingSession::copyPrompt(Request &r)
{
    const std::uint32_t page = static_cast<std::uint32_t>(device_.pageTokens()), prompt = r.known.prompt_tokens, whole = (prompt - 1u) / page * page;
    const bool recurrent = !device_.staging().image.empty();
    std::string error;
    const auto collect = [&](ServingStateSource state, bool logits) {
        const auto *from = device_.collect(r.seat, 0u, 0u, state, logits, error);
        if (!from) throw std::runtime_error(error);
        return from;
    };
    // The next turn of a conversation often starts at the last full page, so that state is worth its own copy.
    if (recurrent && whole && tier_->rows(r.seat) < whole)
    {
        copyDown(r, whole);
        const auto *saved = collect(ServingStateSource::Checkpoint, false);
        if (saved->image_tokens == whole) tier_->writeState(r.seat, saved->image);
    }
    // The state and the logits behind the whole prompt are there only until the request goes on.
    if (r.known.outputs() == 0u)
    {
        copyDown(r, prompt);
        const auto *now = collect(recurrent ? ServingStateSource::Seat : ServingStateSource::None, true);
        if (recurrent) tier_->writeState(r.seat, now->image);
        tier_->writeLogits(r.seat, now->logits);
    }
    else if (!recurrent) copyDown(r, prompt);
}

void GPUServingSession::exchange()
{
    Request *asks = nullptr;
    for (auto &r : requests_)
    {
        if (r.seat < 0 || r.opening || r.cancelled) continue;
        const auto &seat = r.known;
        if (!r.settled && (seat.phase == Phase::Ready || seat.phase == Phase::Decode))
        {
            if (!r.whole) copyPrompt(r);
            tier_->publish(r.seat);
            r.settled = r.settles_now = true;
        }
        if (seat.phase == Phase::Leaving)
        {
            std::string error;
            const bool first = seat.copied == seat.away_rows;
            copyDown(r, seat.away_rows);
            // While it still waits for a part of its prompt, its state is only that of the seat before; the right one comes with the rest.
            if (first && !device_.staging().image.empty() && seat.away_rows >= seat.loadable)
            {
                const auto *from = device_.collect(r.seat, 0u, 0u, ServingStateSource::Seat, false, error);
                if (!from) throw std::runtime_error(error);
                tier_->writeState(r.seat, from->image);
            }
            Command c{};
            c.kind = Command::Kind::Leave;
            c.seat = static_cast<std::uint32_t>(r.seat);
            c.id = r.incarnation;
            commands_.push_back(c); // The slot has all rows, from the first on.
            suspensions_ += first;
        }
        // The staging memory exists once. An older request may take it from a younger one.
        if ((seat.asks || seat.staged_rows) && (!asks || seat.order < asks->known.order)) asks = &r;
    }
    if (!asks || !asks->known.asks) return;
    const auto &seat = asks->known;
    const bool away = seat.phase == Phase::Away;
    const std::uint32_t first = seat.asks - 1u, end = away ? seat.away_rows : seat.loadable;
    const std::uint32_t rows = std::min<std::uint32_t>(end - first, static_cast<std::uint32_t>(device_.staging().capacity() * device_.pageTokens()));
    const bool last = first + rows == end, image = last && !device_.staging().image.empty(), logits = last && !away && end == seat.prompt_tokens;
    std::string error;
    if (!tier_->read(asks->seat, first, rows, device_.staging(), image, logits, error) || !device_.stage(rows, image, logits, error)) throw std::runtime_error(error);
    Command c{};
    c.kind = Command::Kind::Stage;
    c.seat = static_cast<std::uint32_t>(asks->seat);
    c.id = asks->incarnation;
    c.from = first;
    c.outputs = rows;
    commands_.push_back(c);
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
    if (tier_ && !r.settled) return;
    if (r.settles_now && !r.request.paced) r.granted = ~0u;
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
            releases_first_ |= r.known.phase == Phase::Ready;
            c.outputs = first + static_cast<std::uint32_t>(tokens.size());
            commands_.push_back(c);
        }
    }
    if (r.granted && (r.request.paced || r.settles_now))
    {
        // After a forced token: a first output that waits must not take its place.
        c.kind = Command::Kind::Permit;
        releases_first_ |= r.known.phase == Phase::Ready;
        c.outputs = r.granted;
        commands_.push_back(c);
    }
    r.granted = 0;
    r.settles_now = false;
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
        if (!it->cancelled || (it->seat >= 0 && !it->opening)) { ++it; continue; }
        if (it->opening)
        {
            tier_->close(it->seat);
            taken_[it->seat] = false;
        }
        events.push_back(eventOf(*it));
        events.back().finish = ServingFinishReason::Cancelled;
        it = requests_.erase(it);
    }
    if (!failure_.empty() || requests_.empty()) return events;
    try
    {
        if (tier_)
        {
            tier_->poll();
            // Alone in the session, a request that waits for the disk has nothing better to do.
            if (std::ranges::none_of(requests_, [this](const Request &r) { return !r.opening && mayProgress(r); })) tier_->wait();
            for (auto it = requests_.begin(); it != requests_.end();)
            {
                Request &r = *it;
                if (!r.opening) { ++it; continue; }
                std::string error;
                if (!open(r, tier_->resume(r.seat, r.found, error), error) && r.opening) { ++it; continue; }
                const bool entered = error.empty() && enter(r, error);
                events.push_back(eventOf(r));
                if (entered) { ++it; continue; }
                events.back().finish = ServingFinishReason::Error;
                events.back().error = std::move(error);
                tier_->close(r.seat);
                taken_[r.seat] = false;
                it = requests_.erase(it);
            }
        }
        const std::size_t before = events.size();
        admit(events);
        // Clients learn that their request has started before its prompt runs, which can take long.
        const bool runs = hasRunnableWork();
        idle_ |= !runs;
        if (events.size() != before || !runs) return events;
        if (tier_) exchange();
        for (auto &r : requests_) if (r.seat >= 0 && !r.opening) command(r);
        ServingWindowResult result;
        std::string error;
        // Flush after a single step whenever a first token is releasing, a prompt or tier transfer is active,
        // or a request is queued/cancelled. Otherwise cap multi-step batching to ~20 ms so streaming ITL and
        // live admission responsiveness match vLLM while fast/small models still amortize launches.
        const bool urgent_flush = std::exchange(releases_first_, false) ||
            std::ranges::any_of(requests_, [](const Request &r) {
                return r.seat < 0 || r.opening || r.cancelled ||
                       r.known.phase == Phase::Prompt || r.known.phase == Phase::Leaving || r.known.phase == Phase::Away;
            });
        constexpr double kStreamingFlushBudgetMs = 20.0;
        std::uint32_t steps = urgent_flush ? 1u : window_steps_;
        if (!urgent_flush && window_steps_ > 1u && last_step_ms_ > 0.0)
        {
            const std::uint32_t budget_steps = last_step_ms_ >= kStreamingFlushBudgetMs
                ? 1u
                : static_cast<std::uint32_t>(kStreamingFlushBudgetMs / last_step_ms_);
            steps = std::clamp(budget_steps, 1u, window_steps_);
        }
        // The caller does not call step() again before something can run, so a pause begins only behind a step that leaves nothing to do.
        if (std::exchange(idle_, false)) device_.resumeAfterIdle();
        const auto run_started = std::chrono::steady_clock::now();
        const bool ran = device_.run(commands_, steps, result, error);
        if (ran && steps > 0u && !urgent_flush)
        {
            const double run_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - run_started).count();
            const double per_step = run_ms / static_cast<double>(steps);
            last_step_ms_ = last_step_ms_ > 0.0 ? (0.75 * last_step_ms_ + 0.25 * per_step) : per_step;
        }
        commands_.clear();
        if (!ran || result.seats.size() != taken_.size() || result.outputs.size() != taken_.size())
        {
            fail(ran ? "The device reported another number of seats" : std::move(error), events);
            return events;
        }
        for (auto it = requests_.begin(); it != requests_.end();)
        {
            Request &r = *it;
            if (r.seat < 0 || r.opening) { ++it; continue; }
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
            if (!r.prompt_ready_at && (seat.phase == Phase::Ready || seat.phase == Phase::Decode || seat.outputs() || (seat.suspended() && seat.resumes != Phase::Prompt)))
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
            if (tier_) tier_->close(r.seat);
            it = requests_.erase(it);
        }
    }
    catch (const std::exception &e)
    {
        fail(e.what(), events);
    }
    idle_ |= !hasRunnableWork();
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
