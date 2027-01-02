/**
 * @file SingleRequestSession.cpp
 * @brief One request after the other on a runner without serving rows.
 */
#include "execution/serving/SingleRequestSession.h"

#include "execution/config/DecodeStepBudget.h"
#include "execution/runner/IOrchestrationRunner.h"

#include <algorithm>
#include <chrono>
#include <exception>
#include <utility>

namespace llaminar2
{
    SingleRequestSession::SingleRequestSession(IOrchestrationRunner &runner, int context, int queue_capacity)
        : runner_(runner), context_(context), queue_capacity_(static_cast<std::size_t>(std::max(0, queue_capacity)))
    {
    }

    SingleRequestSession::Request *SingleRequestSession::find(std::uint64_t id)
    {
        const auto it = std::find_if(requests_.begin(), requests_.end(),
            [id](const Request &request) { return request.request.id == id; });
        return it == requests_.end() ? nullptr : &*it;
    }

    ServingSubmissionOutcome SingleRequestSession::submit(ServingBatchRequest request, std::string &error)
    {
        if (!failure_.empty())
            error = "Serving session failed: " + failure_;
        else if (request.prompt.empty() || request.max_new_tokens <= 0)
            error = "Serving request requires a prompt and a positive output budget";
        else if (static_cast<int>(request.prompt.size()) > context_)
            error = "Serving request prompt exceeds the admitted context";
        else if (find(request.id))
            error = "Serving request id is already live: " + std::to_string(request.id);
        else if (requests_.size() > queue_capacity_)
            error = "Serving queue is full (admitted Q=" + std::to_string(queue_capacity_) + ")";
        else
        {
            const bool direct = requests_.empty();
            requests_.push_back({.request = std::move(request)});
            return direct ? ServingSubmissionOutcome::Direct : ServingSubmissionOutcome::Queued;
        }
        return ServingSubmissionOutcome::Refused;
    }

    void SingleRequestSession::cancel(std::uint64_t id)
    {
        if (auto *request = find(id)) request->cancelled = true;
    }

    void SingleRequestSession::grant(std::uint64_t id, int tokens)
    {
        if (auto *request = find(id); request && tokens > 0) request->granted += tokens;
    }

    void SingleRequestSession::force(std::uint64_t id, int32_t token)
    {
        if (auto *request = find(id)) request->forced.push_back(token);
    }

    bool SingleRequestSession::hasRunnableWork() const
    {
        return !requests_.empty() &&
            (!requests_.front().prompt_ready_at || mayDecide(requests_.front()) ||
                std::any_of(requests_.begin(), requests_.end(), [](const Request &request) { return request.cancelled; }));
    }

    ServingBatchOccupancy SingleRequestSession::occupancy() const
    {
        const int running = !requests_.empty() && requests_.front().started_at;
        return {.resident = running, .queued = static_cast<int>(requests_.size()) - running};
    }

    ServingBatchEvent SingleRequestSession::eventOf(const Request &request)
    {
        ServingBatchEvent event;
        event.id = request.request.id;
        event.started_at = request.started_at;
        event.prompt_ready_at = request.prompt_ready_at;
        event.prompt_tokens = static_cast<int>(request.request.prompt.size());
        event.completion_tokens = request.completion_tokens;
        event.runtime = request.runtime;
        return event;
    }

    std::string SingleRequestSession::computePrompt(Request &request)
    {
        const auto &admitted = request.request;
        request.on_runner = true;
        runner_.setSamplingParams(admitted.sampling);
        runner_.setStopTokens(admitted.stop_tokens);
        if (admitted.prompt_rows && !runner_.setNextPromptEmbeddingRows(admitted.prompt_rows))
            return "Runner rejected image input: " + runner_.lastError();
        if (!runner_.prefill(admitted.prompt))
            return runner_.lastError().empty() ? "The runner refused the prompt" : runner_.lastError();
        request.prompt_ready_at = std::chrono::steady_clock::now();
        request.runtime = runner_.requestRuntimeSummary();
        return {};
    }

    void SingleRequestSession::decode(Request &request, ServingBatchEvent &event)
    {
        GenerationResult result;
        if (!request.forced.empty())
        {
            const auto token = request.forced.front();
            request.forced.pop_front();
            result = runner_.forceDecodeToken(token);
        }
        else
        {
            const int left = request.request.max_new_tokens - request.completion_tokens;
            runner_.setDecodeStepBudget(request.request.paced
                ? DecodeStepBudget::capped(left, request.granted)
                : DecodeStepBudget::hardLimit(left));
            result = runner_.decodeStep();
            runner_.setDecodeStepTokenBudget(0);
            request.granted -= static_cast<int>(result.tokens.size());
        }
        request.completion_tokens += static_cast<int>(result.tokens.size());
        event.tokens = std::move(result.tokens);
        if (!result.error.empty())
            event.error = std::move(result.error);
        else if (!event.tokens.empty() && !runner_.maybeApplyMoERebalance(event.tokens.size()))
            event.error = "The runner could not finish its maintenance after a decode step: " + runner_.lastError();
        else if (result.is_complete || event.tokens.empty())
            event.finish = ServingFinishReason::Stop;
        else if (result.reached_context_limit || request.completion_tokens >= request.request.max_new_tokens)
            event.finish = ServingFinishReason::Length;
    }

    void SingleRequestSession::release(Request &request)
    {
        if (!request.on_runner) return;
        try
        {
            if (request.prompt_ready_at) request.runtime = runner_.requestRuntimeSummary();
            runner_.clearCache();
        }
        catch (const std::exception &error)
        {
            // The next request would start on the state of this one.
            failure_ = std::string("The runner could not release a finished request: ") + error.what();
        }
    }

    std::vector<ServingBatchEvent> SingleRequestSession::step()
    {
        std::vector<ServingBatchEvent> events;
        for (auto it = requests_.begin(); it != requests_.end();)
        {
            if (!it->cancelled)
            {
                ++it;
                continue;
            }
            release(*it);
            events.push_back(eventOf(*it));
            events.back().finish = ServingFinishReason::Cancelled;
            it = requests_.erase(it);
        }
        if (requests_.empty()) return events;

        auto &request = requests_.front();
        ServingBatchEvent event;
        try
        {
            if (!request.started_at)
                // Reported before the prompt runs, which can take long.
                request.started_at = std::chrono::steady_clock::now();
            else if (!request.prompt_ready_at)
                event.error = computePrompt(request);
            else if (mayDecide(request))
                decode(request, event);
            else
                return events;
            if (!event.error.empty()) event.finish = ServingFinishReason::Error;
        }
        catch (const std::exception &error)
        {
            event.finish = ServingFinishReason::Error;
            event.error = error.what();
        }
        if (event.finished()) release(request);
        auto &report = events.emplace_back(eventOf(request));
        report.tokens = std::move(event.tokens);
        report.finish = event.finish;
        report.error = std::move(event.error);
        if (report.finished()) requests_.pop_front();
        if (!failure_.empty())
            for (; !requests_.empty(); requests_.pop_front())
            {
                events.push_back(eventOf(requests_.front()));
                events.back().finish = ServingFinishReason::Error;
                events.back().error = failure_;
            }
        return events;
    }

    void SingleRequestSession::end()
    {
        for (auto &request : requests_) release(request);
        requests_.clear();
    }
} // namespace llaminar2
