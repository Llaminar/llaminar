/**
 * @file BenchmarkSession.cpp
 * @brief Requests of the benchmark in a serving session.
 */
#include "app/BenchmarkSession.h"

#include <algorithm>

namespace llaminar2
{
    BenchmarkSession::~BenchmarkSession()
    {
        if (capacity_) runner_.endServingBatch();
    }

    bool BenchmarkSession::fail(std::string error)
    {
        error_ = error.empty() ? "the serving session failed" : std::move(error);
        return false;
    }

    bool BenchmarkSession::step()
    {
        for (auto &event : runner_.stepServingBatch())
        {
            const auto request = std::ranges::find(requests_, event.id, &Request::id);
            if (request == requests_.end()) continue;
            request->ready |= event.prompt_ready_at.has_value();
            request->granted -= static_cast<int>(event.tokens.size());
            request->tokens.insert(request->tokens.end(), event.tokens.begin(), event.tokens.end());
            request->finish = event.finish;
            if (event.mtp) mtp_.push_back(*event.mtp);
            if (event.finish == ServingFinishReason::Error) return fail(event.error);
        }
        const auto failure = runner_.servingBatchFailure();
        return failure.empty() || fail(failure);
    }

    void BenchmarkSession::clear()
    {
        for (const auto &request : requests_)
            if (request.finish == ServingFinishReason::None) runner_.cancelServingRequest(request.id);
        while (std::ranges::any_of(requests_, [](const auto &request) { return request.finish == ServingFinishReason::None; }))
            if (!step()) break;
        requests_.clear();
    }

    bool BenchmarkSession::start(const std::vector<std::vector<std::int32_t>> &prompts, const SamplingParams &sampling,
        const std::vector<std::int32_t> &stop_tokens)
    {
        clear();
        error_.clear();
        const int group = static_cast<int>(prompts.size());
        if (capacity_ < group)
        {
            if (capacity_) runner_.endServingBatch();
            capacity_ = runner_.beginServingBatch(group) ? group : 0;
            if (!capacity_) return fail(runner_.lastError());
        }
        for (const auto &prompt : prompts)
        {
            ServingBatchRequest request;
            request.id = ++last_id_;
            request.prompt = prompt;
            request.max_new_tokens = std::max(1, runner_.config().max_seq_len - static_cast<int>(prompt.size()));
            request.sampling = sampling;
            request.stop_tokens = stop_tokens;
            request.paced = true;
            requests_.push_back({.id = request.id});
            if (!runner_.submitServingRequest(std::move(request))) return fail(runner_.lastError());
        }
        while (!std::ranges::all_of(requests_, &Request::ready))
            if (!step()) return false;
        return true;
    }

    GenerationBatchResult BenchmarkSession::decode(int budget)
    {
        GenerationBatchResult result;
        for (auto &request : requests_)
            if (request.finish == ServingFinishReason::None && request.granted < budget)
            {
                runner_.grantServingTokens(request.id, budget - request.granted);
                request.granted = budget;
            }
        const auto served = [](const Request &request) {
            return !request.tokens.empty() || request.finish != ServingFinishReason::None; };
        while (!std::ranges::all_of(requests_, served))
            if (!step())
            {
                result.error = error_;
                return result;
            }
        bool complete = true;
        for (auto &request : requests_)
        {
            complete &= request.finish != ServingFinishReason::None || request.granted <= 0;
            auto &own = result.requests.emplace_back();
            own.is_complete = request.finish == ServingFinishReason::Stop;
            own.reached_context_limit = request.finish == ServingFinishReason::Length;
            own.tokens = std::exchange(request.tokens, {});
        }
        if (complete) clear();
        return result;
    }

    void BenchmarkSession::addTo(PrefixRuntimeStateSnapshot &snapshot) const
    {
        for (const auto &report : mtp_)
        {
            snapshot.mtp_draft_steps += report.summary.draft_steps;
            snapshot.mtp_accepted_tokens += report.summary.accepted_tokens;
            snapshot.mtp_rejected_tokens += report.summary.rejected_tokens;
            snapshot.mtp_rollbacks += report.summary.rollbacks;
            snapshot.mtp_verifier_runs += report.verifier_runs;
            snapshot.mtp_verifier_token_count += report.verifier_tokens;
            snapshot.mtp_depth_policy_updates += report.summary.depth_policy_updates;
            snapshot.mtp_current_depth = report.summary.current_depth;
        }
    }
} // namespace llaminar2
