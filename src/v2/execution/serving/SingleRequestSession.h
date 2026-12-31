/**
 * @file SingleRequestSession.h
 * @brief Serving session of a runner whose graphs hold one request at a time.
 *
 * GPU runners, runners over several devices or ranks, and models that keep
 * their own attention state have no serving rows: the KV cache, the sampler and
 * the MTP state of such a runner belong to one request. The session gives the
 * runner to one request after the other, in arrival order. One step starts a
 * request, computes its whole prompt, or produces its next tokens, so requests
 * are accepted, paced and cancelled while another one is running.
 */
#pragma once

#include "execution/serving/IServingSession.h"

#include <chrono>
#include <deque>
#include <optional>

namespace llaminar2
{
    class IOrchestrationRunner;

    class SingleRequestSession final : public IServingSession
    {
    public:
        /**
         * @param runner Runner whose request path this session owns; outlives it.
         * @param context Admitted context in tokens.
         * @param queue_capacity Requests that may wait besides the running one.
         */
        SingleRequestSession(IOrchestrationRunner &runner, int context, int queue_capacity);

        ServingSubmissionOutcome submit(ServingBatchRequest request, std::string &error) override;
        void cancel(std::uint64_t id) override;
        void grant(std::uint64_t id, int tokens) override;
        void force(std::uint64_t id, int32_t token) override;
        std::vector<ServingBatchEvent> step() override;
        bool idle() const override { return requests_.empty(); }
        bool hasRunnableWork() const override;
        ServingBatchOccupancy occupancy() const override;
        const std::string &failure() const override { return failure_; }
        void end() override;
        /** @brief Traces record shared forwards, which this session has none of. */
        void setTraceRecorder(std::shared_ptr<IServingTraceRecorder>) override {}

    private:
        /** @brief A request that waits or runs. */
        struct Request
        {
            ServingBatchRequest request;
            int granted = 0;             ///< Paced tokens it may still produce.
            std::deque<int32_t> forced;  ///< Tokens to commit instead of sampling.
            int completion_tokens = 0;
            bool cancelled = false;
            bool on_runner = false; ///< The runner holds state of this request.
            /// When it got the runner, and when the runner had computed its prompt.
            std::optional<std::chrono::steady_clock::time_point> started_at, prompt_ready_at;
            std::optional<RequestRuntimeSummary> runtime; ///< The runner's latest report.
        };

        Request *find(std::uint64_t id);
        static ServingBatchEvent eventOf(const Request &request);
        static bool mayDecide(const Request &request) noexcept
        {
            return !request.forced.empty() || !request.request.paced || request.granted > 0;
        }
        /** @brief Compute the prompt of the running request. @return Why that failed, or empty. */
        std::string computePrompt(Request &request);
        /** @brief Produce the next tokens of the running request into @p event. */
        void decode(Request &request, ServingBatchEvent &event);
        /** @brief Take the runner back from a request that ends. */
        void release(Request &request);

        IOrchestrationRunner &runner_;
        const int context_;
        const std::size_t queue_capacity_;
        std::deque<Request> requests_; ///< In arrival order; only the first one can run.
        std::string failure_;
    };
} // namespace llaminar2
