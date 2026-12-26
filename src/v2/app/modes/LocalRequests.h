/**
 * @file LocalRequests.h
 * @brief Requests of a front end that has one user and one request at a time.
 *
 * Completion and chat run their requests in a serving session, as the HTTP
 * server does. The session of a conversation stays open, so that a later turn
 * finds the KV of the earlier ones.
 */
#pragma once

#include "execution/runner/IOrchestrationRunner.h"
#include "execution/serving/ServingBatch.h"

#include <cstdint>
#include <functional>
#include <span>
#include <string>

namespace llaminar2
{
    class ITokenizer;

    class LocalRequests final
    {
    public:
        /** @brief Receives output tokens, never the stop token. @return False to end the request. */
        using Output = std::function<bool(std::span<const std::int32_t>)>;

        /** @throws std::runtime_error When the runner cannot open a session. */
        explicit LocalRequests(IOrchestrationRunner &runner);
        ~LocalRequests();
        LocalRequests(const LocalRequests &) = delete;
        LocalRequests &operator=(const LocalRequests &) = delete;

        /**
         * @brief Run one request to its end on the calling thread.
         * @return Its last event, with the reason when it failed.
         */
        ServingBatchEvent run(ServingBatchRequest request, const Output &output);

    private:
        IOrchestrationRunner &runner_;
        std::uint64_t last_id_ = 0;
    };

    /** @return Output tokens that a prompt leaves room for: at most @p requested, or all with a negative one. */
    int localOutputTokens(int requested, int prompt, int context) noexcept;

    /**
     * @brief Run a request and write its text to standard output as it arrives.
     * @return Why it failed, or empty.
     */
    std::string printLocalResponse(IOrchestrationRunner &runner, const ITokenizer &tokenizer, ServingBatchRequest request);
} // namespace llaminar2
