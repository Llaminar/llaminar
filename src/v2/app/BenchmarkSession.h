/**
 * @file BenchmarkSession.h
 * @brief Requests of the benchmark in a serving session.
 *
 * The benchmark times a prompt and then its decode steps from outside. This
 * class gives it those two parts of requests that run in the session which also
 * serves HTTP: all requests of a group start together, and one call decodes the
 * next tokens of every request that still wants some.
 */
#pragma once

#include "execution/prefix_cache/PrefixStateSnapshot.h"
#include "execution/runner/IOrchestrationRunner.h"
#include "execution/serving/ServingBatch.h"

#include <cstdint>
#include <string>
#include <vector>

namespace llaminar2
{
    class BenchmarkSession final
    {
    public:
        explicit BenchmarkSession(IOrchestrationRunner &runner) : runner_(runner) {}
        ~BenchmarkSession();
        BenchmarkSession(const BenchmarkSession &) = delete;
        BenchmarkSession &operator=(const BenchmarkSession &) = delete;

        /** @brief Compute the prompts of a new group. @return False with lastError() set. */
        bool start(const std::vector<std::vector<std::int32_t>> &prompts, const SamplingParams &sampling,
            const std::vector<std::int32_t> &stop_tokens);
        /**
         * @brief Decode until every unfinished request has new tokens, at most @p budget for each.
         *
         * A group that has produced its whole budget is complete and leaves the session.
         */
        GenerationBatchResult decode(int budget);
        /** @brief Drop the group. */
        void clear();

        bool running() const noexcept { return !requests_.empty(); }
        const std::string &lastError() const noexcept { return error_; }
        /** @brief Add what the MTP rounds of all finished groups did. */
        void addTo(PrefixRuntimeStateSnapshot &snapshot) const;

    private:
        struct Request
        {
            std::uint64_t id = 0;
            std::vector<std::int32_t> tokens; ///< Not yet taken by decode().
            int granted = 0;                  ///< Tokens it may still produce.
            bool ready = false;
            ServingFinishReason finish = ServingFinishReason::None;
        };
        /** @brief One step of the session. @return False when it failed. */
        bool step();
        bool fail(std::string error);

        IOrchestrationRunner &runner_;
        std::vector<Request> requests_;
        std::uint64_t last_id_ = 0;
        int capacity_ = 0; ///< Of the open session; zero when none is open.
        std::string error_;
        std::vector<ServingMTPReport> mtp_;
    };
} // namespace llaminar2
