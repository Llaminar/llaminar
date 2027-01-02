/**
 * @file RequestGenerationLane.h
 * @brief One HTTP request's generation interface.
 *
 * The chat handler prepares a request and pulls tokens through a lane, which
 * forwards them to the serving session that the runner owns (see
 * ServingBatchDriver). A lane is bound to exactly one request; destroying it
 * retires that request's generation state.
 */
#pragma once

#include "execution/runner/IOrchestrationRunner.h"

#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace llaminar2
{
    /** @brief Generation operations of one request (see file comment). */
    class IRequestGenerationLane
    {
    public:
        virtual ~IRequestGenerationLane() = default;

        /** @brief Start a fresh request (empty generation state). */
        virtual void beginRequest(const std::string &retention = {}, const std::string &cache_key = {}) = 0;

        /** @brief Install the request's sampling law. */
        virtual void setSamplingParams(const SamplingParams &params) = 0;

        /** @brief Install the tokens that terminate the request. */
        virtual void setStopTokens(const std::vector<int32_t> &tokens) = 0;

        /** @brief Embedding rows that replace those of placeholder tokens in the prompt (images). */
        virtual void setPromptRows(std::shared_ptr<const PromptEmbeddingRows> rows) = 0;

        /** @brief Bound the output of the request before its prompt is submitted. */
        virtual void setOutputBudget(int tokens) = 0;

        /** @brief Called in this order while prefill() waits. */
        struct PromptProgress
        {
            using Clock = std::chrono::steady_clock;
            std::function<void(Clock::time_point)> started; ///< The request has left the queue.
            std::function<void(Clock::time_point)> ready;   ///< Its prompt is computed.
        };

        /** @brief Submit the prompt and wait until it is computed; false with lastError() on failure. */
        virtual bool prefill(const std::vector<int32_t> &tokens, const PromptProgress &progress) = 0;

        /**
         * @brief Next committed tokens, at most @p max_tokens.
         *
         * An empty successful result means the request stopped (stop token).
         */
        virtual GenerationResult decodeStep(int max_tokens) = 0;

        /** @brief Whether a stream should ask for its first token alone, see IOrchestrationRunner::servesFirstTokenAlone(). */
        virtual bool servesFirstTokenAlone() const = 0;

        /** @brief Commit @p token as the next output instead of sampling. */
        virtual GenerationResult forceDecodeToken(int32_t token) = 0;

        virtual std::string lastError() const = 0;

        /** @brief Publish diagnostic stage timelines. */
        virtual void flushStageTimeline() = 0;

        /** @brief Runtime summary of this request, complete once it has ended. */
        virtual RequestRuntimeSummary requestRuntimeSummary() const = 0;
    };
} // namespace llaminar2
