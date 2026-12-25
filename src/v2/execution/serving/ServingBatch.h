/**
 * @file ServingBatch.h
 * @brief Request and event types of the runner-owned continuous-batching
 *        serving session.
 *
 * `OrchestrationRunner` is the sole lifecycle authority: callers submit
 * immutable prepared requests and drive shared execution steps; the runner
 * owns slot admission, per-row sampling, stop handling, cancellation and
 * retirement. A step advances every resident request together, and a new
 * request enters a free slot while the others keep decoding.
 */
#pragma once

#include "execution/prefix_cache/PrefixCacheStats.h"
#include "utils/Sampler.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    struct PromptEmbeddingRows;

    /** @brief Typed submission outcome (design §5.4 PKV-05). */
    enum class ServingSubmissionOutcome : std::uint8_t
    {
        Direct,  ///< Admitted into a resident slot immediately (free slot).
        Queued,  ///< Accepted into the bounded queue; a slot opens later.
        Refused, ///< Rejected typed (invalid, duplicate id, sealed, full queue);
                 ///< the caller's response incarnation is never minted.
    };

    /** @brief Immutable prepared request submitted to the serving session. */
    struct ServingBatchRequest
    {
        std::uint64_t id = 0;              ///< Caller-unique request identity.
        std::vector<int32_t> prompt;       ///< Non-empty prompt token IDs.
        SamplingParams sampling;           ///< Request-local sampling law.
        int max_new_tokens = 0;            ///< Positive output-token budget.
        std::vector<int32_t> stop_tokens;  ///< Tokens that terminate the request.
        /**
         * @brief Output pacing: when true the request produces tokens only
         *        against explicit grants (grantServingTokens) or forced tokens
         *        (forceServingToken); its prompt still prefills immediately.
         *        When false it decodes until it finishes.
         */
        bool paced = false;
        /**
         * @brief Diagnostic: report a digest of the exact logits bytes behind
         *        every token decision (ServingBatchEvent::logit_digests), to
         *        prove batch composition never changes a request's arithmetic.
         */
        bool record_logit_digests = false;
        /** @brief Diagnostic: report the complete logits as well (ServingBatchEvent::logits). */
        bool record_logits = false;
        /** @brief §8.4 standard retention fields (typed strings as parsed by
         * the HTTP frontend; the flow's resolver is the single typed path).
         * Empty = absent. The serving session forwards them verbatim to the
         * pooled prefix flow at slot admission. */
        std::string prompt_cache_retention;
        /** @brief Client's accounting label for a group of requests. It never
         * affects which prefixes the request may reuse. */
        std::string prompt_cache_key;
        /** @brief Embedding rows that replace those of placeholder tokens (images), or null. */
        std::shared_ptr<const PromptEmbeddingRows> prompt_rows;
        /** @brief What identifies a prompt with images in the prefix cache; the session sets it. */
        std::vector<int32_t> prompt_key;

        /** @return The tokens that two requests must have in common to share a prefix. */
        const std::vector<int32_t> &prefixKey() const noexcept { return prompt_rows ? prompt_key : prompt; }
    };

    /** @brief Why a serving request stopped producing tokens. */
    enum class ServingFinishReason : std::uint8_t
    {
        None,      ///< Still running.
        Stop,      ///< A stop token was produced. It is the last output token.
        Length,    ///< The output budget or context capacity was reached.
        Cancelled, ///< The caller cancelled the request.
        Error      ///< Admission or execution failed for this request.
    };

    /** @brief What the MTP rounds of one request did. */
    struct ServingMTPReport
    {
        MTPRequestSummary summary;
        std::uint64_t verifier_runs = 0;
        std::uint64_t verifier_tokens = 0; ///< Fed tokens and drafts that these runs computed.
    };

    /** @brief Serving session occupancy (resident slots in use, waiting requests). */
    struct ServingBatchOccupancy
    {
        int resident = 0;              ///< Running requests, suspended ones included.
        int queued = 0;
        int suspended = 0;             ///< Running requests whose pages have moved out for others.
        std::uint64_t suspensions = 0; ///< How often that has happened in this session.
    };

    /** @brief Output of one request during one shared execution step. */
    struct ServingBatchEvent
    {
        std::uint64_t id = 0;
        /// Tokens committed during this step. A Stop finish ends with the
        /// sampled stop token (as the scalar decodeStep() returns it).
        std::vector<int32_t> tokens;
        ServingFinishReason finish = ServingFinishReason::None;
        /// When the request left the queue, and when its whole prompt was computed or found in the cache.
        std::optional<std::chrono::steady_clock::time_point> started_at, prompt_ready_at;
        int prompt_tokens = 0;        ///< Prompt length (reported once finished).
        int cached_prompt_tokens = 0; ///< Prompt tokens restored from the prefix cache.
        bool prefix_cache_enabled = false; ///< The request was admitted through the prefix cache.
        int prefix_matched_blocks = 0;     ///< Prefix-cache blocks restored into the slot.
        /// §8.3 pooled observations (pooled serving only): the request was
        /// restored from the pooled store (hit), the source tier the restore
        /// read ("disk", "ram" or "-" on a miss) and the matched logical
        /// blocks at the pooled page granularity.
        bool pooled_hit = false;
        bool recurrent_restored = false; ///< The pooled hit restored a recurrent checkpoint too.
        std::string pooled_source_tier;
        /// FNV-1a digests of the logits bytes of each decision in this step
        /// (only with ServingBatchRequest::record_logit_digests).
        std::vector<std::uint64_t> logit_digests;
        std::vector<float> logits; ///< The same decisions one after another (only with ServingBatchRequest::record_logits).
        /** @brief Record the logits of one decision as its request asks for. */
        void recordLogits(const ServingBatchRequest &request, std::span<const float> values)
        {
            if (request.record_logits) logits.insert(logits.end(), values.begin(), values.end());
            if (!request.record_logit_digests) return;
            std::uint64_t digest = 1469598103934665603ull;
            for (const auto byte : std::as_bytes(values)) digest = (digest ^ std::to_integer<std::uint64_t>(byte)) * 1099511628211ull;
            logit_digests.push_back(digest);
        }
        int completion_tokens = 0;    ///< Total committed output tokens so far.
        std::optional<ServingMTPReport> mtp; ///< With the finish of a request, when the server runs MTP.
        /// With the finish of a request that had the whole runner: the runner's own report.
        std::optional<RequestRuntimeSummary> runtime;
        std::string error;            ///< Diagnostic when finish == Error.

        [[nodiscard]] bool finished() const noexcept
        {
            return finish != ServingFinishReason::None;
        }
    };
} // namespace llaminar2
