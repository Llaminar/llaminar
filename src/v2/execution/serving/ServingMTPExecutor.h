/**
 * @file ServingMTPExecutor.h
 * @brief Seat-addressed MTP execution of the pooled CPU serving route.
 *
 * The serving session owns each request's sampler, verification law, depth
 * learner and output; the executor owns the pages and the model arithmetic.
 * One speculative round of the requests of a step:
 *
 *  1. `proposeServingDrafts(requests)` pairs each seat's pending main hidden
 *     row with the fed token (the token the session just decided and will feed
 *     next) in the predictor's shifted history, then proposes up to `depth`
 *     drafts for each. The selector of a request chooses every draft from the
 *     predictor logits (argmax, or its law's keyed sample), so proposals
 *     never consume another request's random draws, and it ends the chain when
 *     another draft is not worth its time. Chained proposal rows are
 *     seat-private and withdrawn before return.
 *  2. `forwardServingVerifier(requests)` stages [fed token, drafts] of
 *     requests on their main histories, with
 *     every row computed by the serial one-row decode program, and exposes
 *     every row's logits.
 *  3. The session decides each row exactly as serial decode would, then
 *     `settleServingVerifier(accepted)` publishes the fed token and the
 *     accepted drafts as history together; rejected rows never become history.
 *     The last accepted row's hidden state waits for the next round.
 *
 * Prompt chunks and plain decode rows still enter through
 * `IServingRowExecutor::forwardServingRows`; on an MTP seat the executor also
 * appends the shifted pairs those tokens complete.
 *
 * Requests share forwards, never rows. A request computes the same bytes alone
 * and in company.
 */
#pragma once

#include "execution/config/RuntimeConfig.h"

#include <cstdint>
#include <functional>
#include <span>
#include <vector>

namespace llaminar2
{
    class PooledServingSlotOwner;
    class CPUServingMTPState;

    /** @brief One proposed token, and whether the request wants another one behind it. */
    struct ServingDraft
    {
        int32_t token = -1;
        bool more = true;
    };
    /**
     * @brief Chooses draft @p depth_index of a seat from the predictor logits.
     * @param depth_index Zero for the first proposal of the round.
     * @param mtp_logits Vocabulary-wide predictor logits of that proposal.
     */
    using ServingDraftSelector = std::function<ServingDraft(int depth_index, std::span<const float> mtp_logits)>;

    /** @brief One request that wants drafts. */
    struct ServingDraftRequest
    {
        int slot = -1;                          ///< Serving seat.
        int32_t fed_token = -1;                 ///< The decided token the verifier will feed first.
        int depth = 0;                          ///< Most drafts: positive, at most maxServingDraftDepth().
        ServingDraftSelector select;            ///< Chooses the drafts of this request.
        std::vector<int32_t> *drafts = nullptr; ///< Receives them: at least one, fewer than depth only when the selector ended the chain.
    };

    /** @brief The rows of one request in a verifier. */
    struct ServingVerifierRequest
    {
        int slot = -1;                 ///< Serving seat.
        std::span<const int32_t> rows; ///< Its fed token, then its drafts: at most maxServingDraftDepth() + 1.
    };

    /** @brief Seat-addressed MTP rounds on the pooled CPU serving route. */
    class IServingMTPExecutor
    {
    public:
        virtual ~IServingMTPExecutor() = default;

        /**
         * @brief Lend the serving session's seat owner and MTP state bank; null pointers detach.
         * @return False when the owners do not match the runner's admitted geometry.
         */
        virtual bool bindServingMTP(PooledServingSlotOwner *seats, CPUServingMTPState *state) = 0;

        /** @return Admitted maximum draft depth (verifier rows minus one). */
        virtual int maxServingDraftDepth() const = 0;

        /**
         * @brief Pair the fed tokens with the pending rows of their seats and propose drafts.
         * @return False on a model or page failure (the seats are then unusable).
         */
        virtual bool proposeServingDrafts(std::span<const ServingDraftRequest> requests) = 0;

        /**
         * @brief Whether requests with different numbers of drafts can share a verifier.
         *
         * If not, every request of a verifier needs the same number of rows. Models that lay out the state of their
         * seats themselves still work this way.
         */
        virtual bool sharesVerifierAcrossDraftCounts() const = 0;

        /**
         * @brief Tentative verifier forward of one or more requests.
         * @return False on a model or page failure; nothing became history.
         */
        virtual bool forwardServingVerifier(std::span<const ServingVerifierRequest> requests) = 0;

        /** @return Logits of verifier row @p row of the @p request-th seat of the latest verifier forward, or null. */
        virtual const float *servingVerifierLogits(int request, int row) const = 0;

        /**
         * @brief Publish the fed tokens and the accepted drafts of the latest verifier.
         * @param accepted_rows For each of its seats the fed token plus accepted drafts (1..rows).
         * @return False when the accepted rows cannot be published.
         */
        virtual bool settleServingVerifier(std::span<const int> accepted_rows) = 0;

        /**
         * @brief Whether the verifier of the latest forwardServingVerifier() was
         *        refused before anything was submitted (pool pressure), so its
         *        seats are unchanged and one of them has to go.
         */
        virtual bool servingVerifierRefusedBeforeSubmission() const = 0;
    };

    /** @brief What a serving session needs to run MTP rounds on an executor's seats. */
    struct ServingMTPBinding
    {
        IServingMTPExecutor *executor = nullptr; ///< Seat-addressed rounds, behind the pool's step gates.
        MTPDepthPolicyConfig depth_policy;        ///< Resolved per-request depth learner policy.
        int configured_draft_tokens = 1;          ///< Fixed-mode draft count of that policy.
    };
} // namespace llaminar2
