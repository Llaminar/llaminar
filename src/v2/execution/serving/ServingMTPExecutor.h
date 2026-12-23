/**
 * @file ServingMTPExecutor.h
 * @brief Seat-addressed MTP execution of the pooled CPU serving route.
 *
 * The serving session owns each request's sampler, verification law, depth
 * learner and output; the executor owns the pages and the model arithmetic.
 * One speculative round of a request on seat `s`:
 *
 *  1. `proposeServingDrafts(s, fed, depth, select)` pairs the seat's pending
 *     main hidden row with the fed token (the token the session just decided
 *     and will feed next) in the predictor's shifted history, then proposes
 *     up to `depth` drafts. The session's selector chooses every draft from the
 *     predictor logits (argmax, or its law's keyed sample), so proposals
 *     never consume another request's random draws, and it ends the chain when
 *     another draft is not worth its time. Chained proposal rows are
 *     seat-private and withdrawn before return.
 *  2. `forwardServingVerifier(s, rows)` stages `rows` = [fed token, drafts]
 *     on the main history, with every row computed by the serial one-row
 *     decode program, and exposes every row's logits.
 *  3. The session decides each row exactly as serial decode would, then
 *     `settleServingVerifier(s, accepted_rows)` publishes the fed token and
 *     the accepted drafts as history together; rejected rows never become
 *     history. The last accepted row's hidden state waits for the next round.
 *
 * Prompt chunks and plain decode rows still enter through
 * `IServingRowExecutor::forwardServingRows`; on an MTP seat the executor also
 * appends the shifted pairs those tokens complete.
 *
 * Each call addresses one seat. The work of one seat never depends on which
 * other seats run, so a request computes the same bytes alone and in company.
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
         * @brief Pair the fed token with the seat's pending row and propose drafts.
         * @param slot Serving seat.
         * @param fed_token The decided token the verifier will feed first.
         * @param depth Most drafts to propose (positive, at most maxServingDraftDepth()).
         * @param select The session's draft selector for this request.
         * @param drafts Receives the proposals: at least one, and fewer than @p depth
         *        only when the selector ended the chain.
         * @return False on a model or page failure (the seat is then unusable).
         */
        virtual bool proposeServingDrafts(int slot, int32_t fed_token, int depth,
                                          const ServingDraftSelector &select, std::vector<int32_t> &drafts) = 0;

        /**
         * @brief Tentative verifier forward of one seat.
         * @param slot Serving seat.
         * @param rows Fed token followed by the drafts (at most maxServingDraftDepth() + 1 rows).
         * @return False on a model or page failure; nothing became history.
         */
        virtual bool forwardServingVerifier(int slot, std::span<const int32_t> rows) = 0;

        /** @return Logits of verifier row @p row of the latest verifier forward, or null. */
        virtual const float *servingVerifierLogits(int row) const = 0;

        /**
         * @brief Publish the fed token and the accepted drafts of the seat's verifier.
         * @param accepted_rows Fed token plus accepted drafts (1..rows). A request that
         *        stops instead retires its seat, which withdraws the staged verifier.
         * @return False when the accepted rows cannot be published.
         */
        virtual bool settleServingVerifier(int slot, int accepted_rows) = 0;

        /**
         * @brief Whether the verifier of the latest forwardServingVerifier() was
         *        refused before anything was submitted (pool pressure), so the
         *        seat is unchanged and only that request fails.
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
