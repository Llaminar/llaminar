/**
 * @file ServingMTPWindow.cpp
 * @brief The serving session's MTP decode window: one speculative round per ready request.
 *
 * Ownership. The session owns every request's sampler, law, depth learner,
 * grant, forced tokens and output; the executor (`ServingMTPBinding`) owns
 * pages and model arithmetic. A round for a request whose last decided token
 * `fed` is not yet in its KV (KV length P):
 *
 *  1. depth k from the request's learner, bounded by its output budget,
 *     context and pacing grant (mtpRoundDepth);
 *  2. the pool's step plan decides whether the request grows now, with its
 *     real verifier row count k + 1;
 *  3. propose k drafts (each chosen by the request's law from the predictor
 *     logits, keyed by the request's seed and the logical position it
 *     proposes for);
 *  4. stage the verifier rows [fed, d1..dk]: row j's logits decide the token
 *     at logical position P + j + 1, exactly the serial decode row;
 *  5. decide rows in order with the serial decide, stopping at the first
 *     decision that differs from the next draft, at a stop or length finish,
 *     or when pacing withholds a decision (its logits are retained like
 *     serial decode's);
 *  6. settle the fed token and the accepted drafts as history together and
 *     record the learner's observation.
 *
 * Laws. Greedy and SerialEquivalent commit exactly the serial decoder's
 * tokens, so a request's output and logit digests do not depend on depth,
 * drafts or company. Rejection (a request without an authored seed) keeps
 * develop's probability-ratio acceptance with residual correction, keyed by
 * the request's resolved seed and logical position.
 *
 * Economy (M1.a): each request's verifier is its own forward. Grouping the
 * verifiers of a step into one ragged forward is the next slice.
 */
#include "execution/serving/ServingSession.h"

#include "execution/mtp/MTPRejectionSampler.h"
#include "kernels/common/SamplingMath.h"
#include "utils/PerfStatsCollector.h"

#include <algorithm>
#include <limits>

namespace llaminar2
{
    namespace
    {
        /** @brief Draw purposes of the position-keyed MTP thresholds (develop's numbering). */
        enum class MTPDraw : int
        {
            Sample = 0,
            Accept = 1,
            Residual = 2,
        };

        /** @return The request's keyed threshold for one logical output position and purpose. */
        float keyedThreshold(const SamplingParams &params, int logical_position, MTPDraw purpose)
        {
            return sampling_math::mtp_spec_threshold_from_seed(static_cast<std::uint64_t>(params.seed),
                                                               logical_position, static_cast<int>(purpose));
        }

        /** @return Index of the largest logit (first on ties). */
        int32_t argmax(std::span<const float> logits)
        {
            return static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
        }
    } // namespace

    int ServingSession::mtpRoundDepth(Row &row)
    {
        const ServingMTPBinding *binding = executor_.servingMTP();
        if (!binding || !binding->executor || !row.forced.empty())
            return 0;
        if (!row.mtp.learner)
        {
            const auto &params = row.request.sampling;
            row.mtp.law = params.is_greedy() ? MTPLaw::Greedy
                : row.mtp.seed_authored ? MTPLaw::SerialEquivalent : MTPLaw::Rejection;
            row.mtp.learner.emplace(binding->depth_policy, binding->configured_draft_tokens,
                row.mtp.law == MTPLaw::Greedy ? MTPVerifyMode::Greedy : MTPVerifyMode::SpeculativeSampling);
        }
        // A learner at depth zero decodes plainly this step; it counts the
        // bypass step so it can schedule its probe back into speculation.
        if (row.mtp.learner->requestedDepthForStep() == 0)
        {
            (void)row.mtp.learner->recordBypassStep();
            return 0;
        }
        // Decisions the round may make: k drafts plus the bonus row.
        long long decisions = static_cast<long long>(row.request.max_new_tokens) - row.completion_tokens;
        // Serial decode finishes by length once cached_tokens + 1 reaches the
        // context; the verifier's last row is decided at cached_tokens P + k + 1.
        decisions = std::min<long long>(decisions, static_cast<long long>(context_) - row.cached_tokens - 1);
        if (row.request.paced)
            decisions = std::min<long long>(decisions, row.grant);
        const long long depth = std::min<long long>({static_cast<long long>(row.mtp.learner->requestedDepthForStep()),
            static_cast<long long>(binding->executor->maxServingDraftDepth()), decisions - 1});
        return depth > 0 ? static_cast<int>(depth) : 0;
    }


    bool ServingSession::runMTPWindow(const std::vector<std::size_t> &rows, const std::vector<int> &depths,
                                      MTPStepChannels &channels)
    {
        if (rows.empty())
            return true;
        const ServingMTPBinding *binding = executor_.servingMTP();
        if (!binding || !binding->executor || rows.size() != depths.size())
            return false;
        IServingMTPExecutor &mtp = *binding->executor;

        // The pool's completion plan decides which requests grow now, by the
        // verifier rows each round stages. Held requests keep their state.
        std::vector<std::size_t> order(rows.size());
        for (std::size_t i = 0; i < rows.size(); ++i) order[i] = i;
        if (executor_.pooledConfigured())
        {
            std::vector<int> plan_slots;
            std::vector<std::vector<int>> plan_rows;
            for (std::size_t i = 0; i < rows.size(); ++i)
            {
                plan_slots.push_back(rows_[rows[i]].slot);
                plan_rows.emplace_back(static_cast<std::size_t>(depths[i]) + 1, rows_[rows[i]].last_token);
            }
            order = executor_.pooledStepPlan(plan_slots, plan_rows);
        }

        std::vector<int32_t> drafts;
        std::vector<int32_t> verifier;
        std::vector<std::vector<SamplingDistributionEntry>> draft_distributions;
        for (const std::size_t index : order)
        {
            if (index >= rows.size())
                continue;
            const std::size_t r = rows[index];
            Row &row = rows_[r];
            const int depth = depths[index];
            const int base = row.cached_tokens; // KV length P before the fed token
            const int32_t fed = row.last_token;
            const MTPLaw law = row.mtp.law;
            const SamplingParams &params = row.request.sampling;
            const std::size_t vocab = static_cast<std::size_t>(vocab_);

            // 3. Proposals, chosen by the request's law from the predictor.
            draft_distributions.assign(law == MTPLaw::Rejection ? static_cast<std::size_t>(depth) : 0u, {});
            const ServingDraftSelector select = [&](int j, std::span<const float> logits) -> int32_t {
                if (law == MTPLaw::Greedy)
                    return argmax(logits);
                // Draft j proposes the token decided at position P + j + 1:
                // the serial sample threshold of that position.
                auto distribution = row.sampler.compute_distribution(logits.data(), vocab, params);
                const auto drafted = sampleMTPDistributionWithThreshold(
                    distribution, keyedThreshold(params, base + j + 1, MTPDraw::Sample));
                if (law == MTPLaw::Rejection)
                    draft_distributions[static_cast<std::size_t>(j)] = std::move(distribution);
                return drafted;
            };
            if (!mtp.proposeServingDrafts(row.slot, fed, depth, select, drafts) ||
                drafts.size() != static_cast<std::size_t>(depth))
                return false;

            // 4. Verifier rows: the fed token, then the drafts.
            verifier.assign(1, fed);
            verifier.insert(verifier.end(), drafts.begin(), drafts.end());
            if (!mtp.forwardServingVerifier(row.slot, verifier))
            {
                if (!mtp.servingVerifierRefusedBeforeSubmission())
                    return false;
                // Pool pressure before anything was submitted: only this
                // request fails; its peers keep their state.
                channels.finish[r] = ServingFinishReason::Error;
                channels.finish_error[r] = executor_.servingRowError().empty()
                    ? std::string("pooled KV pool is out of frames for this MTP round")
                    : executor_.servingRowError();
                PerfStatsCollector::addCounter("serving", "pool_step_refusals", 1.0, "serving_rows", "cpu");
                continue;
            }
            row.needs_feed = false;

            // 5. Decide each verifier row as serial decode would.
            int published = 0; // verifier rows whose token is history (fed + accepted drafts)
            int decided = 0;
            for (int j = 0; j <= depth; ++j)
            {
                const float *logits = mtp.servingVerifierLogits(j);
                if (!logits)
                    return false;
                published = j + 1;
                row.cached_tokens = base + j + 1;
                std::copy(logits, logits + vocab, decisionLogits(row.slot));
                row.has_logits = true;
                if (row.forced.empty() && row.request.paced && row.grant <= 0)
                    break; // the decision waits for a grant, its logits retained
                std::optional<int32_t> token;
                bool accepted = false;
                if (law == MTPLaw::Rejection && j < depth && row.forced.empty())
                {
                    const auto target = row.sampler.compute_distribution(logits, vocab, params);
                    const auto result = sampleMTPRejectionRowFromDistributions(target,
                        draft_distributions[static_cast<std::size_t>(j)], drafts[static_cast<std::size_t>(j)],
                        keyedThreshold(params, base + j + 1, MTPDraw::Accept),
                        keyedThreshold(params, base + j + 1, MTPDraw::Residual));
                    if (!result.ok)
                        return false;
                    token = result.token;
                    accepted = result.accepted;
                }
                // The one serial decision (forced, grant, stop, length); the
                // rejection law supplies its token in place of the draw.
                auto &event = channels.event_of(row);
                const auto ended = decideRow(row, decisionLogits(row.slot), event, token);
                const int32_t committed = event.tokens.back();
                if (ended != ServingFinishReason::None)
                    channels.finish[r] = ended;
                ++decided;
                if (law != MTPLaw::Rejection)
                    accepted = j < depth && committed == drafts[static_cast<std::size_t>(j)];
                if (channels.finish[r] != ServingFinishReason::None || !accepted)
                    break;
                // The committed token is draft j, already in verifier row j + 1.
                row.needs_feed = false;
            }

            // 6. History: the fed token and the accepted drafts, together.
            if (!mtp.settleServingVerifier(row.slot, published))
                return false;
            const int accepted_drafts = published - 1;
            if (decided > 0)
            {
                MTPPublicationWitness publication;
                if (MTPPublicationWitness::fromCounts(1 + decided, 1, published,
                        channels.finish[r] == ServingFinishReason::Stop, &publication))
                {
                    const int requested = row.mtp.learner->requestedDepthForStep();
                    row.mtp.learner->recordStep(MTPDepthObservation{
                        .requested_depth = requested,
                        .effective_depth = depth,
                        .accepted_speculative_prefix = accepted_drafts,
                        .budget_limited = depth < requested,
                        .rollback = accepted_drafts < depth,
                        .newly_emitted_tokens = publication.newlyEmittedTokens(),
                        .publication = publication,
                    });
                }
            }
            PerfStatsCollector::addCounter("serving", "mtp_rounds", 1.0, "serving_rows", "cpu");
            PerfStatsCollector::addCounter("serving", "mtp_accepted_drafts", static_cast<double>(accepted_drafts),
                                           "serving_rows", "cpu");
            PerfStatsCollector::addCounter("serving", "mtp_proposed_drafts", static_cast<double>(depth),
                                           "serving_rows", "cpu");
        }
        return true;
    }
} // namespace llaminar2
