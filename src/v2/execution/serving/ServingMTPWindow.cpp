/**
 * @file ServingMTPWindow.cpp
 * @brief The serving session's MTP decode window: one speculative round for every ready request.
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
 *  3. propose up to k drafts (each chosen by the request's law from the
 *     predictor logits, keyed by the request's seed and the logical position it
 *     proposes for); with the dynamic depth policy the learner ends the chain
 *     after a draft that is unlikely to pay for another one;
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
 * Requests share the forwards: step 3 runs for all of them together, and
 * steps 4 to 6 too. Models that need equal rows run steps 4 to 6 for all that
 * got the same number of drafts.
 */
#include "execution/serving/ServingSession.h"

#include "execution/mtp/MTPDynamicPolicy2.h"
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

        /** @return How far the predictor's first choice is ahead of its second, from 0 to 1. */
        float draftConfidence(std::span<const float> logits)
        {
            float first = -std::numeric_limits<float>::infinity(), second = first;
            for (const float value : logits)
                if (value > first) second = std::exchange(first, value);
                else if (value > second) second = value;
            return mtp2::mtpConfidenceFromLogitMargin(first, second);
        }

        /** @return Whether the depth policy decides after each draft if another one follows. */
        bool decidesPerDraft(const MTPDepthController &learner)
        {
            const auto &policy = learner.resolvedConfig();
            return policy.mode == MTPDepthPolicyMode::Dynamic && policy.min_depth > 0 && policy.use_generated_policy;
        }
    } // namespace

    std::optional<ServingMTPReport> ServingSession::mtpReport(const Row &row) const
    {
        const ServingMTPBinding *binding = executor_.servingMTP();
        if (!binding)
            return std::nullopt;
        auto report = row.mtp.rounds;
        auto &summary = report.summary;
        summary.enabled = true;
        summary.adaptive_depth_enabled = binding->depth_policy.mode != MTPDepthPolicyMode::Fixed;
        summary.depth_policy_mode = mtpDepthPolicyModeToString(binding->depth_policy.mode);
        summary.stochastic_verify = !row.request.sampling.is_greedy();
        summary.verify_mode = mtpVerifyModeToString(
            summary.stochastic_verify ? MTPVerifyMode::SpeculativeSampling : MTPVerifyMode::Greedy);
        if (const auto &learner = row.mtp.learner)
        {
            summary.current_depth = learner->currentDepth();
            summary.min_depth = learner->minDepth();
            summary.max_depth = learner->maxDepth();
            summary.depth_policy_updates = learner->stats().updates;
            summary.last_depth_policy_reason = toString(learner->lastDecision().reason);
        }
        const auto rate = [](std::uint64_t part, std::uint64_t whole) {
            return whole ? static_cast<double>(part) / static_cast<double>(whole) : 0.0;
        };
        summary.acceptance_rate = rate(summary.accepted_tokens, summary.draft_steps);
        summary.stochastic_acceptance_rate = rate(summary.stochastic_accepts, summary.stochastic_accept_tests);
        return report;
    }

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
        std::vector<std::vector<int>> verifier_rows;
        for (std::size_t i = 0; i < rows.size(); ++i)
            verifier_rows.emplace_back(static_cast<std::size_t>(depths[i]) + 1, rows_[rows[i]].last_token);
        const std::size_t vocab = static_cast<std::size_t>(vocab_);
        struct Round
        {
            std::size_t r;     ///< Its row of the session.
            int planned, base; ///< Depth asked for, and KV length P before the fed token.
            std::vector<int32_t> drafts;
            std::vector<std::vector<SamplingDistributionEntry>> distributions; ///< Of the drafts, for rejection.
        };
        std::vector<Round> rounds;
        for (const std::size_t index : planRows(rows, verifier_rows))
            if (index < rows.size())
                rounds.push_back({.r = rows[index], .planned = depths[index], .base = rows_[rows[index]].cached_tokens});
        if (rounds.empty())
            return true;

        // 3. Proposals, chosen by each request's law from the predictor.
        std::vector<ServingDraftRequest> requests;
        for (auto &round : rounds)
        {
            Row &row = rows_[round.r];
            if (row.mtp.law == MTPLaw::Rejection) round.distributions.resize(static_cast<std::size_t>(round.planned));
            row.mtp.learner->beginDraftTransaction();
            const bool per_draft = decidesPerDraft(*row.mtp.learner);
            requests.push_back({.slot = row.slot, .fed_token = row.last_token, .depth = round.planned,
                .select = [&round, &row, per_draft, vocab](int j, std::span<const float> logits) -> ServingDraft {
                    const bool more = !per_draft || row.mtp.learner->afterDraftHop(j, draftConfidence(logits));
                    if (row.mtp.law == MTPLaw::Greedy)
                        return {argmax(logits), more};
                    // Draft j proposes the token decided at position P + j + 1:
                    // the serial sample threshold of that position.
                    const SamplingParams &params = row.request.sampling;
                    auto distribution = row.sampler.compute_distribution(logits.data(), vocab, params);
                    const auto drafted = sampleMTPDistributionWithThreshold(
                        distribution, keyedThreshold(params, round.base + j + 1, MTPDraw::Sample));
                    if (row.mtp.law == MTPLaw::Rejection)
                        round.distributions[static_cast<std::size_t>(j)] = std::move(distribution);
                    return {drafted, more};
                }, .drafts = &round.drafts});
        }
        if (!mtp.proposeServingDrafts(requests) || !std::ranges::all_of(rounds, [](const Round &round) {
                return !round.drafts.empty() && round.drafts.size() <= static_cast<std::size_t>(round.planned); }))
            return false;

        // All requests share a verifier, or those with the same number of drafts where the model needs that.
        std::map<std::size_t, std::vector<Round *>> groups;
        for (auto &round : rounds) groups[mtp.sharesVerifierAcrossDraftCounts() ? 0 : round.drafts.size()].push_back(&round);
        for (auto &[key, group] : groups)
        {
            // 4. Verifier rows: the fed token, then the drafts.
            for (bool submitted = false; !submitted && !group.empty();)
            {
                std::vector<std::vector<int32_t>> tokens;
                std::vector<ServingVerifierRequest> verified;
                for (const auto *round : group)
                {
                    tokens.push_back({rows_[round->r].last_token});
                    tokens.back().insert(tokens.back().end(), round->drafts.begin(), round->drafts.end());
                }
                for (std::size_t i = 0; i < group.size(); ++i)
                    verified.push_back({.slot = rows_[group[i]->r].slot, .rows = tokens[i]});
                submitted = mtp.forwardServingVerifier(verified);
                if (submitted) break;
                if (!mtp.servingVerifierRefusedBeforeSubmission())
                    return false;
                // Pool pressure before anything was submitted: the newest
                // request fails; its peers keep their state and their drafts.
                const auto newest = std::ranges::max_element(group, {}, &Round::r);
                channels.finish[(*newest)->r] = ServingFinishReason::Error;
                channels.finish_error[(*newest)->r] = executor_.servingRowError().empty()
                    ? std::string("pooled KV pool is out of frames for this MTP round")
                    : executor_.servingRowError();
                PerfStatsCollector::addCounter("serving", "pool_step_refusals", 1.0, "serving_rows", "cpu");
                group.erase(newest);
            }
            if (group.empty())
                continue;

            // 5. Decide every row as serial decode would.
            std::vector<RoundDecision> decisions;
            std::vector<int> published;
            for (std::size_t i = 0; i < group.size(); ++i)
            {
                const auto &round = *group[i];
                const auto decision = decideMTPRound(round.r, round.base, round.drafts, round.distributions, channels,
                    [&](int j) { return mtp.servingVerifierLogits(static_cast<int>(i), j); });
                if (!decision)
                    return false;
                decisions.push_back(*decision);
                published.push_back(decision->published);
            }

            // 6. History: the fed tokens and the accepted drafts, together.
            if (!mtp.settleServingVerifier(published))
                return false;
            for (std::size_t i = 0; i < group.size(); ++i)
                recordMTPRound(group[i]->r, group[i]->planned, static_cast<int>(group[i]->drafts.size()), decisions[i], channels);
        }
        return true;
    }

    std::optional<ServingSession::RoundDecision> ServingSession::decideMTPRound(std::size_t r, int base,
        const std::vector<int32_t> &drafts, const std::vector<std::vector<SamplingDistributionEntry>> &distributions,
        MTPStepChannels &channels, const std::function<const float *(int)> &logits_of)
    {
        Row &row = rows_[r];
        row.needs_feed = false;
        const MTPLaw law = row.mtp.law;
        const SamplingParams &params = row.request.sampling;
        const std::size_t vocab = static_cast<std::size_t>(vocab_);
        const int depth = static_cast<int>(drafts.size());
        auto &summary = row.mtp.rounds.summary;
        RoundDecision round;
        for (int j = 0; j <= depth; ++j)
        {
            const float *logits = logits_of(j);
            if (!logits)
                return std::nullopt;
            round.published = j + 1;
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
                    distributions[static_cast<std::size_t>(j)], drafts[static_cast<std::size_t>(j)],
                    keyedThreshold(params, base + j + 1, MTPDraw::Accept),
                    keyedThreshold(params, base + j + 1, MTPDraw::Residual));
                if (!result.ok)
                    return std::nullopt;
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
            ++round.decided;
            if (law != MTPLaw::Rejection)
                accepted = j < depth && committed == drafts[static_cast<std::size_t>(j)];
            if (law != MTPLaw::Greedy && j < depth)
            {
                ++summary.stochastic_accept_tests;
                ++(accepted ? summary.stochastic_accepts : summary.stochastic_residual_samples);
            }
            else if (law != MTPLaw::Greedy)
                ++summary.stochastic_terminal_samples;
            if (channels.finish[r] != ServingFinishReason::None || !accepted)
                break;
            // The committed token is draft j, already in verifier row j + 1.
            row.needs_feed = false;
        }
        return round;
    }

    void ServingSession::recordMTPRound(std::size_t r, int planned, int depth, const RoundDecision &round,
                                        const MTPStepChannels &channels)
    {
        auto &mtp = rows_[r].mtp;
        auto &rounds = mtp.rounds;
        auto &learner = *mtp.learner;
        const int accepted_drafts = round.published - 1;
        const int tokens = depth + 1;
        const auto windows_before = learner.stats().windows;
        ++rounds.verifier_runs;
        rounds.verifier_tokens += static_cast<std::uint64_t>(tokens);
        rounds.summary.draft_steps += static_cast<std::uint64_t>(depth);
        rounds.summary.accepted_tokens += static_cast<std::uint64_t>(accepted_drafts);
        // A round is rejected when a draft is wrong, not when the request ended or has to wait.
        const bool rejected = accepted_drafts < depth && round.decided == round.published &&
            channels.finish[r] == ServingFinishReason::None;
        if (rejected)
        {
            ++rounds.summary.rejected_tokens;
            ++rounds.summary.rollbacks;
        }
        if (MTPPublicationWitness publication; round.decided > 0 &&
            MTPPublicationWitness::fromCounts(1 + round.decided, 1, round.published,
                channels.finish[r] == ServingFinishReason::Stop, &publication))
        {
            const int requested = learner.requestedDepthForStep();
            learner.recordStep(MTPDepthObservation{
                .requested_depth = requested,
                .effective_depth = depth,
                .accepted_speculative_prefix = accepted_drafts,
                .budget_limited = planned < requested,
                .rollback = accepted_drafts < depth,
                .newly_emitted_tokens = publication.newlyEmittedTokens(),
                .publication = publication,
            });
        }
        // The names that server certification looks for on every backend.
        const auto counted = [](const char *name, std::size_t value) {
            if (value) PerfStatsCollector::addCounter("mtp", name, static_cast<double>(value), "decode", "cpu");
        };
        counted("verifier_runs", 1);
        counted("verifier_tokens", static_cast<std::size_t>(tokens));
        counted("draft_steps", static_cast<std::size_t>(depth));
        counted("accepted_tokens", static_cast<std::size_t>(accepted_drafts));
        counted("rejected_tokens", rejected);
        counted("depth_policy_windows", learner.stats().windows - windows_before);
    }
} // namespace llaminar2
