/**
 * @file ServingDraftScheduler.h
 * @brief Cross-request load-dependent speculative verification scheduler (Issue #135).
 *
 * Shared between DSpark block drafters and LearnedNextN drafters on CPU, CUDA, and ROCm.
 * Runs pure arithmetic over device-resident inputs with zero host round-trips, zero
 * dynamic allocation, and zero padding rows.
 *
 * Sampling exactness invariant:
 *   At every iteration, only the next un-admitted proposal (req, admitted[req]) of each
 *   active request is inspected. Admission stops at the first iteration where the best
 *   frontier proposal does not strictly improve expected committed tokens per nanosecond:
 *       (expected_progress + best_p) * cost(total_rows) > expected_progress * cost(total_rows + 1)
 *   Because later proposals are never inspected when deciding whether proposal j is
 *   verified, proposal j's own value cannot influence its own verification decision.
 */
#pragma once

#include "kernels/common/ServingStepRules.h"

#include <cfloat>
#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_SERVING_DRAFT_SCHED_HD __host__ __device__ inline
#else
#define LLAMINAR_SERVING_DRAFT_SCHED_HD inline
#endif

namespace llaminar2::serving_draft
{

/** @brief Measured or admitted target-forward cost curve over total live rows. */
struct TargetRowCostCurve
{
    const std::uint64_t *cost_ns = nullptr; ///< Indexed by total_rows in [0..entries-1].
    std::uint32_t entries = 0;

    /** @return True when the curve can price every row count in [1..max_rows]. */
    [[nodiscard]] LLAMINAR_SERVING_DRAFT_SCHED_HD bool covers(std::uint32_t max_rows) const noexcept
    {
        return cost_ns != nullptr && entries > max_rows;
    }

    /** @return Cost in nanoseconds for @p total_rows (0 if out of range). */
    [[nodiscard]] LLAMINAR_SERVING_DRAFT_SCHED_HD std::uint64_t operator()(std::uint32_t total_rows) const noexcept
    {
        return (cost_ns && total_rows < entries) ? cost_ns[total_rows] : 0u;
    }
};

/** @brief Affine target-forward cost model: base_ns + per_row_ns * total_rows. */
struct AffineRowCost
{
    std::uint64_t base_ns = 0;
    std::uint64_t per_row_ns = 0;

    [[nodiscard]] LLAMINAR_SERVING_DRAFT_SCHED_HD std::uint64_t operator()(std::uint32_t total_rows) const noexcept
    {
        return base_ns + per_row_ns * static_cast<std::uint64_t>(total_rows);
    }
};

/** @brief Overflow-safe logistic sigmoid for DSpark confidence logits. */
[[nodiscard]] LLAMINAR_SERVING_DRAFT_SCHED_HD double stableSigmoid(double logit) noexcept
{
    const double e = std::exp(-std::fabs(logit));
    return logit < 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e);
}

/**
 * @brief Compute cumulative survival probabilities from raw DSpark confidence logits.
 * @param raw_logits  @p count raw logits for proposals 0..count-1.
 * @param count       Number of available proposals (<= kMaxDrafts).
 * @param out_surv    Output cumulative survival probabilities prod_{t<=j} sigmoid(raw_logits[t]).
 * @return True if all logits were finite.
 */
[[nodiscard]] LLAMINAR_SERVING_DRAFT_SCHED_HD bool dsparkConfidenceSurvival(
    const float *raw_logits, std::uint32_t count, double *out_surv) noexcept
{
    if (!out_surv || (count > 0 && !raw_logits)) return false;
    double surv = 1.0;
    for (std::uint32_t j = 0; j < count; ++j)
    {
        const double c = raw_logits[j];
        if (!(c >= -FLT_MAX && c <= FLT_MAX)) return false;
        surv *= stableSigmoid(c);
        out_surv[j] = surv;
    }
    return true;
}

/**
 * @brief Compute cumulative survival probabilities for LearnedNextN from running acceptance counts.
 *
 * Uses a Beta(alpha, beta) smoothed acceptance rate so fresh requests start near a
 * sensible prior instead of collapsing to 0 or 1.
 *
 * @param accepted  Accepted draft tokens observed so far for this request.
 * @param drafted   Draft tokens verified so far for this request.
 * @param count     Number of candidate proposals to score.
 * @param out_surv  Output cumulative survival probabilities p^(j+1).
 * @param prior_alpha  Pseudo-accepted count (default 2.0).
 * @param prior_beta   Pseudo-rejected count (default 2.0).
 */
LLAMINAR_SERVING_DRAFT_SCHED_HD void nextnSurvivalEstimate(
    std::uint32_t accepted, std::uint32_t drafted, std::uint32_t count, double *out_surv,
    double prior_alpha = 2.0, double prior_beta = 2.0) noexcept
{
    const double clamped_acc = accepted <= drafted ? static_cast<double>(accepted) : static_cast<double>(drafted);
    const double p = (clamped_acc + prior_alpha) / (static_cast<double>(drafted) + prior_alpha + prior_beta);
    double surv = 1.0;
    for (std::uint32_t j = 0; j < count; ++j)
    {
        surv *= p;
        out_surv[j] = surv;
    }
}

/** @brief Input to cross-request load-dependent draft verification scheduling. */
struct CrossRequestDraftInput
{
    std::uint32_t requests = 0;                                         ///< Live decode requests in this step (<= kMaxSeats).
    std::uint32_t capacity[serving_step::kMaxSeats]{};                  ///< Feasible proposals per request (<= kMaxDrafts).
    double survival[serving_step::kMaxSeats][serving_step::kMaxDrafts]{}; ///< Cumulative survival probability for proposal j.
    std::uint32_t max_total_rows = 0;                                   ///< Total live-row budget across all requests (anchors + drafts).
};

/** @brief Output of cross-request load-dependent draft verification scheduling. */
struct CrossRequestDraftSchedule
{
    bool valid = false;
    std::uint32_t admitted[serving_step::kMaxSeats]{}; ///< Drafts admitted per request (0..capacity[i]).
    std::uint32_t total_rows = 0;                      ///< Sum of (1 + admitted[i]) across all requests.
    double expected_progress = 0.0;                    ///< Expected committed tokens for this target forward.
};

/**
 * @brief Admit speculative proposals across all active requests while expected tok/s rises.
 *
 * Uses exact Algorithm 1 / §5.2 frontier scanning:
 *  - Every active request contributes 1 mandatory anchor row and 1.0 expected progress.
 *  - On each iteration, only each request's next un-admitted proposal (admitted[i]) is
 *    considered. The single proposal with the highest survival probability is tested
 *    against the marginal cost of growing the target forward from R to R+1 rows.
 *  - Ties break deterministically by lowest request index.
 *  - Stops immediately when the best frontier proposal fails to strictly raise progress/cost.
 */
template <class CostFn>
[[nodiscard]] LLAMINAR_SERVING_DRAFT_SCHED_HD CrossRequestDraftSchedule scheduleCrossRequestDrafts(
    const CrossRequestDraftInput &in, const CostFn &cost_ns) noexcept
{
    CrossRequestDraftSchedule out{};
    if (in.requests == 0 || in.requests > serving_step::kMaxSeats || in.max_total_rows < in.requests) return out;
    const double base_cost = static_cast<double>(cost_ns(in.requests));
    if (base_cost <= 0.0) return out;

    out.valid = true;
    out.total_rows = in.requests;
    out.expected_progress = static_cast<double>(in.requests);
    double current_cost = base_cost;

    while (out.total_rows < in.max_total_rows)
    {
        std::uint32_t best_req = serving_step::kMaxSeats;
        double best_p = -1.0;
        for (std::uint32_t i = 0; i < in.requests; ++i)
        {
            const std::uint32_t k = out.admitted[i];
            if (k >= in.capacity[i] || k >= serving_step::kMaxDrafts) continue;
            const double p = in.survival[i][k];
            if (p > best_p)
            {
                best_p = p;
                best_req = i;
            }
        }
        if (best_req == serving_step::kMaxSeats || best_p <= 0.0) break;

        const double next_cost = static_cast<double>(cost_ns(out.total_rows + 1u));
        if (next_cost <= 0.0) break;

        const double next_progress = out.expected_progress + best_p;
        // Cross-multiply to avoid division rounding drift:
        //   next_progress / next_cost > expected_progress / current_cost
        if (!(next_progress * current_cost > out.expected_progress * next_cost)) break;

        ++out.admitted[best_req];
        ++out.total_rows;
        out.expected_progress = next_progress;
        current_cost = next_cost;
    }
    return out;
}

/** @brief Contiguous, zero-padding packed verification rows for heterogeneous request widths. */
struct MixedVerificationBatch
{
    std::uint32_t requests = 0;
    std::uint32_t total_rows = 0;
    std::uint32_t req_first_row[serving_step::kMaxSeats]{};
    std::uint32_t req_width[serving_step::kMaxSeats]{};
    std::uint32_t row_seat[serving_step::kMaxBodyRows]{};
    std::uint32_t row_position[serving_step::kMaxBodyRows]{};
};

/**
 * @brief Pack active requests with different verification lengths into one live-row buffer.
 * @return True if all requests fit within @c kMaxBodyRows without padding.
 */
[[nodiscard]] LLAMINAR_SERVING_DRAFT_SCHED_HD bool packMixedVerificationRows(
    std::uint32_t requests,
    const std::uint32_t *seats,
    const std::uint32_t *positions,
    const std::uint32_t *admitted_drafts,
    MixedVerificationBatch &out) noexcept
{
    out = MixedVerificationBatch{};
    if (!seats || !positions || !admitted_drafts || requests > serving_step::kMaxSeats) return false;
    std::uint32_t cursor = 0;
    for (std::uint32_t i = 0; i < requests; ++i)
    {
        const std::uint32_t width = 1u + admitted_drafts[i];
        if (cursor + width > serving_step::kMaxBodyRows) return false;
        out.req_first_row[i] = cursor;
        out.req_width[i] = width;
        for (std::uint32_t r = 0; r < width; ++r)
        {
            out.row_seat[cursor + r] = seats[i];
            out.row_position[cursor + r] = positions[i] + r;
        }
        cursor += width;
    }
    out.requests = requests;
    out.total_rows = cursor;
    return true;
}

/**
 * @brief Globally optimal cross-request verified depth schedule for a completed DSpark drafting phase (Track 112 + Track 106 / Issue #135).
 *
 * Uses @c w.draft_confidence[i * kMaxDrafts + j] quantized to Q20 survival probabilities in @c s.sched_surv_q20
 * (zero local/stack arrays, bit-exact across cards) and scans ALL total live row counts R in [R_mandatory .. R_max]
 * by greedily advancing the maximum-survival frontier proposal (exact polymatroid optimum E*(R) for every R because
 * cumulative survival is non-increasing along each request). Picks the smallest global maximizer of E*(R) / T(R) via
 * exact 64-bit integer cross-product comparison (Track 112 select_spec / integer_scan_exact), including exact lookahead
 * across target wave boundaries (B, 2B, ...). Fixed/Observe seats stay locked at their configured depth.
 *
 * Sampling exactness: every DSpark confidence logit c_j depends only on anchor and deterministic greedy proposals
 * 0..j-1, never on any target sample, so the target's output sequence is pathwise bit-exact for both greedy and
 * stochastic sampling (TransactionalHeterogeneousMTP.lean position_keyed_rng_noninterference).
 */
LLAMINAR_SERVING_DRAFT_SCHED_HD void scheduleStepDrafts(serving_step::State &s, serving_step::Window &w) noexcept
{
    if (!s.block_drafts || !s.confidence_scheduled || !s.depth_policies || !s.most_body_rows) return;
    const std::uint32_t n = w.step.decode_rows;
    if (!n || n > serving_step::kMaxSeats) return;

    const std::uint32_t B = s.most_body_rows;
    const std::uint32_t w_draft = !s.batched_block_drafts ? 1u : (B < 8u ? B : 8u);
    const std::uint64_t base_us = s.cost_target_base_us ? s.cost_target_base_us : 6000u;
    const std::uint64_t row_us = s.cost_target_row_us ? s.cost_target_row_us : 970u;
    const std::uint64_t start_us = s.cost_draft_start_us ? s.cost_draft_start_us : 1200u;
    const std::uint64_t per_us = s.cost_draft_per_us ? s.cost_draft_per_us : 300u;

    std::uint32_t drafted_requests = 0u;
    std::uint32_t mandatory_rows = 0u;
    std::uint64_t mandatory_reward_q20 = 0u;
    std::uint32_t movable_count = 0u;
    std::uint32_t total_extra_cap = 0u;

    for (std::uint32_t i = 0u; i < n; ++i)
    {
        s.sched_cap[i] = s.sched_admitted[i] = s.sched_best[i] = 0u;
        const std::uint32_t seat = w.step.decode_seat[i];
        const std::uint32_t d = w.step.drafts[i] < serving_step::kMaxDrafts ? w.step.drafts[i] : serving_step::kMaxDrafts;
        if (d) ++drafted_requests;
        const float *logits = w.draft_confidence + static_cast<std::size_t>(i) * serving_step::kMaxDrafts;
        if (d && serving_step::moving(s, seat))
        {
            ++movable_count;
            ++mandatory_rows;
            mandatory_reward_q20 += serving_step::kUnit;
            double surv = 1.0;
            bool finite = true;
            for (std::uint32_t j = 0u; j < d; ++j)
            {
                const double c = logits[j];
                if (!(c >= -FLT_MAX && c <= FLT_MAX)) { finite = false; break; }
                surv *= stableSigmoid(c);
                const std::uint32_t q = static_cast<std::uint32_t>(surv * static_cast<double>(serving_step::kUnit) + 0.5);
                s.sched_surv_q20[i * serving_step::kMaxDrafts + j] = q <= serving_step::kUnit ? q : serving_step::kUnit;
            }
            if (finite)
            {
                s.sched_cap[i] = d;
                total_extra_cap += d;
            }
        }
        else
        {
            mandatory_rows += 1u + d;
            mandatory_reward_q20 += serving_step::kUnit;
            if (d)
            {
                double surv = 1.0;
                bool finite = true;
                std::uint64_t locked_add = 0u;
                for (std::uint32_t j = 0u; j < d; ++j)
                {
                    const double c = logits[j];
                    if (!(c >= -FLT_MAX && c <= FLT_MAX)) { finite = false; break; }
                    surv *= stableSigmoid(c);
                    locked_add += static_cast<std::uint64_t>(surv * static_cast<double>(serving_step::kUnit) + 0.5);
                }
                if (!finite)
                {
                    s.growth[seat] = serving_step::kUnit;
                    locked_add = 0u;
                    for (std::uint32_t j = 0u; j < d; ++j) locked_add += serving_step::advanceSurvival(s, seat, j);
                }
                mandatory_reward_q20 += locked_add;
            }
        }
    }
    if (!movable_count) return;

    const std::uint64_t sunk_draft_us = drafted_requests
        ? (start_us * serving_step::turns(drafted_requests, w_draft) + per_us * drafted_requests) : 0ull;
    const auto step_cost_us = [&](std::uint32_t total_rows) -> std::uint64_t {
        return sunk_draft_us + base_us * serving_step::turns(total_rows, B) + row_us * total_rows;
    };

    std::uint32_t cur_rows = mandatory_rows;
    std::uint64_t cur_reward = mandatory_reward_q20;
    std::uint64_t best_reward = cur_reward;
    std::uint64_t best_cost = step_cost_us(cur_rows);

    // Exact global scan over R = mandatory_rows .. mandatory_rows + total_extra_cap.
    // Because cumulative survival is non-increasing along every seat's chain, the greedy frontier
    // prefix at step (R - mandatory_rows) attains the exact global maximum E*(R) over all vectors
    // summing to R. Updating only on strict cross-product increase gives the exact Track 112 smallest
    // global maximizer across all wave boundaries (B, 2B, ...).
    for (std::uint32_t added = 0u; added < total_extra_cap; ++added)
    {
        std::uint32_t best_req = serving_step::kMaxSeats;
        std::uint32_t best_q = 0u;
        for (std::uint32_t i = 0u; i < n; ++i)
        {
            const std::uint32_t k = s.sched_admitted[i];
            if (k >= s.sched_cap[i]) continue;
            const std::uint32_t q = s.sched_surv_q20[i * serving_step::kMaxDrafts + k];
            if (q > best_q)
            {
                best_q = q;
                best_req = i;
            }
        }
        if (best_req == serving_step::kMaxSeats || !best_q) break;

        ++s.sched_admitted[best_req];
        ++cur_rows;
        cur_reward += best_q;
        const std::uint64_t cur_cost = step_cost_us(cur_rows);
        if (cur_reward * best_cost > best_reward * cur_cost)
        {
            best_reward = cur_reward;
            best_cost = cur_cost;
            for (std::uint32_t i = 0u; i < n; ++i) s.sched_best[i] = s.sched_admitted[i];
        }
    }

    for (std::uint32_t i = 0u; i < n; ++i)
    {
        const std::uint32_t seat = w.step.decode_seat[i];
        if (!w.step.drafts[i] || !serving_step::moving(s, seat)) continue;
        w.step.drafts[i] = s.sched_best[i];
        const auto *p = serving_step::policyOf(s, seat);
        const std::uint32_t min_d = p[sampling_math::kDeviceGenerationControlMinimumDraftDepth] > 0
            ? static_cast<std::uint32_t>(p[sampling_math::kDeviceGenerationControlMinimumDraftDepth]) : 1u;
        const std::uint32_t reported = s.sched_best[i] > min_d ? s.sched_best[i] : min_d;
        serving_step::Seat &to = s.seats[seat];
        if (to.rounds && reported != to.drafts) { to.drafts = reported; ++to.depth_changes; }
    }
}

} // namespace llaminar2::serving_draft
