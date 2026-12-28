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

} // namespace llaminar2::serving_draft
