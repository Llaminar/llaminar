/**
 * @file ServingCostCalibration.h
 * @brief Portable probe planner and affine step cost-ledger fitter for runtime GPU serving calibration.
 *
 * Measures the four affine serving step costs (target fixed base, target marginal per-row,
 * drafter wave start overhead, drafter marginal per-request) once at startup on whatever GPU(s),
 * model weights, and quantization are live — eliminating hardcoded per-GPU cost curves.
 *
 * Pure host arithmetic with zero GPU dependencies so unit tests can exercise every regime directly.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace llaminar2::serving_cost
{

inline constexpr std::uint32_t kMaxCostUs = 100'000'000u; ///< 100 s safety ceiling; keeps 64-bit cross-products overflow-free.

/** @brief Minimal serving geometry needed to plan and fit startup cost calibration probes. */
struct CalibrationGeometry
{
    std::uint32_t seats = 0;
    std::uint32_t most_body_rows = 0;
    std::uint32_t most_drafts = 0;
    std::uint32_t block_drafts = 0;
    std::uint32_t batched_block_drafts = 0;
    std::uint32_t mixed_block_verify = 0;
    std::uint32_t context = 0;
    std::uint32_t frames = 0;
    std::uint32_t page_rows = 0;
};

/** @brief Fitted affine or 2-segment concave step cost ledger in microseconds for serving_step::State. */
struct StepCostLedger
{
    std::uint32_t target_base_us = 0;
    std::uint32_t target_row_us = 0;
    std::uint32_t draft_start_us = 0;
    std::uint32_t draft_per_us = 0;
    std::uint32_t target_knee_rows = 0; ///< Optional knee row count where grouped MoE amortization lowers slope (0 = single affine slope).
    std::uint32_t target_row_hi_us = 0; ///< Marginal per-row target cost above target_knee_rows (<= target_row_us when knee > 0).

    [[nodiscard]] constexpr bool valid() const noexcept
    {
        return target_base_us > 0u && target_row_us > 0u &&
            (!target_knee_rows || (target_row_hi_us > 0u && target_row_hi_us <= target_row_us));
    }
};

/** @brief Semantic role of each startup calibration probe. */
enum class ProbeRole : std::uint8_t
{
    Target1,        ///< P=1, k=0 -> T_target(1)
    Target2,        ///< P=2, k=0 -> T_target(2) (exact row match for Draft1)
    Draft1,         ///< P=1, k=1 -> T_target(2) + T_draft(1)
    TargetBatch2D,  ///< P=2*D_hi, k=0 -> T_target(2*D_hi) (exact row match for DraftBatchD)
    DraftBatchD,    ///< P=D_hi, k=1 -> T_target(2*D_hi) + T_draft(D_hi)
    DraftBatch2,    ///< P=2, k=1 (used only when D_hi==1 && seats>=2 && w_draft>=2 && B>=4)
    TargetHigh,     ///< High-row target probe via (P=D_hi, k=k_batch) or (P=1, k=k_hi)
    TargetPureHigh, ///< High-row pure target probe via (P=P_hi, k=0)
};

/** @brief One startup calibration probe configuration. */
struct CalibrationProbe
{
    ProbeRole role = ProbeRole::Target1;
    std::uint32_t seats = 0;        ///< Concurrent dummy requests P.
    std::uint32_t draft_depth = 0;  ///< Fixed draft depth k (0 = ordinary decode, no drafting).
    std::uint32_t warmup_steps = 1; ///< Decode steps before timing.
    std::uint32_t timed_steps = 3;  ///< Independent 1-step launches; median is taken.
    std::uint32_t max_output = 0;   ///< Per-seat output budget covering warmup + timed steps cleanly.
};

/** @brief Measured median step duration in microseconds for one probe. */
struct CalibrationSample
{
    CalibrationProbe probe{};
    double step_us = 0.0;
};

/** @return Maximum concurrent drafted requests per drafter wave (mirrors serving_step::mostDrafting). */
[[nodiscard]] inline std::uint32_t maxDraftBatch(const CalibrationGeometry &g) noexcept
{
    const std::uint32_t plain = g.seats < g.most_body_rows ? g.seats : g.most_body_rows;
    if (!g.block_drafts) return plain;
    if (!g.batched_block_drafts) return 1u;
    const std::uint32_t fit = 64u / g.block_drafts;
    const std::uint32_t cap = fit ? fit : 1u;
    return plain < cap ? plain : cap;
}

/** @return Median of non-empty finite timing samples (0.0 if empty). */
[[nodiscard]] inline double medianDurationUs(std::vector<double> values)
{
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const std::size_t n = values.size();
    return (n & 1u) ? values[n / 2u] : 0.5 * (values[n / 2u - 1u] + values[n / 2u]);
}

namespace detail
{
[[nodiscard]] inline std::uint32_t clampUs(double value, std::uint32_t floor_us) noexcept
{
    if (!(value >= 0.0) || !std::isfinite(value)) return floor_us;
    const double rounded = std::round(value);
    if (rounded <= static_cast<double>(floor_us)) return floor_us;
    if (rounded >= static_cast<double>(kMaxCostUs)) return kMaxCostUs;
    return static_cast<std::uint32_t>(rounded);
}

/** @return Safe (warmup_steps, timed_steps, max_output) that stays strictly inside @p g.context and @p g.block_drafts. */
[[nodiscard]] inline bool fitSteps(const CalibrationGeometry &g, std::uint32_t draft_depth, bool first_probe,
    std::uint32_t &warmup, std::uint32_t &timed, std::uint32_t &max_output) noexcept
{
    // After 1-token prompt + Permit, each seat starts decode at pages.rows == 1, outputs == 1.
    // On each step it appends at most (k + 1) rows, and draftsOf() requires:
    //   context - pages.rows > k, context - pages.rows >= block_drafts (when block_drafts != 0),
    //   and max_output - outputs > k.
    const std::uint32_t step_stride = draft_depth + 1u;
    const std::uint32_t tail_guard = std::max(step_stride, g.block_drafts);
    if (g.context <= 1u + tail_guard) return false;
    const std::uint32_t usable_rows = g.context - 1u - tail_guard;
    const std::uint32_t max_steps = 1u + usable_rows / step_stride;
    if (max_steps == 0u) return false;

    const std::uint32_t want_warmup = first_probe ? 2u : 1u;
    const std::uint32_t want_timed = 3u;
    if (max_steps >= want_warmup + want_timed)
    {
        warmup = want_warmup;
        timed = want_timed;
    }
    else if (max_steps >= 2u)
    {
        warmup = 1u;
        timed = std::min(want_timed, max_steps - 1u);
    }
    else
    {
        warmup = 0u;
        timed = 1u;
    }
    // 1 initial prompt output + (warmup + timed - 1) full steps before the final step + (k + 1) room on the final step.
    max_output = 1u + (warmup + timed) * step_stride + 1u;
    return true;
}

[[nodiscard]] inline std::uint32_t pagesNeededForSeat(const CalibrationGeometry &g, std::uint32_t max_output) noexcept
{
    if (!g.page_rows) return 1u;
    // serving_step::mostPages() budgets (prompt_tokens + max_output - 1), capped at context.
    const std::uint32_t rows = std::min(g.context, max_output);
    return (rows + g.page_rows - 1u) / g.page_rows;
}

[[nodiscard]] inline std::uint32_t maxSeatsFitting(const CalibrationGeometry &g, std::uint32_t max_output) noexcept
{
    const std::uint32_t per_seat = std::max(1u, pagesNeededForSeat(g, max_output));
    const std::uint32_t by_frames = g.frames / per_seat;
    return std::min({g.seats, g.most_body_rows, by_frames});
}
} // namespace detail

/**
 * @brief Plan the minimal set of matched startup probes needed to fit all four affine cost parameters.
 * @return Ordered list of probes, or empty if the geometry cannot execute even a single speculative step.
 */
[[nodiscard]] inline std::vector<CalibrationProbe> planCalibrationProbes(const CalibrationGeometry &g)
{
    std::vector<CalibrationProbe> probes;
    if (!g.seats || !g.most_body_rows || !g.most_drafts || !g.context || !g.frames || !g.page_rows)
        return probes;

    const std::uint32_t B = g.most_body_rows;
    const std::uint32_t w_draft = maxDraftBatch(g);
    const std::uint32_t k_hi = std::min(g.most_drafts, B > 1u ? B - 1u : 0u);
    if (!k_hi) return probes;

    const auto add = [&](ProbeRole role, std::uint32_t seats, std::uint32_t draft_depth) -> bool {
        if (!seats || seats > g.seats || seats * (draft_depth + 1u) > B) return false;
        if (draft_depth && seats > w_draft) return false;
        std::uint32_t warmup = 0u, timed = 0u, max_output = 0u;
        if (!detail::fitSteps(g, draft_depth, probes.empty(), warmup, timed, max_output)) return false;
        if (seats > detail::maxSeatsFitting(g, max_output)) return false;
        probes.push_back({role, seats, draft_depth, warmup, timed, max_output});
        return true;
    };

    // Determine seat capacity at k=0 and k=1 to pick the calibration regime.
    std::uint32_t w0 = 0u, t0 = 0u, out0 = 0u, w1 = 0u, t1 = 0u, out1 = 0u;
    if (!detail::fitSteps(g, 0u, true, w0, t0, out0) || !detail::fitSteps(g, 1u, false, w1, t1, out1))
        return probes;
    const std::uint32_t cap0 = detail::maxSeatsFitting(g, out0);
    const std::uint32_t cap1 = detail::maxSeatsFitting(g, out1);
    const std::uint32_t P_cap = std::min(cap0, cap1);
    if (P_cap == 0u) return probes;

    if (!add(ProbeRole::Target1, 1u, 0u)) return {};

    // Regime 2: Single-seat session (P_cap == 1).
    if (P_cap == 1u)
    {
        if (!add(ProbeRole::Draft1, 1u, 1u)) return {};
        if (k_hi >= 2u) (void)add(ProbeRole::TargetHigh, 1u, k_hi);
        return probes;
    }

    // Regime 1: Multi-seat session (P_cap >= 2).
    // Matched-row pair (2, 0) vs (1, 1) isolates draft(1) with zero target-row curvature bias.
    if (!add(ProbeRole::Target2, 2u, 0u)) return {};
    if (!add(ProbeRole::Draft1, 1u, 1u)) return {};

    // Matched-row batched pair (2*D_hi, 0) vs (D_hi, 1) isolates draft(D_hi) with zero curvature bias.
    const std::uint32_t D_hi = std::min({P_cap / 2u, w_draft, B / 2u, 4u});
    if (D_hi >= 2u)
    {
        if (add(ProbeRole::TargetBatch2D, 2u * D_hi, 0u) && add(ProbeRole::DraftBatchD, D_hi, 1u))
        {
            if (g.block_drafts)
            {
                const std::uint32_t k_batch = std::min(k_hi, B / D_hi - 1u);
                if (k_batch >= 2u) (void)add(ProbeRole::TargetHigh, D_hi, k_batch);
            }
            else if (cap0 > 2u * D_hi && B > 2u * D_hi)
            {
                const std::uint32_t P_hi = std::min({cap0, B, 16u});
                if (P_hi > 2u * D_hi) (void)add(ProbeRole::TargetPureHigh, P_hi, 0u);
            }
            return probes;
        }
    }

    // D_hi == 1 (either unbatched drafter w_draft == 1, or 2 <= P_cap <= 3).
    if (g.block_drafts && k_hi >= 2u)
        (void)add(ProbeRole::TargetHigh, 1u, k_hi);
    if (cap0 >= 4u)
        (void)add(ProbeRole::TargetPureHigh, std::min({cap0, B, 8u}), 0u);
    if (w_draft >= 2u && P_cap >= 2u && B >= 4u)
        (void)add(ProbeRole::DraftBatch2, 2u, 1u);
    return probes;
}

/**
 * @brief Fit the four affine serving step costs from measured probe samples.
 * @return Valid StepCostLedger, or zero-initialized invalid ledger if mandatory samples are missing.
 */
[[nodiscard]] inline StepCostLedger fitStepCostLedger(
    const CalibrationGeometry &g, std::span<const CalibrationSample> samples)
{
    const auto find = [&](ProbeRole role) -> const CalibrationSample * {
        for (const auto &s : samples)
            if (s.probe.role == role && s.step_us > 0.0 && std::isfinite(s.step_us)) return &s;
        return nullptr;
    };

    const auto *t1 = find(ProbeRole::Target1);
    const auto *d1 = find(ProbeRole::Draft1);
    if (!t1 || !d1) return {};

    const auto *t2 = find(ProbeRole::Target2);
    const auto *t2d = find(ProbeRole::TargetBatch2D);
    const auto *dd = find(ProbeRole::DraftBatchD);
    const auto *d2 = find(ProbeRole::DraftBatch2);
    const auto *thi = find(ProbeRole::TargetHigh);
    const auto *tpure = find(ProbeRole::TargetPureHigh);

    // Helper: fit affine y = base + row * x over target (R, T_target(R)) points using OLS with positive clamps.
    const auto fitTarget = [&](const std::vector<std::pair<double, double>> &pts, double &base_out, double &row_out) {
        if (pts.size() < 2u)
        {
            row_out = std::max(1.0, 0.1 * t1->step_us);
            base_out = std::max(1.0, t1->step_us - row_out);
            return;
        }
        double mx = 0.0, my = 0.0;
        for (const auto &[x, y] : pts) { mx += x; my += y; }
        mx /= static_cast<double>(pts.size());
        my /= static_cast<double>(pts.size());
        double sxx = 0.0, sxy = 0.0;
        for (const auto &[x, y] : pts)
        {
            const double dx = x - mx;
            sxx += dx * dx;
            sxy += dx * (y - my);
        }
        double row = (sxx > 0.0) ? (sxy / sxx) : 1.0;
        double base = my - row * mx;
        if (row < 1.0)
        {
            row = 1.0;
            base = std::max(1.0, t1->step_us - row);
        }
        else if (base < std::max(1.0, 0.05 * t1->step_us))
        {
            // Guard against superlinear noise driving intercept negative: anchor base cleanly and refit slope to max R.
            base = std::max(1.0, 0.1 * t1->step_us);
            const auto &hi = pts.back();
            row = std::max(1.0, (hi.second - base) / std::max(1.0, hi.first));
        }
        base_out = base;
        row_out = row;
    };

    double base_us = 1.0, row_us = 1.0, start_us = 0.0, per_us = 1.0;

    // Regime 2: Single-seat (no Target2 probe).
    if (!t2)
    {
        if (thi && thi->probe.seats == 1u && thi->probe.draft_depth >= 2u)
        {
            const double k_hi = static_cast<double>(thi->probe.draft_depth);
            if (g.block_drafts)
            {
                // Block drafter pays identical draft(1) for k=1 and k=k_hi: draft cancels out cleanly.
                row_us = std::max(1.0, (thi->step_us - d1->step_us) / (k_hi - 1.0));
                base_us = std::max(1.0, t1->step_us - row_us);
                const double draft1 = std::max(1.0, d1->step_us - t1->step_us - row_us);
                start_us = 0.0;
                per_us = draft1;
            }
            else
            {
                // Inline MTP at seats==1 always couples (row + draft(1)) per hop: preserve exact sum and base+row.
                const double per_k = std::max(2.0, (thi->step_us - t1->step_us) / k_hi);
                row_us = std::max(1.0, std::round(0.7 * per_k));
                per_us = std::max(1.0, per_k - row_us);
                start_us = 0.0;
                base_us = std::max(1.0, t1->step_us - row_us);
            }
        }
        else
        {
            const double delta = std::max(2.0, d1->step_us - t1->step_us);
            row_us = std::max(1.0, 0.5 * delta);
            per_us = std::max(1.0, delta - row_us);
            start_us = 0.0;
            base_us = std::max(1.0, t1->step_us - row_us);
        }
        return {
            detail::clampUs(base_us, 1u),
            detail::clampUs(row_us, 1u),
            detail::clampUs(start_us, 0u),
            detail::clampUs(per_us, 1u)
        };
    }

    // Regime 1: Multi-seat (Target2 matched-row baseline available).
    const double draft_1 = std::max(1.0, d1->step_us - t2->step_us);

    // Collect pure target (R, T_target(R)) points across the decode wave range.
    std::vector<std::pair<double, double>> target_pts;
    target_pts.emplace_back(1.0, t1->step_us);
    if (t2d)
        target_pts.emplace_back(static_cast<double>(t2d->probe.seats), t2d->step_us);
    if (thi && g.block_drafts)
    {
        if (t2d && dd && thi->probe.seats == dd->probe.seats && thi->probe.draft_depth > dd->probe.draft_depth)
        {
            const double r_hi = static_cast<double>(thi->probe.seats * (1u + thi->probe.draft_depth));
            const double t_hi = t2d->step_us + (thi->step_us - dd->step_us);
            if (t_hi > 0.0) target_pts.emplace_back(r_hi, t_hi);
        }
        else if (thi->probe.seats == 1u && thi->probe.draft_depth > d1->probe.draft_depth)
        {
            const double r_hi = static_cast<double>(1u + thi->probe.draft_depth);
            const double t_hi = t2->step_us + (thi->step_us - d1->step_us);
            if (t_hi > 0.0) target_pts.emplace_back(r_hi, t_hi);
        }
    }
    if (tpure)
        target_pts.emplace_back(static_cast<double>(tpure->probe.seats), tpure->step_us);

    // Include Target2 in the regression only when no larger R > 2 point was measured,
    // so low-R MoE curvature at R=1..2 does not double-weight the intercept.
    if (target_pts.size() < 2u)
        target_pts.emplace_back(2.0, t2->step_us);

    std::sort(target_pts.begin(), target_pts.end(), [](const auto &a, const auto &b) { return a.first < b.first; });
    std::uint32_t knee_rows = 0u;
    double row_hi_us = 0.0;
    // Detect genuinely concave grouped-MoE target cost curves across 3+ measured row points:
    // fit exact 2-segment piecewise-linear curve with knee at the mid point (e.g. R=8) when
    // high-batch marginal row slope is strictly lower than low-batch slope (< 92%).
    bool fitted_concave = false;
    if (target_pts.size() >= 3u)
    {
        const auto &p0 = target_pts.front();
        const auto &pm = target_pts[1];
        const auto &ph = target_pts.back();
        const double dx_lo = pm.first - p0.first;
        const double dx_hi = ph.first - pm.first;
        if (dx_lo >= 1.0 && dx_hi >= 1.0)
        {
            const double slope_lo = (pm.second - p0.second) / dx_lo;
            const double slope_hi = (ph.second - pm.second) / dx_hi;
            if (slope_lo >= 2.0 && slope_hi >= 1.0 && slope_hi < 0.92 * slope_lo)
            {
                double cand_base = p0.second - slope_lo * p0.first;
                double cand_lo = slope_lo;
                if (cand_base < std::max(1.0, 0.05 * t1->step_us))
                {
                    cand_base = std::max(1.0, 0.1 * t1->step_us);
                    cand_lo = std::max(1.0, (pm.second - cand_base) / std::max(1.0, pm.first));
                }
                if (slope_hi < 0.92 * cand_lo)
                {
                    base_us = cand_base;
                    row_us = cand_lo;
                    knee_rows = static_cast<std::uint32_t>(std::round(pm.first));
                    row_hi_us = slope_hi;
                    fitted_concave = true;
                }
            }
        }
    }
    if (!fitted_concave)
        fitTarget(target_pts, base_us, row_us);

    // Fit drafter affine parameters (start_us, per_us) over D in [1 .. w_draft].
    if (t2d && dd && dd->probe.seats >= 2u)
    {
        const double D = static_cast<double>(dd->probe.seats);
        const double draft_D = std::max(draft_1, dd->step_us - t2d->step_us);
        const double slope = (draft_D - draft_1) / (D - 1.0);
        if (slope <= 0.0)
        {
            per_us = 0.0;
            start_us = std::max(1.0, draft_1);
        }
        else if (draft_1 >= slope)
        {
            per_us = slope;
            start_us = draft_1 - slope;
        }
        else
        {
            start_us = 0.0;
            per_us = std::max(1.0, draft_D / D);
        }
    }
    else if (d2 && maxDraftBatch(g) >= 2u)
    {
        // Seats == 2..3 with batched drafter: interpolate target(4) cleanly from fitted target curve.
        const double target_4 = base_us + 4.0 * row_us;
        const double draft_2 = std::max(draft_1, d2->step_us - target_4);
        const double slope = draft_2 - draft_1;
        if (slope <= 0.0)
        {
            per_us = 0.0;
            start_us = std::max(1.0, draft_1);
        }
        else if (draft_1 >= slope)
        {
            per_us = slope;
            start_us = draft_1 - slope;
        }
        else
        {
            start_us = 0.0;
            per_us = std::max(1.0, 0.5 * draft_2);
        }
    }
    else
    {
        // Unbatched drafter (w_draft == 1, e.g. LearnedNextN): every drafted seat launches its own wave.
        start_us = 0.0;
        per_us = std::max(1.0, draft_1);
    }

    StepCostLedger out{
        detail::clampUs(base_us, 1u),
        detail::clampUs(row_us, 1u),
        detail::clampUs(start_us, 0u),
        detail::clampUs(per_us, 0u),
        knee_rows,
        knee_rows ? std::min(detail::clampUs(row_hi_us, 1u), detail::clampUs(row_us, 1u)) : 0u
    };
    if (out.draft_start_us == 0u && out.draft_per_us == 0u)
        out.draft_per_us = 1u;
    return out;
}

} // namespace llaminar2::serving_cost
