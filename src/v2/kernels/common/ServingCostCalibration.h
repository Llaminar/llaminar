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

#include "kernels/common/ServingStepRules.h"

#include <algorithm>
#include <array>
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

/** @brief Fitted serving step cost ledger in microseconds for serving_step::State (affine or 2-segment concave). */
struct StepCostLedger
{
    std::uint32_t target_base_us = 0;
    std::uint32_t target_row_us = 0;
    std::uint32_t draft_start_us = 0;
    std::uint32_t draft_per_us = 0;
    std::uint32_t target_knee_rows = 0;   ///< 0 = pure affine; >0 = 2-segment concave knee row count.
    std::uint32_t target_row_hi_us = 0;   ///< Marginal us/row above target_knee_rows (0 when affine).

    [[nodiscard]] constexpr bool valid() const noexcept
    {
        return target_base_us > 0u && target_row_us > 0u &&
            (target_knee_rows == 0u || (target_row_hi_us > 0u && target_row_hi_us < target_row_us));
    }
};

/** @brief Semantic role of each startup calibration probe. */
enum class ProbeRole : std::uint8_t
{
    Target1,        ///< P=1, k=0 -> T_target(1)
    Target2,        ///< P=2, k=0 -> T_target(2) (exact row match for Draft1)
    Draft1,         ///< P=1, k=1 -> T_target(2) + T_draft(1)
    TargetD,        ///< P=D_hi, k=0 -> T_target(D_hi) (same-seat baseline for DraftBatchD)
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
    return serving_step::mostDrafting(serving_step::BodyLimits{
        g.seats, g.most_body_rows, 0u, 0u, g.block_drafts, g.batched_block_drafts, g.mixed_block_verify});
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
                const std::uint32_t r_high = k_batch >= 2u ? D_hi * (1u + k_batch) : 2u * D_hi;
                if (k_batch >= 2u) (void)add(ProbeRole::TargetHigh, D_hi, k_batch);
                const std::uint32_t P_hi = std::min({cap0, B, 32u});
                if (P_hi > r_high) (void)add(ProbeRole::TargetPureHigh, P_hi, 0u);
            }
            else
            {
                // For inline MTP on sparse MoE models, cross-seat (2*P, 0) vs (P, 1) comparisons
                // can under-estimate draft cost because distinct seats activate more experts than
                // same-seat speculative rows. Measure TargetD(D_hi, 0) so both P=1 (Draft1 - Target1)
                // and P=D_hi (DraftBatchD - TargetD) compare matched k=1 same-seat hops.
                (void)add(ProbeRole::TargetD, D_hi, 0u);
                if (cap0 > 2u * D_hi && B > 2u * D_hi)
                {
                    const std::uint32_t P_hi = std::min({cap0, B, 16u});
                    if (P_hi > 2u * D_hi) (void)add(ProbeRole::TargetPureHigh, P_hi, 0u);
                }
            }
            return probes;
        }
    }

    // D_hi == 1 (either unbatched drafter w_draft == 1, or 2 <= P_cap <= 3).
    if (k_hi >= 2u)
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
    const auto *td = find(ProbeRole::TargetD);
    const auto *t2d = find(ProbeRole::TargetBatch2D);
    const auto *dd = find(ProbeRole::DraftBatchD);
    const auto *d2 = find(ProbeRole::DraftBatch2);
    const auto *thi = find(ProbeRole::TargetHigh);
    const auto *tpure = find(ProbeRole::TargetPureHigh);

    // Helper: fit affine y = base + row * x over target (R, T_target(R)) points using OLS with positive clamps,
    // and upgrade to a 2-segment continuous concave fit (b + s_lo * min(x, K) + s_hi * max(0, x - K)) when
    // >= 3 points show genuine sublinear MoE expert-saturation curvature.
    const auto fitTarget = [&](const std::vector<std::pair<double, double>> &raw_pts,
                               double &base_out, double &row_out,
                               std::uint32_t &knee_out, double &row_hi_out) {
        knee_out = 0u;
        row_hi_out = 0.0;
        // Deduplicate any equal-R points by averaging so normal equations stay well-conditioned.
        std::vector<std::pair<double, double>> pts;
        pts.reserve(raw_pts.size());
        for (const auto &[x, y] : raw_pts)
        {
            if (!pts.empty() && std::fabs(pts.back().first - x) < 1e-9)
                pts.back().second = 0.5 * (pts.back().second + y);
            else
                pts.emplace_back(x, y);
        }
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

        if (pts.size() < 3u) return;

        double sse_aff = 0.0, max_err_aff = 0.0, y_max = 0.0;
        for (const auto &[x, y] : pts)
        {
            const double err = std::fabs((base + row * x) - y);
            sse_aff += err * err;
            max_err_aff = std::max(max_err_aff, err);
            y_max = std::max(y_max, y);
        }
        if (max_err_aff < std::max(50.0, 0.01 * y_max)) return;

        const auto solve3x3 = [](std::array<std::array<double, 4>, 3> m, double &x0, double &x1, double &x2) -> bool {
            for (int col = 0; col < 3; ++col)
            {
                int pivot = col;
                for (int r = col + 1; r < 3; ++r)
                    if (std::fabs(m[r][col]) > std::fabs(m[pivot][col])) pivot = r;
                if (std::fabs(m[pivot][col]) < 1e-12) return false;
                if (pivot != col) std::swap(m[col], m[pivot]);
                const double inv = 1.0 / m[col][col];
                for (int c = col; c < 4; ++c) m[col][c] *= inv;
                for (int r = 0; r < 3; ++r)
                {
                    if (r == col) continue;
                    const double f = m[r][col];
                    for (int c = col; c < 4; ++c) m[r][c] -= f * m[col][c];
                }
            }
            x0 = m[0][3];
            x1 = m[1][3];
            x2 = m[2][3];
            return std::isfinite(x0) && std::isfinite(x1) && std::isfinite(x2);
        };

        const double base_floor = std::max(1.0, 0.05 * t1->step_us);
        double best_sse = 0.5 * sse_aff;
        bool found_concave = false;
        double best_b = base, best_lo = row, best_hi = 0.0;
        std::uint32_t best_k = 0u;

        for (std::size_t idx = 1u; idx + 1u < pts.size(); ++idx)
        {
            const double K = pts[idx].first;
            if (K < 3.0) continue;
            double b_fit = 0.0, lo_fit = 0.0, hi_fit = 0.0;
            if (pts.size() == 3u)
            {
                // Exact closed form through (x0, y0), (K, y1), (x2, y2).
                lo_fit = (pts[1].second - pts[0].second) / (K - pts[0].first);
                b_fit = pts[0].second - lo_fit * pts[0].first;
                hi_fit = (pts[2].second - pts[1].second) / (pts[2].first - K);
            }
            else
            {
                std::array<std::array<double, 4>, 3> norm{};
                for (const auto &[x, y] : pts)
                {
                    const double f[3]{1.0, std::min(x, K), std::max(0.0, x - K)};
                    for (int r = 0; r < 3; ++r)
                    {
                        for (int c = 0; c < 3; ++c) norm[r][c] += f[r] * f[c];
                        norm[r][3] += f[r] * y;
                    }
                }
                if (!solve3x3(norm, b_fit, lo_fit, hi_fit)) continue;
            }
            if (!std::isfinite(b_fit) || !std::isfinite(lo_fit) || !std::isfinite(hi_fit)) continue;
            if (b_fit < base_floor || lo_fit < 1.0 || hi_fit < 1.0 || !(hi_fit < 0.90 * lo_fit)) continue;
            double sse = 0.0;
            for (const auto &[x, y] : pts)
            {
                const double pred = b_fit + lo_fit * std::min(x, K) + hi_fit * std::max(0.0, x - K);
                const double err = pred - y;
                sse += err * err;
            }
            if (sse < best_sse)
            {
                best_sse = sse;
                best_b = b_fit;
                best_lo = lo_fit;
                best_hi = hi_fit;
                best_k = static_cast<std::uint32_t>(std::llround(K));
                found_concave = true;
            }
        }
        if (found_concave && best_k > 0u)
        {
            base_out = best_b;
            row_out = best_lo;
            knee_out = best_k;
            row_hi_out = best_hi;
        }
    };

    double base_us = 1.0, row_us = 1.0, start_us = 0.0, per_us = 1.0, row_hi_us = 0.0;
    std::uint32_t knee_rows = 0u;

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
    if (td && td->probe.seats >= 2u)
        target_pts.emplace_back(static_cast<double>(td->probe.seats), td->step_us);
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
    fitTarget(target_pts, base_us, row_us, knee_rows, row_hi_us);

    const auto targetCurve = [&](double r) -> double {
        if (knee_rows > 0u && r > static_cast<double>(knee_rows))
            return base_us + static_cast<double>(knee_rows) * row_us + (r - static_cast<double>(knee_rows)) * row_hi_us;
        return base_us + r * row_us;
    };

    // Fit drafter affine parameters (start_us, per_us) over D in [1 .. w_draft].
    if (!g.block_drafts && ((td && dd && dd->probe.seats >= 2u && td->probe.seats == dd->probe.seats) ||
                            (d2 && maxDraftBatch(g) >= 2u)))
    {
        // Inline MTP same-seat matched k=1 hop-slope estimator:
        //   hop(P) = T(P, 1) - T(P, 0) = delta_target(P) + draft_start + P * eff_per
        // Subtracting the fitted (affine or 2-segment concave) target increment delta_target(P) =
        // targetCurve(2*P) - targetCurve(P) keeps concave inline-MTP recovery exact while reducing
        // algebraically to the affine formula when knee_rows == 0 (including sparse-MoE row_verify < row_seat).
        const double hop_1 = d1->step_us - t1->step_us;
        const bool has_td_dd = td && dd && dd->probe.seats >= 2u && td->probe.seats == dd->probe.seats;
        const double D = has_td_dd ? static_cast<double>(dd->probe.seats) : 2.0;
        const double hop_D = has_td_dd ? (dd->step_us - td->step_us) : (d2->step_us - t2->step_us);
        const double slope_hop = (hop_D - hop_1) / (D - 1.0);
        const double rem_1 = hop_1 - (targetCurve(2.0) - targetCurve(1.0));
        const double rem_D = hop_D - (targetCurve(2.0 * D) - targetCurve(D));
        if ((knee_rows == 0u && slope_hop <= 0.0) || (knee_rows > 0u && rem_1 <= 0.0 && rem_D <= 0.0))
        {
            per_us = 0.0;
            start_us = std::max(1.0, hop_1);
        }
        else
        {
            const double slope_rem = (rem_D - rem_1) / (D - 1.0);
            const double intercept = rem_1 - slope_rem;
            if (intercept >= 0.0)
            {
                start_us = intercept;
                per_us = std::max(0.0, slope_rem);
            }
            else
            {
                start_us = 0.0;
                per_us = std::max(1.0, rem_D / D);
            }
        }
    }
    else if (t2d && dd && dd->probe.seats >= 2u)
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
        const double target_4 = targetCurve(4.0);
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

    const std::uint32_t row_lo_clamped = detail::clampUs(row_us, 1u);
    std::uint32_t out_knee = 0u, out_row_hi = 0u;
    if (knee_rows > 0u)
    {
        const std::uint32_t hi_clamped = detail::clampUs(row_hi_us, 1u);
        if (hi_clamped < row_lo_clamped)
        {
            out_knee = knee_rows;
            out_row_hi = hi_clamped;
        }
    }
    StepCostLedger out{
        detail::clampUs(base_us, 1u),
        row_lo_clamped,
        detail::clampUs(start_us, 0u),
        detail::clampUs(per_us, 0u),
        out_knee,
        out_row_hi
    };
    if (out.draft_start_us == 0u && out.draft_per_us == 0u)
        out.draft_per_us = 1u;
    return out;
}

} // namespace llaminar2::serving_cost
