/**
 * @file MoEOverlayRebalanceOnlinePolicy.h
 * @brief Online reversible migration hysteresis (3-competitive signed WFA) and
 *        geometric Bellman / Cantelli LCB stopping helper (Track 102).
 *
 * Replaces ad hoc multi-knob cooldown/hit counters for a reversible expert-swap
 * pair `(A, B)` with a fixed symmetric exposed movement cost `C > 0`:
 *  - **Signed 2-State Work-Function Algorithm (`WorkFunction`)**:
 *    Initializes `delta = -C` in state A (or `+C` in state B), updates
 *    `delta = clamp(delta + (c_A - c_B), -C, +C)` on each observation, and
 *    switches sides only at the opposite boundary (`+C` for A->B, `-C` for B->A).
 *    Strictly `3`-competitive on divisible adversarial service (optimal among
 *    all deterministic online algorithms, beating `4`-competitive reset-at-`C`
 *    and eliminating ping-pong thrash on `C`-sized alternations).
 *  - **Geometric Stopping + Cantelli LCB (`BellmanLCB`)**:
 *    Evaluates `gamma^lag * max(0, mean_gain - z * se) > (1 - gamma) * C`,
 *    where `z = sqrt((1 - delta) / delta)` guarantees false-positive migration
 *    probability at most `delta` under arbitrary finite-variance error laws.
 */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace llaminar2::moe_overlay_economy
{
    /** @brief Decision regime for one reversible expert-placement pair. */
    enum class ReversibleMigrationDecisionMode : std::uint8_t
    {
        WorkFunction = 0,   ///< Pure 3-competitive signed WFA (`[-C, +C]`, adversarial guarantee).
        BellmanLCB = 1,     ///< Geometric stopping with Cantelli lower confidence bound (stationary).
        WorkAndBellman = 2, ///< Require both signed WFA boundary crossing and Bellman LCB profitability.
    };

    /**
     * @brief Cantelli one-sided multiplier `z = sqrt((1 - delta) / delta)` for false-positive rate @p delta.
     * @param delta Target upper bound on false-positive probability in `(0, 1)`.
     * @return Exact `z >= 0`, or `+inf` if @p delta is out of `(0, 1)`.
     */
    [[nodiscard]] inline double cantelliMultiplierForRisk(double delta) noexcept
    {
        if (!std::isfinite(delta) || delta <= 0.0 || delta >= 1.0)
            return std::numeric_limits<double>::infinity();
        return std::sqrt((1.0 - delta) / delta);
    }

    /**
     * @brief Stationary EMA standard error `sigma * sqrt(alpha / (2 - alpha))` for independent innovations.
     */
    [[nodiscard]] inline double emaInnovationStandardError(double alpha, double sigma) noexcept
    {
        if (!std::isfinite(alpha) || !std::isfinite(sigma) ||
            alpha <= 0.0 || alpha > 1.0 || sigma < 0.0)
            return std::numeric_limits<double>::quiet_NaN();
        return sigma * std::sqrt(alpha / (2.0 - alpha));
    }

    /**
     * @brief Stateful signed 2-state WFA credit + Bellman/Cantelli LCB gate for one reversible pair.
     *
     * Use signed nanoseconds with `0 < move_cost_ns <= INT64_MAX / 2` and
     * nonnegative `cost_a_ns, cost_b_ns <= INT64_MAX / 2`. Do not reset `delta`
     * on a successful switch: after crossing A->B at `+C`, returning B->A requires
     * a suffix of observations with `sum(cost_b - cost_a) >= 2*C`.
     */
    struct ReversiblePairWorkCredit
    {
        std::int64_t delta_ns = 0;

        /** @brief Construct initialized at the incumbent boundary (`-C` in A, `+C` in B). */
        [[nodiscard]] static constexpr ReversiblePairWorkCredit initializedAt(
            bool in_b, std::int64_t move_cost_ns) noexcept
        {
            return {in_b ? move_cost_ns : -move_cost_ns};
        }

        /**
         * @brief Validate signed cost domain (`0 < C <= INT64_MAX/2`, `0 <= cA, cB <= INT64_MAX/2`).
         */
        [[nodiscard]] static constexpr bool validSignedCosts(
            std::int64_t cost_a_ns,
            std::int64_t cost_b_ns,
            std::int64_t move_cost_ns) noexcept
        {
            constexpr std::int64_t kMaxCost = std::numeric_limits<std::int64_t>::max() / 2;
            return move_cost_ns > 0 && move_cost_ns <= kMaxCost &&
                   cost_a_ns >= 0 && cost_a_ns <= kMaxCost &&
                   cost_b_ns >= 0 && cost_b_ns <= kMaxCost;
        }

        /**
         * @brief Advance signed WFA credit by one service observation (`delta' = clamp(delta + cA - cB, -C, +C)`).
         * @return `true` iff the credit hit the opposite boundary (`+C` when in A, `-C` when in B).
         */
        [[nodiscard]] bool observeWorkFunction(
            bool in_b,
            std::int64_t cost_a_ns,
            std::int64_t cost_b_ns,
            std::int64_t move_cost_ns) noexcept
        {
            if (!validSignedCosts(cost_a_ns, cost_b_ns, move_cost_ns))
                return false;
            const __int128 next = static_cast<__int128>(delta_ns) +
                (static_cast<__int128>(cost_a_ns) - static_cast<__int128>(cost_b_ns));
            const __int128 lo = -static_cast<__int128>(move_cost_ns);
            const __int128 hi = static_cast<__int128>(move_cost_ns);
            const __int128 clamped = next < lo ? lo : (next > hi ? hi : next);
            delta_ns = static_cast<std::int64_t>(clamped);
            return in_b ? (delta_ns == -move_cost_ns) : (delta_ns == move_cost_ns);
        }

        /**
         * @brief Evaluate one migration request under WFA, Bellman+Cantelli LCB, or both.
         *
         * @param in_b Current published side (`false` = A, `true` = B).
         * @param cost_a_ns Observed service cost in placement A (ns).
         * @param cost_b_ns Observed service cost in placement B (ns).
         * @param move_cost_ns Symmetric exposed migration cost `C` (ns).
         * @param mean_gain_ns Estimated per-window gain moving from current side toward alternate (ns).
         * @param std_error_ns Standard error `s >= 0` of @p mean_gain_ns (ns).
         * @param cantelli_z One-sided Cantelli multiplier `z >= 0` (e.g. `cantelliMultiplierForRisk(delta)`).
         * @param continuation_gamma Geometric survival probability `0 <= gamma < 1` per window.
         * @param lag_windows Activation lag `tau >= 0` windows before first realized gain.
         * @param mode Decision mode (`WorkFunction`, `BellmanLCB`, or `WorkAndBellman`).
         * @return `true` when a migration request should be issued.
         */
        [[nodiscard]] bool request(
            bool in_b,
            std::int64_t cost_a_ns,
            std::int64_t cost_b_ns,
            std::int64_t move_cost_ns,
            double mean_gain_ns,
            double std_error_ns,
            double cantelli_z,
            double continuation_gamma,
            std::uint32_t lag_windows,
            ReversibleMigrationDecisionMode mode) noexcept
        {
            if (!validSignedCosts(cost_a_ns, cost_b_ns, move_cost_ns))
                return false;
            const bool cross = observeWorkFunction(in_b, cost_a_ns, cost_b_ns, move_cost_ns);
            if (mode == ReversibleMigrationDecisionMode::WorkFunction)
                return cross;
            if (!std::isfinite(mean_gain_ns) || !std::isfinite(std_error_ns) ||
                !std::isfinite(cantelli_z) || !std::isfinite(continuation_gamma) ||
                std_error_ns < 0.0 || cantelli_z < 0.0 ||
                continuation_gamma < 0.0 || continuation_gamma >= 1.0)
                return false;
            const double lower = std::max(0.0, mean_gain_ns - cantelli_z * std_error_ns);
            const double survival = lag_windows == 0u
                ? 1.0
                : std::pow(continuation_gamma, static_cast<double>(lag_windows));
            const bool profitable =
                survival * lower > (1.0 - continuation_gamma) * static_cast<double>(move_cost_ns);
            return profitable &&
                   (mode == ReversibleMigrationDecisionMode::BellmanLCB || cross);
        }
    };
} // namespace llaminar2::moe_overlay_economy
