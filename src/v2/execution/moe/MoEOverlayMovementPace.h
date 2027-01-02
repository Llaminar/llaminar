/**
 * @file MoEOverlayMovementPace.h
 * @brief Measured price of expert movement: what real inference steps show, and the one payoff rule that uses it.
 *
 * The planner predicts how much service time a move saves. Three things decide whether the move pays, and none
 * of them can be known before inference runs:
 *
 * - how long the demand that profits will go on. Nothing announces the next request, so it is expected to go on
 *   for as long as it already has (@ref MoEOverlayDemandHistory). A move then costs at most about what waiting
 *   for it has cost, and demand that keeps alternating pays for no move;
 * - how predicted service time relates to real step time. Steps also contain work that no placement changes;
 * - how much a wave slows the steps that run beside it.
 *
 * @ref MoEOverlayMovementPaceObserver measures the last point and real step times. It takes time as an argument,
 * so a recorded run replays exactly.
 */
#pragma once

#include "ExpertHistogramSource.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace llaminar2
{
    /** @return Monotonic host time in nanoseconds for @ref MoEOverlayMovementPaceObserver. */
    [[nodiscard]] inline std::uint64_t moeOverlaySteadyNanoseconds() noexcept
    {
        return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    }

    /** @brief What completed inference steps say about the price of movement. */
    struct MoEOverlayMovementPace
    {
        /**
         * Measured slowdown per nanosecond of calibrated transfer, in the phase of the latest step. Before the
         * first measured wave it is 1: the transfer then counts as if inference stood still, which is the upper
         * bound of its cost.
         */
        double exposed_per_transfer_ns = 1.0;
        bool cost_measured = false; ///< Whether @ref exposed_per_transfer_ns comes from real steps.
    };

    /**
     * @brief Turns completed steps and wave boundaries into the price of movement.
     *
     * The inference thread reports steps, the maintenance thread reports waves and reads the result. A step is
     * compared only with undisturbed steps of the same phase and token count, because a step for eight requests
     * or a full prompt chunk has a different duration than a small one.
     */
    class MoEOverlayMovementPaceObserver final
    {
    public:
        /** @brief Start timing at a request boundary, so that idle time before it belongs to no step. */
        void beginRequest(std::uint64_t now_ns)
        {
            std::lock_guard lock(mutex_);
            last_ns_ = now_ns;
            disturbed_ = wave_active_;
            // A wave that ended between requests slowed no step that could show its cost.
            forgetUnsettledWaves();
        }

        /**
         * @brief Close the step that ran since the previous report.
         * @param source Production phase of the step.
         * @param tokens Positive logical tokens that the step completed, over all requests.
         * @param now_ns Monotonic completion time.
         */
        void completeStep(ExpertHistogramSource source, std::uint64_t tokens, std::uint64_t now_ns)
        {
            const auto phase = expertHistogramProductionSourceIndex(source);
            if (phase >= phases_.size() || tokens == 0u) return;
            std::lock_guard lock(mutex_);
            const bool timed = last_ns_ != 0u && now_ns > last_ns_;
            const double elapsed = timed ? static_cast<double>(now_ns - last_ns_) : 0.0;
            last_ns_ = now_ns;
            latest_phase_ = phase;
            latest_tokens_ = tokens;
            const bool disturbed = disturbed_;
            disturbed_ = wave_active_;
            if (!timed) return;

            auto &usual = phases_[phase].usual;
            auto known = usual.find(tokens);
            if (!disturbed)
            {
                if (known == usual.end())
                {
                    if (usual.size() == kStepSizes) return;
                    known = usual.emplace(tokens, Usual{elapsed, 0u}).first;
                }
                // A first step may contain one-time work, and a better placement is faster from its first step on.
                auto &ns = known->second.ns;
                ns = elapsed < ns ? elapsed : ns + (elapsed - ns) * kNewestWeight;
                ++known->second.steps;
                known->second.disturbed_since = 0u;
                return;
            }
            if (known != usual.end()) ++known->second.disturbed_since;
            if (known != usual.end() && (unsettled_steps_ == 0u || unsettled_phase_ == phase))
                unsettled_excess_ns_ += elapsed - known->second.ns;
            else
                comparable_ = false;
            unsettled_phase_ = phase;
            ++unsettled_steps_;
            // The last step beside a wave usually completes after the wave has ended.
            if (unsettled_transfer_ns_ != 0.0) settleWaves();
        }

        /** @brief A placement wave starts to move bytes. Every step that overlaps it is disturbed. */
        void beginWave()
        {
            std::lock_guard lock(mutex_);
            wave_active_ = disturbed_ = true;
        }

        /**
         * @brief The wave is published or abandoned.
         * @param transfer_ns Calibrated transfer time that the planner charged for it; 0 if it was abandoned.
         */
        void endWave(std::uint64_t transfer_ns)
        {
            std::lock_guard lock(mutex_);
            wave_active_ = false;
            unsettled_transfer_ns_ += static_cast<double>(transfer_ns);
        }

        /** @return Current price of movement. */
        [[nodiscard]] MoEOverlayMovementPace pace() const
        {
            std::lock_guard lock(mutex_);
            const auto &phase = phases_[latest_phase_];
            return {.exposed_per_transfer_ns = phase.measured ? phase.exposed() : 1.0, .cost_measured = phase.measured};
        }

        /**
         * @return Whether the next wave must wait for an undisturbed step of the latest size. Without one now and
         *         then, a slowdown could no longer be told from a placement that has become faster.
         */
        [[nodiscard]] bool needsUndisturbedStep() const
        {
            std::lock_guard lock(mutex_);
            const auto &usual = phases_[latest_phase_].usual;
            const auto known = usual.find(latest_tokens_);
            return known == usual.end() ? usual.size() < kStepSizes && latest_tokens_ != 0u
                                        : known->second.disturbed_since >= kDisturbedInARow;
        }

        /** @brief Undisturbed time of one step size. */
        struct Usual
        {
            double ns = 0.0;
            std::uint64_t steps = 0u; ///< Measurements so far, to recognize a new one.
            unsigned disturbed_since = 0u; ///< Steps of this size beside waves since the last measurement.
        };

        /**
         * @param phase Production phase.
         * @param window_tokens Tokens of a demand window.
         * @return Undisturbed steps that are comparable to this window, and their tokens: one step of the same size,
         *         or for decode, whose windows span many steps, the latest step size. Empty if there is none.
         */
        [[nodiscard]] std::optional<std::pair<Usual, std::uint64_t>> usualStep(std::size_t phase, std::uint64_t window_tokens) const
        {
            std::lock_guard lock(mutex_);
            const auto &usual = phases_.at(phase).usual;
            auto known = usual.find(window_tokens);
            if (known == usual.end() && phase != kPrefillPhase && latest_phase_ == phase) known = usual.find(latest_tokens_);
            if (known == usual.end()) return std::nullopt;
            return std::pair{known->second, known->first};
        }

    private:
        /** @brief What one phase has shown. */
        struct Phase
        {
            std::map<std::uint64_t, Usual> usual; ///< By step size in tokens.
            double excess_ns = 0.0;
            double transfer_ns = 0.0;
            bool measured = false;
            [[nodiscard]] double exposed() const noexcept { return std::clamp(excess_ns / transfer_ns, 0.0, 1.0); }
        };

        /** @brief Compare the finished waves with the steps beside them. Needs the lock. */
        void settleWaves() noexcept
        {
            if (comparable_)
            {
                auto &phase = phases_[unsettled_phase_];
                // The upper bound keeps a small weight, so that one lucky step cannot make movement free.
                if (!phase.measured) phase.excess_ns = phase.transfer_ns = unsettled_transfer_ns_ * kBoundWeight;
                phase.excess_ns += unsettled_excess_ns_;
                phase.transfer_ns += unsettled_transfer_ns_;
                phase.measured = true;
            }
            forgetUnsettledWaves();
        }

        /** @brief Drop evidence that no comparable step supports. Needs the lock. */
        void forgetUnsettledWaves() noexcept
        {
            unsettled_excess_ns_ = unsettled_transfer_ns_ = 0.0;
            unsettled_steps_ = 0u;
            comparable_ = true;
        }

        static constexpr std::size_t kPrefillPhase = expertHistogramProductionSourceIndex(ExpertHistogramSource::PrefillChunk);
        static constexpr double kNewestWeight = 0.25;     ///< Averages the jitter of a few steps.
        static constexpr double kBoundWeight = 0.25;      ///< In waves like the first one.
        static constexpr unsigned kDisturbedInARow = 8u;  ///< A ninth of the steps of each size then stays free for the comparison.
        static constexpr std::size_t kStepSizes = 32u;    ///< Distinct token counts kept per phase; bounds memory.

        mutable std::mutex mutex_;
        std::array<Phase, kExpertHistogramProductionSourceCount> phases_;
        std::uint64_t last_ns_ = 0u;
        std::uint64_t latest_tokens_ = 0u;
        std::size_t latest_phase_ = 0u;
        bool wave_active_ = false;
        bool disturbed_ = false;   ///< A wave was active at some point of the running step.
        bool comparable_ = true;   ///< Every unsettled disturbed step had an undisturbed counterpart in one phase.
        std::size_t unsettled_phase_ = 0u;
        unsigned unsettled_steps_ = 0u;
        double unsettled_excess_ns_ = 0.0;
        double unsettled_transfer_ns_ = 0.0;
    };

    /**
     * @brief Relates predicted service time to measured step time, separately for one phase.
     *
     * Each demand window contributes the service time per token that the model predicts for the current placement,
     * and the measured undisturbed time per token. While all windows look alike, only the ratio of both is known.
     * It assumes that the whole step is expert service and is therefore an upper bound. Once placements with
     * clearly different predictions have been seen, the slope between the samples separates the fixed part.
     */
    class MoEOverlayServiceTimeScale final
    {
    public:
        /**
         * @brief Add one window.
         * @param predicted_ns Model time per token.
         * @param measured_ns Real time per token.
         * @param tokens Weight of the window. A short prompt chunk says little about a long one.
         */
        void observe(double predicted_ns, double measured_ns, std::uint64_t tokens) noexcept
        {
            if (!(predicted_ns > 0.0) || !(measured_ns > 0.0) || tokens == 0u) return;
            // Old windows fade, because other texts change both values.
            const double weight = static_cast<double>(tokens);
            windows_ = std::min(windows_ + 1u, kWindows);
            n_ = n_ * kMemory + weight;
            x_ = x_ * kMemory + weight * predicted_ns;
            y_ = y_ * kMemory + weight * measured_ns;
            xx_ = xx_ * kMemory + weight * predicted_ns * predicted_ns;
            xy_ = xy_ * kMemory + weight * predicted_ns * measured_ns;
        }

        /** @return Real nanoseconds saved per predicted nanosecond, in [0, 1]; 0 before the first window. */
        [[nodiscard]] double value() const noexcept
        {
            if (n_ == 0.0) return 0.0;
            const double mean_x = x_ / n_, mean_y = y_ / n_;
            const double upper = std::min(1.0, mean_y / mean_x);
            const double variance = xx_ / n_ - mean_x * mean_x;
            if (windows_ < kWindows || variance < mean_x * mean_x * kSpread * kSpread) return upper;
            return std::clamp((xy_ / n_ - mean_x * mean_y) / variance, 0.0, upper);
        }

    private:
        static constexpr double kMemory = 0.95;
        static constexpr unsigned kWindows = 3u; ///< Two points always lie on a line and prove nothing.
        static constexpr double kSpread = 0.1;  ///< Smaller relative differences drown in step jitter.
        unsigned windows_ = 0u;
        double n_ = 0.0, x_ = 0.0, y_ = 0.0, xx_ = 0.0, xy_ = 0.0;
    };

    /**
     * @brief Recent demand windows, to tell lasting demand from a passing one.
     *
     * For a move, the history sums how many more calls the promoted experts had than the demoted ones, going back
     * as far as this sum grows. This is the demand that the move has missed since it would first have paid. Demand
     * for other experts ends the sum, so a changed topic starts anew and alternating topics never add up.
     *
     * Only the part of the sum that exceeds chance counts. A decode window calls an expert once or twice, and among
     * thousands of candidate moves the best of one window is mostly a lucky one.
     */
    class MoEOverlayDemandHistory final
    {
    public:
        /** @brief One expert of a candidate move. */
        struct Edge
        {
            std::size_t expert = 0u; ///< Row-major [layer][expert] index within the observed stage.
            int direction = 0;       ///< 1 for a promotion to a faster tier, -1 for a demotion, 0 for neither.
        };

        /**
         * @brief Append one window.
         * @param counts Calls as [phase][layer][expert], in the layout of source_expert_counts.
         * @param tokens Logical tokens of the window over all phases.
         */
        void observe(std::span<const std::uint64_t> counts, std::uint64_t tokens)
        {
            if (!windows_.empty() && windows_.front().size() != counts.size()) windows_.clear();
            if (windows_.size() == kWindows)
            {
                // The oldest entry stands for everything before the detailed past.
                for (std::size_t i = 0; i < counts.size(); ++i) windows_[1][i] += windows_[0][i];
                windows_.erase(windows_.begin());
            }
            windows_.emplace_back(counts.begin(), counts.end());
            tokens_ += tokens;
        }

        /** @return Tokens of all observed windows. */
        [[nodiscard]] std::uint64_t tokens() const noexcept { return tokens_; }

        /**
         * @return For each phase, the certain missed demand of this move in units of the newest window. It is 0
         *         without certain demand, and 1 if the newest window does not favour the move in that phase.
         */
        [[nodiscard]] std::array<double, kExpertHistogramProductionSourceCount> persistence(
            std::span<const Edge> edges) const
        {
            std::array<double, kExpertHistogramProductionSourceCount> result;
            result.fill(1.0);
            if (windows_.empty()) return result;
            const std::size_t experts = windows_.back().size() / result.size();
            for (std::size_t phase = 0; phase < result.size(); ++phase)
            {
                double advantage = 0.0, calls = 0.0, newest = 0.0, certain = 0.0;
                for (auto window = windows_.rbegin(); window != windows_.rend(); ++window)
                {
                    for (const auto &edge : edges)
                    {
                        const auto count = static_cast<double>(window->at(phase * experts + edge.expert));
                        advantage += edge.direction * count;
                        calls += edge.direction != 0 ? count : 0.0;
                    }
                    if (window == windows_.rbegin() && (newest = advantage) <= 0.0) break;
                    // The difference of two counts varies by the root of their sum.
                    certain = std::max(certain, advantage - kDeviations * std::sqrt(calls));
                }
                if (newest > 0.0) result[phase] = certain / newest;
            }
            return result;
        }

    private:
        static constexpr double kDeviations = 2.0;   ///< Standard deviations that a lasting demand must exceed.
        static constexpr std::size_t kWindows = 32u; ///< Detailed windows. Bounds memory and the time to price a cycle.
        std::vector<std::vector<std::uint64_t>> windows_; ///< Oldest first.
        std::uint64_t tokens_ = 0u;
    };

    /** @brief Result of pricing one movement candidate. */
    struct MoEOverlayMovementQuote
    {
        std::uint64_t service_gain_ns = 0u; ///< Real time the move is expected to save.
        std::uint64_t exposed_cost_ns = 0u; ///< Real time inference is expected to lose to it.
    };

    /**
     * @brief The payoff rule for every cycle and every complete wave.
     * @param gain_by_phase_ns Predicted service saving over the newest window.
     * @param persistence_by_phase How long that demand has lasted, see @ref MoEOverlayDemandHistory.
     * @param scale_by_phase Real per predicted nanosecond, see @ref MoEOverlayServiceTimeScale.
     * @param pace Observation of real steps.
     * @param transfer_ns Calibrated transfer and repack time.
     * @param measured_interference_ns Slowdown from a calibration beside inference, or 0 if there was none.
     */
    [[nodiscard]] inline MoEOverlayMovementQuote quoteMoEOverlayMovement(
        const std::array<double, kExpertHistogramProductionSourceCount> &gain_by_phase_ns,
        const std::array<double, kExpertHistogramProductionSourceCount> &persistence_by_phase,
        const std::array<double, kExpertHistogramProductionSourceCount> &scale_by_phase,
        const MoEOverlayMovementPace &pace, std::uint64_t transfer_ns, std::uint64_t measured_interference_ns) noexcept
    {
        constexpr double limit = 9.0e18; // Below 2^63, so the conversion back is defined.
        double gain = 0.0;
        for (std::size_t phase = 0; phase < gain_by_phase_ns.size(); ++phase)
            gain += gain_by_phase_ns[phase] * persistence_by_phase[phase] * scale_by_phase[phase];
        const double cost = measured_interference_ns != 0u
            ? static_cast<double>(measured_interference_ns)
            : static_cast<double>(transfer_ns) * pace.exposed_per_transfer_ns;
        return {.service_gain_ns = static_cast<std::uint64_t>(std::clamp(gain, 0.0, limit)),
                .exposed_cost_ns = static_cast<std::uint64_t>(std::ceil(std::clamp(cost, 0.0, limit)))};
    }
} // namespace llaminar2
