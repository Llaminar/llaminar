/**
 * @file MTPDepthController.cpp
 * @brief Deterministic rolling-window MTP depth decisions for host execution.
 *
 * Configuration resolves automatic thresholds before any window is evaluated.
 * GPU callers seal the same topology-bound values and trained initial depth
 * into the device ABI instead of consulting this host controller for live
 * device-owned decisions. Startup policy is resolved here once for both owners.
 * A measured scope ranks every admitted depth using exact prefix-survival
 * bounds, confirms targets on disjoint completed windows, then prices actual
 * reversible trials in verified-state progress. Deferred windows consume their
 * real observations without changing the selector, cooldown or failed reference.
 * Physical emitted outputs retain their independent publication authority.
 */
#include "MTPDepthController.h"

#include <algorithm>
#include <optional>
#include <limits>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        /**
         * @brief Return the explicit Dynamic MTP 2.0 warm start for this request class.
         * @return The measured startup depth, or -1 if no bounded choice exists.
         */
        int resolveGeneratedInitialDepth(
            const MTPDepthPolicyConfig &config,
            MTPVerifyMode verify_mode)
        {
            if (!config.use_generated_policy ||
                config.mode != MTPDepthPolicyMode::Dynamic)
            {
                return -1;
            }
            const auto entry = mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
                config.backend, config.model_class, verify_mode, config.scope);
            if (!entry.valid || entry.initial_depth <= 0)
                return -1;
            return std::clamp(entry.initial_depth, config.min_depth, config.max_depth);
        }

        /** @brief Whether the live depth is the measured admission winner. */
        bool isGeneratedBestDepth(
            const MTPDepthPolicyConfig &config,
            MTPVerifyMode verify_mode,
            int current_depth)
        {
            return resolveGeneratedInitialDepth(config, verify_mode) == current_depth;
        }
    } // namespace

    int resolveMTPDepthPolicyInitialDepth(
        const MTPDepthPolicyConfig &config,
        int configured_draft_tokens,
        MTPVerifyMode verify_mode)
    {
        if (config.mode == MTPDepthPolicyMode::Fixed)
            return configured_draft_tokens;
        if (config.initial_depth > 0)
            return config.initial_depth;
        if (config.min_depth == 0)
            return 0;

        // A zero authored ceiling means automatic capacity, not an empty
        // learned-policy search interval. Preserve that intent in the caller.
        auto bounded = config;
        if (bounded.max_depth <= 0)
            bounded.max_depth = defaultMTPAdaptiveMaximumDraftDepth();
        if (bounded.min_depth < 0 || bounded.max_depth < bounded.min_depth)
            return -1; // Let the owning admission contract reject invalid bounds.
        const int trained = resolveGeneratedInitialDepth(bounded, verify_mode);
        if (trained > 0)
            return trained;
        return verify_mode == MTPVerifyMode::SpeculativeSampling
            ? config.min_depth
            : std::clamp(2, config.min_depth, bounded.max_depth);
    }

    const char *toString(MTPDepthDecisionReason reason)
    {
        switch (reason)
        {
        case MTPDepthDecisionReason::FixedMode:
            return "fixed_mode";
        case MTPDepthDecisionReason::WindowNotReady:
            return "window_not_ready";
        case MTPDepthDecisionReason::BudgetLimited:
            return "budget_limited";
        case MTPDepthDecisionReason::ModelStopped:
            return "model_stopped";
        case MTPDepthDecisionReason::SurvivalSupportedProbe:
            return "survival_supported_probe";
        case MTPDepthDecisionReason::SurvivalUnresolvedProbe:
            return "survival_unresolved_probe";
        case MTPDepthDecisionReason::SurvivalAwaitingConfirmation:
            return "survival_awaiting_confirmation";
        case MTPDepthDecisionReason::SurvivalHold:
            return "survival_hold";
        case MTPDepthDecisionReason::CooldownActive:
            return "cooldown_active";
        case MTPDepthDecisionReason::PromotionHysteresisActive:
            return "promotion_hysteresis_active";
        case MTPDepthDecisionReason::PromoteFullAcceptRate:
            return "promote_full_accept_rate";
        case MTPDepthDecisionReason::DemoteZeroAcceptRate:
            return "demote_zero_accept_rate";
        case MTPDepthDecisionReason::DemoteLowAcceptanceRate:
            return "demote_low_acceptance_rate";
        case MTPDepthDecisionReason::GeneratedPolicyPromote:
            return "generated_policy_promote";
        case MTPDepthDecisionReason::GeneratedPolicyDemote:
            return "generated_policy_demote";
        case MTPDepthDecisionReason::GeneratedPolicyHold:
            return "generated_policy_hold";
        case MTPDepthDecisionReason::GeneratedBestDepthGraceWindow:
            return "generated_best_depth_grace_window";
        case MTPDepthDecisionReason::ProbeHigherBeforeDemote:
            return "probe_higher_before_demote";
        case MTPDepthDecisionReason::DepthZeroBypass:
            return "depth_zero_bypass";
        case MTPDepthDecisionReason::Hold:
            return "hold";
        case MTPDepthDecisionReason::UtilityProbeStarted:
            return "utility_probe_started";
        case MTPDepthDecisionReason::UtilityProbeKept:
            return "utility_probe_kept";
        case MTPDepthDecisionReason::UtilityProbeReturned:
            return "utility_probe_returned";
        case MTPDepthDecisionReason::UtilityRejectedComparisonHold:
            return "utility_rejected_comparison_hold";
        default:
            return "unknown";
        }
    }

    MTPDepthController::MTPDepthController(
        MTPDepthPolicyConfig config,
        int configured_draft_tokens,
        MTPVerifyMode verify_mode)
    {
        configure(config, configured_draft_tokens, verify_mode);
    }

    void MTPDepthController::configure(
        MTPDepthPolicyConfig config,
        int configured_draft_tokens,
        MTPVerifyMode verify_mode)
    {
        const MTPLearnedDepthPolicyContext identity{
            .backend = config.backend, .model_class = config.model_class,
            .verify_mode = verify_mode, .scope = config.scope};
        if (!identity.valid())
            throw std::invalid_argument("MTP depth policy requires valid immutable learned scope and model keys");
        verify_mode_ = verify_mode;
        // Standalone CPU callers have no GPU domain. Orchestration supplies an
        // already-resolved profile value; explicit values are never replaced.
        config.demote_zero_accept_rate = config.demote_zero_accept_rate.value_or(
            defaultMTPZeroAcceptDemotionRate(MTPDepthDefaultsProfile::Portable));
        if (configured_draft_tokens < 1)
            throw std::invalid_argument("configured MTP draft tokens must be > 0");

        if (config.mode == MTPDepthPolicyMode::Fixed)
        {
            config.min_depth = configured_draft_tokens;
            config.max_depth = configured_draft_tokens;
            config.initial_depth = configured_draft_tokens;
        }
        else if (config.max_depth <= 0)
        {
            // An absent adaptive ceiling means every production-supported
            // depth is eligible.  It must not inherit the unrelated fixed
            // depth, whose default of one would silently disable adaptation.
            config.max_depth = defaultMTPAdaptiveMaximumDraftDepth();
        }
        if (config.initial_depth <= 0)
        {
            config.initial_depth = resolveMTPDepthPolicyInitialDepth(
                config, configured_draft_tokens, verify_mode_);
        }
        if (config.min_depth < 0)
            throw std::invalid_argument("MTP depth policy min_depth must be >= 0");
        if (config.mode == MTPDepthPolicyMode::Fixed && config.min_depth < 1)
            throw std::invalid_argument("MTP fixed depth policy min_depth must be > 0");
        if (config.max_depth < config.min_depth)
            throw std::invalid_argument("MTP depth policy max_depth must be >= min_depth");
        if (config.initial_depth < config.min_depth ||
            config.initial_depth > config.max_depth)
        {
            throw std::invalid_argument("MTP depth policy initial_depth must be within [min_depth, max_depth]");
        }
        if (config.mode != MTPDepthPolicyMode::Fixed)
        {
            if (config.window_size <= 0)
                throw std::invalid_argument("MTP depth policy window_size must be > 0");
            if (config.min_samples <= 0)
                throw std::invalid_argument("MTP depth policy min_samples must be > 0");
            if (config.cooldown_steps < 0)
                throw std::invalid_argument("MTP depth policy cooldown_steps must be >= 0");
            if (config.promote_consecutive_windows <= 0)
            {
                throw std::invalid_argument(
                    "MTP depth policy promote_consecutive_windows must be > 0");
            }
            auto rate_valid = [](double value)
            {
                return value >= 0.0 && value <= 1.0;
            };
            if (!rate_valid(config.promote_full_accept_rate) ||
                !rate_valid(*config.demote_zero_accept_rate) ||
                !rate_valid(config.demote_acceptance_rate))
            {
                throw std::invalid_argument("MTP depth policy thresholds must be in [0, 1]");
            }
        }

        config_ = config;
        current_depth_ = config_.initial_depth;
        steps_since_change_ = config_.cooldown_steps;
        promotion_streak_ = 0;
        generated_best_bad_streak_ = 0;
        window_ = {};
        last_decision_ = {};
        last_decision_.old_depth = current_depth_;
        last_decision_.new_depth = current_depth_;
        last_decision_.recommended_depth = current_depth_;
        stats_ = {};
        rejected_depths_.assign(
            static_cast<size_t>(std::max(0, config_.max_depth) + 1),
            uint8_t{0});
        mtp2_entry_idx_ = mtp2::selectGeneratedMTPDynamicPolicy2Index(
            config_.backend, config_.model_class, verify_mode_,
            config_.scope.verifier_width_policy, config_.scope.tp_width, config_.scope.pp_stages,
            config_.scope.hidden_dim);
        mtp2_policy_ = mtp2::resolveGeneratedMTPDynamicPolicy2Entry(
            config_.backend, config_.model_class, verify_mode_, config_.scope);
        mtp2::MTPPrefixHistogram32B::clear(mtp2_prefix_hist_.data());
        mtp2_draft_conf_q15_.fill(0u);
        mtp2_survival_ = 1.0f;
        const float raw_init_lam = (mtp2_policy_.valid && mtp2_policy_.initial_lambda_tok_per_us > 0.0f)
            ? mtp2_policy_.initial_lambda_tok_per_us : 0.00025f;
        const float t0_us = (mtp2_entry_idx_ >= 0)
            ? mtp2::lookupGeneratedMTP2TransactionCostUs(mtp2_entry_idx_, 0u) : 0.0f;
        mtp2_lambda_ = mtp2::clampRenewalRateToSerialFloor(raw_init_lam, t0_us);
        mtp2_ema_l_ = (mtp2_policy_.valid && mtp2_policy_.prior_tokens > 0.0f)
            ? mtp2_policy_.prior_tokens : 4.0f;
        mtp2_ema_t_ = mtp2::mtp2DivRn(mtp2_ema_l_, mtp2_lambda_);
        mtp2_issued_drafts_ = 0;
        mtp2_transaction_per_hop_active_ = false;
        ssd_extra_base_step_us_ = 0.0f;
        ssd_extra_marginal_row_us_ = 0.0f;
        ssd_ema_l_ = 0.0f;
        ssd_ema_t_ = 0.0f;
        ssd_lambda_ = 0.0f;
    }

    bool MTPDepthController::depthZeroProbeReady() const
    {
        return config_.mode != MTPDepthPolicyMode::Fixed &&
               current_depth_ == 0 &&
               steps_since_change_ >= config_.cooldown_steps;
    }

    int MTPDepthController::requestedDepthForStep() const
    {
        if (current_depth_ > 0)
            return current_depth_;
        return depthZeroProbeReady() ? std::min(1, config_.max_depth) : 0;
    }

    void MTPDepthController::reset()
    {
        current_depth_ = config_.initial_depth;
        steps_since_change_ = config_.cooldown_steps;
        promotion_streak_ = 0;
        generated_best_bad_streak_ = 0;
        window_ = {};
        last_decision_ = {};
        last_decision_.old_depth = current_depth_;
        last_decision_.new_depth = current_depth_;
        last_decision_.recommended_depth = current_depth_;
        stats_ = {};
        mtp2::MTPPrefixHistogram32B::clear(mtp2_prefix_hist_.data());
        mtp2_draft_conf_q15_.fill(0u);
        mtp2_survival_ = 1.0f;
        const float raw_init_lam = (mtp2_policy_.valid && mtp2_policy_.initial_lambda_tok_per_us > 0.0f)
            ? mtp2_policy_.initial_lambda_tok_per_us : 0.00025f;
        const float t0_us = (mtp2_entry_idx_ >= 0)
            ? mtp2::lookupGeneratedMTP2TransactionCostUs(mtp2_entry_idx_, 0u) : 0.0f;
        mtp2_lambda_ = mtp2::clampRenewalRateToSerialFloor(raw_init_lam, t0_us);
        mtp2_ema_l_ = (mtp2_policy_.valid && mtp2_policy_.prior_tokens > 0.0f)
            ? mtp2_policy_.prior_tokens : 4.0f;
        mtp2_ema_t_ = mtp2::mtp2DivRn(mtp2_ema_l_, mtp2_lambda_);
        mtp2_issued_drafts_ = 0;
        mtp2_transaction_per_hop_active_ = false;
        ssd_extra_base_step_us_ = 0.0f;
        ssd_extra_marginal_row_us_ = 0.0f;
        ssd_ema_l_ = 0.0f;
        ssd_ema_t_ = 0.0f;
        ssd_lambda_ = 0.0f;
        std::fill(rejected_depths_.begin(), rejected_depths_.end(), uint8_t{0});
    }

    void MTPDepthController::beginDraftTransaction(
        float extra_ssd_base_step_us,
        float extra_ssd_marginal_row_us) noexcept
    {
        mtp2_survival_ = 1.0f;
        mtp2_issued_drafts_ = 0;
        mtp2_transaction_per_hop_active_ =
            (config_.mode == MTPDepthPolicyMode::Dynamic &&
             config_.min_depth > 0 &&
             config_.use_generated_policy &&
             mtp2_policy_.valid);
        mtp2_draft_conf_q15_.fill(0u);
        ssd_extra_base_step_us_ = (extra_ssd_base_step_us > 0.0f) ? extra_ssd_base_step_us : 0.0f;
        ssd_extra_marginal_row_us_ = (extra_ssd_marginal_row_us > 0.0f) ? extra_ssd_marginal_row_us : 0.0f;
    }

    bool MTPDepthController::afterDraftHop(int draft_slot, float confidence_q) noexcept
    {
        if (draft_slot < 0 || draft_slot >= static_cast<int>(mtp2::kMaxDraftDepth))
            return false;
        mtp2_draft_conf_q15_[static_cast<size_t>(draft_slot)] =
            mtp2::packConfidenceQ15(confidence_q);
        if (config_.mode != MTPDepthPolicyMode::Dynamic ||
            config_.min_depth == 0 ||
            !config_.use_generated_policy ||
            !mtp2_policy_.valid)
            return true;
        if (draft_slot == 0)
            mtp2_survival_ = 1.0f;
        const uint32_t issued = static_cast<uint32_t>(draft_slot + 1);
        const uint32_t min_d = static_cast<uint32_t>(std::max(1, config_.min_depth));
        const uint32_t max_d = static_cast<uint32_t>(std::max(1, config_.max_depth));
        const float calibrated_p = mtp2_policy_.valid
            ? mtp2_policy_.pav.lookup(confidence_q)
            : std::clamp(confidence_q, 0.0f, 1.0f);
        mtp2_issued_drafts_ = static_cast<int>(issued);
        if (ssd_extra_marginal_row_us_ > 0.0f)
        {
            const float ram_t0_us = (mtp2_entry_idx_ >= 0)
                ? mtp2::lookupGeneratedMTP2TransactionCostUs(mtp2_entry_idx_, 0u)
                : 0.0f;
            const float eff_t0_us = ram_t0_us + ssd_extra_base_step_us_;
            const float serial_floor_lam = (eff_t0_us > 0.0f) ? (1.0f / eff_t0_us) : mtp2_lambda_;
            const float eff_lambda = (ssd_lambda_ > serial_floor_lam) ? ssd_lambda_ : serial_floor_lam;
            const float eff_cut_us = mtp2_policy_.cuts.cutAt(issued) + ssd_extra_marginal_row_us_;
            return mtp2::afterDraftHopScalar(
                issued, min_d, max_d, calibrated_p, eff_lambda, eff_cut_us, mtp2_survival_);
        }
        return mtp2::afterDraftHop(
            issued, min_d, max_d, calibrated_p, mtp2_lambda_, mtp2_policy_.cuts, mtp2_survival_);
    }

    bool MTPDepthController::depthRejected(int depth) const
    {
        return depth >= 0 &&
               static_cast<size_t>(depth) < rejected_depths_.size() &&
               rejected_depths_[static_cast<size_t>(depth)] != 0;
    }

    void MTPDepthController::setDepthRejected(int depth, bool rejected)
    {
        if (depth < 0 || static_cast<size_t>(depth) >= rejected_depths_.size())
            return;
        rejected_depths_[static_cast<size_t>(depth)] = rejected ? uint8_t{1} : uint8_t{0};
    }

    int MTPDepthController::nextUnrejectedDepthAbove(int depth) const
    {
        for (int candidate = depth + 1; candidate <= config_.max_depth; ++candidate)
        {
            if (!depthRejected(candidate))
                return candidate;
        }
        return depth;
    }

    bool MTPDepthController::windowReady() const
    {
        const uint64_t required = static_cast<uint64_t>(
            std::max(config_.window_size, config_.min_samples));
        if (window_.verifier_runs >= required)
            return true;

        if (config_.mode == MTPDepthPolicyMode::Fixed ||
            steps_since_change_ < config_.cooldown_steps ||
            window_.attempted_draft_tokens == 0)
        {
            return false;
        }

        const double acceptance_rate =
            static_cast<double>(window_.accepted_draft_tokens) /
            static_cast<double>(window_.attempted_draft_tokens);
        const double zero_accept_rate =
            static_cast<double>(window_.zero_accepts) /
            static_cast<double>(window_.verifier_runs);

        if (window_.verifier_runs < static_cast<uint64_t>(config_.min_samples))
            return false;

        const bool perfect_probe =
            current_depth_ < config_.max_depth &&
            !depthRejected(current_depth_ + 1) &&
            window_.full_accepts == window_.verifier_runs &&
            window_.zero_accepts == 0;
        if (perfect_probe)
            return true;

        if (current_depth_ <= config_.min_depth)
            return false;

        const bool demote_ready =
            zero_accept_rate >= *config_.demote_zero_accept_rate ||
            (current_depth_ > std::max(config_.min_depth, 1) &&
             acceptance_rate < config_.demote_acceptance_rate);
        if (!demote_ready)
            return false;

        if (isGeneratedBestDepth(config_, verify_mode_, current_depth_) &&
            window_.verifier_runs < static_cast<uint64_t>(config_.window_size))
        {
            return zero_accept_rate >= 1.0;
        }

        return true;
    }

    MTPDepthDecision MTPDepthController::windowDecision() const
    {
        MTPDepthDecision decision;
        decision.evaluated = true;
        decision.old_depth = current_depth_;
        decision.new_depth = current_depth_;
        decision.recommended_depth = current_depth_;
        decision.window = window_;

        if (window_.attempted_draft_tokens > 0)
        {
            decision.acceptance_rate =
                static_cast<double>(window_.accepted_draft_tokens) /
                static_cast<double>(window_.attempted_draft_tokens);
        }
        if (window_.verifier_runs > 0)
        {
            decision.zero_accept_rate =
                static_cast<double>(window_.zero_accepts) /
                static_cast<double>(window_.verifier_runs);
            decision.full_accept_rate =
                static_cast<double>(window_.full_accepts) /
                static_cast<double>(window_.verifier_runs);
        }

        return decision;
    }

    MTPDepthDecision MTPDepthController::evaluateWindow() const
    {
        auto decision = windowDecision();
        if (config_.mode == MTPDepthPolicyMode::Fixed)
        {
            decision.reason = MTPDepthDecisionReason::FixedMode;
            return decision;
        }
        if (steps_since_change_ < config_.cooldown_steps)
        {
            decision.reason = MTPDepthDecisionReason::CooldownActive;
            return decision;
        }

        int proposed_depth = current_depth_;
        const bool perfect_accept_window =
            window_.verifier_runs > 0 &&
            window_.full_accepts == window_.verifier_runs &&
            window_.zero_accepts == 0;

        const bool zero_accept_demote =
            current_depth_ > config_.min_depth &&
            decision.zero_accept_rate >= *config_.demote_zero_accept_rate;
        const bool low_accept_demote =
            current_depth_ > std::max(config_.min_depth, 1) &&
            decision.acceptance_rate < config_.demote_acceptance_rate;
        const bool highest_unrejected_depth =
            current_depth_ < config_.max_depth &&
            nextUnrejectedDepthAbove(current_depth_) == current_depth_;
        const double catastrophic_zero_accept_rate =
            *config_.demote_zero_accept_rate +
            (1.0 - *config_.demote_zero_accept_rate) * 0.5;
        const bool generated_best_depth_grace =
            isGeneratedBestDepth(config_, verify_mode_, current_depth_) &&
            (zero_accept_demote || low_accept_demote) &&
            decision.zero_accept_rate < catastrophic_zero_accept_rate &&
            generated_best_bad_streak_ == 0;

        if (generated_best_depth_grace)
        {
            /*
             * The generated policy warm-starts at the measured request-wide
             * winner. A single noisy full window can be
             * much worse than the request average, especially at MoE depth 3.
             * Give the learned winner one grace window unless zero-accept
             * pressure is catastrophic; a second consecutive bad window still
             * demotes through the normal branch below.
             */
            decision.reason = MTPDepthDecisionReason::GeneratedBestDepthGraceWindow;
        }
        else if (zero_accept_demote ||
            (low_accept_demote && !highest_unrejected_depth))
        {
            const int upward_probe_depth = nextUnrejectedDepthAbove(current_depth_);
            /*
             * Probing past a weak intermediate depth is useful only when the
             * signal is ambiguous.  A window dominated by zero-accept steps is
             * already telling us the current draft depth is too expensive for
             * this request, so spending another window at an even deeper draft
             * repeats the same mistake.  The cutoff is derived from the
             * configured zero-accept demotion threshold: halfway from that
             * threshold to a completely zero-accept window is "catastrophic".
             */
            const bool ambiguous_demote_signal =
                decision.zero_accept_rate < catastrophic_zero_accept_rate;
            /*
             * A bad intermediate depth proves this candidate is poor, but it
             * does not always prove deeper candidates are poor.  Probe
             * unrejected higher depths once before settling downward. The
             * configured maximum is an ordinary candidate: a trained policy
             * may hold below it for measured economy, but generic policy must
             * not make that final row unreachable merely because it is last.
             */
            if (config_.mode == MTPDepthPolicyMode::Dynamic &&
                current_depth_ > std::max(config_.min_depth, 1) &&
                upward_probe_depth > current_depth_ &&
                ambiguous_demote_signal)
            {
                proposed_depth = upward_probe_depth;
                decision.reason = MTPDepthDecisionReason::ProbeHigherBeforeDemote;
            }
            else
            {
                proposed_depth = current_depth_ - 1;
                decision.reason = zero_accept_demote
                                      ? MTPDepthDecisionReason::DemoteZeroAcceptRate
                                      : MTPDepthDecisionReason::DemoteLowAcceptanceRate;
            }
        }
        else if (low_accept_demote && highest_unrejected_depth)
        {
            /*
             * Once a deeper depth has been rejected, the highest remaining
             * candidate is often still the best throughput lane even with
             * imperfect token acceptance.  Demoting on a merely low-acceptance
             * window makes the controller abandon the best fixed-depth lane
             * after it has already learned that going deeper is bad.  Keep the
             * stronger zero-accept demotion above for truly unproductive
             * windows; otherwise hold and gather another window at this depth.
             */
            decision.reason = MTPDepthDecisionReason::Hold;
        }
        else if (current_depth_ < config_.max_depth &&
                 decision.full_accept_rate >= config_.promote_full_accept_rate &&
                 window_.zero_accepts == 0)
        {
            const bool next_depth_was_rejected = depthRejected(current_depth_ + 1);
            /*
             * Once the deepest depth has failed during this request, the
             * handwritten fallback should not keep rediscovering the same
             * expensive loser.  Shallower retries are still useful: they let a
             * depth-zero bypass recover and let depth 1 retest depth 2 after
             * fresh hysteresis.
             */
            const bool blocked_rejected_deepest_retry =
                next_depth_was_rejected &&
                current_depth_ + 1 == config_.max_depth &&
                config_.max_depth >= 3;
            if (blocked_rejected_deepest_retry)
            {
                decision.reason = MTPDepthDecisionReason::Hold;
            }
            else if ((perfect_accept_window && !next_depth_was_rejected) ||
                     promotion_streak_ + 1 >= config_.promote_consecutive_windows)
            {
                proposed_depth = current_depth_ + 1;
                decision.reason = MTPDepthDecisionReason::PromoteFullAcceptRate;
            }
            else
            {
                decision.reason = MTPDepthDecisionReason::PromotionHysteresisActive;
            }
        }
        else if (config_.min_depth >= 1 &&
                 current_depth_ == config_.min_depth &&
                 current_depth_ < config_.max_depth &&
                 decision.acceptance_rate >= config_.promote_full_accept_rate)
        {
            if (promotion_streak_ + 1 >= config_.promote_consecutive_windows)
            {
                proposed_depth = current_depth_ + 1;
                decision.reason = MTPDepthDecisionReason::PromoteFullAcceptRate;
            }
            else
            {
                decision.reason = MTPDepthDecisionReason::PromotionHysteresisActive;
            }
        }
        else
        {
            decision.reason = MTPDepthDecisionReason::Hold;
        }

        proposed_depth = std::clamp(proposed_depth, config_.min_depth, config_.max_depth);
        decision.recommended_depth = proposed_depth;
        if (config_.mode == MTPDepthPolicyMode::Observe)
        {
            decision.observe_recommendation = proposed_depth != current_depth_;
            decision.new_depth = current_depth_;
            return decision;
        }

        decision.new_depth = proposed_depth;
        decision.changed = proposed_depth != current_depth_;
        return decision;
    }

    MTPDepthDecision MTPDepthController::recordStep(const MTPDepthObservation &observation)
    {
        MTPDepthDecision decision;
        decision.old_depth = current_depth_;
        decision.new_depth = current_depth_;
        decision.recommended_depth = current_depth_;

        if (observation.publication && (!observation.publication->valid() ||
            !observation.newly_emitted_tokens || observation.publication->newlyEmittedTokens() !=
                *observation.newly_emitted_tokens))
            throw std::invalid_argument("MTP observation disagrees with its actual committed publication");

        if (config_.mode == MTPDepthPolicyMode::Fixed)
        {
            decision.reason = MTPDepthDecisionReason::FixedMode;
            last_decision_ = decision;
            return decision;
        }
        if (observation.publication && observation.publication->modelStopped())
        {
            mtp2_survival_ = 1.0f;
            mtp2_issued_drafts_ = 0;
            mtp2_transaction_per_hop_active_ = false;
            decision.reason = MTPDepthDecisionReason::ModelStopped;
            last_decision_ = decision;
            return decision;
        }

        if (observation.budget_limited || observation.effective_depth <= 0)
        {
            const bool active_per_hop =
                mtp2_issued_drafts_ > 0 || mtp2_transaction_per_hop_active_;
            mtp2_survival_ = 1.0f;
            mtp2_issued_drafts_ = 0;
            mtp2_transaction_per_hop_active_ = false;
            if (active_per_hop &&
                config_.mode == MTPDepthPolicyMode::Dynamic &&
                config_.min_depth > 0 &&
                config_.use_generated_policy &&
                mtp2_policy_.valid)
            {
                current_depth_ = config_.max_depth;
                decision.new_depth = current_depth_;
                decision.recommended_depth = current_depth_;
                decision.changed = decision.new_depth != decision.old_depth;
            }
            decision.reason = MTPDepthDecisionReason::BudgetLimited;
            last_decision_ = decision;
            return decision;
        }

        const int effective_depth = std::clamp(
            observation.effective_depth,
            config_.min_depth,
            config_.max_depth);
        const int accepted_prefix = std::clamp(
            observation.accepted_speculative_prefix,
            0,
            effective_depth);

        // Only actual non-stopped, unclipped publication supports the prefix
        // identity. Keep physical emitted Y separate from verified state V;
        // carried outputs may change Y by one without changing accepted work.
        if (observation.publication && observation.publication->publishedStateTokens() !=
                static_cast<uint32_t>(accepted_prefix + 1))
            throw std::invalid_argument("MTP verified progress violates its eligible prefix contract");

        // Track 105 & 106 unified update: record 32B prefix histogram & EMA(L)/EMA(T).
        const int mtp2_played = (mtp2_issued_drafts_ > 0 && mtp2_issued_drafts_ <= config_.max_depth)
            ? mtp2_issued_drafts_ : effective_depth;
        mtp2::MTPPrefixHistogram32B::record(
            mtp2_prefix_hist_.data(), static_cast<uint32_t>(accepted_prefix));
        if (mtp2_entry_idx_ >= 0)
        {
            const float cost_us = mtp2::lookupGeneratedMTP2TransactionCostUs(
                mtp2_entry_idx_, static_cast<uint32_t>(mtp2_played));
            if (cost_us > 0.0f)
            {
                const float eta = mtp2::lookupGeneratedMTP2EmaEta(mtp2_entry_idx_);
                const float next_lam = mtp2::updateRenewalRateEMA(
                    mtp2_ema_l_, mtp2_ema_t_,
                    static_cast<float>(accepted_prefix + 1),
                    cost_us, eta);
                if (next_lam > 0.0f)
                {
                    const float t0_us = mtp2::lookupGeneratedMTP2TransactionCostUs(mtp2_entry_idx_, 0u);
                    mtp2_lambda_ = mtp2::clampRenewalRateToSerialFloor(next_lam, t0_us);
                }
            }
        }
        if (observation.observed_step_us > 0.0f)
        {
            constexpr float kSsdEmaEta = 0.25f;
            const float tokens_l = static_cast<float>(accepted_prefix + 1);
            if (ssd_ema_t_ <= 0.0f)
            {
                ssd_ema_l_ = tokens_l;
                ssd_ema_t_ = observation.observed_step_us;
            }
            else
            {
                ssd_ema_l_ = (1.0f - kSsdEmaEta) * ssd_ema_l_ + kSsdEmaEta * tokens_l;
                ssd_ema_t_ = (1.0f - kSsdEmaEta) * ssd_ema_t_ + kSsdEmaEta * observation.observed_step_us;
            }
            const float raw_ssd_lam = (ssd_ema_t_ > 0.0f) ? (ssd_ema_l_ / ssd_ema_t_) : 0.0f;
            const float t0_floor_us = (observation.observed_serial_t0_us > 0.0f)
                ? observation.observed_serial_t0_us
                : ((mtp2_entry_idx_ >= 0 ? mtp2::lookupGeneratedMTP2TransactionCostUs(mtp2_entry_idx_, 0u) : 0.0f) +
                   ssd_extra_base_step_us_);
            ssd_lambda_ = mtp2::clampRenewalRateToSerialFloor(raw_ssd_lam, t0_floor_us);
        }
        const int active_mtp2_issued = mtp2_issued_drafts_;
        const bool active_mtp2_per_hop = mtp2_transaction_per_hop_active_;
        mtp2_survival_ = 1.0f;
        mtp2_issued_drafts_ = 0;
        mtp2_transaction_per_hop_active_ = false;

        // Regime B (per-hop Dynamic MTP 2.0): every eligible transaction —
        // including prompt-suffix bypass transactions where neural drafting was
        // skipped (`active_mtp2_issued == 0`, `active_mtp2_per_hop == true`) —
        // stays in Regime B and restores full envelope capacity (`max_depth`),
        // matching `SamplingMath.h` device-controller parity bit-for-bit.
        if (config_.mode == MTPDepthPolicyMode::Dynamic &&
            config_.min_depth > 0 &&
            config_.use_generated_policy &&
            mtp2_policy_.valid &&
            (active_mtp2_issued > 0 || active_mtp2_per_hop))
        {
            ++window_.verifier_runs;
            window_.attempted_draft_tokens += static_cast<uint64_t>(mtp2_played);
            window_.accepted_draft_tokens += static_cast<uint64_t>(accepted_prefix);
            window_.rejected_draft_tokens += static_cast<uint64_t>(mtp2_played - accepted_prefix);
            window_.accepted_prefix_sum += static_cast<uint64_t>(accepted_prefix);
            if (accepted_prefix == 0) ++window_.zero_accepts;
            if (accepted_prefix == mtp2_played) ++window_.full_accepts;
            if (observation.rollback) ++window_.rollbacks;
            ++stats_.windows;
            decision.evaluated = true;
            decision.old_depth = current_depth_;
            decision.new_depth = config_.max_depth;
            decision.recommended_depth = mtp2_played;
            decision.changed = decision.new_depth != decision.old_depth;
            decision.reason = MTPDepthDecisionReason::Hold;
            decision.window = window_;
            window_ = {};
            current_depth_ = config_.max_depth;
            last_decision_ = decision;
            return decision;
        }

        if (config_.mode == MTPDepthPolicyMode::Dynamic &&
            config_.min_depth > 0 &&
            config_.use_generated_policy && mtp2_policy_.valid && mtp2_policy_.ledger.valid())
        {
            ++window_.verifier_runs;
            window_.attempted_draft_tokens += static_cast<uint64_t>(effective_depth);
            window_.accepted_draft_tokens += static_cast<uint64_t>(accepted_prefix);
            window_.rejected_draft_tokens += static_cast<uint64_t>(effective_depth - accepted_prefix);
            window_.accepted_prefix_sum += static_cast<uint64_t>(accepted_prefix);
            if (accepted_prefix == 0) ++window_.zero_accepts;
            if (accepted_prefix == effective_depth) ++window_.full_accepts;
            if (observation.rollback) ++window_.rollbacks;
            ++steps_since_change_;

            const int base_cadence = config_.min_samples > 0
                ? config_.min_samples
                : (config_.window_size > 0 ? config_.window_size : 4);
            const int max_cadence = std::max(config_.window_size, config_.min_samples);
            const int cadence = (max_cadence > 0 && base_cadence > max_cadence)
                ? max_cadence
                : base_cadence;
            const uint64_t eval_cadence = static_cast<uint64_t>(cadence);
            if (window_.verifier_runs < eval_cadence)
            {
                decision.reason = MTPDepthDecisionReason::WindowNotReady;
                decision.window = window_;
                last_decision_ = decision;
                return decision;
            }
            const int min_d = std::max(1, config_.min_depth);
            const int max_d = std::max(min_d, config_.max_depth);
            const uint32_t next_u = mtp2::selectNextDepthFromHistogram32B(
                mtp2_prefix_hist_.data(),
                static_cast<uint32_t>(current_depth_),
                static_cast<uint32_t>(min_d),
                static_cast<uint32_t>(max_d),
                [this](uint32_t d) noexcept -> float {
                    return mtp2_policy_.ledger.transactionTimeUs(d);
                });
            const int next_depth = static_cast<int>(next_u);
            decision = windowDecision();
            decision.recommended_depth = next_depth;
            decision.new_depth = next_depth;
            decision.changed = next_depth != current_depth_;
            decision.reason = next_depth > current_depth_
                ? MTPDepthDecisionReason::GeneratedPolicyPromote
                : (next_depth < current_depth_
                       ? MTPDepthDecisionReason::GeneratedPolicyDemote
                       : MTPDepthDecisionReason::GeneratedPolicyHold);
            ++stats_.windows;
            if (decision.changed)
            {
                ++stats_.updates;
                if (decision.new_depth > decision.old_depth)
                    ++stats_.promotions;
                else
                    ++stats_.demotions;
                current_depth_ = decision.new_depth;
                steps_since_change_ = 0;
            }
            window_ = {};
            mtp2::MTPPrefixHistogram32B::decayHalf(mtp2_prefix_hist_.data());
            last_decision_ = decision;
            return decision;
        }

        ++window_.verifier_runs;
        window_.attempted_draft_tokens += static_cast<uint64_t>(effective_depth);
        window_.accepted_draft_tokens += static_cast<uint64_t>(accepted_prefix);
        window_.rejected_draft_tokens += static_cast<uint64_t>(effective_depth - accepted_prefix);
        window_.accepted_prefix_sum += static_cast<uint64_t>(accepted_prefix);
        if (accepted_prefix == 0)
            ++window_.zero_accepts;
        if (accepted_prefix == effective_depth)
            ++window_.full_accepts;
        if (observation.rollback)
            ++window_.rollbacks;
        ++steps_since_change_;

        if (!windowReady())
        {
            decision.reason = MTPDepthDecisionReason::WindowNotReady;
            decision.window = window_;
            last_decision_ = decision;
            return decision;
        }

        decision = evaluateWindow();
        ++stats_.windows;
        if (decision.observe_recommendation)
        {
            ++stats_.observe_recommendations;
        }
        if (decision.reason == MTPDepthDecisionReason::PromotionHysteresisActive)
        {
            ++promotion_streak_;
        }
        else if (decision.reason == MTPDepthDecisionReason::PromoteFullAcceptRate ||
                 decision.reason == MTPDepthDecisionReason::DemoteZeroAcceptRate ||
                 decision.reason == MTPDepthDecisionReason::DemoteLowAcceptanceRate ||
                 decision.reason == MTPDepthDecisionReason::GeneratedPolicyPromote ||
                 decision.reason == MTPDepthDecisionReason::GeneratedPolicyDemote ||
                 decision.reason == MTPDepthDecisionReason::GeneratedPolicyHold ||
                 decision.reason == MTPDepthDecisionReason::GeneratedBestDepthGraceWindow ||
                 decision.reason == MTPDepthDecisionReason::ProbeHigherBeforeDemote ||
                 decision.reason == MTPDepthDecisionReason::Hold)
        {
            promotion_streak_ = 0;
        }
        if (decision.evaluated)
        {
            if (decision.reason == MTPDepthDecisionReason::GeneratedBestDepthGraceWindow)
                ++generated_best_bad_streak_;
            else
                generated_best_bad_streak_ = 0;
        }
        if (config_.mode == MTPDepthPolicyMode::Dynamic)
        {
            if (decision.reason == MTPDepthDecisionReason::DemoteZeroAcceptRate ||
                decision.reason == MTPDepthDecisionReason::DemoteLowAcceptanceRate ||
                decision.reason == MTPDepthDecisionReason::GeneratedPolicyDemote ||
                decision.reason == MTPDepthDecisionReason::ProbeHigherBeforeDemote)
            {
                setDepthRejected(decision.old_depth, true);
            }
            if (decision.changed &&
                decision.new_depth > decision.old_depth &&
                (decision.reason == MTPDepthDecisionReason::PromoteFullAcceptRate ||
                 decision.reason == MTPDepthDecisionReason::GeneratedPolicyPromote))
            {
                setDepthRejected(decision.new_depth, false);
            }
        }
        if (decision.changed)
        {
            ++stats_.updates;
            if (decision.new_depth > decision.old_depth)
                ++stats_.promotions;
            else
                ++stats_.demotions;
            current_depth_ = decision.new_depth;
            steps_since_change_ = 0;
        }
        else if (current_depth_ == 0 && decision.evaluated)
        {
            steps_since_change_ = 0;
        }
        window_ = {};
        last_decision_ = decision;
        return decision;
    }

    MTPDepthDecision MTPDepthController::recordBypassStep()
    {
        MTPDepthDecision decision;
        decision.old_depth = current_depth_;
        decision.new_depth = current_depth_;
        decision.recommended_depth = current_depth_;

        if (config_.mode == MTPDepthPolicyMode::Fixed)
        {
            decision.reason = MTPDepthDecisionReason::FixedMode;
            last_decision_ = decision;
            return decision;
        }

        if (current_depth_ != 0)
        {
            decision.reason = MTPDepthDecisionReason::Hold;
            last_decision_ = decision;
            return decision;
        }

        ++steps_since_change_;
        decision.reason = MTPDepthDecisionReason::DepthZeroBypass;
        last_decision_ = decision;
        return decision;
    }

} // namespace llaminar2
