/**
 * @file PrefixCacheStats.h
 * @brief Typed cumulative and request-local prefix-cache observations.
 *
 * Cumulative counters describe cache economy, while request summaries expose
 * the exact admission and completion facts needed by serving diagnostics and
 * parity tests.  Neither structure owns cache policy or mutable inference
 * state; the prefix-cache implementation remains the sole authority.
 */

#pragma once

#include "execution/prefix_cache/PrefixPlacementEpochSpan.h"
#include "execution/moe/MoEOptimizationStages.h"

#include <cstddef>
#include <cstdint>
#include <string>

namespace llaminar2
{

    struct PrefixCacheStats
    {
        uint64_t lookups = 0;
        uint64_t hits = 0;
        uint64_t partial_hits = 0;
        uint64_t misses = 0;
        uint64_t matched_blocks = 0;
        uint64_t matched_tokens = 0;
        uint64_t stores = 0;
        uint64_t inserts = 0;
        uint64_t evictions = 0;
        uint64_t promotions = 0;
        uint64_t ram_to_disk_demotions = 0;
        uint64_t device_hot_promotions = 0;
        uint64_t device_hot_repromotions = 0;
        uint64_t device_hot_evictions = 0;
        uint64_t disk_evictions = 0;
        uint64_t device_hot_direct_hits = 0;
        uint64_t disk_hydrations = 0;
        uint64_t terminal_state_hits = 0;
        uint64_t fingerprint_rebases = 0;
        uint64_t fingerprint_invalidated_ram_entries = 0;
        uint64_t fingerprint_invalidated_device_entries = 0;
        uint64_t fingerprint_unindexed_disk_entries = 0;
        uint64_t disk_write_failures = 0;
        uint64_t disk_read_failures = 0;
        uint64_t ram_bytes = 0;
        uint64_t device_bytes = 0;
        uint64_t device_hot_bytes = 0;
        uint64_t disk_bytes = 0;
        uint64_t hybrid_state_bytes = 0;
        uint64_t mtp_state_bytes = 0;
        uint64_t bypasses = 0;
        uint64_t unsupported_backend_bypasses = 0;
        uint64_t fingerprint_bypasses = 0;
        uint64_t terminal_state_bypasses = 0;
    };

    struct MTPStats
    {
        uint64_t draft_steps = 0;
        uint64_t accepted_tokens = 0;
        uint64_t rejected_tokens = 0;
        uint64_t rollbacks = 0;
        uint64_t bypasses = 0;
        uint64_t verifier_runs = 0;
        uint64_t verifier_token_count = 0;
        int last_transaction_draft_depth = 0;
        int last_transaction_emitted_token_count = 0;
        uint64_t stochastic_accept_tests = 0;
        uint64_t stochastic_accepts = 0;
        uint64_t stochastic_residual_samples = 0;
        uint64_t stochastic_terminal_samples = 0;
        uint64_t transaction_commits = 0;
        uint64_t transaction_rollbacks = 0;
        uint64_t transaction_validation_failures = 0;
        uint64_t unsafe_verifier_state_rejections = 0;
        uint64_t depth_policy_windows = 0;
        uint64_t depth_policy_updates = 0;
        uint64_t depth_policy_promotions = 0;
        uint64_t depth_policy_demotions = 0;
        uint64_t depth_policy_observe_recommendations = 0;
        uint64_t depth_policy_utility_probes = 0; ///< Actual reversible comparison events in this observation.
        uint64_t depth_policy_utility_keeps = 0; ///< Actual reversible comparison events in this observation.
        uint64_t depth_policy_utility_returns = 0; ///< Actual reversible comparison events in this observation.
        int current_depth = 0;
        int min_depth = 0;
        int max_depth = 0;
    };

    struct PrefillChunkStats
    {
        uint64_t schedules = 0;
        uint64_t successful_schedules = 0;
        uint64_t chunks = 0;
        uint64_t real_tokens = 0;
        uint64_t padded_tokens = 0;
        uint64_t failures = 0;
    };

    /**
     * @brief One authority's admission interval and completed placement epoch.
     *
     * A pipeline keeps these observations in their stage namespace. Epoch 100
     * in one stage says nothing about epoch 2 in another. This metadata never
     * replaces the participant's fingerprint or decides payload compatibility.
     */
    struct PrefixMovementEpochObservation
    {
        /** Exact lookup interval within this authority's namespace. */
        PrefixPlacementEpochSpan admission;
        /** Epoch observed after that authority completed harvest. */
        uint64_t completion = 0;
        /** Leaf marker required by the checked pipeline stage container. */
        MoEOptimizationStages<PrefixMovementEpochObservation> stages;

        /** @return Equality of every retained admission/completion coordinate. */
        bool operator==(const PrefixMovementEpochObservation &) const = default;

        /** @return Whether this authority published after any admitted lookup. */
        bool crossed() const
        {
            if (!stages.empty())
                throw std::logic_error("Prefix movement stage must be a leaf observation");
            if (completion < admission.latest())
                throw std::logic_error("Prefix movement completion precedes its admission");
            return completion > admission.earliest();
        }
    };

    /**
     * @brief Immutable outcome of the most recent prefix-cache request.
     *
     * ExpertOverlay movement may publish while an already admitted request is
     * executing.  The request remains correct under its RCU lease, but its
     * completed state cannot be archived under a newer placement fingerprint.
     * The admission span includes movement between participant lookups, while
     * the completion epoch includes movement through harvest. Neither bound
     * is reconstructed from optional diagnostic counters.
     */
    struct PrefixCacheRequestSummary
    {
        bool enabled = false;
        bool bypassed = false;
        std::string bypass_reason;
        bool hit = false;
        bool partial_hit = false;
        int requested_tokens = 0;
        int matched_tokens = 0;
        int matched_blocks = 0;
        bool terminal_logits_restored = false;
        bool terminal_hidden_restored = false;
        bool mtp_state_restored = false;
        bool hybrid_state_restored = false;
        std::string storage_tier = "none";
        /** Complete epoch span selected by the coordinated prefix lookup. */
        PrefixPlacementEpochSpan admission_placement_epochs;
        /** Live placement epoch sampled after prefix harvest completed. */
        uint64_t completion_movement_epoch = 0;
        /** Independent PP authorities; scalar epoch fields are unused when present. */
        MoEOptimizationStages<PrefixMovementEpochObservation> movement_stages;

        /**
         * @return Whether placement publication crossed this request.
         *
         * A true result is the typed reason that a successful inference may
         * deliberately discard its prefix archive and make the next lookup a
         * cold miss.
         */
        [[nodiscard]] bool crossedMovementEpoch() const
        {
            if (!movement_stages.empty())
            {
                bool crossed = false;
                for (const auto &stage : movement_stages.entries())
                    crossed = stage.value.crossed() || crossed;
                return crossed;
            }
            return completion_movement_epoch > admission_placement_epochs.earliest();
        }

        /**
         * @brief Determine whether movement preceded another request's lookup.
         *
         * Movement that crosses this request can discard its harvest. Movement
         * between this completion and the next admission can invalidate an
         * already archived entry. Movement that begins only after the next
         * request was admitted cannot explain that request's lookup result;
         * its admitted prefix state remains protected by the request lease.
         *
         * @param next Immutable summary of the later request.
         * @return Whether movement could have invalidated this request's
         *         archive before @p next performed its coordinated lookup.
         */
        [[nodiscard]] bool movementPrecededAdmissionOf(
            const PrefixCacheRequestSummary &next) const
        {
            const auto before = movement_stages.entries();
            const auto after = next.movement_stages.entries();
            if (before.size() != after.size())
                throw std::logic_error("Prefix movement comparison changed pipeline topology");
            if (!before.empty())
            {
                bool moved = false;
                for (std::size_t i = 0; i < before.size(); ++i)
                {
                    if (before[i].identity != after[i].identity)
                        throw std::logic_error("Prefix movement comparison changed stage identity");
                    // Validate every scope even when an earlier stage moved.
                    moved = before[i].value.crossed() ||
                        after[i].value.admission.latest() > before[i].value.completion || moved;
                }
                return moved;
            }
            return crossedMovementEpoch() ||
                   next.admission_placement_epochs.latest() >
                       completion_movement_epoch;
        }
    };

    struct MTPRequestSummary
    {
        bool enabled = false;
        bool bypassed = false;
        std::string bypass_reason;
        std::string verify_mode = "greedy";
        bool stochastic_verify = false;
        bool adaptive_depth_enabled = false;
        std::string method; ///< Drafter method of a DeepSeek-V4 plan ("dspark", "nextn"); empty otherwise.
        std::string source; ///< "embedded" or "external" for that drafter; empty otherwise.
        std::string depth_policy_mode = "fixed";
        int current_depth = 0;
        int min_depth = 0;
        int max_depth = 0;
        uint64_t depth_policy_updates = 0;
        std::string last_depth_policy_reason;
        uint64_t draft_steps = 0;
        uint64_t accepted_tokens = 0;
        uint64_t rejected_tokens = 0;
        uint64_t rollbacks = 0;
        double acceptance_rate = 0.0;
        uint64_t stochastic_accept_tests = 0;
        uint64_t stochastic_accepts = 0;
        uint64_t stochastic_residual_samples = 0;
        uint64_t stochastic_terminal_samples = 0;
        double stochastic_acceptance_rate = 0.0;
    };

    /**
     * @brief Completed request observations safe for ordinary serving logs.
     *
     * The runner projects these values from its existing prefix outcome and
     * validated terminal MTP ledger. Reading this value must not query a GPU,
     * traverse child runners, join maintenance, or inspect KV/GDN payloads.
     * It deliberately cannot carry live device positions or cache contents;
     * those belong to the separate, explicit diagnostic probe interface.
     */
    struct RequestRuntimeSummary
    {
        PrefixCacheRequestSummary prefix_request;
        MTPRequestSummary mtp_request;
        uint64_t mtp_verifier_runs = 0;
        uint64_t mtp_verifier_token_count = 0;
    };

} // namespace llaminar2
