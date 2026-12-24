/**
 * @file MTPPromptSuffixAutomaton.h
 * @brief Online linear-time Prompt-Suffix Automaton (SAM) and hybrid draft gate
 *        for Track 77C / H-14 zero-ULP speculative decoding.
 *
 * Ownership and Lifecycle:
 * - One `MTPPromptSuffixAutomaton` instance is request-owned and indexes ONLY
 *   committed prompt tokens and target-verifier-committed output tokens.
 *   Provisional draft tokens MUST NEVER mutate the automaton graph or history.
 * - Within a speculative transaction, callers borrow a lightweight
 *   `MTPPromptSuffixCursor` initialized in O(1) at the committed frontier and
 *   advanced over provisional tokens without modifying committed state. On
 *   verifier mismatch, the transaction-local cursor is discarded and only
 *   target-committed tokens are appended to the automaton.
 * - `reset()` clears logical request state while retaining allocated node and
 *   overflow-table storage across requests (Maxim 14).
 *
 * Correctness and Economy Invariants (Track 77A/C/D):
 * - Target output identity (0-ULP greedy / exact marginal stochastic) holds at
 *   every suffix acceptance rate because every suffix proposal is verified by
 *   the unmodified target model.
 * - Production policies enforce `min_match_length >= 2` (default 3) to reject
 *   Track 77D ambiguous 1-token suffix traps.
 * - Any transition from skipped neural hops to a neural draft hop MUST account
 *   for predictor state repair (`MTPPromptSuffixMissPolicy` +
 *   `MTPPromptSuffixRepairAccounting`); silent stale-KV neural drafting is
 *   unrepresentable.
 * - `MTPPromptSuffixProfitabilityGate` enforces the exact Track 77C throughput
 *   inequality `E'/T' > E/T` (cross-multiplied `E' * T > E * T'`) with probe
 *   and predictor-repair costs charged explicitly to `T'`.
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace llaminar2
{
    /** @brief Sentinel token ID representing absence of a suffix proposal. */
    inline constexpr int32_t kMTPPromptSuffixInvalidToken = -1;

    /** @brief Minimum production suffix match length enforcing Track 77D guardrails. */
    inline constexpr uint32_t kMTPPromptSuffixMinProductionLength = 2u;

    /** @brief Default production suffix match length for 64K / code workloads. */
    inline constexpr uint32_t kMTPPromptSuffixDefaultMinLength = 3u;

    /**
     * @brief Strategy when a suffix probe misses after one or more zero-compute
     *        suffix hits within the same speculative transaction.
     */
    enum class MTPPromptSuffixMissPolicy : uint32_t
    {
        /**
         * @brief End the draft burst immediately upon the first suffix miss
         *        after any suffix hit, submitting the collected suffix tokens
         *        to the target verifier with zero predictor KV repair cost.
         */
        StopBurstAtMiss = 0,

        /**
         * @brief Reconstruct the neural predictor's shifted KV and input-mix
         *        state across all skipped suffix tokens, charge the exact
         *        repair cost, and resume neural drafting for remaining hops.
         */
        RepairPredictorAndContinue = 1,
    };

    /** @brief Reason why a suffix automaton probe did not emit a proposal. */
    enum class MTPPromptSuffixMissReason : uint32_t
    {
        None = 0,              ///< Probe succeeded and emitted a candidate token.
        EmptyHistory = 1,      ///< No committed tokens have been indexed yet.
        BelowMinLength = 2,    ///< Longest matching suffix is shorter than `min_match_length`.
        NoSuccessor = 3,       ///< Match ends only at the end of committed history.
        AmbiguousSuffix = 4,   ///< Distinct continuation count exceeds `max_distinct_continuations`.
        GateSuppressed = 5,    ///< Live `E'/T' > E/T` profitability gate suppressed suffix drafting.
    };

    /** @brief Lifecycle state of the live `E'/T' > E/T` profitability gate. */
    enum class MTPPromptSuffixGateState : uint32_t
    {
        Disabled = 0,      ///< Policy explicitly disables suffix drafting.
        WarmupProbe = 1,   ///< Collecting initial hit/precision/repair telemetry.
        Enabled = 2,       ///< Live `E'/T' > E/T` verified; suffix drafting active.
        Suppressed = 3,    ///< Live `E'/T' <= E/T` or precision trap; shadow-only cooldown.
    };

    /**
     * @brief Immutable policy controlling suffix matching, ambiguity filtering,
     *        and predictor state-repair behavior.
     */
    struct MTPPromptSuffixPolicy
    {
        /** @brief Minimum suffix match length (`>= 2` in production; default `3`). */
        uint32_t min_match_length = kMTPPromptSuffixDefaultMinLength;

        /**
         * @brief Maximum distinct continuations (`out_degree` of matched SAM
         *        state) permitted for a hit. `0` disables the ambiguity filter
         *        (exact Track 77C earliest-occurrence oracle); `1` requires a
         *        strictly unique continuation across the entire history.
         */
        uint32_t max_distinct_continuations = 0u;

        /** @brief Maximum suffix proposals emitted in a single transaction (`0` = caller budget). */
        uint32_t max_suffix_hops_per_transaction = 15u;

        /** @brief Hard bound on indexed committed history length (`0` = unbounded). */
        uint32_t max_history_tokens = 262144u;

        /** @brief Miss handling after skipped neural hops within a transaction. */
        MTPPromptSuffixMissPolicy miss_policy = MTPPromptSuffixMissPolicy::StopBurstAtMiss;

        /**
         * @brief Permit `min_match_length == 1` strictly for diagnostic oracle
         *        verification (Track 77D ambiguous-suffix trap proofs). Must
         *        remain `false` in production admission.
         */
        bool allow_diagnostic_length_one = false;

        /** @brief Validate policy invariants; throws `std::invalid_argument` on invalid fields. */
        void validate() const;
    };

    /**
     * @brief Calibrated latency/cost profile used by the live `E'/T' > E/T` gate
     *        and per-hop Track 77C switch theorem.
     */
    struct MTPPromptSuffixCostProfile
    {
        double verifier_base_ms = 16.114;       ///< Fixed target-verifier + comm floor `V` (ms/tx).
        double neural_hop_ms = 0.5404;          ///< Marginal neural `blk.48 + LMHead` hop cost `c_n` (ms).
        double suffix_probe_ms = 0.002;         ///< Marginal suffix probe + handoff cost `c_s` (ms/hop).
        double repair_fixed_ms = 0.060;         ///< Fixed launch/sync overhead to enter predictor catchup (ms).
        double repair_per_token_ms = 0.110;     ///< Shifted-KV catchup cost per skipped token (ms/tok).
        double min_throughput_gain_ratio = 0.0; ///< Required relative gain `(E'/T')/(E/T) - 1 > margin`.
        double min_suffix_precision = 0.35;     ///< Hard precision floor preventing catastrophic bursts.
        uint32_t warmup_transactions = 4u;      ///< Initial transactions before suppression may trigger.
        uint32_t cooldown_transactions = 8u;    ///< Shadow-only transactions before re-probing after suppression.

        /** @brief Validate positivity and finite bounds; throws `std::invalid_argument` if invalid. */
        void validate() const;

        /** @brief Exact predictor state-repair cost for `skipped_tokens` skipped neural hops. */
        [[nodiscard]] double predictorRepairCostMs(uint32_t skipped_tokens) const noexcept
        {
            if (skipped_tokens == 0u)
                return 0.0;
            return repair_fixed_ms + static_cast<double>(skipped_tokens) * repair_per_token_ms;
        }
    };

    /**
     * @brief Transaction-local provisional cursor over an immutable committed SAM.
     *
     * Never mutates `MTPPromptSuffixAutomaton`. Tagged with the automaton's
     * `committed_generation` so stale cursors after commit or reset fail closed.
     */
    struct MTPPromptSuffixCursor
    {
        int32_t state = 0;
        uint32_t match_len = 0u;
        uint64_t committed_generation = 0u;
        uint32_t provisional_steps = 0u;
    };

    /** @brief Typed outcome of probing the suffix automaton at a cursor or query. */
    struct MTPPromptSuffixLookupResult
    {
        bool hit = false;
        int32_t proposed_token = kMTPPromptSuffixInvalidToken;
        uint32_t matched_length = 0u;
        int32_t first_end_position = -1;     ///< Earliest 0-based end index of matched suffix.
        int32_t successor_position = -1;     ///< Committed index of `proposed_token` (`first_end + 1`).
        uint32_t distinct_continuations = 0u; ///< Exact `out_degree` of matched SAM state.
        MTPPromptSuffixMissReason miss_reason = MTPPromptSuffixMissReason::None;
    };

    /** @brief Exact per-transaction state-repair and hybrid-dispatch accounting. */
    struct MTPPromptSuffixRepairAccounting
    {
        uint32_t requested_depth = 0u;
        uint32_t emitted_proposals = 0u;
        uint32_t suffix_probes = 0u;
        uint32_t suffix_hits = 0u;
        uint32_t neural_hops = 0u;
        uint32_t skipped_neural_hops_repaired = 0u;
        uint32_t unrepaired_skipped_suffix_hops = 0u; ///< Suffix hops sent directly to verifier (burst stopped).
        uint32_t repair_invocations = 0u;
        bool stopped_burst_at_miss = false;
        bool predictor_state_synchronized = true;     ///< True iff neural predictor matches end of proposals.
        double suffix_probe_ms = 0.0;
        double predictor_repair_ms = 0.0;
        double neural_draft_ms = 0.0;
        double baseline_neural_ms = 0.0;

        /** @brief Total hybrid draft-side cost charged to this transaction (ms). */
        [[nodiscard]] double totalHybridDraftMs() const noexcept
        {
            return suffix_probe_ms + predictor_repair_ms + neural_draft_ms;
        }

        /** @brief Net draft-time savings vs pure neural drafting of `requested_depth` hops (ms). */
        [[nodiscard]] double netDraftSavingsMs() const noexcept
        {
            return baseline_neural_ms - totalHybridDraftMs();
        }
    };

    /** @brief One planned hop inside a hybrid suffix/neural speculative transaction. */
    struct MTPPromptSuffixPlannedHop
    {
        bool from_suffix = false;
        bool triggered_predictor_repair = false;
        uint32_t repaired_tokens_before_hop = 0u;
        uint32_t matched_length = 0u;
        uint32_t distinct_continuations = 0u;
        int32_t token = kMTPPromptSuffixInvalidToken;
    };

    /** @brief Complete transaction-local hybrid draft plan + exact repair ledger. */
    struct MTPPromptSuffixTransactionPlan
    {
        std::vector<MTPPromptSuffixPlannedHop> hops;
        MTPPromptSuffixRepairAccounting accounting;
        MTPPromptSuffixMissReason terminal_miss_reason = MTPPromptSuffixMissReason::None;
        bool gate_permitted_suffix = true;
    };

    /** @brief Cumulative counters exported by `MTPPromptSuffixProfitabilityGate`. */
    struct MTPPromptSuffixGateStats
    {
        MTPPromptSuffixGateState state = MTPPromptSuffixGateState::WarmupProbe;
        uint64_t total_transactions = 0u;
        uint64_t active_transactions = 0u;
        uint64_t suppressed_transactions = 0u;
        uint64_t suffix_probes = 0u;
        uint64_t suffix_hits = 0u;
        uint64_t suffix_accepted = 0u;
        uint64_t neural_hops = 0u;
        uint64_t neural_accepted = 0u;
        uint64_t repaired_tokens = 0u;
        uint64_t burst_early_stops = 0u;
        uint64_t cursor_discards = 0u;
        double hybrid_emitted_tokens = 0.0;
        double hybrid_elapsed_ms = 0.0;
        double baseline_emitted_tokens = 0.0;
        double baseline_elapsed_ms = 0.0;

        [[nodiscard]] double hybridThroughputTokPerSec() const noexcept
        {
            return hybrid_elapsed_ms > 0.0 ? (hybrid_emitted_tokens * 1000.0 / hybrid_elapsed_ms) : 0.0;
        }

        [[nodiscard]] double baselineThroughputTokPerSec() const noexcept
        {
            return baseline_elapsed_ms > 0.0 ? (baseline_emitted_tokens * 1000.0 / baseline_elapsed_ms) : 0.0;
        }

        [[nodiscard]] double suffixHitRate() const noexcept
        {
            return suffix_probes > 0u ? static_cast<double>(suffix_hits) / static_cast<double>(suffix_probes) : 0.0;
        }

        [[nodiscard]] double suffixAcceptancePrecision() const noexcept
        {
            return suffix_hits > 0u ? static_cast<double>(suffix_accepted) / static_cast<double>(suffix_hits) : 0.0;
        }
    };

    /**
     * @brief Exact Track 77C / 77D rational/FP64 economic decision predicates.
     */
    struct MTPPromptSuffixEconomics
    {
        /**
         * @brief Track 77C §C strict per-hop cost saving condition: `c_s < h * c_n`.
         */
        [[nodiscard]] static bool perHopSavesCost(
            double hit_probability,
            double suffix_probe_ms,
            double neural_hop_ms) noexcept;

        /**
         * @brief Track 77C §C expected hybrid hop cost: `c_s + (1 - h) * c_n`.
         */
        [[nodiscard]] static double expectedHybridHopCostMs(
            double hit_probability,
            double suffix_probe_ms,
            double neural_hop_ms) noexcept;

        /**
         * @brief Track 77C §C exact per-hop throughput switch theorem:
         *        `(R + p_s) * (V + c_n) > (R + p_n) * (V + c_eff)` where
         *        `c_eff` includes both probe and incremental repair cost.
         */
        [[nodiscard]] static bool switchImprovesThroughput(
            double remaining_reward_R,
            double verifier_time_V_ms,
            double neural_precision_pn,
            double neural_cost_cn_ms,
            double suffix_precision_ps,
            double effective_suffix_cost_ms) noexcept;

        /**
         * @brief Track 77D §2 ambiguous-suffix loss trap criterion:
         *        `V * (p_n - p_s) > c_n * (1 + p_s) - c_s * (1 + p_n)`.
         */
        [[nodiscard]] static bool triggersAmbiguousSuffixTrap(
            double verifier_time_V_ms,
            double neural_precision_pn,
            double neural_cost_cn_ms,
            double suffix_precision_ps,
            double suffix_cost_cs_ms) noexcept;

        /**
         * @brief Track 77B/C exact transaction throughput dominance check:
         *        `E' / T' > (1 + margin) * (E / T)` via cross-multiplication
         *        `E' * T > (1 + margin) * E * T'`.
         */
        [[nodiscard]] static bool throughputStrictlyDominates(
            double hybrid_emitted_E_prime,
            double hybrid_time_T_prime_ms,
            double baseline_emitted_E,
            double baseline_time_T_ms,
            double min_gain_margin = 0.0) noexcept;
    };

    /**
     * @brief Online linear-time Suffix Automaton over committed prompt and
     *        generated token IDs.
     *
     * Compact flat transition representation:
     * - Every SAM state stores 2 inline `(token, next_state)` slots covering
     *   >90% of states with zero indirection or heap allocations.
     * - States with >2 outgoing edges spill into an internal flat open-addressed
     *   hash table owned by the automaton (`overflow_tables_`), keeping lookup
     *   and extension O(1) amortized up to 64K-256K+ token contexts.
     * - Earliest end position (`first_end`) is immutable on state creation and
     *   cloned verbatim, matching Track 77C's deterministic earliest-occurrence
     *   continuation oracle bit-for-bit.
     */
    class MTPPromptSuffixAutomaton
    {
    public:
        explicit MTPPromptSuffixAutomaton(
            size_t reserve_tokens = 0u,
            size_t max_history_tokens = 262144u);

        /** @brief Maximum committed history tokens admitted by this instance (`0` = unbounded). */
        [[nodiscard]] size_t maxHistoryTokens() const noexcept { return max_history_tokens_; }

        /** @brief Reserve capacity for up to `max_tokens` committed tokens without churn. */
        void reserve(size_t max_tokens);

        /**
         * @brief Reset committed history and automaton states for a new request
         *        while retaining internal vector capacities.
         */
        void reset();

        /** @brief Append a single committed token ID (`token >= 0`). */
        void appendCommittedToken(int32_t token);

        /** @brief Append a contiguous span of committed prompt or verified tokens. */
        void appendCommittedTokens(std::span<const int32_t> tokens);

        /**
         * @brief Create a transaction-local provisional cursor at the committed
         *        frontier in O(1) time without scanning history.
         */
        [[nodiscard]] MTPPromptSuffixCursor beginTransactionCursor() const noexcept;

        /**
         * @brief Advance a transaction-local cursor by one provisional token in
         *        O(1) amortized time. Never modifies committed state.
         * @throws std::logic_error if `cursor` belongs to an older committed generation.
         */
        void advanceProvisional(MTPPromptSuffixCursor &cursor, int32_t provisional_token) const;

        /**
         * @brief Probe the longest committed suffix at `cursor` satisfying `policy`.
         *
         * Follows suffix links on a local copy of `(cursor.state, cursor.match_len)`
         * until finding a state with `match_len >= policy.min_match_length`,
         * `first_end + 1 < history.size()`, and acceptable continuation ambiguity.
         * @throws std::logic_error if `cursor` belongs to an older committed generation.
         */
        [[nodiscard]] MTPPromptSuffixLookupResult probeCursor(
            const MTPPromptSuffixCursor &cursor,
            const MTPPromptSuffixPolicy &policy) const;

        /**
         * @brief Full-query reference lookup (walks `query` from root `0`).
         *
         * Mathematically identical to `beginTransactionCursor()` +
         * `advanceProvisional()` when `query` extends committed history.
         */
        [[nodiscard]] MTPPromptSuffixLookupResult lookupQuery(
            std::span<const int32_t> query,
            const MTPPromptSuffixPolicy &policy) const;

        /** @brief Number of committed tokens currently indexed. */
        [[nodiscard]] size_t committedLength() const noexcept { return history_.size(); }

        /** @brief Number of SAM states currently allocated (`<= 2*N`). */
        [[nodiscard]] size_t stateCount() const noexcept { return states_.size(); }

        /** @brief Monotonic generation incremented on every commit or `reset()`. */
        [[nodiscard]] uint64_t committedGeneration() const noexcept { return committed_generation_; }

        /** @brief Read-only view of committed token history. */
        [[nodiscard]] std::span<const int32_t> committedHistory() const noexcept { return history_; }

        /** @brief Approximate heap memory footprint in bytes (states + history + overflow tables). */
        [[nodiscard]] size_t estimatedMemoryBytes() const noexcept;

    private:
        struct Edge
        {
            int32_t token = kMTPPromptSuffixInvalidToken;
            int32_t next_state = -1;
        };

        struct OverflowTable
        {
            std::vector<Edge> slots;
            uint32_t size = 0u;
        };

        struct State
        {
            int32_t len = 0;
            int32_t link = -1;
            int32_t first_end = -1;
            int32_t overflow_index = -1;
            int32_t inline_tok[2] = {kMTPPromptSuffixInvalidToken, kMTPPromptSuffixInvalidToken};
            int32_t inline_dst[2] = {-1, -1};
            uint32_t edge_count = 0u;
        };

        [[nodiscard]] int32_t allocateState(int32_t len, int32_t link, int32_t first_end);
        [[nodiscard]] int32_t cloneState(int32_t src_state, int32_t new_len);
        [[nodiscard]] int32_t findEdge(int32_t state_idx, int32_t token) const noexcept;
        void setEdge(int32_t state_idx, int32_t token, int32_t dest_state);
        void promoteToOverflowTable(int32_t state_idx);
        void insertOverflowSlot(OverflowTable &table, int32_t token, int32_t dest_state);
        [[nodiscard]] MTPPromptSuffixLookupResult resolveFromState(
            int32_t state_idx,
            uint32_t match_len,
            const MTPPromptSuffixPolicy &policy) const;

        std::vector<int32_t> history_;
        std::vector<State> states_;
        std::vector<OverflowTable> overflow_tables_;
        int32_t last_state_ = 0;
        uint64_t committed_generation_ = 1u;
        size_t max_history_tokens_ = 262144u;
    };

    /**
     * @brief Live `E'/T' > E/T` profitability gate and hybrid transaction planner
     *        coupling `MTPPromptSuffixAutomaton` with predictor state-repair
     *        accounting.
     */
    class MTPPromptSuffixProfitabilityGate
    {
    public:
        MTPPromptSuffixProfitabilityGate(
            MTPPromptSuffixPolicy policy,
            MTPPromptSuffixCostProfile costs);

        /** @brief Reset per-request telemetry while keeping immutable policy and costs. */
        void reset() noexcept;

        /** @brief Current gate state (`WarmupProbe`, `Enabled`, `Suppressed`, or `Disabled`). */
        [[nodiscard]] MTPPromptSuffixGateState state() const noexcept { return stats_.state; }

        /** @brief Whether suffix proposals are currently admitted for live drafting. */
        [[nodiscard]] bool shouldUseSuffixForNextTransaction() const noexcept;

        /** @brief Read-only policy accessor. */
        [[nodiscard]] const MTPPromptSuffixPolicy &policy() const noexcept { return policy_; }

        /** @brief Read-only cost profile accessor. */
        [[nodiscard]] const MTPPromptSuffixCostProfile &costProfile() const noexcept { return costs_; }

        /** @brief Snapshot of cumulative telemetry and throughput ratios. */
        [[nodiscard]] const MTPPromptSuffixGateStats &stats() const noexcept { return stats_; }

        /**
         * @brief Plan a hybrid speculative transaction of up to `draft_budget`
         *        hops using `automaton` and a caller-supplied neural proposal
         *        callback `neural_proposer(provisional_prefix, hop_index)`.
         *
         * Enforces:
         * - `L_min >= 2..3` and optional ambiguity bounds via `policy_`.
         * - Exact state-repair accounting: whenever a suffix miss occurs after
         *   skipped neural hops, either stops the burst cleanly (`StopBurstAtMiss`,
         *   zero repair) or explicitly accounts for rebuilding `blk.48` KV/mix
         *   state over the skipped hops (`RepairPredictorAndContinue`) before
         *   calling `neural_proposer`.
         * - When `shouldUseSuffixForNextTransaction()` is false, emits pure
         *   neural proposals (still tracking shadow probe hit opportunities so
         *   cooldown re-enabling stays informed without charging repair cost).
         */
        template <typename NeuralProposerFn>
        [[nodiscard]] MTPPromptSuffixTransactionPlan planTransaction(
            const MTPPromptSuffixAutomaton &automaton,
            uint32_t draft_budget,
            NeuralProposerFn &&neural_proposer) const
        {
            MTPPromptSuffixTransactionPlan plan;
            plan.accounting.requested_depth = draft_budget;
            plan.accounting.baseline_neural_ms =
                static_cast<double>(draft_budget) * costs_.neural_hop_ms;
            plan.gate_permitted_suffix = shouldUseSuffixForNextTransaction();

            if (draft_budget == 0u)
                return plan;

            MTPPromptSuffixCursor cursor = automaton.beginTransactionCursor();
            std::vector<int32_t> provisional_prefix;
            provisional_prefix.reserve(draft_budget);

            uint32_t synced_neural_hops = 0u;
            const uint32_t max_suffix_hops =
                policy_.max_suffix_hops_per_transaction == 0u
                    ? draft_budget
                    : std::min(draft_budget, policy_.max_suffix_hops_per_transaction);

            for (uint32_t hop = 0u; hop < draft_budget; ++hop)
            {
                bool use_suffix_hit = false;
                MTPPromptSuffixLookupResult probe_res;

                if (plan.gate_permitted_suffix && plan.accounting.suffix_hits < max_suffix_hops)
                {
                    ++plan.accounting.suffix_probes;
                    plan.accounting.suffix_probe_ms += costs_.suffix_probe_ms;
                    probe_res = automaton.probeCursor(cursor, policy_);
                    if (probe_res.hit)
                    {
                        use_suffix_hit = true;
                    }
                    else
                    {
                        plan.terminal_miss_reason = probe_res.miss_reason;
                    }
                }
                else if (!plan.gate_permitted_suffix)
                {
                    plan.terminal_miss_reason = MTPPromptSuffixMissReason::GateSuppressed;
                }

                if (use_suffix_hit)
                {
                    MTPPromptSuffixPlannedHop step;
                    step.from_suffix = true;
                    step.matched_length = probe_res.matched_length;
                    step.distinct_continuations = probe_res.distinct_continuations;
                    step.token = probe_res.proposed_token;
                    plan.hops.push_back(step);
                    provisional_prefix.push_back(step.token);
                    automaton.advanceProvisional(cursor, step.token);
                    ++plan.accounting.suffix_hits;
                    plan.accounting.predictor_state_synchronized = false;
                    continue;
                }

                // Suffix miss (or gate suppressed / suffix cap reached).
                const uint32_t pending_skipped = hop - synced_neural_hops;
                if (pending_skipped > 0u &&
                    policy_.miss_policy == MTPPromptSuffixMissPolicy::StopBurstAtMiss)
                {
                    plan.accounting.stopped_burst_at_miss = true;
                    plan.accounting.unrepaired_skipped_suffix_hops = pending_skipped;
                    break;
                }

                uint32_t repaired_now = 0u;
                if (pending_skipped > 0u)
                {
                    // Explicit, charged predictor KV + input-mix state repair before neural call.
                    repaired_now = pending_skipped;
                    plan.accounting.skipped_neural_hops_repaired += repaired_now;
                    plan.accounting.predictor_repair_ms += costs_.predictorRepairCostMs(repaired_now);
                    ++plan.accounting.repair_invocations;
                    synced_neural_hops = hop;
                    plan.accounting.predictor_state_synchronized = true;
                }

                const int32_t neural_tok = neural_proposer(
                    std::span<const int32_t>(provisional_prefix.data(), provisional_prefix.size()),
                    hop);
                MTPPromptSuffixPlannedHop step;
                step.from_suffix = false;
                step.triggered_predictor_repair = (repaired_now > 0u);
                step.repaired_tokens_before_hop = repaired_now;
                step.token = neural_tok;
                plan.hops.push_back(step);
                provisional_prefix.push_back(neural_tok);
                automaton.advanceProvisional(cursor, neural_tok);
                ++plan.accounting.neural_hops;
                plan.accounting.neural_draft_ms += costs_.neural_hop_ms;
                synced_neural_hops = hop + 1u;
                plan.accounting.predictor_state_synchronized = true;
            }

            plan.accounting.emitted_proposals = static_cast<uint32_t>(plan.hops.size());
            if (!plan.accounting.stopped_burst_at_miss &&
                plan.accounting.emitted_proposals > synced_neural_hops)
            {
                plan.accounting.unrepaired_skipped_suffix_hops =
                    plan.accounting.emitted_proposals - synced_neural_hops;
            }
            return plan;
        }

        /**
         * @brief Record verified transaction outcome and update the live
         *        `E'/T' > E/T` profitability gate state.
         *
         * @param plan The executed transaction plan returned by `planTransaction`.
         * @param accepted_draft_prefix Number of contiguous accepted draft tokens
         *        (`0 <= accepted_draft_prefix <= plan.hops.size()`).
         * @param emitted_tokens Total tokens committed by verifier (`accepted + 1`
         *        normally, or clipped on EOS/budget).
         * @param counterfactual_baseline_emitted Counterfactual or rolling
         *        baseline neural emitted tokens `E` for the same transaction.
         * @param observed_verifier_ms Actual verifier+comm time `V` (if `<= 0`,
         *        uses `costs_.verifier_base_ms`).
         */
        void recordTransactionOutcome(
            const MTPPromptSuffixTransactionPlan &plan,
            uint32_t accepted_draft_prefix,
            uint32_t emitted_tokens,
            double counterfactual_baseline_emitted,
            double observed_verifier_ms = 0.0);

    private:
        void resetWindow() noexcept;
        void evaluateGateTransition() noexcept;

        MTPPromptSuffixPolicy policy_;
        MTPPromptSuffixCostProfile costs_;
        MTPPromptSuffixGateStats stats_;
        uint32_t cooldown_remaining_ = 0u;
        uint32_t window_active_txs_ = 0u;
        uint64_t window_suffix_hits_ = 0u;
        uint64_t window_suffix_accepted_ = 0u;
        double window_hybrid_emitted_ = 0.0;
        double window_hybrid_ms_ = 0.0;
        double window_baseline_emitted_ = 0.0;
        double window_baseline_ms_ = 0.0;
    };

    /**
     * @brief Maximum burst width supported by `CPUMTPPromptSuffixController`,
     *        matching `DevicePromptSuffixHeader::kMaxTrackedDraftSlots` (15).
     */
    inline constexpr uint32_t kCPUMTPPromptSuffixMaxDraftSlots = 15u;

    /** @brief Outcome of probing the CPU request-owned prompt-suffix controller. */
    struct CPUMTPPromptSuffixProbeResult
    {
        bool use_suffix = false;            ///< True iff neural drafting should be skipped for this burst.
        bool gate_suppressed = false;       ///< True iff the live `E'/T' > E/T` gate is in cooldown.
        bool declined_short_burst = false;  ///< True iff a suffix match existed but failed `E'/T' > E/T`.
        uint32_t matched_burst_len = 0u;    ///< Raw contiguous SAM match length before profitability check.
        uint32_t emitted_burst_len = 0u;    ///< Valid token count in `tokens[0..emitted_burst_len)`.
        std::array<int32_t, kCPUMTPPromptSuffixMaxDraftSlots> tokens{};
    };

    /** @brief Cumulative telemetry for `CPUMTPPromptSuffixController` (GPU-parity counters). */
    struct CPUMTPPromptSuffixStats
    {
        MTPPromptSuffixGateState gate_state = MTPPromptSuffixGateState::WarmupProbe;
        uint64_t total_transactions = 0u;
        uint64_t suffix_transactions = 0u;
        uint64_t neural_transactions = 0u;
        uint64_t suppressed_transactions = 0u;
        uint64_t total_probes = 0u;
        uint64_t total_suffix_hits = 0u;
        uint64_t total_suffix_accepted = 0u;
        uint64_t total_short_burst_declines = 0u;
        uint64_t total_committed_tokens_ingested = 0u;
    };

    /**
     * @brief Request-owned CPU prompt-suffix controller with exact GPU
     *        (`DeviceMTPPromptSuffixMath.h`) admission, bursting, profitability
     *        gate, and committed-only SAM lifecycle parity.
     *
     * Ownership and Lifecycle:
     * - Owned by `OrchestrationRunner` for CPU single-request MTP execution.
     * - `reset()` clears logical request history and gate state while retaining
     *   allocated automaton storage across requests (Maxim 14).
     * - Indexes ONLY target-committed prompt tokens (including prefix-cache
     *   restores) and target-committed output tokens. Provisional draft tokens
     *   never mutate the committed SAM.
     * - Enforces `min_match_length = 3` (`>= 2`), `StopBurstAtMiss` (zero
     *   predictor KV repair), and the live Track 77C/D `E'/T' > E/T` gate with
     *   precision floor `>= 0.35` and `warmup = 4` / `cooldown = 8` transactions.
     */
    class CPUMTPPromptSuffixController
    {
    public:
        explicit CPUMTPPromptSuffixController(
            MTPPromptSuffixPolicy policy = {},
            MTPPromptSuffixCostProfile costs = {});

        /** @brief Clear request-local SAM history and gate telemetry while keeping capacity. */
        void reset() noexcept;

        /**
         * @brief Reset request state and seed the full committed prompt
         *        (preserving a 512-token decode-headroom window if prompt approaches cap).
         */
        void resetAndSeedPrompt(std::span<const int32_t> prompt_tokens);

        /** @brief Append one target-committed output token (fails closed on capacity). */
        void appendCommittedToken(int32_t token);

        /** @brief Append a span of target-committed output tokens (fails closed on capacity). */
        void appendCommittedTokens(std::span<const int32_t> tokens);

        /**
         * @brief Probe up to `max_draft_depth` suffix tokens from the committed frontier.
         * @param max_draft_depth Maximum draft tokens permitted for this transaction.
         * @param provisional_prefix_token Unemitted condition token (`>= 0`) for
         *        `PendingResponse` / all-accepted `ready_token` boundaries, or `-1`
         *        when the leading condition token is already committed in SAM.
         * @param verifier_suffix_ms_fn Optional callback `double(uint32_t k_suffix)`
         *        returning verifier-only time `V(k)` (ms) for a `1+k` row burst.
         * @param baseline_neural_tx_ms Expected pure-neural transaction time `T_n` (ms)
         *        at the current adaptive/fixed neural depth (if `<= 0`, derived from
         *        `costs_` and `ema_neural_depth_`).
         */
        [[nodiscard]] CPUMTPPromptSuffixProbeResult probeNextTransaction(
            int max_draft_depth,
            int32_t provisional_prefix_token,
            double verifier_base_ms,
            double neural_hop_ms,
            double baseline_neural_tx_ms = 0.0,
            double (*verifier_suffix_ms_fn)(uint32_t, const void *) = nullptr,
            const void *verifier_suffix_ctx = nullptr);

        /**
         * @brief Update the live `E'/T' > E/T` profitability gate and neural/suffix EMAs
         *        after target verification commits a transaction.
         */
        void recordTransactionOutcome(
            bool ran_suffix,
            uint32_t suffix_hits,
            int executed_draft_depth,
            uint32_t accepted_prefix,
            uint32_t emitted_tokens,
            double verifier_suffix_ms,
            double baseline_neural_tx_ms) noexcept;

        /** @brief Exact Track 77C cross-multiplied profitability check matching GPU. */
        [[nodiscard]] bool suffixBurstBeatsNeural(
            uint32_t k_suffix,
            double verifier_suffix_ms,
            double baseline_neural_tx_ms,
            double precision_override = -1.0) const noexcept;

        /** @brief Current committed history length indexed in the SAM. */
        [[nodiscard]] size_t committedLength() const noexcept { return automaton_.committedLength(); }
        /** @brief Current rolling EMA of neural draft depth (for exact CPU baseline pricing). */
        [[nodiscard]] double emaNeuralDepth() const noexcept { return ema_neural_depth_; }
        /** @brief Current rolling EMA of neural emitted tokens per transaction. */
        [[nodiscard]] double emaNeuralEmitted() const noexcept { return ema_neural_emitted_; }
        /** @brief Current rolling EMA of suffix token acceptance precision. */
        [[nodiscard]] double emaSuffixPrecision() const noexcept { return ema_suffix_precision_; }
        /** @brief True if the fixed history bound was reached (fails closed to neural). */
        [[nodiscard]] bool capacitySaturated() const noexcept { return capacity_saturated_; }
        /** @brief Immutable policy accessor. */
        [[nodiscard]] const MTPPromptSuffixPolicy &policy() const noexcept { return policy_; }
        /** @brief Cumulative telemetry snapshot. */
        [[nodiscard]] const CPUMTPPromptSuffixStats &stats() const noexcept { return stats_; }

    private:
        MTPPromptSuffixPolicy policy_{};
        MTPPromptSuffixCostProfile costs_{};
        MTPPromptSuffixAutomaton automaton_;
        CPUMTPPromptSuffixStats stats_{};
        bool capacity_saturated_ = false;
        uint32_t cooldown_remaining_ = 0u;
        uint32_t window_active_txs_ = 0u;
        uint32_t window_suffix_hits_ = 0u;
        uint32_t window_suffix_accepted_ = 0u;
        double ema_neural_emitted_ = 3.0;
        double ema_neural_depth_ = 4.0;
        double ema_suffix_precision_ = 0.85;
        double window_hybrid_emitted_ = 0.0;
        double window_hybrid_ms_ = 0.0;
        double window_baseline_emitted_ = 0.0;
        double window_baseline_ms_ = 0.0;
    };

} // namespace llaminar2
