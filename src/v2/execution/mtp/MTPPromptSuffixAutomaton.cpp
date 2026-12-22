/**
 * @file MTPPromptSuffixAutomaton.cpp
 * @brief Implementation of the online linear-time Prompt-Suffix Automaton (SAM),
 *        Track 77C/D economic predicates, and live `E'/T' > E/T` profitability gate.
 */

#include "execution/mtp/MTPPromptSuffixAutomaton.h"

#include <cmath>
#include <stdexcept>

namespace llaminar2
{
    namespace
    {
        [[nodiscard]] inline uint32_t hashToken(int32_t token) noexcept
        {
            uint32_t x = static_cast<uint32_t>(token);
            x ^= x >> 16u;
            x *= 0x7feb352du;
            x ^= x >> 15u;
            x *= 0x846ca68bu;
            x ^= x >> 16u;
            return x;
        }

        [[nodiscard]] inline bool isFiniteNonNegative(double v) noexcept
        {
            return std::isfinite(v) && v >= 0.0;
        }

        [[nodiscard]] inline bool isFinitePositive(double v) noexcept
        {
            return std::isfinite(v) && v > 0.0;
        }
    } // namespace

    void MTPPromptSuffixPolicy::validate() const
    {
        if (min_match_length == 0u)
        {
            throw std::invalid_argument(
                "MTPPromptSuffixPolicy::min_match_length must be >= 1");
        }
        if (min_match_length < kMTPPromptSuffixMinProductionLength &&
            !allow_diagnostic_length_one)
        {
            throw std::invalid_argument(
                "MTPPromptSuffixPolicy::min_match_length must be >= 2 in production "
                "(Track 77D forbids ambiguous 1-token suffixes unless allow_diagnostic_length_one=true)");
        }
        if (miss_policy != MTPPromptSuffixMissPolicy::StopBurstAtMiss &&
            miss_policy != MTPPromptSuffixMissPolicy::RepairPredictorAndContinue)
        {
            throw std::invalid_argument("MTPPromptSuffixPolicy has invalid miss_policy");
        }
    }

    void MTPPromptSuffixCostProfile::validate() const
    {
        if (!isFinitePositive(verifier_base_ms) || !isFinitePositive(neural_hop_ms))
        {
            throw std::invalid_argument(
                "MTPPromptSuffixCostProfile verifier_base_ms and neural_hop_ms must be finite and > 0");
        }
        if (!isFiniteNonNegative(suffix_probe_ms) ||
            !isFiniteNonNegative(repair_fixed_ms) ||
            !isFiniteNonNegative(repair_per_token_ms) ||
            !isFiniteNonNegative(min_throughput_gain_ratio))
        {
            throw std::invalid_argument(
                "MTPPromptSuffixCostProfile latency and margin terms must be finite and >= 0");
        }
        if (!std::isfinite(min_suffix_precision) ||
            min_suffix_precision < 0.0 || min_suffix_precision > 1.0)
        {
            throw std::invalid_argument(
                "MTPPromptSuffixCostProfile::min_suffix_precision must lie in [0, 1]");
        }
    }

    bool MTPPromptSuffixEconomics::perHopSavesCost(
        double hit_probability,
        double suffix_probe_ms,
        double neural_hop_ms) noexcept
    {
        if (!std::isfinite(hit_probability) || !std::isfinite(suffix_probe_ms) ||
            !std::isfinite(neural_hop_ms))
        {
            return false;
        }
        if (hit_probability <= 0.0 || neural_hop_ms <= 0.0 || suffix_probe_ms < 0.0)
        {
            return false;
        }
        return suffix_probe_ms < hit_probability * neural_hop_ms;
    }

    double MTPPromptSuffixEconomics::expectedHybridHopCostMs(
        double hit_probability,
        double suffix_probe_ms,
        double neural_hop_ms) noexcept
    {
        const double h = std::clamp(hit_probability, 0.0, 1.0);
        return suffix_probe_ms + (1.0 - h) * neural_hop_ms;
    }

    bool MTPPromptSuffixEconomics::switchImprovesThroughput(
        double remaining_reward_R,
        double verifier_time_V_ms,
        double neural_precision_pn,
        double neural_cost_cn_ms,
        double suffix_precision_ps,
        double effective_suffix_cost_ms) noexcept
    {
        if (!std::isfinite(remaining_reward_R) || !isFinitePositive(verifier_time_V_ms) ||
            !std::isfinite(neural_precision_pn) || !isFiniteNonNegative(neural_cost_cn_ms) ||
            !std::isfinite(suffix_precision_ps) || !isFiniteNonNegative(effective_suffix_cost_ms))
        {
            return false;
        }
        const double lhs = (remaining_reward_R + suffix_precision_ps) *
                           (verifier_time_V_ms + neural_cost_cn_ms);
        const double rhs = (remaining_reward_R + neural_precision_pn) *
                           (verifier_time_V_ms + effective_suffix_cost_ms);
        return lhs > rhs;
    }

    bool MTPPromptSuffixEconomics::triggersAmbiguousSuffixTrap(
        double verifier_time_V_ms,
        double neural_precision_pn,
        double neural_cost_cn_ms,
        double suffix_precision_ps,
        double suffix_cost_cs_ms) noexcept
    {
        if (!isFinitePositive(verifier_time_V_ms) || !std::isfinite(neural_precision_pn) ||
            !isFiniteNonNegative(neural_cost_cn_ms) || !std::isfinite(suffix_precision_ps) ||
            !isFiniteNonNegative(suffix_cost_cs_ms))
        {
            return false;
        }
        const double lhs = verifier_time_V_ms * (neural_precision_pn - suffix_precision_ps);
        const double rhs = neural_cost_cn_ms * (1.0 + suffix_precision_ps) -
                           suffix_cost_cs_ms * (1.0 + neural_precision_pn);
        return lhs > rhs;
    }

    bool MTPPromptSuffixEconomics::throughputStrictlyDominates(
        double hybrid_emitted_E_prime,
        double hybrid_time_T_prime_ms,
        double baseline_emitted_E,
        double baseline_time_T_ms,
        double min_gain_margin) noexcept
    {
        if (!isFinitePositive(hybrid_time_T_prime_ms) || !isFinitePositive(baseline_time_T_ms) ||
            !isFiniteNonNegative(hybrid_emitted_E_prime) || !isFiniteNonNegative(baseline_emitted_E) ||
            !isFiniteNonNegative(min_gain_margin))
        {
            return false;
        }
        return (hybrid_emitted_E_prime * baseline_time_T_ms) >
               ((1.0 + min_gain_margin) * baseline_emitted_E * hybrid_time_T_prime_ms);
    }

    MTPPromptSuffixAutomaton::MTPPromptSuffixAutomaton(
        size_t reserve_tokens,
        size_t max_history_tokens)
        : max_history_tokens_(max_history_tokens)
    {
        if (reserve_tokens > 0u)
        {
            reserve(reserve_tokens);
        }
        states_.push_back(State{.len = 0, .link = -1, .first_end = -1});
        last_state_ = 0;
    }

    void MTPPromptSuffixAutomaton::reserve(size_t max_tokens)
    {
        history_.reserve(max_tokens);
        states_.reserve(max_tokens * 2u + 1u);
    }

    void MTPPromptSuffixAutomaton::reset()
    {
        history_.clear();
        states_.clear();
        overflow_tables_.clear();
        states_.push_back(State{.len = 0, .link = -1, .first_end = -1});
        last_state_ = 0;
        ++committed_generation_;
    }

    int32_t MTPPromptSuffixAutomaton::allocateState(int32_t len, int32_t link, int32_t first_end)
    {
        const int32_t idx = static_cast<int32_t>(states_.size());
        states_.push_back(State{.len = len, .link = link, .first_end = first_end});
        return idx;
    }

    int32_t MTPPromptSuffixAutomaton::cloneState(int32_t src_state, int32_t new_len)
    {
        const int32_t clone_idx = static_cast<int32_t>(states_.size());
        State copy = states_[static_cast<size_t>(src_state)];
        copy.len = new_len;
        if (copy.overflow_index >= 0)
        {
            const int32_t new_overflow_idx = static_cast<int32_t>(overflow_tables_.size());
            OverflowTable tbl_copy = overflow_tables_[static_cast<size_t>(copy.overflow_index)];
            overflow_tables_.push_back(std::move(tbl_copy));
            copy.overflow_index = new_overflow_idx;
        }
        states_.push_back(copy);
        return clone_idx;
    }

    int32_t MTPPromptSuffixAutomaton::findEdge(int32_t state_idx, int32_t token) const noexcept
    {
        const State &st = states_[static_cast<size_t>(state_idx)];
        if (st.overflow_index < 0)
        {
            if (st.inline_tok[0] == token)
                return st.inline_dst[0];
            if (st.inline_tok[1] == token)
                return st.inline_dst[1];
            return -1;
        }
        const OverflowTable &tbl = overflow_tables_[static_cast<size_t>(st.overflow_index)];
        const size_t mask = tbl.slots.size() - 1u;
        size_t slot = static_cast<size_t>(hashToken(token)) & mask;
        for (;;)
        {
            const Edge &e = tbl.slots[slot];
            if (e.token == token)
                return e.next_state;
            if (e.token == kMTPPromptSuffixInvalidToken)
                return -1;
            slot = (slot + 1u) & mask;
        }
    }

    void MTPPromptSuffixAutomaton::insertOverflowSlot(
        OverflowTable &table,
        int32_t token,
        int32_t dest_state)
    {
        if (table.slots.empty() || (static_cast<size_t>(table.size) + 1u) * 2u > table.slots.size())
        {
            const size_t new_cap = table.slots.empty() ? 8u : table.slots.size() * 2u;
            std::vector<Edge> grown(new_cap);
            const size_t mask = new_cap - 1u;
            for (const Edge &old : table.slots)
            {
                if (old.token == kMTPPromptSuffixInvalidToken)
                    continue;
                size_t slot = static_cast<size_t>(hashToken(old.token)) & mask;
                while (grown[slot].token != kMTPPromptSuffixInvalidToken)
                {
                    slot = (slot + 1u) & mask;
                }
                grown[slot] = old;
            }
            table.slots = std::move(grown);
        }

        const size_t mask = table.slots.size() - 1u;
        size_t slot = static_cast<size_t>(hashToken(token)) & mask;
        for (;;)
        {
            Edge &e = table.slots[slot];
            if (e.token == token)
            {
                e.next_state = dest_state;
                return;
            }
            if (e.token == kMTPPromptSuffixInvalidToken)
            {
                e.token = token;
                e.next_state = dest_state;
                ++table.size;
                return;
            }
            slot = (slot + 1u) & mask;
        }
    }

    void MTPPromptSuffixAutomaton::promoteToOverflowTable(int32_t state_idx)
    {
        const int32_t ov_idx = static_cast<int32_t>(overflow_tables_.size());
        overflow_tables_.emplace_back();
        OverflowTable &tbl = overflow_tables_.back();
        State &st = states_[static_cast<size_t>(state_idx)];
        for (int i = 0; i < 2; ++i)
        {
            if (st.inline_tok[i] != kMTPPromptSuffixInvalidToken)
            {
                insertOverflowSlot(tbl, st.inline_tok[i], st.inline_dst[i]);
                st.inline_tok[i] = kMTPPromptSuffixInvalidToken;
                st.inline_dst[i] = -1;
            }
        }
        st.overflow_index = ov_idx;
    }

    void MTPPromptSuffixAutomaton::setEdge(int32_t state_idx, int32_t token, int32_t dest_state)
    {
        State &st = states_[static_cast<size_t>(state_idx)];
        if (st.overflow_index < 0)
        {
            for (int i = 0; i < 2; ++i)
            {
                if (st.inline_tok[i] == token)
                {
                    st.inline_dst[i] = dest_state;
                    return;
                }
                if (st.inline_tok[i] == kMTPPromptSuffixInvalidToken)
                {
                    st.inline_tok[i] = token;
                    st.inline_dst[i] = dest_state;
                    ++st.edge_count;
                    return;
                }
            }
            promoteToOverflowTable(state_idx);
        }
        OverflowTable &tbl = overflow_tables_[static_cast<size_t>(states_[static_cast<size_t>(state_idx)].overflow_index)];
        const uint32_t prev_size = tbl.size;
        insertOverflowSlot(tbl, token, dest_state);
        if (tbl.size > prev_size)
        {
            ++states_[static_cast<size_t>(state_idx)].edge_count;
        }
    }

    void MTPPromptSuffixAutomaton::appendCommittedToken(int32_t token)
    {
        if (token < 0)
        {
            throw std::invalid_argument("MTPPromptSuffixAutomaton rejects negative token IDs");
        }
        if (max_history_tokens_ > 0u && history_.size() >= max_history_tokens_)
        {
            throw std::length_error(
                "MTPPromptSuffixAutomaton committed history exceeded max_history_tokens capacity");
        }

        int32_t p = last_state_;
        const int32_t end_pos = static_cast<int32_t>(history_.size());
        const int32_t cur = allocateState(states_[static_cast<size_t>(p)].len + 1, 0, end_pos);
        history_.push_back(token);
        last_state_ = cur;
        ++committed_generation_;

        while (p != -1 && findEdge(p, token) < 0)
        {
            setEdge(p, token, cur);
            p = states_[static_cast<size_t>(p)].link;
        }
        if (p == -1)
        {
            states_[static_cast<size_t>(cur)].link = 0;
            return;
        }

        const int32_t q = findEdge(p, token);
        if (states_[static_cast<size_t>(p)].len + 1 == states_[static_cast<size_t>(q)].len)
        {
            states_[static_cast<size_t>(cur)].link = q;
            return;
        }

        const int32_t clone = cloneState(q, states_[static_cast<size_t>(p)].len + 1);
        while (p != -1 && findEdge(p, token) == q)
        {
            setEdge(p, token, clone);
            p = states_[static_cast<size_t>(p)].link;
        }
        states_[static_cast<size_t>(q)].link = clone;
        states_[static_cast<size_t>(cur)].link = clone;
    }

    void MTPPromptSuffixAutomaton::appendCommittedTokens(std::span<const int32_t> tokens)
    {
        if (tokens.empty())
            return;
        if (max_history_tokens_ > 0u &&
            tokens.size() > max_history_tokens_ - history_.size())
        {
            throw std::length_error(
                "MTPPromptSuffixAutomaton batch commit exceeds max_history_tokens capacity");
        }
        for (int32_t tok : tokens)
        {
            if (tok < 0)
            {
                throw std::invalid_argument(
                    "MTPPromptSuffixAutomaton rejects negative token IDs in batch commit");
            }
        }
        for (int32_t tok : tokens)
        {
            appendCommittedToken(tok);
        }
    }

    MTPPromptSuffixCursor MTPPromptSuffixAutomaton::beginTransactionCursor() const noexcept
    {
        return MTPPromptSuffixCursor{
            .state = last_state_,
            .match_len = static_cast<uint32_t>(states_[static_cast<size_t>(last_state_)].len),
            .committed_generation = committed_generation_,
            .provisional_steps = 0u,
        };
    }

    void MTPPromptSuffixAutomaton::advanceProvisional(
        MTPPromptSuffixCursor &cursor,
        int32_t provisional_token) const
    {
        if (cursor.committed_generation != committed_generation_)
        {
            throw std::logic_error(
                "MTPPromptSuffixCursor stale generation: cursor must be discarded after commit or reset");
        }
        if (provisional_token < 0)
        {
            throw std::invalid_argument("Provisional token ID must be non-negative");
        }

        int32_t s = cursor.state;
        uint32_t l = cursor.match_len;
        while (s > 0 && findEdge(s, provisional_token) < 0)
        {
            s = states_[static_cast<size_t>(s)].link;
            l = static_cast<uint32_t>(states_[static_cast<size_t>(s)].len);
        }
        const int32_t next = findEdge(s, provisional_token);
        if (next >= 0)
        {
            cursor.state = next;
            cursor.match_len = l + 1u;
        }
        else
        {
            cursor.state = 0;
            cursor.match_len = 0u;
        }
        ++cursor.provisional_steps;
    }

    MTPPromptSuffixLookupResult MTPPromptSuffixAutomaton::resolveFromState(
        int32_t state_idx,
        uint32_t match_len,
        const MTPPromptSuffixPolicy &policy) const
    {
        policy.validate();
        MTPPromptSuffixLookupResult out;
        if (history_.empty())
        {
            out.miss_reason = MTPPromptSuffixMissReason::EmptyHistory;
            return out;
        }

        int32_t s = state_idx;
        uint32_t l = match_len;
        bool saw_no_successor = false;
        bool saw_ambiguous = false;

        while (s > 0 && l >= policy.min_match_length)
        {
            const State &st = states_[static_cast<size_t>(s)];
            const int32_t following = st.first_end + 1;
            if (following >= 0 && static_cast<size_t>(following) < history_.size())
            {
                if (policy.max_distinct_continuations == 0u ||
                    st.edge_count <= policy.max_distinct_continuations)
                {
                    out.hit = true;
                    out.proposed_token = history_[static_cast<size_t>(following)];
                    out.matched_length = l;
                    out.first_end_position = st.first_end;
                    out.successor_position = following;
                    out.distinct_continuations = st.edge_count;
                    out.miss_reason = MTPPromptSuffixMissReason::None;
                    return out;
                }
                saw_ambiguous = true;
            }
            else
            {
                saw_no_successor = true;
            }

            s = st.link;
            l = (s > 0) ? static_cast<uint32_t>(states_[static_cast<size_t>(s)].len) : 0u;
        }

        out.matched_length = match_len;
        if (saw_ambiguous)
            out.miss_reason = MTPPromptSuffixMissReason::AmbiguousSuffix;
        else if (saw_no_successor && match_len >= policy.min_match_length)
            out.miss_reason = MTPPromptSuffixMissReason::NoSuccessor;
        else
            out.miss_reason = MTPPromptSuffixMissReason::BelowMinLength;
        return out;
    }

    MTPPromptSuffixLookupResult MTPPromptSuffixAutomaton::probeCursor(
        const MTPPromptSuffixCursor &cursor,
        const MTPPromptSuffixPolicy &policy) const
    {
        if (cursor.committed_generation != committed_generation_)
        {
            throw std::logic_error(
                "MTPPromptSuffixCursor stale generation: cannot probe cursor from an earlier commit");
        }
        return resolveFromState(cursor.state, cursor.match_len, policy);
    }

    MTPPromptSuffixLookupResult MTPPromptSuffixAutomaton::lookupQuery(
        std::span<const int32_t> query,
        const MTPPromptSuffixPolicy &policy) const
    {
        policy.validate();
        if (history_.empty())
        {
            return MTPPromptSuffixLookupResult{
                .miss_reason = MTPPromptSuffixMissReason::EmptyHistory};
        }

        int32_t s = 0;
        uint32_t l = 0u;
        for (int32_t tok : query)
        {
            if (tok < 0)
            {
                throw std::invalid_argument("Query contains negative token ID");
            }
            while (s > 0 && findEdge(s, tok) < 0)
            {
                s = states_[static_cast<size_t>(s)].link;
                l = static_cast<uint32_t>(states_[static_cast<size_t>(s)].len);
            }
            const int32_t next = findEdge(s, tok);
            if (next >= 0)
            {
                s = next;
                ++l;
            }
            else
            {
                s = 0;
                l = 0u;
            }
        }
        return resolveFromState(s, l, policy);
    }

    size_t MTPPromptSuffixAutomaton::estimatedMemoryBytes() const noexcept
    {
        size_t bytes = history_.capacity() * sizeof(int32_t) +
                       states_.capacity() * sizeof(State) +
                       overflow_tables_.capacity() * sizeof(OverflowTable);
        for (const OverflowTable &tbl : overflow_tables_)
        {
            bytes += tbl.slots.capacity() * sizeof(Edge);
        }
        return bytes;
    }

    MTPPromptSuffixProfitabilityGate::MTPPromptSuffixProfitabilityGate(
        MTPPromptSuffixPolicy policy,
        MTPPromptSuffixCostProfile costs)
        : policy_(policy), costs_(costs)
    {
        policy_.validate();
        costs_.validate();
        reset();
    }

    void MTPPromptSuffixProfitabilityGate::resetWindow() noexcept
    {
        window_active_txs_ = 0u;
        window_suffix_hits_ = 0u;
        window_suffix_accepted_ = 0u;
        window_hybrid_emitted_ = 0.0;
        window_hybrid_ms_ = 0.0;
        window_baseline_emitted_ = 0.0;
        window_baseline_ms_ = 0.0;
    }

    void MTPPromptSuffixProfitabilityGate::reset() noexcept
    {
        stats_ = MTPPromptSuffixGateStats{};
        stats_.state = MTPPromptSuffixGateState::WarmupProbe;
        cooldown_remaining_ = 0u;
        resetWindow();
    }

    bool MTPPromptSuffixProfitabilityGate::shouldUseSuffixForNextTransaction() const noexcept
    {
        return stats_.state == MTPPromptSuffixGateState::WarmupProbe ||
               stats_.state == MTPPromptSuffixGateState::Enabled;
    }

    void MTPPromptSuffixProfitabilityGate::recordTransactionOutcome(
        const MTPPromptSuffixTransactionPlan &plan,
        uint32_t accepted_draft_prefix,
        uint32_t emitted_tokens,
        double counterfactual_baseline_emitted,
        double observed_verifier_ms)
    {
        if (accepted_draft_prefix > plan.hops.size())
        {
            throw std::invalid_argument(
                "accepted_draft_prefix cannot exceed emitted proposal count");
        }
        if (!std::isfinite(counterfactual_baseline_emitted) ||
            counterfactual_baseline_emitted < 0.0)
        {
            throw std::invalid_argument(
                "counterfactual_baseline_emitted must be finite and >= 0");
        }
        const double verifier_ms =
            observed_verifier_ms > 0.0 ? observed_verifier_ms : costs_.verifier_base_ms;

        // Enforce Zero-Uncharged-Skip Invariant on every recorded plan:
        // if any neural hop followed suffix hops, exact repair must have been charged.
        if (plan.accounting.neural_hops > 0u && plan.accounting.suffix_hits > 0u)
        {
            uint32_t skipped_before_neural = 0u;
            uint32_t repaired_total = 0u;
            bool saw_suffix = false;
            for (const MTPPromptSuffixPlannedHop &h : plan.hops)
            {
                if (h.from_suffix)
                {
                    ++skipped_before_neural;
                    saw_suffix = true;
                }
                else
                {
                    if (saw_suffix && skipped_before_neural > 0u)
                    {
                        if (!h.triggered_predictor_repair ||
                            h.repaired_tokens_before_hop != skipped_before_neural)
                        {
                            throw std::logic_error(
                                "Uncharged skipped neural hop detected in suffix transaction plan");
                        }
                        repaired_total += h.repaired_tokens_before_hop;
                        skipped_before_neural = 0u;
                    }
                }
            }
            if (repaired_total != plan.accounting.skipped_neural_hops_repaired)
            {
                throw std::logic_error(
                    "Repair accounting mismatch between planned hops and transaction ledger");
            }
        }

        ++stats_.total_transactions;
        const double hybrid_tx_ms = verifier_ms + plan.accounting.totalHybridDraftMs();
        const double baseline_tx_ms = verifier_ms + plan.accounting.baseline_neural_ms;

        stats_.hybrid_emitted_tokens += static_cast<double>(emitted_tokens);
        stats_.hybrid_elapsed_ms += hybrid_tx_ms;
        stats_.baseline_emitted_tokens += counterfactual_baseline_emitted;
        stats_.baseline_elapsed_ms += baseline_tx_ms;

        stats_.repaired_tokens += plan.accounting.skipped_neural_hops_repaired;
        if (plan.accounting.stopped_burst_at_miss)
        {
            ++stats_.burst_early_stops;
        }
        if (accepted_draft_prefix < plan.hops.size())
        {
            ++stats_.cursor_discards;
        }

        uint32_t tx_suffix_accepted = 0u;
        uint32_t tx_neural_accepted = 0u;
        for (uint32_t i = 0u; i < accepted_draft_prefix; ++i)
        {
            if (plan.hops[i].from_suffix)
                ++tx_suffix_accepted;
            else
                ++tx_neural_accepted;
        }
        stats_.suffix_hits += plan.accounting.suffix_hits;
        stats_.suffix_accepted += tx_suffix_accepted;
        stats_.neural_hops += plan.accounting.neural_hops;
        stats_.neural_accepted += tx_neural_accepted;

        if (plan.gate_permitted_suffix)
        {
            ++stats_.active_transactions;
            stats_.suffix_probes += plan.accounting.suffix_probes;
            ++window_active_txs_;
            window_suffix_hits_ += plan.accounting.suffix_hits;
            window_suffix_accepted_ += tx_suffix_accepted;
            window_hybrid_emitted_ += static_cast<double>(emitted_tokens);
            window_hybrid_ms_ += hybrid_tx_ms;
            window_baseline_emitted_ += counterfactual_baseline_emitted;
            window_baseline_ms_ += baseline_tx_ms;
            evaluateGateTransition();
        }
        else
        {
            ++stats_.suppressed_transactions;
            if (stats_.state == MTPPromptSuffixGateState::Suppressed)
            {
                if (cooldown_remaining_ > 0u)
                    --cooldown_remaining_;
                if (cooldown_remaining_ == 0u)
                {
                    // Cooldown expired: reopen a fresh probe window so a workload shift
                    // (e.g., prose -> repetitive code editing at 64K) can re-enable suffix hits.
                    resetWindow();
                    stats_.state = MTPPromptSuffixGateState::WarmupProbe;
                }
            }
        }
    }

    void MTPPromptSuffixProfitabilityGate::evaluateGateTransition() noexcept
    {
        if (stats_.state == MTPPromptSuffixGateState::Disabled)
            return;

        if (window_active_txs_ < costs_.warmup_transactions)
        {
            stats_.state = MTPPromptSuffixGateState::WarmupProbe;
            return;
        }

        // If no suffix hits occurred across the probe window, probing adds pure overhead.
        if (window_suffix_hits_ == 0u)
        {
            stats_.state = MTPPromptSuffixGateState::Suppressed;
            cooldown_remaining_ = costs_.cooldown_transactions;
            return;
        }

        const double suffix_precision =
            static_cast<double>(window_suffix_accepted_) /
            static_cast<double>(window_suffix_hits_);
        const bool precision_ok = suffix_precision >= costs_.min_suffix_precision;
        const bool throughput_ok = MTPPromptSuffixEconomics::throughputStrictlyDominates(
            window_hybrid_emitted_,
            window_hybrid_ms_,
            window_baseline_emitted_,
            window_baseline_ms_,
            costs_.min_throughput_gain_ratio);

        if (precision_ok && throughput_ok)
        {
            stats_.state = MTPPromptSuffixGateState::Enabled;
        }
        else
        {
            stats_.state = MTPPromptSuffixGateState::Suppressed;
            cooldown_remaining_ = costs_.cooldown_transactions;
        }
    }

} // namespace llaminar2
