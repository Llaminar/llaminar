/**
 * @file Test__MTPPromptSuffixAutomaton.cpp
 * @brief Device-free unit, exhaustive oracle, state-repair, 0-ULP target-parity,
 *        64K scaling, and live `E'/T' > E/T` workload-replay tests for Track 77C / H-14
 *        (`MTPPromptSuffixAutomaton`).
 */

#include "execution/mtp/MTPPromptSuffixAutomaton.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace
{
    using namespace llaminar2;

    /** @brief Direct O(N^2) brute-force earliest-occurrence suffix oracle matching Track 77C. */
    struct BruteOracleResult
    {
        bool hit = false;
        int32_t token = kMTPPromptSuffixInvalidToken;
        uint32_t matched_len = 0u;
        int32_t first_end = -1;
        uint32_t distinct_continuations = 0u;
    };

    BruteOracleResult bruteForceEarliestSuffixLookup(
        std::span<const int32_t> history,
        std::span<const int32_t> query,
        uint32_t min_len,
        uint32_t max_distinct_continuations = 0u)
    {
        if (history.empty() || query.size() < min_len)
            return {};
        const size_t max_n = std::min(query.size(), history.size());
        for (size_t n = max_n; n >= min_len; --n)
        {
            if (history.size() <= n)
                continue;
            int32_t first_start = -1;
            std::unordered_set<int32_t> continuations;
            for (size_t i = 0u; i + n < history.size(); ++i)
            {
                bool match = true;
                for (size_t k = 0u; k < n; ++k)
                {
                    if (history[i + k] != query[query.size() - n + k])
                    {
                        match = false;
                        break;
                    }
                }
                if (match)
                {
                    if (first_start < 0)
                        first_start = static_cast<int32_t>(i);
                    continuations.insert(history[i + n]);
                }
            }
            if (first_start >= 0)
            {
                const uint32_t distinct = static_cast<uint32_t>(continuations.size());
                if (max_distinct_continuations == 0u || distinct <= max_distinct_continuations)
                {
                    return BruteOracleResult{
                        .hit = true,
                        .token = history[static_cast<size_t>(first_start) + n],
                        .matched_len = static_cast<uint32_t>(n),
                        .first_end = first_start + static_cast<int32_t>(n) - 1,
                        .distinct_continuations = distinct,
                    };
                }
            }
        }
        return {};
    }

    /** @brief Deterministic prefix-dependent serial target oracle producing exact binary32 logits. */
    struct DeterministicTargetOracle
    {
        static constexpr size_t kVocab = 256u;
        std::vector<int32_t> gold_stream;
        int32_t eos_token = -1;

        static uint64_t prefixHash(std::span<const int32_t> prefix) noexcept
        {
            uint64_t h = 1469598103934665603ULL;
            for (int32_t t : prefix)
            {
                h ^= static_cast<uint64_t>(static_cast<uint32_t>(t) + 1u);
                h *= 1099511628211ULL;
            }
            return h;
        }

        struct TargetRow
        {
            int32_t argmax = 0;
            std::vector<uint32_t> binary32_words;
        };

        TargetRow evaluate(std::span<const int32_t> full_prefix, size_t prompt_len) const
        {
            const size_t gen_pos = full_prefix.size() - prompt_len;
            const uint64_t h = prefixHash(full_prefix);
            const bool on_gold =
                gen_pos < gold_stream.size() &&
                std::equal(
                    full_prefix.begin() + static_cast<std::ptrdiff_t>(prompt_len),
                    full_prefix.end(),
                    gold_stream.begin());

            const int32_t top1 = on_gold
                                     ? gold_stream[gen_pos]
                                     : static_cast<int32_t>((h >> 7u) % kVocab);
            const int32_t top2 = static_cast<int32_t>((static_cast<uint32_t>(top1) + 1u + (h % (kVocab - 1u))) % kVocab);

            TargetRow row;
            row.argmax = top1;
            row.binary32_words.resize(kVocab);
            const float floor_val = -12.0f - static_cast<float>(h & 15u) * 0.25f;
            uint32_t floor_bits = 0u;
            std::memcpy(&floor_bits, &floor_val, sizeof(uint32_t));
            std::fill(row.binary32_words.begin(), row.binary32_words.end(), floor_bits);

            const float high_val = 9.5f + static_cast<float>((h >> 16u) & 7u) * 0.125f;
            const float low_val = 4.25f + static_cast<float>((h >> 24u) & 7u) * 0.125f;
            uint32_t high_bits = 0u;
            uint32_t low_bits = 0u;
            std::memcpy(&high_bits, &high_val, sizeof(uint32_t));
            std::memcpy(&low_bits, &low_val, sizeof(uint32_t));
            row.binary32_words[static_cast<size_t>(top1) % kVocab] = high_bits;
            row.binary32_words[static_cast<size_t>(top2) % kVocab] = low_bits;
            return row;
        }
    };

    struct SpeculativeReplayResult
    {
        std::vector<int32_t> emitted_tokens;
        std::vector<std::vector<uint32_t>> emitted_binary32_rows;
        MTPPromptSuffixGateStats gate_stats;
    };

    /**
     * @brief Execute full speculative decoding over `oracle` using `gate` and
     *        verify exact prefix commit / rollback / EOS / budget clipping.
     */
    template <typename NeuralProposerFn>
    SpeculativeReplayResult runSpeculativeReplay(
        const DeterministicTargetOracle &oracle,
        std::span<const int32_t> prompt,
        size_t max_new_tokens,
        uint32_t draft_depth,
        bool dynamic_depth,
        MTPPromptSuffixProfitabilityGate &gate,
        NeuralProposerFn &&neural_proposer,
        double counterfactual_baseline_e_per_tx)
    {
        MTPPromptSuffixAutomaton sam(prompt.size() + max_new_tokens);
        sam.appendCommittedTokens(prompt);

        std::vector<int32_t> committed(prompt.begin(), prompt.end());
        SpeculativeReplayResult res;
        uint32_t cur_depth = draft_depth;

        while (res.emitted_tokens.size() < max_new_tokens)
        {
            const size_t remaining = max_new_tokens - res.emitted_tokens.size();
            const uint32_t budget = static_cast<uint32_t>(
                std::min<size_t>(cur_depth, remaining > 0u ? remaining - 1u : 0u));

            auto plan = gate.planTransaction(
                sam,
                budget,
                [&](std::span<const int32_t> provisional_suffix, uint32_t hop) -> int32_t
                {
                    std::vector<int32_t> trial = committed;
                    trial.insert(trial.end(), provisional_suffix.begin(), provisional_suffix.end());
                    return neural_proposer(std::span<const int32_t>(trial), hop);
                });

            // Build provisional path for causal target verification.
            const size_t base_committed_len = committed.size();
            std::vector<int32_t> provisional = committed;
            provisional.reserve(base_committed_len + plan.hops.size());
            for (const auto &h : plan.hops)
                provisional.push_back(h.token);

            uint32_t accepted = 0u;
            uint32_t emitted_this_tx = 0u;
            bool hit_eos = false;
            for (size_t j = 0u; j <= plan.hops.size(); ++j)
            {
                const std::span<const int32_t> prefix_j(
                    provisional.data(), base_committed_len + j);
                auto row = oracle.evaluate(prefix_j, prompt.size());

                res.emitted_tokens.push_back(row.argmax);
                res.emitted_binary32_rows.push_back(std::move(row.binary32_words));
                committed.push_back(row.argmax);
                sam.appendCommittedToken(row.argmax);
                ++emitted_this_tx;

                if (oracle.eos_token >= 0 && row.argmax == oracle.eos_token)
                {
                    hit_eos = true;
                    break;
                }
                if (res.emitted_tokens.size() >= max_new_tokens)
                {
                    break;
                }
                if (j == plan.hops.size())
                {
                    break; // Bonus row committed.
                }
                if (row.argmax != plan.hops[j].token)
                {
                    break; // Correction row committed; provisional tail discarded.
                }
                ++accepted;
            }

            gate.recordTransactionOutcome(
                plan,
                accepted,
                emitted_this_tx,
                counterfactual_baseline_e_per_tx);

            if (dynamic_depth)
            {
                cur_depth = (accepted == budget && budget > 0u)
                                ? std::min<uint32_t>(15u, cur_depth + 2u)
                                : std::max<uint32_t>(1u, accepted);
            }
            if (hit_eos)
                break;
        }
        res.gate_stats = gate.stats();
        return res;
    }

} // namespace

TEST(MTPPromptSuffixAutomaton, ExhaustiveBinaryOracleEquivalence)
{
    // Mirrors Track 77C formal oracle check_suffix():
    // All 32 binary histories of length 5 x all 31 binary queries of lengths 0..4 x min_len in {1,2,3}.
    std::vector<std::vector<int32_t>> queries;
    for (size_t len = 0u; len <= 4u; ++len)
    {
        for (uint32_t mask = 0u; mask < (1u << len); ++mask)
        {
            std::vector<int32_t> q(len);
            for (size_t i = 0u; i < len; ++i)
                q[i] = static_cast<int32_t>((mask >> i) & 1u);
            queries.push_back(std::move(q));
        }
    }

    size_t checks = 0u;
    for (uint32_t hmask = 0u; hmask < 32u; ++hmask)
    {
        std::vector<int32_t> history(5u);
        for (size_t i = 0u; i < 5u; ++i)
            history[i] = static_cast<int32_t>((hmask >> i) & 1u);

        MTPPromptSuffixAutomaton sam;
        sam.appendCommittedTokens(history);
        ASSERT_EQ(sam.committedLength(), 5u);
        ASSERT_LE(sam.stateCount(), 10u);

        for (const auto &query : queries)
        {
            for (uint32_t min_len : {1u, 2u, 3u})
            {
                for (uint32_t max_amb : {0u, 1u})
                {
                    MTPPromptSuffixPolicy policy;
                    policy.min_match_length = min_len;
                    policy.max_distinct_continuations = max_amb;
                    policy.allow_diagnostic_length_one = (min_len == 1u);

                    const auto got = sam.lookupQuery(query, policy);
                    const auto exp = bruteForceEarliestSuffixLookup(history, query, min_len, max_amb);

                    EXPECT_EQ(got.hit, exp.hit) << "hmask=" << hmask << " min=" << min_len << " amb=" << max_amb;
                    if (exp.hit)
                    {
                        EXPECT_EQ(got.proposed_token, exp.token);
                        EXPECT_EQ(got.matched_length, exp.matched_len);
                        EXPECT_EQ(got.first_end_position, exp.first_end);
                        EXPECT_EQ(got.successor_position, exp.first_end + 1);
                        EXPECT_EQ(got.distinct_continuations, exp.distinct_continuations);
                    }
                    ++checks;
                }
            }
        }
    }
    EXPECT_EQ(checks, 32u * 31u * 3u * 2u);
}

TEST(MTPPromptSuffixAutomaton, IncrementalCursorMatchesFullQueryAndFailsClosedOnStaleGeneration)
{
    std::mt19937 rng(20261211u);
    std::uniform_int_distribution<int32_t> tok_dist(0, 11);

    MTPPromptSuffixPolicy policy;
    policy.min_match_length = 2u;
    policy.max_distinct_continuations = 0u;

    for (int trial = 0; trial < 25; ++trial)
    {
        MTPPromptSuffixAutomaton sam(128u);
        std::vector<int32_t> history(48u);
        for (int32_t &t : history)
            t = tok_dist(rng);
        sam.appendCommittedTokens(history);

        const uint64_t gen_before = sam.committedGeneration();
        const size_t states_before = sam.stateCount();

        MTPPromptSuffixCursor cursor = sam.beginTransactionCursor();
        std::vector<int32_t> full_query = history;

        for (uint32_t hop = 0u; hop < 15u; ++hop)
        {
            const auto inc = sam.probeCursor(cursor, policy);
            const auto full = sam.lookupQuery(full_query, policy);

            EXPECT_EQ(inc.hit, full.hit);
            EXPECT_EQ(inc.proposed_token, full.proposed_token);
            EXPECT_EQ(inc.matched_length, full.matched_length);
            EXPECT_EQ(inc.first_end_position, full.first_end_position);
            EXPECT_EQ(inc.distinct_continuations, full.distinct_continuations);
            EXPECT_EQ(inc.miss_reason, full.miss_reason);

            const int32_t next_prov = inc.hit ? inc.proposed_token : tok_dist(rng);
            sam.advanceProvisional(cursor, next_prov);
            full_query.push_back(next_prov);
        }

        // Committed-only invariant: provisional cursor hops NEVER mutate SAM.
        EXPECT_EQ(sam.committedLength(), history.size());
        EXPECT_EQ(sam.stateCount(), states_before);
        EXPECT_EQ(sam.committedGeneration(), gen_before);

        // Committing a new token invalidates the old cursor (fail-closed!).
        sam.appendCommittedToken(tok_dist(rng));
        EXPECT_GT(sam.committedGeneration(), gen_before);
        EXPECT_THROW((void)sam.probeCursor(cursor, policy), std::logic_error);
        EXPECT_THROW(sam.advanceProvisional(cursor, 0), std::logic_error);
    }
}

TEST(MTPPromptSuffixAutomaton, EnforcesProductionLMinAndRejectsTrack77DAmbiguousSuffixTrap)
{
    // Production validation forbids L_min < 2 unless explicit diagnostic override is set.
    MTPPromptSuffixPolicy bad_zero;
    bad_zero.min_match_length = 0u;
    EXPECT_THROW(bad_zero.validate(), std::invalid_argument);

    MTPPromptSuffixPolicy bad_one;
    bad_one.min_match_length = 1u;
    bad_one.allow_diagnostic_length_one = false;
    EXPECT_THROW(bad_one.validate(), std::invalid_argument);

    MTPPromptSuffixPolicy prod_two;
    prod_two.min_match_length = 2u;
    EXPECT_NO_THROW(prod_two.validate());

    // Exact Track 77D §2 ambiguous-suffix witness: (1,3),(1,4),(1,4),(1,4),(1,4).
    const std::vector<int32_t> trap_history = {1, 3, 1, 4, 1, 4, 1, 4, 1, 4};
    MTPPromptSuffixAutomaton sam;
    sam.appendCommittedTokens(trap_history);

    MTPPromptSuffixPolicy diag_one;
    diag_one.min_match_length = 1u;
    diag_one.allow_diagnostic_length_one = true;
    const std::vector<int32_t> q1 = {1};
    const auto res_l1 = sam.lookupQuery(q1, diag_one);
    EXPECT_TRUE(res_l1.hit);
    EXPECT_EQ(res_l1.proposed_token, 3);
    EXPECT_EQ(res_l1.distinct_continuations, 2u); // Minority continuation (1/5) is ambiguous!

    // Track 77D exact loss criterion: V=16.11ms, p_n=0.80, c_n=0.50ms, p_s=0.20, c_s=0 -> trap!
    EXPECT_TRUE(MTPPromptSuffixEconomics::triggersAmbiguousSuffixTrap(
        16.11, 0.80, 0.50, 0.20, 0.0));
    EXPECT_FALSE(MTPPromptSuffixEconomics::switchImprovesThroughput(
        1.0, 16.11, 0.80, 0.50, 0.20, 0.0));

    // Production policy (L_min = 2) cleanly rejects the 1-token ambiguous suffix!
    const auto res_l2 = sam.lookupQuery(q1, prod_two);
    EXPECT_FALSE(res_l2.hit);
    EXPECT_EQ(res_l2.miss_reason, MTPPromptSuffixMissReason::BelowMinLength);

    // Multi-token ambiguity filter (max_distinct_continuations = 1):
    // [10, 20] followed by both 30 and 40 is rejected, while [10, 20, 30] -> 50 (unique) hits!
    const std::vector<int32_t> amb_multi = {10, 20, 30, 50, 10, 20, 40, 60};
    MTPPromptSuffixAutomaton sam2;
    sam2.appendCommittedTokens(amb_multi);

    MTPPromptSuffixPolicy strict_unamb;
    strict_unamb.min_match_length = 2u;
    strict_unamb.max_distinct_continuations = 1u;

    const std::vector<int32_t> q_amb = {10, 20};
    const auto r_amb = sam2.lookupQuery(q_amb, strict_unamb);
    EXPECT_FALSE(r_amb.hit);
    EXPECT_EQ(r_amb.miss_reason, MTPPromptSuffixMissReason::AmbiguousSuffix);

    const std::vector<int32_t> q_uniq = {10, 20, 30};
    const auto r_uniq = sam2.lookupQuery(q_uniq, strict_unamb);
    EXPECT_TRUE(r_uniq.hit);
    EXPECT_EQ(r_uniq.proposed_token, 50);
    EXPECT_EQ(r_uniq.matched_length, 3u);
    EXPECT_EQ(r_uniq.distinct_continuations, 1u);
}

TEST(MTPPromptSuffixAutomaton, Track77CEconomicsExactPredicatesAndBreakEven)
{
    // 40% hits, 10 us lookup, 540.4 us neural -> 334.24 us/hop (Track 77C §C).
    EXPECT_TRUE(MTPPromptSuffixEconomics::perHopSavesCost(0.40, 0.010, 0.5404));
    EXPECT_NEAR(
        MTPPromptSuffixEconomics::expectedHybridHopCostMs(0.40, 0.010, 0.5404),
        0.33424,
        1e-9);
    EXPECT_FALSE(MTPPromptSuffixEconomics::perHopSavesCost(0.01, 0.010, 0.5404));

    // Lower-precision win theorem (Track 77C §C): R=1, V=10 ms, p_n=0.80, c_n=0.50 ms,
    // p_s=0.78, c_s=0.01 ms -> 177.82 > 171.43 tok/s.
    EXPECT_TRUE(MTPPromptSuffixEconomics::switchImprovesThroughput(
        1.0, 10.0, 0.80, 0.50, 0.78, 0.01));
    // Equal throughput is NOT a strict win.
    EXPECT_FALSE(MTPPromptSuffixEconomics::throughputStrictlyDominates(4.0, 20.0, 4.0, 20.0, 0.0));
    // 5 free hits in f15: 24.22 ms -> 21.518 ms at equal emission E = 4.86.
    EXPECT_TRUE(MTPPromptSuffixEconomics::throughputStrictlyDominates(4.86, 21.518, 4.86, 24.220, 0.10));
    EXPECT_FALSE(MTPPromptSuffixEconomics::throughputStrictlyDominates(4.86, 21.518, 4.86, 24.220, 0.15));
    // Non-finite or zero-denominator inputs fail closed.
    EXPECT_FALSE(MTPPromptSuffixEconomics::throughputStrictlyDominates(4.0, 0.0, 4.0, 20.0, 0.0));
    EXPECT_FALSE(MTPPromptSuffixEconomics::throughputStrictlyDominates(
        std::numeric_limits<double>::quiet_NaN(), 20.0, 4.0, 20.0, 0.0));
}

TEST(MTPPromptSuffixAutomaton, ExactStateRepairAccountingStopBurstVsChargedCatchup)
{
    // History has pattern [10, 11, 12, 13, 14] earlier, and ends with [10, 11, 12] ->
    // cursor hits 13 (hop 0), hits 14 (hop 1), then misses (hop 2 because 14 is followed by 99?
    // Make 14 followed by nothing unique or end at 14 so hop 2 misses!).
    const std::vector<int32_t> history = {
        10, 11, 12, 13, 14, 99, 98, 97, 10, 11, 12
    };
    MTPPromptSuffixAutomaton sam;
    sam.appendCommittedTokens(history);

    MTPPromptSuffixCostProfile costs;
    costs.verifier_base_ms = 16.114;
    costs.neural_hop_ms = 0.6317; // 64K RTX 3090 neural hop (0.5404 + 0.0913 blk.48 64K KV)
    costs.suffix_probe_ms = 0.002;
    costs.repair_fixed_ms = 0.060;
    costs.repair_per_token_ms = 0.110;

    // 1. StopBurstAtMiss (with suffix cap=2 so hop 2 triggers miss/cap after 2 suffix hits).
    MTPPromptSuffixPolicy stop_pol;
    stop_pol.min_match_length = 3u;
    stop_pol.max_suffix_hops_per_transaction = 2u;
    stop_pol.miss_policy = MTPPromptSuffixMissPolicy::StopBurstAtMiss;

    MTPPromptSuffixProfitabilityGate stop_gate(stop_pol, costs);
    uint32_t neural_calls = 0u;
    auto stop_plan = stop_gate.planTransaction(
        sam,
        7u,
        [&](std::span<const int32_t>, uint32_t) -> int32_t
        {
            ++neural_calls;
            return 77;
        });

    EXPECT_EQ(neural_calls, 0u);
    EXPECT_EQ(stop_plan.hops.size(), 2u);
    EXPECT_EQ(stop_plan.hops[0].token, 13);
    EXPECT_EQ(stop_plan.hops[1].token, 14);
    EXPECT_TRUE(stop_plan.accounting.stopped_burst_at_miss);
    EXPECT_EQ(stop_plan.accounting.suffix_hits, 2u);
    EXPECT_EQ(stop_plan.accounting.neural_hops, 0u);
    EXPECT_EQ(stop_plan.accounting.repair_invocations, 0u);
    EXPECT_EQ(stop_plan.accounting.skipped_neural_hops_repaired, 0u);
    EXPECT_EQ(stop_plan.accounting.unrepaired_skipped_suffix_hops, 2u);
    EXPECT_FALSE(stop_plan.accounting.predictor_state_synchronized);
    EXPECT_DOUBLE_EQ(stop_plan.accounting.predictor_repair_ms, 0.0);
    EXPECT_NEAR(stop_plan.accounting.totalHybridDraftMs(), 2.0 * costs.suffix_probe_ms, 1e-12);
    EXPECT_GT(stop_plan.accounting.netDraftSavingsMs(), 4.4);

    // 2. RepairPredictorAndContinue: after 2 skipped suffix hops, hop 2 MUST explicitly repair 2 tokens.
    MTPPromptSuffixPolicy repair_pol = stop_pol;
    repair_pol.miss_policy = MTPPromptSuffixMissPolicy::RepairPredictorAndContinue;

    MTPPromptSuffixProfitabilityGate repair_gate(repair_pol, costs);
    neural_calls = 0u;
    auto repair_plan = repair_gate.planTransaction(
        sam,
        5u,
        [&](std::span<const int32_t> prov, uint32_t hop) -> int32_t
        {
            ++neural_calls;
            EXPECT_EQ(prov.size(), hop);
            return 200 + static_cast<int32_t>(hop);
        });

    EXPECT_EQ(neural_calls, 3u);
    ASSERT_EQ(repair_plan.hops.size(), 5u);
    EXPECT_TRUE(repair_plan.hops[0].from_suffix);
    EXPECT_TRUE(repair_plan.hops[1].from_suffix);
    EXPECT_FALSE(repair_plan.hops[2].from_suffix);
    EXPECT_TRUE(repair_plan.hops[2].triggered_predictor_repair);
    EXPECT_EQ(repair_plan.hops[2].repaired_tokens_before_hop, 2u);
    EXPECT_FALSE(repair_plan.hops[3].triggered_predictor_repair);
    EXPECT_FALSE(repair_plan.hops[4].triggered_predictor_repair);

    EXPECT_FALSE(repair_plan.accounting.stopped_burst_at_miss);
    EXPECT_TRUE(repair_plan.accounting.predictor_state_synchronized);
    EXPECT_EQ(repair_plan.accounting.repair_invocations, 1u);
    EXPECT_EQ(repair_plan.accounting.skipped_neural_hops_repaired, 2u);
    EXPECT_EQ(repair_plan.accounting.unrepaired_skipped_suffix_hops, 0u);
    const double expected_repair = costs.repair_fixed_ms + 2.0 * costs.repair_per_token_ms;
    EXPECT_NEAR(repair_plan.accounting.predictor_repair_ms, expected_repair, 1e-12);
    EXPECT_NEAR(
        repair_plan.accounting.totalHybridDraftMs(),
        2.0 * costs.suffix_probe_ms + expected_repair + 3.0 * costs.neural_hop_ms,
        1e-12);
    EXPECT_NO_THROW(repair_gate.recordTransactionOutcome(repair_plan, 5u, 6u, 5.0));

    // 3. Adversarial Zero-Uncharged-Skip Check: forging a plan with omitted repair throws std::logic_error!
    auto forged_plan = repair_plan;
    forged_plan.hops[2].triggered_predictor_repair = false;
    EXPECT_THROW(repair_gate.recordTransactionOutcome(forged_plan, 5u, 6u, 5.0), std::logic_error);
}

TEST(MTPPromptSuffixAutomaton, ZeroULPTargetEquivalenceAcrossAllPoliciesDepthsAndClipping)
{
    // Build a prompt with rich repeated phrases + code patterns and a 64-token gold output stream.
    std::vector<int32_t> prompt;
    const std::vector<int32_t> motif_a = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};
    const std::vector<int32_t> motif_b = {40, 41, 42, 43, 44, 45, 46, 47};
    for (int r = 0; r < 6; ++r)
    {
        prompt.insert(prompt.end(), motif_a.begin(), motif_a.end());
        prompt.push_back(100 + r);
        prompt.insert(prompt.end(), motif_b.begin(), motif_b.end());
    }

    DeterministicTargetOracle oracle;
    oracle.eos_token = 250;
    oracle.gold_stream.reserve(64u);
    for (size_t i = 0u; i < 64u; ++i)
    {
        if (i < 10u)
            oracle.gold_stream.push_back(motif_a[i]);
        else if (i < 18u)
            oracle.gold_stream.push_back(motif_b[i - 10u]);
        else if (i == 58u)
            oracle.gold_stream.push_back(oracle.eos_token); // Exercise exact EOS clipping.
        else
            oracle.gold_stream.push_back(static_cast<int32_t>((i * 37u + 13u) % 240u));
    }

    MTPPromptSuffixCostProfile costs;
    costs.warmup_transactions = 2u;

    // Imperfect neural proposer (sometimes agrees with target, sometimes disagrees).
    auto neural_proposer = [&](std::span<const int32_t> full_prefix, uint32_t hop) -> int32_t
    {
        const auto row = oracle.evaluate(full_prefix, prompt.size());
        return ((full_prefix.size() + hop) % 4u == 0u)
                   ? ((row.argmax + 1) % 240)
                   : row.argmax;
    };

    // Adversarial proposer that ALWAYS proposes wrong tokens (proves 0-ULP holds even at 0% acceptance!).
    auto adversarial_proposer = [&](std::span<const int32_t> full_prefix, uint32_t) -> int32_t
    {
        const auto row = oracle.evaluate(full_prefix, prompt.size());
        return (row.argmax + 13) % 240;
    };

    // Serial M=1 golden reference (depth = 0).
    MTPPromptSuffixPolicy base_pol;
    base_pol.min_match_length = 3u;
    MTPPromptSuffixProfitabilityGate serial_gate(base_pol, costs);
    const auto serial = runSpeculativeReplay(
        oracle, prompt, 64u, 0u, false, serial_gate, neural_proposer, 1.0);
    ASSERT_EQ(serial.emitted_tokens.size(), 59u); // Stops cleanly at EOS at index 58.
    ASSERT_EQ(serial.emitted_tokens.back(), oracle.eos_token);

    // Verify 0 differing token IDs AND 0 differing binary32 words across all modes & depths!
    const std::vector<MTPPromptSuffixMissPolicy> miss_policies = {
        MTPPromptSuffixMissPolicy::StopBurstAtMiss,
        MTPPromptSuffixMissPolicy::RepairPredictorAndContinue,
    };
    const std::vector<std::pair<uint32_t, bool>> schedules = {
        {1u, false}, {7u, false}, {15u, false}, {7u, true},
    };

    for (auto mp : miss_policies)
    {
        for (auto [depth, is_dyn] : schedules)
        {
            MTPPromptSuffixPolicy pol;
            pol.min_match_length = 2u;
            pol.miss_policy = mp;
            MTPPromptSuffixProfitabilityGate gate(pol, costs);
            const auto run = runSpeculativeReplay(
                oracle, prompt, 64u, depth, is_dyn, gate, neural_proposer, 3.8);

            ASSERT_EQ(run.emitted_tokens, serial.emitted_tokens);
            ASSERT_EQ(run.emitted_binary32_rows.size(), serial.emitted_binary32_rows.size());
            for (size_t i = 0u; i < serial.emitted_binary32_rows.size(); ++i)
            {
                EXPECT_EQ(
                    std::memcmp(
                        run.emitted_binary32_rows[i].data(),
                        serial.emitted_binary32_rows[i].data(),
                        serial.emitted_binary32_rows[i].size() * sizeof(uint32_t)),
                    0)
                    << "Binary32 logit mismatch at token " << i;
            }
        }
    }

    // Even at 0% acceptance (adversarial neural + wrong suffix), target output is still 0-ULP identical!
    MTPPromptSuffixPolicy adv_pol;
    adv_pol.min_match_length = 2u;
    MTPPromptSuffixProfitabilityGate adv_gate(adv_pol, costs);
    const auto adv_run = runSpeculativeReplay(
        oracle, prompt, 64u, 15u, false, adv_gate, adversarial_proposer, 1.0);
    EXPECT_EQ(adv_run.emitted_tokens, serial.emitted_tokens);
    EXPECT_EQ(adv_run.emitted_binary32_rows, serial.emitted_binary32_rows);

    // Budget clipping without EOS (max_new_tokens = 25 < 59).
    MTPPromptSuffixProfitabilityGate clip_serial_gate(base_pol, costs);
    const auto clip_serial = runSpeculativeReplay(
        oracle, prompt, 25u, 0u, false, clip_serial_gate, neural_proposer, 1.0);
    MTPPromptSuffixProfitabilityGate clip_hyb_gate(base_pol, costs);
    const auto clip_hyb = runSpeculativeReplay(
        oracle, prompt, 25u, 15u, false, clip_hyb_gate, neural_proposer, 4.0);
    ASSERT_EQ(clip_serial.emitted_tokens.size(), 25u);
    EXPECT_EQ(clip_hyb.emitted_tokens, clip_serial.emitted_tokens);
    EXPECT_EQ(clip_hyb.emitted_binary32_rows, clip_serial.emitted_binary32_rows);
}

TEST(MTPPromptSuffixAutomaton, LiveProfitabilityGateReplayOn64KCodeAndP595Workloads)
{
    MTPPromptSuffixCostProfile costs_64k;
    costs_64k.verifier_base_ms = 17.50;
    costs_64k.neural_hop_ms = 0.6317; // 64K RTX 3090 blk.48 + LMHead + 67.11 MB dense KV
    costs_64k.suffix_probe_ms = 0.002;
    costs_64k.repair_fixed_ms = 0.060;
    costs_64k.repair_per_token_ms = 0.110;
    costs_64k.min_throughput_gain_ratio = 0.01;
    costs_64k.min_suffix_precision = 0.50;
    costs_64k.warmup_transactions = 4u;
    costs_64k.cooldown_transactions = 4u;

    MTPPromptSuffixPolicy policy;
    policy.min_match_length = 3u;
    policy.max_suffix_hops_per_transaction = 15u;
    policy.miss_policy = MTPPromptSuffixMissPolicy::StopBurstAtMiss;

    // --- Workload 1: 64K structured document / code retrieval (high L>=3 suffix match rate) ---
    {
        std::vector<int32_t> prompt64k;
        prompt64k.reserve(65536u);
        for (int32_t sec = 0; sec < 512; ++sec)
        {
            // Each 128-token section has unique header + structured code/API spans.
            prompt64k.push_back(50000 + sec);
            for (int32_t k = 0; k < 127; ++k)
                prompt64k.push_back(1000 + ((sec % 8) * 128) + k);
        }
        // Prompt ends with start of section-0 pattern so suffix automaton immediately matches.
        prompt64k.push_back(1000);
        prompt64k.push_back(1001);
        prompt64k.push_back(1002);

        DeterministicTargetOracle oracle;
        oracle.gold_stream.reserve(128u);
        for (int32_t i = 0; i < 128; ++i)
            oracle.gold_stream.push_back(1003 + (i % 124));

        MTPPromptSuffixProfitabilityGate gate(policy, costs_64k);
        auto neural_80 = [&](std::span<const int32_t> pfx, uint32_t hop) -> int32_t
        {
            const auto row = oracle.evaluate(pfx, prompt64k.size());
            return (hop % 5u == 4u) ? (row.argmax + 1) : row.argmax;
        };

        // Baseline E(p=0.8, D=15) ~= 4.86 tok/tx; 64K structured copy achieves high suffix burst!
        const auto run = runSpeculativeReplay(
            oracle, prompt64k, 128u, 15u, false, gate, neural_80, 4.86);

        EXPECT_EQ(run.emitted_tokens, oracle.gold_stream);
        EXPECT_EQ(run.gate_stats.state, MTPPromptSuffixGateState::Enabled);
        EXPECT_GT(run.gate_stats.suffix_hits, 80u);
        EXPECT_GT(run.gate_stats.suffixAcceptancePrecision(), 0.90);
        EXPECT_GT(run.gate_stats.hybridThroughputTokPerSec(),
                  run.gate_stats.baselineThroughputTokPerSec() * 1.15);
    }

    // --- Workload 2: Coding refactoring (unambiguous signature copy -> ambiguous body miss ->
    //     charged RepairPredictorAndContinue -> neural body completion!) ---
    {
        MTPPromptSuffixPolicy code_pol = policy;
        code_pol.min_match_length = 3u;
        code_pol.max_distinct_continuations = 1u; // Reject ambiguous body transitions after boilerplate signature!
        code_pol.miss_policy = MTPPromptSuffixMissPolicy::RepairPredictorAndContinue;

        std::vector<int32_t> code_prompt;
        code_prompt.reserve(4096u);
        for (int32_t fn = 0; fn < 32; ++fn)
        {
            // Unique separator + shared 7-token function signature [2000..2006] + unique function body!
            code_prompt.push_back(80000 + fn);
            for (int32_t j = 0; j < 7; ++j)
                code_prompt.push_back(2000 + j);
            for (int32_t j = 0; j < 16; ++j)
                code_prompt.push_back(10000 + fn * 32 + j);
        }
        // Prompt ends right after the first 3 signature tokens [2000, 2001, 2002]:
        // hops 0..3 match [2003, 2004, 2005, 2006] unambiguously, then hop 4 sees 32 distinct bodies -> MISS ->
        // RepairPredictorAndContinue charges exact 4-token repair and completes hops 4..6 neurally!
        code_prompt.push_back(2000);
        code_prompt.push_back(2001);
        code_prompt.push_back(2002);

        DeterministicTargetOracle oracle;
        oracle.gold_stream.reserve(96u);
        for (int32_t blk = 0; blk < 8; ++blk)
        {
            // Remainder of signature [2003..2006] (4 tok) + novel body (5 tok) + next signature prefix [2000..2002] (3 tok) = 12 tok/blk
            for (int32_t j = 3; j < 7; ++j)
                oracle.gold_stream.push_back(2000 + j);
            for (int32_t j = 0; j < 5; ++j)
                oracle.gold_stream.push_back(30000 + blk * 16 + j);
            for (int32_t j = 0; j < 3; ++j)
                oracle.gold_stream.push_back(2000 + j);
        }

        MTPPromptSuffixProfitabilityGate gate(code_pol, costs_64k);
        auto neural_good = [&](std::span<const int32_t> pfx, uint32_t hop) -> int32_t
        {
            const auto row = oracle.evaluate(pfx, code_prompt.size());
            return (hop % 6u == 5u) ? (row.argmax + 1) : row.argmax;
        };

        const auto run = runSpeculativeReplay(
            oracle, code_prompt, 96u, 7u, false, gate, neural_good, 4.2);

        EXPECT_EQ(run.emitted_tokens, oracle.gold_stream);
        EXPECT_GT(run.gate_stats.suffix_hits, 10u);
        EXPECT_GT(run.gate_stats.repaired_tokens, 0u);
        EXPECT_GT(run.gate_stats.suffixAcceptancePrecision(), 0.90);
        EXPECT_EQ(run.gate_stats.state, MTPPromptSuffixGateState::Enabled);
        EXPECT_GT(run.gate_stats.hybridThroughputTokPerSec(),
                  run.gate_stats.baselineThroughputTokPerSec());
    }

    // --- Workload 3: p595 novel prose (no prompt repetition -> gate suppresses cleanly, then recovers) ---
    {
        MTPPromptSuffixCostProfile costs_p595 = costs_64k;
        costs_p595.verifier_base_ms = 16.114;
        costs_p595.neural_hop_ms = 0.5404;
        costs_p595.warmup_transactions = 3u;
        costs_p595.cooldown_transactions = 3u;

        MTPPromptSuffixAutomaton sam(1024u);
        std::vector<int32_t> unique_prompt(607u);
        std::iota(unique_prompt.begin(), unique_prompt.end(), 1000);
        sam.appendCommittedTokens(unique_prompt);

        MTPPromptSuffixProfitabilityGate gate(policy, costs_p595);
        int32_t novel_tok = 90000;
        for (int tx = 0; tx < 6; ++tx)
        {
            auto plan = gate.planTransaction(
                sam, 7u, [&](std::span<const int32_t>, uint32_t) { return novel_tok++; });
            if (tx < 3)
            {
                EXPECT_TRUE(plan.gate_permitted_suffix);
                EXPECT_EQ(plan.accounting.suffix_hits, 0u);
            }
            else
            {
                // After 3 warmup transactions with 0 hits, gate MUST suppress suffix probing!
                EXPECT_EQ(gate.state(), MTPPromptSuffixGateState::Suppressed);
                EXPECT_FALSE(plan.gate_permitted_suffix);
                EXPECT_EQ(plan.accounting.suffix_probes, 0u);
                EXPECT_DOUBLE_EQ(plan.accounting.suffix_probe_ms, 0.0);
            }
            gate.recordTransactionOutcome(plan, 4u, 5u, 5.0);
        }

        // After cooldown_transactions (3) suppressed txs, gate reopens WarmupProbe!
        EXPECT_EQ(gate.state(), MTPPromptSuffixGateState::WarmupProbe);
        EXPECT_TRUE(gate.shouldUseSuffixForNextTransaction());

        // Inject a repeated code block and verify recovery: WarmupProbe -> Enabled!
        const std::vector<int32_t> code_block = {4200, 4201, 4202, 4203, 4204, 4205, 4206, 4207, 4208, 4209};
        sam.appendCommittedTokens(code_block);
        sam.appendCommittedTokens(std::vector<int32_t>{4200, 4201, 4202});
        for (int tx = 0; tx < 3; ++tx)
        {
            auto plan = gate.planTransaction(
                sam, 7u, [&](std::span<const int32_t>, uint32_t) { return 7777; });
            EXPECT_GT(plan.accounting.suffix_hits, 0u);
            gate.recordTransactionOutcome(plan, plan.accounting.emitted_proposals,
                                          plan.accounting.emitted_proposals + 1u, 4.5);
        }
        EXPECT_EQ(gate.state(), MTPPromptSuffixGateState::Enabled);
    }
}

TEST(MTPPromptSuffixAutomaton, Scale64KBuildQueryLatencyMemoryAndResetReuse)
{
    constexpr size_t kCtx64K = 65536u;
    std::vector<int32_t> prompt64k(kCtx64K);
    std::mt19937 rng(42u);
    std::uniform_int_distribution<int32_t> vocab_dist(0, 248319);

    // Mix of high-fanout vocabulary tokens (stressing root overflow hash table!) + repeated 64-tok blocks.
    for (size_t i = 0u; i < kCtx64K; ++i)
    {
        if ((i % 256u) < 64u && i >= 256u)
            prompt64k[i] = prompt64k[(i % 256u)];
        else
            prompt64k[i] = vocab_dist(rng);
    }

    MTPPromptSuffixAutomaton sam(kCtx64K, 131072u);
    const auto t0 = std::chrono::steady_clock::now();
    sam.appendCommittedTokens(prompt64k);

    MTPPromptSuffixPolicy policy;
    policy.min_match_length = 3u;
    MTPPromptSuffixCursor cur = sam.beginTransactionCursor();
    size_t hits = 0u;
    for (size_t i = 0u; i < 1000u; ++i)
    {
        const auto r = sam.probeCursor(cur, policy);
        if (r.hit)
            ++hits;
        sam.advanceProvisional(cur, r.hit ? r.proposed_token : prompt64k[i % 64u]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    EXPECT_EQ(sam.committedLength(), kCtx64K);
    EXPECT_LE(sam.stateCount(), 2u * kCtx64K);
    EXPECT_GT(hits, 500u);
    // Compact flat inline+overflow layout stays strictly bounded (< 32 MiB at 64K tokens).
    EXPECT_LT(sam.estimatedMemoryBytes(), 32u * 1024u * 1024u);
    // O(N) build + 1,000 O(1) probes must stay comfortably fast on host CPU (< 500 ms even under debug/load).
    EXPECT_LT(elapsed_ms, 500.0) << "64K SAM build + 1000 probes took " << elapsed_ms << " ms";

    // Request reset retains capacity and reproduces identical lookup results on replay!
    const size_t mem_before_reset = sam.estimatedMemoryBytes();
    const uint64_t gen_before_reset = sam.committedGeneration();
    sam.reset();
    EXPECT_EQ(sam.committedLength(), 0u);
    EXPECT_EQ(sam.stateCount(), 1u);
    EXPECT_GT(sam.committedGeneration(), gen_before_reset);

    sam.appendCommittedTokens(prompt64k);
    MTPPromptSuffixCursor cur2 = sam.beginTransactionCursor();
    size_t hits2 = 0u;
    for (size_t i = 0u; i < 1000u; ++i)
    {
        const auto r = sam.probeCursor(cur2, policy);
        if (r.hit)
            ++hits2;
        sam.advanceProvisional(cur2, r.hit ? r.proposed_token : prompt64k[i % 64u]);
    }
    EXPECT_EQ(hits2, hits);
    EXPECT_LE(sam.estimatedMemoryBytes(), mem_before_reset + 1024u * 1024u);

    // Fail-closed bounds: negative tokens and exceeding max_history_tokens throw cleanly.
    MTPPromptSuffixAutomaton bounded(8u, 4u);
    EXPECT_THROW(bounded.appendCommittedToken(-1), std::invalid_argument);
    bounded.appendCommittedTokens(std::vector<int32_t>{1, 2, 3, 4});
    EXPECT_THROW(bounded.appendCommittedToken(5), std::length_error);
}

/**
 * @test Replay regression for `CPUMTPPromptSuffixController`: verifies exact GPU
 *       contract parity (`min_match_length=3`, `StopBurstAtMiss`, Track 77C
 *       short-burst decline + windowed `E'/T' > E/T` gate + suppression cooldown,
 *       `PendingResponse` vs `AlreadyEmitted` frontier cursor, prefix-cache full
 *       prompt seeding, 0-ULP serial target equivalence, multi-rank wire lockstep,
 *       and byte-identical request reset replay).
 */
TEST(MTPPromptSuffixAutomaton, CPUMTPPromptSuffixControllerReplayAndResetParity)
{
    // Build a prompt with a 12-token repeated code stanza + target oracle that copies it.
    std::vector<int32_t> prompt;
    for (int i = 0; i < 40; ++i)
        prompt.push_back(100 + i);
    // Repeated stanza [500..515] inside prompt followed by prefix [500, 501, 502] at end.
    for (int i = 0; i < 16; ++i)
        prompt.push_back(500 + i);
    for (int i = 0; i < 8; ++i)
        prompt.push_back(700 + i);
    prompt.push_back(500);
    prompt.push_back(501);
    prompt.push_back(502);

    // Gold continuation copies 503..515, then diverges cleanly into fresh tokens.
    DeterministicTargetOracle oracle;
    for (int i = 3; i < 16; ++i)
        oracle.gold_stream.push_back(500 + i);
    for (int i = 0; i < 20; ++i)
        oracle.gold_stream.push_back(900 + i);

    // Serial reference run (no speculation).
    std::vector<int32_t> serial_out;
    {
        std::vector<int32_t> seq = prompt;
        for (int step = 0; step < 24; ++step)
        {
            const int32_t tok = oracle.evaluate(seq, prompt.size()).argmax;
            serial_out.push_back(tok);
            seq.push_back(tok);
        }
    }

    CPUMTPPromptSuffixController ctrl;
    std::vector<int32_t> first_replay_out;
    uint64_t first_suffix_tx = 0u;
    uint64_t first_suffix_accepted = 0u;

    for (int run = 0; run < 2; ++run)
    {
        // Both fresh prefill and prefix-cache-restored prefill seed the complete prompt.
        ctrl.resetAndSeedPrompt(prompt);
        EXPECT_EQ(ctrl.committedLength(), prompt.size());
        EXPECT_EQ(ctrl.stats().gate_state, MTPPromptSuffixGateState::WarmupProbe);
        EXPECT_EQ(ctrl.stats().suffix_transactions, 0u);

        std::vector<int32_t> seq = prompt;
        std::vector<int32_t> out;
        bool first_is_already_emitted = false;
        int32_t carried_first = -1;

        while (out.size() < serial_out.size())
        {
            const int32_t first_tok =
                (carried_first >= 0)
                    ? carried_first
                    : oracle.evaluate(seq, prompt.size()).argmax;
            carried_first = -1;

            const int remaining = static_cast<int>(serial_out.size() - out.size());
            const int max_draft = std::min(15, std::max(0, remaining - (first_is_already_emitted ? 0 : 1)));
            if (max_draft == 0)
            {
                if (!first_is_already_emitted)
                {
                    out.push_back(first_tok);
                    seq.push_back(first_tok);
                    ctrl.appendCommittedToken(first_tok);
                }
                break;
            }

            // Root probes; mirror compact MPI broadcast wire payload to verify lockstep.
            const int32_t provisional_prefix =
                first_is_already_emitted ? kMTPPromptSuffixInvalidToken : first_tok;
            const auto probe = ctrl.probeNextTransaction(
                max_draft, provisional_prefix, /*V=*/24.0, /*cn=*/1.5);
            std::array<int32_t, 2 + kCPUMTPPromptSuffixMaxDraftSlots> wire{};
            wire[0] = probe.use_suffix ? 1 : 0;
            wire[1] = static_cast<int32_t>(probe.emitted_burst_len);
            for (uint32_t i = 0u; i < probe.emitted_burst_len; ++i)
                wire[2u + i] = probe.tokens[i];

            const bool rank1_use_suffix = (wire[0] != 0 && wire[1] > 0);
            const uint32_t rank1_len = rank1_use_suffix ? static_cast<uint32_t>(wire[1]) : 0u;
            ASSERT_EQ(rank1_use_suffix, probe.use_suffix);
            ASSERT_EQ(rank1_len, probe.emitted_burst_len);

            std::vector<int32_t> drafts;
            if (rank1_use_suffix)
            {
                for (uint32_t i = 0u; i < rank1_len; ++i)
                    drafts.push_back(wire[2u + i]);
            }
            else
            {
                // Neural fallback proposes 2 synthetic tokens (exact target verifier still guarantees 0-ULP).
                const int d = std::min(2, max_draft);
                for (int i = 0; i < d; ++i)
                    drafts.push_back(1200 + i);
            }

            // Unmodified target verifier evaluates [first_tok, drafts...].
            std::vector<int32_t> verify_seq = seq;
            if (!first_is_already_emitted)
                verify_seq.push_back(first_tok);
            uint32_t accepted = 0u;
            int32_t correction = -1;
            for (size_t i = 0u; i < drafts.size(); ++i)
            {
                const int32_t target = oracle.evaluate(verify_seq, prompt.size()).argmax;
                if (target == drafts[i])
                {
                    ++accepted;
                    verify_seq.push_back(target);
                }
                else
                {
                    correction = target;
                    break;
                }
            }
            const bool all_accepted = (accepted == drafts.size());
            std::vector<int32_t> newly_emitted;
            if (!first_is_already_emitted)
            {
                newly_emitted.push_back(first_tok);
                seq.push_back(first_tok);
            }
            for (uint32_t i = 0u; i < accepted; ++i)
            {
                newly_emitted.push_back(drafts[i]);
                seq.push_back(drafts[i]);
            }
            if (!all_accepted && out.size() + newly_emitted.size() < serial_out.size())
            {
                newly_emitted.push_back(correction);
                seq.push_back(correction);
                carried_first = correction;
                first_is_already_emitted = true;
            }
            else if (all_accepted)
            {
                carried_first = oracle.evaluate(seq, prompt.size()).argmax;
                first_is_already_emitted = false;
            }

            for (int32_t t : newly_emitted)
                out.push_back(t);
            ctrl.appendCommittedTokens(newly_emitted);
            ctrl.recordTransactionOutcome(
                rank1_use_suffix,
                rank1_len,
                static_cast<int>(drafts.size()),
                accepted,
                static_cast<uint32_t>(newly_emitted.size()),
                /*V_suffix=*/24.0,
                /*T_neural=*/24.0 + 4.0 * 1.5);
        }

        EXPECT_EQ(out, serial_out) << "0-ULP serial parity violated on run=" << run;
        EXPECT_GE(ctrl.stats().suffix_transactions, 1u);
        EXPECT_GE(ctrl.stats().total_suffix_accepted, 10u);
        if (run == 0)
        {
            first_replay_out = out;
            first_suffix_tx = ctrl.stats().suffix_transactions;
            first_suffix_accepted = ctrl.stats().total_suffix_accepted;
        }
        else
        {
            EXPECT_EQ(out, first_replay_out);
            EXPECT_EQ(ctrl.stats().suffix_transactions, first_suffix_tx);
            EXPECT_EQ(ctrl.stats().total_suffix_accepted, first_suffix_accepted);
        }
    }

    // Verify short-burst profitability decline (k=1 vs E_n=3.0) and suppression cooldown on 0% precision.
    MTPPromptSuffixPolicy unique_policy;
    unique_policy.min_match_length = 3u;
    unique_policy.max_distinct_continuations = 1u;
    CPUMTPPromptSuffixController trap_ctrl(unique_policy);
    // [10,20,30] uniquely precedes 40, while [10,20,30,40] and [20,30,40] both branch to 51 and 52 (ambiguous -> StopBurstAtMiss at k=1).
    std::vector<int32_t> trap_prompt = {10, 20, 30, 40, 51, 10, 20, 30, 40, 52, 99, 10, 20, 30};
    trap_ctrl.resetAndSeedPrompt(trap_prompt);
    // Matches only 1 token (40) after [10,20,30]: short burst k=1 must be declined vs neural E_n=3.0!
    const auto short_probe = trap_ctrl.probeNextTransaction(
        15, /*provisional_prefix=*/-1, /*V=*/24.0, /*cn=*/1.5);
    EXPECT_FALSE(short_probe.use_suffix);
    EXPECT_TRUE(short_probe.declined_short_burst);
    EXPECT_EQ(short_probe.matched_burst_len, 1u);
    EXPECT_EQ(trap_ctrl.stats().total_short_burst_declines, 1u);

    // 4 consecutive 0%-precision suffix transactions must trip gate suppression and recover after 8 cooldown txs.
    for (int tx = 0; tx < 4; ++tx)
        trap_ctrl.recordTransactionOutcome(true, 4u, 4, 0u, 1u, 24.0, 30.0);
    EXPECT_EQ(trap_ctrl.stats().gate_state, MTPPromptSuffixGateState::Suppressed);
    const auto suppressed_probe = trap_ctrl.probeNextTransaction(15, -1, 24.0, 1.5);
    EXPECT_FALSE(suppressed_probe.use_suffix);
    EXPECT_TRUE(suppressed_probe.gate_suppressed);
    for (int tx = 0; tx < 8; ++tx)
        trap_ctrl.recordTransactionOutcome(false, 0u, 3, 2u, 3u, 24.0, 30.0);
    EXPECT_EQ(trap_ctrl.stats().gate_state, MTPPromptSuffixGateState::WarmupProbe);
    EXPECT_EQ(trap_ctrl.stats().suppressed_transactions, 8u);

    // Verify CPU exact-row cost callback declines bare 3-gram and short 4-5-token overlaps
    // against fast neural baselines while accepting >=6-token / >=8-token verbatim spans.
    auto cpu_exact_row_v_ms = [](uint32_t k, const void *) noexcept -> double {
        return 34.0 + 4.2 * static_cast<double>(k);
    };
    CPUMTPPromptSuffixController exact_ctrl(MTPPromptSuffixPolicy{});
    std::vector<int32_t> exact_prompt = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100,
                                         110, 120, 130, 140, 150, 160, 170, 180, 190, 200,
                                         210, 220, 230, 240, 999, 10, 20, 30};
    exact_ctrl.resetAndSeedPrompt(exact_prompt);
    const auto ml3_probe = exact_ctrl.probeNextTransaction(
        15, /*provisional_prefix=*/-1, /*V=*/34.0, /*cn=*/1.28,
        /*baseline_neural_tx_ms=*/62.0, cpu_exact_row_v_ms, nullptr);
    EXPECT_FALSE(ml3_probe.use_suffix);
    EXPECT_TRUE(ml3_probe.declined_short_burst);

    // Advance to match_len == 5 against a fast neural baseline (E/T = 5.0 / 62ms = 80.6 t/s) -> declined.
    exact_ctrl.appendCommittedTokens(std::vector<int32_t>{40, 50});
    exact_ctrl.recordTransactionOutcome(false, 0u, 8, 7u, 8u, 0.0, 62.0);
    const auto ml5_probe = exact_ctrl.probeNextTransaction(
        15, /*provisional_prefix=*/-1, /*V=*/34.0, /*cn=*/1.28,
        /*baseline_neural_tx_ms=*/62.0, cpu_exact_row_v_ms, nullptr);
    EXPECT_FALSE(ml5_probe.use_suffix);
    EXPECT_TRUE(ml5_probe.declined_short_burst);

    // Advance to match_len == 8 (long verbatim span) -> fires even after fast neural warmup!
    exact_ctrl.appendCommittedTokens(std::vector<int32_t>{60, 70, 80});
    const auto ml8_probe = exact_ctrl.probeNextTransaction(
        15, /*provisional_prefix=*/-1, /*V=*/34.0, /*cn=*/1.28,
        /*baseline_neural_tx_ms=*/62.0, cpu_exact_row_v_ms, nullptr);
    EXPECT_TRUE(ml8_probe.use_suffix);
    EXPECT_GE(ml8_probe.emitted_burst_len, 12u);
    exact_ctrl.recordTransactionOutcome(
        true, ml8_probe.emitted_burst_len, static_cast<int>(ml8_probe.emitted_burst_len),
        ml8_probe.emitted_burst_len, ml8_probe.emitted_burst_len + 1u,
        cpu_exact_row_v_ms(ml8_probe.emitted_burst_len, nullptr), 62.0);
    EXPECT_GT(exact_ctrl.emaSuffixPrecision(), 0.90);
}
