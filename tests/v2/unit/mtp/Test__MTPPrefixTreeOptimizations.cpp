/**
 * @file Test__MTPPrefixTreeOptimizations.cpp
 * @brief Device-free contract, selector, plateau, GDN-epoch, expert-panel, TV-certificate,
 *        subtree-pruning DP, and winning-path regressions for `docs/qfn_mtp_tree_optimizations.md`.
 *
 * Exhaustively verifies every formal claim from `dbsanfte/ml-research`:
 *   1. All 676 binary prefix trees at horizon 3 (Top-B optimality & boundary certificate m(v) <= m(l)).
 *   2. Golden-ratio two-node crossover p* = (sqrt(5)-1)/2 and multi-budget chain threshold p^B >= 1-p.
 *   3. Tile-quantized plateau slack (r = 2, 4, 8), {2, 4, 8, 16} buckets, and multi-node bundle jumps.
 *   4. GDN leaf-store elimination (I = B - L), eager-copy law (C = L - 1), and phase-aware epoch
 *      flush reversal between earlyForkM8 and neckThenFanoutM8 at phi in {0, 6, 7} (t > 27f).
 *   5. 10-of-512 MoE expert union U, exact panel volume D = sum ceil(n_e/r_e) W_e, and full-tile spill.
 *   6. Rényi-2 purity ceiling and TV + hardware-ratio rate certificate (3/40, delta_1+delta_2 < 3/44).
 *   7. Exact subtree pruning DP matching MTPSurvivalScoreInterval on chains and separating
 *      asymmetric tree endpoints T={a,b,aa,bb} -> T'={a,aa}.
 *   8. Winning-path tree walker across root/internal/leaf rejection, full acceptance, EOS, and clipping.
 */
#include "execution/mtp/MTPPrefixTreeContract.h"
#include "execution/mtp/MTPPrefixTreeSelector.h"
#include "execution/mtp/MTPSurvivalScoreInterval.h"
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <vector>

namespace
{
    using namespace llaminar2;

    /** @brief Build full depth-3 binary offered trie (14 nodes) for i.i.d. P(a)=p, P(b)=1-p. */
    std::vector<MTPPrefixCandidateNode> buildBinaryDepth3Trie(double p)
    {
        std::vector<MTPPrefixCandidateNode> nodes;
        nodes.reserve(14);
        const double q = 1.0 - p;
        // Level 1: indices 0 (a), 1 (b)
        nodes.push_back({-1, 10, 1, p});
        nodes.push_back({-1, 20, 1, q});
        // Level 2: indices 2..5 (aa, ab, ba, bb)
        for (int i = 0; i < 2; ++i)
        {
            nodes.push_back({i, 10, 2, nodes[static_cast<size_t>(i)].mass * p});
            nodes.push_back({i, 20, 2, nodes[static_cast<size_t>(i)].mass * q});
        }
        // Level 3: indices 6..13
        for (int i = 2; i < 6; ++i)
        {
            nodes.push_back({i, 10, 3, nodes[static_cast<size_t>(i)].mass * p});
            nodes.push_back({i, 20, 3, nodes[static_cast<size_t>(i)].mass * q});
        }
        return nodes;
    }

    /** @brief Enumerate all prefix-closed subsets of the 14-node binary depth-3 trie (676 trees). */
    std::vector<uint16_t> enumerateAllDepth3BinaryTrees()
    {
        const int parent[14] = {-1, -1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5};
        std::vector<uint16_t> trees;
        for (uint16_t mask = 0u; mask < (1u << 14u); ++mask)
        {
            bool closed = true;
            for (int i = 0; i < 14; ++i)
            {
                if (((mask >> i) & 1u) != 0u && parent[i] >= 0)
                {
                    if (((mask >> parent[i]) & 1u) == 0u)
                    {
                        closed = false;
                        break;
                    }
                }
            }
            if (closed)
                trees.push_back(mask);
        }
        return trees;
    }
} // namespace

TEST(MTPPrefixTreeOptimizations, ContractRejectsMalformedTopologiesAndUnifiesChains)
{
    // Fail-closed validation on invalid sizes, bad root, cycles, and non-topological parents.
    EXPECT_FALSE(MTPPrefixTreeTopology::build(nullptr, 0u).valid);
    EXPECT_FALSE(MTPPrefixTreeTopology::build(nullptr, 17u).valid);
    EXPECT_FALSE(MTPPrefixTreeTopology::build(nullptr, 2u).valid);
    const int8_t bad_root[2] = {0, 0};
    EXPECT_FALSE(MTPPrefixTreeTopology::build(bad_root, 2u).valid);
    const int8_t forward_parent[3] = {-1, 2, 0};
    EXPECT_FALSE(MTPPrefixTreeTopology::build(forward_parent, 3u).valid);
    const int8_t self_cycle[2] = {-1, 1};
    EXPECT_FALSE(MTPPrefixTreeTopology::build(self_cycle, 2u).valid);
    EXPECT_FALSE(MTPPrefixTreeTopology::chain(16u).valid);

    // Unified chain degenerates identically across all depths d = 0..15.
    for (uint8_t d = 0u; d <= 15u; ++d)
    {
        const auto c = MTPPrefixTreeTopology::chain(d);
        ASSERT_TRUE(c.valid);
        EXPECT_TRUE(c.isChain());
        EXPECT_EQ(c.row_count, d + 1u);
        EXPECT_EQ(c.draft_count, d);
        EXPECT_EQ(c.max_depth, d);
        EXPECT_EQ(c.draftRounds(), d);
        EXPECT_EQ(c.leaf_count, d == 0u ? 0u : 1u);
        EXPECT_EQ(c.internal_count, d == 0u ? 0u : static_cast<uint8_t>(d - 1u));
        EXPECT_EQ(c.gdnSpeculativeDenseStores(), d == 0u ? 0u : static_cast<uint8_t>(d - 1u));
        EXPECT_EQ(c.gdnEagerCopies(), 0u);
        for (uint8_t r = 0u; r <= d; ++r)
        {
            EXPECT_EQ(c.logical_depth[r], r);
            EXPECT_EQ(c.isLeaf(r), (d > 0u && r == d));
            for (uint8_t kv = 0u; kv <= d; ++kv)
                EXPECT_EQ(c.attendsTo(r, kv), kv <= r);
        }
    }

    // Standard plateau templates match Section 3 & Section 6 exact counts.
    const auto bin8 = MTPPrefixTreeTopology::completeBinaryM8();
    ASSERT_TRUE(bin8.valid);
    EXPECT_FALSE(bin8.isChain());
    EXPECT_EQ(bin8.row_count, 8u);
    EXPECT_EQ(bin8.draft_count, 7u);
    EXPECT_EQ(bin8.max_depth, 3u);
    EXPECT_EQ(bin8.draftRounds(), 3u);
    EXPECT_EQ(bin8.leaf_count, 4u);
    EXPECT_EQ(bin8.internal_count, 3u);
    EXPECT_EQ(bin8.gdnSpeculativeDenseStores(), 3u);
    EXPECT_EQ(bin8.gdnEagerCopies(), 3u);
    EXPECT_EQ(bin8.panelSlack(4u), 0u);
    EXPECT_EQ(bin8.panelSlack(8u), 0u);
    EXPECT_EQ(bin8.boundedBucket(), 8u);
    // Sibling rows 3 and 4 share parent 1 and do NOT attend to each other.
    EXPECT_TRUE(bin8.attendsTo(3u, 0u));
    EXPECT_TRUE(bin8.attendsTo(3u, 1u));
    EXPECT_TRUE(bin8.attendsTo(3u, 3u));
    EXPECT_FALSE(bin8.attendsTo(3u, 2u));
    EXPECT_FALSE(bin8.attendsTo(3u, 4u));
    EXPECT_EQ(bin8.ancestorAtDistance(7u, 0u), 7);
    EXPECT_EQ(bin8.ancestorAtDistance(7u, 1u), 3);
    EXPECT_EQ(bin8.ancestorAtDistance(7u, 2u), 1);
    EXPECT_EQ(bin8.ancestorAtDistance(7u, 3u), 0);
    EXPECT_EQ(bin8.ancestorAtDistance(7u, 4u), -1);

    const auto bin16 = MTPPrefixTreeTopology::completeBinaryM16();
    ASSERT_TRUE(bin16.valid);
    EXPECT_EQ(bin16.row_count, 16u);
    EXPECT_EQ(bin16.draft_count, 15u);
    EXPECT_EQ(bin16.max_depth, 4u);
    EXPECT_EQ(bin16.leaf_count, 8u);
    EXPECT_EQ(bin16.internal_count, 7u);
    EXPECT_EQ(bin16.gdnSpeculativeDenseStores(), 7u);
    EXPECT_EQ(bin16.panelSlack(4u), 0u);
    EXPECT_EQ(bin16.panelSlack(8u), 0u);
    EXPECT_EQ(bin16.boundedBucket(), 16u);
}

TEST(MTPPrefixTreeOptimizations, Section1TopBMatchesExhaustive676TreesAndGoldenRatioCrossover)
{
    const auto all_trees = enumerateAllDepth3BinaryTrees();
    ASSERT_EQ(all_trees.size(), 676u); // Exact Section 6 verification count!

    for (double p : {0.5, 0.6, 0.7, 0.85})
    {
        const auto trie = buildBinaryDepth3Trie(p);
        for (uint8_t B = 0u; B <= 14u; ++B)
        {
            const auto sel = selectTopBPrefixTree(trie.data(), trie.size(), B);
            ASSERT_TRUE(sel.valid);
            EXPECT_TRUE(sel.boundary_certified_optimal);
            EXPECT_EQ(sel.topology.draft_count, B);

            // Brute-force max over all 676 closed trees of exact size B.
            double best_gain = -1.0;
            for (uint16_t mask : all_trees)
            {
                if (__builtin_popcount(mask) != B)
                    continue;
                double g = 0.0;
                for (size_t i = 0; i < trie.size(); ++i)
                {
                    if ((mask >> i) & 1u)
                        g += trie[i].mass;
                }
                if (g > best_gain)
                    best_gain = g;
            }
            EXPECT_NEAR(sel.expected_accepted_drafts, best_gain, 1e-12);
        }
    }

    // Exact two-node golden ratio crossover p* = (sqrt(5) - 1) / 2.
    const double p_star = (std::sqrt(5.0) - 1.0) * 0.5;
    {
        const auto below = buildBinaryDepth3Trie(p_star - 0.01);
        const auto sel_fork = selectTopBPrefixTree(below.data(), below.size(), 2u);
        ASSERT_TRUE(sel_fork.valid);
        EXPECT_FALSE(sel_fork.topology.isChain()); // Fork {a, b} wins below p*.
        EXPECT_EQ(sel_fork.topology.max_depth, 1u);
        EXPECT_NEAR(sel_fork.expected_accepted_drafts, 1.0, 1e-12);
    }
    {
        const auto above = buildBinaryDepth3Trie(p_star + 0.01);
        const auto sel_chain = selectTopBPrefixTree(above.data(), above.size(), 2u);
        ASSERT_TRUE(sel_chain.valid);
        EXPECT_TRUE(sel_chain.topology.isChain()); // Chain {a, aa} wins above p*.
        EXPECT_EQ(sel_chain.topology.max_depth, 2u);
    }
}

TEST(MTPPrefixTreeOptimizations, Section2TilePlateauSlackAndBundleStepJump)
{
    // M = 6 (B = 5): r=2,4,8 give slack 0, 2, 2 respectively.
    const auto c5 = MTPPrefixTreeTopology::chain(5u);
    EXPECT_EQ(c5.panelSlack(2u), 0u);
    EXPECT_EQ(c5.panelSlack(4u), 2u);
    EXPECT_EQ(c5.panelSlack(8u), 2u);
    EXPECT_EQ(c5.boundedBucket(), 8u);

    // M = 5 (B = 4) and M = 9 (B = 8) slacks.
    const auto c4 = MTPPrefixTreeTopology::chain(4u);
    EXPECT_EQ(c4.boundedBucket(), 8u);
    EXPECT_EQ(c4.panelSlack(4u), 3u);
    const auto c8 = MTPPrefixTreeTopology::chain(8u);
    EXPECT_EQ(c8.boundedBucket(), 16u);
    EXPECT_EQ(c8.panelSlack(4u), 3u);

    // Section 2 bundle example: R=2, tau=10, step price +2, four masses 1/8.
    // First row fails (10/8 < 4), full 4-row bundle succeeds (10/2 > 4).
    EXPECT_FALSE(strictlyImprovesRate(2.0, 10.0, 0.125, 2.0));
    EXPECT_TRUE(strictlyImprovesRate(2.0, 10.0, 0.5, 2.0));

    // Exact budget sweep catches the multi-row plateau jump from B=1 -> B=5!
    const double masses[5] = {1.0, 0.125, 0.125, 0.125, 0.125};
    const double prices[6] = {10.0, 10.0, 12.0, 12.0, 12.0, 12.0};
    const auto choice = selectOptimalBudgetForPlateauPrices(masses, 5u, prices, 5u);
    ASSERT_TRUE(choice.valid);
    EXPECT_EQ(choice.best_budget, 5u);
    EXPECT_NEAR(choice.best_reward, 2.5, 1e-12);
    EXPECT_NEAR(choice.best_rate, 2.5 / 12.0, 1e-12);
}

TEST(MTPPrefixTreeOptimizations, Section3GDNLeafEliminationEagerCopyAndPhaseAwareFlushReversal)
{
    const auto early = MTPPrefixTreeTopology::earlyForkM8();
    const auto neck = MTPPrefixTreeTopology::neckThenFanoutM8();
    ASSERT_TRUE(early.valid);
    ASSERT_TRUE(neck.valid);

    // Identical B=7, H=3, L=5, I=2, C=4!
    EXPECT_EQ(early.draft_count, 7u);
    EXPECT_EQ(neck.draft_count, 7u);
    EXPECT_EQ(early.max_depth, 3u);
    EXPECT_EQ(neck.max_depth, 3u);
    EXPECT_EQ(early.leaf_count, 5u);
    EXPECT_EQ(neck.leaf_count, 5u);
    EXPECT_EQ(early.gdnSpeculativeDenseStores(), 2u);
    EXPECT_EQ(neck.gdnSpeculativeDenseStores(), 2u);
    EXPECT_EQ(early.gdnEagerCopies(), 4u);
    EXPECT_EQ(neck.gdnEagerCopies(), 4u);

    // Exact Section 3 phase-aware flush table for P = 8:
    // phi=0: (0, 0) | phi=6: early=1, neck=3 (neck wins iff t > 27f) | phi=7: early=3, neck=1 (neck always wins).
    EXPECT_EQ(early.gdnEpochFlushes(0u, 8u), 0u);
    EXPECT_EQ(neck.gdnEpochFlushes(0u, 8u), 0u);
    EXPECT_EQ(early.gdnEpochFlushes(6u, 8u), 1u);
    EXPECT_EQ(neck.gdnEpochFlushes(6u, 8u), 3u);
    EXPECT_EQ(early.gdnEpochFlushes(7u, 8u), 3u);
    EXPECT_EQ(neck.gdnEpochFlushes(7u, 8u), 1u);

    // Verify exact t = 27f tie at phi = 6 (rewards 14/5 vs 3 = 15/5, delta_reward = 1/5, delta_time = 2f):
    EXPECT_FALSE(strictlyImprovesRateExact(14u, 5u, 1u, 5u, 28u, 2u)); // Exact tie at t=27f (tau_early=28f).
    EXPECT_TRUE(strictlyImprovesRateExact(14u, 5u, 1u, 5u, 29u, 2u));  // Neck strictly wins at t=28f > 27f.
    EXPECT_FALSE(strictlyImprovesRate(14.0 / 5.0, 26.9 + 1.0, 3.0 - 14.0 / 5.0, 2.0));
    EXPECT_TRUE(strictlyImprovesRate(14.0 / 5.0, 27.1 + 1.0, 3.0 - 14.0 / 5.0, 2.0));
}

TEST(MTPPrefixTreeOptimizations, Section4ExpertUnionPanelPackingAndFullTileSpill)
{
    const uint16_t base[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const uint16_t overlap_cand[10] = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    const uint16_t disjoint_cand[10] = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19};

    const auto m1 = evaluateMoEExpertPanelCost(base, 1u, 10u, 512u, 4u, 1.0, overlap_cand);
    EXPECT_EQ(m1.expert_union_count, 10u);
    EXPECT_EQ(m1.total_panel_visits, 10u);
    EXPECT_EQ(m1.marginal_new_experts, 2u);
    EXPECT_EQ(m1.marginal_new_panels, 2u); // Only experts 10, 11 open new panels (2..9 fit in r=4!).

    const auto m2 = evaluateMoEExpertPanelCost(base, 1u, 10u, 512u, 4u, 1.0, disjoint_cand);
    EXPECT_EQ(m2.marginal_new_experts, 10u);
    EXPECT_EQ(m2.marginal_new_panels, 10u);

    // Section 4 rate test: R=2, tau=10, g=1/5, tau_fixed=1/4, c_exp=1/8 -> accepts ΔU=2, rejects ΔU=10.
    EXPECT_TRUE(strictlyImprovesRate(2.0, 10.0, 0.2, 0.25 + 0.125 * m1.marginal_new_experts));
    EXPECT_FALSE(strictlyImprovesRate(2.0, 10.0, 0.2, 0.25 + 0.125 * m2.marginal_new_experts));

    // Full-tile spill: 4 identical rows fill r=4 completely; a 5th identical row adds ΔU=0 but 10 new panels!
    uint16_t four_rows[40];
    for (int r = 0; r < 4; ++r)
        for (int s = 0; s < 10; ++s)
            four_rows[r * 10 + s] = base[s];
    const auto m_spill = evaluateMoEExpertPanelCost(four_rows, 4u, 10u, 512u, 4u, 1.0, base);
    EXPECT_EQ(m_spill.expert_union_count, 10u);
    EXPECT_EQ(m_spill.total_panel_visits, 10u);
    EXPECT_EQ(m_spill.marginal_new_experts, 0u);
    EXPECT_EQ(m_spill.marginal_new_panels, 10u);
}

TEST(MTPPrefixTreeOptimizations, Section5ARenyi2CeilingAndTVRateCertificate)
{
    // Fair binary law: C_j = 2^{-j}. On completeBinaryM8 (|T1|=2, |T2|=4, |T3|=1):
    // sqrt(2*0.5) + sqrt(4*0.25) + sqrt(1*0.125) = 1 + 1 + 0.35355 >= 17/8 (= 2.125).
    const auto bin8 = MTPPrefixTreeTopology::completeBinaryM8();
    const double C[3] = {0.5, 0.25, 0.125};
    EXPECT_NEAR(renyi2WidthCeiling(bin8, C), 2.0 + std::sqrt(0.125), 1e-12);
    EXPECT_GE(renyi2WidthCeiling(bin8, C), 17.0 / 8.0);

    // Section 5A exact fork-vs-chain certificate at rho = 11/10:
    // G_Q(S)=1, G_Q(T)=3/4, D_Q = 2 - (11/10)*(7/4) = 3/40, osc = {11/10, 11/10}.
    // Wins strictly iff delta_1 + delta_2 < 3/44.
    const double osc[2] = {1.1, 1.1};
    const double d_pass[2] = {0.03, 0.03}; // sum = 0.06 < 3/44 (~0.06818)
    const auto c_pass = evaluateDraftErrorRateCertificate(1.0, 0.75, 1.1, osc, d_pass, 2u);
    EXPECT_NEAR(c_pass.draft_margin_DQ, 3.0 / 40.0, 1e-12);
    EXPECT_TRUE(c_pass.certified_strict_win);

    const double d_fail[2] = {0.04, 0.03}; // sum = 0.07 > 3/44
    const auto c_fail = evaluateDraftErrorRateCertificate(1.0, 0.75, 1.1, osc, d_fail, 2u);
    EXPECT_FALSE(c_fail.certified_strict_win);
}

TEST(MTPPrefixTreeOptimizations, Section5BSubtreePruningDPReducesToChainIntervalAndSeparatesTrees)
{
    // 1. Reduce identically to MTPSurvivalScoreInterval on recorded TRAIN Python window:
    //    d=5, R=4, A=8, Z=0, F=1 -> k=1 gives [4,4] accepted (V=[8,8]), k=4 gives [7,7] (V=[11,11]).
    for (uint8_t k : {uint8_t{1}, uint8_t{2}, uint8_t{3}, uint8_t{4}})
    {
        MTPSubtreeEndpointPair pairs[6];
        for (uint8_t h = 0u; h <= 5u; ++h)
            pairs[h] = {h, h < k ? h : k};
        const auto dp = evaluateSubtreePruningCompressedDP(4u, 8u, 0u, 1u, 5u, pairs, 6u);
        ASSERT_TRUE(dp.feasible);
        const MTPPrefixWindowEvidence ev{
            MTPPrefixEvidenceScope::NonStoppedUnclippedVerifiedState, 5u, 4u, 8u, 0u, 1u};
        const auto ref = evaluateMTPPrefixSurvivalScore(ev, k, 54652u, 33853u);
        ASSERT_TRUE(ref.valid());
        EXPECT_EQ(4u + dp.min_pruned_accepted, ref.progress.lower);
        EXPECT_EQ(4u + dp.max_pruned_accepted, ref.progress.upper);
    }

    // 2. Asymmetric tree example from Section 5B: T={a,b,aa,bb}, T'={a,aa}.
    //    Endpoints: root(0->0), a(1->1), b(1->0), aa(2->2), bb(2->0).
    //    With (R=1, A=2, Z=0, F=1), pruned length must span [0, 2]!
    const MTPSubtreeEndpointPair asym[5] = {{0, 0}, {1, 1}, {1, 0}, {2, 2}, {2, 0}};
    const auto dp_asym = evaluateSubtreePruningCompressedDP(1u, 2u, 0u, 1u, 2u, asym, 5u);
    ASSERT_TRUE(dp_asym.feasible);
    EXPECT_EQ(dp_asym.min_pruned_accepted, 0u);
    EXPECT_EQ(dp_asym.max_pruned_accepted, 2u);

    // 3. Exact per-node hit count identity: A' = A - sum_{u in T \ T'} b_u.
    const uint64_t hits[5] = {0u, 10u, 4u, 7u, 3u}; // total A = 24
    // Keep only {1, 3} -> bitmask (1<<1)|(1<<3) = 0b1010 -> dropped b_2 + b_4 = 7 -> A' = 17.
    EXPECT_EQ(evaluateSubtreePruningExactHits(24u, hits, static_cast<uint16_t>((1u << 1u) | (1u << 3u)), 4u), 17u);
}

TEST(MTPPrefixTreeOptimizations, WinningPathWalkerMatchesSerialAcrossAllBoundaries)
{
    // Complete binary M=8: 0->(1,2), 1->(3,4), 2->(5,6), 3->(7)
    const auto bin8 = MTPPrefixTreeTopology::completeBinaryM8();
    const int32_t drafts[8] = {0, 100, 200, 101, 102, 201, 202, 103};

    // Case 1: Rejection at root (target at row 0 is 999, matches neither 100 nor 200).
    {
        const int32_t targets[8] = {999, 101, 201, 103, 500, 600, 700, 800};
        const auto out = walkWinningTreePath(bin8, drafts, targets, 2, 0u);
        ASSERT_TRUE(out.valid);
        EXPECT_EQ(out.winning_path_len, 1u);
        EXPECT_EQ(out.winning_rows[0], 0u);
        EXPECT_EQ(out.terminal_row, 0u);
        EXPECT_EQ(out.accepted_drafts, 0u);
        EXPECT_EQ(out.emitted_count, 1u);
        EXPECT_EQ(out.emitted_tokens[0], 999);
        EXPECT_FALSE(out.terminal_is_leaf);
    }

    // Case 2: Internal acceptance along right branch 0 -> 2 -> 6 (leaf 6!) + bonus token 700.
    {
        const int32_t targets[8] = {200, 101, 202, 103, 500, 600, 700, 800};
        const auto out = walkWinningTreePath(bin8, drafts, targets, 2, 0u);
        ASSERT_TRUE(out.valid);
        EXPECT_EQ(out.winning_path_len, 3u);
        EXPECT_EQ(out.winning_rows[0], 0u);
        EXPECT_EQ(out.winning_rows[1], 2u);
        EXPECT_EQ(out.winning_rows[2], 6u);
        EXPECT_EQ(out.terminal_row, 6u);
        EXPECT_EQ(out.accepted_drafts, 2u);
        EXPECT_EQ(out.emitted_count, 3u);
        EXPECT_EQ(out.emitted_tokens[0], 200);
        EXPECT_EQ(out.emitted_tokens[1], 202);
        EXPECT_EQ(out.emitted_tokens[2], 700);
        EXPECT_TRUE(out.terminal_is_leaf); // Signals leaf GDN materialization on commit!
    }

    // Case 3: Full depth-3 path 0 -> 1 -> 3 -> 7 + bonus 800.
    {
        const int32_t targets[8] = {100, 101, 202, 103, 500, 600, 700, 800};
        const auto out = walkWinningTreePath(bin8, drafts, targets, 2, 0u);
        ASSERT_TRUE(out.valid);
        EXPECT_EQ(out.winning_path_len, 4u);
        EXPECT_EQ(out.accepted_drafts, 3u);
        EXPECT_EQ(out.terminal_row, 7u);
        EXPECT_EQ(out.emitted_count, 4u);
        EXPECT_EQ(out.emitted_tokens[3], 800);
        EXPECT_TRUE(out.terminal_is_leaf);
    }

    // Case 4: EOS stop mid-tree at row 1 (emits 100 then EOS=2, stops immediately without advancing to 3).
    {
        const int32_t targets[8] = {100, 2, 202, 103, 500, 600, 700, 800};
        const auto out = walkWinningTreePath(bin8, drafts, targets, 2, 0u);
        ASSERT_TRUE(out.valid);
        EXPECT_TRUE(out.stopped_on_eos);
        EXPECT_EQ(out.winning_path_len, 2u);
        EXPECT_EQ(out.terminal_row, 1u);
        EXPECT_EQ(out.emitted_count, 2u);
        EXPECT_EQ(out.emitted_tokens[0], 100);
        EXPECT_EQ(out.emitted_tokens[1], 2);
        EXPECT_FALSE(out.terminal_is_leaf);
    }

    // Case 5: Response budget clip at 2 tokens along deep path 0 -> 1 -> 3 -> 7.
    {
        const int32_t targets[8] = {100, 101, 202, 103, 500, 600, 700, 800};
        const auto out = walkWinningTreePath(bin8, drafts, targets, 2, 2u);
        ASSERT_TRUE(out.valid);
        EXPECT_TRUE(out.clipped_by_budget);
        EXPECT_EQ(out.emitted_count, 2u);
        EXPECT_EQ(out.emitted_tokens[0], 100);
        EXPECT_EQ(out.emitted_tokens[1], 101);
        EXPECT_EQ(out.winning_path_len, 2u);
        EXPECT_EQ(out.terminal_row, 1u);
    }
}
