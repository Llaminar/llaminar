/**
 * @file MTPPrefixTreeSelector.h
 * @brief Exact Top-B tree selection, plateau-packing rate selector, expert-panel
 *        pricing, TV rate certificate, and counterfactual subtree pruning DP.
 *
 * Implements Sections 1, 2, 4, 5A, and 5B of `docs/qfn_mtp_tree_optimizations.md`
 * (dbsanfte/ml-research) in allocation-free host/device helpers suitable for both
 * online controller decisions and offline/unit verification.
 */
#pragma once

#include "MTPPrefixTreeContract.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_MTP_TSEL_HD __host__ __device__ __forceinline__
#else
#define LLAMINAR_MTP_TSEL_HD inline
#endif

namespace llaminar2
{
    /** @brief Offered prefix candidate node from a draft trie (excluding root). */
    struct MTPPrefixCandidateNode
    {
        int32_t parent_index = -1;  ///< -1 for root's direct child, else index in offered array (< self).
        int32_t token_id = 0;       ///< Token ID on incoming edge (used for deterministic tie-breaking).
        uint8_t depth = 1;          ///< Depth j >= 1 from root.
        double mass = 0.0;          ///< Cumulative prefix probability m(u) = P(X_{1:|u|} = u).
    };

    /** @brief Result of Section 1 Top-B mass-optimal prefix-tree selection. */
    struct MTPTopBSelectionResult
    {
        bool valid = false;
        MTPPrefixTreeTopology topology{};
        int32_t selected_offered_index[kMTPMaxTreeRows]{}; ///< Maps tree row r (1..B) -> offered index.
        int32_t selected_token_ids[kMTPMaxTreeRows]{};     ///< Draft token ID per row (row 0 = 0).
        double expected_accepted_drafts = 0.0;             ///< G_P(T) = sum_{u in T} m(u).
        double expected_verified_progress = 1.0;           ///< R_T = 1 + G_P(T).
        double lightest_retained_leaf_mass = 0.0;          ///< m(l) for boundary optimality certificate.
        double heaviest_frontier_mass = 0.0;               ///< m(v) for unretained legal frontier node.
        bool has_unretained_frontier = false;
        bool boundary_certified_optimal = false;           ///< True iff !has_frontier || m(v) <= m(l).
    };

    /**
     * @brief Section 1: Exact Top-B mass-optimal prefix-tree selection + boundary certificate.
     *
     * Sorts offered nodes by decreasing mass, increasing depth, then increasing token_id.
     * Because along every valid prefix-closed trie edge `m(ua) <= m(u)` and depth strictly increases,
     * every prefix of this ordering is prefix-closed and dominates every other B-node set
     * coordinate by coordinate.
     *
     * @param offered Prefix-closed offered trie nodes (parents strictly before children, m(child) <= m(parent)).
     * @param offered_count Number of offered candidate nodes.
     * @param budget Maximum speculative draft nodes B in [0, 15].
     */
    inline MTPTopBSelectionResult selectTopBPrefixTree(
        const MTPPrefixCandidateNode *offered,
        size_t offered_count,
        uint8_t budget) noexcept
    {
        MTPTopBSelectionResult res{};
        if (budget > kMTPMaxTreeDrafts)
            return res;
        if (offered_count > 0u && !offered)
            return res;

        // Validate offered trie prefix closure and monotonicity m(ua) <= m(u).
        for (size_t i = 0; i < offered_count; ++i)
        {
            const auto &n = offered[i];
            if (n.depth == 0u || n.depth > kMTPMaxTreeDrafts || !std::isfinite(n.mass) || n.mass < 0.0)
                return res;
            if (n.parent_index == -1)
            {
                if (n.depth != 1u)
                    return res;
            }
            else
            {
                if (n.parent_index < 0 || static_cast<size_t>(n.parent_index) >= i)
                    return res;
                const auto &p = offered[static_cast<size_t>(n.parent_index)];
                if (n.depth != static_cast<uint8_t>(p.depth + 1u))
                    return res;
                if (n.mass > p.mass + 1e-15)
                    return res; // Monotonicity violation.
            }
        }

        const size_t k = std::min<size_t>(budget, offered_count);
        std::vector<size_t> order(offered_count);
        for (size_t i = 0; i < offered_count; ++i)
            order[i] = i;

        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            const auto &na = offered[a];
            const auto &nb = offered[b];
            if (na.mass != nb.mass)
                return na.mass > nb.mass;
            if (na.depth != nb.depth)
                return na.depth < nb.depth;
            if (na.token_id != nb.token_id)
                return na.token_id < nb.token_id;
            return a < b;
        });

        std::vector<int8_t> offered_to_row(offered_count, -1);
        // Sort selected subset in topological order (ascending depth, then offered index).
        std::vector<size_t> selected(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(k));
        std::sort(selected.begin(), selected.end(), [&](size_t a, size_t b) {
            if (offered[a].depth != offered[b].depth)
                return offered[a].depth < offered[b].depth;
            return a < b;
        });

        int8_t parents[kMTPMaxTreeRows]{};
        parents[0] = -1;
        res.selected_offered_index[0] = -1;
        res.selected_token_ids[0] = 0;

        double gain = 0.0;
        for (size_t idx = 0; idx < k; ++idx)
        {
            const uint8_t row = static_cast<uint8_t>(idx + 1u);
            const size_t oi = selected[idx];
            const auto &node = offered[oi];
            offered_to_row[oi] = static_cast<int8_t>(row);
            if (node.parent_index == -1)
            {
                parents[row] = 0;
            }
            else
            {
                const int8_t prow = offered_to_row[static_cast<size_t>(node.parent_index)];
                if (prow < 0 || prow >= static_cast<int8_t>(row))
                    return MTPTopBSelectionResult{}; // Prefix closure check failed.
                parents[row] = prow;
            }
            res.selected_offered_index[row] = static_cast<int32_t>(oi);
            res.selected_token_ids[row] = node.token_id;
            gain += node.mass;
        }

        res.topology = MTPPrefixTreeTopology::build(parents, static_cast<uint8_t>(k + 1u));
        if (!res.topology.valid)
            return MTPTopBSelectionResult{};

        res.expected_accepted_drafts = gain;
        res.expected_verified_progress = 1.0 + gain;

        // Compute Section 1 boundary optimality certificate: m(v) <= m(l).
        if (k == 0u)
        {
            res.boundary_certified_optimal = true;
            res.valid = true;
            return res;
        }

        double min_leaf_mass = std::numeric_limits<double>::infinity();
        for (uint8_t r = 1u; r < res.topology.row_count; ++r)
        {
            if (res.topology.isLeaf(r))
            {
                const double m = offered[static_cast<size_t>(res.selected_offered_index[r])].mass;
                if (m < min_leaf_mass)
                    min_leaf_mass = m;
            }
        }
        res.lightest_retained_leaf_mass = min_leaf_mass;

        double max_frontier_mass = -1.0;
        bool has_frontier = false;
        for (size_t oi = 0; oi < offered_count; ++oi)
        {
            if (offered_to_row[oi] >= 0)
                continue;
            const int32_t pi = offered[oi].parent_index;
            const bool legal_frontier = (pi == -1) || (offered_to_row[static_cast<size_t>(pi)] >= 0);
            if (legal_frontier)
            {
                has_frontier = true;
                if (offered[oi].mass > max_frontier_mass)
                    max_frontier_mass = offered[oi].mass;
            }
        }
        res.has_unretained_frontier = has_frontier;
        res.heaviest_frontier_mass = has_frontier ? max_frontier_mass : 0.0;
        res.boundary_certified_optimal =
            !has_frontier || (max_frontier_mass <= min_leaf_mass + 1e-15);
        res.valid = true;
        return res;
    }

    /**
     * @brief Section 2 marginal rate test: (R + g) / (tau + delta_tau) > R / tau  <=>  g*tau > R*delta_tau.
     * Works for both single-row additions and multi-row plateau-crossing bundles.
     */
    LLAMINAR_MTP_TSEL_HD bool strictlyImprovesRate(
        double incumbent_reward,
        double incumbent_time,
        double added_reward,
        double added_time) noexcept
    {
        if (incumbent_reward <= 0.0 || incumbent_time <= 0.0 || (incumbent_time + added_time) <= 0.0)
            return false;
        return (added_reward * incumbent_time) > (incumbent_reward * added_time);
    }

    /**
     * @brief Exact integer/rational marginal rate test with zero floating-point tie drift:
     *        (r_num/r_den + g_num/g_den) / (tau + delta_tau) > (r_num/r_den) / tau
     *        <=> g_num * r_den * tau > r_num * g_den * delta_tau.
     */
    LLAMINAR_MTP_TSEL_HD bool strictlyImprovesRateExact(
        uint64_t r_num,
        uint64_t r_den,
        uint64_t g_num,
        uint64_t g_den,
        uint64_t tau,
        uint64_t delta_tau) noexcept
    {
        if (r_num == 0u || r_den == 0u || g_den == 0u || tau == 0u)
            return false;
        const unsigned __int128 lhs =
            static_cast<unsigned __int128>(g_num) * r_den * tau;
        const unsigned __int128 rhs =
            static_cast<unsigned __int128>(r_num) * g_den * delta_tau;
        return lhs > rhs;
    }

    /** @brief Section 2 size-priced budget sweep result over B in [0, max_budget]. */
    struct MTPBudgetRateChoice
    {
        bool valid = false;
        uint8_t best_budget = 0;        ///< Optimal draft budget B in [0, 15].
        double best_reward = 1.0;       ///< R_B = 1 + sum_{i=1}^B g_i.
        double best_time = 0.0;         ///< tau_B.
        double best_rate = 0.0;         ///< R_B / tau_B.
    };

    /**
     * @brief Section 2 exact enumeration of all budgets B in [0, max_budget] under arbitrary
     *        stepped/plateau prices `time_at_budget[0..max_budget]`.
     * @param sorted_masses Nonincreasing candidate masses g_1 >= g_2 >= ... >= g_n.
     * @param mass_count Number of available sorted candidate masses.
     * @param time_at_budget Positive latency tau_B for every B in [0, max_budget].
     * @param max_budget Maximum allowed draft count (<= 15).
     */
    LLAMINAR_MTP_TSEL_HD MTPBudgetRateChoice selectOptimalBudgetForPlateauPrices(
        const double *sorted_masses,
        uint8_t mass_count,
        const double *time_at_budget,
        uint8_t max_budget = kMTPMaxTreeDrafts) noexcept
    {
        MTPBudgetRateChoice out{};
        if (!time_at_budget || max_budget > kMTPMaxTreeDrafts)
            return out;
        if (mass_count > 0u && !sorted_masses)
            return out;

        const uint8_t limit = max_budget < mass_count ? max_budget : mass_count;
        if (time_at_budget[0] <= 0.0)
            return out;

        double cum_reward = 1.0;
        out.best_budget = 0u;
        out.best_reward = 1.0;
        out.best_time = time_at_budget[0];
        out.best_rate = 1.0 / time_at_budget[0];

        for (uint8_t b = 1u; b <= limit; ++b)
        {
            const double tau = time_at_budget[b];
            if (tau <= 0.0)
                return MTPBudgetRateChoice{};
            cum_reward += sorted_masses[b - 1u];
            // Exact cross-multiplied strict comparison: cum_reward / tau > best_reward / best_time.
            if (cum_reward * out.best_time > out.best_reward * tau)
            {
                out.best_budget = b;
                out.best_reward = cum_reward;
                out.best_time = tau;
                out.best_rate = cum_reward / tau;
            }
        }
        out.valid = true;
        return out;
    }

    /** @brief Section 4 MoE expert-union and exact packed panel volume metrics for one FFN layer. */
    struct MTPExpertPanelMetrics
    {
        uint32_t expert_union_count = 0;  ///< U = |S_M| distinct active experts.
        uint32_t total_panel_visits = 0;  ///< sum_e ceil(n_e / r_e).
        double total_panel_bytes = 0.0;   ///< D = sum_e ceil(n_e / r_e) * W_e.
        uint32_t marginal_new_experts = 0;///< Delta U for an appended candidate row.
        uint32_t marginal_new_panels = 0; ///< Number of experts with n_e % r_e == 0 hit by appended row.
        double marginal_panel_bytes = 0.0;///< Delta D for appended candidate row.
    };

    /**
     * @brief Section 4: Compute exact expert union U, packed panel visits, and optional marginal
     *        cost of appending one candidate row under per-expert reuse capacity `r_e`.
     * @param active_routes Flat array `[row * k + slot]` for `row_count` live rows (values in [0, num_experts)).
     * @param row_count Number of already-admitted live rows M.
     * @param routes_per_row Top-k routes per row (10 for QFN).
     * @param num_experts Total experts (512 for QFN).
     * @param reuse_capacity_r Effective reuse capacity r_e >= 1 (e.g., 4 on CUDA sm_86, 4 or 8 on ROCm).
     * @param panel_bytes_per_expert Weight footprint W_e per expert panel.
     * @param candidate_row_routes Optional `routes_per_row` expert IDs for an extra candidate row (or nullptr).
     */
    inline MTPExpertPanelMetrics evaluateMoEExpertPanelCost(
        const uint16_t *active_routes,
        uint8_t row_count,
        uint8_t routes_per_row,
        uint16_t num_experts,
        uint8_t reuse_capacity_r,
        double panel_bytes_per_expert,
        const uint16_t *candidate_row_routes = nullptr) noexcept
    {
        MTPExpertPanelMetrics m{};
        if (reuse_capacity_r == 0u || num_experts == 0u)
            return m;
        std::vector<uint8_t> counts(num_experts, 0u);
        for (uint8_t row = 0u; row < row_count; ++row)
        {
            for (uint8_t slot = 0u; slot < routes_per_row; ++slot)
            {
                const uint16_t e = active_routes[static_cast<size_t>(row) * routes_per_row + slot];
                if (e < num_experts)
                    ++counts[e];
            }
        }
        for (uint16_t e = 0u; e < num_experts; ++e)
        {
            if (counts[e] > 0u)
            {
                ++m.expert_union_count;
                const uint32_t visits =
                    (static_cast<uint32_t>(counts[e]) + reuse_capacity_r - 1u) / reuse_capacity_r;
                m.total_panel_visits += visits;
            }
        }
        m.total_panel_bytes = static_cast<double>(m.total_panel_visits) * panel_bytes_per_expert;

        if (candidate_row_routes)
        {
            for (uint8_t slot = 0u; slot < routes_per_row; ++slot)
            {
                const uint16_t e = candidate_row_routes[slot];
                if (e < num_experts)
                {
                    if (counts[e] == 0u)
                        ++m.marginal_new_experts;
                    if ((counts[e] % reuse_capacity_r) == 0u)
                        ++m.marginal_new_panels;
                    ++counts[e];
                }
            }
            m.marginal_panel_bytes =
                static_cast<double>(m.marginal_new_panels) * panel_bytes_per_expert;
        }
        return m;
    }

    /**
     * @brief Section 5A: Rényi-2 purity ceiling on expected accepted draft edges:
     *        G_P(T) <= sum_{j=1}^H min(1, sqrt(n_j * C_j)).
     */
    LLAMINAR_MTP_TSEL_HD double renyi2WidthCeiling(
        const MTPPrefixTreeTopology &topo,
        const double *level_collision_prob_C) noexcept
    {
        if (!topo.valid || !level_collision_prob_C)
            return 0.0;
        double bound = 0.0;
        for (uint8_t j = 1u; j <= topo.max_depth; ++j)
        {
            const double prod = static_cast<double>(topo.level_counts[j]) * level_collision_prob_C[j - 1u];
            const double term = prod > 0.0 ? std::sqrt(prod) : 0.0;
            bound += (term < 1.0 ? term : 1.0);
        }
        return bound;
    }

    /** @brief Section 5A rate certificate combining draft TV error delta_j and hardware time ratio rho. */
    struct MTPDraftErrorRateCertificate
    {
        double draft_margin_DQ = 0.0;      ///< 1 + G_Q(S) - rho * (1 + G_Q(T)).
        double tv_uncertainty = 0.0;       ///< sum_j osc(f_j) * delta_j.
        double certified_lower_margin = 0.0;///< D_Q - sum_j osc(f_j) * delta_j.
        bool certified_strict_win = false; ///< True iff certified_lower_margin > 0.
    };

    /**
     * @brief Section 5A exact rate certificate: compare proposed tree S vs incumbent T at max time
     *        ratio `rho >= tau_S / tau_T`, given per-level indicator oscillations and TV bounds delta_j.
     *
     * At level j, `f_j(u) = 1_{u in S_j} - rho * 1_{u in T_j}`:
     *   - If S_j == T_j and rho == 1.0: osc(f_j) = 0.
     *   - Otherwise over the common outcome space (assuming universe size > |S_j U T_j|),
     *     `max f_j` is `1` if `S_j \ T_j` nonempty, else `max(0, 1 - rho)` if `S_j & T_j` nonempty else `0`;
     *     `min f_j` is `-rho` if `T_j \ S_j` nonempty, else `min(0, 1 - rho)` if `S_j & T_j` nonempty else `0`.
     */
    LLAMINAR_MTP_TSEL_HD MTPDraftErrorRateCertificate evaluateDraftErrorRateCertificate(
        double draft_gain_S,
        double draft_gain_T,
        double time_ratio_rho,
        const double *level_oscillations,
        const double *level_tv_deltas,
        uint8_t horizon_H) noexcept
    {
        MTPDraftErrorRateCertificate cert{};
        cert.draft_margin_DQ = (1.0 + draft_gain_S) - time_ratio_rho * (1.0 + draft_gain_T);
        double unc = 0.0;
        for (uint8_t j = 0u; j < horizon_H; ++j)
            unc += level_oscillations[j] * level_tv_deltas[j];
        cert.tv_uncertainty = unc;
        cert.certified_lower_margin = cert.draft_margin_DQ - unc;
        cert.certified_strict_win = (cert.certified_lower_margin > 0.0);
        return cert;
    }

    /** @brief Reachable endpoint descriptor `(h(v), a(v))` for Section 5B exact subtree pruning DP. */
    struct MTPSubtreeEndpointPair
    {
        uint8_t full_depth_h = 0;   ///< h(v) = |v| in incumbent tree T.
        uint8_t pruned_depth_a = 0; ///< a(v) = depth of deepest ancestor of v in pruned subtree T'.
    };

    /** @brief Exact [min, max] counterfactual accepted-draft sum A' under compressed (R, A, Z, F) evidence. */
    struct MTPSubtreePruningBounds
    {
        bool feasible = false;
        uint32_t min_pruned_accepted = 0;
        uint32_t max_pruned_accepted = 0;
    };

    /**
     * @brief Section 5B exact per-node-hit subtree pruning identity:
     *        A' = A - sum_{u in T \ T'} b_u.
     */
    LLAMINAR_MTP_TSEL_HD uint64_t evaluateSubtreePruningExactHits(
        uint64_t total_accepted_A,
        const uint64_t *node_hit_counts,
        uint16_t kept_node_mask,
        uint8_t draft_count_B) noexcept
    {
        uint64_t dropped = 0u;
        for (uint8_t r = 1u; r <= draft_count_B; ++r)
        {
            if ((kept_node_mask & static_cast<uint16_t>(1u << r)) == 0u)
                dropped += node_hit_counts[r];
        }
        return total_accepted_A >= dropped ? (total_accepted_A - dropped) : 0u;
    }

    /**
     * @brief Section 5B exact dynamic program for sharp counterfactual pruning extrema `[min A', max A']`
     *        from compressed window evidence `(R, A, Z, F)` and height `d` over reachable endpoints `D`.
     *
     * Reduces identically to `MTPSurvivalScoreInterval.h` chain truncation bounds when
     * `D = {(h, min(h, k)) : 0 <= h <= d}`, and cleanly separates asymmetric tree endpoints
     * (e.g., `T = {a, b, aa, bb} -> T' = {a, aa}` where `aa` and `bb` share `(R=1, A=2, Z=0, F=1)`
     * but yield pruned lengths 2 and 0).
     */
    inline MTPSubtreePruningBounds evaluateSubtreePruningCompressedDP(
        uint32_t runs_R,
        uint32_t accepted_A,
        uint32_t zero_Z,
        uint32_t full_F,
        uint8_t height_d,
        const MTPSubtreeEndpointPair *endpoints,
        size_t endpoint_count) noexcept
    {
        MTPSubtreePruningBounds out{};
        if (height_d == 0u || height_d > kMTPMaxTreeDrafts || !endpoints || endpoint_count == 0u)
            return out;
        if (zero_Z > runs_R || full_F > runs_R - zero_Z || accepted_A > static_cast<uint32_t>(height_d) * runs_R)
            return out;

        struct Cell
        {
            bool reachable = false;
            uint32_t lo = std::numeric_limits<uint32_t>::max();
            uint32_t hi = 0u;
        };

        const size_t stride_f = static_cast<size_t>(full_F) + 1u;
        const size_t stride_z = (static_cast<size_t>(zero_Z) + 1u) * stride_f;
        const size_t total_states = (static_cast<size_t>(accepted_A) + 1u) * stride_z;
        auto idx = [&](uint32_t a, uint32_t z, uint32_t f) -> size_t {
            return static_cast<size_t>(a) * stride_z + static_cast<size_t>(z) * stride_f + static_cast<size_t>(f);
        };

        std::vector<Cell> cur(total_states);
        std::vector<Cell> nxt(total_states);
        cur[idx(0u, 0u, 0u)] = {true, 0u, 0u};

        for (uint32_t step = 0u; step < runs_R; ++step)
        {
            std::fill(nxt.begin(), nxt.end(), Cell{});
            const uint32_t max_a_so_far = std::min<uint32_t>(accepted_A, step * height_d);
            const uint32_t max_z_so_far = std::min<uint32_t>(zero_Z, step);
            const uint32_t max_f_so_far = std::min<uint32_t>(full_F, step);

            for (uint32_t a0 = 0u; a0 <= max_a_so_far; ++a0)
            {
                for (uint32_t z0 = 0u; z0 <= max_z_so_far; ++z0)
                {
                    for (uint32_t f0 = 0u; f0 <= max_f_so_far; ++f0)
                    {
                        const Cell c = cur[idx(a0, z0, f0)];
                        if (!c.reachable)
                            continue;
                        for (size_t e = 0u; e < endpoint_count; ++e)
                        {
                            const uint32_t na = a0 + endpoints[e].full_depth_h;
                            const uint32_t nz = z0 + (endpoints[e].full_depth_h == 0u ? 1u : 0u);
                            const uint32_t nf = f0 + (endpoints[e].full_depth_h == height_d ? 1u : 0u);
                            if (na > accepted_A || nz > zero_Z || nf > full_F)
                                continue;
                            Cell &dst = nxt[idx(na, nz, nf)];
                            const uint32_t cand_lo = c.lo + endpoints[e].pruned_depth_a;
                            const uint32_t cand_hi = c.hi + endpoints[e].pruned_depth_a;
                            if (!dst.reachable)
                            {
                                dst = {true, cand_lo, cand_hi};
                            }
                            else
                            {
                                if (cand_lo < dst.lo)
                                    dst.lo = cand_lo;
                                if (cand_hi > dst.hi)
                                    dst.hi = cand_hi;
                            }
                        }
                    }
                }
            }
            cur.swap(nxt);
        }

        const Cell fin = cur[idx(accepted_A, zero_Z, full_F)];
        if (!fin.reachable)
            return out;
        out.feasible = true;
        out.min_pruned_accepted = fin.lo;
        out.max_pruned_accepted = fin.hi;
        return out;
    }
} // namespace llaminar2

#undef LLAMINAR_MTP_TSEL_HD
