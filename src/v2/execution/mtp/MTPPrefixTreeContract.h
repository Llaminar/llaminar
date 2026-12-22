/**
 * @file MTPPrefixTreeContract.h
 * @brief Capture-safe host/device prefix-tree topology and winning-path walker for MTP.
 *
 * Implements the formal execution contract of `docs/qfn_mtp_tree_optimizations.md`
 * (dbsanfte/ml-research):
 *   - Up to B <= 15 nonempty draft prefixes + 1 paid condition root => M = 1 + B <= 16 rows.
 *   - Explicit separation of physical row index, logical token depth, and tree node ancestry.
 *   - Unified representation where a causal chain of depth d is simply the degenerate tree
 *     `parent_row[r] = r - 1`, `logical_depth[r] = r`, `is_leaf_mask = 1u << d` (zero second path).
 *   - Leaf-store elimination metadata (`is_leaf_mask`, `internal_count = B - L`, `leaf_count = L`)
 *     enabling byte-preserving suppression of L of B global 65,536 B/head GDN dense snapshots.
 *   - Level-order schedule (`level_order_rows`, `level_order_offsets`, `max_depth = H`) for
 *     batched H-round Dense0 (`blk.48`) tree drafting instead of B serial rounds.
 *   - Device-resident O(H) winning-path tree walker (`walkWinningTreePath`) with zero allocation.
 */
#pragma once

#include <cstdint>
#include <type_traits>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_MTP_TREE_HD __host__ __device__ __forceinline__
#else
#define LLAMINAR_MTP_TREE_HD inline
#endif

namespace llaminar2
{
    inline constexpr uint8_t kMTPMaxTreeDrafts = 15u;
    inline constexpr uint8_t kMTPMaxTreeRows = 16u;

    /**
     * @brief Immutable, trivially-copyable prefix-tree topology for one MTP verifier step.
     *
     * Row 0 is always the condition root (`parent_row[0] = -1`, `logical_depth[0] = 0`).
     * Rows `1..row_count-1` are nonempty speculative draft prefixes in strict topological order
     * (`0 <= parent_row[r] < r`), guaranteeing prefix closure by construction.
     */
    struct MTPPrefixTreeTopology
    {
        bool valid = false;
        uint8_t row_count = 0;        ///< Total live rows M = 1 + B in [1, 16].
        uint8_t draft_count = 0;      ///< Nonempty draft nodes B = M - 1 in [0, 15].
        uint8_t max_depth = 0;        ///< Greatest selected depth H in [0, 15].
        uint8_t leaf_count = 0;       ///< Speculative leaves L (subset of rows 1..B).
        uint8_t internal_count = 0;   ///< Internal speculative nodes I = B - L.
        uint16_t is_leaf_mask = 0;    ///< Bit r set iff 1 <= r < M and node r has zero children.

        int8_t parent_row[kMTPMaxTreeRows]{};         ///< -1 for root/padding, 0..r-1 for r >= 1.
        uint8_t logical_depth[kMTPMaxTreeRows]{};     ///< 0 for root, depth[parent]+1 for r >= 1.
        uint16_t ancestor_mask[kMTPMaxTreeRows]{};    ///< Bitmask of ancestors including self.
        int8_t first_child[kMTPMaxTreeRows]{};        ///< First child row index, or -1 if leaf.
        int8_t next_sibling[kMTPMaxTreeRows]{};       ///< Next sibling row index, or -1 if last.
        uint8_t level_counts[kMTPMaxTreeRows]{};      ///< |T_j| at depth j (level_counts[0] = 1).
        uint8_t level_order_rows[kMTPMaxTreeRows]{};  ///< Rows sorted by ascending depth, then row.
        uint8_t level_order_offsets[kMTPMaxTreeRows + 1u]{}; ///< Start offset per depth level 0..16.

        /** @brief Construct and validate a prefix tree from a topological parent array. */
        LLAMINAR_MTP_TREE_HD static MTPPrefixTreeTopology build(
            const int8_t *parents,
            uint8_t total_rows) noexcept
        {
            MTPPrefixTreeTopology t{};
            for (uint8_t i = 0; i < kMTPMaxTreeRows; ++i)
            {
                t.parent_row[i] = -1;
                t.first_child[i] = -1;
                t.next_sibling[i] = -1;
            }
            if (total_rows == 0u || total_rows > kMTPMaxTreeRows)
                return t;
            if (total_rows > 1u && !parents)
                return t;
            if (parents && parents[0] != -1)
                return t;

            t.row_count = total_rows;
            t.draft_count = static_cast<uint8_t>(total_rows - 1u);
            t.parent_row[0] = -1;
            t.logical_depth[0] = 0u;
            t.ancestor_mask[0] = 1u;
            t.level_counts[0] = 1u;

            uint16_t has_child_mask = 0u;
            int8_t last_child[kMTPMaxTreeRows]{};
            for (uint8_t i = 0; i < kMTPMaxTreeRows; ++i)
                last_child[i] = -1;

            for (uint8_t r = 1u; r < total_rows; ++r)
            {
                const int8_t p = parents[r];
                if (p < 0 || p >= static_cast<int8_t>(r))
                    return MTPPrefixTreeTopology{}; // Fail closed: invalid or non-topological parent.
                const uint8_t up = static_cast<uint8_t>(p);
                const uint8_t d = static_cast<uint8_t>(t.logical_depth[up] + 1u);
                if (d > kMTPMaxTreeDrafts)
                    return MTPPrefixTreeTopology{};
                t.parent_row[r] = p;
                t.logical_depth[r] = d;
                t.ancestor_mask[r] = static_cast<uint16_t>(t.ancestor_mask[up] | (1u << r));
                t.level_counts[d] = static_cast<uint8_t>(t.level_counts[d] + 1u);
                if (d > t.max_depth)
                    t.max_depth = d;
                has_child_mask = static_cast<uint16_t>(has_child_mask | (1u << up));

                // Preserve ascending row order among siblings for deterministic traversal.
                if (last_child[up] < 0)
                {
                    t.first_child[up] = static_cast<int8_t>(r);
                }
                else
                {
                    t.next_sibling[static_cast<uint8_t>(last_child[up])] = static_cast<int8_t>(r);
                }
                last_child[up] = static_cast<int8_t>(r);
            }

            uint16_t leaves = 0u;
            uint8_t leaf_cnt = 0u;
            for (uint8_t r = 1u; r < total_rows; ++r)
            {
                if ((has_child_mask & static_cast<uint16_t>(1u << r)) == 0u)
                {
                    leaves = static_cast<uint16_t>(leaves | static_cast<uint16_t>(1u << r));
                    ++leaf_cnt;
                }
            }
            t.is_leaf_mask = leaves;
            t.leaf_count = leaf_cnt;
            t.internal_count = static_cast<uint8_t>(t.draft_count - leaf_cnt);

            // Build level-order draft schedule (H rounds across depths 1..max_depth).
            uint8_t cursor = 0u;
            for (uint8_t d = 0u; d < kMTPMaxTreeRows; ++d)
            {
                t.level_order_offsets[d] = cursor;
                for (uint8_t r = 0u; r < total_rows; ++r)
                {
                    if (t.logical_depth[r] == d)
                        t.level_order_rows[cursor++] = r;
                }
            }
            t.level_order_offsets[kMTPMaxTreeRows] = cursor;
            t.valid = true;
            return t;
        }

        /** @brief Degenerate causal chain of `draft_depth` speculative tokens (M = draft_depth + 1). */
        LLAMINAR_MTP_TREE_HD static MTPPrefixTreeTopology chain(uint8_t draft_depth) noexcept
        {
            if (draft_depth > kMTPMaxTreeDrafts)
                return {};
            int8_t parents[kMTPMaxTreeRows]{};
            parents[0] = -1;
            for (uint8_t r = 1u; r <= draft_depth; ++r)
                parents[r] = static_cast<int8_t>(r - 1u);
            return build(parents, static_cast<uint8_t>(draft_depth + 1u));
        }

        /** @brief Section 6 MI50 M=3 (B=2, H=1) root fork `{a, b}` (R = 2 vs chain 7/4). */
        LLAMINAR_MTP_TREE_HD static MTPPrefixTreeTopology rootForkM3() noexcept
        {
            const int8_t parents[3] = {-1, 0, 0};
            return build(parents, 3u);
        }

        /** @brief Section 6 M=4 (B=3, H=2) plateau-packed fork `{a, b, aa}` (zero slack at r=4). */
        LLAMINAR_MTP_TREE_HD static MTPPrefixTreeTopology fork2Plus1M4() noexcept
        {
            const int8_t parents[4] = {-1, 0, 0, 1};
            return build(parents, 4u);
        }

        /** @brief M=4 (B=3, H=1) wide root fork `{a, b, c}` (1 draft round, 0 internal GDN stores). */
        LLAMINAR_MTP_TREE_HD static MTPPrefixTreeTopology wideForkM4() noexcept
        {
            const int8_t parents[4] = {-1, 0, 0, 0};
            return build(parents, 4u);
        }

        /**
         * @brief Section 6 M=8 (B=7, H=3) complete binary tree (zero slack at r=4 and r=8).
         * Drafts in 3 batched rounds instead of 7 and eliminates 4 of 7 GDN dense leaf stores.
         */
        LLAMINAR_MTP_TREE_HD static MTPPrefixTreeTopology completeBinaryM8() noexcept
        {
            const int8_t parents[8] = {-1, 0, 0, 1, 1, 2, 2, 3};
            // Wait: complete binary tree of B=7 has root 0 -> (1, 2), 1 -> (3, 4), 2 -> (5, 6)...
            // That's 6 nodes; with 7 draft nodes, rows 1..2 at d=1, rows 3..6 at d=2, row 7 at d=3!
            // Check: |T1|=2, |T2|=4, |T3|=1 -> B=7, L=4 (4,5,6,7), I=3 (1,2,3), H=3, fair binary R = 1 + 2*(1/2) + 4*(1/4) + 1*(1/8) = 25/8!
            return build(parents, 8u);
        }

        /**
         * @brief Section 3 phase-7 flush-minimal M=8 (B=7, H=3, L=5, I=2) neck-then-fanout tree:
         * `{a, ax, ay, az, axu, axv, axw}`. Has |T1|=1, |T2|=3, |T3|=3 -> only 1 flush at phi=7.
         */
        LLAMINAR_MTP_TREE_HD static MTPPrefixTreeTopology neckThenFanoutM8() noexcept
        {
            // 0: root, 1: a, 2: ax, 3: ay, 4: az, 5: axu, 6: axv, 7: axw
            const int8_t parents[8] = {-1, 0, 1, 1, 1, 2, 2, 2};
            return build(parents, 8u);
        }

        /**
         * @brief Section 3 phase-6 control M=8 (B=7, H=3, L=5, I=2) early-fork tree:
         * `{a, b, c, ax, axu, axv, axw}`. Has |T1|=3, |T2|=1, |T3|=3 -> only 1 flush at phi=6.
         */
        LLAMINAR_MTP_TREE_HD static MTPPrefixTreeTopology earlyForkM8() noexcept
        {
            // 0: root, 1: a, 2: b, 3: c, 4: ax, 5: axu, 6: axv, 7: axw
            const int8_t parents[8] = {-1, 0, 0, 0, 1, 4, 4, 4};
            return build(parents, 8u);
        }

        /**
         * @brief M=16 (B=15, H=4, L=8, I=7) balanced binary prefix tree (zero slack at r=4,8,16).
         * |T1|=2, |T2|=4, |T3|=8, |T4|=1 -> fair binary R = 1 + 1 + 1 + 1 + 1/16 = 65/16!
         * Drafts in 4 batched rounds instead of 15 and eliminates 8 of 15 GDN dense leaf stores.
         */
        LLAMINAR_MTP_TREE_HD static MTPPrefixTreeTopology completeBinaryM16() noexcept
        {
            // 0 -> (1,2); 1 -> (3,4); 2 -> (5,6); 3 -> (7,8); 4 -> (9,10); 5 -> (11,12); 6 -> (13,14); 7 -> (15)
            const int8_t parents[16] = {-1, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7};
            return build(parents, 16u);
        }

        /** @return True iff this topology is a standard single causal chain (B == H). */
        LLAMINAR_MTP_TREE_HD bool isChain() const noexcept
        {
            return valid && draft_count == max_depth;
        }

        /** @return True iff row `r` is a speculative leaf eligible for GDN leaf-store elimination. */
        LLAMINAR_MTP_TREE_HD bool isLeaf(uint8_t r) const noexcept
        {
            return r < row_count && ((is_leaf_mask & static_cast<uint16_t>(1u << r)) != 0u);
        }

        /** @return True iff `kv_row` is an ancestor of (or equal to) `query_row` within this tree. */
        LLAMINAR_MTP_TREE_HD bool attendsTo(uint8_t query_row, uint8_t kv_row) const noexcept
        {
            return query_row < row_count && kv_row < row_count &&
                   ((ancestor_mask[query_row] & static_cast<uint16_t>(1u << kv_row)) != 0u);
        }

        /**
         * @brief Walk `hops` parent edges back from `row` (0 => self, 1 => parent, ...).
         * @return Ancestor row in `[0, row]`, or `-1` when the walk enters committed history.
         */
        LLAMINAR_MTP_TREE_HD int8_t ancestorAtDistance(uint8_t row, uint8_t hops) const noexcept
        {
            if (row >= row_count)
                return -1;
            int8_t cur = static_cast<int8_t>(row);
            for (uint8_t h = 0u; h < hops && cur >= 0; ++h)
                cur = parent_row[static_cast<uint8_t>(cur)];
            return cur;
        }

        /** @brief Section 2: number of panel visits ceil(M / r) for physical tile width r. */
        LLAMINAR_MTP_TREE_HD uint8_t panelVisits(uint8_t row_tile_r) const noexcept
        {
            if (!valid || row_tile_r == 0u)
                return 0u;
            return static_cast<uint8_t>((row_count + row_tile_r - 1u) / row_tile_r);
        }

        /** @brief Section 2: free row slots s(B, r) = r*ceil(M/r) - M clipped to 16 - M. */
        LLAMINAR_MTP_TREE_HD uint8_t panelSlack(uint8_t row_tile_r) const noexcept
        {
            if (!valid || row_tile_r == 0u)
                return 0u;
            const uint8_t padded = static_cast<uint8_t>(panelVisits(row_tile_r) * row_tile_r);
            const uint8_t raw_slack = static_cast<uint8_t>(padded - row_count);
            const uint8_t cap_slack = static_cast<uint8_t>(kMTPMaxTreeRows - row_count);
            return raw_slack < cap_slack ? raw_slack : cap_slack;
        }

        /** @brief Section 2: smallest power-of-two physical capture bucket in {1, 2, 4, 8, 16}. */
        LLAMINAR_MTP_TREE_HD uint8_t boundedBucket() const noexcept
        {
            if (!valid)
                return 0u;
            uint8_t b = 1u;
            while (b < row_count && b < kMTPMaxTreeRows)
                b = static_cast<uint8_t>(b << 1u);
            return b;
        }

        /** @brief Section 3: speculative dense GDN images persisted under leaf-store elimination (I = B - L). */
        LLAMINAR_MTP_TREE_HD uint8_t gdnSpeculativeDenseStores() const noexcept
        {
            return valid ? internal_count : 0u;
        }

        /** @brief Section 3 eager-copy law: C = L - 1 for nonempty trees, 0 for empty tree. */
        LLAMINAR_MTP_TREE_HD uint8_t gdnEagerCopies() const noexcept
        {
            if (!valid || draft_count == 0u)
                return 0u;
            return static_cast<uint8_t>(leaf_count - 1u);
        }

        /**
         * @brief Section 3 phase-aware checkpoint theorem:
         *        F_phi(T) = sum_{k=1}^{floor((H+phi)/P)} |T_{kP - phi}|.
         * @param post_condition_phase Updates since last dense checkpoint AFTER condition (phi in [0, P-1]).
         * @param period Epoch flush period P (default 8 for CPUFixedEpochGDN).
         */
        LLAMINAR_MTP_TREE_HD uint8_t gdnEpochFlushes(
            uint8_t post_condition_phase,
            uint8_t period = 8u) const noexcept
        {
            if (!valid || period == 0u || draft_count == 0u)
                return 0u;
            const uint8_t phi = static_cast<uint8_t>(post_condition_phase % period);
            uint8_t flushes = 0u;
            uint16_t level = static_cast<uint16_t>(period - phi);
            while (level <= static_cast<uint16_t>(max_depth))
            {
                flushes = static_cast<uint8_t>(flushes + level_counts[level]);
                level = static_cast<uint16_t>(level + period);
            }
            return flushes;
        }

        /** @brief Section 3 predictor depth: minimum level-order batched Dense0 draft rounds (H). */
        LLAMINAR_MTP_TREE_HD uint8_t draftRounds() const noexcept
        {
            return valid ? max_depth : 0u;
        }
    };

    static_assert(std::is_trivially_copyable_v<MTPPrefixTreeTopology>);

    /**
     * @brief Device-resident winning-path outcome from walking one verified prefix tree.
     *
     * Records the exact winning sequence of physical row indices (always starting at condition
     * row 0) so state publishers can compact ONLY the winning path into main KV, GDN recurrence,
     * ShortConv1d, PLE token history, shifted predictor KV, and terminal HC hidden state.
     */
    struct MTPPrefixTreePathOutcome
    {
        bool valid = false;
        uint8_t winning_path_len = 0;         ///< Number of visited rows along winning path (>= 1).
        uint8_t winning_rows[kMTPMaxTreeRows]{}; ///< Physical row IDs [0, c1, c2, ...] along path.
        uint8_t terminal_row = 0;             ///< Last visited row supplying terminal hidden & bonus token.
        uint8_t accepted_drafts = 0;          ///< Accepted draft edges (= winning_path_len - 1).
        uint8_t emitted_count = 0;            ///< Emitted target tokens (1..winning_path_len, clipped).
        int32_t emitted_tokens[kMTPMaxTreeRows]{};
        bool stopped_on_eos = false;
        bool clipped_by_budget = false;
        bool terminal_is_leaf = false;        ///< True iff winning terminal requires leaf materialization.
    };

    static_assert(std::is_trivially_copyable_v<MTPPrefixTreePathOutcome>);

    /**
     * @brief Walk a verified prefix tree from root 0 following target tokens drawn at each visited node.
     *
     * Guarantees exact serial equivalence: at every visited node `cur`, draws ONE target token
     * `target_tokens_at_row[cur]`, emits it (subject to EOS and response budget), and advances to
     * the unique child `c` whose `draft_tokens[c]` equals that target token; stops immediately at
     * the first missing edge, EOS, or budget boundary.
     *
     * @param topo Validated prefix-tree topology.
     * @param draft_tokens Draft token IDs indexed by physical row `1..M-1` (`draft_tokens[0]` unused).
     * @param target_tokens_at_row Target token selected from verifier logits at each row `0..M-1`.
     * @param eos_token Stop token ID (pass `< 0` to disable EOS stopping).
     * @param max_emit_budget Maximum tokens permitted to emit this step (`0` = unbounded).
     */
    LLAMINAR_MTP_TREE_HD MTPPrefixTreePathOutcome walkWinningTreePath(
        const MTPPrefixTreeTopology &topo,
        const int32_t *draft_tokens,
        const int32_t *target_tokens_at_row,
        int32_t eos_token = -1,
        uint32_t max_emit_budget = 0u) noexcept
    {
        MTPPrefixTreePathOutcome out{};
        if (!topo.valid || !target_tokens_at_row)
            return out;
        if (topo.draft_count > 0u && !draft_tokens)
            return out;

        uint8_t cur = 0u;
        out.winning_rows[0] = 0u;
        out.winning_path_len = 1u;

        while (true)
        {
            const int32_t tok = target_tokens_at_row[cur];
            if (max_emit_budget > 0u && out.emitted_count >= max_emit_budget)
            {
                out.clipped_by_budget = true;
                break;
            }
            out.emitted_tokens[out.emitted_count++] = tok;

            if (eos_token >= 0 && tok == eos_token)
            {
                out.stopped_on_eos = true;
                break;
            }
            if (max_emit_budget > 0u && out.emitted_count >= max_emit_budget)
            {
                out.clipped_by_budget = true;
                break;
            }

            // Look for matching child edge under `cur`.
            int8_t matched_child = -1;
            for (int8_t c = topo.first_child[cur]; c >= 0; c = topo.next_sibling[static_cast<uint8_t>(c)])
            {
                if (draft_tokens[static_cast<uint8_t>(c)] == tok)
                {
                    matched_child = c;
                    break;
                }
            }
            if (matched_child < 0)
                break;

            cur = static_cast<uint8_t>(matched_child);
            out.winning_rows[out.winning_path_len++] = cur;
            ++out.accepted_drafts;
        }

        out.terminal_row = cur;
        out.terminal_is_leaf = topo.isLeaf(cur);
        out.valid = true;
        return out;
    }
} // namespace llaminar2

#undef LLAMINAR_MTP_TREE_HD
