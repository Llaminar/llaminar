/**
 * @file MTPDraftShortlistBuilder.h
 * @brief Deterministic per-shard shortlist planner for Track 77 Lever B Draft LMHead.
 *
 * Builds the exact per-participant vocabulary shortlist intersected with `[vocab_offset, vocab_offset + vocab_local)`:
 *   1. Offline contiguous frequent-token prefix `[0, shortlist_prefix_size)` intersected with the shard
 *      (mapped to contiguous local columns `[0, prefix_cols)` for 100%-coalesced streaming GEMV).
 *   2. Required special token IDs (`tokenizer.ggml.token_type != 1`, EOS/BOS/PAD, etc.) falling in
 *      `[vocab_offset + prefix_cols, vocab_offset + vocab_local)`, prioritized ahead of prompt tokens
 *      so control/termination tokens can never be truncated.
 *   3. Request prompt-active token IDs falling in `[vocab_offset + prefix_cols, vocab_offset + vocab_local)`.
 *
 * Output `extra_local_cols` is strictly sorted ascending and deduplicated, capped at `max_extra_cols`.
 * Works identically for arbitrary TP degrees (`1, 2, 3, 4, 8, ...`) and arbitrary shard boundaries.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace llaminar2
{
    /** @brief Per-shard shortlist projection plan produced on host and uploaded once per request. */
    struct MTPDraftShardShortlistPlan
    {
        int vocab_offset = 0;                       ///< Global vocabulary offset owned by this participant.
        int vocab_local = 0;                        ///< Number of vocabulary rows owned by this participant.
        int prefix_cols = 0;                        ///< Contiguous `[0, prefix_cols)` local columns evaluated directly.
        int minimum_live_extra = 0;                 ///< Guaranteed offline special-token local columns in `[prefix_cols, vocab_local)`.
        std::vector<std::int32_t> extra_local_cols; ///< Sorted, deduplicated local columns `>= prefix_cols`.

        [[nodiscard]] std::size_t totalEvaluatedRows() const noexcept
        {
            return static_cast<std::size_t>(prefix_cols) + extra_local_cols.size();
        }

        /** @brief Pack `[live_extra_count, col_0, col_1, ...]` payload for single-transfer device upload. */
        [[nodiscard]] std::vector<std::int32_t> packDevicePayload() const
        {
            std::vector<std::int32_t> payload;
            payload.reserve(1u + extra_local_cols.size());
            payload.push_back(static_cast<std::int32_t>(extra_local_cols.size()));
            payload.insert(payload.end(), extra_local_cols.begin(), extra_local_cols.end());
            return payload;
        }
    };

    /**
     * @brief Compute the contiguous local prefix width `[0, prefix_cols)` on one vocabulary shard.
     *
     * When `vocab_offset == 0`, returns `min(shortlist_prefix_size, vocab_local)`.
     * When `vocab_offset >= shortlist_prefix_size`, returns `0`.
     * When a shard straddles `shortlist_prefix_size` (e.g., high TP degrees), returns
     * `shortlist_prefix_size - vocab_offset`.
     */
    [[nodiscard]] constexpr int computeMTPDraftShardPrefixCols(
        int vocab_offset,
        int vocab_local,
        int shortlist_prefix_size) noexcept
    {
        if (vocab_offset < 0 || vocab_local <= 0 || shortlist_prefix_size <= 0)
            return 0;
        if (vocab_offset >= shortlist_prefix_size)
            return 0;
        const int remaining = shortlist_prefix_size - vocab_offset;
        return remaining < vocab_local ? remaining : vocab_local;
    }

    /**
     * @brief Construct the exact deterministic shard shortlist for one participant.
     *
     * @param vocab_offset First global token ID owned by this shard.
     * @param vocab_local Number of vocabulary rows owned by this shard.
     * @param shortlist_prefix_size Offline frequent-token prefix width (e.g., 32768).
     * @param special_token_ids Required offline special token IDs (guaranteed priority).
     * @param prompt_token_ids Request prompt-active token IDs (empty if disabled).
     * @param max_extra_cols Fixed pre-allocated device capacity for extra local columns (e.g., 4096).
     */
    [[nodiscard]] inline MTPDraftShardShortlistPlan buildMTPDraftShardShortlist(
        int vocab_offset,
        int vocab_local,
        int shortlist_prefix_size,
        std::span<const std::int32_t> special_token_ids,
        std::span<const std::int32_t> prompt_token_ids,
        int max_extra_cols)
    {
        MTPDraftShardShortlistPlan plan{};
        plan.vocab_offset = vocab_offset;
        plan.vocab_local = vocab_local;
        if (vocab_offset < 0 || vocab_local <= 0 || max_extra_cols < 0)
            return plan;

        plan.prefix_cols = computeMTPDraftShardPrefixCols(vocab_offset, vocab_local, shortlist_prefix_size);
        const int shard_end = vocab_offset + vocab_local;
        const int extra_global_begin = vocab_offset + plan.prefix_cols;

        // 1. Collect & deduplicate required special tokens belonging to this shard outside [0, prefix_cols).
        std::vector<std::int32_t> specials_local;
        specials_local.reserve(std::min<std::size_t>(special_token_ids.size(), static_cast<std::size_t>(max_extra_cols)));
        for (const std::int32_t gid : special_token_ids)
        {
            if (gid >= extra_global_begin && gid < shard_end)
                specials_local.push_back(gid - vocab_offset);
        }
        std::sort(specials_local.begin(), specials_local.end());
        specials_local.erase(std::unique(specials_local.begin(), specials_local.end()), specials_local.end());
        if (static_cast<int>(specials_local.size()) > max_extra_cols)
            specials_local.resize(static_cast<std::size_t>(max_extra_cols));
        plan.minimum_live_extra = static_cast<int>(specials_local.size());

        // 2. Collect deduplicated prompt-active tokens belonging to this shard outside [0, prefix_cols)
        //    and not already present in specials_local. Preserve remaining capacity up to max_extra_cols.
        const int remaining_cap = max_extra_cols - plan.minimum_live_extra;
        std::vector<std::int32_t> merged = std::move(specials_local);
        if (remaining_cap > 0 && !prompt_token_ids.empty())
        {
            std::vector<std::int32_t> prompt_local;
            prompt_local.reserve(prompt_token_ids.size());
            for (const std::int32_t gid : prompt_token_ids)
            {
                if (gid >= extra_global_begin && gid < shard_end)
                    prompt_local.push_back(gid - vocab_offset);
            }
            std::sort(prompt_local.begin(), prompt_local.end());
            prompt_local.erase(std::unique(prompt_local.begin(), prompt_local.end()), prompt_local.end());

            // Exclude already-included special tokens, then fill up to remaining_cap.
            std::size_t added = 0;
            for (const std::int32_t col : prompt_local)
            {
                if (added >= static_cast<std::size_t>(remaining_cap))
                    break;
                if (!std::binary_search(merged.begin(), merged.begin() + plan.minimum_live_extra, col))
                {
                    merged.push_back(col);
                    ++added;
                }
            }
            if (added > 0)
                std::sort(merged.begin(), merged.end());
        }

        plan.extra_local_cols = std::move(merged);
        return plan;
    }

} // namespace llaminar2
