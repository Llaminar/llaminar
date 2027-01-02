/**
 * @file CPUDeepSelectTopK.h
 * @brief Exact 0-ULP CPU implementation of DeepInfer / DeepSelect single-pass
 *        threshold-filtered Top-K with L1d-resident radix compaction.
 *
 * Implements the DeepSelect algorithm (deepseek-ai/DeepSelect) for sparse attention
 * indexers (DeepSeek-V4 CSA, NemoChonk DSA, QFN QSA):
 *  - Deterministic coprime-stride block scan starting from the recent tail block
 *    (defeats adversarial monotonic score layouts while staying 100% deterministic).
 *  - Vectorized AVX-512 (`_mm512_cmp_ps_mask`) / AVX2 (`_mm256_movemask_ps`) +
 *    `ctz` bit-extraction filtering against monotonically tightening cutoff `(T_key, T_id)`.
 *  - L1d-resident radix-select compaction whenever the candidate buffer reaches
 *    `topK + B2`, bounding working memory to `O(topK + B + B2)` independent of context
 *    length `L` (`4K..1M+`).
 *  - Provably 0-ULP bit-identical to total-order descending score with ascending-ID
 *    tie-breaking (`score_a > score_b || (score_a == score_b && id_a < id_b)`), returning
 *    selected IDs sorted in ascending order and `-1` padded when `visible < topK`.
 *  - Provides both batch `selectTopK(...)` (over an existing score row) and streaming
 *    `DeepSelectOnlineState` (pushing `BK`-sized blocks directly without materializing
 *    an `O(L)` score array).
 */
#pragma once

#include "CPUTiledAttentionConfig.h"
#include "utils/CPUFeatures.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace llaminar2::cpu::tiled_attention
{
    /** @brief Order-preserving uint32 key for IEEE-754 finite FP32 (larger float -> larger key, -0.0 == +0.0). */
    [[nodiscard]] inline std::uint32_t floatToOrderedKey(float x) noexcept
    {
        const std::uint32_t raw = std::bit_cast<std::uint32_t>(x);
        const std::uint32_t u = (raw == 0x80000000u) ? 0u : raw;
        return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    }

    /** @brief Candidate pair `(ordered_key, id)` for exact L1d-resident radix compaction. */
    struct DeepSelectEntry
    {
        std::uint32_t key = 0u;
        std::int32_t id = 0;
    };

    namespace detail
    {
        [[nodiscard]] inline bool betterEntry(const DeepSelectEntry &a, const DeepSelectEntry &b) noexcept
        {
            return a.key > b.key || (a.key == b.key && a.id < b.id);
        }

        /** @brief Greatest common divisor for deterministic coprime block stride. */
        [[nodiscard]] inline int gcdInt(int a, int b) noexcept
        {
            while (b != 0)
            {
                const int t = a % b;
                a = b;
                b = t;
            }
            return a;
        }

        /** @brief Choose a deterministic golden-ratio coprime stride for visiting @p n_blocks blocks. */
        [[nodiscard]] inline int coprimeBlockStride(int n_blocks) noexcept
        {
            if (n_blocks <= 2)
                return 1;
            int stride = static_cast<int>(static_cast<std::int64_t>(n_blocks) * 618033989LL / 1000000000LL);
            if (stride < 1)
                stride = 1;
            if (stride >= n_blocks)
                stride = n_blocks - 1;
            while (gcdInt(stride, n_blocks) != 1)
            {
                ++stride;
                if (stride >= n_blocks)
                    stride = 1;
            }
            return stride;
        }

        /**
         * @brief Compact `buf[0..count)` in-place down to the exact top `topK` entries
         *        using 8-bit MSB radix threshold finding + exact ascending-ID tie resolution.
         * @param buf Candidate buffer (at least `count` entries).
         * @param scratch Temporary buffer (at least `count` entries, caller-owned/reused).
         * @param count Current candidate count (`count > topK`).
         * @param topK Target retained count (`topK > 0`).
         * @param out_thresh_key Updated exact k-th largest ordered key.
         * @param out_thresh_id Updated exact k-th largest tie-break ID.
         */
        inline void compactCandidatesRadix(
            DeepSelectEntry *buf,
            DeepSelectEntry *scratch,
            int count,
            int topK,
            std::uint32_t &out_thresh_key,
            std::int32_t &out_thresh_id) noexcept
        {
            // Fast small-buffer path: `std::nth_element` runs entirely inside L1d in ~O(count).
            if (count <= 4096)
            {
                // For moderate L1d candidate buffers (typical DeepSelect: topK + B2 + B <= 4096),
                // a 1-pass 11-bit top-radix prefilter skips sorting low keys when topK is small,
                // or direct radix-select finds the exact cutoff key without full sort.
                std::uint32_t prefix = 0u;
                std::uint32_t prefix_mask = 0u;
                int remaining = topK;
                std::array<int, 256> hist{};
                for (int shift = 24; shift >= 0; shift -= 8)
                {
                    hist.fill(0);
                    for (int i = 0; i < count; ++i)
                    {
                        const std::uint32_t k = buf[i].key;
                        if ((k & prefix_mask) == prefix)
                            ++hist[(k >> shift) & 0xFFu];
                    }
                    int digit = 255;
                    for (; digit >= 0; --digit)
                    {
                        if (hist[static_cast<std::size_t>(digit)] >= remaining)
                            break;
                        remaining -= hist[static_cast<std::size_t>(digit)];
                    }
                    if (digit < 0)
                        digit = 0;
                    prefix |= (static_cast<std::uint32_t>(digit) << shift);
                    prefix_mask |= (0xFFu << shift);
                    if (hist[static_cast<std::size_t>(digit)] == remaining)
                        break;
                }

                // Partition into strictly-above-cutoff and equal-to-cutoff.
                // Cutoff key is `prefix` (if terminated early on exact bucket, any key with
                // `(k & prefix_mask) == prefix` is included; otherwise exact `k == prefix`).
                const bool exact_key_cutoff = (prefix_mask == 0xFFFFFFFFu);
                int dst_above = 0;
                int dst_eq = 0;
                if (exact_key_cutoff)
                {
                    for (int i = 0; i < count; ++i)
                    {
                        if (buf[i].key > prefix)
                            scratch[dst_above++] = buf[i];
                    }
                    const int need_eq = topK - dst_above;
                    if (need_eq > 0)
                    {
                        // Collect exact-cutoff ties into `buf[0..dst_eq)`, select `need_eq` smallest IDs.
                        for (int i = 0; i < count; ++i)
                        {
                            if (buf[i].key == prefix)
                                buf[dst_eq++] = buf[i];
                        }
                        if (dst_eq > need_eq)
                        {
                            std::nth_element(
                                buf, buf + need_eq, buf + dst_eq,
                                [](const DeepSelectEntry &a, const DeepSelectEntry &b) noexcept { return a.id < b.id; });
                        }
                        const int take = std::min(need_eq, dst_eq);
                        std::int32_t max_taken_id = std::numeric_limits<std::int32_t>::min();
                        for (int i = 0; i < take; ++i)
                        {
                            scratch[dst_above + i] = buf[i];
                            if (buf[i].id > max_taken_id)
                                max_taken_id = buf[i].id;
                        }
                        out_thresh_key = prefix;
                        out_thresh_id = max_taken_id;
                    }
                    else
                    {
                        // Exactly topK strictly above `prefix` (shouldn't happen when remaining > 0, guard anyway).
                        std::uint32_t min_k = std::numeric_limits<std::uint32_t>::max();
                        std::int32_t worst_id = std::numeric_limits<std::int32_t>::min();
                        for (int i = 0; i < topK; ++i)
                        {
                            if (scratch[i].key < min_k ||
                                (scratch[i].key == min_k && scratch[i].id > worst_id))
                            {
                                min_k = scratch[i].key;
                                worst_id = scratch[i].id;
                            }
                        }
                        out_thresh_key = min_k;
                        out_thresh_id = worst_id;
                    }
                    std::memcpy(buf, scratch, static_cast<std::size_t>(topK) * sizeof(DeepSelectEntry));
                    return;
                }
                else
                {
                    // Exact whole-bucket termination: every key >= prefix (with prefix's low bits = 0) wins!
                    std::uint32_t min_k = std::numeric_limits<std::uint32_t>::max();
                    std::int32_t worst_id = std::numeric_limits<std::int32_t>::min();
                    for (int i = 0; i < count; ++i)
                    {
                        if ((buf[i].key & prefix_mask) >= prefix)
                        {
                            scratch[dst_above++] = buf[i];
                            if (buf[i].key < min_k ||
                                (buf[i].key == min_k && buf[i].id > worst_id))
                            {
                                min_k = buf[i].key;
                                worst_id = buf[i].id;
                            }
                        }
                    }
                    std::memcpy(buf, scratch, static_cast<std::size_t>(topK) * sizeof(DeepSelectEntry));
                    out_thresh_key = min_k;
                    out_thresh_id = worst_id;
                    return;
                }
            }

            // Large candidate fallback (> 4096): exact std::nth_element.
            std::nth_element(buf, buf + topK, buf + count, betterEntry);
            std::uint32_t min_k = std::numeric_limits<std::uint32_t>::max();
            std::int32_t worst_id = std::numeric_limits<std::int32_t>::min();
            for (int i = 0; i < topK; ++i)
            {
                if (buf[i].key < min_k || (buf[i].key == min_k && buf[i].id > worst_id))
                {
                    min_k = buf[i].key;
                    worst_id = buf[i].id;
                }
            }
            out_thresh_key = min_k;
            out_thresh_id = worst_id;
        }

        /**
         * @brief Filter contiguous score block `scores[0..len)` against `(thresh_f, thresh_key, thresh_id)`
         *        using AVX-512 / AVX2 bitmask scanning, appending passing entries to `cand[cand_count++]`.
         */
        inline void filterBlockSIMD(
            ISALevel isa,
            const float *scores,
            int base_id,
            int len,
            float thresh_f,
            std::uint32_t thresh_key,
            std::int32_t thresh_id,
            DeepSelectEntry *cand,
            int &cand_count) noexcept
        {
            int i = 0;
#if defined(__AVX512F__)
            if (isa >= ISALevel::AVX512)
            {
                const __m512 vt = _mm512_set1_ps(thresh_f);
                for (; i + 16 <= len; i += 16)
                {
                    const __m512 v = _mm512_loadu_ps(scores + i);
                    // _CMP_GE_OQ catches strictly greater AND equal-score tie candidates.
                    std::uint32_t mask = static_cast<std::uint32_t>(_mm512_cmp_ps_mask(v, vt, _CMP_GE_OQ));
                    while (mask != 0u)
                    {
                        const int lane = std::countr_zero(mask);
                        mask &= (mask - 1u);
                        const int id = base_id + i + lane;
                        const std::uint32_t key = floatToOrderedKey(scores[i + lane]);
                        if (key > thresh_key || (key == thresh_key && id < thresh_id))
                            cand[cand_count++] = DeepSelectEntry{key, id};
                    }
                }
            }
            else
#endif
#if defined(__AVX2__)
            if (isa >= ISALevel::AVX2)
            {
                const __m256 vt = _mm256_set1_ps(thresh_f);
                for (; i + 8 <= len; i += 8)
                {
                    const __m256 v = _mm256_loadu_ps(scores + i);
                    const __m256 cmp = _mm256_cmp_ps(v, vt, _CMP_GE_OQ);
                    std::uint32_t mask = static_cast<std::uint32_t>(_mm256_movemask_ps(cmp));
                    while (mask != 0u)
                    {
                        const int lane = std::countr_zero(mask);
                        mask &= (mask - 1u);
                        const int id = base_id + i + lane;
                        const std::uint32_t key = floatToOrderedKey(scores[i + lane]);
                        if (key > thresh_key || (key == thresh_key && id < thresh_id))
                            cand[cand_count++] = DeepSelectEntry{key, id};
                    }
                }
            }
#endif
            (void)isa;
            for (; i < len; ++i)
            {
                const float s = scores[i];
                if (s >= thresh_f)
                {
                    const int id = base_id + i;
                    const std::uint32_t key = floatToOrderedKey(s);
                    if (key > thresh_key || (key == thresh_key && id < thresh_id))
                        cand[cand_count++] = DeepSelectEntry{key, id};
                }
            }
        }
    } // namespace detail

    /**
     * @brief Reusable per-thread L1d/L2-resident workspace for DeepSelect Top-K (zero per-call allocs).
     *
     * Supports both one-shot selection over an existing score array (`selectFromScores`) and
     * fused streaming selection (`reset` + repeated `pushBlock` + `finish`) where scores never
     * need to be materialized in an `O(L)` array.
     */
    class DeepSelectWorkspace
    {
    public:
        void ensure(int topK, int block_b, int b2)
        {
            const std::size_t need = static_cast<std::size_t>(topK) +
                                     static_cast<std::size_t>(block_b) +
                                     static_cast<std::size_t>(b2) + 64u;
            if (cand_.size() < need)
            {
                cand_.resize(need);
                scratch_.resize(need);
            }
        }

        /** @brief Reset for streaming mode (`pushBlock` + `finish`). */
        void resetStreaming(int topK, int block_b = 1024, int b2 = 1024)
        {
            top_k_ = topK;
            block_b_ = std::max(block_b, 64);
            b2_ = std::max(b2, 256);
            ensure(top_k_, block_b_, b2_);
            cand_count_ = 0;
            has_threshold_ = false;
            thresh_f_ = -std::numeric_limits<float>::infinity();
            thresh_key_ = 0u;
            thresh_id_ = std::numeric_limits<std::int32_t>::max();
        }

        /** @brief Stream one contiguous block of scores `scores[0..len)` at logical IDs `base_id..base_id+len-1`. */
        void pushBlock(ISALevel isa, const float *scores, int base_id, int len)
        {
            if (len <= 0 || top_k_ <= 0)
                return;
            // Ensure capacity if caller pushes a larger block than `block_b_`.
            const std::size_t need = static_cast<std::size_t>(cand_count_) + static_cast<std::size_t>(len) + 16u;
            if (cand_.size() < need)
            {
                cand_.resize(need);
                scratch_.resize(need);
            }
            if (!has_threshold_)
            {
                for (int i = 0; i < len; ++i)
                    cand_[static_cast<std::size_t>(cand_count_++)] =
                        DeepSelectEntry{floatToOrderedKey(scores[i]), base_id + i};
                if (cand_count_ >= top_k_ + b2_)
                    compactNow();
                return;
            }
            detail::filterBlockSIMD(
                isa, scores, base_id, len, thresh_f_, thresh_key_, thresh_id_, cand_.data(), cand_count_);
            if (cand_count_ >= top_k_ + b2_)
                compactNow();
        }

        /** @brief Finalize streaming Top-K: write ascending winning IDs to `selected[0..topK)`, `-1` padded. */
        void finishStreaming(std::int32_t *selected) noexcept
        {
            if (cand_count_ > top_k_)
                compactNow();
            const int keep = std::min(cand_count_, top_k_);
            for (int i = 0; i < keep; ++i)
                selected[i] = cand_[static_cast<std::size_t>(i)].id;
            std::sort(selected, selected + keep);
            for (int i = keep; i < top_k_; ++i)
                selected[i] = -1;
        }

        /**
         * @brief Exact 0-ULP DeepSelect Top-K over `scores[0..visible)`.
         *
         * Writes `min(topK, visible)` winning indices sorted in ascending order to `selected`,
         * padding remaining slots `[visible, topK)` with `-1`.
         */
        void selectFromScores(
            ISALevel isa,
            const float *scores,
            int visible,
            int topK,
            std::int32_t *selected,
            const AttentionCacheTilingPlan &plan = computeAttentionCacheTilingPlan(128))
        {
            if (topK <= 0)
                return;
            const int keep = std::min(visible, topK);
            if (visible <= topK)
            {
                for (int i = 0; i < keep; ++i)
                    selected[i] = i;
                for (int i = keep; i < topK; ++i)
                    selected[i] = -1;
                return;
            }

            const int B = plan.deepselect_block_b;
            const int B2 = plan.deepselect_b2;
            ensure(topK, B, B2);

            // Fast small-N path: when `visible <= topK + B2`, one direct L1d radix compaction suffices.
            if (visible <= topK + B2)
            {
                if (cand_.size() < static_cast<std::size_t>(visible))
                {
                    cand_.resize(static_cast<std::size_t>(visible));
                    scratch_.resize(static_cast<std::size_t>(visible));
                }
                for (int i = 0; i < visible; ++i)
                    cand_[static_cast<std::size_t>(i)] = DeepSelectEntry{floatToOrderedKey(scores[i]), i};
                std::uint32_t tk = 0u;
                std::int32_t tid = 0;
                detail::compactCandidatesRadix(cand_.data(), scratch_.data(), visible, topK, tk, tid);
                for (int i = 0; i < topK; ++i)
                    selected[i] = cand_[static_cast<std::size_t>(i)].id;
                std::sort(selected, selected + topK);
                return;
            }

            // Full DeepSelect Scan-Filter-Compact with deterministic coprime block permutation
            // anchored at the most recent tail block (so T initializes tight immediately!).
            const int n_blocks = (visible + B - 1) / B;
            const int stride = detail::coprimeBlockStride(n_blocks);
            top_k_ = topK;
            block_b_ = B;
            b2_ = B2;
            cand_count_ = 0;
            has_threshold_ = false;
            thresh_f_ = -std::numeric_limits<float>::infinity();
            thresh_key_ = 0u;
            thresh_id_ = std::numeric_limits<std::int32_t>::max();

            int blk = n_blocks - 1; // Start with the most recent tail block!
            for (int step = 0; step < n_blocks; ++step)
            {
                const int lo = blk * B;
                const int len = std::min(B, visible - lo);
                if (!has_threshold_)
                {
                    for (int i = 0; i < len; ++i)
                        cand_[static_cast<std::size_t>(cand_count_++)] =
                            DeepSelectEntry{floatToOrderedKey(scores[lo + i]), lo + i};
                    // Trigger first compaction as soon as we have >= topK + B2/2 items so T tightens early!
                    if (cand_count_ >= topK + (B2 / 2))
                        compactNow();
                }
                else
                {
                    detail::filterBlockSIMD(
                        isa, scores + lo, lo, len, thresh_f_, thresh_key_, thresh_id_, cand_.data(), cand_count_);
                    if (cand_count_ >= topK + B2)
                        compactNow();
                }
                blk -= stride;
                if (blk < 0)
                    blk += n_blocks;
            }

            finishStreaming(selected);
        }

    private:
        void compactNow() noexcept
        {
            detail::compactCandidatesRadix(
                cand_.data(), scratch_.data(), cand_count_, top_k_, thresh_key_, thresh_id_);
            cand_count_ = top_k_;
            has_threshold_ = true;
            const std::uint32_t raw_bits = (thresh_key_ & 0x80000000u) ? (thresh_key_ ^ 0x80000000u) : ~thresh_key_;
            thresh_f_ = std::bit_cast<float>(raw_bits);
        }

        std::vector<DeepSelectEntry> cand_;
        std::vector<DeepSelectEntry> scratch_;
        int top_k_ = 0;
        int block_b_ = 1024;
        int b2_ = 1024;
        int cand_count_ = 0;
        bool has_threshold_ = false;
        float thresh_f_ = -std::numeric_limits<float>::infinity();
        std::uint32_t thresh_key_ = 0u;
        std::int32_t thresh_id_ = std::numeric_limits<std::int32_t>::max();
    };

    /** @brief Convenience one-shot DeepSelect Top-K using thread-local reusable workspace. */
    inline void deepSelectTopK(
        ISALevel isa,
        const float *scores,
        int visible,
        int topK,
        std::int32_t *selected)
    {
        thread_local DeepSelectWorkspace tl_ws;
        tl_ws.selectFromScores(isa, scores, visible, topK, selected);
    }

} // namespace llaminar2::cpu::tiled_attention
