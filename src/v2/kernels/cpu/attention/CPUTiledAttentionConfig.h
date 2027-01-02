/**
 * @file CPUTiledAttentionConfig.h
 * @brief Runtime cache-adaptive tiling planner for 3-ISA (AMX, AVX-512, AVX2) CPU attention & indexers.
 *
 * All tile dimensions (`bk_bf16`, `bk_fp32`, `q_band_rows`, `bk_int8`, `deepselect_block_b`,
 * `prefetch_dist`) are derived strictly at runtime from the host CPU's detected L1d / L2 / L3
 * cache hierarchy via `cpu_cache_observation()` / `cpu_l*_cache_size()`, never hardcoded to a
 * single microarchitecture.
 *
 * Zero x86/ARM SIMD intrinsics in this header — compiles cleanly on all hosts and targets.
 */
#pragma once

#include "utils/CPUFeatures.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cpu::tiled_attention
{
    /** @brief Detected per-core private cache sizes (bytes) with conservative defaults. */
    struct DetectedAttentionCaches
    {
        std::size_t l1d_bytes = 32u * 1024u;
        std::size_t l2_bytes = 512u * 1024u;
        std::size_t l3_bytes = 16u * 1024u * 1024u;
    };

    /** @brief Query per-core L1d / L2 / L3 capacities once from CPUID / sysfs observation. */
    [[nodiscard]] inline DetectedAttentionCaches detectedAttentionCaches() noexcept
    {
        static const DetectedAttentionCaches cached = []() noexcept {
            DetectedAttentionCaches out{};
            const auto &obs = cpu_cache_observation();
            const std::size_t l1 = obs.private_l1d_bytes ? static_cast<std::size_t>(obs.private_l1d_bytes)
                                                         : static_cast<std::size_t>(cpu_l1_cache_size());
            const std::size_t l2 = obs.private_l2_bytes ? static_cast<std::size_t>(obs.private_l2_bytes)
                                                        : static_cast<std::size_t>(cpu_l2_cache_size());
            const std::size_t l3 = obs.shared_l3_bytes ? static_cast<std::size_t>(obs.shared_l3_bytes)
                                                       : static_cast<std::size_t>(cpu_l3_cache_size());
            if (l1 >= 16u * 1024u)
                out.l1d_bytes = l1;
            if (l2 >= 128u * 1024u)
                out.l2_bytes = l2;
            if (l3 >= 1024u * 1024u)
                out.l3_bytes = l3;
            return out;
        }();
        return cached;
    }

    /** @brief Runtime cache-adaptive blocking geometry for a given head dimension & ISA. */
    struct AttentionCacheTilingPlan
    {
        int bk_bf16 = 64;             ///< AMX BF16 KV tile width (multiple of 32, fits K+V BF16 in L2, active panel in L1d).
        int bk_fp32 = 32;             ///< AVX-512 / AVX2 FP32 KV tile width (multiple of 16, L1d/L2 resident).
        int q_band_rows_amx = 128;    ///< Stacked query row band (R * G) per L2 KV sweep on AMX (multiple of 32).
        int q_band_rows_avx512 = 48;  ///< Stacked query row band per L2 KV sweep on AVX-512 (multiple of 6).
        int q_band_rows_avx2 = 32;    ///< Stacked query row band per L2 KV sweep on AVX2 (multiple of 4).
        int bk_int8 = 128;            ///< Key tile width for 0-ULP INT8 indexers (multiple of 32, L1d resident).
        int deepselect_block_b = 1024;///< DeepSelect scan block size (contiguous L1d read window).
        int deepselect_b2 = 1024;     ///< DeepSelect candidate compaction hysteresis window.
        int prefetch_keys = 4;        ///< Software prefetch lookahead in keys.
    };

    /**
     * @brief Compute cache-adaptive attention tiling parameters for head dimension @p head_dim.
     * @param head_dim Attention head dimension (e.g., 64, 128, 256, 512).
     * @param shared_kv True when K == V (e.g., DeepSeek-V4 single-latent MQA), halving KV tile footprint.
     * @param caches Detected host cache hierarchy (defaults to `detectedAttentionCaches()`).
     */
    [[nodiscard]] inline AttentionCacheTilingPlan computeAttentionCacheTilingPlan(
        int head_dim,
        bool shared_kv = false,
        DetectedAttentionCaches caches = detectedAttentionCaches()) noexcept
    {
        AttentionCacheTilingPlan plan{};
        const std::size_t d = static_cast<std::size_t>(std::max(head_dim, 32));
        const std::size_t kv_copies = shared_kv ? 1u : 2u;

        // 1. AMX BF16 KV tile width BK (multiple of 32):
        //    Keep K_vnni2 + V_vnni2 (or shared KV) <= 25% of L2 AND <= 2x L1d so streaming stays
        //    L1d/L2-hot without evicting stacked Q/O accumulators.
        {
            const std::size_t bytes_per_key_bf16 = kv_copies * d * sizeof(std::uint16_t);
            const std::size_t budget = std::min(caches.l2_bytes / 4u, caches.l1d_bytes * 2u);
            const int raw_bk = static_cast<int>(budget / std::max<std::size_t>(bytes_per_key_bf16, 1u));
            const int aligned_bk = (raw_bk / 32) * 32;
            plan.bk_bf16 = std::clamp(aligned_bk, 32, 128);
        }

        // 2. AMX stacked query band `q_band_rows_amx` (multiple of 32):
        //    Working set in L2 = Q_bf16[Mq, D] + O_fp32[Mq, D] + S_fp32[Mq, BK] + P_bf16[Mq, BK].
        //    Keep <= 50% of private L2 so KV tiles + Q/O/S never spill to L3/DRAM!
        {
            const std::size_t bk = static_cast<std::size_t>(plan.bk_bf16);
            const std::size_t bytes_per_qrow =
                d * (sizeof(std::uint16_t) + sizeof(float)) +
                bk * (sizeof(float) + sizeof(std::uint16_t));
            const std::size_t l2_budget = caches.l2_bytes / 2u;
            const int raw_mq = static_cast<int>(l2_budget / std::max<std::size_t>(bytes_per_qrow, 1u));
            const int aligned_mq = (raw_mq / 32) * 32;
            plan.q_band_rows_amx = std::clamp(aligned_mq, 32, 256);
        }

        // 3. AVX-512 & AVX2 FP32 KV tile width BK (multiple of 16):
        //    Keep one active FP32 K-or-V tile <= 75% of private L1d (single stream active per phase).
        {
            const std::size_t bytes_per_key_fp32 = d * sizeof(float);
            const std::size_t l1_budget = (caches.l1d_bytes * 3u) / 4u;
            const int raw_bk = static_cast<int>(l1_budget / std::max<std::size_t>(bytes_per_key_fp32, 1u));
            const int aligned_bk = (raw_bk / 16) * 16;
            plan.bk_fp32 = std::clamp(aligned_bk, 16, 64);
        }

        // 4. AVX-512 & AVX2 stacked query bands (keep Q + O + S strictly inside 45% of private L2):
        {
            const std::size_t bk = static_cast<std::size_t>(plan.bk_fp32);
            const std::size_t bytes_per_qrow = (2u * d + bk) * sizeof(float);
            const std::size_t l2_budget = (caches.l2_bytes * 45u) / 100u;
            const int raw_mq = static_cast<int>(l2_budget / std::max<std::size_t>(bytes_per_qrow, 1u));
            plan.q_band_rows_avx512 = std::clamp((raw_mq / 6) * 6, 12, 192);
            plan.q_band_rows_avx2 = std::clamp((raw_mq / 4) * 4, 8, 128);
        }

        // 5. Exact 0-ULP INT8 indexer key tile width BK (multiple of 32):
        //    Keep unpacked int8 K tile [BK, D] + scales <= 50% of L1d.
        {
            const std::size_t bytes_per_key_i8 = d + 16u;
            const std::size_t l1_budget = caches.l1d_bytes / 2u;
            const int raw_bk = static_cast<int>(l1_budget / std::max<std::size_t>(bytes_per_key_i8, 1u));
            const int aligned_bk = (raw_bk / 32) * 32;
            plan.bk_int8 = std::clamp(aligned_bk, 32, 256);
        }

        // 6. DeepSelect scan window B (keep B FP32 scores <= L1d / 6, clamped [512, 2048]):
        {
            const std::size_t raw_b = (caches.l1d_bytes / 6u) / sizeof(float);
            int b = 512;
            while (static_cast<std::size_t>(b * 2) <= raw_b && b < 2048)
                b *= 2;
            plan.deepselect_block_b = b;
            plan.deepselect_b2 = b;
        }

        plan.prefetch_keys = (d >= 256u) ? 2 : 4;
        return plan;
    }

    /** @brief Bounded query-slab rows (DeepInfer `compute_chunk_size`) keeping indexer scores in L2/L3. */
    [[nodiscard]] inline int computeIndexerQueryChunkRows(
        int total_rows,
        int visible_keys,
        DetectedAttentionCaches caches = detectedAttentionCaches()) noexcept
    {
        if (total_rows <= 0)
            return 0;
        if (visible_keys <= 0)
            return total_rows;
        const std::size_t row_bytes = static_cast<std::size_t>(visible_keys) * sizeof(float);
        const std::size_t target_bytes = std::max<std::size_t>(caches.l2_bytes, 1024u * 1024u);
        const int max_rows = std::max(1, static_cast<int>(target_bytes / std::max<std::size_t>(row_bytes, 1u)));
        return std::min(total_rows, std::clamp((max_rows / 16) * 16, 16, 256));
    }

} // namespace llaminar2::cpu::tiled_attention
