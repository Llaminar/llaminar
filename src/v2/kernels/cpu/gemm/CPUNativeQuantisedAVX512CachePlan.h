/**
 * @file CPUNativeQuantisedAVX512CachePlan.h
 * @brief Portable runtime L1d/L2/L3/SMT cache-adaptive tiling, NT-store gating,
 *        and decode prefetch planner for AVX-512 (no-AMX) NativeQuantised kernels.
 *
 * All tiling dimensions (`k_slice_depth`, `outer_band_rows`, `l2_task_band_rows`,
 * `prefetch_blocks`, `nt_store_threshold_bytes`, and M=1 decode prefetch lookahead) are
 * computed at runtime from the host CPU's detected cache hierarchy and SMT topology,
 * never hardcoded to any single microarchitecture.
 *
 * Strictly AVX-512F/BW/DQ/VL/VNNI safe — contains zero AMX instructions or types.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <omp.h>

#include "utils/CPUFeatures.h"

namespace llaminar2::cpu::native_quantised::avx512_cache_plan
{
    inline constexpr int kPanelChunkColsAVX512 = 64;
    inline constexpr int kMaxPanelDepthAVX512 = 24;
    inline constexpr int kMaxExtraPanelDepthAVX512 = 16;
    inline constexpr int kMaxOuterBandAVX512 = 192;

    /** @brief Runtime-observed per-core L1d/L2, shared L3, and SMT sharing factor. */
    struct DetectedCacheSizesAVX512
    {
        size_t l1d_bytes = 0;
        size_t l2_bytes = 0;
        size_t l3_bytes = 0;
        uint32_t smt_threads = 1;
    };

    /** @brief Portable AVX-512 cache tiling parameters derived purely from detected cache sizes. */
    struct AVX512CacheTilingPlan
    {
        int k_slice_depth = 16;              ///< Blocks unpacked per 1-half (32-col) L1d panel (multiple of 8, in [8, 24])
        int outer_band_rows = 108;           ///< Rows sharing one 1-half weight unpack (L1d+L2 bounded, multiple of 6, in [12, 192])
        int l2_task_band_rows = 126;         ///< OpenMP task row band keeping A_q8 + aux in L2 (multiple of 6, in [12, 512])
        int prefetch_blocks = 2;             ///< Software prefetch lookahead in 32-element K blocks
        size_t nt_store_threshold_bytes = 0; ///< Output byte threshold above which `_mm512_stream_ps` is enabled
    };

    /**
     * @brief Observe the executing host's L1d, L2, L3 capacities and SMT sharing at runtime.
     *
     * Queries CPUID deterministic cache geometry (`cpu_cache_observation()`) first, falling
     * back to `cpu_l1/l2/l3_cache_size()`. Conservative floors (32 KiB / 512 KiB / 8 MiB)
     * apply only if all OS/CPUID queries return zero.
     */
    [[nodiscard]] inline const DetectedCacheSizesAVX512 &detectedCacheSizesAVX512() noexcept
    {
        static const DetectedCacheSizesAVX512 sizes = []() noexcept -> DetectedCacheSizesAVX512 {
            const auto &obs = cpu_cache_observation();
            const size_t l1 = obs.private_l1d_bytes ? static_cast<size_t>(obs.private_l1d_bytes)
                                                    : static_cast<size_t>(cpu_l1_cache_size());
            const size_t l2 = obs.private_l2_bytes ? static_cast<size_t>(obs.private_l2_bytes)
                                                   : static_cast<size_t>(cpu_l2_cache_size());
            const size_t l3 = obs.shared_l3_bytes ? static_cast<size_t>(obs.shared_l3_bytes)
                                                  : static_cast<size_t>(cpu_l3_cache_size());
            uint32_t smt = 1u;
#if defined(__x86_64__) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
            const uint32_t max_leaf = llaminar2::detail::max_basic_cpuid_leaf();
            for (const uint32_t leaf : {0x1Fu, 0x0Bu})
            {
                if (max_leaf < leaf)
                    continue;
                for (uint32_t sub = 0; sub < 32; ++sub)
                {
                    uint32_t regs[4]{};
                    llaminar2::cpuid(leaf, sub, regs);
                    const uint32_t kind = (regs[2] >> 8) & 0xFFu;
                    const uint32_t logical_at_level = regs[1] & 0xFFFFu;
                    if (kind == 0u || logical_at_level == 0u)
                        break;
                    if (kind == 1u)
                    {
                        smt = std::clamp<uint32_t>(logical_at_level, 1u, 4u);
                        break;
                    }
                }
                if (smt > 1u)
                    break;
            }
#endif
            return {
                l1 > 0 ? l1 : size_t{32u * 1024u},
                l2 > 0 ? l2 : size_t{512u * 1024u},
                l3 > 0 ? l3 : size_t{8u * 1024u * 1024u},
                smt,
            };
        }();
        return sizes;
    }

    /**
     * @brief True when the active OpenMP team exceeds the detected physical core count,
     *        meaning SMT sibling threads contend for private L1d and L2 caches.
     */
    [[nodiscard]] inline bool isAVX512SmtContended() noexcept
    {
        const auto &c = detectedCacheSizesAVX512();
        if (c.smt_threads <= 1u)
            return false;
        static const uint32_t phys_cores = []() noexcept -> uint32_t {
            const int max_procs = omp_get_num_procs();
            const uint32_t smt = std::max<uint32_t>(1u, detectedCacheSizesAVX512().smt_threads);
            const uint32_t est = (max_procs > 0) ? std::max<uint32_t>(1u, static_cast<uint32_t>(max_procs) / smt) : 1u;
            return est;
        }();
        const int active_threads = omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads();
        return active_threads > static_cast<int>(phys_cores);
    }

    /**
     * @brief Compute an optimal, L1d/L2/L3-bounded AVX-512 panel tiling plan from runtime cache geometry.
     *
     * Pure deterministic function (zero global/hardware side effects) so unit tests can verify
     * exact adaptation across diverse AVX-512 microarchitectures (Skylake-X / Cascade Lake
     * 32K/1M/32M, Zen 4 32K/1M/32M, Ice Lake 48K/1.25M/48M, Sapphire/Emerald Rapids
     * 48K/2M/260M, Granite Rapids 64K/2M/504M, and SMT-1 vs SMT-2 sharing).
     *
     * Because the AVX-512 panel engine packs ONE 32-column half at a time (`panel_h[k_slice_depth]`),
     * L1d holds only 1 half of weights (`10–30 KiB`) + 32 columns of output (`outer_band * 128 B`,
     * 2x smaller than a full 64-col buffer) + active 6-row A_q8 slice (`~3–6 KiB`), while private
     * L2 holds `outer_band * k_blocks * 40 B` of quantized activations across both halves.
     */
    [[nodiscard]] inline constexpr AVX512CacheTilingPlan computeAVX512CacheTilingPlan(
        const DetectedCacheSizesAVX512 &cache,
        int k_blocks,
        bool is_dual_scale,
        bool is_extra_panel_block,
        bool smt_contended = false) noexcept
    {
        const size_t raw_l1 = cache.l1d_bytes > 0 ? cache.l1d_bytes : size_t{32u * 1024u};
        const size_t raw_l2 = cache.l2_bytes > 0 ? cache.l2_bytes : size_t{512u * 1024u};
        const size_t raw_l3 = cache.l3_bytes > 0 ? cache.l3_bytes : size_t{8u * 1024u * 1024u};
        const uint32_t active_smt = (smt_contended && cache.smt_threads > 1u) ? cache.smt_threads : 1u;
        const size_t eff_l1 = std::max<size_t>(size_t{16u * 1024u}, raw_l1 / active_smt);
        const size_t eff_l2 = std::max<size_t>(size_t{256u * 1024u}, raw_l2 / active_smt);

        // 1. 1-half (32-col) K-slice depth aligned to 8-block superblocks.
        //    - SingleScale / DualScale (1280 B/blk): ~46% eff L1d -> 8 (<=32K), 16 (48K), 24 (64K).
        //    - Extra blocks (Q2_K 1536 B/blk): capped at kMaxExtraPanelDepthAVX512 (16) -> 8 (<=32K), 16 (48-64K).
        const size_t bytes_per_blk = is_extra_panel_block
            ? size_t{1536u}
            : (is_dual_scale ? size_t{1280u} : size_t{1280u});
        const int max_depth = is_extra_panel_block ? kMaxExtraPanelDepthAVX512 : kMaxPanelDepthAVX512;
        const size_t l1_panel_budget = (eff_l1 * 48u) / 100u;
        const int raw_depth = static_cast<int>(l1_panel_budget / bytes_per_blk);
        const int aligned_depth = (raw_depth / 8) * 8;
        const int k_slice_depth = std::clamp(aligned_depth, 8, max_depth);

        // 2. Outer row band (aligned to 6 for the 6-row x 2-ZMM AVX-512 microkernel):
        //    - L1d bound: 1 half of active output (`outer_band * 32 * 4 B = outer_band * 128 B`) <= 30% eff L1d.
        //    - L2 bound: full-K activations + aux (`outer_band * k_blocks * 40 B`) <= 40% eff L2.
        const size_t l1_out_budget = (eff_l1 * 30u) / 100u;
        const int l1_rows = static_cast<int>(l1_out_budget / (32u * sizeof(float)));
        const size_t safe_kb = static_cast<size_t>(k_blocks > 0 ? k_blocks : 1);
        const size_t act_bytes_per_row = safe_kb * 40u + size_t{kPanelChunkColsAVX512 * sizeof(float)};
        const size_t l2_act_budget = (eff_l2 * 40u) / 100u;
        const int l2_rows = static_cast<int>(l2_act_budget / act_bytes_per_row);
        const int outer_band_rows = std::clamp((std::min(l1_rows, l2_rows) / 6) * 6, 12, kMaxOuterBandAVX512);

        // 3. OpenMP task row band (aligned to 6): keeps task activation working set inside ~35% eff L2.
        const size_t l2_task_budget = (eff_l2 * 35u) / 100u;
        const int l2_task_rows = static_cast<int>(l2_task_budget / (safe_kb * 40u));
        const int l2_task_band_rows = std::clamp((l2_task_rows / 6) * 6, 12, 512);

        // 4. Software prefetch lookahead scaled by private L2 capacity.
        const int prefetch_blocks = (eff_l2 >= size_t{1536u * 1024u}) ? 3
                                  : (eff_l2 >= size_t{768u * 1024u})  ? 2
                                                                      : 1;

        // 5. Non-temporal streaming store threshold gated by shared L3 capacity.
        const size_t nt_store_threshold_bytes = std::max<size_t>(size_t{2u * 1024u * 1024u}, raw_l3 / 2u);

        return AVX512CacheTilingPlan{
            .k_slice_depth = k_slice_depth,
            .outer_band_rows = outer_band_rows,
            .l2_task_band_rows = l2_task_band_rows,
            .prefetch_blocks = prefetch_blocks,
            .nt_store_threshold_bytes = nt_store_threshold_bytes,
        };
    }

    /** @brief Dual-distance L2 (T1) + L1 (T0) cold-DRAM panel-unpack prefetch lookahead (in K blocks). */
    struct PanelStreamPrefetchAVX512
    {
        int l2_blocks = 0; ///< Far-horizon `_MM_HINT_T1` lookahead into private L2 (0 = disabled on tiny L2)
        int l1_blocks = 3; ///< Near-horizon `_MM_HINT_T0` lookahead into L1d
    };

    /**
     * @brief Compute cache-adaptive dual-distance L2 (`T1`) + L1 (`T0`) lookahead for cold-DRAM
     *        weight panel unpacking (e.g., high-entropy MoE experts and multi-token verifiers).
     *
     * On large-L2 server cores (>= 1.5 MiB effective L2, e.g. Emerald/Sapphire/Granite Rapids),
     * targets +24 blocks (`T1`, ~14 KiB into L2) + +6 blocks (`T0`, ~3.5 KiB into L1d), hiding
     * full DDR5 miss latency (~90 ns) during compact/dual-scale unpacking. Scales down smoothly
     * on medium (768 KiB..1.5 MiB -> +12/+4) and small (<= 512 KiB -> 0/+3) L2 caches.
     */
    [[nodiscard]] inline constexpr PanelStreamPrefetchAVX512 computePanelStreamPrefetchAVX512(
        const DetectedCacheSizesAVX512 &cache,
        bool smt_contended = false) noexcept
    {
        const size_t raw_l2 = cache.l2_bytes > 0 ? cache.l2_bytes : size_t{512u * 1024u};
        const uint32_t active_smt = (smt_contended && cache.smt_threads > 1u) ? cache.smt_threads : 1u;
        const size_t eff_l2 = std::max<size_t>(size_t{256u * 1024u}, raw_l2 / active_smt);
        if (eff_l2 >= size_t{1536u * 1024u})
            return {24, 6};
        if (eff_l2 >= size_t{768u * 1024u})
            return {12, 4};
        return {0, 3};
    }

    /**
     * @brief Gate `_mm512_stream_ps` non-temporal output stores using runtime shared L3 size
     *        and 64-byte alignment of every output row's 64-column chunk.
     */
    [[nodiscard]] inline bool shouldUseNTStoreAVX512(
        int rows,
        size_t n_cols,
        const float *out_ptr) noexcept
    {
        if (!out_ptr || rows <= 0 || n_cols == 0)
            return false;
        if ((reinterpret_cast<uintptr_t>(out_ptr) & 63u) != 0u)
            return false;
        if (((n_cols * sizeof(float)) & 63u) != 0u)
            return false;
        const auto &cache = detectedCacheSizesAVX512();
        const size_t ldc_bytes = n_cols * sizeof(float);
        const size_t out_bytes = static_cast<size_t>(rows) * ldc_bytes;
        const size_t thresh = computeAVX512CacheTilingPlan(
            cache, 128, false, false, false).nt_store_threshold_bytes;
        if (out_bytes >= thresh)
            return true;
        // Wide power-of-2 / 4 KiB-multiple strides (e.g. attn_q_b N=32768 -> 128 KiB stride,
        // matching 2 MiB 16-way L2 way size) collide all rows into a single L1d/L2 set and
        // evict L2-resident prepacked activations when written with write-allocate stores.
        const size_t eff_l2 = cache.l2_bytes > 0 ? cache.l2_bytes : size_t{512u * 1024u};
        const size_t conflict_thresh = std::max<size_t>(size_t{8u * 1024u * 1024u}, eff_l2 * 8u);
        return rows >= 64 && ldc_bytes >= size_t{65536u} && ((ldc_bytes & 4095u) == 0u) &&
               out_bytes >= conflict_thresh;
    }

    /**
     * @brief Compute cache-adaptive M=1 decode software prefetch distance (in K-blocks)
     *        from detected private L2 capacity and physical block byte stride.
     *
     * Targets ~3 KiB lookahead on small L2 (<= 512 KiB), ~4 KiB on medium L2 (1 MiB),
     * and ~5 KiB on large L2 (>= 1.5 MiB), clamped to [1, 5] blocks so L1 fill buffers
     * stay productive while cold DRAM streaming hides full memory latency across all 23 codebooks.
     */
    [[nodiscard]] inline constexpr int decodePrefetchBlocksAVX512(
        size_t block_stride,
        const DetectedCacheSizesAVX512 &cache) noexcept
    {
        const size_t stride = (block_stride >= 256u) ? block_stride : size_t{256u};
        const size_t l2 = cache.l2_bytes > 0 ? cache.l2_bytes : size_t{512u * 1024u};
        const size_t target_bytes = (l2 >= size_t{1536u * 1024u}) ? size_t{5120u}
                                  : (l2 >= size_t{768u * 1024u})  ? size_t{4096u}
                                                                  : size_t{3072u};
        const int dist = static_cast<int>((target_bytes + stride / 2u) / stride);
        return std::clamp(dist, 1, 5);
    }

    /** @brief Host-cached overload of decodePrefetchBlocksAVX512(block_stride, cache). */
    [[nodiscard]] inline int decodePrefetchBlocksAVX512(size_t block_stride) noexcept
    {
        return decodePrefetchBlocksAVX512(block_stride, detectedCacheSizesAVX512());
    }

    /**
     * @brief Whether M=1 cold-DRAM weight streaming should target private L2 (`_MM_HINT_T1`)
     *        rather than L1d (`_MM_HINT_T0`), gated by detected private L2 capacity (`>= 1.5 MiB`).
     *
     * On large-L2 server cores (e.g. Emerald Rapids / Sapphire Rapids 2 MiB L2), streaming
     * `_MM_HINT_T1` ~8.5 KiB ahead avoids L1d fill-buffer contention and sustains full 4K-page
     * DRAM read peak without polluting L1d activations/scales; on smaller L2 cores (<= 1 MiB)
     * shorter `_MM_HINT_T0` lookahead avoids L2 contention.
     */
    [[nodiscard]] inline constexpr bool decodeStreamPrefetchT1AVX512(
        const DetectedCacheSizesAVX512 &cache) noexcept
    {
        return cache.l2_bytes >= size_t{1536u * 1024u};
    }

    /** @brief Host-cached overload of decodeStreamPrefetchT1AVX512(cache). */
    [[nodiscard]] inline bool decodeStreamPrefetchT1AVX512() noexcept
    {
        return decodeStreamPrefetchT1AVX512(detectedCacheSizesAVX512());
    }

    /**
     * @brief Compute cache-adaptive L2 (`_MM_HINT_T1`) streaming prefetch lookahead (in K-blocks)
     *        for M=1 cold-DRAM weight streams across all 22 NativeQuantised codebooks.
     *
     * Scales purely from detected private L2 capacity:
     * - Large L2 (`>= 1.5 MiB`, e.g. Sapphire/Emerald/Granite Rapids 2 MiB L2): ~34 KiB ahead
     *   (16 blocks for Q8_0 2176 B, 21 for Q6_K 1664 B, 30 for Q4_K 1152 B), matching peak
     *   memory-level parallelism across 4 KiB page crossings while using < 2% of L2.
     * - Medium L2 (`512 KiB .. < 1.5 MiB`, e.g. Skylake-X / Zen 4 / Ice Lake): ~8.5 KiB ahead.
     * - Small L2 (`< 512 KiB`): ~3 KiB ahead via `_MM_HINT_T0`.
     */
    [[nodiscard]] inline constexpr int decodeStreamPrefetchBlocksAVX512(
        size_t block_stride,
        const DetectedCacheSizesAVX512 &cache) noexcept
    {
        const size_t stride = (block_stride >= 256u) ? block_stride : size_t{256u};
        const size_t l2 = cache.l2_bytes > 0 ? cache.l2_bytes : size_t{512u * 1024u};
        const size_t target_bytes = (l2 >= size_t{1536u * 1024u}) ? size_t{34816u}
                                  : (l2 >= size_t{512u * 1024u})  ? size_t{8704u}
                                                                  : size_t{3072u};
        const int dist = static_cast<int>((target_bytes + stride / 2u) / stride);
        return std::clamp(dist, 1, 32);
    }

    /** @brief Host-cached overload of decodeStreamPrefetchBlocksAVX512(block_stride, cache). */
    [[nodiscard]] inline int decodeStreamPrefetchBlocksAVX512(size_t block_stride) noexcept
    {
        return decodeStreamPrefetchBlocksAVX512(block_stride, detectedCacheSizesAVX512());
    }

    /**
     * @brief Compute cache-adaptive L1d (`_MM_HINT_T0`) staging prefetch lookahead (in K-blocks)
     *        paired with `decodeStreamPrefetchBlocksAVX512` on large-L2 cores.
     *
     * Targets `~L1d / 11` bytes (clamped to `[2176, 6528]` B -> 1..4 blocks) so data staged
     * into L2 by `T1` arrives in L1d just ahead of consumption without displacing activations.
     */
    [[nodiscard]] inline constexpr int decodeStreamL1PrefetchBlocksAVX512(
        size_t block_stride,
        const DetectedCacheSizesAVX512 &cache) noexcept
    {
        const size_t stride = (block_stride >= 256u) ? block_stride : size_t{256u};
        const size_t l1 = cache.l1d_bytes > 0 ? cache.l1d_bytes : size_t{32u * 1024u};
        const size_t target_bytes = std::clamp<size_t>(l1 / 11u, size_t{2176u}, size_t{6528u});
        const int dist = static_cast<int>((target_bytes + stride / 2u) / stride);
        return std::clamp(dist, 1, 4);
    }

    /** @brief Host-cached overload of decodeStreamL1PrefetchBlocksAVX512(block_stride, cache). */
    [[nodiscard]] inline int decodeStreamL1PrefetchBlocksAVX512(size_t block_stride) noexcept
    {
        return decodeStreamL1PrefetchBlocksAVX512(block_stride, detectedCacheSizesAVX512());
    }

    /** @brief Resolve fixed-stride M=1 prefetch block pointer across current and next chunk. */
    [[nodiscard]] inline const char *resolveFixedStreamPrefetchPtrAVX512(
        const uint8_t *unit,
        const uint8_t *next_chunk_base,
        int kb,
        int kb_end,
        int blocks_per_row,
        int dist,
        size_t block_stride) noexcept
    {
        if (kb + dist < kb_end)
            return reinterpret_cast<const char *>(unit + static_cast<size_t>(dist) * block_stride);
        if (next_chunk_base != nullptr)
        {
            const int nkb = kb + dist - kb_end;
            if (nkb >= 0 && nkb < blocks_per_row)
                return reinterpret_cast<const char *>(next_chunk_base + static_cast<size_t>(nkb) * block_stride);
        }
        return nullptr;
    }

    /** @brief Resolve superblock-coded M=1 prefetch block pointer across current and next chunk. */
    template <typename Geometry>
    [[nodiscard]] inline const char *resolveSuperblockStreamPrefetchPtrAVX512(
        const uint8_t *row_base,
        const uint8_t *next_chunk_base,
        const Geometry &geometry,
        int kb,
        int kb_end,
        int blocks_per_row,
        int dist) noexcept
    {
        if (kb + dist < kb_end)
            return reinterpret_cast<const char *>(row_base + geometry.blockOffset(0, kb + dist));
        if (next_chunk_base != nullptr)
        {
            const int nkb = kb + dist - kb_end;
            if (nkb >= 0 && nkb < blocks_per_row)
                return reinterpret_cast<const char *>(next_chunk_base + geometry.blockOffset(0, nkb));
        }
        return nullptr;
    }
} // namespace llaminar2::cpu::native_quantised::avx512_cache_plan
