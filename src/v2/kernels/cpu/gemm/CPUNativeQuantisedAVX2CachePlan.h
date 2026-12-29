/**
 * @file CPUNativeQuantisedAVX2CachePlan.h
 * @brief Portable runtime L1d/L2/L3/SMT cache-adaptive tiling & decode prefetch planner
 *        and one-time gather-throughput self-probe for AVX2 NativeQuantised kernels.
 *
 * All tiling dimensions (`k_slice_depth`, `outer_band_rows`, `l2_task_band_rows`,
 * `prefetch_blocks`, `nt_store_threshold_bytes`, and M=1 decode prefetch lookahead) are
 * computed at runtime from the host CPU's detected cache hierarchy and SMT topology,
 * never hardcoded to any single microarchitecture.
 */
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <omp.h>

#include "utils/CPUFeatures.h"

#if defined(__AVX2__) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
#include <immintrin.h>
#endif

namespace llaminar2::cpu::native_quantised::avx2_cache_plan
{
    inline constexpr int kPanelChunkColsAVX2 = 64;
    inline constexpr int kMaxPanelDepthAVX2 = 32;
    inline constexpr int kMaxExtraPanelDepthAVX2 = 16;
    inline constexpr int kMaxOuterBandAVX2 = 192;

    /** @brief Runtime-observed per-core L1d/L2, shared L3, and SMT sharing factor. */
    struct DetectedCacheSizesAVX2
    {
        size_t l1d_bytes = 0;
        size_t l2_bytes = 0;
        size_t l3_bytes = 0;
        uint32_t smt_threads = 1;
    };

    /** @brief Portable AVX2 cache tiling parameters derived purely from detected cache sizes. */
    struct AVX2CacheTilingPlan
    {
        int k_slice_depth = 16;              ///< Blocks unpacked per 1-quarter (16-col) L1d panel (multiple of 8, in [8, 32])
        int outer_band_rows = 128;           ///< Rows sharing one 1-quarter weight unpack (L1d+L2 bounded, multiple of 4, in [8, 192])
        int l2_task_band_rows = 128;         ///< OpenMP task row band keeping A_q8 + aux in L2 (multiple of 4, in [8, 512])
        int prefetch_blocks = 2;             ///< Software prefetch lookahead in 32-element K blocks
        size_t nt_store_threshold_bytes = 0; ///< Output byte threshold above which `_mm256_stream_ps` is enabled
    };

    /**
     * @brief Observe the executing host's L1d, L2, L3 capacities and SMT sharing at runtime.
     *
     * Queries CPUID deterministic cache geometry (`cpu_cache_observation()`) first, falling
     * back to `cpu_l1/l2/l3_cache_size()`. Conservative floors (32 KiB / 256 KiB / 8 MiB)
     * apply only if all OS/CPUID queries return zero.
     */
    [[nodiscard]] inline const DetectedCacheSizesAVX2 &detectedCacheSizesAVX2() noexcept
    {
        static const DetectedCacheSizesAVX2 sizes = []() noexcept -> DetectedCacheSizesAVX2 {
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
                l2 > 0 ? l2 : size_t{256u * 1024u},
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
    [[nodiscard]] inline bool isAVX2SmtContended() noexcept
    {
        const auto &c = detectedCacheSizesAVX2();
        if (c.smt_threads <= 1u)
            return false;
        static const uint32_t phys_cores = []() noexcept -> uint32_t {
            const int max_procs = omp_get_num_procs();
            const uint32_t smt = std::max<uint32_t>(1u, detectedCacheSizesAVX2().smt_threads);
            const uint32_t est = (max_procs > 0) ? std::max<uint32_t>(1u, static_cast<uint32_t>(max_procs) / smt) : 1u;
            return est;
        }();
        const int active_threads = omp_in_parallel() ? omp_get_num_threads() : omp_get_max_threads();
        return active_threads > static_cast<int>(phys_cores);
    }

    /**
     * @brief Compute an optimal, L1d/L2/L3-bounded AVX2 panel tiling plan from runtime cache geometry.
     *
     * Pure deterministic function (zero global/hardware side effects) so unit tests can verify
     * exact adaptation across diverse AVX2 microarchitectures (Haswell 32K/256K/8M, Zen 2/3
     * 32K/512K/32M, Raptor Lake / Zen 4 48K/1M/32M, SPR/EMR 48K/2M/260M, GNR 64K/2M/504M,
     * and SMT-1 vs SMT-2 sharing).
     *
     * Because the panel engine packs ONE 16-column quarter at a time (`panel_q[k_slice_depth]`),
     * L1d holds only 1 quarter of weights (`5-20 KiB`) + 16 columns of output (`outer_band * 64 B`,
     * 4x smaller than a full 64-col buffer!) + active 4-row A_q8 slice (`~2-4 KiB`), while private
     * L2 holds `outer_band * k_blocks * 40 B` of quantized activations across all 4 quarters.
     */
    [[nodiscard]] inline constexpr AVX2CacheTilingPlan computeAVX2CacheTilingPlan(
        const DetectedCacheSizesAVX2 &cache,
        int k_blocks,
        bool is_dual_scale,
        bool is_wide_panel_block,
        bool is_q8_direct,
        bool smt_contended = false) noexcept
    {
        const size_t raw_l1 = cache.l1d_bytes > 0 ? cache.l1d_bytes : size_t{32u * 1024u};
        const size_t raw_l2 = cache.l2_bytes > 0 ? cache.l2_bytes : size_t{256u * 1024u};
        const size_t raw_l3 = cache.l3_bytes > 0 ? cache.l3_bytes : size_t{8u * 1024u * 1024u};
        const uint32_t active_smt = (smt_contended && cache.smt_threads > 1u) ? cache.smt_threads : 1u;
        const size_t eff_l1 = std::max<size_t>(size_t{16u * 1024u}, raw_l1 / active_smt);
        const size_t eff_l2 = std::max<size_t>(size_t{128u * 1024u}, raw_l2 / active_smt);

        // 1. 1-quarter (16-col) K-slice depth aligned to 8-block superblocks.
        //    - SingleScale / DualScale (640 B/blk): 35% eff L1d -> 8 (16-24K), 16 (32K), 24 (48K), 32 (64K).
        //    - Wide blocks (DualScaleExtra 896 B, NibbleSplitQ8/IQ4 1088 B): 35% eff L1d -> 8 (16-32K), 16 (48-64K).
        //    - Zero-copy Q8_Direct (small M <= 8): 8 blocks keeps stack scales tiny.
        const size_t bytes_per_blk = is_wide_panel_block
            ? size_t{1024u}
            : (is_dual_scale ? size_t{640u} : size_t{640u});
        const int max_depth = (is_wide_panel_block || is_q8_direct) ? kMaxExtraPanelDepthAVX2 : kMaxPanelDepthAVX2;
        const size_t l1_panel_budget = (eff_l1 * 35u) / 100u;
        const int raw_depth = static_cast<int>(l1_panel_budget / bytes_per_blk);
        const int aligned_depth = (raw_depth / 8) * 8;
        const int k_slice_depth = std::clamp(aligned_depth, 8, max_depth);

        // 2. Outer row band (aligned to 4):
        //    - L1d bound: 1 quarter of active output (`outer_band * 16 * 4 B = outer_band * 64 B`) <= 30% eff L1d
        //      (with 48 KiB L1d: 224 rows; 32 KiB L1d: 148 rows; 24 KiB SMT-2: 112 rows).
        //    - L2 bound: full-K activations + aux (`outer_band * k_blocks * 40 B`) <= 40% eff L2.
        const size_t l1_out_budget = (eff_l1 * 30u) / 100u;
        const int l1_rows = static_cast<int>(l1_out_budget / (16u * sizeof(float)));
        const size_t safe_kb = static_cast<size_t>(k_blocks > 0 ? k_blocks : 1);
        const size_t act_bytes_per_row = safe_kb * 40u + size_t{kPanelChunkColsAVX2 * sizeof(float)};
        const size_t l2_act_budget = (eff_l2 * 40u) / 100u;
        const int l2_rows = static_cast<int>(l2_act_budget / act_bytes_per_row);
        const int outer_band_rows = std::clamp((std::min(l1_rows, l2_rows) / 4) * 4, 8, kMaxOuterBandAVX2);

        // 3. OpenMP task row band (aligned to 4): keeps task activation working set inside ~35% eff L2.
        const size_t l2_task_budget = (eff_l2 * 35u) / 100u;
        const int l2_task_rows = static_cast<int>(l2_task_budget / (safe_kb * 40u));
        const int l2_task_band_rows = std::clamp((l2_task_rows / 4) * 4, 8, 512);

        // 4. Software prefetch lookahead scaled by private L2 capacity.
        const int prefetch_blocks = (eff_l2 >= size_t{1536u * 1024u}) ? 3
                                  : (eff_l2 >= size_t{512u * 1024u})  ? 2
                                                                      : 1;

        // 5. Non-temporal streaming store threshold gated by shared L3 capacity.
        const size_t nt_store_threshold_bytes = std::max<size_t>(size_t{2u * 1024u * 1024u}, raw_l3 / 2u);

        return AVX2CacheTilingPlan{
            .k_slice_depth = k_slice_depth,
            .outer_band_rows = outer_band_rows,
            .l2_task_band_rows = l2_task_band_rows,
            .prefetch_blocks = prefetch_blocks,
            .nt_store_threshold_bytes = nt_store_threshold_bytes,
        };
    }

    /**
     * @brief Compute cache-adaptive M=1 decode software prefetch distance (in K-blocks)
     *        from detected private L2 capacity and physical block byte stride.
     *
     * Targets ~3 KiB lookahead on small L2 (<= 256 KiB), ~4 KiB on medium L2 (512 KiB - 1 MiB),
     * and ~5 KiB on large L2 (>= 2 MiB), clamped to [1, 5] blocks so L1 fill buffers never
     * oversaturate while cold DRAM streaming hides full memory latency across all 23 codebooks.
     */
    [[nodiscard]] inline constexpr int decodePrefetchBlocksAVX2(
        size_t block_stride,
        const DetectedCacheSizesAVX2 &cache) noexcept
    {
        const size_t stride = (block_stride >= 256u) ? block_stride : size_t{256u};
        const size_t l2 = cache.l2_bytes > 0 ? cache.l2_bytes : size_t{256u * 1024u};
        const size_t target_bytes = (l2 >= size_t{1536u * 1024u}) ? size_t{5120u}
                                  : (l2 >= size_t{512u * 1024u})  ? size_t{4096u}
                                                                  : size_t{3072u};
        const int dist = static_cast<int>((target_bytes + stride / 2u) / stride);
        return std::clamp(dist, 1, 5);
    }

    /** @brief Host-cached overload of decodePrefetchBlocksAVX2(block_stride, cache). */
    [[nodiscard]] inline int decodePrefetchBlocksAVX2(size_t block_stride) noexcept
    {
        return decodePrefetchBlocksAVX2(block_stride, detectedCacheSizesAVX2());
    }

    /**
     * @brief Whether M=1/M=2 cold-DRAM weight streaming on AVX2 should target private L2
     *        (`_MM_HINT_T1`) rather than L1d (`_MM_HINT_T0`), gated by detected private L2 (`>= 1.5 MiB`).
     */
    [[nodiscard]] inline constexpr bool decodeStreamPrefetchT1AVX2(
        const DetectedCacheSizesAVX2 &cache) noexcept
    {
        return cache.l2_bytes >= size_t{1536u * 1024u};
    }

    /** @brief Host-cached overload of decodeStreamPrefetchT1AVX2(cache). */
    [[nodiscard]] inline bool decodeStreamPrefetchT1AVX2() noexcept
    {
        return decodeStreamPrefetchT1AVX2(detectedCacheSizesAVX2());
    }

    /**
     * @brief Compute cache-adaptive streaming prefetch lookahead (in K-blocks) for wide
     *        contiguous M=1/M=2 signed-Q8 AVX2 weight streams from detected private L2 capacity.
     */
    [[nodiscard]] inline constexpr int decodeStreamPrefetchBlocksAVX2(
        size_t block_stride,
        const DetectedCacheSizesAVX2 &cache) noexcept
    {
        const size_t stride = (block_stride >= 256u) ? block_stride : size_t{256u};
        const size_t l2 = cache.l2_bytes > 0 ? cache.l2_bytes : size_t{256u * 1024u};
        const size_t target_bytes = (l2 >= size_t{1536u * 1024u}) ? size_t{17408u}
                                  : (l2 >= size_t{512u * 1024u})  ? size_t{4352u}
                                                                  : size_t{3072u};
        const int dist = static_cast<int>((target_bytes + stride / 2u) / stride);
        return std::clamp(dist, 1, 8);
    }

    /** @brief Host-cached overload of decodeStreamPrefetchBlocksAVX2(block_stride, cache). */
    [[nodiscard]] inline int decodeStreamPrefetchBlocksAVX2(size_t block_stride) noexcept
    {
        return decodeStreamPrefetchBlocksAVX2(block_stride, detectedCacheSizesAVX2());
    }

    /** @brief Measured host gather capabilities for 32-bit (`vpgatherdd`) and 64-bit (`vpgatherdq`). */
    struct FastGatherCapsAVX2
    {
        bool fast_gather32 = false; ///< True when `vpgatherdd` + SIMD index merge beats scalar `vmovd` (IQ3_S, IQ3_XXS)
        bool fast_gather64 = false; ///< True when `vpgatherdq` + SIMD index merge beats scalar `vmovq` (IQ2_S/XS, IQ1_S/M)
    };

#if defined(__AVX2__) && !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    /**
     * @brief One-time ~30us L1d self-probe measuring whether `vpgatherdd`/`vpgatherdq`
     *        with SIMD index construction outperform scalar GPR table loads on this host.
     *
     * Automatically adapts to Intel Skylake-with-GDS-mitigation, AMD Zen 1/2/3 microcoded
     * gathers (falls back to scalar), and Sapphire/Emerald/Granite Rapids / Raptor Lake /
     * Zen 4/5 hardware-pipelined gathers (enables gather). Both paths produce bit-identical
     * `__m256i` vectors so numerical output is 100% invariant.
     */
    [[nodiscard]] inline const FastGatherCapsAVX2 &fastAVX2GatherCaps() noexcept
    {
        static const FastGatherCapsAVX2 caps = []() noexcept -> FastGatherCapsAVX2 {
            alignas(64) uint32_t g32[512];
            alignas(64) uint64_t g64[512];
            alignas(64) uint8_t p0[128];
            alignas(64) uint8_t p1[128];
            for (int i = 0; i < 512; ++i)
            {
                g32[i] = static_cast<uint32_t>(i) * 2654435761u;
                g64[i] = (static_cast<uint64_t>(g32[i]) << 17) ^ static_cast<uint64_t>(i * 131u);
            }
            for (int i = 0; i < 128; ++i)
            {
                p0[i] = static_cast<uint8_t>(i * 37 + 11);
                p1[i] = static_cast<uint8_t>(i * 53 + 7);
            }

            constexpr int kIters = 512;
            volatile uint64_t sink = 0;

            auto run_scalar32 = [&]() noexcept -> uint64_t {
                __m256i acc = _mm256_setzero_si256();
                for (int it = 0; it < kIters; ++it)
                {
                    const uint8_t *q = p0 + ((it & 3) * 32);
                    const uint8_t *s = p1 + ((it & 3) * 32);
                    uint8_t qh[8];
                    for (int c = 0; c < 8; ++c) qh[c] = s[c * 4];
                    auto i0 = [&](int c) noexcept -> uint32_t {
                        return static_cast<uint32_t>(q[c * 4]) | ((static_cast<uint32_t>(qh[c]) << 8) & 0x100u);
                    };
                    auto load2 = [&](uint32_t a, uint32_t b) noexcept -> __m128i {
                        return _mm_unpacklo_epi32(_mm_loadu_si32(g32 + a), _mm_loadu_si32(g32 + b));
                    };
                    const __m128i lo = _mm_unpacklo_epi64(load2(i0(0), i0(1)), load2(i0(2), i0(3)));
                    const __m128i hi = _mm_unpacklo_epi64(load2(i0(4), i0(5)), load2(i0(6), i0(7)));
                    acc = _mm256_add_epi32(acc, _mm256_set_m128i(hi, lo));
                }
                return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm256_castsi256_si128(acc)));
            };

            auto run_gather32 = [&]() noexcept -> uint64_t {
                __m256i acc = _mm256_setzero_si256();
                const __m256i m255 = _mm256_set1_epi32(255);
                const __m256i m256 = _mm256_set1_epi32(256);
                for (int it = 0; it < kIters; ++it)
                {
                    const uint8_t *q = p0 + ((it & 3) * 32);
                    const uint8_t *s = p1 + ((it & 3) * 32);
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q));
                    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s));
                    const __m256i idx = _mm256_or_si256(
                        _mm256_and_si256(w0, m255),
                        _mm256_and_si256(_mm256_slli_epi32(w1, 8), m256));
                    acc = _mm256_add_epi32(acc, _mm256_i32gather_epi32(reinterpret_cast<const int *>(g32), idx, 4));
                }
                return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm256_castsi256_si128(acc)));
            };

            auto run_scalar64 = [&]() noexcept -> uint64_t {
                __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                for (int it = 0; it < kIters; ++it)
                {
                    const uint8_t *q = p0 + ((it & 3) * 32);
                    const uint8_t *s = p1 + ((it & 3) * 32);
                    uint8_t qh[8];
                    for (int c = 0; c < 8; ++c) qh[c] = s[c * 4];
                    auto i0 = [&](int c) noexcept -> uint32_t {
                        return static_cast<uint32_t>(q[c * 4]) | ((static_cast<uint32_t>(qh[c]) << 8) & 0x100u);
                    };
                    auto load2 = [&](uint32_t a, uint32_t b) noexcept -> __m128i {
                        return _mm_unpacklo_epi64(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(g64 + a)),
                            _mm_loadl_epi64(reinterpret_cast<const __m128i *>(g64 + b)));
                    };
                    acc0 = _mm256_add_epi64(acc0, _mm256_set_m128i(load2(i0(4), i0(5)), load2(i0(0), i0(1))));
                    acc1 = _mm256_add_epi64(acc1, _mm256_set_m128i(load2(i0(6), i0(7)), load2(i0(2), i0(3))));
                }
                return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm256_castsi256_si128(_mm256_add_epi64(acc0, acc1))));
            };

            auto run_gather64 = [&]() noexcept -> uint64_t {
                __m256i acc0 = _mm256_setzero_si256(), acc1 = _mm256_setzero_si256();
                const __m256i m255 = _mm256_set1_epi32(255);
                const __m256i m256 = _mm256_set1_epi32(256);
                for (int it = 0; it < kIters; ++it)
                {
                    const uint8_t *q = p0 + ((it & 3) * 32);
                    const uint8_t *s = p1 + ((it & 3) * 32);
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(q));
                    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(s));
                    const __m256i idx = _mm256_or_si256(
                        _mm256_and_si256(w0, m255),
                        _mm256_and_si256(_mm256_slli_epi32(w1, 8), m256));
                    acc0 = _mm256_add_epi64(acc0, _mm256_i32gather_epi64(
                        reinterpret_cast<const long long *>(g64), _mm256_castsi256_si128(idx), 8));
                    acc1 = _mm256_add_epi64(acc1, _mm256_i32gather_epi64(
                        reinterpret_cast<const long long *>(g64), _mm256_extracti128_si256(idx, 1), 8));
                }
                return static_cast<uint64_t>(_mm_cvtsi128_si64(_mm256_castsi256_si128(_mm256_add_epi64(acc0, acc1))));
            };

            // Warmup L1d & instruction cache
            sink ^= run_scalar32() ^ run_gather32() ^ run_scalar64() ^ run_gather64();

            // Take best-of-3 to eliminate OS scheduling jitter
            int64_t best_s32 = INT64_MAX, best_g32 = INT64_MAX;
            int64_t best_s64 = INT64_MAX, best_g64 = INT64_MAX;
            for (int trial = 0; trial < 3; ++trial)
            {
                auto time_fn = [&](auto &&fn) noexcept -> int64_t {
                    const auto t0 = std::chrono::steady_clock::now();
                    sink ^= fn();
                    const auto t1 = std::chrono::steady_clock::now();
                    return std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count();
                };
                best_s32 = std::min(best_s32, time_fn(run_scalar32));
                best_g32 = std::min(best_g32, time_fn(run_gather32));
                best_s64 = std::min(best_s64, time_fn(run_scalar64));
                best_g64 = std::min(best_g64, time_fn(run_gather64));
            }
            (void)sink;
            // Require gather to beat scalar by >= 10% to avoid borderline noise.
            return FastGatherCapsAVX2{
                .fast_gather32 = (best_g32 * 11 < best_s32 * 10),
                .fast_gather64 = (best_g64 * 11 < best_s64 * 10),
            };
        }();
        return caps;
    }
#else
    [[nodiscard]] inline const FastGatherCapsAVX2 &fastAVX2GatherCaps() noexcept
    {
        static constexpr FastGatherCapsAVX2 caps{false, false};
        return caps;
    }
#endif
} // namespace llaminar2::cpu::native_quantised::avx2_cache_plan
