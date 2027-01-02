/**
 * @file CPUNativeQuantisedTileConfig.h
 * @brief Cache-aware tile configuration for CPU NativeQuantised GEMV/GEMM.
 *
 * Uses the exact prepared-weight footprint plus detected cache capacity and
 * associativity to select tile sizes per shape category. Source GGUF payload
 * bytes are intentionally not part of this API because they do not describe
 * the bytes consumed by the execution kernel.
 *
 * ## Shape Categories
 *
 * | Category   | N range        | K range        | Example (Qwen 3B)     |
 * |------------|----------------|----------------|-----------------------|
 * | Attention  | 128–2048       | 896–3584       | K_proj [256×2048]     |
 * | FFN        | 4864–18944     | 896–18944      | FFN_Gate [11008×2048] |
 * | LM_Head    | 32000–152000   | 896–3584       | LM_Head [151936×3584] |
 *
 * ## Tile Strategy
 *
 * For GEMV (M=1), the weight matrix is streamed once (no reuse). The key
 * parameters are:
 * - **N_chunk**: Fixed at 64 (AVX-512 ZMM width).
 * - **N_block**: Number of sequential N chunks assigned to one task.
 * - **K_tile**: Number of K blocks in each decode partition. For M=1, full K
 *   remains the ordinary path unless parallelism requires a fixed reduction.
 *
 * For GEMM (M>1), B-tile reuse across M rows matters:
 * - **n_block_size**: Number of adjacent 64-column chunks per N task.
 * - **k_tile_blocks**: Largest B/A/output tile that fits an encoding- and
 *   grouped-depth-specific fraction of associativity-safe private L2.
 * - **m_unroll**: 2 for M≥2 (process 2 rows to amortize B loads)
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <stdexcept>

#include "CPUNativeQuantisedPreparedFootprint.h"
#include "backends/CPUExecutionGeometry.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "tensors/NativeQuantisedFormatInfo.h"
#include "utils/CPUFeatures.h"
#include "utils/DebugEnv.h"

namespace llaminar2::cpu::native_quantised
{
    /**
     * @brief Nibble decode family for packed NativeQuantised nibble codebooks.
     */
    enum class NibbleDecodeKind : uint8_t
    {
        LUT,
        Q4_0_LINEAR,
        Q4_1_IDENTITY,
        Q2_0,
    };

    /**
     * @brief Classify nibble decode math across CPU NativeQuantised kernels.
     *
     * Q4_0 and Q4_1-family payloads are linear nibble mappings, so SIMD paths
     * can decode them with byte arithmetic instead of a lookup shuffle. IQ4
     * formats keep the lookup-table path because their codebook is non-linear.
     */
    inline NibbleDecodeKind nibbleDecodeKind(uint8_t codebook_id) noexcept
    {
        switch (codebook_id)
        {
        case 0:
            return NibbleDecodeKind::Q4_0_LINEAR;
        case 5:
            return NibbleDecodeKind::Q4_1_IDENTITY;
        case kNativeQuantisedQ2_0Codebook:
            return NibbleDecodeKind::Q2_0;
        default:
            return NibbleDecodeKind::LUT;
        }
    }

    /**
     * @brief Shape category for tile selection.
     */
    enum class ShapeCategory
    {
        ATTENTION, ///< Small N projections (Q/K/V/Wo)
        FFN,       ///< Medium-large N (Gate/Up/Down)
        LM_HEAD,   ///< Very large N (vocabulary projection)
        GENERIC    ///< Fallback
    };

    /**
     * @brief Tile configuration for NativeQuantised GEMV/GEMM.
     */
    struct NativeQuantisedTileConfig
    {
        int n_block_chunks; ///< N-chunks per parallel task (each chunk = 64 cols)
        int k_tile_blocks;  ///< K-blocks per tile (0 = full K, no tiling)
        int m_unroll;       ///< M-loop unroll factor (1 for GEMV, 2 for GEMM)
        int omp_min_tasks;  ///< Minimum parallel tasks before falling back to serial
        ShapeCategory category;
        int k_tiles; ///< K-parallel tiles for GEMV (0 = N-parallel only)
    };

    /**
     * @brief Exact rational fraction of private L2 assigned to a prefill tile.
     *
     * A rational value keeps policy deterministic across hosts and avoids
     * floating-point rounding in graph/corpus tools. The remaining cache is
     * intentionally available to adjacent activation rows, code, stack data,
     * hardware prefetch, and concurrently scheduled workers.
     */
    struct NativeQuantisedL2ResidencyFraction
    {
        std::uint32_t numerator = 0;
        std::uint32_t denominator = 0;

        /** @brief Compare deterministic policy values in tests and diagnostics. */
        [[nodiscard]] friend constexpr bool operator==(
            const NativeQuantisedL2ResidencyFraction &,
            const NativeQuantisedL2ResidencyFraction &) noexcept = default;

        /** @brief Return whether this is a non-zero fraction no greater than one. */
        [[nodiscard]] constexpr bool isValid() const noexcept
        {
            return numerator > 0 && denominator > 0 &&
                   numerator <= denominator;
        }

        /**
         * @brief Apply the fraction without overflow or floating-point math.
         *
         * @param bytes Associativity-safe private-L2 bytes.
         * @return Bytes assigned to one physical two-row tile.
         */
        [[nodiscard]] constexpr std::uint64_t apply(
            std::uint64_t bytes) const noexcept
        {
            if (!isValid())
                return 0;
            return (bytes / denominator) * numerator +
                   ((bytes % denominator) * numerator) / denominator;
        }
    };

    /**
     * @brief Select the counter-validated private-L2 residency regime.
     *
     * Isolated production-kernel measurements across symmetric/asymmetric
     * nibble and expanded-INT8 formats showed that consuming nearly all of L2
     * increases LLC misses without reducing executed instructions. Reserving
     * three quarters of associativity-safe L2 keeps those decode-heavy streams
     * from evicting their next activation/weight panels.
     *
     * Native Q6_K has a different work/reuse balance. M=2..4 is latency- and
     * conflict-sensitive and wins with a short one-eighth-L2 stream. At M>=8,
     * repeated native-payload reuse amortizes a larger three-quarter-L2 tile.
     * The exact prepared byte footprint still distinguishes symmetric and
     * asymmetric layouts inside each regime.
     *
     * @param footprint Physical prepared encoding and byte footprint.
     * @param M Positive runtime row count.
     * @return Deterministic fraction applied after associativity headroom.
     */
    [[nodiscard]] inline constexpr NativeQuantisedL2ResidencyFraction
    prefillL2ResidencyFraction(
        const NativeQuantisedPreparedFootprint &footprint,
        int M) noexcept
    {
        if (footprint.encoding ==
            CPUNativeQuantisedEncoding::Q6KNativeDualScale)
        {
            return M < 8
                       ? NativeQuantisedL2ResidencyFraction{1, 8}
                       : NativeQuantisedL2ResidencyFraction{3, 4};
        }
        return NativeQuantisedL2ResidencyFraction{1, 4};
    }

    /**
     * @brief Reserve one cache way to avoid conflict-driven capacity thrashing.
     *
     * This is topology-derived headroom: an N-way cache contributes N-1 ways
     * to the planned tile. A one-way or unknown-associativity topology keeps
     * its full reported capacity because subtracting its only way would make a
     * valid platform undispatchable.
     */
    [[nodiscard]] inline constexpr std::uint64_t associativitySafeBytes(
        std::uint64_t capacity,
        std::uint32_t ways) noexcept
    {
        return ways > 1 ? capacity - capacity / ways : capacity;
    }

    /**
     * @brief Compute tile configuration based on shape, cache sizes, and format.
     *
     * @param N           Output dimension (number of weight rows)
     * @param K           Input dimension (weight row length)
     * @param M           Batch size (1 = GEMV, >1 = GEMM)
     * @param footprint Exact prepared B/A/output bytes consumed by the kernel
     * @param num_threads Number of OpenMP threads
     * @param cache Explicit cache topology for deterministic policy evaluation
     * @return Optimal tile configuration
     */
    inline NativeQuantisedTileConfig computeTileConfig(
        int N,
        int K,
        int M,
        const NativeQuantisedPreparedFootprint &footprint,
        int num_threads,
        const CPUCacheGeometry &cache)
    {
        if (N <= 0 || K <= 0 || M <= 0 || !footprint.isValid())
        {
            throw std::invalid_argument(
                "CPU NativeQuantised tile geometry requires positive N, K, M, and "
                "prepared-footprint dimensions");
        }
        if (num_threads <= 0)
        {
            throw std::invalid_argument(
                "CPU NativeQuantised tile geometry requires a positive thread count");
        }
        if (!cache.isValid())
        {
            throw std::invalid_argument(
                "CPU NativeQuantised tile geometry requires positive cache capacity "
                "and associativity");
        }

        NativeQuantisedTileConfig cfg{};

        const int N_chunks = static_cast<int>(
            (static_cast<std::int64_t>(N) + 63) / 64);
        const int blocks_per_row = static_cast<int>(
            (static_cast<std::int64_t>(K) + 31) / 32);

        // Classify shape
        if (N <= 2048)
            cfg.category = ShapeCategory::ATTENTION;
        else if (N <= 20000)
            cfg.category = ShapeCategory::FFN;
        else
            cfg.category = ShapeCategory::LM_HEAD;

        // ---------------------------------------------------------------
        // GEMV (M=1): Weight matrix streamed once, no B reuse
        // ---------------------------------------------------------------
        if (M <= 1)
        {
            cfg.m_unroll = 1;
            cfg.k_tile_blocks = 0; // Full K (no K-tiling for M=1)
            cfg.k_tiles = 0;       // Default: N-parallel only

            // N-blocking is task granularity for streaming GEMV, not a claim
            // that several complete chunks remain resident simultaneously.
            // Keep at least four tasks per worker and use 64-bit arithmetic so
            // every positive thread count and geometry remains total.
            const std::int64_t target_tasks =
                std::max<std::int64_t>(
                    1, static_cast<std::int64_t>(num_threads) * 4);
            const int chunks_per_task = static_cast<int>(
                std::max<std::int64_t>(
                    1,
                    (static_cast<std::int64_t>(N_chunks) + target_tasks - 1) /
                        target_tasks));

            // ---------------------------------------------------------------
            // Compute-bound detection: when the entire weight matrix fits
            // in L3 cache, the kernel is compute-bound (served from L3 at
            // ~500-900 GB/s, not DRAM at ~117 GB/s). Different parallelism
            // tradeoffs apply:
            //  - Large N, small K: per-task compute is tiny → OMP scheduling
            //    overhead dominates → use larger nbc to reduce task count
            //  - Small N, large K: not enough N-parallel work → aggressive
            //    k-parallel creates more useful tasks
            //
            // Sweep-validated across Qwen 0.5B/3B/7B/14B/32B:
            //  - 3B FFN_Gate (11008×2048): nbc=8 → 1.78× vs nbc=1 default
            //  - 3B FFN_Down (2048×11008): kt=7  → 1.85× vs no k-parallel
            //  - 7B/14B/32B FFN (weights > L3): nbc=1 remains optimal
            // ---------------------------------------------------------------
            const std::uint64_t weight_bytes =
                static_cast<std::uint64_t>(N_chunks) *
                static_cast<std::uint64_t>(blocks_per_row) *
                footprint.weight_bytes_per_n_chunk_k_block;
            const std::uint64_t activation_bytes =
                static_cast<std::uint64_t>(blocks_per_row) *
                footprint.activation_bytes_per_row_k_block;
            const std::uint64_t output_bytes =
                static_cast<std::uint64_t>(N_chunks) *
                footprint.output_bytes_per_row_n_chunk;
            const std::uint64_t l3_usable = associativitySafeBytes(
                cache.shared_l3_bytes, cache.shared_l3_ways);
            const bool compute_bound =
                weight_bytes + activation_bytes + output_bytes <= l3_usable;

            // Per-task FLOPs at nbc=1: each 64-row chunk does 2*64*K ops
            long long flops_per_chunk = 2LL * 64 * K;

            // For Attention (small N), use 1 chunk per task for maximum parallelism
            // For FFN/LM_Head (large N), amortize scheduling when needed.
            switch (cfg.category)
            {
            case ShapeCategory::ATTENTION:
                // Small N (128-2048): 2-32 chunks total
                // Use 1 chunk per task to maximize parallelism
                cfg.n_block_chunks = 1;
                break;

            case ShapeCategory::FFN:
                if (compute_bound &&
                    static_cast<std::int64_t>(N_chunks) >
                        static_cast<std::int64_t>(num_threads) * 4 &&
                    flops_per_chunk < 500000)
                {
                    // Compute-bound with many fine-grained tasks: OMP overhead
                    // dominates. Increase nbc so total tasks ≈ 2× threads.
                    // Example: 3B FFN_Gate (172 chunks, K=2048, 262K FLOP/chunk)
                    const std::int64_t target_tasks =
                        static_cast<std::int64_t>(num_threads) * 2;
                    cfg.n_block_chunks = static_cast<int>(
                        std::max<std::int64_t>(
                            1,
                            static_cast<std::int64_t>(N_chunks) /
                                target_tasks));
                }
                else
                {
                    // Memory-bound or sufficient per-task compute: nbc=1
                    // Sweep-validated: nbc=1 beats nbc=2 by 11% for 7B FFN.
                    cfg.n_block_chunks = 1;
                }
                break;

            case ShapeCategory::LM_HEAD:
                // Large N (32000+): 500+ chunks total
                // More chunks per task to amortize OpenMP overhead
                cfg.n_block_chunks = std::max(chunks_per_task, 2);
                break;

            default:
                cfg.n_block_chunks = std::max(chunks_per_task, 1);
                break;
            }

            // ---------------------------------------------------------------
            // K-parallel: split the K dimension across multiple threads per
            // N-chunk. Each thread computes partial sums over a K-block range,
            // then a reduction phase combines them.
            //
            // Two regimes:
            //
            // 1. Memory-bound (weights in DRAM): conservative activation.
            //    Only when N-tasks < threads AND K is very large (bpr >= 256).
            //    Medium-K shapes get no benefit — reduction cost > bandwidth.
            //
            // 2. Compute-bound (weights in L3): aggressive activation.
            //    When N-tasks < 2× threads AND K large enough (bpr >= 128).
            //    K-parallel improves L2 utilization even when N provides
            //    enough tasks. Target 8 tasks/thread for full throughput.
            //    Example: 3B FFN_Down (32 chunks, bpr=344) → kt=7, 1.85×.
            // ---------------------------------------------------------------
            constexpr int MIN_K_BLOCKS_PER_TILE = 4;
            constexpr int DEFAULT_MIN_BPR = 256;
            constexpr int COMPUTE_BOUND_MIN_BPR = 128;
            const int min_bpr = debugEnv().cpu_vnni.min_bpr_k_parallel > 0
                                    ? debugEnv().cpu_vnni.min_bpr_k_parallel
                                    : (compute_bound ? COMPUTE_BOUND_MIN_BPR : DEFAULT_MIN_BPR);
            const std::int64_t total_n_tasks =
                (static_cast<std::int64_t>(N_chunks) +
                 cfg.n_block_chunks - 1) /
                cfg.n_block_chunks;

            // Compute-bound: aggressive k-parallel when N-tasks < 2× threads
            // Memory-bound:  conservative k-parallel when N-tasks < threads
            //
            // GUARD: total FLOPs must be large enough to amortize k-parallel
            // reduction overhead. Small matrices (e.g. 0.5B FFN_Down 896×4864
            // = 8.7M FLOPs, or 14B K_proj 1024×5120 = 10.5M FLOPs) see
            // regressions from k-parallel because reduction cost dominates.
            // 3B FFN_Down (2048×11008 = 45M FLOPs) benefits clearly.
            constexpr long long MIN_FLOPS_FOR_K_PARALLEL = 16'000'000LL; // 16M
            long long total_flops = 2LL * N * K;

            const std::int64_t k_parallel_threshold =
                static_cast<std::int64_t>(num_threads) *
                (compute_bound ? 2 : 1);
            // Severely N-starved long-K shapes (e.g. QFN HC down-projection
            // 320x10240: N_chunks=5, bpr=320, 6.55M FLOPs) leave most physical
            // cores idle without K-parallel while their partial reduction buffer
            // (k_tiles * N floats) is tiny (<16 KiB). Use target_multiplier=1 so
            // K-tiles only fill the physical team without over-splitting K.
            const bool severely_n_starved_long_k =
                (total_n_tasks * 2 <= static_cast<std::int64_t>(num_threads)) &&
                (blocks_per_row >= DEFAULT_MIN_BPR) &&
                (total_flops >= 4'000'000LL);
            const std::int64_t target_multiplier =
                (total_flops >= MIN_FLOPS_FOR_K_PARALLEL && compute_bound) ? 8 : 1;

            if (total_n_tasks < k_parallel_threshold && blocks_per_row >= min_bpr
                && (total_flops >= MIN_FLOPS_FOR_K_PARALLEL || severely_n_starved_long_k))
            {
                const std::int64_t desired_total =
                    static_cast<std::int64_t>(num_threads) *
                    target_multiplier;
                std::int64_t desired_k_tiles =
                    std::max<std::int64_t>(
                        1,
                        (desired_total + total_n_tasks - 1) /
                            total_n_tasks);
                // When targeting a single wave (`target_multiplier == 1`, e.g.
                // severely N-starved long-K projections like HC down [320, 10240]
                // with 5 N-chunks on 28 threads), ceiling division creates a tiny
                // second wave (30 tasks -> 28 + 2, 1.69x critical-path slowdown).
                // Pick floor K-tiles whenever its single-wave peak K-blocks per
                // worker beats or equals the multi-wave ceiling peak.
                if (target_multiplier == 1 && total_n_tasks > 0 &&
                    desired_k_tiles * total_n_tasks > desired_total)
                {
                    const std::int64_t floor_k_tiles = desired_total / total_n_tasks;
                    if (floor_k_tiles >= 1)
                    {
                        const std::int64_t ceil_waves =
                            (desired_k_tiles * total_n_tasks + desired_total - 1) / desired_total;
                        const std::int64_t ceil_peak =
                            ceil_waves * ((blocks_per_row + desired_k_tiles - 1) / desired_k_tiles);
                        const std::int64_t floor_peak =
                            (blocks_per_row + floor_k_tiles - 1) / floor_k_tiles;
                        if (floor_peak <= ceil_peak)
                            desired_k_tiles = floor_k_tiles;
                    }
                }
                const int max_k_tiles =
                    std::max(1, blocks_per_row / MIN_K_BLOCKS_PER_TILE);
                cfg.k_tiles = static_cast<int>(
                    std::min<std::int64_t>(desired_k_tiles, max_k_tiles));

                // Guard: each K-tile must process enough K-blocks
                int k_blocks_per_tile = (blocks_per_row + cfg.k_tiles - 1) / cfg.k_tiles;
                if (k_blocks_per_tile < MIN_K_BLOCKS_PER_TILE)
                    cfg.k_tiles = 0;
                // Don't bother if we'd only get 1 tile
                if (cfg.k_tiles <= 1)
                    cfg.k_tiles = 0;
            }

            // Minimum tasks threshold: below this, overhead > benefit
            cfg.omp_min_tasks = std::max(2, num_threads / 2);

            // Apply LLAMINAR_CPU_VNNI_* overrides (for parameter sweep testing)
            const auto &vnni_gemv = debugEnv().cpu_vnni;
            if (vnni_gemv.n_block_chunks > 0)
                cfg.n_block_chunks = vnni_gemv.n_block_chunks;
            if (vnni_gemv.k_tile_blocks > 0)
                cfg.k_tile_blocks = vnni_gemv.k_tile_blocks;
            if (vnni_gemv.k_tiles > 0)
                cfg.k_tiles = vnni_gemv.k_tiles;

            return cfg;
        }

        // ---------------------------------------------------------------
        // GEMM (M>1): B-tile reuse across M rows matters
        // ---------------------------------------------------------------
        cfg.m_unroll = (M >= 2) ? 2 : 1;
        cfg.k_tiles = 0; // K-parallel only for GEMV

        // The physical prefill microkernel owns two rows. Model the exact live
        // B tile, both Q8_1 activation rows, and both FP32 output chunks. First
        // reserve one associativity way, then apply the counter-validated
        // encoding/depth residency regime. This prevents each OpenMP worker's
        // streaming panel from consuming all private-L2 ways and repeatedly
        // displacing the data needed by its next tile.
        const std::uint64_t associativity_safe_l2 = associativitySafeBytes(
            cache.private_l2_bytes, cache.private_l2_ways);
        const NativeQuantisedL2ResidencyFraction residency =
            prefillL2ResidencyFraction(footprint, M);
        const std::uint64_t l2_for_tile =
            residency.apply(associativity_safe_l2);
        constexpr std::uint64_t physical_row_tile = 2;
        const std::uint64_t output_tile_bytes =
            physical_row_tile * footprint.output_bytes_per_row_n_chunk;
        const std::uint64_t bytes_per_k_block =
            footprint.weight_bytes_per_n_chunk_k_block +
            physical_row_tile * footprint.activation_bytes_per_row_k_block;
        const std::uint64_t full_k_tile_bytes =
            output_tile_bytes +
            static_cast<std::uint64_t>(blocks_per_row) * bytes_per_k_block;

        // Check whether one complete-K, one-N-chunk tile fits. If not, choose
        // the largest exact K tile resident in the associativity-safe L2.
        if (full_k_tile_bytes > l2_for_tile)
        {
            const std::uint64_t bytes_available_for_k =
                l2_for_tile > output_tile_bytes
                    ? l2_for_tile - output_tile_bytes
                    : bytes_per_k_block;
            int resident_k_blocks = static_cast<int>(
                std::min<std::uint64_t>(
                    std::max<std::uint64_t>(
                        1, bytes_available_for_k / bytes_per_k_block),
                    static_cast<std::uint64_t>(blocks_per_row)));
            // One 32-element K block is already the complete SIMD/decode unit.
            // Cross-block multiples do not improve alignment and measured odd
            // tile lengths can win, so preserve every block that really fits.
            cfg.k_tile_blocks = std::max(1, resident_k_blocks);
            cfg.n_block_chunks = 1;
        }
        else
        {
            cfg.k_tile_blocks = 0; // Full K
            // Sweep-validated: nbc=1 consistently wins for GEMM prefill
            // across all shapes and batch sizes (M=64 to M=1788).
            // FFN_Gate 1788: +10.7%, Wo_proj 1024: +10.8%.
            // With M>1, there's already massive 2D parallelism
            // (M-tasks × N-tasks), so finer N-granularity gives better
            // load balance without cache penalty.
            cfg.n_block_chunks = 1;
        }

        cfg.omp_min_tasks = std::max(2, num_threads / 2);

        // -------------------------------------------------------------------
        // Apply LLAMINAR_CPU_VNNI_* overrides (for parameter sweep testing)
        // -------------------------------------------------------------------
        const auto &vnni = debugEnv().cpu_vnni;
        if (vnni.n_block_chunks > 0)
            cfg.n_block_chunks = vnni.n_block_chunks;
        if (vnni.k_tile_blocks > 0)
            cfg.k_tile_blocks = vnni.k_tile_blocks;
        if (vnni.m_unroll > 0)
            cfg.m_unroll = vnni.m_unroll;
        if (vnni.k_tiles > 0)
            cfg.k_tiles = vnni.k_tiles;

        return cfg;
    }

    /**
     * @brief Compute production tile geometry from detected cache topology.
     *
     * @param N Output dimension.
     * @param K Input dimension.
     * @param M Runtime row count.
     * @param footprint Exact prepared execution footprint.
     * @param num_threads Positive OpenMP team size.
     * @return Deterministic tile configuration for the detected host.
     */
    inline NativeQuantisedTileConfig computeTileConfig(
        int N,
        int K,
        int M,
        const NativeQuantisedPreparedFootprint &footprint,
        int num_threads)
    {
        return computeTileConfig(
            N,
            K,
            M,
            footprint,
            num_threads,
            CPUExecutionGeometry::local().cache);
    }

    /**
     * @brief One serial arithmetic policy for metadata admission and prepared execution.
     * @param footprint Actual prepared encoding, never source bytes per weight.
     * @param codebook Source arithmetic identity retained by preparation.
     * @param numerical_policy Backend-native or the fixed cross-backend expert contract.
     * @param policy_n Logical serial output width; may differ from a mirrored head's physical N.
     * @param k Positive inner width of the prepared projection.
     * @param workers Actual admitted workshare width.
     * @param cache Observation from this participant, supplied explicitly for remote planning.
     * @return Unchanged serial tile configuration including its ordered K tree.
     * @throws std::invalid_argument For incomplete geometry or unsupported arithmetic identity.
     */
    /**
     * @brief Decide whether a tile configuration splits K across partial buffers.
     *
     * `computeTileConfig()` uses both zero and one to describe a full-K
     * launch, depending on which geometry probe produced the configuration.
     * Keep this predicate as the sole interpretation across x86 and ARM64.
     */
    inline bool nativeQuantisedUsesKPartitions(int k_tiles) noexcept
    {
        return k_tiles > 1;
    }

    inline NativeQuantisedTileConfig serialTileConfigForPreparedProjection(
        const NativeQuantisedPreparedFootprint &footprint, std::uint8_t codebook,
        CPUProjectionNumericalPolicy numerical_policy, int policy_n, int k,
        int workers, const CPUCacheGeometry &cache)
    {
#if defined(__aarch64__)
        // ARM's register-resident K trees (CPUProjectionScheduleABI::ARMRegisterK)
        // never partition from cache geometry, which hosts may not report: the
        // serial tree is the native NEON tile's own, one partition for
        // BackendNative and the ordered expert partitions for GPUAlignedExpert
        // (CPUNativeNEONProjectionTile::partitionsFor()).
        (void)footprint, (void)policy_n, (void)workers, (void)cache;
        if (k <= 0)
            throw std::invalid_argument("CPU NativeQuantised serial tree requires a positive K");
        NativeQuantisedTileConfig config{};
        config.k_tiles = 1;
        if (numerical_policy == CPUProjectionNumericalPolicy::BackendNative) return config;
#else
        auto config = computeTileConfig(policy_n, k, 1, footprint, workers, cache);
        if (numerical_policy == CPUProjectionNumericalPolicy::BackendNative) return config;
#endif
        if (numerical_policy != CPUProjectionNumericalPolicy::GPUAlignedExpert ||
            !MoEProjectionNumericalContract::ownsOrderedKPartitionTree(codebook))
            throw std::invalid_argument("CPU NativeQuantised projection has no certified arithmetic tree");
        const int partitions = MoEProjectionNumericalContract::orderedKPartitionsForWidth(k);
        if (partitions <= 0)
            throw std::invalid_argument("GPU-aligned CPU NativeQuantised requires positive block-aligned K");
        config.k_tiles = partitions;
        return config;
    }

    /**
     * @brief Smooth 2D (`row_bands * total_full_chunks`) prefill work distribution across workers.
     *
     * When `base_bands * total_full_chunks` is small and not divisible by `workers`
     * (e.g., QFN Gate/Up N=640 -> 10 chunks across 4 cores = 3/3/2/2 = 83.3% load balance),
     * increasing `row_bands` up to `min(max_balance_bands, m / balance_min_band)` balances
     * per-worker tasks whenever it cuts max-worker load by at least 8% while keeping each
     * band large enough for full microkernel tiles.
     */
    [[nodiscard]] inline int selectBalancedPrefillRowBands(
        int total_full_chunks,
        int workers,
        int m,
        int base_bands,
        int min_band,
        int balance_min_band,
        int max_balance_bands = 4) noexcept
    {
        if (total_full_chunks <= 0)
            return 1;
        const int max_by_rows = std::max(1, m / std::max(1, min_band));
        int best = std::clamp(base_bands, 1, max_by_rows);
        if (workers <= 1)
            return best;
        const int max_bal = std::min(max_balance_bands, std::max(1, m / std::max(1, balance_min_band)));
        const int base_tasks = best * total_full_chunks;
        if (best >= max_bal || (base_tasks % workers) == 0 || base_tasks >= workers * 6)
            return best;
        int best_max = (base_tasks + workers - 1) / workers;
        for (int cand = best + 1; cand <= max_bal; ++cand)
        {
            const int tasks = cand * total_full_chunks;
            const int cand_max = (tasks + workers - 1) / workers;
            if (static_cast<std::int64_t>(cand_max) * best * 100 <=
                static_cast<std::int64_t>(best_max) * cand * 92)
            {
                best = cand;
                best_max = cand_max;
                if ((tasks % workers) == 0)
                    break;
            }
        }
        return best;
    }

} // namespace llaminar2::cpu::native_quantised
