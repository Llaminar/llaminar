/**
 * @file CpuRoutedExpertStoragePolicy.h
 * @brief Policy, tier kind, and telemetry contracts for SSD-backed routed MoE experts.
 *
 * Implements the configuration and observability surface for Issue #76:
 * storage-backed routed-expert tier for MoE models whose complete routed-expert
 * weights exceed admitted RAM. Explicit `Resident` mode never enters SSD
 * streaming; `Automatic` permits automatic planning to evaluate competing
 * resident and SSD-backed candidates through the measured cost model and freeze
 * a concrete resolved mode (`Resident` or `StorageBackedSSD`) in the plan.
 *
 * This header intentionally carries no kernel, loader, or PMA heavy headers.
 */
#pragma once

#include "backends/DeviceId.h"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>

namespace llaminar2
{
    /** @brief Residency kind of a routed-expert tier in ExpertOverlay. */
    enum class RoutedExpertTierKind : std::uint8_t
    {
        Compute = 0, ///< Holds compute participants and physically resident prepared experts.
        Storage = 1, ///< Final-coverage tier backed by the original GGUF on SSD (no compute participants).
    };

    /** @return Stable diagnostic spelling for a routed-expert tier kind. */
    [[nodiscard]] inline constexpr const char *toString(RoutedExpertTierKind kind) noexcept
    {
        switch (kind)
        {
        case RoutedExpertTierKind::Compute: return "compute";
        case RoutedExpertTierKind::Storage: return "storage";
        }
        return "invalid";
    }

    /** @brief Storage backing mode for CPU routed MoE experts. */
    enum class MoERoutedExpertStorageMode : std::uint8_t
    {
        Resident = 0,         ///< All routed experts are prepared and resident in RAM (strict; never auto-spills).
        StorageBackedSSD = 1, ///< Routed experts stream on demand from the original GGUF into a PMA-bounded RAM cache.
        Automatic = 2,        ///< Automatic planner evaluates resident and SSD-backed candidates and freezes the winner.
    };

    /** @return Stable diagnostic spelling for routed-expert storage mode. */
    [[nodiscard]] inline constexpr const char *toString(MoERoutedExpertStorageMode mode) noexcept
    {
        switch (mode)
        {
        case MoERoutedExpertStorageMode::Resident: return "resident";
        case MoERoutedExpertStorageMode::StorageBackedSSD: return "ssd";
        case MoERoutedExpertStorageMode::Automatic: return "auto";
        }
        return "invalid";
    }

    /** @brief Predictive prefetch discipline for the SSD-backed routed-expert cache. */
    enum class MoERoutedExpertPrefetchMode : std::uint8_t
    {
        Off = 0,       ///< Demand-only reads on miss (baseline measurement).
        ExactOnly = 1, ///< Tier 1 (hash-routed layers) + Tier 2 (intra-layer router-before-shared + prefill wave-ahead).
        All = 2,       ///< Exact tiers + Tier 3 cross-layer speculative router lookahead into non-polluting probation slots.
    };

    /** @return Stable diagnostic spelling for routed-expert prefetch mode. */
    [[nodiscard]] inline constexpr const char *toString(MoERoutedExpertPrefetchMode mode) noexcept
    {
        switch (mode)
        {
        case MoERoutedExpertPrefetchMode::Off: return "off";
        case MoERoutedExpertPrefetchMode::ExactOnly: return "exact";
        case MoERoutedExpertPrefetchMode::All: return "all";
        }
        return "invalid";
    }

    /** @brief Explicit inference phase tag for storage-cache telemetry and replacement filtering. */
    enum class CpuRoutedExpertAccessPhase : std::uint8_t
    {
        Prefill = 0,
        Decode = 1,
        Verifier = 2,
    };

    /** @return Stable phase tag string for PerfStats. */
    [[nodiscard]] inline constexpr const char *toString(CpuRoutedExpertAccessPhase phase) noexcept
    {
        switch (phase)
        {
        case CpuRoutedExpertAccessPhase::Prefill: return "prefill";
        case CpuRoutedExpertAccessPhase::Decode: return "decode";
        case CpuRoutedExpertAccessPhase::Verifier: return "verifier";
        }
        return "unknown";
    }

    /**
     * @brief Explicit user-configured policy for CPU storage-backed routed MoE experts.
     *
     * All memory (RAM slot pools, O_DIRECT read staging, repack scratch, and cache
     * metadata) is admitted solely through PhysicalMemoryAuthority. Zero cache budget
     * resolves automatically from remaining admitted RAM after fixed weights, KV cache,
     * and activations; explicit caps strictly upper-bound cache residency.
     */
    struct MoERoutedExpertStoragePolicy
    {
        MoERoutedExpertStorageMode mode = MoERoutedExpertStorageMode::Resident;
        std::size_t cache_budget_bytes = 0; ///< 0 = auto from remaining admitted PMA RAM; >0 = hard byte ceiling.
        std::size_t max_cached_experts = 0; ///< 0 = unbounded by slot count (bounded by cache_budget_bytes); >0 = exact slot cap.
        int io_threads = 2;                 ///< Async I/O + repack worker threads (2 saturates typical NVMe random reads).
        bool use_direct_io = true;          ///< Prefer O_DIRECT (falls back to pread + POSIX_FADV_DONTNEED if FS rejects O_DIRECT).
        MoERoutedExpertPrefetchMode prefetch_mode = MoERoutedExpertPrefetchMode::All;
        int speculative_prefetch_top_k = 0; ///< 0 = match model top_k.
        std::uint32_t protected_numerator = 4;
        std::uint32_t protected_denominator = 5;
        std::size_t aging_factor = 10;      ///< Count-Min Sketch aging interval in multiples of total slots.

        [[nodiscard]] bool enabled() const noexcept
        {
            return mode == MoERoutedExpertStorageMode::StorageBackedSSD;
        }

        [[nodiscard]] bool exactPrefetchEnabled() const noexcept
        {
            return enabled() && prefetch_mode != MoERoutedExpertPrefetchMode::Off;
        }

        [[nodiscard]] bool speculativePrefetchEnabled() const noexcept
        {
            return enabled() && prefetch_mode == MoERoutedExpertPrefetchMode::All;
        }

        void validate() const
        {
            if (io_threads < 1 || io_threads > 32)
                throw std::invalid_argument("MoE expert storage io_threads must be in [1, 32]");
            if (protected_denominator == 0 || protected_numerator > protected_denominator)
                throw std::invalid_argument("MoE expert storage SLRU protected ratio must be in [0, 1]");
            if (aging_factor == 0)
                throw std::invalid_argument("MoE expert storage TinyLFU aging_factor must be positive");
            if (speculative_prefetch_top_k < 0)
                throw std::invalid_argument("MoE expert storage speculative_prefetch_top_k must be non-negative");
        }

        bool operator==(const MoERoutedExpertStoragePolicy &) const noexcept = default;
    };

    /**
     * @brief Lifetime telemetry counters for CPU storage-backed routed-expert execution.
     *
     * Mirrors Issue #76 acceptance requirements: storage reads, bytes read,
     * hits/misses per phase (prefill/decode/verifier), promotions, evictions,
     * wave splits, and prefetch effectiveness.
     */
    struct CpuRoutedExpertStorageStats
    {
        std::uint64_t storage_reads = 0;
        std::uint64_t storage_bytes_read = 0;
        std::uint64_t storage_io_wait_ns = 0;
        std::uint64_t storage_repack_ns = 0;
        std::uint64_t storage_io_errors = 0;

        std::uint64_t cache_hits_prefill = 0;
        std::uint64_t cache_misses_prefill = 0;
        std::uint64_t cache_hits_decode = 0;
        std::uint64_t cache_misses_decode = 0;
        std::uint64_t cache_hits_verifier = 0;
        std::uint64_t cache_misses_verifier = 0;

        std::uint64_t promotions = 0;
        std::uint64_t evictions = 0;
        std::uint64_t admission_rejections = 0;
        std::uint64_t working_floor_wave_splits = 0;

        std::uint64_t prefetch_exact_issued = 0;
        std::uint64_t prefetch_exact_hits = 0;
        std::uint64_t prefetch_speculative_issued = 0;
        std::uint64_t prefetch_speculative_hits = 0;
        std::uint64_t prefetch_speculative_wasted = 0;
        std::uint64_t prefetch_inflight_joins = 0;

        std::uint64_t hopt_horizons_published = 0;
        std::uint64_t hopt_horizon_prefetch_issued = 0;
        std::uint64_t hopt_prefetch_overruns = 0;
        std::uint64_t hopt_prefetch_step_skips = 0;
        std::uint64_t hopt_safety_factor_milli = 950;
        std::uint64_t repack_parallel_tasks = 0;

        std::size_t total_slots = 0;
        std::size_t resident_slots = 0;
        std::size_t pinned_slots = 0;
        std::size_t working_floor_slots = 0;
        std::size_t slot_pool_bytes = 0;
        std::size_t staging_bytes = 0;
        std::size_t io_ring_queue_depth = 0;
        std::size_t repack_worker_count = 0;
        bool direct_io_active = false;
        bool io_ring_active = false;
        bool poisoned = false;

        [[nodiscard]] std::uint64_t totalHits() const noexcept
        {
            return cache_hits_prefill + cache_hits_decode + cache_hits_verifier;
        }

        [[nodiscard]] std::uint64_t totalMisses() const noexcept
        {
            return cache_misses_prefill + cache_misses_decode + cache_misses_verifier;
        }
    };

    class CpuRoutedExpertStorageCacheGeometry;

    /**
     * @brief Immutable planner-admitted CPU SSD routed-expert cache geometry bound to one stage/device.
     *
     * Persisted from MemoryPlanner into RuntimeConfig / InferenceRunnerConfig so runtime
     * cache construction consumes the exact per-owner PMA budgets (RoutedExpertWeights,
     * ExpertMigrationStaging, RetainedHostServiceStorage) and CPUStoragePlacement originally
     * admitted during planning without re-solving from summed plannedBytes().
     */
    struct AdmittedCpuRoutedExpertStorageGeometry
    {
        int world_rank = 0;
        DeviceId device = DeviceId::cpu();
        int first_layer = 0;
        int last_layer = -1; ///< Inclusive global last main layer covered by this geometry.
        std::shared_ptr<const CpuRoutedExpertStorageCacheGeometry> geometry;
    };
} // namespace llaminar2
