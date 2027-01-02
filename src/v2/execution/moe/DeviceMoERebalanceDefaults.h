/**
 * @file DeviceMoERebalanceDefaults.h
 * @brief Lightweight canonical default constants for MoE rebalance policy.
 *
 * Extracted from DeviceMoERebalancePolicyShared.h so configuration headers
 * (RuntimeConfig.h, DebugEnv.h) can retain C++20 aggregate default member
 * initializers without pulling 3,000+ lines of device policy logic into
 * hundreds of non-rebalance translation units.
 */

#pragma once

#include <cstdint>

namespace llaminar2::moe_rebalance_policy
{
    constexpr uint32_t kPlanExpertPayloadArrival = 1u;
    constexpr uint32_t kPlanResidentExpertAssignment = 2u;
    constexpr uint32_t kPlanOwnershipTransfer = 3u;
    constexpr uint32_t kMaxPolicyParticipants = 8u;
    /** Mathematical floor of a max/min ratio expressed per mille (1.0). */
    constexpr uint32_t kMinimumDynamicImbalanceThresholdPerMille = 1000u;
    constexpr uint32_t kDefaultDynamicImbalanceThresholdPerMille = 1300u;
    constexpr uint32_t kDefaultDynamicMinImprovementPerMille = 0u;
    constexpr uint32_t kDefaultDynamicScoreMarginPerMille = 1250u;
    /** Default 2-hit admission filter: minimum hits in the current window. */
    constexpr uint32_t kDefaultAdmissionMinHits = 2u;
    /** Default 2-hit admission filter: minimum saturating seen-window count. */
    constexpr uint32_t kDefaultAdmissionMinSeen = 2u;
    /** Default wave interval for 2-bit seen-window right-shift decay (`>>= 1`). */
    constexpr uint32_t kDefaultAdmissionDecayWavePeriod = 4u;
    /** Default per-layer cycle cap during Prefill shadow priming waves. */
    constexpr uint32_t kDefaultPrefillPrimeMaxCyclesPerLayer = 2u;
    /** Token stride triggering bounded multi-wave prefill priming on long (20K/32K/64K+) prompts. */
    constexpr uint64_t kDefaultPrefillPrimeMultiWaveStrideTokens = 10000u;
    /** Hard upper bound on consecutive PrefillPrime waves emitted from one long prompt boundary. */
    constexpr uint32_t kDefaultPrefillPrimeMaxMultiWaves = 6u;
    /** Default initial decode maintenance cadence window in completed tokens. */
    constexpr uint32_t kDefaultMaintenanceWindowTokens = 16u;
    /** Default interactive adaptive cadence ceiling in completed tokens. */
    constexpr uint32_t kDefaultMaintenanceMaxWindowTokens = 128u;
    /** Maximum paired ownership swaps considered for one routed layer. */
    constexpr uint32_t kDefaultDynamicMaxSwapsPerLayer = 4u;
    /** Maximum device-authored command records retained for one wave. */
    constexpr uint32_t kDefaultDynamicMaxPlanEntriesPerWave = 32u;
    constexpr uint64_t kDefaultDynamicMinWindowActivations = 64u;
    /** Routed-token horizon of the payoff test in device-resident controllers, which cannot observe step times. */
    constexpr uint64_t kDefaultMigrationPayoffHorizonTokens = 256u;
    /** Portable physical migration-cycle capacity retained by default. */
    constexpr uint32_t kDefaultMigrationTransferSlots = 16u;
    /**
     * Default when experts live on GPUs and CPUs. A wave publishes between two graph runs, and a long
     * prefill chunk allows only one, so its size bounds how fast a placement adapts. Measured on
     * DeepSeek-V4 with two H100 and two sockets: four prompts of 32,000 tokens take 81 s instead of 89 s.
     */
    constexpr uint32_t kDefaultMixedTierMigrationTransferSlots = 32u;
    /** Portable default for the per-GPU background migration stream pool. */
    constexpr uint32_t kDefaultMigrationExecutionStreams = 4u;
    constexpr uint32_t kDefaultDeviceMinLoadSpreadImprovementDivisor = 15u;
} // namespace llaminar2::moe_rebalance_policy
