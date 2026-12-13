/**
 * @file MoEOverlayAsyncContentionPolicy.h
 * @brief Track 100 unmeasured async bus-contention floor and epoch publication fence defaults.
 *
 * Kept separate from DeviceMoERebalancePolicyShared.h so tuning or calibrating
 * the unmeasured async contention floor does not invalidate unrelated CUDA/ROCm
 * GEMM translation units.
 */
#pragma once

#include "DeviceMoERebalancePolicyShared.h"

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_MOE_CONTENTION_HD __host__ __device__
#else
#define LLAMINAR_MOE_CONTENTION_HD
#endif

namespace llaminar2::moe_rebalance_policy
{
    /**
     * @brief Conservative async bus-contention divisor (`transfer / 12` ~= 8.3%) when
     *        calibration runs without concurrent synthetic inference (`interference == 0`).
     *
     * Track 100 capacity price `mu`: calibrated on Switch #1 (`2xRTX 3090 + 4xMI50`)
     * to accept genuine high-ROI warmup skew while rejecting post-warmup tail noise
     * (`1.4..3.7 ms/cycle`) that otherwise adds PCIe/HBM2 contention and epoch churn
     * during active decode. Explicit non-zero measured interference is preserved verbatim.
     */
    constexpr uint64_t kDefaultUnmeasuredAsyncContentionDivisor = 12u;

    /**
     * @brief Conservative epoch-publication fence floor (`3.5 ms`) applied on certified
     *        production profiles when `publish_fence_ns == 0`, preventing low-ROI
     *        1-cycle tail swaps (`< 3.5 ms` gain) from churning across active decode cells.
     */
    constexpr uint64_t kDefaultCertifiedPublishFenceNs = 3'500'000u;

    /**
     * @brief Resolve effective async interference for Track 100 wall-time pricing.
     *
     * Preserves explicit positive measured interference verbatim; when calibration
     * ran with `synthetic_inference = false` (`inference_interference_ns == 0`),
     * applies the conservative unmeasured bus-contention floor `transfer / 12`.
     */
    LLAMINAR_MOE_CONTENTION_HD constexpr uint64_t effectiveAsyncInterferenceNs(
        uint64_t transfer_and_repack_ns,
        uint64_t inference_interference_ns) noexcept
    {
        return (inference_interference_ns > 0u)
                   ? inference_interference_ns
                   : (transfer_and_repack_ns /
                      kDefaultUnmeasuredAsyncContentionDivisor);
    }

    /**
     * @brief Track 100 async payoff helper incorporating the unmeasured contention floor.
     */
    LLAMINAR_MOE_CONTENTION_HD inline AsyncPayoffQuote evaluateAsyncPayoffWithContentionFloor(
        uint64_t window_service_gain_ns,
        uint64_t payoff_horizon_tokens,
        uint32_t routed_experts_per_token,
        uint64_t observed_activations,
        uint64_t transfer_and_repack_ns,
        uint64_t inference_interference_ns,
        uint64_t token_period_ns,
        uint64_t extra_async_delay_ns,
        uint64_t publish_fence_ns) noexcept
    {
        const uint64_t effective_interference_ns =
            (token_period_ns > 0u)
                ? effectiveAsyncInterferenceNs(
                      transfer_and_repack_ns, inference_interference_ns)
                : inference_interference_ns;
        return evaluateAsyncPayoff(
            window_service_gain_ns,
            payoff_horizon_tokens,
            routed_experts_per_token,
            observed_activations,
            transfer_and_repack_ns,
            effective_interference_ns,
            token_period_ns,
            extra_async_delay_ns,
            publish_fence_ns);
    }
} // namespace llaminar2::moe_rebalance_policy

#undef LLAMINAR_MOE_CONTENTION_HD
