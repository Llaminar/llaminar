/**
 * @file MTPDeviceGenerationPolicy.h
 * @brief Converts request-level MTP policy into the fixed device-controller ABI.
 *
 * MTP request policy is authored once by the orchestration layer and admitted
 * into a retained graph family.  This header owns the only conversion from the
 * host-facing runtime configuration (including floating-point thresholds) to
 * the integer-only policy consumed by CUDA, ROCm, and CPU controller tests.
 * Keeping that conversion here prevents setup graphs and live request code
 * from independently deriving subtly different depth bounds.
 */

#pragma once

#include "../config/RuntimeConfig.h"
#include "../../kernels/common/SamplingMath.h"

#include <cmath>

namespace llaminar2
{
    /**
     * @brief Seal one request's MTP depth policy into the device controller ABI.
     * @param mtp Complete active request configuration.
     * @return Fixed-width policy suitable for request admission.
     *
     * Floating-point rates are converted exactly once at the host admission
     * boundary.  Captured kernels subsequently compare integer PPM counters in
     * a fixed arithmetic order. Invalid host values deliberately produce an
     * invalid device policy; this function never clamps or substitutes a
     * different execution mode.
     */
    [[nodiscard]] inline sampling_math::DeviceGenerationPolicy
    resolveMTPDeviceGenerationDepthPolicy(const MTPRuntimeConfig &mtp)
    {
        using sampling_math::DeviceGenerationPolicy;
        using sampling_math::DeviceGenerationPolicyMode;

        const auto rate_to_ppm = [](double rate) -> int
        {
            if (!std::isfinite(rate) || rate < 0.0 || rate > 1.0)
                return -1;
            return static_cast<int>(std::llround(
                rate * DeviceGenerationPolicy::kRateScale));
        };

        DeviceGenerationPolicy policy;
        const MTPDepthPolicyConfig depth = resolveMTPDepthPolicyConfig(mtp);
        switch (mtp.depth_policy.mode)
        {
        case MTPDepthPolicyMode::Fixed:
            policy.mode = DeviceGenerationPolicyMode::Fixed;
            policy.minimum_depth = mtp.draft_tokens;
            policy.maximum_depth = mtp.draft_tokens;
            policy.initial_depth = mtp.draft_tokens;
            break;
        case MTPDepthPolicyMode::Observe:
            policy.mode = DeviceGenerationPolicyMode::Observe;
            policy.minimum_depth = depth.min_depth;
            policy.maximum_depth =
                resolveMTPMaximumExecutionDraftDepth(mtp);
            policy.initial_depth = resolveMTPDepthPolicyInitialDepth(
                depth,
                mtp.draft_tokens,
                mtp.verify_mode);
            break;
        case MTPDepthPolicyMode::Dynamic:
            policy.mode = DeviceGenerationPolicyMode::Dynamic;
            policy.minimum_depth = depth.min_depth;
            policy.maximum_depth =
                resolveMTPMaximumExecutionDraftDepth(mtp);
            policy.initial_depth = resolveMTPDepthPolicyInitialDepth(
                depth,
                mtp.draft_tokens,
                mtp.verify_mode);
            break;
        default:
            // Zero depth is rejected by DeviceGenerationPolicy::valid().
            policy = DeviceGenerationPolicy::fixed(0);
            break;
        }

        policy.window_size = depth.window_size;
        policy.minimum_samples = depth.min_samples;
        policy.cooldown_steps = depth.cooldown_steps;
        policy.promote_consecutive_windows =
            depth.promote_consecutive_windows;
        policy.promote_full_accept_rate_ppm =
            rate_to_ppm(depth.promote_full_accept_rate);
        policy.demote_zero_accept_rate_ppm =
            rate_to_ppm(*depth.demote_zero_accept_rate);
        policy.demote_acceptance_rate_ppm =
            rate_to_ppm(depth.demote_acceptance_rate);
        policy.learned = {
            .enabled = depth.use_generated_policy && depth.mode == MTPDepthPolicyMode::Dynamic,
            .backend = depth.backend, .model_class = depth.model_class,
            .verify_mode = mtp.verify_mode, .scope = depth.scope};
        // Native single-stage CUDA DynamicDeviceEnvelope / BoundedLogicalBucket
        // graphs lower per-slot conditional IF nodes inside a single captured
        // parent graph, enabling zero-sync mid-transaction per-hop stopping
        // (Track 106). Multi-stage pipelines run HostScheduledCapturedTransactions
        // with fixed per-transaction branch widths and must never enable
        // mid-transaction per-hop selector mutation.
        policy.enable_per_hop_stopping =
            policy.mode == DeviceGenerationPolicyMode::Dynamic &&
            depth.backend == MTPDepthPolicyBackend::CUDA &&
            depth.scope.pp_stages <= 1u &&
            depth.scope.verifier_width_policy !=
                MTPVerifierPhysicalWidthPolicy::ExactLogicalRows;
        return policy;
    }
    /**
     * @brief Build a query-only positive-depth envelope for host-owned MTP responses.
     * @param mtp Existing complete execution request, including its permitted maximum.
     * @return Ordinary visibility or a fixed maximum-depth visibility envelope.
     *
     * This record is consumed ONLY by sparse-query admission. It is never
     * installed into a CPU depth controller or a native generation controller.
     * CPU dynamic policies may legitimately demote to zero and later promote;
     * that ordinary zero branch is bounded by the same positive maximum envelope.
     * Native resident policy conversion/validity remains deliberately unchanged.
     */
    [[nodiscard]] inline sampling_math::DeviceGenerationPolicy
    resolveSparseQueryHostDepthEnvelope(const MTPRuntimeConfig &mtp)
    {
        return mtp.enabled
            ? sampling_math::DeviceGenerationPolicy::fixed(resolveMTPMaximumExecutionDraftDepth(mtp))
            : sampling_math::DeviceGenerationPolicy::ordinary();
    }

}
