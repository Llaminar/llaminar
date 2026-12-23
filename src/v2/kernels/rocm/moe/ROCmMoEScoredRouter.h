/**
 * @file ROCmMoEScoredRouter.h
 * @brief sqrt(softplus) score/hash routing around the ordinary ROCm softmax/top-k publishers.
 *
 * The transform replaces raw logits by log(s) for the selected experts and
 * -1e30 elsewhere, where s = sqrt(softplus(logit)). The unchanged softmax/top-k
 * kernels then select exactly that set with weights s / sum(s), and the route
 * scale is a separate FP32 multiply afterwards. All launches are capture-safe,
 * use the caller's exact stream and read live row counts on device.
 */
#pragma once

#include "kernels/IMoEKernel.h"
#include "kernels/common/MoERouterOwnedRows.h"

namespace llaminar2
{
    struct DeviceMoELayerRuntime;
    namespace rocm
    {
        /** @return The shared launch description of an installed scoring policy. */
        [[nodiscard]] MoERouterScoredRouting scoredRouting(const MoERouterScoringPolicy &policy) noexcept;

        /**
         * @brief Rewrite each live raw logit row in place, before the softmax/top-k launch.
         * @param partition Compact owned-row layout, or null when every row is local.
         * @param live_rows Device-owned live prefix, or null for all @p rows.
         * @return False for invalid operands or a native launch error.
         */
        bool transformScoredRouterLogits(float *logits, int rows, int experts, int top_k,
            const MoERouterScoredRouting &scored, const std::int32_t *live_rows,
            const DeviceRowPartition *partition, void *stream);

        /** @brief Scale the live published prefill route weights; a unit scale launches nothing. */
        bool scaleScoredRouteWeights(float *weights, int rows, int top_k, float scale,
            const std::int32_t *live_rows, void *stream);

        /** @brief Scale this participant's live compact routes; a unit scale launches nothing. */
        bool scaleScoredOwnedRoutes(MoERouterSelectedRoute *selected, int capacity, int top_k, float scale,
            const std::int32_t *live_rows, const DeviceRowPartition &partition, void *stream);

        /** @brief Scale the published decode routes and their optional legacy copy; a unit scale launches nothing. */
        bool scaleScoredRuntimeRoutes(DeviceMoELayerRuntime *runtime, float *legacy_weights, int top_k,
            float scale, void *stream);
    }
}
