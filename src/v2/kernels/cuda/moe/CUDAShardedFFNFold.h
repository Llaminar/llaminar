/**
 * @file CUDAShardedFFNFold.h
 * @brief Participant-local ordered routed fold with an ungated shared FFN contribution.
 */
#pragma once

#include "kernels/common/DeviceRowRange.h"

namespace llaminar2::cuda::moe
{
    /** @brief Original disjoint FP32 banks and original physical/live row authority. */
    struct UngatedShardFold
    {
        DeviceRowRange rows;
        int hidden;
        int top_k;
        const float *routes;
        const float *shared;
        float *routed;
        float *combined;
    };

    /** @brief Record one ordered fold/add before the explicit native FFN sum.
     * @note Counted rows require a CUDA 13 device-updated work node. No host readback.
     */
    bool launchUngatedShardFold(UngatedShardFold args, void *stream);
}
