/**
 * @file CUDAExpertQ8Activation.cuh
 * @brief Warp publication of one original expert K32 activation packet.
 *
 * The original expert paths share denormal handling, scale rounding, and
 * quantization. Dense projection Q8 has a different contract and does not
 * use this entrypoint. No byte or launch ownership is introduced here.
 */
#pragma once

#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include <cuda_runtime.h>
#include <cstdint>

namespace llaminar2::cuda::moe
{
    /**
     * @brief Store one packet and its FP32 scale with the original warp XOR tree.
     * @param value Original rounded activation or SwiGLU output for this lane.
     * @param codes Existing aligned packet output, one byte per lane.
     * @param scaleOut Existing exact scale word, owned by lane zero.
     * @param lane Original element coordinate inside the K32 packet.
     */
    __device__ __forceinline__ void publishExpertK32(float value, std::int8_t *codes, float *scaleOut, int lane)
    {
        namespace q8 = llaminar2::device_q8_activation_contract;
        float maximum = q8::maximumAbsoluteValue(value, 0.0f);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            maximum = q8::maximumAbsoluteValue(maximum, __shfl_xor_sync(0xffffffffu, maximum, mask));
        const float scale = q8::scale(maximum);
        if (lane == 0) *scaleOut = scale;
        codes[lane] = static_cast<std::int8_t>(q8::quantize(value, scale));
    }
} // namespace llaminar2::cuda::moe
