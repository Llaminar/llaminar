/**
 * @file CUDAExpertDecodeSwiGLUK32.cuh
 * @brief Exact original warp-resident SwiGLU-to-K32 publication for CUDA experts.
 *
 * Dense projection packing and expert publication have different denormal
 * handling. Keep the expert quantization contract and its model-authored
 * clamp while allowing the same arithmetic to run in a larger resident grid.
 */
#pragma once

#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "CUDAExpertQ8Activation.cuh"
#include <cuda_runtime.h>

namespace llaminar2::cuda::moe
{
    /**
     * @brief Publish one original SwiGLU K32 packet directly from warp registers.
     * @param gate Original rounded per-lane gate projection.
     * @param up Original rounded per-lane up projection.
     * @param codes Destination for the complete packet.
     * @param scale_out Destination for the packet's FP32 scale word.
     * @param lane Lane owning one element of the complete packet.
     * @param swiglu_limit Exact model-authored asymmetric operand limit, or zero for unclamped SwiGLU.
     */
    __device__ __forceinline__ void publishExpertDecodeSwiGLUK32(
        float gate, float up, int8_t *codes, float *scale_out, int lane, float swiglu_limit)
    {
        // A non-positive limit retains the unclamped arithmetic.
        const float value = llaminar2::device_swiglu_contract::swigluValue(gate, up, swiglu_limit);
        publishExpertK32(value, codes, scale_out, lane);
    }
} // namespace llaminar2::cuda::moe
