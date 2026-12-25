/**
 * @file CUDADenseK32Activation.cuh
 * @brief Single original dense CUDA K32 activation publication.
 *
 * Dense projections use CUDA's original fast-math FP32 scale and clamp.
 * Expert routes with a separate non-FTZ contract do not use this helper.
 */
#pragma once
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "kernels/common/PublishedActivationQ8.h"
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::retained_projection
{
    /**
     * @brief Publish the original dense 32-lane CUDA activation packet.
     * @param val One logical activation assigned to the caller's warp lane.
     * @param dst_codes Exact output packet [32] of original signed codes.
     * @param dst_scale Matching original scale published only by lane zero.
     * @param lane Actual warp lane within the 32-value block.
     * @return Original signed code, for an optional existing asymmetric block sum.
     */
    __device__ __forceinline__ int32_t quantizeDenseK32Warp(
        float val, int8_t *dst_codes, float *dst_scale, unsigned lane)
    {
        float abs_val = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            abs_val = fmaxf(abs_val, __shfl_xor_sync(0xffffffffu, abs_val, mask));
        const float scale = (abs_val > 0.0f) ? (abs_val / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;
        if (lane == 0u)
            *dst_scale = scale;
        const float qval = val * inv_scale;
        const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, qval))));
        dst_codes[lane] = static_cast<int8_t>(q);
        return q;
    }

    /**
     * @brief Write one 32-value block of @p row in the layout of the separate quantizer, sum included.
     * @param column First column of the block; every lane of the warp holds one value of it.
     */
    __device__ __forceinline__ void publishDenseK32Warp(
        const llaminar2::ActivationQ8Target &target, float value, int row, int column, unsigned lane)
    {
        const int block = column / 32;
        const std::size_t offset = static_cast<std::size_t>(row) * target.columns + column;
        float *scale = target.scales + static_cast<std::size_t>(row) * (target.columns / 32) + block;
        if (target.format == llaminar2::ActivationQ8Format::Expert)
        {
            namespace contract = llaminar2::device_q8_activation_contract;
            float largest = contract::maximumAbsoluteValue(value, 0.0f);
#pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1)
                largest = contract::maximumAbsoluteValue(largest, __shfl_xor_sync(0xffffffffu, largest, mask));
            const float block_scale = contract::scale(largest);
            if (lane == 0u) *scale = block_scale;
            target.codes[offset + lane] = static_cast<int8_t>(contract::quantize(value, block_scale));
            return; // No reader of this format has weights with a zero point.
        }
        int32_t sum = quantizeDenseK32Warp(value, target.codes + offset, scale, lane);
        if (!target.sums) return;
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            sum += __shfl_xor_sync(0xffffffffu, sum, mask);
        if (lane == 0u)
            target.sums[static_cast<std::size_t>(block) * target.rows + row] = sum;
    }

} // namespace llaminar2::cuda::retained_projection
