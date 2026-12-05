/**
 * @file ROCmDenseK32Activation.cuh
 * @brief Single original dense K32 activation publication (HIP).
 *
 * HIP twin of the dense CUDA K32 activation: the same fast-math FP32 scale
 * and clamp, computed inside an explicit 32-lane arithmetic subgroup (the
 * hardware wave width differs between gfx906 and gfx1100, so the shuffles are
 * pinned to width 32 with a 64-bit full-lane mask).
 */
#pragma once
#include <hip/hip_runtime.h>
#include <cstdint>

#include <cmath>

namespace llaminar2::rocm::retained_projection
{
    /**
     * @brief Publish the original dense 32-lane activation packet.
     * @param val One logical activation assigned to the caller's warp lane.
     * @param dst_codes Exact output packet [32] of original signed codes.
     * @param dst_scale Matching original scale published only by lane zero.
     * @param lane Actual lane within the 32-value block.
     * @return Original signed code, for an optional existing asymmetric block sum.
     */
    __device__ __forceinline__ int32_t quantizeDenseK32Warp(
        float val, int8_t *dst_codes, float *dst_scale, unsigned lane)
    {
        float abs_val = fabsf(val);
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            abs_val = fmaxf(abs_val, __shfl_xor_sync(0xffffffffffffffffull, abs_val, mask, 32));
        const float scale = (abs_val > 0.0f) ? (abs_val / 127.0f) : 1.0f;
        const float inv_scale = 1.0f / scale;
        if (lane == 0u)
            *dst_scale = scale;
        const float qval = val * inv_scale;
        const int32_t q = static_cast<int32_t>(rintf(fminf(127.0f, fmaxf(-127.0f, qval))));
        dst_codes[lane] = static_cast<int8_t>(q);
        return q;
    }
} // namespace llaminar2::rocm::retained_projection
