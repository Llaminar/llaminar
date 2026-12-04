/**
 * @file CUDAOriginalBF16RouterLogits.cuh
 * @brief Original CUDA BF16 router-logit arithmetic for one live row and expert.
 *
 * The input is the original FP32 row (no activation rerounding). Each lane
 * consumes increasing-K values on its original stride; the warp and block
 * folds keep the exact descending shuffle tree of the standalone CUDA router.
 */
#pragma once

#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace llaminar2::cuda::moe
{
    /**
     * @brief Publish one original FP32 score from prepared BF16 weights.
     * @param hidden Exact original FP32 row.
     * @param gate Prepared immutable BF16 expert row.
     * @param destination The original FP32 logit for these logical coordinates.
     * @param width Original positive hidden width.
     * @param warpSums CTA-owned storage; reusable only after lane zero finishes the reduction.
     * @pre Whole original router-width CTA participates, with no row or expert tail admitted here.
     */
    __device__ __forceinline__ void publishOriginalBF16RouterLogit(const float *hidden,
        const __nv_bfloat16 *gate, float *destination, int width, float (&warpSums)[32])
    {
        float sum = 0.0f;
        for (int j = threadIdx.x; j < width; j += blockDim.x)
            sum += hidden[j] * __bfloat162float(gate[j]);
        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);

        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int warps = blockDim.x >> 5;
        if (lane == 0) warpSums[warp] = sum;
        __syncthreads();
        if (warp == 0)
        {
            float result = lane < warps ? warpSums[lane] : 0.0f;
            for (int offset = 16; offset > 0; offset >>= 1)
                result += __shfl_down_sync(0xffffffffu, result, offset);
            if (lane == 0) *destination = result;
        }
    }

    inline constexpr unsigned kBF16RouterRowTile = 4u;

    /**
     * @brief Publish a live token tile against one original BF16 expert row.
     * Each CTA loads an expert coefficient once for up to four independent
     * FP32 rows. Per-row increasing-K FMA chains, warp shuffle edges and
     * the final inter-warp fold are unchanged from the one-row primitive.
     * @param hidden First live FP32 activation row, with row pitch width.
     * @param gate One prepared immutable BF16 expert row.
     * @param destination First live FP32 result for this expert.
     * @param width Original hidden-state extent, also the activation pitch.
     * @param scorePitch Original distance between successive token logits for this expert.
     * @param live Number of live token rows in this tile, from one to four.
     * @param warpSums CTA-private scratch, reusable after the caller joins all lanes.
     * @pre All lanes run with the original router block width and the same live extent.
     */
    __device__ __forceinline__ void publishOriginalBF16RouterLogitTile(const float *hidden,
        const __nv_bfloat16 *gate, float *destination, int width, unsigned scorePitch,
        unsigned live, float (&warpSums)[kBF16RouterRowTile][32])
    {
        float sums[kBF16RouterRowTile]{};
        for (int j = threadIdx.x; j < width; j += blockDim.x)
        {
            const float coefficient = __bfloat162float(gate[j]);
#pragma unroll
            for (unsigned row = 0; row < kBF16RouterRowTile; ++row)
                if (row < live)
                    sums[row] += hidden[static_cast<std::size_t>(row) * width + j] * coefficient;
        }

        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int warps = blockDim.x >> 5;
#pragma unroll
        for (unsigned row = 0; row < kBF16RouterRowTile; ++row)
        {
            if (row < live)
            {
                float sum = sums[row];
                for (int offset = 16; offset > 0; offset >>= 1)
                    sum += __shfl_down_sync(0xffffffffu, sum, offset);
                if (lane == 0) warpSums[row][warp] = sum;
            }
        }
        __syncthreads();
        if (warp == 0)
        {
#pragma unroll
            for (unsigned row = 0; row < kBF16RouterRowTile; ++row)
            {
                if (row < live)
                {
                    float sum = lane < warps ? warpSums[row][lane] : 0.0f;
                    for (int offset = 16; offset > 0; offset >>= 1)
                        sum += __shfl_down_sync(0xffffffffu, sum, offset);
                    if (lane == 0) destination[static_cast<std::size_t>(row) * scorePitch] = sum;
                }
            }
        }
    }
} // namespace llaminar2::cuda::moe
