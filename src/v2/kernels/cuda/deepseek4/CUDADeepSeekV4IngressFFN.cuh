/** @file CUDADeepSeekV4IngressFFN.cuh
 * @brief Stream each completed routed word directly into its one HC column.
 * Keeping the consume callback CTA-independent permits different resident
 * launch widths across ranks. Caller joins the grid before reading the trunk.
 */
#pragma once
#include "CUDADeepSeekV4DecodeIngress.h"
#include "kernels/cuda/ops/CUDACohortRouteBroadcast.cuh"
#include "kernels/cuda/ops/CUDAInlineRankSum.cuh"

namespace llaminar2::deepseek4::cuda
{
    /** @brief The shared SUM is always the left operand, rounded before HC. */
    template<class Emit>
    __device__ __forceinline__ void visitFFNColumns(const IngressFFN &prior, unsigned rows,
        unsigned width, Emit emit)
    {
        if (prior.cohort.topK)
        {
            ::llaminar2::cuda::cohort_route::publish(prior.cohort, rows, width,
                [&](unsigned i, float routed) { emit(i, __fadd_rn(prior.write.block[i], routed)); });
            return;
        }
        for (auto i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * width; i += gridDim.x * blockDim.x)
            emit(i, prior.column(i));
    }

    /** @brief One decode row: receive the preceding FFN sum here when the graph declared it inline. The caller joins
     * the grid after this and then retires the exchange. */
    template<class Emit>
    __device__ __forceinline__ void visitDecodeFFNColumns(const IngressFFN &prior, unsigned width, Emit emit)
    {
        namespace inlined = ::llaminar2::cuda::inline_rank_sum;
        if (!prior.sum.endpoints)
        {
            visitFFNColumns(prior, 1u, width, emit);
            return;
        }
        for (auto i = blockIdx.x * blockDim.x + threadIdx.x; i < width; i += gridDim.x * blockDim.x)
            emit(i, inlined::receive(prior.sum, i, prior.write.block[i], inlined::epochOf(prior.sum, i)));
    }
    /** @brief Close the exchange opened by visitDecodeFFNColumns, after the grid join. */
    __device__ __forceinline__ void retireDecodeFFNSum(const IngressFFN &prior, unsigned width)
    {
        if (prior.sum.endpoints && !blockIdx.x) ::llaminar2::cuda::inline_rank_sum::retire(prior.sum, width);
    }
}
