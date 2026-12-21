/** @file CUDADeepSeekV4IngressFFN.cuh
 * @brief Stream each completed routed word directly into its one HC column.
 * Keeping the consume callback CTA-independent permits different resident
 * launch widths across ranks. Caller joins the grid before reading the trunk.
 */
#pragma once
#include "CUDADeepSeekV4DecodeIngress.h"
#include "kernels/cuda/ops/CUDACohortRouteBroadcast.cuh"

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
}
