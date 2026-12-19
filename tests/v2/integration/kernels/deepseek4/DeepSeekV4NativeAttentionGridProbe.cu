/**
 * @file DeepSeekV4NativeAttentionGridProbe.cu
 * @brief CUDA test leaf that witnesses the production selector's submitted shape.
 */
#include <cuda_runtime.h>

namespace llaminar2::deepseek4::cuda::test_detail
{
namespace
{
__global__ void publishSubmittedGrid(unsigned *dimensions)
{
    if (blockIdx.x || blockIdx.y || blockIdx.z || threadIdx.x || threadIdx.y || threadIdx.z) return;
    dimensions[0] = gridDim.x;
    dimensions[1] = gridDim.y;
    dimensions[2] = gridDim.z;
    dimensions[3] = blockDim.x;
    dimensions[4] = blockDim.y;
    dimensions[5] = blockDim.z;
}
}

/** @return Test-only work entry, never recorded in a production graph. */
void *submittedGridProbeEntry() noexcept
{
    return reinterpret_cast<void *>(publishSubmittedGrid);
}
}
