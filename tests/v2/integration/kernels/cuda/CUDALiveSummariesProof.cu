/**
 * @file CUDALiveSummariesProof.cu
 * @brief A kernel that counts its blocks, launched in place of a layer's attention.
 */
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/cuda/paged/CUDAPagedAttention.h"

namespace
{
__global__ void countBlocks(unsigned *count) { if (threadIdx.x == 0) atomicAdd(count, 1u); }
} // namespace

cudaError_t recordCountedLayer(llaminar2::cuda::paged::LiveSummaries &live, unsigned *count, cudaStream_t stream)
{
    void *arguments[]{&count};
    llaminar2::CUDACapturedKernelWork work{};
    work.params.func = reinterpret_cast<void *>(countBlocks);
    work.params.gridDim = dim3(1);
    work.params.blockDim = dim3(32);
    work.params.kernelParams = arguments;
    return live.record(work, stream);
}
