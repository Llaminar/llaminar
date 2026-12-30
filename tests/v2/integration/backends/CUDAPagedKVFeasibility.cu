/**
 * @file CUDAPagedKVFeasibility.cu
 * @brief One step of the small page pool as native work of a captured graph.
 *
 * The first kernel takes the host's commands, plans the step and gives the
 * append and attention kernels their live grids. Every block that is launched
 * has work and counts itself, so a grid sized to capacity cannot pass.
 */
#include "PagedKVStepKernels.inl"
#include "backends/cuda/CUDADeferredKernelLaunch.h"

using namespace llaminar2::test::paged_kv;

#if CUDART_VERSION >= 13000
namespace
{
__device__ cudaError_t resize(cudaGraphDeviceNode_t node, int blocks)
{
    auto status = cudaGraphKernelNodeSetEnabled(node, blocks > 0);
    if (status == cudaSuccess && blocks > 0) status = cudaGraphKernelNodeSetGridDim(node, dim3(blocks));
    return status;
}

__global__ void beginStep(cudaGraphDeviceNode_t append, cudaGraphDeviceNode_t attend, State *state, const Ingress *ingress)
{
    apply(*state, *ingress);
    plan(*state);
    auto status = resize(append, state->append_count);
    if (status == cudaSuccess) status = resize(attend, state->row_count);
    state->launch_error = static_cast<std::uint32_t>(status);
}

__global__ void appendRows(State *state, float *frames) { appendBlock(*state, frames); }
__global__ void attendRow(State *state, const float *frames, float *output)
{
    __shared__ AttendScratch shared;
    attendBlock(*state, frames, output, shared);
}
__global__ void endStep(State *state) { commit(*state); }
}
#endif

/** @brief Record one complete step into the open capture of @p stream. */
cudaError_t recordCUDAPagedKVStep(cudaStream_t stream, State *state, const Ingress *ingress, float *frames, float *output)
{
#if CUDART_VERSION < 13000
    (void)stream; (void)state; (void)ingress; (void)frames; (void)output;
    return cudaErrorNotSupported;
#else
    cudaGraphDeviceNode_t append{}, attend{};
    void *begin_args[]{&append, &attend, &state, &ingress};
    cudaKernelNodeParams begin{};
    begin.func = reinterpret_cast<void *>(beginStep);
    begin.gridDim = begin.blockDim = dim3(1);
    begin.kernelParams = begin_args;
    void *append_args[]{&state, &frames};
    void *attend_args[]{&state, &frames, &output};
    const llaminar2::CUDACapturedKernelWork work[]{
        {{.func = reinterpret_cast<void *>(appendRows), .gridDim = dim3(1), .blockDim = dim3(kWidth), .kernelParams = append_args}},
        {{.func = reinterpret_cast<void *>(attendRow), .gridDim = dim3(1), .blockDim = dim3(kWidth), .kernelParams = attend_args}},
    };
    const auto status = llaminar2::appendCUDADeferredKernelChain(stream, begin, 4u, work);
    if (status != cudaSuccess) return status;
    endStep<<<1, 1, 0, stream>>>(state);
    return cudaGetLastError();
#endif
}
