/**
 * @file CUDALiveLaunchProof.cu
 * @brief Observe physically submitted CTAs; no bounds guard hides an oversized launch.
 */
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include <cooperative_groups.h>

#if CUDART_VERSION >= 13000
namespace
{
    /** @brief Configure the exact live grid, including disablement on an empty replay. */
    __global__ void selectGrid(cudaGraphDeviceNode_t handle, const unsigned *live, unsigned *failure)
    {
        const auto count = *live;
        auto error = cudaGraphKernelNodeSetEnabled(handle, count != 0);
        if (error == cudaSuccess && count != 0)
            error = cudaGraphKernelNodeSetGridDim(handle, dim3(count));
        *failure = static_cast<unsigned>(error);
    }

    /**
     * @brief Each resident CTA publishes one bit between true CUDA grid barriers.
     * @details A missing cooperative attribute must not be hidden by a
     * single-CTA success. Phase two reads every CTA's marker and records the
     * actually issued grid, leaving the guard outside the live mask untouched.
     */
    __global__ void publishCooperativeCoverage(unsigned *arrivals, unsigned *committed, unsigned *grids)
    {
        const auto grid = cooperative_groups::this_grid();
        if (!grid.is_valid() || gridDim.x > 32u || gridDim.y != 1u || gridDim.z != 1u)
            asm volatile("trap;");
        if (blockIdx.x == 0u && threadIdx.x == 0u)
            *arrivals = 0u;
        grid.sync();
        if (threadIdx.x == 0u)
            atomicOr(arrivals, 1u << blockIdx.x);
        grid.sync();
        if (blockIdx.x == 0u && threadIdx.x == 0u)
        {
            *committed = *arrivals;
            *grids += gridDim.x;
        }
    }

    /** @brief Each role replays its own captured shape, even if its predecessor is disabled. */
    __global__ void selectChain(cudaGraphDeviceNode_t first, cudaGraphDeviceNode_t second, unsigned *state)
    {
        auto error = cudaGraphKernelNodeSetEnabled(first, state[0] != 0u);
        if (error == cudaSuccess && state[0] != 0u)
            error = cudaGraphKernelNodeSetGridDim(first, dim3(state[0]));
        if (error == cudaSuccess)
            error = cudaGraphKernelNodeSetEnabled(second, state[1] != 0u);
        if (error == cudaSuccess && state[1] != 0u)
            error = cudaGraphKernelNodeSetGridDim(second, dim3(state[1]));
        state[4] = static_cast<unsigned>(error);
    }

    /** @brief Expose both second-role CTA count and the first role's full-completion edge. */
    __global__ void consumeFirstRole(unsigned *state)
    {
        atomicAdd(state + 3, 1u + state[2]);
    }

    /** @brief All submitted blocks execute this observable work. */
    __global__ void countBlocks(unsigned *count, unsigned *coverage)
    {
        atomicAdd(count, 1u);
        if (coverage && blockIdx.x < 32u)
            atomicOr(coverage, 1u << blockIdx.x);
    }
}
#endif

/** @brief Record a real launch binding into the production capture owner's frontier. */
cudaError_t recordCUDALiveLaunchProof(cudaStream_t stream, const unsigned *live, unsigned *count, unsigned *failure, unsigned *coverage)
{
#if CUDART_VERSION < 13000
    (void)stream; (void)live; (void)count; (void)failure; (void)coverage;
    return cudaErrorNotSupported;
#else
    cudaGraphDeviceNode_t unbound{};
    void *control_args[]{&unbound, &live, &failure};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(selectGrid);
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = control_args;
    void *work_args[]{&count, &coverage};
    cudaKernelNodeParams work{};
    work.func = reinterpret_cast<void *>(countBlocks);
    work.gridDim = work.blockDim = dim3(1);
    work.kernelParams = work_args;
    return llaminar2::appendCUDADeferredKernelLaunch(stream, control, 3u, work);
#endif
}

/** @brief Record two live roles in one contribution or across a real intervening captured operation. */
cudaError_t recordCUDALiveLaunchChainProof(cudaStream_t stream, unsigned *state, bool siblingSites, bool complete)
{
#if CUDART_VERSION < 13000
    (void)stream; (void)state; (void)siblingSites; (void)complete;
    return cudaErrorNotSupported;
#else
    cudaGraphDeviceNode_t first{}, second{};
    void *control_args[]{&first, &second, &state};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(selectChain);
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = control_args;
    auto *count = state + 2;
    unsigned *coverage = nullptr;
    void *first_args[]{&count, &coverage};
    void *second_args[]{&state};
    using llaminar2::CUDACapturedKernelWork;
    const CUDACapturedKernelWork roles[]{
        {{.func = reinterpret_cast<void *>(countBlocks), .gridDim = dim3(1), .blockDim = dim3(1),
          .kernelParams = first_args}},
        {{.func = reinterpret_cast<void *>(consumeFirstRole), .gridDim = dim3(1), .blockDim = dim3(1),
          .kernelParams = second_args}},
    };
    if (!siblingSites) return llaminar2::appendCUDADeferredKernelChain(stream, control, 3u, roles);
    using llaminar2::CUDASharedDeferredKernelGroup;
    auto group = std::make_shared<const CUDASharedDeferredKernelGroup>(CUDASharedDeferredKernelGroup{2});
    // Reject a foreign or out-of-order role before it can modify the graph.
    if (llaminar2::appendCUDASharedDeferredKernelChain(stream, group, 1, nullptr, 0, {roles + 1, 1}) != cudaErrorInvalidValue)
        return cudaErrorUnknown;
    auto status = llaminar2::appendCUDASharedDeferredKernelChain(stream, group, 0, &control, 3, {roles, 1});
    if (!complete) return status;
    if (status == cudaSuccess) status = cudaMemsetAsync(state + 5, 0, sizeof(unsigned), stream);
    if (status == cudaSuccess) status = llaminar2::appendCUDASharedDeferredKernelChain(stream, group, 1, nullptr, 0, {roles + 1, 1});
    if (status == cudaSuccess &&
        llaminar2::appendCUDASharedDeferredKernelChain(stream, group, 1, nullptr, 0, {roles + 1, 1}) != cudaErrorInvalidValue)
        return cudaErrorUnknown;
    return status;
#endif
}

/** @brief Cold check that the entire proof grid can be resident on this worker. */
cudaError_t admitCUDACooperativeLiveLaunchProof(int device, unsigned blocks)
{
#if CUDART_VERSION < 13000
    (void)device; (void)blocks;
    return cudaErrorNotSupported;
#else
    int enabled = 0, sm_count = 0, cta_per_sm = 0;
    auto status = cudaDeviceGetAttribute(&enabled, cudaDevAttrCooperativeLaunch, device);
    if (status == cudaSuccess)
        status = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
    if (status == cudaSuccess)
        status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&cta_per_sm, publishCooperativeCoverage, 32, 0);
    if (status != cudaSuccess) return status;
    return enabled && sm_count > 0 && cta_per_sm > 0 && blocks > 0u && blocks <= 32u &&
        blocks <= static_cast<unsigned>(sm_count) * static_cast<unsigned>(cta_per_sm)
        ? cudaSuccess : cudaErrorNotSupported;
#endif
}

/**
 * @brief Record one live cooperative publication through the original capture owner.
 * @param stream Explicit worker stream participating in capture.
 * @param live Device grid extent, bounded by the test's admitted residency.
 * @param failure Device CUDA status written by the selector.
 * @param arrivals Device CTA markers reset inside the cooperative grid.
 * @param committed Device mask observed only after all published markers.
 * @param grids Sum of actually launched CTAs across sequential imports.
 * @return Native recording status, without any alternative launch mode.
 */
cudaError_t recordCUDACooperativeLiveLaunchProof(cudaStream_t stream, const unsigned *live, unsigned *failure,
    unsigned *arrivals, unsigned *committed, unsigned *grids)
{
#if CUDART_VERSION < 13000
    (void)stream; (void)live; (void)failure; (void)arrivals; (void)committed; (void)grids;
    return cudaErrorNotSupported;
#else
    cudaGraphDeviceNode_t unbound{};
    void *control_args[]{&unbound, &live, &failure};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(selectGrid);
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = control_args;
    void *work_args[]{&arrivals, &committed, &grids};
    cudaKernelNodeParams work{};
    work.func = reinterpret_cast<void *>(publishCooperativeCoverage);
    work.gridDim = dim3(1);
    work.blockDim = dim3(32);
    work.kernelParams = work_args;
    return llaminar2::appendCUDADeferredKernelLaunch(stream, control, 3u, work,
        llaminar2::CUDACapturedKernelGrid::Cooperative);
#endif
}
