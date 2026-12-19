/**
 * @file DeepSeekV4PrefillTileReplay.cu
 * @brief Replay original BK64 math with live logical tile coordinates independent of CTA index.
 *
 * The fixture submits the real production tile body twice: once through its
 * conventional geometry, and once with a smaller resident grid reusing one
 * CTA scratch tile across multiple logical tiles. Device-side mutation
 * disables the work node on an empty replay.
 */
#include "DeepSeekV4PrefillTileReplay.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/cuda/gemm/CUDANativeQuantisedPrefillDevice.cuh"
#include <climits>

namespace llaminar2::test
{
namespace
{
    namespace tile = cuda::prefill;
    constexpr int kM = 16, kN = 64, kWM = 1, kWN = 4, kThreads = kWM * kWN * 32;
    constexpr unsigned kResidentCTAs = 3;

    /** @return Positive live row/column tile count without allocating a dense work directory. */
    __host__ __device__ unsigned ceilSize(unsigned n, unsigned divisor)
    { return n / divisor + (n % divisor != 0u); }

    /** @return Exact original serial fixture partition width, independent of actual geometry. */
    __host__ __device__ tile::CanonicalM1PartitionGeometry serial()
    { return {4, 2}; }

    /** @brief The fixture's checked shape is exactly one prepared source family and one fixed K. */
    bool valid(cudaStream_t stream, const PrefillTileReplayBinding &b)
    {
        return stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread && b.weights.valid() &&
            b.weights.k == 256 && b.weights.n > 0 && b.codes && b.scales && b.output && b.live &&
            b.issued && b.completed && b.capacity > 0 && b.capacity <= static_cast<unsigned>(INT_MAX / b.weights.n);
    }

#if CUDART_VERSION >= 13000
    /** @brief Publish the next native grid from exactly the authoritative live prefix. */
    __global__ void selectResidentTileGrid(cudaGraphDeviceNode_t handle, PrefillTileReplayBinding b)
    {
        const unsigned m = *b.live;
        if (m > b.capacity) __trap();
        const auto count = ceilSize(m, kM) * ceilSize(static_cast<unsigned>(b.weights.n), kN);
        if (cudaGraphKernelNodeSetEnabled(handle, count != 0u) != cudaSuccess ||
            (count && cudaGraphKernelNodeSetGridDim(handle, dim3(min(count, kResidentCTAs))) != cudaSuccess))
            __trap();
    }

    /** @brief Recycle one original shared bank across all live logical tensor-core tiles. */
    template<std::uint8_t Codebook>
    __global__ __launch_bounds__(kThreads, 2) void residentTileKernel(const __grid_constant__ PrefillTileReplayBinding b)
    {
        const unsigned m = *b.live;
        const unsigned rows = ceilSize(m, kM), cols = ceilSize(static_cast<unsigned>(b.weights.n), kN);
        const unsigned count = rows * cols;
        if (!m || m > b.capacity || gridDim.x != min(count, kResidentCTAs)) __trap();
        __shared__ tile::BK64TileScratch<Codebook, kM, kN, 1> scratch;
        if (threadIdx.x == 0u) atomicAdd(b.issued, 1u);
        for (auto work = blockIdx.x; work < count; work += gridDim.x)
        {
            tile::executeNativeQuantisedBK64Tile<Codebook, kM, kN, kWM, kWN, 1>(
                b.codes, b.weights.payload, native_quantised_scale::metadataPlanes(b.weights), b.output,
                b.scales, nullptr, nullptr, nullptr, static_cast<int>(m), b.weights.n, b.weights.k,
                1.0f, 0.0f, serial(), 1, {work / cols, work % cols, 0u}, scratch);
            __syncthreads(); // A subsequent tile can immediately repurpose the same shared banks.
            if (threadIdx.x == 0u) atomicAdd(b.completed, 1u);
        }
    }

    /** @brief Record the deferred owner/control pair without any host-read of live rows. */
    template<std::uint8_t Codebook>
    cudaError_t record(cudaStream_t stream, PrefillTileReplayBinding b)
    {
        cudaGraphDeviceNode_t unbound{};
        void *controllerArgs[]{&unbound, &b};
        cudaKernelNodeParams control{};
        control.func = reinterpret_cast<void *>(selectResidentTileGrid);
        control.gridDim = control.blockDim = dim3(1);
        control.kernelParams = controllerArgs;
        void *workArgs[]{&b};
        cudaKernelNodeParams work{};
        work.func = reinterpret_cast<void *>(residentTileKernel<Codebook>);
        work.gridDim = dim3(1);
        work.blockDim = dim3(kThreads);
        work.kernelParams = workArgs;
        return appendCUDADeferredKernelLaunch(stream, control, 2u, work);
    }
#endif

    /** @brief Submit the pre-existing explicit-grid tensor-core projection adapter. */
    template<std::uint8_t Codebook>
    cudaError_t original(cudaStream_t stream, PrefillTileReplayBinding b, unsigned m)
    {
        const auto grid = dim3(ceilSize(m, kM), ceilSize(static_cast<unsigned>(b.weights.n), kN));
        tile::nativeQuantisedTC_BK64<Codebook, kM, kN, kWM, kWN, 1><<<grid, kThreads, 0, stream>>>(
            b.codes, b.weights.payload, native_quantised_scale::metadataPlanes(b.weights), b.output,
            b.scales, nullptr, nullptr, nullptr, static_cast<int>(m), b.weights.n, b.weights.k, 1.0f, 0.0f, serial(), 1);
        return cudaGetLastError();
    }
}

cudaError_t recordResidentPrefillTileReplay(cudaStream_t stream, PrefillTileReplayBinding b)
{
#if CUDART_VERSION >= 13000
    if (!valid(stream, b)) return cudaErrorInvalidValue;
    switch (b.weights.codebook_id)
    {
        case 5: return record<5>(stream, b); // Original Q4_K asymmetry.
        case 19: return record<19>(stream, b); // Original Q8_0 symmetry.
        default: return cudaErrorInvalidValue;
    }
#else
    (void)stream; (void)b;
    return cudaErrorNotSupported;
#endif
}

cudaError_t submitOriginalPrefillTileReplay(cudaStream_t stream, PrefillTileReplayBinding b, unsigned m)
{
    if (!valid(stream, b) || !m || m > b.capacity) return cudaErrorInvalidValue;
    switch (b.weights.codebook_id)
    {
        case 5: return original<5>(stream, b, m);
        case 19: return original<19>(stream, b, m);
        default: return cudaErrorInvalidValue;
    }
}
} // namespace llaminar2::test
