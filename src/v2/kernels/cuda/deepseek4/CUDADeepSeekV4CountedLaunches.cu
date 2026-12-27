/**
 * @file CUDADeepSeekV4CountedLaunches.cu
 * @brief The control kernel of a counted chain, and its recording.
 */
#include "CUDADeepSeekV4CountedLaunches.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4
{
namespace
{
#if CUDART_VERSION >= 13000
    static_assert(CUDACountedLaunches::kMost == 8);
    struct Grids
    {
        CUDACountedGrid grid[CUDACountedLaunches::kMost];
    };
    /** @brief One thread sizes one launch. The capture binds the first `launches` handles; the others stay zero. */
    __global__ void sizeCountedLaunchesKernel(cudaGraphDeviceNode_t n0, cudaGraphDeviceNode_t n1, cudaGraphDeviceNode_t n2, cudaGraphDeviceNode_t n3,
        cudaGraphDeviceNode_t n4, cudaGraphDeviceNode_t n5, cudaGraphDeviceNode_t n6, cudaGraphDeviceNode_t n7, const Grids grids, unsigned launches)
    {
        const cudaGraphDeviceNode_t nodes[]{n0, n1, n2, n3, n4, n5, n6, n7};
        const unsigned i = threadIdx.x;
        if (i >= launches) return;
        const CUDACountedGrid &g = grids.grid[i];
        const int count = *g.count;
        if (count < 0 || count > g.capacity) __trap();
        const auto rows = static_cast<unsigned>(min(count, g.kept));
        const unsigned blocks = !rows ? 0u : g.fixed ? g.fixed : (rows * g.tasks + g.tasksPerBlock - 1u) / g.tasksPerBlock * g.tiles;
        if (cudaGraphKernelNodeSetEnabled(nodes[i], blocks != 0u) != cudaSuccess || (blocks && cudaGraphKernelNodeSetGridDim(nodes[i], dim3(blocks)) != cudaSuccess)) __trap();
    }
#endif
}

CUDACountedLaunches::Launch &CUDACountedLaunches::open(const void *kernel, const CUDACountedGrid &g, unsigned threads, std::size_t sharedBytes)
{
    if (size_ == kMost) throw std::invalid_argument("DeepSeek-V4 counted launches: the chain is full");
    if (!kernel || !threads || !g.count || g.capacity <= 0 || g.kept <= 0 || !g.tasks || !g.tasksPerBlock || !g.tiles)
        throw std::invalid_argument("DeepSeek-V4 counted launches: a launch has no kernel or an incomplete grid");
    grids_[size_] = g;
    Launch &to = launches_[size_++];
    to = {};
    to.kernel = kernel;
    to.threads = threads;
    to.sharedBytes = sharedBytes;
    return to;
}

void CUDACountedLaunches::put(Launch &to, const void *value, std::size_t bytes, std::size_t alignment)
{
    const auto at = (to.used + alignment - 1u) / alignment * alignment;
    if (alignment > 16u || at + bytes > kArgumentBytes) throw std::invalid_argument("DeepSeek-V4 counted launches: the arguments of a launch are too large");
    std::memcpy(to.bytes.data() + at, value, bytes);
    to.offsets[to.arguments++] = at;
    to.used = at + bytes;
}

void CUDACountedLaunches::record(void *exactStream)
{
    const auto stream = static_cast<cudaStream_t>(exactStream);
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread || !size_)
        throw std::invalid_argument("DeepSeek-V4 counted launches: an empty chain or no explicit stream");
#if CUDART_VERSION >= 13000
    cudaGraphDeviceNode_t handles[kMost]{};
    Grids grids{};
    auto launches = static_cast<unsigned>(size_);
    void *controlArguments[kMost + 2]{};
    void *arguments[kMost][kArguments]{};
    CUDACapturedKernelWork work[kMost]{};
    for (std::size_t i = 0; i < kMost; ++i) controlArguments[i] = &handles[i];
    controlArguments[kMost] = &grids;
    controlArguments[kMost + 1] = &launches;
    for (std::size_t i = 0; i < size_; ++i)
    {
        Launch &from = launches_[i];
        grids.grid[i] = grids_[i];
        for (std::size_t a = 0; a < from.arguments; ++a) arguments[i][a] = from.bytes.data() + from.offsets[a];
        auto &to = work[i].params;
        to.func = const_cast<void *>(from.kernel);
        to.gridDim = dim3(1); // The control launch sets the real grid.
        to.blockDim = dim3(from.threads);
        to.sharedMemBytes = from.sharedBytes;
        to.kernelParams = arguments[i];
    }
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(sizeCountedLaunchesKernel);
    control.gridDim = dim3(1);
    control.blockDim = dim3(static_cast<unsigned>(kMost));
    control.kernelParams = controlArguments;
    const auto status = appendCUDADeferredKernelChain(stream, control, std::size(controlArguments), std::span{work, size_});
    size_ = 0;
    if (status != cudaSuccess) throw std::runtime_error(std::string("DeepSeek-V4 counted launches: ") + cudaGetErrorString(status));
#else
    throw std::runtime_error("DeepSeek-V4 counted launches require CUDA 13");
#endif
}
} // namespace llaminar2::deepseek4
