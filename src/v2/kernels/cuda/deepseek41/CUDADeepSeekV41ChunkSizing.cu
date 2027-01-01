/**
 * @file CUDADeepSeekV41ChunkSizing.cu
 * @brief The control launch of a chunk graph.
 */
#include "CUDADeepSeekV41ChunkSizing.h"

#include <algorithm>
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek41::cuda_grid
{
namespace
{
/** @brief Operands of the control launch. */
struct ChunkSizingImage
{
    ChunkExtentWords words;
    int launches = 0;
    SizedLaunchImage launch[IChunkSizing::kMaxLaunches];
};
static_assert(sizeof(ChunkSizingImage) + IChunkSizing::kMaxLaunches * sizeof(cudaGraphDeviceNode_t) <= 32764);

__device__ __forceinline__ void sizeLaunch(cudaGraphDeviceNode_t node, const SizedLaunchImage &launch, int rows, int rowsAfter, bool first, int next)
{
    const int live = launch.rows == SizedRows::Layer ? trailingRows(launch.inputLimit, rows, rowsAfter) : launch.rows == SizedRows::FirstWindow ? (first ? rows : 0) : next;
    const int blocks = live > 0 ? launch.work.blocks(live) : launch.work.least;
    auto status = cudaGraphKernelNodeSetEnabled(node, blocks > 0);
    if (status == cudaSuccess && blocks > 0) status = cudaGraphKernelNodeSetGridDim(node, dim3(static_cast<unsigned>(blocks)));
    // A launch with the size of an earlier chunk would compute other rows than this one has.
    if (status != cudaSuccess) __trap();
}

#define DSV41_4(X, n) X(n##0) X(n##1) X(n##2) X(n##3)
#define DSV41_8(X, n) DSV41_4(X, n) X(n##4) X(n##5) X(n##6) X(n##7)
#define DSV41_LAUNCHES(X) DSV41_8(X, 0) DSV41_8(X, 1) DSV41_8(X, 2) DSV41_8(X, 3) DSV41_8(X, 4) DSV41_8(X, 5) DSV41_8(X, 6) DSV41_8(X, 7) DSV41_8(X, 8) DSV41_8(X, 9) DSV41_8(X, a) DSV41_8(X, b)
#define DSV41_PARAMETER(n) cudaGraphDeviceNode_t node##n,
#define DSV41_SIZE(n) if (index < image.launches) sizeLaunch(node##n, image.launch[index++], rows, after, first, next);
/**
 * @brief Publish the rows behind the chunk and give every launch of the graph its blocks; one thread.
 * @details The handles are arguments because the graph fills them in. Each one is used by its name: an array of them would be private memory.
 */
__global__ void sizeChunkLaunches(DSV41_LAUNCHES(DSV41_PARAMETER) const __grid_constant__ ChunkSizingImage image)
{
    const auto &w = image.words;
    const int rows = w.rows ? *w.rows : w.capacity;
    int before = 0, after = 0;
    if (w.requestRows)
    {
        before = *w.position - *w.requestPosition;
        after = *w.requestRows - before - rows;
    }
    if (rows <= 0 || rows > w.capacity || before < 0 || after < 0) __trap();
    if (w.rowsAfter) *w.rowsAfter = after;
    if (w.blocks)
        for (int i = 0; i < image.launches; ++i) w.blocks[i] = 0;
    const bool first = before == 0;
    const int next = min(after, w.nextCapacity);
    int index = 0;
    DSV41_LAUNCHES(DSV41_SIZE)
}
#undef DSV41_SIZE
#undef DSV41_PARAMETER
#undef DSV41_LAUNCHES
#undef DSV41_8
#undef DSV41_4

[[noreturn]] void refuse(const char *message) { throw std::logic_error(std::string("DeepSeek-V4.1 chunk sizing: ") + message); }
} // namespace

CUDAChunkSizing::CUDAChunkSizing(DeviceId device, const ChunkExtentWords &words) : device_(device.ordinal), words_(words) {}

int CUDAChunkSizing::reserve()
{
    if (launches_.size() == static_cast<std::size_t>(kMaxLaunches)) refuse("a graph has more launches than the control launch can size");
    launches_.emplace_back();
    sealed_.push_back(false);
    return static_cast<int>(launches_.size()) - 1;
}

void CUDAChunkSizing::seal(int role, SizedRows rows, int inputLimit, const LaunchWork &work)
{
    if (role < 0 || role >= static_cast<int>(launches_.size()) || work.resident <= 0 || work.denseRows <= 0 || work.denseTiles < 0 || work.rowTiles < 0 || work.denseTiles + work.rowTiles == 0 || inputLimit < 0)
        refuse("a launch has no work description");
    launches_[static_cast<std::size_t>(role)] = {work, inputLimit, rows};
    sealed_[static_cast<std::size_t>(role)] = true;
}

void CUDAChunkSizing::append(int role, const CUDACapturedKernelWork &launch, void *stream)
{
    if (std::ranges::find(sealed_, false) != sealed_.end()) refuse("a launch was recorded before every launch was prepared");
    // Role 0 begins a recording; an invalidated graph may record again.
    if (role == 0) recorded_ = 0;
    if (role != recorded_) refuse("the launches were recorded in another order than the graph declared");
    const auto native = static_cast<cudaStream_t>(stream);
    cudaError_t status;
    if (role == 0)
    {
        group_ = std::make_shared<const CUDASharedDeferredKernelGroup>(CUDASharedDeferredKernelGroup{launches_.size()});
        ChunkSizingImage image{.words = words_, .launches = static_cast<int>(launches_.size())};
        std::ranges::copy(launches_, image.launch);
        cudaGraphDeviceNode_t unbound[kMaxLaunches]{};
        void *arguments[kMaxLaunches + 1];
        for (int i = 0; i < kMaxLaunches; ++i) arguments[i] = &unbound[i];
        arguments[kMaxLaunches] = &image;
        cudaKernelNodeParams control{};
        control.func = reinterpret_cast<void *>(sizeChunkLaunches);
        control.gridDim = control.blockDim = dim3(1);
        control.kernelParams = arguments;
        status = appendCUDASharedDeferredKernelChain(native, group_, 0, &control, kMaxLaunches + 1, {&launch, 1});
    }
    else status = appendCUDASharedDeferredKernelChain(native, group_, static_cast<std::size_t>(role), nullptr, 0, {&launch, 1});
    if (status != cudaSuccess) throw std::runtime_error(std::string("DeepSeek-V4.1 chunk sizing: ") + cudaGetErrorString(status));
    ++recorded_;
}
} // namespace llaminar2::deepseek41::cuda_grid

namespace llaminar2::deepseek41
{
std::shared_ptr<IChunkSizing> prepareCUDAChunkSizing(DeviceId device, const ChunkExtentWords &words)
{
    return std::make_shared<cuda_grid::CUDAChunkSizing>(device, words);
}
} // namespace llaminar2::deepseek41
