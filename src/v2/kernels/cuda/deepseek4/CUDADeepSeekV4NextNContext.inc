/**
 * @file CUDADeepSeekV4NextNContext.inc
 * @brief Launch the target's own hyper-connection kernels over a device-counted NextN append.
 */
#include "CUDADeepSeekV4NextNContext.h"
#include "backends/cuda/CUDADeferredKernelLaunch.h"

namespace llaminar2::deepseek4
{
namespace
{
#if CUDART_VERSION >= 13000
/** @brief Size the projection by output and row tiles, and the read by rows. */
__global__ void nextNContextGridKernel(cudaGraphDeviceNode_t mixer, cudaGraphDeviceNode_t read, RowExtent extent, unsigned outputTiles)
{
    const int live = *extent.liveRows;
    if (live < 0 || live > extent.rows) __trap();
    const auto rows = static_cast<unsigned>(live);
    if (cudaGraphKernelNodeSetEnabled(mixer, rows != 0) != cudaSuccess || cudaGraphKernelNodeSetEnabled(read, rows != 0) != cudaSuccess)
        __trap();
    if (rows && (cudaGraphKernelNodeSetGridDim(mixer, dim3(outputTiles, (rows + cuda_detail::kProjectionRowTile - 1) /
                     cuda_detail::kProjectionRowTile)) != cudaSuccess ||
                 cudaGraphKernelNodeSetGridDim(read, dim3(rows)) != cudaSuccess))
        __trap();
}
#endif
} // namespace

void recordCUDADeepSeekV4NextNContextRead(const GroupedProjectionArgs &mixer, const HCReadArgs &read, void *exactStream)
{
    using namespace cuda_detail;
    const auto stream = explicitStream(exactStream);
    require(mixer.extent.rows > 0 && mixer.extent.liveRows && mixer.extent.rows == read.extent.rows &&
            mixer.extent.liveRows == read.extent.liveRows && mixer.groups == 1 && mixer.rank == read.hc && mixer.weight &&
            mixer.groupWidth == read.hc * read.hidden && mixer.input == read.trunk && mixer.output == read.mixes && mixer.output &&
            (mixer.format != WeightFormat::Q8_0 || mixer.groupWidth % 32 == 0), "NextN context mixer and read must share counted rows");
    require(read.head && read.hc > 0 && read.hc <= 4 && read.trunk && read.scale && read.base && read.gain && read.output &&
            !read.post && !read.comb, "NextN context needs only the normalized pre-attention read");
#if CUDART_VERSION >= 13000
    auto extent = mixer.extent;
    auto tiles = static_cast<unsigned>((mixer.rank + kProjectionOutputsPerCTA - 1) / kProjectionOutputsPerCTA);
    cudaGraphDeviceNode_t nodes[2]{};
    void *controlArgs[]{&nodes[0], &nodes[1], &extent, &tiles};
    auto projection = mixer;
    auto normalized = read;
    void *mixerArgs[]{&projection}, *readArgs[]{&normalized};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(nextNContextGridKernel);
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = controlArgs;
    CUDACapturedKernelWork work[2]{};
    work[0].params.func = reinterpret_cast<void *>(groupedProjectionKernel);
    work[0].params.kernelParams = mixerArgs;
    work[1].params.func = reinterpret_cast<void *>(hcReadKernel<true>);
    work[1].params.kernelParams = readArgs;
    for (auto &w : work)
    {
        w.params.gridDim = dim3(1);
        w.params.blockDim = dim3(kThreads);
    }
    const auto status = appendCUDADeferredKernelChain(stream, control, std::size(controlArgs), work);
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 NextN context read: ") + cudaGetErrorString(status));
#else
    (void)stream;
    throw std::runtime_error("DeepSeek-V4 NextN counted context requires CUDA 13");
#endif
}
} // namespace llaminar2::deepseek4
