/** @file CUDADeepSeekV41PostGridRelease.cu
 *  @brief Post-attention grid of ReleaseGeometry. */
#include "CUDADeepSeekV41PostGrid.inc"

namespace llaminar2::deepseek41
{
std::unique_ptr<const IGridProgram> prepareCUDAPostGridRelease(DeviceId device, const PostGridArguments &arguments)
{
    return cuda_grid::postGridProgram<ReleaseGeometry>(device, arguments);
}
} // namespace llaminar2::deepseek41
