/** @file CUDADeepSeekV41PreGridRelease.cu
 *  @brief Pre-attention grid of ReleaseGeometry. */
#include "CUDADeepSeekV41PreGrid.inc"

namespace llaminar2::deepseek41
{
std::unique_ptr<const IGridProgram> prepareCUDAPreGridRelease(DeviceId device, const PreGridArguments &arguments)
{
    return cuda_grid::preGridProgram<ReleaseGeometry>(device, arguments);
}
} // namespace llaminar2::deepseek41
