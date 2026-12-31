/** @file CUDADeepSeekV41PreGridTiny.cu
 *  @brief Pre-attention grid of TinyGeometry. */
#include "CUDADeepSeekV41PreGrid.inc"

namespace llaminar2::deepseek41
{
std::unique_ptr<const IGridProgram> prepareCUDAPreGridTiny(DeviceId device, const PreGridArguments &arguments)
{
    return cuda_grid::preGridProgram<TinyGeometry>(device, arguments);
}
} // namespace llaminar2::deepseek41
