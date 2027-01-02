/** @file CUDADeepSeekV41PostGridTiny.cu
 *  @brief Post-attention grid of TinyGeometry. */
#include "CUDADeepSeekV41PostGrid.inc"

namespace llaminar2::deepseek41
{
std::unique_ptr<const IGridProgram> prepareCUDAPostGridTiny(DeviceId device, const PostGridArguments &arguments)
{
    return cuda_grid::postGridProgram<TinyGeometry>(device, arguments);
}
} // namespace llaminar2::deepseek41
