/**
 * @file CUDADeepSeekV41Grids.cpp
 * @brief Selects the compiled geometry of a CUDA grid.
 */
#include "kernels/deepseek41/DeepSeekV41Grids.h"

namespace llaminar2::deepseek41
{
std::unique_ptr<const IGridProgram> prepareCUDAPreGridRelease(DeviceId device, const PreGridArguments &arguments);
std::unique_ptr<const IGridProgram> prepareCUDAPreGridTiny(DeviceId device, const PreGridArguments &arguments);
std::unique_ptr<const IGridProgram> prepareCUDAPostGridRelease(DeviceId device, const PostGridArguments &arguments);
std::unique_ptr<const IGridProgram> prepareCUDAPostGridTiny(DeviceId device, const PostGridArguments &arguments);

std::unique_ptr<const IGridProgram> prepareCUDAPreGrid(DeviceId device, GridGeometry geometry, const PreGridArguments &arguments)
{
    return geometry == GridGeometry::Release ? prepareCUDAPreGridRelease(device, arguments) : prepareCUDAPreGridTiny(device, arguments);
}
std::unique_ptr<const IGridProgram> prepareCUDAPostGrid(DeviceId device, GridGeometry geometry, const PostGridArguments &arguments)
{
    return geometry == GridGeometry::Release ? prepareCUDAPostGridRelease(device, arguments) : prepareCUDAPostGridTiny(device, arguments);
}
} // namespace llaminar2::deepseek41
