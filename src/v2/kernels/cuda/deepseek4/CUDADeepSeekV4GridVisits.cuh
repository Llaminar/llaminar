/** @file CUDADeepSeekV4GridVisits.cuh
 * @brief Observe an actual cooperative work grid, never its prefill selector.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4GridVisits.h"
#include "kernels/common/DeviceRowRange.h"
#include <cooperative_groups.h>

namespace llaminar2::deepseek4::cuda
{
    /** @brief Block zero alone advances the diagnostic cursor. Disabled work
     * cannot reach this site; the node's captured grid is not a measurement. */
    template<GridRegion Region>
    __device__ __forceinline__ void visitGrid(const GridVisit &visit, int live)
    {
        if (visit.words && !blockIdx.x && !threadIdx.x)
            visit.observe<Region>(live, cooperative_groups::this_grid().is_valid() ? gridDim.x : 0u);
    }

    /** @brief Do not load the device-owned prefix for a disabled diagnostic. */
    template<GridRegion Region>
    __device__ __forceinline__ void visitGrid(const GridVisit &visit, const DeviceRowRange &rows)
    {
        if (visit.words && !blockIdx.x && !threadIdx.x)
            visitGrid<Region>(visit, rows.activeRows());
    }
}
