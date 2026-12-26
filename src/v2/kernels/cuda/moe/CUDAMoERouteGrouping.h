/**
 * @file CUDAMoERouteGrouping.h
 * @brief Submit the grouping of routed experts as one CUDA kernel.
 */
#pragma once

#include "kernels/common/DeviceRouteGrouping.h"

namespace llaminar2
{
    /**
     * @brief Sort routes by expert: counts, offsets, active experts and stable scatter.
     * @param binding Device arrays that stay valid as long as a graph that captured this launch.
     * @param device CUDA ordinal of the arrays and the stream.
     * @param stream Exact non-null stream.
     * @return False for invalid arguments or a failed launch. Nothing else is tried.
     */
    bool cudaMoEGroupRoutes(const device_route_grouping::Binding<int> &binding, int device, void *stream);
    /** @copydoc cudaMoEGroupRoutes(const device_route_grouping::Binding<int> &,int,void *) */
    bool cudaMoEGroupRoutes(const device_route_grouping::Binding<float> &binding, int device, void *stream);
} // namespace llaminar2
