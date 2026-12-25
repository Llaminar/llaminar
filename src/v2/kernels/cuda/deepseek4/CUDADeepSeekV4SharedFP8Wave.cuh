#pragma once
/** @file CUDADeepSeekV4SharedFP8Wave.cuh
 * @brief Shared-expert phases inside the participant-local post grid.
 */
#include "CUDADeepSeekV4SharedFP8Binding.h"
#include <cooperative_groups.h>
#include "CUDADeepSeekV4SharedFP8Quantize.cuh"
#include "CUDADeepSeekV4SharedFP8Tile.cuh"
#include "kernels/deepseek4/DeepSeekV4SharedFP8Geometry.h"

namespace llaminar2::deepseek4::cuda::shared_fp8 {
/** @brief Gate/Up tiles publish the Down operand themselves; the Gate plane carries its codes ([row][1024] bytes)
 * and the Up plane its scales ([row][16] floats). */
__device__ __forceinline__ void publish(const Wave &w, unsigned rows,
    WideTileScratch &scratch, cooperative_groups::grid_group grid, bool packed = false)
{
    using G = ::llaminar2::deepseek4::SharedFP8Geometry;
    if (!rows || rows > w.capacity) __trap();
    constexpr unsigned guColumns = 2 * G::intermediate;
    constexpr unsigned tileWidth = WideTileScratch::kWidth, tileRows = WideTileScratch::kRows;
    static_assert(guColumns % tileWidth == 0 && G::hidden % tileWidth == 0 && G::intermediate % 128u == 0);
    constexpr unsigned guTiles = guColumns / tileWidth;
    constexpr unsigned downTiles = G::hidden / tileWidth;
    const unsigned rowTiles = rows / tileRows + unsigned(rows % tileRows != 0);
    if (!packed)
    {
        packActivations(w.input, w.codes, w.scales, rows, G::hidden);
        // Publish each writer's generic stores to the TMA async proxy before the grid join.
        asm volatile("fence.proxy.async.global;" ::: "memory");
        grid.sync();
    }
    for (unsigned tile = blockIdx.x; tile < rowTiles * guTiles; tile += gridDim.x)
        projectTile<Role::GateUp>(w, rows, tile / guTiles * tileRows, tile % guTiles * tileWidth, scratch);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    grid.sync();
    for (unsigned tile = blockIdx.x; tile < rowTiles * downTiles; tile += gridDim.x)
        projectTile<Role::Down>(w, rows, tile / downTiles * tileRows, tile % downTiles * tileWidth, scratch);
    grid.sync();
}
}
