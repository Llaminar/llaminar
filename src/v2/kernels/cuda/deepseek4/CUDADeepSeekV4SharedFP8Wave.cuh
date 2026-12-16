#pragma once
/** @file CUDADeepSeekV4SharedFP8Wave.cuh
 * @brief Shared-expert phases inside the participant-local post grid.
 */
#include "CUDADeepSeekV4SharedFP8Binding.h"
#include <cooperative_groups.h>
#include "CUDADeepSeekV4SharedFP8Quantize.cuh"
#include "CUDADeepSeekV4SharedFP8Tile.cuh"
#include "kernels/deepseek4/DeepSeekV4SharedFP8Geometry.h"
#include "kernels/cuda/gemm/CUDAResidentPositionMajorFloatingTile.cuh"

namespace llaminar2::deepseek4::cuda::shared_fp8 {
/** @brief Reuse the activation bank only after every Gate/Up reader retires. */
template<unsigned Panels>
__device__ __forceinline__ void publish(const Wave &w, unsigned rows,
    TileScratchPanels<Panels> &scratch, cooperative_groups::grid_group grid)
{
    using G = ::llaminar2::deepseek4::SharedFP8Geometry;
    if (!rows || rows > w.capacity) __trap();
    constexpr unsigned guColumns = 2 * G::intermediate;
    constexpr unsigned tileWidth = G::tileColumns * Panels; ///< One 64-column panel per MMA warpgroup.
    static_assert(G::tileColumns == 64 && guColumns % tileWidth == 0 && G::hidden % tileWidth == 0);
    constexpr unsigned guTiles = guColumns / tileWidth;
    constexpr unsigned downTiles = G::hidden / tileWidth;
    const unsigned rowTiles = rows / G::tileRows + unsigned(rows % G::tileRows != 0);
    packActivations(w.input, w.codes, w.scales, rows, G::hidden);
    // Publish each writer's generic stores to the TMA async proxy before the grid join.
    asm volatile("fence.proxy.async.global;" ::: "memory");
    grid.sync();
    for (unsigned tile = blockIdx.x; tile < rowTiles * guTiles; tile += gridDim.x)
        projectTile(w.gateUp, w.scales, w.gateUpWeightScales, w.gate, w.up,
            rows, guColumns, G::hidden, tile / guTiles * G::tileRows,
            tile % guTiles * tileWidth, scratch);
    grid.sync();
    const auto stride = std::size_t(gridDim.x) * blockDim.x;
    for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < std::size_t(rows) * G::intermediate; i += stride)
    {
        const float g = w.limit > 0.f ? fminf(w.gate[i], w.limit) : w.gate[i];
        const float u = w.limit > 0.f ? fminf(w.limit, fmaxf(-w.limit, w.up[i])) : w.up[i];
        w.gate[i] = __bfloat162float(__float2bfloat16_rn((g / (1.f + expf(-g))) * u));
    }
    grid.sync();
    packActivations(w.gate, w.codes, w.scales, rows, G::intermediate);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    grid.sync();
    for (unsigned tile = blockIdx.x; tile < rowTiles * downTiles; tile += gridDim.x)
        projectTile(w.down, w.scales, w.downWeightScales, w.output, nullptr,
            rows, G::hidden, G::intermediate, tile / downTiles * G::tileRows,
            tile % downTiles * tileWidth, scratch);
    grid.sync();
}

/** @brief Diagnostic-only compile-time shared publication policy. */
struct Publication {
    using Scratch = TileScratch;
    /** @brief FFN HC mixer delivery of the FP8 owner: eight-row passes spill at two steps of lookahead, not at one. */
    static constexpr ::llaminar2::cuda::resident_projection::position_major::Delivery kHCMixerDelivery{.passRows = 8u, .lookahead = 1u};
    const Wave &operands;

    template<auto Domain, bool Paired, class ExactBinding>
    __device__ __forceinline__ void publish(const ExactBinding &, unsigned rows, Scratch &scratch,
        cooperative_groups::grid_group grid) const
    {
        ::llaminar2::deepseek4::cuda::shared_fp8::publish(operands, rows, scratch, grid);
    }
};
}
