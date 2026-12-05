/**
 * @file ROCmNativeQuantisedResidentBK64.cuh
 * @brief Device-local tiling and physically sharded tensor arithmetic in one ROCm resident grid.
 *
 * HIP twin of the CUDA resident BK64 tile family. Every participating CTA
 * executes one complete native per-block arithmetic leaf (the canonical
 * decoder authority; the CUDA IMMA shards are a later measured optimization
 * with the same integer-exact contract). Empty work belongs to the enclosing
 * capture controller and cannot enter this interface.
 */
#pragma once

#include "ROCmNativeQuantisedResidentBK64.h"
#include "kernels/rocm/gemm/ROCmQ8ResidualNativeDecode.cuh"
#include "kernels/rocm/gemm/ROCmRetainedKpartProjection.cuh"

#include <hip/hip_runtime.h>

namespace llaminar2::rocm::prefill
{
    /** @return Number of positive logical tiles without overflow from rounding the dimension. */
    [[nodiscard]] __host__ __device__ inline unsigned residentBK64Tiles(unsigned extent, unsigned block) noexcept
    { return extent / block + (extent % block != 0u); }

    /** @brief Exclusive CTA-local scratch; all typed tile specializations must fit it. */
    struct alignas(16) ResidentBK64Scratch
    {
        unsigned char bytes[ResidentBK64Geometry::scratchBytes];
    };

    /** @return Points per tile round (16x64 = 1024 cells over a 256-thread CTA). */
    constexpr unsigned kThreadsPerTile() noexcept { return 256u; }

    /** @brief One logical tile of the original live prefill bank, using the canonical decoder authority. */
    template<::llaminar2::rocm::prefill::ResidentBK64TileDomain Domain = ::llaminar2::rocm::prefill::ResidentBK64TileDomain::AllCodebooks>
    __device__ __forceinline__ void publishResidentBK64Tile(const ResidentBK64Projection &projection,
        const std::int8_t *codes, const float *scales, int rows, unsigned rowTile, unsigned columnTile,
        ResidentBK64Scratch &scratch, ::llaminar2::rocm_q8_residual::NativeDecoder decoder)
    {
        constexpr unsigned kRows = ResidentBK64Geometry::rows;
        constexpr unsigned kCols = ResidentBK64Geometry::columns;
        const auto &w = projection.weights;
        const unsigned colBase = columnTile * kCols;
        const unsigned rowBase = rowTile * kRows;
        const unsigned n = static_cast<unsigned>(w.n);
        const unsigned blocks = static_cast<unsigned>(w.blocks_per_row);
        const unsigned kb = static_cast<unsigned>(projection.serial.count > 0
            ? projection.serial.count : 1);
        const unsigned bps = static_cast<unsigned>(projection.serial.blocks_per_partition > 0
            ? projection.serial.blocks_per_partition : blocks);
        const unsigned point = threadIdx.x; // 4 point rounds over the 16x64 tile (1024 cells / 256 threads)
        const unsigned rounds = kRows * kCols / (2u * kThreadsPerTile());
#pragma unroll 1
        for (unsigned round = 0u; round < rounds + 1u; ++round)
        {
            const unsigned cell = point + 256u * round;
            if (cell >= kRows * kCols) break;
            const unsigned localRow = cell / kCols;
            const unsigned localCol = cell % kCols;
            const unsigned row = rowBase + localRow;
            const unsigned col = colBase + localCol;
            float value = 0.0f;
            if (row < static_cast<unsigned>(rows) && col < n)
            {
#pragma unroll 1
                for (unsigned p = 0u; p < kb; ++p)
                {
                    const unsigned blkBegin = p * bps;
                    const unsigned blkEnd = std::min(blocks, blkBegin + bps);
                    float part = 0.0f;
#pragma unroll 1
                    for (unsigned b = blkBegin; b < blkEnd; ++b)
                    {
                        const auto *blockCodes = codes + (static_cast<std::size_t>(row) * blocks + b) * 32u;
                        part = __fadd_rn(part, retained_projection::retainedNativeQuantisedBlockDynamic(
                            w, b, col, reinterpret_cast<const std::int8_t *>(blockCodes), scales[row * blocks + b],
                            decoder));
                    }
                    value = __fadd_rn(value, part);
                }
                projection.output[static_cast<std::size_t>(row) * w.n + col] = value;
            }
            __syncthreads();
        }
    }
}
