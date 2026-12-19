/** @file CUDADeepSeekV4GroupedBF16CudaDetail.cuh
 * @brief Reopens the shared CUDA `cuda_detail` namespace with the small set of
 * projection-constant members the counted post include chain needs, WITHOUT the
 * arch-90 umbrella kernel bodies.
 *
 * The umbrella (GPUDeepSeekV4Kernels.cuh) owns every `cuda_detail` member AND
 * every shared `__global__` kernel; it is compiled once at arch-90 in
 * CUDADeepSeekV4Kernels.cu. A dedicated arch-90a WGMMA post TU that includes
 * the umbrella re-emits those kernels into the same cuda_backend archive and
 * collides at link. So this TU stays self-contained (like the existing
 * OutputSplit/IngressHopper TUs) and derives the minimal `cuda_detail` fragment
 * it needs. All members below are `constexpr`/`inline`, so no external symbol
 * is emitted and nothing collides with the umbrella TU.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"

namespace llaminar2::deepseek4::cuda_detail
{
// Grouped low-rank Projection tile constants (mirror the umbrella values so the
// counted post header's static-shape assertions and tile sizing agree).
inline constexpr int kProjectionRowTile = 16;
inline constexpr int kProjectionOutputsPerWarp = 4;
inline constexpr int kProjectionColumns = 256;
inline constexpr int kProjectionOutputsPerCTA = kWarps * kProjectionOutputsPerWarp;

// Host admission guard used by the post program's validation paths.
inline void require(bool condition, const char *message)
{
    if (!condition) throw std::invalid_argument(std::string("DeepSeek V4 GPU: ") + message);
}

// Grouped low-rank (output, row) tile, identical to the umbrella body. Defined
// here as a standalone `__device__ __forceinline__` so a 90a-real TU that must
// NOT include the arch-90 umbrella still has the counted post header's tile
// helper. No external symbol is emitted (forceinline), so it never collides.
__device__ __forceinline__ void executeGroupedProjectionTile(const GroupedProjectionArgs &a, int outputTile,
    int r0, int rows, float (&x)[kProjectionRowTile][kProjectionColumns])
{
    const int tiles = (a.rank + kProjectionOutputsPerCTA - 1) / kProjectionOutputsPerCTA;
    const int g = outputTile / tiles;
    const int firstOutput = (outputTile % tiles) * kProjectionOutputsPerCTA;
    const int warp = static_cast<int>(threadIdx.x) / 32;
    const int lane = static_cast<int>(threadIdx.x) % 32;
    const int outputs = a.groups * a.rank;
    float acc[kProjectionOutputsPerWarp][kProjectionRowTile];
#pragma unroll
    for (int j = 0; j < kProjectionOutputsPerWarp; ++j)
#pragma unroll
        for (int t = 0; t < kProjectionRowTile; ++t) acc[j][t] = 0.0f;
    for (int k0 = 0; k0 < a.groupWidth; k0 += kProjectionColumns)
    {
        const int width = min(kProjectionColumns, a.groupWidth - k0);
        __syncthreads();
        for (int i = static_cast<int>(threadIdx.x); i < kProjectionRowTile * kProjectionColumns;
             i += static_cast<int>(kThreads))
        {
            const int t = i / kProjectionColumns, c = i % kProjectionColumns;
            x[t][c] = t < rows && c < width
                          ? a.input[(static_cast<std::size_t>(r0 + t) * a.groups + g) * a.groupWidth + k0 + c]
                          : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < kProjectionOutputsPerWarp; ++j)
        {
            const int o = firstOutput + warp * kProjectionOutputsPerWarp + j;
            if (o >= a.rank) break;
            const std::size_t out = static_cast<std::size_t>(g) * a.rank + o;
            for (int c0 = 0; c0 < width; c0 += 32)
            {
                const int c = k0 + c0 + lane;
                if (a.format == WeightFormat::Q8_0)
                {
                    const std::uint8_t *b = static_cast<const std::uint8_t *>(a.weight) +
                                            (out * (a.groupWidth / 32) + (k0 + c0) / 32) * math::kQ8BlockBytes;
                    const float d = math::halfToFloat(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
                    const float q = static_cast<float>(static_cast<std::int8_t>(b[2 + lane]));
#pragma unroll
                    for (int t = 0; t < kProjectionRowTile; ++t)
                        if (t < rows) acc[j][t] = fmaf(d, q * x[t][c0 + lane], acc[j][t]);
                }
                else if (c < a.groupWidth)
                {
                    const float w = a.format == WeightFormat::BF16
                        ? math::bf16ToFloat(static_cast<const std::uint16_t *>(a.weight)[out * a.groupWidth + c])
                        : static_cast<const float *>(a.weight)[out * a.groupWidth + c];
#pragma unroll
                    for (int t = 0; t < kProjectionRowTile; ++t)
                        if (t < rows) acc[j][t] = fmaf(w, x[t][c0 + lane], acc[j][t]);
                }
            }
        }
    }
#pragma unroll
    for (int j = 0; j < kProjectionOutputsPerWarp; ++j)
    {
        const int o = firstOutput + warp * kProjectionOutputsPerWarp + j;
#pragma unroll
        for (int t = 0; t < kProjectionRowTile; ++t)
        {
            const float sum = warpSum(acc[j][t]);
            if (lane == 0 && o < a.rank && t < rows)
                a.output[static_cast<std::size_t>(r0 + t) * outputs + static_cast<std::size_t>(g) * a.rank + o] = sum;
        }
    }
}
} // namespace llaminar2::deepseek4::cuda_detail
