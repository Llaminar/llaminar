/**
 * @file CUDADeepSeekV4NormalizedWave.cuh
 * @brief Latency schedule for the decode-ingress BF16 K4096 dot.
 */
#pragma once
#include "kernels/cuda/gemm/CUDAOriginalDecodeProjection.cuh"

namespace llaminar2::deepseek4::cuda::normalized_wave
{
    /**
     * @brief Publish one CTA-owned BF16 output column at the original arithmetic boundary.
     * @details Issue four independent K loads before consuming them. The 16
     * products per physical lane still accumulate from zero in their original
     * K order; warp zero folds the same original 128/64/32 and shuffle tree.
     * Both CTA joins are retained so the next live tile can borrow scratch.
     */
    __device__ __forceinline__ void publishBF16K4096(
        const llaminar2::cuda::retained_projection::DecodeProjection &projection,
        const float *row, unsigned col, float (&parts)[256])
    {
        constexpr unsigned kWidth = 4096;
        const auto *const weights = static_cast<const unsigned short *>(projection.floatingWeights)
            + std::size_t(col) * kWidth;
        const unsigned lane = threadIdx.x;
        float value = 0.0f;
#pragma unroll
        for (unsigned slice = 0; slice < 4u; ++slice)
        {
            const unsigned k = lane + 1024u * slice;
            unsigned short w0, w1, w2, w3;
            asm volatile("ld.global.u16 %0, [%4];\n\t"
                         "ld.global.u16 %1, [%5];\n\t"
                         "ld.global.u16 %2, [%6];\n\t"
                         "ld.global.u16 %3, [%7];"
                : "=h"(w0), "=h"(w1), "=h"(w2), "=h"(w3)
                : "l"(weights + k), "l"(weights + k + 256u), "l"(weights + k + 512u), "l"(weights + k + 768u));
            value += row[k] * __uint_as_float(unsigned(w0) << 16);
            value += row[k + 256u] * __uint_as_float(unsigned(w1) << 16);
            value += row[k + 512u] * __uint_as_float(unsigned(w2) << 16);
            value += row[k + 768u] * __uint_as_float(unsigned(w3) << 16);
        }
        parts[lane] = value;
        __syncthreads();
        if (lane < 32u)
        {
            const float low = (parts[lane] + parts[lane + 128]) + (parts[lane + 64] + parts[lane + 192]);
            const float high = (parts[lane + 32] + parts[lane + 160]) + (parts[lane + 96] + parts[lane + 224]);
            float result = low + high;
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1)
                result += __shfl_down_sync(0xffffffffu, result, stride);
            if (lane == 0u) projection.output[col] = result;
        }
        __syncthreads();
    }
}
