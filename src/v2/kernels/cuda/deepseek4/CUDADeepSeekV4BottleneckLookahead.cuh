#pragma once
#include <cooperative_groups.h>
#include "kernels/cuda/gemm/CUDAOriginalDecodeProjection.cuh"

namespace llaminar2::deepseek4::cuda::bottleneck_lookahead
{
    /** Preserve the same CTA column ownership, look one column ahead in BF16 K1024.
     * Each thread retains its four weights while its current dot is reduced. */
    template<class Projection>
    __device__ void lookaheadColumns(const Projection &p, const float *row, unsigned col,
                                    float (&parts)[256])
    {
        constexpr unsigned kWidth = 1024;
        using Kind = llaminar2::cuda::retained_projection::DecodeKind;
        if (p.kind != Kind::BF16 || p.reduction != kWidth) __trap();
        const auto *weights = static_cast<const unsigned short *>(p.floatingWeights);
        const unsigned lane = threadIdx.x;
        const auto load = [&](unsigned column, unsigned short (&w)[4]) {
#pragma unroll
            for (unsigned q = 0; q < 4; ++q)
                asm volatile("ld.global.u16 %0, [%1];" : "=h"(w[q]) :
                    "l"(weights + std::size_t(column) * kWidth + lane + 256 * q));
        };
        unsigned short current[4];
        if (col >= static_cast<unsigned>(p.columns)) return;
        load(col, current);
        for (;;)
        {
            float dot = 0.f;
#pragma unroll
            for (unsigned q = 0; q < 4; ++q)
                dot += row[lane + 256 * q] * __uint_as_float(unsigned(current[q]) << 16);
            const unsigned next = col + gridDim.x;
            const bool more = next < static_cast<unsigned>(p.columns);
            if (more) load(next, current);
            parts[lane] = dot;
            __syncthreads();
            if (lane < 32)
            {
                const float lo = (parts[lane] + parts[lane + 128]) + (parts[lane + 64] + parts[lane + 192]);
                const float hi = (parts[lane + 32] + parts[lane + 160]) + (parts[lane + 96] + parts[lane + 224]);
                float total = lo + hi;
#pragma unroll
                for (int step = 16; step; step >>= 1)
                    total += __shfl_down_sync(0xffffffffu, total, step);
                if (!lane) p.output[col] = total;
            }
            __syncthreads();
            if (!more) break;
            col = next;
        }
    }

    template<class Wave>
    __device__ void runBottleneckLookahead(const Wave &wave, float (&parts)[256],
                                          cooperative_groups::grid_group grid)
    {
        if (wave.packedBlocks) __trap();
        unsigned offset = 0;
        for (unsigned p = 0; p < wave.count; ++p)
        {
            const auto &projection = wave.projections[p];
            const auto first = (blockIdx.x + gridDim.x - offset % gridDim.x) % gridDim.x;
            lookaheadColumns(projection, wave.input, first, parts);
            offset += projection.tiles;
        }
        grid.sync();
    }
}
