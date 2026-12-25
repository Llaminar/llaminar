/**
 * @file CUDADeepSeekV4MixerWarps.cuh
 * @brief One-group projection of a few rows with one warp per (row, output).
 *
 * The hyper-connection mixers have 4 or 24 outputs over 16384 inputs. The grouped (output, row) tile puts 32 outputs on one
 * block, so for a draft block the whole mixer ran on a single block that joined its threads twice per 256 inputs: about 1.1 ms.
 * Here every (row, output) has a warp of its own and no thread waits for another block or warp.
 *
 * The arithmetic is that of executeGroupedProjectionTile(), bit for bit: lane l accumulates the columns l, l + 32, ... in
 * ascending order with the same multiply and fused multiply-add, and warpSum() folds the 32 lanes.
 */
#pragma once
#include "CUDADeepSeekV4RowPrimitives.cuh"

namespace llaminar2::deepseek4::cuda_detail
{
    /** @return Blocks that hold one warp for every (row, output) of a one-group projection. */
    __device__ __host__ inline unsigned mixerWarpBlocks(const GroupedProjectionArgs &a, unsigned rows)
    {
        return (rows * static_cast<unsigned>(a.rank) + kWarps - 1u) / kWarps;
    }

    /** @return The sum of one output over one row, in every lane. @param x The input row. @param weight Its format's native payload. */
    template<WeightFormat Format>
    __device__ __forceinline__ float mixerWarpDot(const void *weight, std::size_t output, const float *x, int width)
    {
        // Loads that are in flight together. One after the other, 512 memory trips would follow each other.
        constexpr int kAhead = 16;
        const int lane = static_cast<int>(threadIdx.x & 31u);
        const auto load = [&](int k0, float &w, float &v) {
            if constexpr (Format == WeightFormat::Q8_0)
            {
                const auto *const b = static_cast<const std::uint8_t *>(weight) + (output * (width / 32) + k0 / 32) * math::kQ8BlockBytes;
                w = math::halfToFloat(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
                v = static_cast<float>(static_cast<std::int8_t>(b[2 + lane])) * x[k0 + lane];
            }
            else
            {
                const auto at = output * static_cast<std::size_t>(width) + static_cast<std::size_t>(k0 + lane);
                if constexpr (Format == WeightFormat::BF16) w = math::bf16ToFloat(static_cast<const std::uint16_t *>(weight)[at]);
                else w = static_cast<const float *>(weight)[at];
                v = x[k0 + lane];
            }
        };
        float sum = 0.0f;
        int k0 = 0;
        for (; k0 + kAhead * 32 <= width; k0 += kAhead * 32)
        {
            float w[kAhead], v[kAhead];
#pragma unroll
            for (int i = 0; i < kAhead; ++i) load(k0 + i * 32, w[i], v[i]);
#pragma unroll
            for (int i = 0; i < kAhead; ++i) sum = fmaf(w[i], v[i], sum);
        }
        for (; k0 < width; k0 += 32)
            if (k0 + lane < width)
            {
                float w, v;
                load(k0, w, v);
                sum = fmaf(w, v, sum);
            }
        return warpSum(sum);
    }

    /**
     * @brief Publish rows [0, rows) of a one-group projection. Tasks are dealt to the warps of the grid.
     * @pre a.groups is one, and a Q8_0 width is a multiple of 32. No shared memory is used and no thread is joined.
     */
    __device__ __forceinline__ void publishMixerWarps(const GroupedProjectionArgs &a, unsigned rows)
    {
        const unsigned rank = static_cast<unsigned>(a.rank);
        for (unsigned task = blockIdx.x * kWarps + (threadIdx.x >> 5); task < rows * rank; task += gridDim.x * kWarps)
        {
            const std::size_t row = task / rank, output = task % rank;
            const float *const x = a.input + row * static_cast<std::size_t>(a.groupWidth);
            float sum;
            if (a.format == WeightFormat::FP32) sum = mixerWarpDot<WeightFormat::FP32>(a.weight, output, x, a.groupWidth);
            else if (a.format == WeightFormat::BF16) sum = mixerWarpDot<WeightFormat::BF16>(a.weight, output, x, a.groupWidth);
            else sum = mixerWarpDot<WeightFormat::Q8_0>(a.weight, output, x, a.groupWidth);
            if (!(threadIdx.x & 31u)) a.output[row * rank + output] = sum;
        }
    }
} // namespace llaminar2::deepseek4::cuda_detail
