/**
 * @file CUDADeepSeekV4DraftHead.cuh
 * @brief Device side of CUDADraftHeadPlane: round a row and project it. A block of 256 threads, eight warps, one column per warp.
 */
#pragma once
#include "CUDADeepSeekV4DraftHead.h"
#include <cuda_fp16.h>

namespace llaminar2::deepseek4::draft_head
{
namespace
{
    /** @brief One rounded row in shared memory. */
    struct Row
    {
        uint4 codes[CUDADraftHeadPlane::kMaxWidth / 16];
        float scales[CUDADraftHeadPlane::kMaxWidth / CUDADraftHeadPlane::kBlock]; ///< Include 1 / kScaleUnit.
    };
    constexpr float kPerScaleUnit = 1.f / CUDADraftHeadPlane::kScaleUnit; ///< Exact: the unit is a power of two.
    /**
     * @brief Round 32 values of one warp, one per lane. The divisions round correctly although the build asks for approximate ones: the codes are a definition.
     * A value that is not finite makes the scale NaN, and the proposal traps on its logits.
     */
    __device__ __forceinline__ int roundBlock(float x, float &scale)
    {
        float top = fabsf(x);
        bool finite = isfinite(x);
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, stride));
        finite = __all_sync(0xffffffffu, finite);
        scale = finite ? __fdiv_rn(top, 127.f) : NAN;
        return top > 0.f && finite ? static_cast<int>(rintf(__fdiv_rn(x, scale))) : 0;
    }
    /** @brief Round @p values into @p row. Every thread of the block calls it; the row is complete behind the barrier at its end. */
    __device__ __forceinline__ void round(const float *values, int width, Row &row)
    {
        const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll 1
        for (int block = warp; block < width / CUDADraftHeadPlane::kBlock; block += 8)
        {
            float scale;
            reinterpret_cast<std::int8_t *>(row.codes)[block * CUDADraftHeadPlane::kBlock + lane] = static_cast<std::int8_t>(roundBlock(values[block * CUDADraftHeadPlane::kBlock + lane], scale));
            if (!lane) row.scales[block] = scale * kPerScaleUnit;
        }
        __syncthreads();
    }

    /** @brief One column on its way: 16 codes per lane and packet of 512, and the pair of scales that holds this lane's. */
    struct Column
    {
        uint4 codes[8];
        unsigned scales[8];
    };
    __device__ __forceinline__ void request(const CUDADraftHeadPlane &plane, int column, Column &to)
    {
        if (column >= plane.columns) return;
        const int lane = threadIdx.x & 31;
        const std::int8_t *const codes = plane.codes + static_cast<std::size_t>(column) * plane.width + 16 * lane;
        const auto *const scales = reinterpret_cast<const unsigned *>(plane.scales + static_cast<std::size_t>(column) * (plane.width / CUDADraftHeadPlane::kBlock)) + (lane >> 2);
#pragma unroll
        for (int q = 0; q < 8; ++q)
            if (q * 512 < plane.width)
            {
                uint4 v;
                asm volatile("ld.global.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(codes + 512 * q)); // Issue now, not at the first use.
                to.codes[q] = v;
                asm volatile("ld.global.u32 %0,[%1];" : "=r"(to.scales[q]) : "l"(scales + 8 * q)); // 16 blocks, two per word.
            }
    }
    /** @return The logit of one arrived column, valid in lane zero: exact integer dots of half blocks, FP32 chain over the packets, then a tree over the lanes. */
    __device__ __forceinline__ float project(const Row &row, const Column &column, int width)
    {
        const int lane = threadIdx.x & 31;
        float sum = 0.f;
#pragma unroll
        for (int q = 0; q < 8; ++q)
            if (q * 512 < width)
            {
                const uint4 x = row.codes[q * 32 + lane], w = column.codes[q];
                int dot = __dp4a(static_cast<int>(w.x), static_cast<int>(x.x), 0);
                dot = __dp4a(static_cast<int>(w.y), static_cast<int>(x.y), dot);
                dot = __dp4a(static_cast<int>(w.z), static_cast<int>(x.z), dot);
                dot = __dp4a(static_cast<int>(w.w), static_cast<int>(x.w), dot);
                const unsigned pair = column.scales[q];
                const float scale = __half2float(__ushort_as_half(static_cast<unsigned short>(lane & 2 ? pair >> 16 : pair & 0xffffu)));
                sum = fmaf(static_cast<float>(dot), row.scales[q * 16 + (lane >> 1)] * scale, sum);
            }
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, stride);
        return sum;
    }
}
} // namespace llaminar2::deepseek4::draft_head
