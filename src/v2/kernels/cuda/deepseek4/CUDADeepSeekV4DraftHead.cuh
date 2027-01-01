/**
 * @file CUDADeepSeekV4DraftHead.cuh
 * @brief Device side of CUDADraftHeadPlane: round up to eight rows and project them. A block of 256 threads; a warp has 16 columns at a time.
 */
#pragma once
#include "CUDADeepSeekV4DraftHead.h"
#include <cuda_fp16.h>
#include <type_traits>

namespace llaminar2::deepseek4::draft_head
{
namespace
{
    constexpr int kBlocks = CUDADraftHeadPlane::kMaxWidth / CUDADraftHeadPlane::kBlock, kAhead = 8; ///< Blocks of a full row; blocks that travel together.
    /** @brief The rounded rows in shared memory, in the order of the second tensor-core operand: lane 4 n + t has the bytes 4 t.. and 16 + 4 t.. of row n. */
    struct Rows
    {
        uint2 codes[kBlocks][32];
        float scales[kBlocks][CUDADraftHeadPlane::kMaxRows]; ///< Include 1 / kScaleUnit.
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
    /** @brief Round @p values into row @p n without a block barrier; caller must __syncthreads() before reading @p rows. */
    __device__ __forceinline__ void roundNoSync(const float *values, int width, int n, Rows &rows)
    {
        constexpr int kOwn = kBlocks / 8;
        const int warp = threadIdx.x >> 5, k = threadIdx.x & 31, blocks = width / CUDADraftHeadPlane::kBlock;
        float x[kOwn]; // All values leave together. One after the other they cost a memory trip each, 10 us per row.
#pragma unroll
        for (int i = 0; i < kOwn; ++i)
        {
            const int block = warp + 8 * i;
            asm volatile("ld.global.f32 %0,[%1];" : "=f"(x[i]) : "l"(values + (block < blocks ? block : 0) * CUDADraftHeadPlane::kBlock + k));
        }
#pragma unroll
        for (int i = 0; i < kOwn; ++i)
        {
            const int block = warp + 8 * i;
            if (block >= blocks) break;
            float scale;
            const int code = roundBlock(x[i], scale);
            reinterpret_cast<std::int8_t *>(&rows.codes[block][4 * n + (k & 15) / 4])[(k & 3) + (k >> 4) * 4] = static_cast<std::int8_t>(code);
            if (!k) rows.scales[block][n] = scale * kPerScaleUnit;
        }
    }
    /** @brief Round @p values into row @p n. Every thread of the block calls it; the row is complete behind the barrier at its end. */
    __device__ __forceinline__ void round(const float *values, int width, int n, Rows &rows)
    {
        roundNoSync(values, width, n, rows);
        __syncthreads();
    }

    /** @brief What one lane needs of kStep blocks of a group of columns. */
    template <int kStep = kAhead>
    struct Chunk
    {
        static_assert(kStep == 2 || (kStep > 0 && kStep % 4 == 0));
        uint4 codes[kStep];
        std::conditional_t<kStep == 2, uint2, uint4> scales[kStep == 2 ? 1 : (kStep / 4)];
    };
    __device__ __forceinline__ uint4 issue(const void *from)
    {
        uint4 v;
        asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3},[%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(from)); // Streaming read; issue now, not at first use.
        return v;
    }
    __device__ __forceinline__ uint2 issue2(const void *from)
    {
        uint2 v;
        asm volatile("ld.global.cs.v2.u32 {%0,%1},[%2];" : "=r"(v.x), "=r"(v.y) : "l"(from));
        return v;
    }
    template <int kStep = kAhead>
    __device__ __forceinline__ void request(const CUDADraftHeadPlane &plane, int group, int block, Chunk<kStep> &to)
    {
        if (group * CUDADraftHeadPlane::kGroup >= plane.columns) return;
        const int lane = threadIdx.x & 31;
        const std::size_t blocks = static_cast<std::size_t>(group) * (plane.width / CUDADraftHeadPlane::kBlock) + block;
        const auto *const codes = plane.codes + blocks * 512 + 16 * lane;
#pragma unroll
        for (int b = 0; b < kStep; ++b) to.codes[b] = issue(codes + 512 * b);
        if constexpr (kStep == 2)
        {
            const std::size_t qBlocks = static_cast<std::size_t>(group) * (plane.width / CUDADraftHeadPlane::kBlock) + (block & ~3);
            const auto *const scales = reinterpret_cast<const std::uint8_t *>(plane.scales) + qBlocks * 32 + 16 * (lane >> 2) + ((block & 2) ? 8 : 0);
            to.scales[0] = issue2(scales);
        }
        else
        {
            const auto *const scales = reinterpret_cast<const std::uint8_t *>(plane.scales) + blocks * 32 + 16 * (lane >> 2);
#pragma unroll
            for (int q = 0; q < kStep / 4; ++q) to.scales[q] = issue(scales + 128 * q);
        }
    }
    __device__ __forceinline__ float halfOf(unsigned bits) { return __half2float(__ushort_as_half(static_cast<unsigned short>(bits))); }

    /**
     * @brief One step of the chains across @p kBanks held 8-row banks, decoding each weight scale pair once.
     * Lane 4 g + t has the columns g (sum 0 and 1) and g + 8 (2 and 3) with the rows 2 t and 2 t + 1.
     */
    template <int kBanks, int kStep = kAhead>
    __device__ __forceinline__ void accumulateBanks(const Chunk<kStep> &now, const Rows *held, int first, float (&sum)[kBanks][4])
    {
#pragma unroll
        for (int b = 0; b < kStep; ++b)
        {
            const uint4 a = now.codes[b];
            unsigned pair;
            if constexpr (kStep == 2)
            {
                const uint2 two = now.scales[0];
                pair = (b & 1) == 0 ? two.x : two.y;
            }
            else
            {
                const uint4 four = now.scales[b >> 2];
                pair = (b & 3) == 0 ? four.x : (b & 3) == 1 ? four.y : (b & 3) == 2 ? four.z : four.w;
            }
            const float w[2] = {halfOf(pair & 0xffffu), halfOf(pair >> 16)};
#pragma unroll
            for (int bank = 0; bank < kBanks; ++bank)
            {
                const uint2 x = held[bank].codes[first + b][threadIdx.x & 31];
                int dot[4];
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%10,%10,%10};"
                             : "=r"(dot[0]), "=r"(dot[1]), "=r"(dot[2]), "=r"(dot[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(x.x), "r"(x.y), "r"(0));
                const float2 scale = *reinterpret_cast<const float2 *>(&held[bank].scales[first + b][2 * (threadIdx.x & 3)]);
#pragma unroll
                for (int i = 0; i < 4; ++i) sum[bank][i] = fmaf(static_cast<float>(dot[i]), (i & 1 ? scale.y : scale.x) * w[i >> 1], sum[bank][i]);
            }
        }
    }

    /**
     * @brief One step of the chains: the products of the kAhead blocks of @p now with the held blocks from @p first on.
     * Lane 4 g + t has the columns g (sum 0 and 1) and g + 8 (2 and 3) with the rows 2 t and 2 t + 1.
     */
    __device__ __forceinline__ void accumulate(const Chunk<kAhead> &now, const Rows &rows, int first, float (&sum)[4])
    {
        float bankSum[1][4] = {{sum[0], sum[1], sum[2], sum[3]}};
        accumulateBanks<1, kAhead>(now, &rows, first, bankSum);
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[i] = bankSum[0][i];
    }

    /**
     * @brief Project the held rows on all columns of the plane. A warp takes every n-th group of 16 columns; the next blocks travel during the products of these.
     * @param emit Called as emit(column, row, value) by one lane for every logit, also for rows that nobody rounded: their values mean nothing.
     */
    template <class Emit>
    __device__ __forceinline__ void project(const CUDADraftHeadPlane &plane, const Rows &rows, Emit &&emit)
    {
        const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, blocks = plane.width / CUDADraftHeadPlane::kBlock, step = static_cast<int>(gridDim.x) * 8;
        Chunk<kAhead> arriving;
        int group = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
        request<kAhead>(plane, group, 0, arriving);
#pragma unroll 1
        for (; group * CUDADraftHeadPlane::kGroup < plane.columns; group += step)
        {
            float sum[4] = {};
#pragma unroll 1
            for (int first = 0; first < blocks; first += kAhead)
            {
                const Chunk<kAhead> now = arriving;
                const bool last = first + kAhead == blocks;
                request<kAhead>(plane, last ? group + step : group, last ? 0 : first + kAhead, arriving);
                accumulate(now, rows, first, sum);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i)
                if (const int column = group * CUDADraftHeadPlane::kGroup + g + 8 * (i >> 1); column < plane.columns) emit(column, 2 * t + (i & 1), sum[i]);
        }
    }
}
} // namespace llaminar2::deepseek4::draft_head
