/**
 * @file CUDADeepSeekV4DraftExit.cu
 * @brief One block per row from the last FFN sum of a drafter to its normalized head row.
 */
#include "CUDADeepSeekV4DraftExit.h"
#include "kernels/cuda/ops/CUDAInlineRankSum.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace llaminar2::deepseek4
{
namespace
{
    constexpr int kThreads = 256, kWarps = kThreads / 32, kStreams = CUDADraftExit::kStreams, kHidden = CUDADraftExit::kHidden, kOwn = kHidden / kThreads;

    /** @brief Start a load now, not at the first use. Loads of one group travel together. */
    __device__ __forceinline__ float issue(const float *from)
    {
        float v;
        asm volatile("ld.global.f32 %0,[%1];" : "=f"(v) : "l"(from));
        return v;
    }
    /** @brief Sum @p Count values over all threads in a fixed order: pairs of lanes, then the warps in ascending order. */
    template <int Count>
    __device__ __forceinline__ void sumOfBlock(float (&v)[Count], float (*slots)[kWarps])
    {
#pragma unroll
        for (int i = 0; i < Count; ++i)
        {
#pragma unroll
            for (int stride = 16; stride > 0; stride >>= 1) v[i] += __shfl_xor_sync(0xffffffffu, v[i], stride);
            if (!(threadIdx.x & 31u)) slots[i][threadIdx.x >> 5] = v[i];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Count; ++i)
        {
            v[i] = 0.f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) v[i] += slots[i][w];
        }
        __syncthreads();
    }
    __device__ __forceinline__ float inverseRms(float squares, int width, float eps)
    {
        return __fdiv_rn(1.f, __fsqrt_rn(__fdiv_rn(squares, static_cast<float>(width)) + eps));
    }

    __global__ __launch_bounds__(kThreads, 1) void draftExitKernel(const CUDADraftExit a)
    {
        __shared__ float slots[kStreams + 1][kWarps];
        const int t = threadIdx.x;
        const std::size_t row = blockIdx.x;
        float *const trunk = a.trunk + row * kStreams * kHidden;
        float x[kOwn][kStreams], block[kOwn], post[kStreams], comb[kStreams][kStreams];
        const bool hasSum = a.sum.endpoints != nullptr;
        PeerPushBinding rowSum = a.sum;
        unsigned epochs[kOwn / 2];
        if (hasSum)
        {
            rowSum.endpoints += row * static_cast<std::size_t>(rowSum.layout.participants);
            rowSum.channels = 1;
#pragma unroll
            for (int laneId = 0; laneId < kOwn / 2; ++laneId)
                epochs[laneId] = ::llaminar2::cuda::inline_rank_sum::epochOf(rowSum, static_cast<unsigned>(laneId) * ::llaminar2::cuda::inline_rank_sum::kLaneColumns);
        }
#pragma unroll
        for (int i = 0; i < kOwn; ++i)
        {
            const int d = t + i * kThreads;
            block[i] = issue(a.block + row * kHidden + d);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) x[i][j] = issue(trunk + j * kHidden + d);
        }
#pragma unroll
        for (int k = 0; k < kStreams; ++k)
        {
            post[k] = issue(a.post + row * kStreams + k);
#pragma unroll
            for (int j = 0; j < kStreams; ++j) comb[j][k] = issue(a.comb + (row * kStreams + j) * kStreams + k);
        }
        if (hasSum)
        {
#pragma unroll 1
            for (int baseI = 0; baseI < kOwn; baseI += 4)
            {
                ::llaminar2::cuda::inline_rank_sum::FirstLook looks[4];
#pragma unroll
                for (int u = 0; u < 4; ++u)
                    looks[u] = ::llaminar2::cuda::inline_rank_sum::firstLook(rowSum, static_cast<unsigned>(t + (baseI + u) * kThreads));
#pragma unroll
                for (int u = 0; u < 4; ++u)
                {
                    const int i = baseI + u;
                    block[i] = ::llaminar2::cuda::inline_rank_sum::receive(
                        rowSum, static_cast<unsigned>(t + i * kThreads), block[i], epochs[i >> 1], &looks[u]);
                }
            }
            __syncthreads();
            ::llaminar2::cuda::inline_rank_sum::retire(rowSum, kHidden);
        }
        float sums[kStreams + 1] = {}; // The four mixes, then the squares.
#pragma unroll
        for (int i = 0; i < kOwn; ++i)
        {
            float y[kStreams];
#pragma unroll
            for (int k = 0; k < kStreams; ++k)
            {
                y[k] = post[k] * block[i];
#pragma unroll
                for (int j = 0; j < kStreams; ++j) y[k] = fmaf(comb[j][k], x[i][j], y[k]);
            }
#pragma unroll
            for (int k = 0; k < kStreams; ++k)
            {
                x[i][k] = y[k];
                trunk[k * kHidden + t + i * kThreads] = y[k];
                sums[kStreams] = fmaf(y[k], y[k], sums[kStreams]);
            }
        }
        constexpr int kPortion = 4; // Columns whose 16 weights travel together.
#pragma unroll
        for (int first = 0; first < kOwn; first += kPortion)
        {
            float w[kPortion][kStreams][kStreams];
#pragma unroll
            for (int i = 0; i < kPortion; ++i)
#pragma unroll
                for (int j = 0; j < kStreams; ++j)
#pragma unroll
                    for (int o = 0; o < kStreams; ++o) w[i][j][o] = issue(a.mixer + (o * kStreams + j) * kHidden + t + (first + i) * kThreads);
#pragma unroll
            for (int i = 0; i < kPortion; ++i)
#pragma unroll
                for (int j = 0; j < kStreams; ++j)
#pragma unroll
                    for (int o = 0; o < kStreams; ++o) sums[o] = fmaf(w[i][j][o], x[first + i][j], sums[o]);
        }
        sumOfBlock(sums, slots);
        const float inverse = inverseRms(sums[kStreams], kStreams * kHidden, a.normEps), scale = a.scale[0];
        float pre[kStreams], squares[1] = {}, y[kOwn], gain[kOwn];
#pragma unroll
        for (int i = 0; i < kOwn; ++i) gain[i] = issue(a.gain + t + i * kThreads);
#pragma unroll
        for (int j = 0; j < kStreams; ++j) pre[j] = __fdiv_rn(1.f, 1.f + expf(-(sums[j] * inverse * scale + a.base[j]))) + a.hcEps;
#pragma unroll
        for (int i = 0; i < kOwn; ++i)
        {
            y[i] = 0.f;
#pragma unroll
            for (int j = 0; j < kStreams; ++j) y[i] = fmaf(pre[j], x[i][j], y[i]);
            a.raw[row * kHidden + t + i * kThreads] = y[i];
            squares[0] = fmaf(y[i], y[i], squares[0]);
        }
        sumOfBlock(squares, slots);
        const float normal = inverseRms(squares[0], kHidden, a.outputEps);
#pragma unroll
        for (int i = 0; i < kOwn; ++i) a.normalized[row * kHidden + t + i * kThreads] = y[i] * normal * gain[i];
    }
}

void recordCUDADraftExit(const CUDADraftExit &a, void *exactStream)
{
    const auto stream = static_cast<cudaStream_t>(exactStream);
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread || a.rows <= 0 || !a.block || !a.post || !a.comb || !a.trunk || !a.mixer || !a.scale || !a.base || !a.gain ||
        !a.raw || !a.normalized || a.raw == a.normalized || !(a.normEps > 0.f) || !(a.hcEps > 0.f) || !(a.outputEps > 0.f) ||
        (a.sum.endpoints && (!a.sum.abort || a.sum.rank < 0 || a.sum.rank >= a.sum.layout.participants || a.sum.channels < a.rows)))
        throw std::invalid_argument("DeepSeek-V4 draft exit: incomplete operands or no explicit stream");
    draftExitKernel<<<static_cast<unsigned>(a.rows), kThreads, 0, stream>>>(a);
    if (cudaGetLastError() != cudaSuccess) throw std::runtime_error("DeepSeek-V4 draft exit: the launch was refused");
}
} // namespace llaminar2::deepseek4
