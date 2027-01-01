/**
 * @file CUDADeepSeekV41Common.cuh
 * @brief What every tile of the DeepSeek-V4.1 grids uses: thread indices, arithmetic that fast math must not change, folds.
 *
 * This tree compiles with fast math, which would replace division, square root, exp, sin and cos by approximations and flush
 * subnormals; arithmetic that reaches a stored value is therefore spelled out.
 */
#pragma once

#include "kernels/deepseek41/DeepSeekV41Grids.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>

namespace llaminar2::deepseek41::cuda_grid
{
inline constexpr unsigned kThreads = 256, kWarps = kThreads / 32, kFullWarp = 0xffffffffu;
inline constexpr int kStreams = 4;

/**
 * @brief Index of this thread, read again at every call.
 * @details The compiler moves address arithmetic of every wave in front of the wave loop, where it stays in registers through all
 * waves. It cannot move what depends on this value.
 */
__device__ __forceinline__ unsigned freshThread()
{
    unsigned thread;
    asm volatile("mov.u32 %0, %%tid.x;" : "=r"(thread));
    return thread;
}
/** @brief An argument of the launch, read again at every call for the reason of freshThread(): products and divisions by it stay in their wave. */
__device__ __forceinline__ int freshArgument(int value)
{
    int fresh;
    asm volatile("mov.s32 %0, %1;" : "=r"(fresh) : "r"(value));
    return fresh;
}
/** @brief Shared memory of a grid; its launch asks for sizeof(Scratch) bytes, because static shared memory ends at 48 KiB. */
template <class Scratch> __device__ __forceinline__ Scratch &gridScratch()
{
    extern __shared__ __align__(16) unsigned char deepSeekV41GridScratch[];
    return *reinterpret_cast<Scratch *>(deepSeekV41GridScratch);
}
/**
 * @brief Number of this block when the work of a wave starts at block @p first.
 * @details The works of a wave start at block 0 unless they say otherwise. The single row of a decode step gives each of them only a few
 * tiles, which would then follow each other on the first blocks while the others wait.
 */
__device__ __forceinline__ unsigned blockFrom(unsigned first) { return first ? (blockIdx.x + gridDim.x - first % gridDim.x) % gridDim.x : blockIdx.x; }
/** @brief Run `function(tile)` for this block's share of @p count block tiles. */
template <class F> __device__ __forceinline__ void forBlockTiles(unsigned count, F function, unsigned firstBlock = 0)
{
    for (unsigned tile = blockFrom(firstBlock); tile < count; tile += gridDim.x) function(tile);
}

/** @name Arithmetic that fast math must not change
 * @{ */
__device__ __forceinline__ float divide(float a, float b) { return __fdiv_rn(a, b); }
/** @brief FP32 result of the FP64 function; the FP32 one is an approximation under fast math. */
__device__ __forceinline__ float expRounded(float x) { return static_cast<float>(exp(static_cast<double>(x))); }
__device__ __forceinline__ float sigmoid(float x) { return divide(1.0f, __fadd_rn(1.0f, expRounded(-x))); }
__device__ __forceinline__ float inverseRms(double sum, int count, float eps)
{
    return divide(1.0f, __fsqrt_rn(__fadd_rn(static_cast<float>(sum / count), eps)));
}
/**
 * @brief Cosine and sine of an FP32 angle, rounded once to FP32.
 * @details The library functions keep a table for huge angles in private memory, which a grid may not use. An angle is at most a
 * position times one. Two pieces of pi/2 leave an error far below FP32 for every position; the series are those of fdlibm.
 */
__device__ __forceinline__ float2 cosineSine(float angle)
{
    const double x = angle, turns = rint(x * 0x1.45f306dc9c883p-1);
    const double r = fma(-turns, 0x1.1a62633145c07p-54, fma(-turns, 0x1.921fb54442d18p+0, x)), z = r * r;
    double s = 1.58969099521155010221e-10, c = -1.13596475577881948265e-11;
    s = fma(s, z, -2.50507602534068634195e-08);
    s = fma(s, z, 2.75573137070700676789e-06);
    s = fma(s, z, -1.98412698298579493134e-04);
    s = fma(s, z, 8.33333333332248946124e-03);
    s = fma(s, z, -1.66666666666666324348e-01);
    s = fma(s * z, r, r);
    c = fma(c, z, 2.08757232129817482790e-09);
    c = fma(c, z, -2.75573143513906633035e-07);
    c = fma(c, z, 2.48015872894767294178e-05);
    c = fma(c, z, -1.38888888888741095749e-03);
    c = fma(c, z, 4.16666666666666019037e-02);
    c = fma(c * z, z, fma(z, -0.5, 1.0));
    const int quadrant = static_cast<int>(turns) & 3;
    const double cosine = quadrant & 1 ? s : c, sine = quadrant & 1 ? c : s;
    return {static_cast<float>(quadrant == 1 || quadrant == 2 ? -cosine : cosine), static_cast<float>(quadrant >= 2 ? -sine : sine)};
}
__device__ __forceinline__ double square(float x) { return static_cast<double>(x) * x; }
/** @} */

/** @brief Sum of the lanes, in lane 0 and by a fixed tree. */
template <class T> __device__ __forceinline__ T foldWarp(T value)
{
#pragma unroll
    for (int stride = 16; stride > 0; stride >>= 1) value += __shfl_down_sync(kFullWarp, value, stride);
    return value;
}
template <class T> __device__ __forceinline__ T foldWarpToAll(T value) { return __shfl_sync(kFullWarp, foldWarp(value), 0); }
/** @brief Sum of the threads of a block, known to all of them. */
__device__ __forceinline__ double foldBlock(double value, double (&bank)[kWarps])
{
    value = foldWarp(value);
    if ((threadIdx.x & 31u) == 0) bank[threadIdx.x >> 5] = value;
    __syncthreads();
    double sum = 0;
#pragma unroll
    for (unsigned w = 0; w < kWarps; ++w) sum += bank[w];
    __syncthreads();
    return sum;
}
} // namespace llaminar2::deepseek41::cuda_grid
