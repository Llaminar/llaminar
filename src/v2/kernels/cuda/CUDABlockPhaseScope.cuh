/** @file CUDABlockPhaseScope.cuh
 * @brief An arithmetic phase may own a proper warp-aligned subset of a resident CTA.
 */
#pragma once

namespace llaminar2::cuda
{
    /** @brief The original complete-block arithmetic and barrier contract. */
    struct FullBlockPhase
    {
        __device__ __forceinline__ static unsigned width() { return blockDim.x; }
        __device__ __forceinline__ static void join() { __syncthreads(); }
    };

    /** @brief First Width threads; caller must guard the entire phase with participates().
     * The enclosing CTA must join before another phase borrows this barrier ID or scratch.
     */
    template<unsigned Width, unsigned Barrier>
    struct PrefixWarpPhase
    {
        static_assert(Width > 0 && Width % 32 == 0 && Width <= 1024 && Barrier > 0 && Barrier < 16);
        __device__ __forceinline__ static bool participates() { return threadIdx.x < Width; }
        __device__ __forceinline__ static constexpr unsigned width() { return Width; }
        __device__ __forceinline__ static void join()
        {
            asm volatile("bar.sync %0, %1;" ::"n"(Barrier),"n"(Width):"memory");
        }
    };
}
