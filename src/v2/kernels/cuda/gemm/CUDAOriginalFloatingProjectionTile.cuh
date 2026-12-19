/**
 * @file CUDAOriginalFloatingProjectionTile.cuh
 * @brief Exact standalone and resident CUDA floating single-column reduction.
 *
 * Choosing a resident or standalone program cannot change which original
 * thread owns each K term, the fused multiply-add order or the final FP32 tree.
 * The owning projection authenticates the native operands before recording;
 * these helpers do not prepare weights or select a graph launch.
 */
#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace llaminar2::cuda::floating_projection
{
    /** @brief Physical CTA width of the original floating decode accumulation tree. */
    inline constexpr int kOriginalBlockThreads = 256;

    /** @brief Native persistent weight encoding, retaining the original CUDA bridge IDs. */
    enum class NativeWeight : std::int8_t { FP32 = -1, FP16 = 0, BF16 = 1 };

    /** @brief Expand a native floating weight without rounding or repacking its storage. */
    template <NativeWeight Encoding>
    __device__ __forceinline__ float readWeight(const void *native, std::size_t index)
    {
        if constexpr (Encoding == NativeWeight::FP32)
            return static_cast<const float *>(native)[index];
        else if constexpr (Encoding == NativeWeight::BF16)
            return __uint_as_float(static_cast<std::uint32_t>(static_cast<const std::uint16_t *>(native)[index]) << 16);
        else
        {
            static_assert(Encoding == NativeWeight::FP16);
            return __half2float(static_cast<const __half *>(native)[index]);
        }
    }

    /**
     * @brief Evaluate the exact original fixed-order block dot for one output cell.
     * @param k Positive original reduction width.
     * @param activation Returns the original activation at a logical K column.
     * @param weight Returns its original prepared weight at that column.
     * @param parts Exclusive CTA scratch, one word per original thread.
     * @return Final result in lane zero; other lanes do not own an output.
     * @details All 256 threads enter. A resident caller must join the CTA before
     * any subsequent task reuses the same scratch after lane zero's publication.
     */
    template <class Activation, class Weight>
    __device__ __forceinline__ float originalBlockDot(int k, Activation activation, Weight weight,
        float (&parts)[kOriginalBlockThreads])
    {
        float sum = 0.0f;
        for (int c = static_cast<int>(threadIdx.x); c < k; c += kOriginalBlockThreads)
            sum += activation(c) * weight(c);
        parts[threadIdx.x] = sum;
        __syncthreads();
        if (threadIdx.x >= 32u) return 0.0f;
        // The original strides 128, 64 and 32 are cross-warp; the
        // remaining five levels are the unchanged shuffle-down tree.
        const int lane = threadIdx.x;
        const float low = (parts[lane] + parts[lane + 128]) + (parts[lane + 64] + parts[lane + 192]);
        const float high = (parts[lane + 32] + parts[lane + 160]) + (parts[lane + 96] + parts[lane + 224]);
        float result = low + high;
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            result += __shfl_down_sync(0xffffffffu, result, stride);
        return result;
    }

    /**
     * @brief Map the original 256 logical float-dot lanes onto one physical warp.
     * @param k Positive original reduction width.
     * @param activation Returns the original activation at a logical K column.
     * @param weight Returns its original prepared weight at that column.
     * @return Original block dot result in physical lane zero.
     * @details Each physical lane owns eight disjoint original lanes. It does
     * not interleave their accumulators, and combines them in exactly the
     * block tree's 128/64/32 order, including empty-lane identities. Thus a
     * resident vocabulary wave may process eight independent columns per CTA
     * without shared storage or changing which FP32 operation owns a rounding.
     */
    template <class Activation, class Weight>
    __device__ __forceinline__ float originalWarpDot(int k, Activation activation, Weight weight)
    {
        constexpr int width = 32;
        constexpr int sections = kOriginalBlockThreads / width;
        static_assert(sections == 8);
        const int lane = static_cast<int>(threadIdx.x) & (width - 1);
        float virtualLane[sections]{};
#pragma unroll
        for (int section = 0; section < sections; ++section)
        {
            float value = 0.0f;
            for (int c = lane + section * width; c < k; c += kOriginalBlockThreads)
                value += activation(c) * weight(c);
            virtualLane[section] = value;
        }
        const float low = (virtualLane[0] + virtualLane[4]) + (virtualLane[2] + virtualLane[6]);
        const float high = (virtualLane[1] + virtualLane[5]) + (virtualLane[3] + virtualLane[7]);
        float result = low + high;
#pragma unroll
        for (int stride = 16; stride > 0; stride >>= 1)
            result += __shfl_down_sync(0xffffffffu, result, stride);
        return result;
    }
} // namespace llaminar2::cuda::floating_projection
