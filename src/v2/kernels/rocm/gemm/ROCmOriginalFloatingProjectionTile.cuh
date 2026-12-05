/**
 * @file ROCmOriginalFloatingProjectionTile.cuh
 * @brief Exact participant-local ROCm floating single-column reduction.
 *
 * HIP twin of the CUDA floating decode projection tile: the same fixed-order
 * 256-thread tree (cross-warp strides 128/64/32 then the 32-lane shuffle
 * tree), the same prepared FP32/FP16/BF16 weight encodings, and the same
 * lane-owned publication. The 32-lane arithmetic subgroup is independent of
 * the hardware wave (gfx906 = 64 lanes); HIP shuffle width 32 preserves the
 * CUDA warp semantics.
 */
#pragma once
#if defined(DSV4_HIP) || defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif
#include <cstddef>
#include <cstdint>

namespace llaminar2::rocm::floating_projection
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
            return __builtin_bit_cast(
                float, static_cast<std::uint32_t>(static_cast<const std::uint16_t *>(native)[index]) << 16);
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
            result += __shfl_down_sync(0xffffffffffffffffull, result, stride, 32);
        return result;
    }
} // namespace llaminar2::rocm::floating_projection
