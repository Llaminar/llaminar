/**
 * @file CUDAOriginalFloatingExpertDot.cuh
 * @brief Original CUDA grouped floating expert decode arithmetic inside an existing CTA.
 *
 * Both standalone and resident owners can use this fixed 256-thread FMA and
 * explicit RN tree. It takes only the original row-major weight view; it does
 * not launch a kernel, prepack a weight, change activation precision or choose
 * a new owner. The projection consumer owns its FP32 weighting boundary.
 */
#pragma once

#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include "kernels/common/DeviceMoEFloatingWarp.h"
#include "kernels/common/DeviceSwiGLUNumericalContract.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace llaminar2::cuda::moe::original_floating
{
    inline constexpr int kThreads = 256; ///< Threads in the original serial decode tree.

    /** @return The original float expansion for one native contiguous weight element. */
    __device__ __forceinline__ float weight(const void *data, std::size_t offset, DeviceMoEWeightFormat format)
    {
        switch (format)
        {
        case DeviceMoEWeightFormat::FP32: return static_cast<const float *>(data)[offset];
        case DeviceMoEWeightFormat::BF16: return __bfloat162float(static_cast<const __nv_bfloat16 *>(data)[offset]);
        case DeviceMoEWeightFormat::FP16: return __half2float(static_cast<const __half *>(data)[offset]);
        default: __trap(); return 0.f;
        }
    }

    /** @brief Ordered results for one warp's original column, second used only for Gate/Up. */
    struct WarpResult { float first, second; };

    /**
     * @brief Concentrate one original 256-partition tree into a warp without changing any FP32 edges.
     * @tparam Pair Evaluate two matched projections with the same activation operand.
     * @param first,second Native physical matrix views, second unused unless Pair.
     * @param n Original matrix column assigned to this whole warp.
     * @param format Immutable admitted physical storage encoding.
     * @param activation Returns one original FP32 K operand (stored or clamped SwiGLU).
     * @return Original block reduction result in lane zero of this warp.
     */
    template<bool Pair, class Input, class FirstWeight, class SecondWeight>
    __device__ __forceinline__ WarpResult projectWarpOperands(int reduction,
        const Input &activation, const FirstWeight &first, const SecondWeight &second)
    {
        namespace warp = device_moe_floating_warp;
        const auto lane = static_cast<int>(threadIdx.x) % warp::width;
        float firstSum[warp::partitions_per_lane]{}, secondSum[warp::partitions_per_lane]{};
        // Register p is the original lane + 32*p. Its increasing-K FMA
        // order and the original inter-partition tree are independent of
        // the adjacent columns owned by other warps in this CTA.
        for (int base = 0; base < reduction; base += warp::partitions)
        {
#pragma unroll
            for (int p = 0; p < warp::partitions_per_lane; ++p)
            {
                const auto k = base + lane + p * warp::width;
                if (k < reduction)
                {
                    const float x = activation(k);
                    firstSum[p] = fmaf(x, first(k), firstSum[p]);
                    if constexpr (Pair) secondSum[p] = fmaf(x, second(k), secondSum[p]);
                }
            }
        }
        if constexpr (Pair) return {warp::reduce(firstSum), warp::reduce(secondSum)};
        return {warp::reduce(firstSum), 0.f};
    }

    /** @brief Keep the original contiguous matrices on the same reduction tree. */
    template<bool Pair, class Input>
    __device__ __forceinline__ WarpResult projectWarp(DeviceMoEFloatingMatrixDesc first, DeviceMoEFloatingMatrixDesc second,
        int n, DeviceMoEWeightFormat format, const Input &activation)
    {
        const auto offset = static_cast<std::size_t>(n) * first.k;
        return projectWarpOperands<Pair>(first.k, activation,
            [&](int k) { return weight(first.data, offset + k, format); },
            [&](int k) { return weight(second.data, offset + k, format); });
    }

    /** @brief One original block reduction or a paired Gate/Up reduction without changing either tree. */
    template<bool Pair>
    __device__ __forceinline__ void reduce(float *first, float *second, float firstSum, float secondSum)
    {
        first[threadIdx.x] = firstSum;
        if constexpr (Pair) second[threadIdx.x] = secondSum;
        __syncthreads();
        for (int stride = kThreads / 2; stride > 0; stride >>= 1)
        {
            if (static_cast<int>(threadIdx.x) < stride)
            {
                first[threadIdx.x] = device_fp32_contract::add(first[threadIdx.x], first[threadIdx.x + stride]);
                if constexpr (Pair)
                    second[threadIdx.x] = device_fp32_contract::add(second[threadIdx.x], second[threadIdx.x + stride]);
            }
            __syncthreads();
        }
    }

    /**
     * @brief Evaluate the original same-column paired Gate/Up dot.
     * @param hidden Original FP32 activation row.
     * @param gate,up The admitted complete floating expert matrices.
     * @param n Original output column in the two matching projections.
     * @param format Immutable physical encoding of the complete expert.
     * @param gateSums,upSums Exclusive original 256-lane CTA scratch, carrying results at zero.
     * @param live A block-uniform exact validity decision from the caller; false performs no operand reads.
     */
    __device__ __forceinline__ void gateUp(const float *hidden, DeviceMoEFloatingMatrixDesc gate,
        DeviceMoEFloatingMatrixDesc up, int n, DeviceMoEWeightFormat format, float *gateSums, float *upSums, bool live)
    {
        float g = 0.f, u = 0.f;
        if (live)
        {
            const auto base = static_cast<std::size_t>(n) * gate.k;
            for (int k = static_cast<int>(threadIdx.x); k < gate.k; k += kThreads)
            {
                const auto x = hidden[k];
                g = fmaf(x, weight(gate.data, base + k, format), g);
                u = fmaf(x, weight(up.data, base + k, format), u);
            }
        }
        reduce<true>(gateSums, upSums, g, u);
    }

    /**
     * @brief Evaluate one complete floating Down column from the original clamped SwiGLU expression.
     * @param gate,up Original FP32 Gate/Up rows with no pre-applied clamp or low-precision conversion.
     * @param down Exact physical weight view.
     * @param n Original output column.
     * @param format Immutable native floating weight encoding.
     * @param operandLimit Exact model-authored clamp (zero means disabled).
     * @param sums Exclusive original 256-lane CTA scratch, carrying result at zero.
     * @param live A block-uniform exact validity decision; false performs no operand reads.
     */
    __device__ __forceinline__ void down(const float *gate, const float *up, DeviceMoEFloatingMatrixDesc down,
        int n, DeviceMoEWeightFormat format, float operandLimit, float *sums, bool live)
    {
        float sum = 0.f;
        if (live)
        {
            const auto base = static_cast<std::size_t>(n) * down.k;
            for (int k = static_cast<int>(threadIdx.x); k < down.k; k += kThreads)
            {
                const auto x = device_swiglu_contract::swigluValue(gate[k], up[k], operandLimit);
                sum = fmaf(x, weight(down.data, base + k, format), sum);
            }
        }
        reduce<false>(sums, nullptr, sum, 0.f);
    }
}
