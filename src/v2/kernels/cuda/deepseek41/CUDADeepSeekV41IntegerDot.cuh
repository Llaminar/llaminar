/**
 * @file CUDADeepSeekV41IntegerDot.cuh
 * @brief Exact dot products of 32 signed bytes on the tensor cores, as FP32.
 */
#pragma once

#include "CUDADeepSeekV41Common.cuh"
#include "kernels/cuda/gemm/CUDAResidentRoutedImmaTeam.cuh"

namespace llaminar2::deepseek41::cuda_grid
{
/** @brief The dot product as FP32. The tensor core adds it to the bits of 1.5 * 2^23, so one subtraction replaces a slow conversion; |dot| < 2^16. */
inline constexpr std::int32_t kFloatBias = 0x4b400000;
__device__ __forceinline__ float unbiased(std::int32_t bits) { return __fsub_rn(__int_as_float(bits), 12582912.0f); }
__device__ __forceinline__ void multiplyBiased(std::int32_t (&d)[4], const std::uint32_t (&a)[4], std::uint32_t low, std::uint32_t high)
{
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(low), "r"(high), "r"(kFloatBias));
}
} // namespace llaminar2::deepseek41::cuda_grid
