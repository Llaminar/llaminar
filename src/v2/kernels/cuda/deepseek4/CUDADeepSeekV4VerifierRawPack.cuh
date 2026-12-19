/**
 * @file CUDADeepSeekV4VerifierRawPack.cuh
 * @brief Coalesced exact raw-record codec for the tentative target. The original committed ring is not an output.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4VerifierSparseAttention.h"
#include <cuda_runtime.h>
#include <cstddef>

namespace llaminar2::deepseek4::cuda_detail
{
/** @brief Pack one live pending row; all arithmetic and byte positions use the canonical QAT codec. */
template<unsigned Threads>
__device__ __forceinline__ void packPendingRawRow(const DeepSeekV4CUDAVerifierPackRaw &a, std::size_t row)
{
    static_assert(Threads % 32u == 0u && kFP8BlockSize == 64);
    const auto *source = a.currentKeys + row * a.format.headDim;
    auto *entry = a.pendingRaw + row * a.format.entryBytes();
    const int tid = static_cast<int>(threadIdx.x), lane = tid % 32, warp = tid / 32;
    const int scales = a.format.scaleCount();
    // Absolute maximum is an order-independent selection, not an arithmetic
    // reduction. Each warp reads its FP8 group once, then stores both values
    // with an identical exponent. No full vector passes through shared memory.
    for (int group = warp; group < scales; group += Threads / 32)
    {
        const int offset = group * kFP8BlockSize;
        const float x = source[offset + lane], y = source[offset + lane + 32];
        float amax = fmaxf(0.0f, fmaxf(fabsf(x), fabsf(y)));
        #pragma unroll
        for (int delta = 16; delta > 0; delta >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, delta));
        const int exponent = qat::fp8ScaleExponent(amax);
        const float inv = qat::exp2i(-exponent);
        entry[offset + lane] = qat::encodeE4M3(qat::mulRn(x, inv));
        entry[offset + lane + 32] = qat::encodeE4M3(qat::mulRn(y, inv));
        if (lane == 0) entry[a.format.scaleOffset() + group] = static_cast<std::uint8_t>(exponent + 127);
    }
    const int nope = a.format.nopeDim(), ropeOffset = a.format.ropeOffset(), scaleOffset = a.format.scaleOffset();
    for (int c = tid; c < a.format.ropeDim; c += Threads)
    {
        const auto value = qat::encodeBF16(source[nope + c]);
        entry[ropeOffset + 2 * c] = static_cast<std::uint8_t>(value);
        entry[ropeOffset + 2 * c + 1] = static_cast<std::uint8_t>(value >> 8);
    }
    for (int p = tid + scaleOffset + scales; p < a.format.entryBytes(); p += Threads)
        entry[p] = 0;
}

} // namespace llaminar2::deepseek4::cuda_detail
