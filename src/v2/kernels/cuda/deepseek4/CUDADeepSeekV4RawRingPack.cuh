/**
 * @file CUDADeepSeekV4RawRingPack.cuh
 * @brief Participant-local compact raw-ring publication shared by both Wo entries.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4Kernels.h"

namespace llaminar2::deepseek4::cuda_detail
{
    inline constexpr unsigned kRawPackThreads = 256;

    /** @brief First chunk position; reject a foreign or incomplete row frontier. */
    __device__ inline int contiguousStart(const std::int32_t *positions, int r)
    {
        const int start = positions[0];
        if (start < 0 || positions[r] != start + r) __trap();
        return start;
    }

    /** @brief Per-block scale exponents of a shared vector; all threads participate. */
    __device__ inline void blockExponents(const float *vec, int blocks, int blockSize, bool fp4, int *exponents)
    {
        for (int b = threadIdx.x; b < blocks; b += kRawPackThreads)
        {
            const float amax = qat::absMax(vec + b * blockSize, blockSize);
            exponents[b] = fp4 ? qat::fp4ScaleExponent(amax) : qat::fp8ScaleExponent(amax);
        }
        __syncthreads();
    }

    /** @brief qat::packKVEntry of a shared vector; all threads participate. */
    __device__ inline void packKVShared(const PackedKVEntryFormat &format, const float *vec, int *exponents,
        std::uint8_t *entry)
    {
        const int nope = format.nopeDim();
        blockExponents(vec, format.scaleCount(), kFP8BlockSize, false, exponents);
        for (int c = threadIdx.x; c < nope; c += kRawPackThreads)
            entry[c] = qat::encodeE4M3(qat::mulRn(vec[c], qat::exp2i(-exponents[c / kFP8BlockSize])));
        for (int c = threadIdx.x; c < format.ropeDim; c += kRawPackThreads)
        {
            const std::uint16_t payload = qat::encodeBF16(vec[nope + c]);
            entry[format.ropeOffset() + 2 * c] = static_cast<std::uint8_t>(payload & 0xFFu);
            entry[format.ropeOffset() + 2 * c + 1] = static_cast<std::uint8_t>(payload >> 8);
        }
        for (int b = threadIdx.x; b < format.entryBytes() - format.scaleOffset(); b += kRawPackThreads)
            entry[format.scaleOffset() + b] =
                b < format.scaleCount() ? static_cast<std::uint8_t>(exponents[b] + 127) : std::uint8_t{0};
        __syncthreads();
    }

    /** @brief CTA-exclusive raw operand bank, overlaid with Wo tile storage. */
    struct RawRingPackScratch
    {
        float vec[kMaxHeadDim];
        int exponents[kMaxHeadDim / kFP4BlockSize];
    };

    /** @brief Publish one surviving row to its original ring location. */
    template <bool Piece = false>
    __device__ __forceinline__ void packRawRingRow(const RawStoreArgs &a, int r, int pos, RawRingPackScratch &scratch)
    {
        const float *src = a.kv + static_cast<std::size_t>(r) * a.format.headDim;
        for (int c = threadIdx.x; c < a.format.headDim; c += kRawPackThreads) scratch.vec[c] = src[c];
        __syncthreads();
        packKVShared(a.format, scratch.vec, scratch.exponents,
            a.ring + ((Piece ? a.paged.skip(a.window) : 0u) + static_cast<std::size_t>(pos % a.window)) * a.format.entryBytes());
    }
}
