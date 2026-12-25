#pragma once
#include "kernels/deepseek4/DeepSeekV4KVFormat.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cute/arch/mma_sm90_gmma.hpp>
#include <cstdint>
#include <utility>

namespace llaminar2::deepseek4::cuda::indexer_fp8 {
// K-major SW128: each row's low three bits XOR the 16-byte vector index.
__device__ __forceinline__ unsigned swizzled(unsigned row, unsigned k) {
    return row * 128 + (k ^ ((row & 7) << 4));
}
__device__ __forceinline__ std::uint64_t descriptor(const void *p) {
    return (static_cast<std::uint64_t>(__cvta_generic_to_shared(p)) >> 4) |
        (std::uint64_t{64} << 32) | (std::uint64_t{1} << 62);
}
/** @brief Match persistent keys: BF16 before absmax, one power-of-two
 * scale across the four K32 issues. Fold that scale into the head weight. */
__device__ __forceinline__ void stageQueryHead(const float *query, float weight,
                                              unsigned head, unsigned lane,
                                              std::uint8_t *tile, float *weights) {
    float x[4];
    #pragma unroll
    for (unsigned g=0;g<4;++g) x[g]=__bfloat162float(__float2bfloat16_rn(query[g*32+lane]));
    float peak = fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
    #pragma unroll
    for (unsigned d=16; d; d>>=1)
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
    const float scale=qat::exp2i(qat::fp8ScaleExponent(peak));
    #pragma unroll
    for (unsigned i=0;i<4;++i)
        tile[swizzled(head,lane+32*i)]=__nv_cvt_float_to_fp8(x[i]/scale,__NV_SATFINITE,__NV_E4M3);
    if (!lane) weights[head]=weight*scale;
}

/** @brief Sixteen lanes deliver a key. The 132-byte pitch only guarantees
 * four-byte alignment in the pool; the swizzled tile permits eight. */
__device__ __forceinline__ void stageSelectorKey(const std::uint8_t *packed,
    unsigned row, unsigned part, std::uint8_t *tile, float *scales) {
    uint2 values{};
    float scale=1.f;
    if(packed) {
        const auto *words = reinterpret_cast<const unsigned *>(packed) + 2 * part;
        values = make_uint2(words[0], words[1]);
        scale = *reinterpret_cast<const float *>(packed + kHopperIndexerFormat.scaleOffset());
    }
    const unsigned at=swizzled(row,part*8);
    *reinterpret_cast<uint2 *>(tile+at)=values;
    if(!part) scales[row]=scale;
}

} // namespace llaminar2::deepseek4::cuda::indexer_fp8
