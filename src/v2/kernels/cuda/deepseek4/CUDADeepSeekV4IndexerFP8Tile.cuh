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

using Dot = cute::SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_SS_TN<>;
template<std::size_t... I>
__device__ __forceinline__ void issue(std::uint64_t a, std::uint64_t b, float (&v)[32],
                                      bool accumulate, std::index_sequence<I...>) {
    Dot::fma(a, b, v[I]..., accumulate ? cute::SM90::GMMA::ScaleOut::One : cute::SM90::GMMA::ScaleOut::Zero);
}
// All 128 lanes participate. Each lane publishes at most two key scores.
__device__ __forceinline__ void scoreTile(const std::uint8_t *keys, const std::uint8_t *query,
    const float *keyScale, const float *weight, unsigned lane, unsigned live, float *scores) {
    float v[32]{};
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
    #pragma unroll
    for (unsigned k = 0; k < 128; k += 32)
        issue(descriptor(keys + k), descriptor(query + k), v, k != 0, std::make_index_sequence<32>{});
    asm volatile("wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;" ::: "memory");
    const unsigned h = (lane & 3) * 2;
    const unsigned key = (lane / 32) * 16 + (lane % 32) / 4;
    float sum[4]{};
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
        sum[0] += fmaxf(v[4*j],0.f)*weight[8*j+h];
        sum[1] += fmaxf(v[4*j+1],0.f)*weight[8*j+h+1];
        sum[2] += fmaxf(v[4*j+2],0.f)*weight[8*j+h];
        sum[3] += fmaxf(v[4*j+3],0.f)*weight[8*j+h+1];
    }
    float lo = (sum[0]+sum[1])*keyScale[key], hi = (sum[2]+sum[3])*keyScale[key+8];
    #pragma unroll
    for (int mask = 1; mask <= 2; mask <<= 1) {
        lo += __shfl_xor_sync(0xffffffffu,lo,mask);
        hi += __shfl_xor_sync(0xffffffffu,hi,mask);
    }
    if (!h) {
        if (key < live) scores[key] = lo;
        if (key+8 < live) scores[key+8] = hi;
    }
}
}
