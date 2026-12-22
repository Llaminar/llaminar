#pragma once
#include "DeepSeekV4IndexerSelectorWord.h"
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
// One warp per packed key or query head. Keep scaling homogeneous over
// all 128 elements so that the K32 issues share one FP32 accumulator.
__device__ __forceinline__ float stageRow(const float (&x)[4], unsigned row,
                                         unsigned lane, std::uint8_t *tile) {
    float peak = fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
    #pragma unroll
    for (unsigned d=16; d; d>>=1)
        peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
    const float bound=fmaxf(peak/448.f,0x1p-126f);
    int exponent;
    const float fraction=frexpf(bound,&exponent);
    const float scale=ldexpf(1.f,exponent-(fraction==0.5f));
    #pragma unroll
    for (unsigned i=0;i<4;++i)
        tile[swizzled(row,lane+32*i)]=__nv_cvt_float_to_fp8(x[i]/scale,__NV_SATFINITE,__NV_E4M3);
    return scale;
}

__device__ __forceinline__ void stageKey(const std::uint8_t *packed, unsigned row,
                                        unsigned lane, std::uint8_t *tile, float *scales) {
    float x[4]{};
    if (packed) {
        constexpr unsigned table=0xc8643210u;
        #pragma unroll
        for (unsigned g=0;g<4;++g) {
            const unsigned code=(packed[g*16+lane/2]>>(4*(lane&1)))&15;
            const float magnitude=0.5f*float((table>>(4*(code&7)))&15);
            x[g]=ldexpf(code&8 ? -magnitude : magnitude,int(packed[64+g])-127);
        }
    }
    const float scale=stageRow(x,row,lane,tile);
    if (!lane) scales[row]=scale;
}

__device__ __forceinline__ void stageQueryHead(const float *query, float weight,
                                              unsigned head, unsigned lane,
                                              std::uint8_t *tile, float *weights) {
    float x[4];
    #pragma unroll
    for (unsigned g=0;g<4;++g) x[g]=query[g*32+lane];
    const float scale=stageRow(x,head,lane,tile);
    if (!lane) weights[head]=weight*scale;
}

// Express values in units of the E4M3 minimum subnormal, 2^-9.
// A code with doubled magnitude q maps to q * 2^(14-delta) units.
// Evaluate the complete RNE table at compile time, including subnormals.
constexpr unsigned fp8Units(unsigned code) {
    const unsigned e=code>>3, m=code&7;
    return e ? (8+m)<<(e-1) : m;
}
struct KeyDecodeTable {
    unsigned lo[20]{}, hi[20]{};
    constexpr KeyDecodeTable() {
        constexpr unsigned magnitude[]{0,1,2,3,4,6,8,12};
        for (unsigned delta=0; delta<20; ++delta) {
            for (unsigned m=1; m<8; ++m) {
                const unsigned target=magnitude[m]<<14;
                unsigned nearest=0;
                std::uint64_t best=target;
                for (unsigned c=1; c<=126; ++c) {
                    const std::uint64_t x=std::uint64_t{fp8Units(c)}<<delta;
                    const std::uint64_t error=x<target ? target-x : x-target;
                    if (error<best || (error==best && !(c&1))) {
                        best=error; nearest=c;
                    }
                }
                (m<4 ? lo[delta] : hi[delta]) |= nearest << ((m&3)*8);
            }
        }
    }
};
static __device__ __constant__ KeyDecodeTable keyDecodeTable{};
static_assert(KeyDecodeTable{}.hi[0]==0x7c787470u);

__device__ __forceinline__ uint2 decodeKeyWord(unsigned word,unsigned delta) {
    const unsigned lo=keyDecodeTable.lo[delta];
    const unsigned hi=keyDecodeTable.hi[delta];
    const unsigned selectors=word&0x77777777u;
    unsigned a,b;
    asm("prmt.b32 %0,%1,%2,%3;":"=r"(a):"r"(lo),"r"(hi),"r"(selectors));
    asm("prmt.b32 %0,%1,%2,%3;":"=r"(b):"r"(lo),"r"(hi),"r"(selectors>>16));
    return make_uint2(a|((word<<4)&0x80808080u),b|(word&0x80808080u));
}

// Four lanes per K32 block, sixteen lanes per key. Magnitude selectors
// are transposed in the fixture bank; sign positions are unchanged.
__device__ __forceinline__ void stageSelectorKey(const std::uint8_t *packed,
    unsigned row, unsigned part, std::uint8_t *tile, float *scales) {
    uint2 values{};
    float scale=1.f;
    if(packed) {
        const unsigned exponents=*reinterpret_cast<const unsigned *>(packed+64);
        const unsigned top=max(max(exponents&255u,(exponents>>8)&255u),
                               max((exponents>>16)&255u,exponents>>24));
        const unsigned e=(exponents>>(8*(part/4)))&255u;
        const unsigned basis=max(top,7u);
        const auto parity=decodeKeyWord(indexerSelectorWord(reinterpret_cast<const unsigned *>(packed)[part]),
                                        min(basis-e,19u));
        // The routed register operand uses even/odd vectors. Our shared
        // K-major tile instead needs the original consecutive K order.
        asm("prmt.b32 %0,%1,%2,0x5140;":"=r"(values.x):"r"(parity.x),"r"(parity.y));
        asm("prmt.b32 %0,%1,%2,0x7362;":"=r"(values.y):"r"(parity.x),"r"(parity.y));
        scale=__uint_as_float((basis-6u)<<23);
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
