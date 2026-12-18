#pragma once
#include "CUDADeepSeekV4IndexerFP8Group.cuh"

namespace llaminar2::deepseek4::cuda::indexer_fp8 {
// Long-pool key-major ownership: a CTA keeps a decoded key tile until
// every causal query in the current bounded score pass has consumed it.
// Three async query slots overlap 16-byte copies with WGMMA consumption.
__device__ __forceinline__ void scoreKeyMajor(const float *query,
    const float *weights, const std::uint8_t *keys, float *scores,
    unsigned start, unsigned rows, unsigned pitch, ResidentBank &bank)
{
    const unsigned tid=threadIdx.x, wg=tid/128, lane=tid%128;
    const unsigned extent=min(pitch,(start+rows)/4);
    for (unsigned key=blockIdx.x*64; key<extent; key+=gridDim.x*64) {
        for (unsigned i=tid; i<64*16; i+=512) {
            const unsigned k=i/16;
            stageSelectorKey(key+k<extent ? keys+std::size_t(key+k)*kHopperIndexerFormat.entryBytes() : nullptr,
                             k,i%16,bank.keys,bank.scales);
        }
        // First row whose causal prefix contains at least one key in this tile.
        const unsigned first=4*(key+1)>start+1 ? 4*(key+1)-start-1 : 0;
        auto *ring = reinterpret_cast<std::uint8_t *>(&bank + 1);
        auto enqueue = [&](unsigned base, unsigned slot) {
            if (base+wg<rows) {
                const auto *src=reinterpret_cast<const uint4 *>(query)+std::size_t(base+wg)*2048;
                auto *dst=reinterpret_cast<uint4 *>(ring+(slot*4+wg)*8192);
                for (unsigned i=lane; i<512; i+=128) {
                    const unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(dst+i));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(src+i) : "memory");
                }
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
        };
        for (unsigned slot=0;slot<3;++slot) enqueue(first+slot*4,slot);
        for (unsigned rowBase=first; rowBase<rows; rowBase+=4) {
            const unsigned row=rowBase+wg;
            const unsigned slot=((rowBase-first)/4)%3;
            asm volatile("cp.async.wait_group 2;" ::: "memory");
            const auto *queryTile=ring+(slot*4+wg)*8192;
            if (row<rows && lane<64) bank.weights[wg][lane]=weights[std::size_t(row)*64+lane];

            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncthreads();
            if (row<rows) {
                const auto visible=min(pitch,(start+row+1)/4);
                scoreTile(bank.keys,queryTile,bank.scales,bank.weights[wg],lane,
                          min(64u,visible-key),scores+std::size_t(row)*pitch+key);
            }
            __syncthreads();
            enqueue(rowBase+12,slot);
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    }
}
}
