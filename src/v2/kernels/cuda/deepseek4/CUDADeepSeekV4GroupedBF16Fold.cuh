#pragma once
/** @file CUDADeepSeekV4GroupedBF16Fold.cuh
 * @brief Ordered terminal fold for the counted grouped BF16 post owner.
 */
#include "CUDADeepSeekV4PostAttentionCommit.cuh"
#include "kernels/cuda/ops/CUDAInlineBankSum.cuh"

namespace llaminar2::deepseek4::cuda::post_attention
{
/** @brief Request the six compact sectors together, then fold in original route order.
 * @param sum Active: a BF16 result is this participant's partial and also goes to the peer, whose next kernel adds both. */
__device__ __forceinline__ void commitGrouped(const PreweightedFFNCommit &a,const int *inverse,
    const std::uint16_t *compact,unsigned rows,cooperative_groups::grid_group grid,bool combined16=false,const PeerPushBankBinding &sum={})
{
    if (combined16 && (!a.shared || a.shared==a.combined || a.routed==a.combined || a.trunk.output)) __trap();
    constexpr unsigned H=4096,Top=6,tileColumns=128,tilesPerRow=H/tileColumns;
    if ((reinterpret_cast<std::uintptr_t>(compact)&15u)!=0u) __trap();
    const unsigned lane=threadIdx.x%32u;
    const unsigned stride=gridDim.x*blockDim.x/32u;
    const unsigned capacity=rows*Top;
    if (combined16)
    {
        // row-owned fold (the entry check guarantees a separate shared bank and no trunk publication).
        constexpr unsigned wide=256u;
        if ((reinterpret_cast<std::uintptr_t>(a.combined)&15u)!=0u) __trap();
        namespace bank=::llaminar2::cuda::inline_bank_sum;
        std::uint16_t *remote=nullptr;
        if (sum.active())
        {
            if (!threadIdx.x) bank::awaitRetired(sum.peer);
            __syncthreads();
            remote=bank::peerBank(sum.peer);
        }
#pragma unroll 1
        for (auto row=(blockIdx.x*blockDim.x+threadIdx.x)/32u;row<rows;row+=stride)
        {
            const int own=lane<Top?inverse[row*Top+lane]:-1;
            if (own < -1 || (own>=0 && static_cast<unsigned>(own)>=capacity)) __trap();
            int slot[Top];
#pragma unroll
            for (unsigned route=0;route<Top;++route) slot[route]=__shfl_sync(0xffffffffu,own,route);
            struct Tile { uint4 v[Top]; float4 s[2]; };
            const auto request=[&](unsigned tile) {
                Tile x;
                const unsigned column=tile*wide+lane*8u;
#pragma unroll
                for (unsigned route=0;route<Top;++route)
                    x.v[route]=slot[route]<0 ? make_uint4(0u,0u,0u,0u)
                        : *reinterpret_cast<const uint4 *>(compact+std::size_t(slot[route])*H+column);
                x.s[0]=prefill_fold::load(a.shared+std::size_t(row)*H+column,4);
                x.s[1]=prefill_fold::load(a.shared+std::size_t(row)*H+column+4u,4);
                return x;
            };
            Tile next=request(0u);
#pragma unroll 1
            for (unsigned tile=0;tile<H/wide;++tile)
            {
                const Tile now=next;
                if (tile+1u<H/wide) next=request(tile+1u);
                unsigned packed[4];
#pragma unroll
                for (unsigned half=0;half<2u;++half)
                {
                    float4 sum{};
#pragma unroll
                    for (unsigned route=0;route<Top;++route)
                    {
                        const unsigned w0=half?now.v[route].z:now.v[route].x,w1=half?now.v[route].w:now.v[route].y;
                        sum=prefill_fold::add(sum,make_float4(__uint_as_float(w0<<16),__uint_as_float(w0&0xffff0000u),
                            __uint_as_float(w1<<16),__uint_as_float(w1&0xffff0000u)));
                    }
                    const float4 v=now.s[half];
                    const float4 combined=make_float4(__fadd_rn(v.x,sum.x),__fadd_rn(v.y,sum.y),__fadd_rn(v.z,sum.z),__fadd_rn(v.w,sum.w));
                    const auto pack=[](float lo,float hi) { unsigned word; asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(word) : "f"(hi),"f"(lo)); return word; };
                    packed[2u*half]=pack(combined.x,combined.y);
                    packed[2u*half+1u]=pack(combined.z,combined.w);
                }
                const uint4 word=make_uint4(packed[0],packed[1],packed[2],packed[3]);
                const auto at=std::size_t(row)*H+tile*wide+lane*8u;
                *reinterpret_cast<uint4 *>(reinterpret_cast<std::uint16_t *>(a.combined)+at)=word;
                if (remote) *reinterpret_cast<uint4 *>(remote+at)=word;
            }
        }
        if (remote) __threadfence_system(); // Every thread orders its own stores to the peer before the announcement.
        grid.sync();
        if (remote && !blockIdx.x && !threadIdx.x) bank::publish(sum.peer);
        return;
    }
    for (auto item=(blockIdx.x*blockDim.x+threadIdx.x)/32u;item<rows*tilesPerRow;item+=stride)
    {
        const unsigned row=item/tilesPerRow,column=(item%tilesPerRow)*tileColumns+lane*4u;
        const int own=lane<Top?inverse[row*Top+lane]:-1;
        if (own < -1 || (own>=0 && static_cast<unsigned>(own)>=capacity)) __trap();
        const auto address=[&](unsigned route) {
            const int slot=__shfl_sync(0xffffffffu,own,route);
            return slot<0 ? static_cast<const std::uint16_t *>(nullptr):compact+std::size_t(slot)*H+column;
        };
        const auto *p0=address(0),*p1=address(1),*p2=address(2),*p3=address(3),*p4=address(4),*p5=address(5);
        // each route's four RN BF16 words, widened exactly; a missing slot is +0.
        const auto load=[](const std::uint16_t *p) {
            if (!p) return float4{};
            const uint2 w=*reinterpret_cast<const uint2 *>(p);
            return make_float4(__uint_as_float(w.x<<16),__uint_as_float(w.x&0xffff0000u),__uint_as_float(w.y<<16),__uint_as_float(w.y&0xffff0000u));
        };
        const float4 v0=load(p0),v1=load(p1),v2=load(p2),v3=load(p3),v4=load(p4),v5=load(p5);
        auto sum=prefill_fold::add(float4{},v0);
        sum=prefill_fold::add(sum,v1);
        sum=prefill_fold::add(sum,v2);
        sum=prefill_fold::add(sum,v3);
        sum=prefill_fold::add(sum,v4);
        sum=prefill_fold::add(sum,v5);
        const auto i=std::size_t(row)*H+column;
        // Unlike the compact interior sum, the FP32 terminal boundary retains
        // the original ordered routed bank as well as the combined publication.
        const auto combined=prefill_fold::publishBanks(a.shared,a.routed,a.combined,i,4,sum);
        if (a.trunk.output)
        {
            cuda_detail::publishHCColumn(a.trunk,row,column,combined.x);
            cuda_detail::publishHCColumn(a.trunk,row,column+1u,combined.y);
            cuda_detail::publishHCColumn(a.trunk,row,column+2u,combined.z);
            cuda_detail::publishHCColumn(a.trunk,row,column+3u,combined.w);
        }
    }
    grid.sync();
}
}
