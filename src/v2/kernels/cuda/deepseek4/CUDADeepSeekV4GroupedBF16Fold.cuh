#pragma once
/** @file CUDADeepSeekV4GroupedBF16Fold.cuh
 * @brief Ordered terminal fold for the counted grouped BF16 post owner.
 */
#include "CUDADeepSeekV4PostAttentionCommit.cuh"

namespace llaminar2::deepseek4::cuda::post_attention
{
/** @brief Request the six compact sectors together, then fold in original route order. */
__device__ __forceinline__ void commitGrouped(const PreweightedFFNCommit &a,const int *inverse,
    const float *compact,unsigned rows,cooperative_groups::grid_group grid)
{
    constexpr unsigned H=4096,Top=6,tileColumns=128,tilesPerRow=H/tileColumns;
    if ((reinterpret_cast<std::uintptr_t>(compact)&15u)!=0u) __trap();
    const unsigned lane=threadIdx.x%32u;
    const unsigned stride=gridDim.x*blockDim.x/32u;
    const unsigned capacity=rows*Top;
    for (auto item=(blockIdx.x*blockDim.x+threadIdx.x)/32u;item<rows*tilesPerRow;item+=stride)
    {
        const unsigned row=item/tilesPerRow,column=(item%tilesPerRow)*tileColumns+lane*4u;
        const int own=lane<Top?inverse[row*Top+lane]:-1;
        if (own < -1 || (own>=0 && static_cast<unsigned>(own)>=capacity)) __trap();
        const auto address=[&](unsigned route) {
            const int slot=__shfl_sync(0xffffffffu,own,route);
            return slot<0 ? static_cast<const float *>(nullptr):compact+std::size_t(slot)*H+column;
        };
        const auto *p0=address(0),*p1=address(1),*p2=address(2),*p3=address(3),*p4=address(4),*p5=address(5);
        float4 v0{},v1{},v2{},v3{},v4{},v5{};
        // Independent, sector-aligned memory requests precede the strictly
        // ordered additions. A missing slot is +0, never a serial edge cut.
        asm volatile("{ .reg .pred p0,p1,p2,p3,p4,p5;\n"
            "setp.ne.u64 p0,%24,0; setp.ne.u64 p1,%25,0; setp.ne.u64 p2,%26,0;\n"
            "setp.ne.u64 p3,%27,0; setp.ne.u64 p4,%28,0; setp.ne.u64 p5,%29,0;\n"
            "@p0 ld.global.v4.f32 {%0,%1,%2,%3},[%24];\n"
            "@p1 ld.global.v4.f32 {%4,%5,%6,%7},[%25];\n"
            "@p2 ld.global.v4.f32 {%8,%9,%10,%11},[%26];\n"
            "@p3 ld.global.v4.f32 {%12,%13,%14,%15},[%27];\n"
            "@p4 ld.global.v4.f32 {%16,%17,%18,%19},[%28];\n"
            "@p5 ld.global.v4.f32 {%20,%21,%22,%23},[%29]; }"
            : "+f"(v0.x),"+f"(v0.y),"+f"(v0.z),"+f"(v0.w), "+f"(v1.x),"+f"(v1.y),"+f"(v1.z),"+f"(v1.w),
              "+f"(v2.x),"+f"(v2.y),"+f"(v2.z),"+f"(v2.w), "+f"(v3.x),"+f"(v3.y),"+f"(v3.z),"+f"(v3.w),
              "+f"(v4.x),"+f"(v4.y),"+f"(v4.z),"+f"(v4.w), "+f"(v5.x),"+f"(v5.y),"+f"(v5.z),"+f"(v5.w)
            : "l"(p0),"l"(p1),"l"(p2),"l"(p3),"l"(p4),"l"(p5) : "memory");
        auto sum=prefill_fold::add(float4{},v0);
        sum=prefill_fold::add(sum,v1);
        sum=prefill_fold::add(sum,v2);
        sum=prefill_fold::add(sum,v3);
        sum=prefill_fold::add(sum,v4);
        sum=prefill_fold::add(sum,v5);
        const auto i=std::size_t(row)*H+column;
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
