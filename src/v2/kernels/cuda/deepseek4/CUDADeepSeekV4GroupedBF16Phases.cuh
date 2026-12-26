/** @file CUDADeepSeekV4GroupedBF16Phases.cuh
 * @brief Attention HC, FFN normalization and routing inside the 384-lane grouped post owner.
 */
#pragma once

#include "kernels/cuda/ops/CUDAInlineBankSum.cuh"
#include "CUDADeepSeekV4GroupedBF16PhaseAdapters.cuh"
#include "CUDADeepSeekV4PrefillHCMixerCompensated.cuh"
#include "CUDADeepSeekV4PrefillHCWriteMix.cuh"

namespace llaminar2::deepseek4::cuda::post_attention::grouped_bf16_phases
{
// Only the first 256 lanes participate in the masked phases. All three
// warpgroups join the grid before the next owner reuses the scratch bank.
using Logical = ::llaminar2::cuda::PrefixWarpPhase<256,4>;
namespace grouped_bf16 = ::llaminar2::grouped_bf16;
union Scratch
{
    hc_warp::Scratch hc;
    inline_dense::Scratch router;
    ScoredPostAttentionScratch<1024,16,256> selection;
    device_integer_scan::Scratch<grouped_bf16::kThreads> grouping;
};

/**
 * @brief Original ordered attention HC write, published four consecutive columns of one row per thread.
 *
 * Arithmetic is cuda_detail::publishHCColumn's, element by element: y_k = post[k] * block, then fmaf over
 * the old streams in ascending order j = 0..hc-1 with comb[j * hc + k]. Every old lane of the owned
 * row x columns cells is read before any is published, so trunk/output may alias exactly or be distinct;
 * the cells of distinct threads are disjoint. Each row is split into ceil(hidden / 4) quads whose live
 * width never crosses the row, so every original hidden width and hc in [1, 4] keeps its exact extent.
 *
 * Vector width comes from the bound views. Host admission (DeepSeekV4PostAttentionLowering) requires
 * hidden % 32 == 0 with equal attention/read/terminal widths, so every row and stream offset is a 128-byte
 * multiple; block/trunk/output are arena tensor storage plus a legal byte offset. HCQuadViews derives the
 * vector property once per thread from the actual bound pointers: for allocation-aligned views each quad is
 * one 16-byte transaction per stream, and an unaligned legal subview keeps identical arithmetic and extent
 * through the scalar lane form.
 */
struct HCQuadViews
{
    static constexpr unsigned kColumns=4;
    bool vector;
    __device__ __forceinline__ explicit HCQuadViews(const HCWriteArgs &h)
        : vector(h.hidden%kColumns==0 && !((reinterpret_cast<std::uintptr_t>(h.block)|
            reinterpret_cast<std::uintptr_t>(h.trunk)|reinterpret_cast<std::uintptr_t>(h.output))&15u)) {}
    __device__ __forceinline__ float4 load(const float *p,unsigned live) const
    {
        if (vector) return *reinterpret_cast<const float4 *>(p);
        return {p[0],live>1?p[1]:0.0f,live>2?p[2]:0.0f,live>3?p[3]:0.0f};
    }
    __device__ __forceinline__ void store(float *p,unsigned live,float4 v) const
    {
        if (vector) { *reinterpret_cast<float4 *>(p)=v; return; }
        p[0]=v.x; if (live>1) p[1]=v.y; if (live>2) p[2]=v.z; if (live>3) p[3]=v.w;
    }
};

__device__ __forceinline__ float4 hcScale(float s,float4 b) { return {s*b.x,s*b.y,s*b.z,s*b.w}; }
__device__ __forceinline__ float4 hcFma(float c,float4 x,float4 y)
{
    return {fmaf(c,x.x,y.x),fmaf(c,x.y,y.y),fmaf(c,x.z,y.z),fmaf(c,x.w,y.w)};
}

/** @brief Publish every live attention HC cell of the first @p rows rows for a fixed stream count HC. */
template<int HC>
__device__ __forceinline__ void publishAttentionHCQuads(const HCWriteArgs &h,unsigned rows)
{
    const HCQuadViews v(h);
    const auto width=static_cast<unsigned>(h.hidden);
    const auto stride=static_cast<std::size_t>(width);
    const auto quads=(width+HCQuadViews::kColumns-1u)/HCQuadViews::kColumns;
    for (auto q=std::size_t(blockIdx.x)*blockDim.x+threadIdx.x; q<std::size_t(rows)*quads;
         q+=std::size_t(gridDim.x)*blockDim.x)
    {
        const std::size_t r=q/quads;
        const unsigned d=static_cast<unsigned>(q%quads)*HCQuadViews::kColumns;
        const auto live=min(width-d,HCQuadViews::kColumns);
        const auto base=r*HC*stride+d;
        const float4 block=v.load(h.block+r*stride+d,live);
        // Read every original lane before publishing any output (exact in-place aliasing).
        float4 x[HC];
#pragma unroll
        for (int j=0;j<HC;++j) x[j]=v.load(h.trunk+base+j*stride,live);
        const float *post=h.post+r*HC;
        const float *comb=h.comb+r*HC*HC;
#pragma unroll
        for (int k=0;k<HC;++k)
        {
            float4 y=hcScale(post[k],block);
#pragma unroll
            for (int j=0;j<HC;++j) y=hcFma(comb[j*HC+k],x[j],y);
            v.store(h.output+base+static_cast<std::size_t>(k)*stride,live,y);
        }
    }
}

/** @brief Dispatch the bound stream count (1..4, as admitted by the original HC write) to its exact form. */
__device__ __forceinline__ void publishAttentionHCQuads(const HCWriteArgs &h,unsigned rows)
{
    switch (h.hc)
    {
    case 4: publishAttentionHCQuads<4>(h,rows); break;
    case 3: publishAttentionHCQuads<3>(h,rows); break;
    case 2: publishAttentionHCQuads<2>(h,rows); break;
    case 1: publishAttentionHCQuads<1>(h,rows); break;
    default: cuda_detail::invalidDeviceState(); // unreachable: host admission requires 1 <= hc <= 4
    }
}

/** @brief Publish the attention HC, the compensated mixer and the FFN read before the router reuses its rounded rows.
 * @tparam Interior The trunk is and stays BF16. Otherwise it is FP32, or leaves this owner as FP32 behind the last layer. */
template<bool Interior>
__device__ __forceinline__ void prefix(const PrefillBF16PostAttentionPrefix &a,unsigned rows,
    Scratch &scratch,cooperative_groups::grid_group grid,std::uint16_t *rounded,
    scored256::Stage *routerRing,unsigned char *sharedCodes,float *sharedScales,const PeerPushBankBinding &sum)
{
    namespace bank = ::llaminar2::cuda::inline_bank_sum;
    // BF16 residual stream; the terminal layer restores the FP32 trunk its successors read.
    if ((a.hcTrunk == PrefillHCTrunk::BF16) != Interior) cuda_detail::invalidDeviceState();
    if (a.hcTrunk != PrefillHCTrunk::FP32 && !hc_row::admits(a.ffnRead)) cuda_detail::invalidDeviceState();
    if (a.attentionBlock16 && a.hcTrunk == PrefillHCTrunk::FP32) cuda_detail::invalidDeviceState();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    static_assert(8u * 24u * sizeof(float) <= 4096u * sizeof(std::uint16_t));
    if (sum.active())
    {
        // Complete the attention block in place. Holding the peer's words next to the accumulators of the joint pass below would spill.
        const auto &h = a.attention.trunk;
        if (!a.attentionBlock16 || h.hidden != static_cast<int>(hc_row::kHidden)) cuda_detail::invalidDeviceState();
        if (!threadIdx.x) bank::await(sum.peer);
        __syncthreads();
        bank::fold(reinterpret_cast<std::uint16_t *>(const_cast<float *>(h.block)), sum.receive, std::size_t(rows) * hc_row::kHidden);
        grid.sync();
        if (!blockIdx.x && !threadIdx.x) bank::retire(sum.peer);
    }
    if constexpr (Interior)
    {
        // The new streams reach the mixer products without a second read of the trunk.
        static_assert(sizeof(hc_write_mix::Bank) <= kGroupedBF16PostDynamicBytes);
        hc_write_mix::project(a.attention.trunk, a.attentionBlock16, a.ffnMix, rows, reinterpret_cast<float *>(rounded),
            *reinterpret_cast<hc_write_mix::Bank *>(routerRing), grid);
    }
    else
    {
        if (a.hcTrunk == PrefillHCTrunk::BF16ToFP32)
            hc_row::writeWiden(a.attention.trunk,rows,*reinterpret_cast<hc_row::Image *>(routerRing),a.attentionBlock16);
        else publishAttentionHCQuads(a.attention.trunk,rows);
        grid.sync();
        mixer_compensated::project(a.ffnMix, rows, reinterpret_cast<float *>(rounded), grid);
    }
#else
    cuda_detail::invalidDeviceState();
#endif
    grid.sync();
    // the CTA-owned read publishes the once-rounded router rows with its FP32 output. The decision is
    // re-derived from the bound views on each use; nothing extra stays live across the join.
    static_assert(3u * sizeof(hc_row::Image) <= kGroupedBF16PostDynamicBytes && kGroupedBF16PostThreads == 384u);
    if (hc_row::admits(a.ffnRead) && prefillPostRoundedStride(hc_row::kHidden) == hc_row::kHidden)
    {
        static_assert(sizeof(hc_row::RowBank<6>) <= kGroupedBF16PostDynamicBytes);
        if constexpr (Interior) // warp-owned rows over bulk-delivered images
            hc_row::publishRowsBF16<6>(a.ffnRead, rows, *reinterpret_cast<hc_row::RowBank<6> *>(routerRing),
                rounded, sharedCodes, sharedScales);
        else
            hc_row::publishRows<false, 3>(a.ffnRead, rows, reinterpret_cast<hc_row::Image *>(routerRing),
                [&](unsigned r, unsigned d, float v) {
                    rounded[static_cast<std::size_t>(r) * hc_row::kHidden + d] = static_cast<std::uint16_t>(masked_dense::pairRN(v, v));
                }, hc_row::TrunkIO::FP32, sharedCodes, sharedScales);
        // TMA reads complete M64 tiles: the last tile's dead rows receive zero codes (as the retired pack did).
        const std::size_t tail = (std::size_t((rows + 63u) / 64u * 64u) - rows) * hc_row::kHidden;
        for (auto i = (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 16u; i < tail; i += std::size_t(gridDim.x) * blockDim.x * 16u)
            *reinterpret_cast<uint4 *>(sharedCodes + std::size_t(rows) * hc_row::kHidden + i) = make_uint4(0u, 0u, 0u, 0u);
        asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    else if constexpr (Interior) cuda_detail::invalidDeviceState();
    else if (Logical::participates()) hc_warp::publishRows<true>(a.ffnRead,rows,scratch.hc);
    grid.sync();
    const auto experts=static_cast<unsigned>(a.routes.selection.experts);
    const auto hidden=static_cast<unsigned>(a.ffnRead.hidden);
    if (!(hc_row::admits(a.ffnRead) && prefillPostRoundedStride(hc_row::kHidden) == hc_row::kHidden))
        masked_dense::publishRounded(a.ffnRead.output,rounded,hidden,rows,grid);
    if (hidden == 4096u && experts == 256u && a.routes.selection.topK == 6 &&
        (a.routes.selection.hashTable || a.routes.selection.bias) &&
        !(reinterpret_cast<std::uintptr_t>(a.routerGate) & 15u))
    {
        // The first eight warps issue the same ascending K16 chain as the
        // 256-lane member. The ring retires before shared or routed use.
        if (Logical::participates())
            for (unsigned task = blockIdx.x; task < 4u * ((rows + 127u) / 128u); task += gridDim.x)
            {
                const unsigned row = task / 4u * 128u, column = task % 4u * 64u;
                scored256::project<Logical>(routerRing, rounded + row * 4096u,
                    reinterpret_cast<const std::uint16_t *>(a.routerGate) + column * 4096u,
                    a.routes.logits + row * 256u + column, rows - row);
            }
        grid.sync();
        scored256::select(a.routes, rows);
        grid.sync();
        return;
    }
    if (Logical::participates())
    {
        const inline_dense::Projection p{reinterpret_cast<const std::uint16_t *>(a.routerGate),
            a.routes.logits,experts,hidden};
        for (auto task=blockIdx.x;task<inline_dense::tasks(rows,experts);task+=gridDim.x)
            masked_dense::project<Logical>(p,scratch.router,task,rows,rounded);
    }
    grid.sync();
    if (Logical::participates())
    {
        const auto &r=a.routes;
        for (auto row=blockIdx.x;row<rows;row+=gridDim.x)
        {
            auto *logits=r.logits+std::size_t(row)*r.selection.experts;
            const auto first=std::size_t(row)*r.selection.topK;
            masked_router::transformScoredRouterRow<1024,16,256,Logical>(logits,row,r.selection,scratch.selection.scored);
            Logical::join();
            masked_router::publishOriginalRouterTopKRow<1024,16,256,true,Logical>(logits,r.selection.experts,
                r.selection.topK,true,scratch.selection.selected,[&](int k,int expert,float probability) {
                    r.ids[first+k]=static_cast<float>(expert);
                    r.weights[first+k]=r.routeScale==1.0f?probability:__fmul_rn(probability,r.routeScale);
                });
        }
    }
    grid.sync();
}

} // namespace llaminar2::deepseek4::cuda::post_attention::grouped_bf16_phases
