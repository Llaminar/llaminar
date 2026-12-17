/** @file CUDADeepSeekV4GroupedBF16Phases.cuh
 * @brief Width adapters for P24's exact non-routed phases in the same 384-lane body.
 */
#pragma once

#include "CUDADeepSeekV4GroupedBF16PhaseAdapters.cuh"
#include "CUDADeepSeekV4PrefillHCMixerBF16.cuh"
#include "CUDADeepSeekV4PrefillHCMixerCompensated.cuh"

#include <type_traits>

namespace llaminar2::deepseek4::cuda::post_attention::grouped_bf16_phases
{
using Logical = ::llaminar2::cuda::PrefixWarpPhase<256,4>;
namespace grouped_bf16 = ::llaminar2::grouped_bf16;
namespace dp = wave::fixed_double;
// Published ATT prefix geometry. The first 256 lanes use their original
// 8x8 rectangles and fixed arithmetic; the third WG still joins the grid.
inline constexpr unsigned kPrefixRows=8;
using DPPhase=::llaminar2::cuda::FullBlockPhase;
inline constexpr unsigned kDPThreads=grouped_bf16::kThreads;
static_assert(kDPThreads==256||kDPThreads==384);
inline constexpr unsigned kDRows=kDPThreads/8u,kDCols=64,kDK=32,kFixedStages=3;

struct alignas(16) FixedStage
{
    float a[kDRows][kDK];
    std::uint16_t b[kDCols][kDK];
};
struct FixedBank { FixedStage stages[kFixedStages]; };
union Scratch
{
    float floating[kPrefixRows][wave::kResidentProjectionThreads];
    hc_warp::Scratch hc;
    inline_dense::Scratch router;
    ScoredPostAttentionScratch<1024,16,256> selection;
    device_integer_scan::Scratch<grouped_bf16::kThreads> grouping;
    wave::ResidentProjectionScratch shared;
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

/** @brief The dense shared owner never admits either tensor mixer. Keep those
 * operand lifetimes out of its register budget, and reject inconsistent bindings. */
template<bool SharedFP8>
__device__ __forceinline__ void prefix(const PrefillBF16PostAttentionPrefix &a,unsigned rows,
    Scratch &scratch,cooperative_groups::grid_group grid,std::uint16_t *rounded,
    scored256::Stage *routerRing)
{
    publishAttentionHCQuads(a.attention.trunk,rows);
    grid.sync();
    if (a.mixerArithmetic != PrefillHCMixerArithmetic::OrderedFP32)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        static_assert(sizeof(mixer_bf16::Tile) * (grouped_bf16::kThreads / 32u) <=
            4 * sizeof(scored256::Stage));
        static_assert(8u * 24u * sizeof(float) <= 4096u * sizeof(std::uint16_t));
        // Both policies borrow the rounded rows for ordered partials. Only
        // single-term WMMA needs the router ring for operand staging.
        auto *parts = reinterpret_cast<float *>(rounded);
        if constexpr (!SharedFP8) cuda_detail::invalidDeviceState();
        else if (a.mixerArithmetic == PrefillHCMixerArithmetic::HopperCompensatedBF16)
            mixer_compensated::project(a.ffnMix, rows, parts, grid);
        else if (a.mixerArithmetic == PrefillHCMixerArithmetic::HopperBF16)
            mixer_bf16::project(a.ffnMix, rows, reinterpret_cast<mixer_bf16::Tile *>(routerRing), parts, grid);
        else cuda_detail::invalidDeviceState();
#else
        cuda_detail::invalidDeviceState();
#endif
    }
    else if (Logical::participates())
    {
        const auto &w=a.ffnMix;
        const auto &p=w.projections[0];
        const auto cols=tiles::residentBK64Tiles(p.columns,wave::kResidentFloatingColumns);
        const auto work=tiles::residentBK64Tiles(rows,kPrefixRows)*cols;
        // Same ordered FP32 cells in position-major delivery (no K-loop joins). The 256
        // logical lanes join on named barrier 4/256; the third warpgroup never enters.
        // One step of lookahead keeps the 168-register 384-lane owner spill-free (two spilled an earlier port).
        static_assert(std::is_same_v<Logical,::llaminar2::cuda::PrefixWarpPhase<wave::position_major::kChains,4>>);
        for (auto t=blockIdx.x;t<work;t+=gridDim.x)
        {
            const auto first=t/cols*kPrefixRows;
            wave::position_major::publishTile<Logical,wave::position_major::Delivery{.passRows=8u,.lookahead=1u}>(static_cast<const float *>(p.floating),p.output,p.columns,
                w.input,w.reduction,first,min(rows-first,kPrefixRows),t%cols*wave::kResidentFloatingColumns,
                scratch.shared.positionMajor);
        }
    }
    grid.sync();
    if (Logical::participates()) hc_warp::publishRows<true>(a.ffnRead,rows,scratch.hc);
    grid.sync();
    const auto experts=static_cast<unsigned>(a.routes.selection.experts);
    const auto hidden=static_cast<unsigned>(a.ffnRead.hidden);
    masked_dense::publishRounded(a.ffnRead.output,rounded,hidden,rows,grid);
    if (hidden == 4096u && experts == 256u && a.routes.selection.topK == 6 &&
        !a.routes.selection.hashTable && a.routes.selection.bias &&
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

/** @brief Keep D's two n8 fragments per warp and triple-buffered delivery.
 * Two or three 4-warp row groups own the block's 32x64 or 48x64 cells. Each group
 * reads its own A and reuses the same B sectors; C's ascending K8/order and
 * RN conversion after each original partition do not change.
 */
__device__ __forceinline__ void fixedTile(const float *input,const std::uint16_t *weight,float *output,
    unsigned n,unsigned k,unsigned firstRow,unsigned liveRows,unsigned firstColumn,FixedBank &bank)
{
    const unsigned tid=threadIdx.x,warp=tid/32u,lane=tid%32u,quad=lane/4u,kLane=lane%4u;
    const unsigned rowBase=(warp/4u)*16u,colBase=(warp%4u)*16u;
    const auto blocks=dp::contract::halfMMABlocks(static_cast<int>(k));
    const auto stages=static_cast<unsigned>(blocks)*(dp::kBlock/kDK);
    const auto copy=[&](unsigned s) {
        if(s<stages)
        {
            auto &dst=bank.stages[s%kFixedStages];
            const unsigned base=s*kDK,r=tid/8u,x=tid%8u*4u;
            if(r<((liveRows+15u)&~15u))
            {
                const bool valid=r<liveRows&&base+x<k;
                const auto *src=valid?input+std::size_t(firstRow+r)*k+base+x:input;
                grouped_bf16::copySector(&dst.a[r][dp::wide::aChunk(r,x/4u)*4u],src,valid);
            }
            if(tid<kDCols*4u)
            {
                const unsigned c=tid/4u,y=tid%4u*8u;
                const bool valid=firstColumn+c<n&&base+y<k;
                const auto *src=valid?weight+std::size_t(firstColumn+c)*k+base+y:weight;
                grouped_bf16::copySector(&dst.b[c][dp::wide::bChunk(c,y/8u)*8u],src,valid);
            }
        }
        asm volatile("cp.async.commit_group;" :::"memory");
    };
    float f[2][4]{};
    unsigned s=0;
    copy(0); copy(1);
#pragma unroll 1
    for(int partition=0;partition<dp::contract::kPartitions;++partition)
    {
        double d[2][4]{};
        const auto end=static_cast<unsigned>(dp::contract::partitionBegin(partition+1,blocks))*(dp::kBlock/kDK);
        for(;s<end;++s)
        {
            asm volatile("cp.async.wait_group 1;" :::"memory");
            DPPhase::join(); // Publish current and retire every previous reader.
            copy(s+2);
            const auto &stage=bank.stages[s%kFixedStages];
            if(rowBase<liveRows)
#pragma unroll
                for(unsigned unit=0;unit<kDK/8u;++unit)
                {
                    double a[4],b[2][2];
#pragma unroll
                    for(unsigned i=0;i<4;++i)
                    {
                        const unsigned r=rowBase+quad+(i&1u)*8u,x=unit*8u+kLane+(i/2u)*4u;
                        asm("cvt.f64.f32 %0,%1;":"=d"(a[i]):"f"(stage.a[r][dp::wide::aChunk(r,x/4u)*4u+x%4u]));
                    }
#pragma unroll
                    for(unsigned j=0;j<2;++j)
#pragma unroll
                        for(unsigned h=0;h<2;++h)
                        {
                            const unsigned c=colBase+j*8u+quad,x=unit*8u+kLane+h*4u;
                            const auto bits=static_cast<std::uint32_t>(stage.b[c][dp::wide::bChunk(c,x/8u)*8u+x%8u])<<16;
                            asm("cvt.f64.f32 %0,%1;":"=d"(b[j][h]):"f"(__uint_as_float(bits)));
                        }
                    dp::wide::mma16x8x8(d[0],a,b[0]);
                    dp::wide::mma16x8x8(d[1],a,b[1]);
                }
        }
#pragma unroll
        for(unsigned j=0;j<2;++j)
#pragma unroll
            for(unsigned e=0;e<4;++e)
            {
                const float v=__double2float_rn(d[j][e]);
                f[j][e]=partition==0?v:__fadd_rn(f[j][e],v);
            }
    }
    asm volatile("cp.async.wait_group 0;" :::"memory");
    DPPhase::join();
#pragma unroll
    for(unsigned h=0;h<2;++h)
    {
        const unsigned r=rowBase+quad+h*8u;
        if(r>=liveRows) continue;
#pragma unroll
        for(unsigned j=0;j<2;++j)
        {
            const unsigned c=firstColumn+colBase+j*8u+kLane*2u;
            const auto base=std::size_t(firstRow+r)*n+c;
            if(c<n) output[base]=f[j][h*2u];
            if(c+1<n) output[base+1]=f[j][h*2u+1u];
        }
    }
}

template<unsigned Slots>
__device__ __forceinline__ void fixedWave(const wave::ResidentProjectionWave<Slots> &w,const float *input,
    unsigned rows,FixedBank &bank,cooperative_groups::grid_group grid)
{
    {
        unsigned offset=0;
        for (unsigned i=0;i<w.count;++i)
        {
            const auto &p=w.projections[i];
            const auto cols=tiles::residentBK64Tiles(p.columns,kDCols);
            const auto work=tiles::residentBK64Tiles(rows,kDRows)*cols;
            const auto first=(blockIdx.x+gridDim.x-offset%gridDim.x)%gridDim.x;
            for (auto t=first;t<work;t+=gridDim.x)
            {
                const auto row=t/cols*kDRows;
                fixedTile(input,static_cast<const std::uint16_t *>(p.floating),p.output,p.columns,w.reduction,
                    row,min(rows-row,kDRows),t%cols*kDCols,bank);
            }
            offset+=work;
        }
    }
    grid.sync();
}

static __device__ __noinline__ void shared(const NativeDenseSharedPrefill &a,unsigned rows,FixedBank &bank)
{
    const auto grid=cooperative_groups::this_grid();
    fixedWave(a.gateUp,a.gateUp.input,rows,bank,grid);
    auto *gate=a.gateUp.projections[0].output;
    const auto *up=a.gateUp.projections[1].output;
    for (auto i=blockIdx.x*blockDim.x+threadIdx.x;i<rows*a.down.reduction;i+=gridDim.x*blockDim.x)
    {
        float g=gate[i],u=up[i];
        if (a.operandLimit>0.0f) device_swiglu_contract::clampOperands(g,u,a.operandLimit);
        gate[i]=(g/(1.0f+expf(-g)))*u;
    }
    grid.sync();
    fixedWave(a.down,gate,rows,bank,grid);
}
} // namespace llaminar2::deepseek4::cuda::post_attention::grouped_bf16_phases
