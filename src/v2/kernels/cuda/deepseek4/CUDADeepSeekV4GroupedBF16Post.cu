/** @file CUDADeepSeekV4GroupedBF16Post.cu
 * @brief Hopper counted TP post work entry. No standalone routed launch.
 */
// Deliberately NO `GPUDeepSeekV4Kernels.cuh`: that umbrella definitionally
// owns every shared kernel body, and this dedicated TU lives in the same
// cuda_backend archive as CUDADeepSeekV4Kernels.cu, so including it would emit
// duplicate host stubs. This TU provides only the grouped BF16 post entry; it
// pulls the exact types and helpers it needs from the post program and the
// ported grouped tile/phase headers, plus a reopened cuda_detail fragment that
// supplies the projection constants the post include chain requires.
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"  // cuda_detail::{kThreads,kWarps,publishHCColumn,invalidDeviceState}
#include "CUDADeepSeekV4GroupedBF16CudaDetail.cuh"             // cuda_detail::{kProjection*,require}
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillPostAttentionProgram.cuh"
#include "kernels/cuda/CUDABlockPhaseScope.cuh"
#include "CUDADeepSeekV4GroupedBF16Tile.cuh"
#include "CUDADeepSeekV4GroupedBF16Phases.cuh"
#include "CUDADeepSeekV4GroupedBF16Fold.cuh"
#include "CUDADeepSeekV4SharedFP8Wave.cuh"
#include "kernels/cuda/moe/CUDAResidentOwnerGroupingBody.cuh"


namespace llaminar2::deepseek4::cuda::post_attention
{
namespace grouped_bf16=::llaminar2::grouped_bf16;
using Scratch=grouped_bf16_phases::Scratch;
inline constexpr unsigned ticketRows=grouped_bf16::kPanels*grouped_bf16::kRows;
inline constexpr unsigned H=4096,F=1024,Top=6,E=256;
/** @brief private reads of the launch coordinates (no megakernel-long register behind them). */
__device__ __forceinline__ unsigned rlThread() { unsigned v; asm volatile("mov.u32 %0, %tid.x;" : "=r"(v)); return v; }
__device__ __forceinline__ unsigned rlBlock() { unsigned v; asm volatile("mov.u32 %0, %ctaid.x;" : "=r"(v)); return v; }
__device__ __forceinline__ unsigned rlBlocks() { unsigned v; asm volatile("mov.u32 %0, %nctaid.x;" : "=r"(v)); return v; }

/** @brief Stable grouping in three bounded passes. A CTA owns 384 consecutive slots; a lane's
 * rank is the sum of earlier equal lanes, earlier warps, earlier CTA tiles and earlier experts.
 * No schedule-dependent reservation, no order change, and no new allocation. The prefix table
 * borrows the uninitialized grouped8 slab until the join immediately before token quantization. */
template<class Owner>
__device__ __forceinline__ void tokenDirectory(const Owner &a, unsigned slots,
    unsigned char *codes, unsigned char *storage, device_integer_scan::Scratch<grouped_bf16::kThreads> &scan,
    cooperative_groups::grid_group grid)
{
    constexpr unsigned T=grouped_bf16::kThreads, W=T/32u;
    static_assert(T==384 && E<=T && H>=E*sizeof(int));
    const unsigned tiles=(slots+T-1u)/T;
    if (!codes || !slots || (reinterpret_cast<std::uintptr_t>(codes)&3u)) __trap();
    auto *prefix=reinterpret_cast<int *>(codes);
    auto *byWarp=reinterpret_cast<unsigned (*)[E]>(storage);
    auto *rt=a.runtime;
    const unsigned tid=rlThread(),lane=tid%32u,warp=tid/32u;
    for (unsigned tile=rlBlock();tile<tiles;tile+=rlBlocks())
    {
        const unsigned slot=tile*T+tid;
        const unsigned e=slot<slots?static_cast<unsigned>(rt->route_expert_ids[slot]):E;
        if (slot<slots && (e>=E || rt->route_participant_ids[slot]!=static_cast<int>(rt->participant_id))) __trap();
#pragma unroll
        for (unsigned i=lane;i<E;i+=32u) byWarp[warp][i]=0u;
        __syncwarp();
        const unsigned peers=__match_any_sync(0xffffffffu,e);
        const unsigned prior=__popc(peers & ((1u<<lane)-1u));
        if (e<E && !prior) byWarp[warp][e]=__popc(peers);
        __syncthreads();
        if (tid<E)
        {
            unsigned sum=0u;
#pragma unroll
            for (unsigned w=0;w<W;++w)
            {
                const unsigned n=byWarp[w][tid];
                byWarp[w][tid]=sum;sum+=n;
            }
            prefix[std::size_t(tid)*tiles+tile]=static_cast<int>(sum);
        }
        __syncthreads();
        if (e<E) a.originalToGrouped[slot]=static_cast<int>(byWarp[warp][e]+prior);
        __syncthreads();
    }
    grid.sync();
    for (unsigned e=rlBlock();e<E;e+=rlBlocks())
    {
        if (!tid && a.counts[e]) expert::owner_body::publishResidentOwnerDescriptors(a,e);
        const int offset=device_integer_scan::exclusive(tid<e?a.counts[tid]:0,scan).total;
        if (!tid) rt->expert_offsets[e]=offset;
        int base=offset;
        for (unsigned block=0;block<tiles;block+=T)
        {
            const unsigned i=block+tid;
            const auto idx=std::size_t(e)*tiles+i;
            const auto p=device_integer_scan::exclusive(i<tiles?prefix[idx]:0,scan);
            if (i<tiles) prefix[idx]=base+p.exclusive;
            base+=p.total;
        }
        if (base!=offset+a.counts[e] || base>static_cast<int>(slots)) __trap();
    }
    grid.sync();
    for (unsigned tile=rlBlock();tile<tiles;tile+=rlBlocks())
    {
        const unsigned slot=tile*T+tid;
        if (slot<slots)
        {
            const unsigned e=static_cast<unsigned>(rt->route_expert_ids[slot]);
            const int dest=prefix[std::size_t(e)*tiles+tile]+a.originalToGrouped[slot];
            if (static_cast<unsigned>(dest)>=slots) __trap();
            rt->grouped_token_ids[dest]=slot;
            rt->grouped_route_weights[dest]=rt->route_weights[slot];
            a.originalToGrouped[slot]=dest;
        }
    }
}

/** @brief One stable directory entry per positive group of up to three M64 panels. */
__device__ __forceinline__ void buildPanelDirectory(const NativeGroupedPostExperts &a,
    device_integer_scan::Scratch<grouped_bf16::kThreads> &scan)
{
    static_assert(E<=grouped_bf16::kThreads);
    const unsigned e=threadIdx.x;
    const int count=e<E?a.groups.counts[e]:0;
    if (count<0 || count>a.groups.slots) __trap();
    const int tickets=(count+ticketRows-1u)/ticketRows;
    const auto offset=device_integer_scan::exclusive(tickets,scan);
    if (offset.total<0 || static_cast<unsigned>(offset.total)>a.live.capacity) __trap();
    for (int i=0;i<tickets;++i) a.live.tiles[offset.exclusive+i]=e|((i*ticketRows)<<directory::kExpertBits);
    if (!e) *a.live.extent=offset.total;
}

/** @brief one power-of-two scale per row (the shared FP8 expert's rule). */
__device__ __forceinline__ float routedRowScale(float peak)
{
    const unsigned bits=__float_as_uint(__fdiv_rn(fmaxf(peak,1e-4f),448.f));
    return __uint_as_float((bits+0x7fffffu)&0x7f800000u);
}
__device__ __forceinline__ float unpackBF16(unsigned word,unsigned half) { return __uint_as_float((half?word>>16u:word&0xffffu)<<16u); }
__device__ __forceinline__ float routedPeak(float peak,uint4 v)
{
    peak=fmaxf(peak,fmaxf(fmaxf(fabsf(unpackBF16(v.x,0)),fabsf(unpackBF16(v.x,1))),fmaxf(fabsf(unpackBF16(v.y,0)),fabsf(unpackBF16(v.y,1)))));
    return fmaxf(peak,fmaxf(fmaxf(fabsf(unpackBF16(v.z,0)),fabsf(unpackBF16(v.z,1))),fmaxf(fabsf(unpackBF16(v.w,0)),fabsf(unpackBF16(v.w,1)))));
}
/** @brief Convert four consecutive BF16 values with two saturating RN E4M3 pair instructions. */
__device__ __forceinline__ unsigned packFourE4M3(unsigned p,unsigned q,float inv)
{
    std::uint16_t a,b;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(a) : "f"(__fmul_rn(unpackBF16(p,0),inv)),"f"(__fmul_rn(unpackBF16(p,1),inv)));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(b) : "f"(__fmul_rn(unpackBF16(q,0),inv)),"f"(__fmul_rn(unpackBF16(q,1),inv)));
    return static_cast<unsigned>(a)|(static_cast<unsigned>(b)<<16u);
}
/** @brief One warp pair quantizes a token and fans out identical E4M3 images into the six disjoint
 * expert rows required by the TMA descriptors. This is the complete-F-shard form only. The stable
 * scatter already publishes the inverse permutation for the terminal fold; here it is a write map.
 * Two warps exchange peaks via a double-buffered shared array. The next join retires both readers. Each lane holds eight uint4
 * vectors, converted just once and stored in six separate, coalesced segments. */
__device__ __forceinline__ void publishTokenFanout(const std::uint16_t *rounded,const int *inverse,unsigned live,
    unsigned rows,const GroupedBF16PostViews &w)
{
    const auto lo=reinterpret_cast<std::uintptr_t>(rounded),hi=lo+std::size_t(rows)*H*2u;
    const auto scales=reinterpret_cast<std::uintptr_t>(w.scaleUp),end=reinterpret_cast<std::uintptr_t>(w.grouped8)+std::size_t(live)*H;
    if (!inverse || !w.grouped8 || !w.scaleUp || (lo<end && scales<hi) || (lo&15u) || live!=rows*Top) __trap();
    const unsigned tid=rlThread(),lane=tid%32u,team=tid/64u,teams=grouped_bf16::kThreads/64u;
    const unsigned first=rlBlock()*teams+team,step=rlBlocks()*teams;
    static_assert(H==4096 && Top==6);
    __shared__ float peaks[2][grouped_bf16::kThreads/32u];
    unsigned parity=0;
#pragma unroll 1
    for (unsigned r=first;r<rows;r+=step,parity^=1u)
    {
        const int to=lane<Top ? inverse[std::size_t(r)*Top+lane] : 0;
        if (static_cast<unsigned>(to)>=live) __trap();
        const auto *const src=reinterpret_cast<const uint4 *>(rounded+std::size_t(r)*H)+tid%64u;
        uint4 row[8];
#pragma unroll
        for (int i=0;i<8;++i) row[i]=src[i*64];
        float peak=0.f;
#pragma unroll
        for (int i=0;i<8;++i) peak=routedPeak(peak,row[i]);
#pragma unroll
        for (int d=16;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
        if (!lane) peaks[parity][tid/32u]=peak;
        asm volatile("bar.sync %0, 64;" :: "r"(team+1u) : "memory");
        peak=fmaxf(peak,peaks[parity][(tid/32u)^1u]);
        const float scale=routedRowScale(peak),inv=__fdiv_rn(1.0f,scale);
        if (tid%64u<Top) w.scaleUp[to]=scale;
        unsigned dst[Top];
#pragma unroll
        for (unsigned route=0;route<Top;++route) dst[route]=__shfl_sync(0xffffffffu,to,route);
#pragma unroll
        for (int i=0;i<4;++i)
        {
            // Each half is a coalesced 256-byte warp store for each destination.
            const uint4 a=row[2*i],b=row[2*i+1];
            const unsigned x=packFourE4M3(a.x,a.y,inv),y=packFourE4M3(a.z,a.w,inv);
            const unsigned z=packFourE4M3(b.x,b.y,inv),v=packFourE4M3(b.z,b.w,inv);
#pragma unroll
            for (unsigned route=0;route<Top;++route)
            {
                auto *out=reinterpret_cast<uint2 *>(w.grouped8+std::size_t(dst[route])*H)+tid%64u+128u*i;
                out[0]=make_uint2(x,y);
                out[64]=make_uint2(z,v);
            }
        }
    }
}
/** @brief replace every live BF16 middle row by its E4M3 codes in place; the row scale goes to byte F. */
__device__ __forceinline__ void quantizeRoutedMiddle(std::uint16_t *middle,unsigned live)
{
    const unsigned thread=rlThread(),lane=thread%32u,warps=grouped_bf16::kThreads/32u;
    for (unsigned s=rlBlock()*warps+thread/32u;s<live;s+=rlBlocks()*warps)
    {
        auto *const row=reinterpret_cast<std::uint8_t *>(middle+std::size_t(s)*F);
        const auto *const src=reinterpret_cast<const uint4 *>(row)+lane*4u; // 32 values per lane
        float peak=0.f;
#pragma unroll
        for (int i=0;i<4;++i) peak=routedPeak(peak,src[i]);
#pragma unroll
        for (int d=16;d;d>>=1) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
        const float scale=routedRowScale(peak),inv=__fdiv_rn(1.0f,scale);
        // Reload one source vector at a time. The warp barrier below orders every
        // lane's last load before any lane overwrites the shared source row.
        uint4 out0,out1;
        { const uint4 a=src[0]; out0.x=packFourE4M3(a.x,a.y,inv); out0.y=packFourE4M3(a.z,a.w,inv); }
        { const uint4 a=src[1]; out0.z=packFourE4M3(a.x,a.y,inv); out0.w=packFourE4M3(a.z,a.w,inv); }
        { const uint4 a=src[2]; out1.x=packFourE4M3(a.x,a.y,inv); out1.y=packFourE4M3(a.z,a.w,inv); }
        { const uint4 a=src[3]; out1.z=packFourE4M3(a.x,a.y,inv); out1.w=packFourE4M3(a.z,a.w,inv); }
        __syncwarp();
        auto *const dst=reinterpret_cast<uint4 *>(row)+lane*2u;
        dst[0]=out0; dst[1]=out1;
        __syncwarp();
        if (!lane) *reinterpret_cast<float *>(row+F)=scale;
    }
}

template<bool GateUp>
__device__ __forceinline__ void publishRouted
    (const NativeGroupedPostExperts &a, const GroupedBF16PostViews &w, grouped_bf16::Bank &bank)
{
    constexpr int n=GateUp?F:H,k=GateUp?H:F,stripe=GateUp?grouped_bf16::kCols/2:grouped_bf16::kCols,cols=n/stripe;
    if (!rlThread()) bank.source[4]=reinterpret_cast<std::uint64_t>(GateUp?static_cast<const void *>(&w.mapUp):static_cast<const void *>(&w.mapDown));
    __syncthreads();
    for (unsigned ticket=rlBlock();ticket<static_cast<unsigned>(*a.live.extent)*cols;ticket+=rlBlocks())
    {
        const auto word=a.groups.directory[ticket/cols];
        const auto expert=word&directory::kExpertMask, first=word>>directory::kExpertBits;
        if (expert>=E) __trap();
        const auto count=static_cast<unsigned>(a.groups.counts[expert]);
        const int offset=a.groups.offsets[expert];
        if (first>=count || offset<0 || offset>a.groups.slots-static_cast<int>(count)) __trap();
        const auto &m0=GateUp?a.gateUp.gate[expert]:a.down.down[expert];
        const auto &m1=GateUp?a.gateUp.up[expert]:m0;
        const auto valid=[](const DeviceNativeQuantisedMatrixDesc &m) {
            return m.codebook_id==kNativeQuantisedMXFP4Codebook && m.payload && m.scales && m.n==n && m.k==k &&
                m.blocks_per_row==k/32 && !(reinterpret_cast<std::uintptr_t>(m.payload)&15u) &&
                !(reinterpret_cast<std::uintptr_t>(m.scales)&15u);
        };
        if (!valid(m0) || !valid(m1)) __trap();
        grouped_bf16::Panel panel{
            {m0.payload,static_cast<const std::uint8_t *>(m0.scales)},
            {m1.payload,static_cast<const std::uint8_t *>(m1.scales)},
            offset+static_cast<int>(first),static_cast<int>(min(count-first,ticketRows)),
            static_cast<int>(ticket%cols)*stripe,n,k,
            GateUp ? w.scaleUp : nullptr, w.middle,
            GateUp ? nullptr : a.down.weights, GateUp ? nullptr : a.down.output, a.gateUp.operandLimit};
        grouped_bf16::project<GateUp>(bank,panel);
    }
}

template<bool Interior>
__device__ __forceinline__ void executeGroupedBF16Post(
    const NativePrefillPostArguments &args, unsigned resident,
    std::uint16_t *rounded, const GroupedBF16PostViews &ws,
    const shared_fp8::Wave &sharedFP8,
    Scratch &scratch, unsigned char *storage)
{
    const auto rows=static_cast<unsigned>(args.rows.activeRows());
    const auto &a=args.compute;
    const auto &g=a.routed.packed;
    const auto *owner=&a.ownership;
    if (!rows || !rounded || !ws.activation || !ws.middle ||
        a.prefix.arithmetic != kCountedPostInlineArithmetic ||
        gridDim.x != groupedPostLiveBlocks(rows,resident)) __trap();
    if (a.prefix.producer!=AttentionHCProducer::Reduced || a.dsparkTape.bank || a.scatter.canonical ||
        owner->ownership!=expert::ResidentWholeExpertOwnership::LocalIntermediateShard ||
        owner->experts!=E || owner->topK!=Top) __trap();
    if (a.scatter.width!=H || g.down.columns!=H || g.gateUp.columns!=F || g.gateUp.reduction!=H || g.down.reduction!=F)
        __trap();
    if (a.prefix.ffnMix.count!=1 || a.prefix.ffnMix.projections[0].kind!=wave::ResidentProjectionEncoding::F32)
        __trap();
    auto &bank=*reinterpret_cast<grouped_bf16::Bank *>(storage);
    const auto grid=cooperative_groups::this_grid();
    static_assert(4 * sizeof(scored256::Stage) <= kGroupedBF16PostDynamicBytes);
    grouped_bf16_phases::prefix<Interior>(a.prefix, rows, scratch, grid, rounded,
        reinterpret_cast<scored256::Stage *>(storage), sharedFP8.codes, sharedFP8.scales, ws.attentionSum);
    {
        // Three row panels share one N256 weight tile. The grid selector relies on this width.
        static_assert(shared_fp8::WideTileScratch::kWidth == 256 && H == 4096);
        static_assert(sizeof(shared_fp8::WideTileScratch) <= kGroupedBF16PostDynamicBytes &&
            kGroupedBF16PostThreads >= 128u * shared_fp8::WideTileScratch::kPanels);
        // The final shared Down grid join retires the codes/scales loan and
        // phase scratch before the routed phase can overwrite either bank.
        // the CTA-owned FFN read already published the activation codes (same predicate as in the prefix).
        shared_fp8::publish(sharedFP8, rows,
            *reinterpret_cast<shared_fp8::WideTileScratch *>(storage), grid,
            hc_row::admits(a.prefix.ffnRead) && prefillPostRoundedStride(hc_row::kHidden) == hc_row::kHidden);
    }
    expert::owner_body::resetResidentOwnerCountsLanes(*owner,rows);
    grid.sync();
    expert::owner_body::countResidentOwnerRoutesLanes<true>(*owner,rows);
    grid.sync();
    const int slots=static_cast<int>(rows*Top);
    tokenDirectory(*owner,static_cast<unsigned>(slots),ws.grouped8,storage,scratch.grouping,grid);
    if (!blockIdx.x) buildPanelDirectory(g,scratch.grouping);
    grid.sync();
    // re-derived from the owner directory at each use (every use follows a grid join).
    const auto liveSlots=[&] { return static_cast<unsigned>(owner->offsets[E-1]+owner->counts[E-1]); };
    if (liveSlots()!=static_cast<unsigned>(slots)) __trap(); // complete local F shard
    // GateUp borrows the once-rounded router rows. It writes only the
    // disjoint middle; the join retires every A load before compact Down
    // may overwrite the rounded plane at the Gate allocation's base.
    publishTokenFanout(rounded,owner->originalToGrouped,liveSlots(),rows,ws);
    grid.sync();
    // Re-read the live panel count from the directory in each phase to bound register lifetime.
    publishRouted<true>(g, ws, bank);
    grid.sync();
    quantizeRoutedMiddle(ws.middle,liveSlots());
    grid.sync();
    publishRouted<false>(g, ws, bank);
    grid.sync();
    if (a.commit.topK!=Top || a.commit.trunk.hidden!=H) __trap();
    commitGrouped(a.commit, a.scatter.originalToGrouped,
        reinterpret_cast<const std::uint16_t *>(a.scatter.compactOutput), rows, grid,
        Interior, ws.ffnSum);
}

/** @brief The grouped post owner. Interior layers and the terminal layer differ in every access to the HC trunk: separate programs
 * keep each form's code and conditions out of the other's registers and instruction cache. */
template<bool Interior>
static __global__ __launch_bounds__(grouped_bf16::kThreads) void groupedBF16SharedFP8Post(
    const __grid_constant__ NativePrefillPostArguments args, unsigned resident,
    std::uint16_t *rounded, const __grid_constant__ GroupedBF16PostViews ws,
    const __grid_constant__ shared_fp8::Wave fp8)
{
    __shared__ Scratch scratch;
    extern __shared__ __align__(1024) unsigned char storage[];
    visitGrid<GridRegion::Post>(args.visit, args.rows);
    executeGroupedBF16Post<Interior>(args, resident, rounded, ws, fp8, scratch, storage);
}

const void *groupedBF16SharedFP8PostEntry(PrefillHCTrunk trunk)
{
    return trunk == PrefillHCTrunk::BF16 ? reinterpret_cast<const void *>(groupedBF16SharedFP8Post<true>)
                                         : reinterpret_cast<const void *>(groupedBF16SharedFP8Post<false>);
}

static_assert(grouped_bf16::kThreads == kGroupedBF16PostThreads);

#if CUDART_VERSION >= 13000
/** @brief Select the grouped work grid without changing the original selectors. */
static __global__ void selectGroupedBF16Post(cudaGraphDeviceNode_t handle,
    const __grid_constant__ NativePrefillPostArguments args, unsigned resident)
{
    const auto rows = static_cast<unsigned>(args.rows.activeRows());
    const auto blocks = groupedPostLiveBlocks(rows, resident);
    if (threadIdx.x == 0u)
    {
        if (blocks && cudaGraphKernelNodeSetGridDim(handle, dim3(blocks)) != cudaSuccess) __trap();
        if (cudaGraphKernelNodeSetEnabled(handle, blocks != 0u) != cudaSuccess) __trap();
    }
}

const void *groupedBF16PostSelectorEntry()
{
    return reinterpret_cast<const void *>(selectGroupedBF16Post);
}
#endif
} // namespace llaminar2::deepseek4::cuda::post_attention
