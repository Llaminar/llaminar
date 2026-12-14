/** @file CUDADeepSeekV4GroupedFP8Post.cu
 * @brief Hopper-only cooperative post owner. No decode, hosted or shared FP8 selection here.
 */
#include "CUDADeepSeekV4GroupedFP8Post.h"
#include "CUDADeepSeekV4SharedFP8Wave.cuh"
#if !defined(__CUDA_ARCH__) || defined(__CUDA_ARCH_FEAT_SM90_ALL)
#include "CUDADeepSeekV4GroupedBF16CudaDetail.cuh"
#include "kernels/cuda/moe/CUDAResidentOwnerGroupingBody.cuh"
#include "CUDADeepSeekV4PrefillPostAttentionProgram.cuh"
#include "CUDADeepSeekV4GroupedFP8Tile.cuh"
#include "CUDADeepSeekV4GroupedFP8Prefix.cuh"
namespace llaminar2::deepseek4::cuda::post_attention
{
namespace
{
inline constexpr unsigned H=4096,F=1024,Top=6,E=256;
static_assert(kGroupedFP8Threads==cuda_detail::kThreads);
static_assert(sizeof(grouped_fp8::Scratch)<=kGroupedFP8DynamicBytes);
static_assert(sizeof(inline_dense::Scratch)<=kGroupedFP8DynamicBytes);
template<bool GateUp>
__device__ __forceinline__ void publishRouted
    (const NativeGroupedPostExperts &a,const GroupedFP8Views &w,grouped_fp8::Scratch &bank,unsigned tickets, const unsigned char *codes, const float *scales, const int *originalSlots, unsigned liveSlots)
{
    constexpr int n=GateUp?F:H,k=GateUp?H:F,stripe=GateUp?32:64,cols=n/stripe;
    const unsigned warpgroup = threadIdx.x / 128;
    constexpr unsigned teams = kGroupedFP8Threads / 128;
    static_assert(teams == 2 && cols % teams == 0);
    for (unsigned ticket=blockIdx.x*teams+warpgroup;ticket<tickets*cols;ticket+=gridDim.x*teams)
    {
        // Interleave equal stripe pairs across adjacent M64 tickets, not
        // across the two warpgroups sharing one activation tile in a CTA.
        unsigned rowTicket=ticket/cols, stripeIndex=ticket%cols;
        if (rowTicket < (tickets & ~1u))
        {
            const unsigned local=ticket%(2*cols);
            rowTicket=(rowTicket & ~1u) + ((local/teams)&1u);
            stripeIndex=local/(2*teams)*teams + warpgroup;
        }
        const auto word=a.groups.directory[rowTicket];
        const auto expert=word&directory::kExpertMask, first=word>>directory::kExpertBits;
        if (expert>=E) __trap();
        const auto count=static_cast<unsigned>(a.groups.counts[expert]);
        const int offset=a.groups.offsets[expert];
        if (first>=count || offset<0 || offset>a.groups.slots-static_cast<int>(count)) __trap();
        const auto &m0=GateUp?a.gateUp.gate[expert]:a.down.down[expert];
        const auto &m1=GateUp?a.gateUp.up[expert]:m0;
        const auto valid=[](const DeviceNativeQuantisedMatrixDesc &m) {
            return m.codebook_id==kNativeQuantisedMXFP4Codebook &&
                m.reserved_tail == 0 &&
                m.payload && m.scales && m.n==n && m.k==k &&
                m.blocks_per_row==k/32 && !(reinterpret_cast<std::uintptr_t>(m.payload)&15u) &&
                !(reinterpret_cast<std::uintptr_t>(m.scales)&15u);
        };
        if (!valid(m0) || !valid(m1)) __trap();
        const grouped_fp8::Panel panel{
            {m0.payload,static_cast<const std::uint8_t *>(m0.scales)},
            {m1.payload,static_cast<const std::uint8_t *>(m1.scales)},
            offset+static_cast<int>(first),static_cast<int>(min(count-first,64u)),
            static_cast<int>(stripeIndex)*stripe,n,k,
            w.middle,a.down.weights,a.down.output,a.gateUp.operandLimit};
        grouped_fp8::project<GateUp>(bank,panel,codes,scales,originalSlots,liveSlots,[](float g,float u,float limit) {
            return device_swiglu_contract::swigluValue(g,u,limit);
        });
    }
}

/** @brief Grid joins retire the prefix scratch, Gate input and in-place middle in order. */
template<bool SharedFP8>
__device__ __forceinline__ void executeGroupedFP8Post(
    const NativePrefillPostArguments &args, unsigned resident,
    std::uint16_t *rounded, const GroupedFP8Views &ws,
    const shared_fp8::Wave *sharedFP8, NativePostAttentionScratch<1024,16> &scratch,
    unsigned char *storage)
{
    const auto rows=static_cast<unsigned>(args.rows.activeRows());
    const auto &a=args.compute;
    const auto &g=a.routed.packed;
    const auto &shared=a.shared;
    const auto *owner=&a.ownership;
    if (!rows || !rounded || ws.activation != reinterpret_cast<std::uint16_t *>(g.down.output) || !g.down.output || !g.down.weights || !ws.middle ||
        a.prefix.arithmetic != kCountedPostInlineArithmetic ||
        gridDim.x != nativePrefillPostBlocks<true>(args,rows,resident)) __trap();
    if (a.prefix.producer!=AttentionHCProducer::Reduced || a.dsparkTape.bank || a.scatter.canonical ||
        owner->ownership!=expert::ResidentWholeExpertOwnership::LocalIntermediateShard ||
        owner->experts!=E || owner->topK!=Top) __trap();
    if (a.scatter.width!=H || g.down.columns!=H || g.gateUp.columns!=F || g.gateUp.reduction!=H || g.down.reduction!=F)
        __trap();
    if (a.prefix.ffnMix.count!=1 || a.prefix.ffnMix.projections[0].kind!=wave::ResidentProjectionEncoding::F32)
        __trap();
    if constexpr (!SharedFP8)
    if (shared.gateUp.count!=2 || shared.down.count!=1 || !shared.gateUp.fixedKDouble || !shared.down.fixedKDouble ||
        shared.gateUp.projections[0].kind!=wave::ResidentProjectionEncoding::BF16 ||
        shared.gateUp.projections[1].kind!=wave::ResidentProjectionEncoding::BF16 ||
        shared.down.projections[0].kind!=wave::ResidentProjectionEncoding::BF16)
        __trap();
    auto &bank=reinterpret_cast<grouped_fp8::Scratch *>(storage)[0];
    const auto grid=cooperative_groups::this_grid();
    fp8_prefix::publish(a.prefix,rows,scratch.prefix,grid,
            reinterpret_cast<inline_dense::Scratch *>(storage),rounded);
    if constexpr (SharedFP8)
    {
        static_assert(sizeof(shared_fp8::TileScratch) <= kGroupedFP8DynamicBytes);
        // The shared Down join retires the FP8 activation loan before routed staging.
        shared_fp8::publish(*sharedFP8, rows,
            *reinterpret_cast<shared_fp8::TileScratch *>(storage), grid);
    }
    expert::owner_body::resetResidentOwnerCountsLanes(*owner,rows);
    grid.sync();
    expert::owner_body::countResidentOwnerRoutesLanes<true>(*owner,rows);
    grid.sync();
    const int slots=static_cast<int>(rows*Top);
    for (auto e=blockIdx.x;e<E;e+=gridDim.x)
    {
        if (!threadIdx.x && owner->counts[e]) expert::owner_body::publishResidentOwnerDescriptors(*owner,e);
        expert::scatterStableExpertRows<kGroupedFP8Threads,false,4>(owner->runtime,owner->originalToGrouped,
            slots,slots,static_cast<int>(e),scratch.grouping,[](int,int){__trap();});
        __syncthreads();
    }
    if (!blockIdx.x) buildHeavyFirstExpertDirectory<64>(g.groups,g.live,scratch.experts.scan);
    grid.sync();
    const unsigned grouped=owner->offsets[E-1]+owner->counts[E-1];
    if (grouped!=static_cast<unsigned>(slots)) __trap(); // complete local F shard
    // One dense K128 group occupies 132 bytes. The first use aliases
    // the larger compact Down output; the second packs BF16 in place.
    static_assert(132 <= 128 * sizeof(std::uint16_t));
    auto *codes = reinterpret_cast<unsigned char *>(g.down.output);
    auto *gateScales = reinterpret_cast<float *>(codes + rows * H);
    grouped_fp8::pack(nullptr, codes, gateScales, rows, H, a.prefix.ffnRead.output);
    grid.sync();
    const auto tickets=*g.live.extent;
    publishRouted<true>(g,ws,bank,tickets,codes,gateScales,owner->slots,grouped);
    grid.sync();
    auto *downCodes = reinterpret_cast<unsigned char *>(ws.middle);
    grouped_fp8::pack(ws.middle, downCodes, nullptr, grouped, F);
    grid.sync();
    publishRouted<false>(g,ws,bank,tickets,downCodes,nullptr,nullptr,grouped);
    grid.sync();
    if constexpr (!SharedFP8)
        publishDenseSharedPrefill<tiles::ResidentBK64TileDomain::Q8Only,true>(shared,rows,scratch.shared,grid);
    commitCompactPrefillFFN(a.commit,a.scatter.originalToGrouped,a.scatter.compactOutput,rows,grid);
}

__global__ __launch_bounds__(kGroupedFP8Threads) void groupedFP8Post(
    const __grid_constant__ NativePrefillPostArguments args, unsigned resident,
    std::uint16_t *rounded, const __grid_constant__ GroupedFP8Views ws)
{
    __shared__ NativePostAttentionScratch<1024,16> scratch;
    extern __shared__ __align__(1024) unsigned char storage[];
    executeGroupedFP8Post<false>(args, resident, rounded, ws, nullptr, scratch, storage);
}

__global__ __launch_bounds__(kGroupedFP8Threads) void groupedFP8SharedFP8Post(
    const __grid_constant__ NativePrefillPostArguments args, unsigned resident,
    std::uint16_t *rounded, const __grid_constant__ GroupedFP8Views ws,
    const __grid_constant__ shared_fp8::Wave sharedFP8)
{
    __shared__ NativePostAttentionScratch<1024,16> scratch;
    extern __shared__ __align__(1024) unsigned char storage[];
    executeGroupedFP8Post<true>(args, resident, rounded, ws, &sharedFP8, scratch, storage);
}
}
const void *groupedFP8SharedFP8PostEntry() { return reinterpret_cast<const void *>(groupedFP8SharedFP8Post); }
const void *groupedFP8PostEntry() { return reinterpret_cast<const void *>(groupedFP8Post); }
}
#endif
