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
#include "CUDADeepSeekV4GroupedBF16PostSizing.cuh"
#include "CUDADeepSeekV4GroupedBF16Tile.cuh"
#include "CUDADeepSeekV4GroupedBF16Phases.cuh"
#include "CUDADeepSeekV4GroupedBF16Fold.cuh"
#include "CUDADeepSeekV4SharedFP8Wave.cuh"
#include "kernels/cuda/moe/CUDAResidentOwnerGroupingBody.cuh"


namespace llaminar2::deepseek4::cuda::post_attention
{
namespace grouped_bf16=::llaminar2::grouped_bf16;
using Scratch=grouped_bf16_phases::Scratch;
inline constexpr unsigned pairRows=2*grouped_bf16::kRows;
inline constexpr unsigned H=4096,F=1024,Top=6,E=256;

/** @brief Stable expert/positive M128 pair directory, same footprint as D's narrower directory. */
__device__ __forceinline__ void buildPaired(const NativeGroupedPostExperts &a,
    device_integer_scan::Scratch<grouped_bf16::kThreads> &scan)
{
    static_assert(E<=grouped_bf16::kThreads);
    const unsigned e=threadIdx.x;
    const int count=e<E?a.groups.counts[e]:0;
    if (count<0 || count>a.groups.slots) __trap();
    const int pairs=(count+pairRows-1u)/pairRows;
    const auto offset=device_integer_scan::exclusive(pairs,scan);
    if (offset.total<0 || static_cast<unsigned>(offset.total)>a.live.capacity) __trap();
    for (int i=0;i<pairs;++i) a.live.tiles[offset.exclusive+i]=e|((i*pairRows)<<directory::kExpertBits);
    if (!e) *a.live.extent=offset.total;
}

template<bool GateUp>
__device__ __forceinline__ void publishRouted
    (const NativeGroupedPostExperts &a,const GroupedBF16PostViews &w,grouped_bf16::Bank &bank,unsigned pairs,
        const std::uint16_t *rounded,const int *originalSlots,unsigned liveSlots)
{
    constexpr int n=GateUp?F:H,k=GateUp?H:F,stripe=GateUp?grouped_bf16::kCols/2:grouped_bf16::kCols,cols=n/stripe;
    for (unsigned ticket=blockIdx.x;ticket<pairs*cols;ticket+=gridDim.x)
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
            offset+static_cast<int>(first),static_cast<int>(min(count-first,pairRows)),
            static_cast<int>(ticket%cols)*stripe,n,k,
            GateUp?rounded:w.middle,w.middle,{}, {},a.gateUp.operandLimit};
        if constexpr (GateUp)
        {
            panel.originalSlots=originalSlots;
            panel.liveSlots=liveSlots;
        }
        else
        {
            panel.weights=a.down.weights;
            panel.output=a.down.output;
        }
        grouped_bf16::project<GateUp>(bank,panel,[](float g,float u,float limit) {
            return device_swiglu_contract::swigluValue(g,u,limit);
        });
    }
}

template<bool SharedFP8>
__device__ __forceinline__ void executeGroupedBF16Post(
    const NativePrefillPostArguments &args, unsigned resident,
    std::uint16_t *rounded, const GroupedBF16PostViews &ws,
    const shared_fp8::Wave *sharedFP8,
    Scratch &scratch, unsigned char *storage)
{
    const auto rows=static_cast<unsigned>(args.rows.activeRows());
    const auto &a=args.compute;
    const auto &g=a.routed.packed;
    const auto &shared=a.shared;
    const auto *owner=&a.ownership;
    if (!rows || !rounded || !ws.activation || !ws.middle ||
        a.prefix.arithmetic != kCountedPostInlineArithmetic ||
        gridDim.x != groupedBF16PostBlocks(args,rows,resident)) __trap();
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
    auto &bank=*reinterpret_cast<grouped_bf16::Bank *>(storage);
    const auto grid=cooperative_groups::this_grid();
    static_assert(4 * sizeof(scored256::Stage) <= kGroupedBF16PostDynamicBytes);
    grouped_bf16_phases::prefix<SharedFP8>(a.prefix, rows, scratch, grid, rounded,
        reinterpret_cast<scored256::Stage *>(storage));
    if constexpr (SharedFP8)
    {
        // Three resident warpgroups and the whole dynamic bank: two MMA panels share each activation block.
        static_assert(sizeof(shared_fp8::WideTileScratch) <= kGroupedBF16PostDynamicBytes &&
            kGroupedBF16PostThreads >= 128u * shared_fp8::WideTileScratch::kPanels);
        // The final shared Down grid join retires the codes/scales loan and
        // phase scratch before the routed phase can overwrite either bank.
        shared_fp8::publish(*sharedFP8, rows,
            *reinterpret_cast<shared_fp8::WideTileScratch *>(storage), grid);
    }
    expert::owner_body::resetResidentOwnerCountsLanes(*owner,rows);
    grid.sync();
    expert::owner_body::countResidentOwnerRoutesLanes<true>(*owner,rows);
    grid.sync();
    const int slots=static_cast<int>(rows*Top);
    for (auto e=blockIdx.x;e<E;e+=gridDim.x)
    {
        if (!threadIdx.x && owner->counts[e]) expert::owner_body::publishResidentOwnerDescriptors(*owner,e);
        expert::scatterStableExpertRows<grouped_bf16::kThreads,false>(owner->runtime,owner->originalToGrouped,
            slots,slots,static_cast<int>(e),scratch.grouping,[](int,int){__trap();});
        __syncthreads();
    }
    if (!blockIdx.x) buildPaired(g,scratch.grouping);
    grid.sync();
    const unsigned grouped=owner->offsets[E-1]+owner->counts[E-1];
    if (grouped!=static_cast<unsigned>(slots)) __trap(); // complete local F shard
    const auto pairs=*g.live.extent;
    // GateUp borrows the once-rounded router rows. It writes only the
    // disjoint middle; the join retires every A load before compact Down
    // may overwrite the rounded plane at the Gate allocation's base.
    publishRouted<true>(g,ws,bank,pairs,rounded,owner->slots,grouped);
    grid.sync();
    publishRouted<false>(g,ws,bank,pairs,nullptr,nullptr,grouped);
    grid.sync();
    if constexpr (!SharedFP8)
        publishDenseSharedPrefill<tiles::ResidentBK64TileDomain::AllCodebooks, true, ::llaminar2::cuda::PrefixWarpPhase<256, 4>>(shared, rows, scratch.shared, grid);
    if (a.commit.topK!=Top || a.commit.trunk.hidden!=H) __trap();
    commitGrouped(a.commit,a.scatter.originalToGrouped,a.scatter.compactOutput,rows,grid);
}
static __global__ __launch_bounds__(grouped_bf16::kThreads) void groupedBF16Post(
    const __grid_constant__ NativePrefillPostArguments args, unsigned resident,
    std::uint16_t *rounded, const __grid_constant__ GroupedBF16PostViews ws)
{
    __shared__ Scratch scratch;
    extern __shared__ __align__(1024) unsigned char storage[];
    executeGroupedBF16Post<false>(args, resident, rounded, ws, nullptr, scratch, storage);
}

static __global__ __launch_bounds__(grouped_bf16::kThreads) void groupedBF16SharedFP8Post(
    const __grid_constant__ NativePrefillPostArguments args, unsigned resident,
    std::uint16_t *rounded, const __grid_constant__ GroupedBF16PostViews ws,
    const __grid_constant__ shared_fp8::Wave fp8)
{
    __shared__ Scratch scratch;
    extern __shared__ __align__(1024) unsigned char storage[];
    executeGroupedBF16Post<true>(args, resident, rounded, ws, &fp8, scratch, storage);
}

const void *groupedBF16SharedFP8PostEntry()
{
    return reinterpret_cast<const void *>(groupedBF16SharedFP8Post);
}

static_assert(grouped_bf16::kThreads == kGroupedBF16PostThreads);

const void *groupedBF16PostEntry()
{
    return reinterpret_cast<const void *>(groupedBF16Post);
}

#if CUDART_VERSION >= 13000
/** @brief Select the grouped work grid without changing the original selectors. */
static __global__ void selectGroupedBF16Post(cudaGraphDeviceNode_t handle,
    const __grid_constant__ NativePrefillPostArguments args, unsigned resident)
{
    const auto rows = static_cast<unsigned>(args.rows.activeRows());
    const auto blocks = groupedBF16PostBlocks(args, rows, resident);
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
