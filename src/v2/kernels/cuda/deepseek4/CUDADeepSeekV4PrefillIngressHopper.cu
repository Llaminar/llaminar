/**
 * @file CUDADeepSeekV4PrefillIngressHopper.cu
 * @brief One counted pre-attention program, split BF16 projections on Hopper.
 *
 * The original FP32 publications delimit three input lifetimes. A single
 * PMA-retained split bank and one CTA-local ring overlay those lifetimes.
 * Between projections, original head, HC and compact-state arithmetic remains
 * inside the same participant-local cooperative graph work node.
 */
#include "CUDADeepSeekV4PrefillIngressDevice.cuh"
#include "CUDADeepSeekV4PrefillIngressHopper.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/tensor.hpp>
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4::cuda::ingress
{
namespace
{
using namespace cute;
constexpr auto M = kIngressTileRows, K = kIngressTileK, Terms = kIngressTerms;
constexpr auto Threads = cuda_detail::kThreads, AWords = M*K;
using Element = bfloat16_t;
using Atom = SM90::GMMA::Layout_K_SW128_Atom<Element>;
using ALayout = decltype(tile_to_shape(Atom{}, Shape<Int<M>,Int<K>>{}));
using Major = SM90::GMMA::Major;
template<unsigned Width> struct WarpGroup;
template<> struct WarpGroup<8> { using Op = SM90::GMMA::MMA_64x8x16_F32BF16BF16_SS<Major::K,Major::K>; };
template<> struct WarpGroup<16> { using Op = SM90::GMMA::MMA_64x16x16_F32BF16BF16_SS<Major::K,Major::K>; };
template<> struct WarpGroup<32> { using Op = SM90::GMMA::MMA_64x32x16_F32BF16BF16_SS<Major::K,Major::K>; };
template<> struct WarpGroup<128> { using Op = SM90::GMMA::MMA_64x128x16_F32BF16BF16_SS<Major::K,Major::K>; };
static_assert(Threads == 256 && M == 64 && K == 64 && Terms == 3);

__device__ __forceinline__ std::uint32_t pairRNE(float lo, float hi)
{
    std::uint32_t word;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(word) : "f"(hi),"f"(lo));
    return word;
}

__device__ __forceinline__ void splitPair(float lo, float hi, std::uint32_t (&out)[Terms])
{
    out[0] = pairRNE(lo,hi);
    const auto r0 = qat::subRn(lo,__uint_as_float(out[0]<<16));
    const auto r1 = qat::subRn(hi,__uint_as_float(out[0]&0xffff0000u));
    out[1] = pairRNE(r0,r1);
    out[2] = pairRNE(qat::subRn(r0,__uint_as_float(out[1]<<16)),
                    qat::subRn(r1,__uint_as_float(out[1]&0xffff0000u)));
}

/** @brief Split each consumed row once and zero newly owned tail bytes, never unused capacity. */
__device__ __forceinline__ void producePlanes(const float *input, std::uint16_t *planes, unsigned rows,
    unsigned livePadded, unsigned cap, unsigned reduction)
{
    const unsigned rowWidth = ingressPad(reduction,K);
    const auto planeSize = std::size_t(cap)*rowWidth;
    for (auto i=(std::size_t(blockIdx.x)*Threads+threadIdx.x)*4u, end=std::size_t(livePadded)*rowWidth;
         i<end; i+=std::size_t(gridDim.x)*Threads*4u)
    {
        const unsigned k = i%rowWidth, r = i/rowWidth;
        uint2 terms[Terms]{};
        if (r<rows && k<reduction)
        {
            const auto *src=input+std::size_t(r)*reduction+k;
            const auto v=(reduction%4u==0u && reinterpret_cast<std::uintptr_t>(input)%16u==0u)
                ? *reinterpret_cast<const float4 *>(src) : make_float4(src[0], k+1u<reduction ? src[1] : 0.f,
                    k+2u<reduction ? src[2] : 0.f, k+3u<reduction ? src[3] : 0.f);
            std::uint32_t lo[Terms], hi[Terms];
            splitPair(v.x,v.y,lo); splitPair(v.z,v.w,hi);
#pragma unroll
            for (unsigned t=0;t<Terms;++t) terms[t]=make_uint2(lo[t],hi[t]);
        }
#pragma unroll
        for (unsigned t=0;t<Terms;++t) *reinterpret_cast<uint2 *>(planes+t*planeSize+i)=terms[t];
    }
}

__device__ __forceinline__ unsigned sharedAddress(const void *p) { return static_cast<unsigned>(__cvta_generic_to_shared(p)); }

__device__ __forceinline__ void waitStage(std::uint64_t *ready, unsigned parity)
{
    unsigned done;
    do {
        asm volatile("{ .reg .pred p;\n"
                     "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2;\n"
                     "selp.u32 %0, 1, 0, p; }"
            : "=r"(done) : "r"(sharedAddress(ready)),"r"(parity) : "memory");
    } while (!done);
}

template<unsigned N, unsigned BTerms>
struct Ring
{
    static constexpr unsigned Slots = N==64 ? 4u : 2u, BWords = N*K;
    static constexpr unsigned SlotWords = Terms*AWords+BTerms*BWords;
    static_assert(Slots * SlotWords * sizeof(Element) <= kHopperIngressDynamicShared);
    using BLayout = decltype(tile_to_shape(Atom{}, Shape<Int<N>,Int<K>>{}));

    /** @brief Issue one arriving slot. If a tight BF16 row is not encodable, stage the identical B words. */
    __device__ __forceinline__ static void issue(const CUtensorMap &a, const CUtensorMap &b,
        const std::uint16_t *tight, Element *slot, std::uint64_t *ready, unsigned cap, unsigned columns,
        unsigned reduction, unsigned row, unsigned col, unsigned k)
    {
        if (threadIdx.x==0)
        {
            const unsigned bytes=(Terms*AWords+(tight?0u:BTerms*BWords))*sizeof(Element);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                :: "r"(sharedAddress(ready)),"r"(bytes) : "memory");
#pragma unroll
            for (unsigned t=0;t<Terms;++t)
                SM90_TMA_LOAD_2D::copy(&a,ready,0,slot+t*AWords,int(k),int(t*cap+row));
            if constexpr (BTerms==1)
            {
                if (!tight) SM90_TMA_LOAD_2D::copy(&b,ready,0,slot+Terms*AWords,int(k),int(col));
            }
            else
            {
#pragma unroll
                for (unsigned t=0;t<BTerms;++t)
                    SM90_TMA_LOAD_2D::copy(&b,ready,0,slot+Terms*AWords+t*BWords,int(k),int(t*ingressPad(columns,N)+col));
            }
        }
        if constexpr (BTerms==1)
        {
            if (tight)
            {
                auto dst = make_tensor(make_smem_ptr(slot+Terms*AWords),BLayout{});
#pragma unroll 1
                for (unsigned i=threadIdx.x;i<BWords;i+=Threads)
                {
                    const unsigned c=col+i/K, kk=k+i%K;
                    *reinterpret_cast<std::uint16_t *>(&dst(i/K,i%K)) = c<columns && kk<reduction
                        ? tight[std::size_t(c)*reduction+kk] : 0u;
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncthreads();
            }
        }
    }

    template<unsigned Flush, class WarpMma, class WarpSlice, std::size_t Out>
    __device__ __forceinline__ static void flush(WarpMma mma, WarpSlice thr, Element *base, unsigned wg,
        unsigned aTerm, unsigned bTerm, unsigned step, double (&carry)[Out])
    {
        auto a=make_tensor(make_smem_ptr(base+aTerm*AWords),ALayout{});
        auto b=make_tensor(make_smem_ptr(base+Terms*AWords+bTerm*BWords),BLayout{});
        auto aa=local_tile(a,Shape<Int<M>,Int<Flush>>{},make_coord(_0{},step));
        auto bb=local_tile(b,Shape<Int<N/2>,Int<Flush>>{},make_coord(wg,step));
        auto fa=thr.make_fragment_A(thr.partition_A(aa));
        auto fb=thr.make_fragment_B(thr.partition_B(bb));
        auto c=partition_fragment_C(mma,Shape<Int<M>,Int<N/2>>{});
        clear(c); warpgroup_fence_operand(c); warpgroup_arrive();
        gemm(mma,fa,fb,c);
        warpgroup_commit_batch(); warpgroup_wait<0>(); warpgroup_fence_operand(c);
#pragma unroll
        for (unsigned e=0;e<Out;++e) carry[e]=__dadd_rn(carry[e],double(c(e)));
    }

    /** @brief One CTA visits only its live matrix tiles. A waits before any reuse of B or a shared barrier. */
    __device__ __forceinline__ static void project(const CUtensorMap &a, const CUtensorMap &b,
        const std::uint16_t *tight, float *output, unsigned rows, unsigned cap, unsigned columns,
        unsigned reduction, Element *storage, std::uint64_t *ready)
    {
        const unsigned wg=threadIdx.x/128u, lane=threadIdx.x%128u;
        const auto mma=make_tiled_mma(typename WarpGroup<N/2>::Op{});
        const auto thr=mma.get_slice(lane);
        const auto loc=thr.partition_C(make_identity_tensor(Shape<Int<M>,Int<N/2>>{}));
        const unsigned nc=ingressUnits(columns,N), mr=ingressUnits(rows,M), reduce=ingressUnits(reduction,K);
        if (threadIdx.x==0)
        {
#pragma unroll
            for (unsigned i=0;i<Slots;++i)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sharedAddress(ready+i)) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
        for (std::uint64_t tile=blockIdx.x, round=0; tile<std::uint64_t(nc)*mr; tile+=gridDim.x,++round)
        {
            const unsigned row=unsigned(tile/nc)*M, col=unsigned(tile%nc)*N;
            double carry[decltype(size(loc))::value]{};
#pragma unroll 1
            for (unsigned i=0;i<Slots && i<reduce;++i)
                issue(a,b,tight,storage+i*SlotWords,ready+i,cap,columns,reduction,row,col,i*K);
            for (unsigned i=0;i<reduce;++i)
            {
                const unsigned slot=i%Slots;
                const unsigned parity=i/Slots+unsigned(round)*((reduce+Slots-1-slot)/Slots);
                waitStage(ready+slot,parity&1u);
                auto *base=storage+slot*SlotWords;
                // K64 ascending; for each original B term, high A at K32
                // then middle and low A at K64. Tile shape cannot change it.
#pragma unroll 1
                for (unsigned t=0;t<BTerms;++t)
                {
#pragma unroll 1
                    for (unsigned half=0;half<2;++half) flush<32>(mma,thr,base,wg,0,t,half,carry);
#pragma unroll 1
                    for (unsigned term=1;term<Terms;++term) flush<64>(mma,thr,base,wg,term,t,0,carry);
                }
                __syncthreads();
                if (i+Slots<reduce)
                    issue(a,b,tight,base,ready+slot,cap,columns,reduction,row,col,(i+Slots)*K);
            }
#pragma unroll
            for (unsigned e=0;e<decltype(size(loc))::value;++e)
            {
                const unsigned r=row+get<0>(loc(e)), n=col+wg*(N/2)+get<1>(loc(e));
                if (r<rows && n<columns) output[std::size_t(r)*columns+n]=__double2float_rn(carry[e]);
            }
        }
        __syncthreads();
        if (threadIdx.x==0)
        {
#pragma unroll
            for (unsigned i=0;i<Slots;++i)
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(sharedAddress(ready+i)) : "memory");
        }
    }
};

/** @brief One shared set of activation planes per actual projection wave. */
template<unsigned Slots>
__device__ __forceinline__ void projectWave(const wave::ResidentProjectionWave<Slots> &w,
    const CUtensorMap &a, const HopperIngressMaps::Weight (&b)[Slots], unsigned rows, unsigned cap,
    Element *storage, std::uint64_t *ready)
{
#pragma unroll 1
    for (unsigned i=0;i<w.count;++i)
    {
        const auto &p=w.projections[i];
        const auto *tight=b[i].mapped ? nullptr : static_cast<const std::uint16_t *>(p.floating);
        const auto width=hopperIngressWidth(rows,p.columns);
        const auto &map=width==hopperIngressWidth(1u,p.columns) ? b[i].narrow : b[i].wide;
        switch (width)
        {
        case 16: Ring<16,1>::project(a,map,tight,p.output,rows,cap,p.columns,w.reduction,storage,ready); break;
        case 32: Ring<32,1>::project(a,map,tight,p.output,rows,cap,p.columns,w.reduction,storage,ready); break;
        case 64: Ring<64,1>::project(a,map,tight,p.output,rows,cap,p.columns,w.reduction,storage,ready); break;
        case 256: Ring<256,1>::project(a,map,tight,p.output,rows,cap,p.columns,w.reduction,storage,ready); break;
        default: cuda_detail::invalidDeviceState();
        }
    }
}

__device__ __forceinline__ void joinSplit(cooperative_groups::grid_group grid)
{
    // Order each participating producer's generic stores against subsequent
    // TMA reads on an independently scheduled CTA, not just against its peers.
    asm volatile("fence.proxy.async.global;" ::: "memory");
    grid.sync();
}

__global__ __launch_bounds__(Threads,1) void countedAttentionIngressHopperKernel(
    const __grid_constant__ PrefillIngressArgs a, unsigned resident, const __grid_constant__ HopperIngressMaps maps)
{
    const unsigned rows=a.rows.activeRows(), cap=ingressPad(a.rows.physicalRows(),M), live=ingressPad(rows,M);
    if (!rows || gridDim.x!=prefillIngressGrid(a,rows,resident)) cuda_detail::invalidDeviceState();
    extern __shared__ __align__(1024) unsigned char storage[];
    __shared__ std::uint64_t ready[4];
    auto *ring=reinterpret_cast<Element *>(storage);
    const auto grid=cooperative_groups::this_grid();
    publishPriorFFN(a,rows,grid);
    const auto &mix=a.mix.projections[0];
    const auto mixerN=ingressPad(mix.columns,kIngressMixTileN);
    producePlanes(a.mix.input,maps.activation,rows,live,cap,a.mix.reduction);
    producePlanes(static_cast<const float *>(mix.floating),maps.mixerWeights,mix.columns,mixerN,mixerN,a.mix.reduction);
    joinSplit(grid);
    Ring<kIngressMixTileN,Terms>::project(maps.a[0],maps.mixer,nullptr,mix.output,rows,cap,
        mix.columns,a.mix.reduction,ring,ready);
    grid.sync();

    hc_warp::publishRows(a.read,rows,*reinterpret_cast<hc_warp::Scratch *>(storage));
    grid.sync();
    producePlanes(a.normalized.input,maps.activation,rows,live,cap,a.normalized.reduction);
    joinSplit(grid);
    projectWave(a.normalized,maps.a[1],maps.normalized,rows,cap,ring,ready);
    grid.sync();

    auto &head=*reinterpret_cast<cuda_detail::HeadNormRopeTileScratch *>(storage);
    finishIngressBottleneckAndRaw(a,rows,head);
    grid.sync();
    producePlanes(a.query.input,maps.activation,rows,live,cap,a.query.reduction);
    joinSplit(grid);
    projectWave(a.query,maps.a[2],maps.query,rows,cap,ring,ready);
    grid.sync();
    finishIngressQueryHeads(a,rows,head);
    auto *compact=reinterpret_cast<cuda_detail::CompressorIntervalScratch *>(storage);
    commitPrefillCompactState<true>(a.compressedAttention,rows,grid,compact);
    commitPrefillCompactState<true>(a.compressedIndexer,rows,grid,compact);
}

void require(bool valid, const char *reason)
{
    if (!valid) throw std::invalid_argument(reason);
}
void check(cudaError_t status, const char *op)
{
    if (status!=cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(status));
}
} // namespace

HopperIngressMaps bindHopperIngressMaps(const PrefillIngressArgs &a, std::span<std::uint16_t> bank)
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 split ingress cannot encode TMA descriptors during capture");
    const auto &mix=a.mix.projections[0];
    const auto layout=prefillIngressSplitLayout(a.rows.physicalRows(),a.mix.reduction,a.normalized.reduction,
        a.query.reduction,mix.columns);
    require(a.split && a.rows.countOwner() && a.mix.count==1 && mix.kind==wave::ResidentProjectionEncoding::F32 &&
        mix.floating && bank.data() && bank.size_bytes()>=layout.bytes() &&
        reinterpret_cast<std::uintptr_t>(bank.data())%kIngressSplitAlignment==0u,
        "DeepSeek-V4 split ingress requires the original FP32 HC mixer and the admitted split bank");
    HopperIngressMaps maps{};
    maps.activation=bank.data();
    maps.mixerWeights=bank.data()+layout.activationWords;
    void *entry=nullptr;
    cudaDriverEntryPointQueryResult found{};
    check(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&entry,12000,cudaEnableDefault,&found),
        "DeepSeek-V4 split ingress tensor map driver lookup");
    require(entry && found==cudaDriverEntryPointSuccess,"DeepSeek-V4 split ingress requires the TMA descriptor encoder");
    const auto encode=reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(entry);
    const auto set=[&](CUtensorMap &target,const void *base,unsigned width,std::uint64_t height,unsigned boxHeight)
    {
        require(base && reinterpret_cast<std::uintptr_t>(base)%16u==0u && width && width%8u==0u && height &&
            height<=std::numeric_limits<std::int32_t>::max(), "DeepSeek-V4 split ingress has a foreign TMA operand");
        const cuuint64_t dims[]{width,height}, strides[]{width*sizeof(std::uint16_t)};
        const cuuint32_t box[]{K,boxHeight}, elements[]{1,1};
        const auto status=encode(&target,CU_TENSOR_MAP_DATA_TYPE_UINT16,2,const_cast<void *>(base),dims,strides,box,elements,
            CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (status!=CUDA_SUCCESS) throw std::invalid_argument("DeepSeek-V4 split ingress has no TMA descriptor: "+std::to_string(status));
    };
    const auto cap=ingressPad(a.rows.physicalRows(),M);
    for (unsigned i=0;i<3u;++i)
    {
        const auto k=i==0 ? a.mix.reduction : i==1 ? a.normalized.reduction : a.query.reduction;
        set(maps.a[i],maps.activation,ingressPad(k,K),std::uint64_t(Terms)*cap,M);
    }
    set(maps.mixer,maps.mixerWeights,ingressPad(a.mix.reduction,K),
        std::uint64_t(Terms)*ingressPad(mix.columns,kIngressMixTileN),kIngressMixTileN);
    const auto waveMaps=[&](auto &dst,const auto &w)
    {
        for (unsigned i=0;i<w.count;++i)
        {
            const auto &p=w.projections[i];
            require(p.kind==wave::ResidentProjectionEncoding::BF16 && p.floating && p.output && p.columns,
                "DeepSeek-V4 split ingress requires immutable BF16 Q, KV and compressor roles");
            auto &m=dst[i];
            m.mapped=w.reduction%8u==0u && reinterpret_cast<std::uintptr_t>(p.floating)%16u==0u;
            if (m.mapped)
            {
                set(m.narrow,p.floating,w.reduction,p.columns,hopperIngressWidth(1u,p.columns));
                set(m.wide,p.floating,w.reduction,p.columns,hopperIngressWidth(513u,p.columns));
            }
        }
    };
    waveMaps(maps.normalized,a.normalized); waveMaps(maps.query,a.query);
    return maps;
}

const void *hopperIngressEntry()
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 split ingress needs cold native admission");
    const auto *entry=reinterpret_cast<const void *>(countedAttentionIngressHopperKernel);
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes,entry),"DeepSeek-V4 split ingress compiled resources");
    if (attributes.maxDynamicSharedSizeBytes<int(kHopperIngressDynamicShared))
        check(cudaFuncSetAttribute(entry,cudaFuncAttributeMaxDynamicSharedMemorySize,kHopperIngressDynamicShared),
            "DeepSeek-V4 split ingress dynamic shared opt-in");
    return entry;
}
} // namespace llaminar2::deepseek4::cuda::ingress
