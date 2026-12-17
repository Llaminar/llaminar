/**
 * @file CUDADeepSeekV4PrefillIngressHopperProgram.cuh
 * @brief One counted pre-attention program, BF16 projections with whole-K FP32 on Hopper.
 *
 * The original FP32 publications delimit three input lifetimes. A single
 * PMA-retained split bank and one CTA-local ring overlay those lifetimes.
 * Between projections, original head, HC and compact-state arithmetic remains
 * inside the same participant-local cooperative graph work node.
 */
#pragma once
#include "CUDADeepSeekV4PrefillIngressDevice.cuh"
#include "CUDADeepSeekV4PrefillHCReadWarp.cuh"
#include "CUDADeepSeekV4PrefillIngressHopper.h"
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/tensor.hpp>

namespace llaminar2::deepseek4::cuda::ingress
{
namespace
{
using namespace cute;
constexpr auto M = kIngressTileRows, K = kIngressTileK;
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
static_assert(Threads == 256 && M == 64 && K == 64);

__device__ __forceinline__ std::uint32_t pairRNE(float lo, float hi)
{
    std::uint32_t word;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(word) : "f"(hi),"f"(lo));
    return word;
}

/** @brief Round each consumed row once and zero the last tile's padding. */
template<unsigned FixedReduction = 0>
__device__ __forceinline__ void producePlane(const float *input, std::uint16_t *plane, unsigned rows,
    unsigned livePadded, unsigned runtimeReduction)
{
    const unsigned reduction = FixedReduction ? FixedReduction : runtimeReduction;
    const unsigned rowWidth = ingressPad(reduction,K);
    for (auto i=(std::size_t(blockIdx.x)*Threads+threadIdx.x)*4u, end=std::size_t(livePadded)*rowWidth;
         i<end; i+=std::size_t(gridDim.x)*Threads*4u)
    {
        const unsigned k = i%rowWidth, r = i/rowWidth;
        uint2 payload{};
        if (r<rows && k<reduction)
        {
            const auto *src=input+std::size_t(r)*reduction+k;
            const auto v=(reduction%4u==0u && reinterpret_cast<std::uintptr_t>(input)%16u==0u)
                ? *reinterpret_cast<const float4 *>(src) : make_float4(src[0], k+1u<reduction ? src[1] : 0.f,
                    k+2u<reduction ? src[2] : 0.f, k+3u<reduction ? src[3] : 0.f);
            payload=make_uint2(pairRNE(v.x,v.y),pairRNE(v.z,v.w));
        }
        *reinterpret_cast<uint2 *>(plane+i)=payload;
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

template<unsigned N>
struct Ring
{
    static constexpr unsigned Slots = N==64 ? 4u : kIngressWideRingSlots, BWords = N*K;
    static constexpr unsigned SlotWords = AWords+BWords;
    static constexpr unsigned Bytes = Slots * SlotWords * sizeof(Element);
    static_assert((AWords * sizeof(Element)) % 128u == 0u && (SlotWords * sizeof(Element)) % 128u == 0u,
        "Each TMA operand and every slot stride must preserve the swizzled shared base alignment");
    static_assert(N == kIngressWideTileN ? Bytes == kHopperIngressDynamicShared : Bytes <= kHopperIngressDynamicShared);
    using BLayout = decltype(tile_to_shape(Atom{}, Shape<Int<N>,Int<K>>{}));

    /** @brief Issue one arriving slot. If a tight BF16 row is not encodable, stage the identical B words. */
    __device__ __forceinline__ static void issue(const CUtensorMap &a, const CUtensorMap &b,
        const std::uint16_t *tight, Element *slot, std::uint64_t *ready, unsigned columns,
        unsigned reduction, unsigned row, unsigned col, unsigned k)
    {
        if (threadIdx.x==0)
        {
            const unsigned bytes=(AWords+(tight?0u:BWords))*sizeof(Element);
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                :: "r"(sharedAddress(ready)),"r"(bytes) : "memory");
            SM90_TMA_LOAD_2D::copy(&a,ready,0,slot,int(k),int(row));
            if (!tight) SM90_TMA_LOAD_2D::copy(&b,ready,0,slot+AWords,int(k),int(col));
        }
        if (tight)
        {
            auto dst = make_tensor(make_smem_ptr(slot+AWords),BLayout{});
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

    /** @brief Issue one K64 into the caller-owned FP32 accumulator before releasing the slot. */
    template<class WarpMma, class WarpSlice, class Accumulator>
    __device__ __forceinline__ static void accumulate(WarpMma mma, WarpSlice thr, Element *base, unsigned wg,
        Accumulator &c)
    {
        auto a=make_tensor(make_smem_ptr(base),ALayout{});
        auto b=make_tensor(make_smem_ptr(base+AWords),BLayout{});
        auto bb=local_tile(b,Shape<Int<N/2>,Int<K>>{},make_coord(wg,_0{}));
        auto fa=thr.make_fragment_A(thr.partition_A(a));
        auto fb=thr.make_fragment_B(thr.partition_B(bb));
        warpgroup_fence_operand(c); warpgroup_arrive();
        gemm(mma,fa,fb,c);
        warpgroup_commit_batch(); warpgroup_wait<0>(); warpgroup_fence_operand(c);
    }

    /** @brief One CTA visits only its live matrix tiles. A waits before any reuse of B or a shared barrier. */
    __device__ __forceinline__ static void project(const CUtensorMap &a, const CUtensorMap &b,
        const std::uint16_t *tight, float *output, unsigned rows, unsigned columns,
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
            auto c=partition_fragment_C(mma,Shape<Int<M>,Int<N/2>>{});
            // Keep the FP32 fragment across all ascending K64 stages.
            clear(c);
#pragma unroll 1
            for (unsigned i=0;i<Slots && i<reduce;++i)
                issue(a,b,tight,storage+i*SlotWords,ready+i,columns,reduction,row,col,i*K);
            for (unsigned i=0;i<reduce;++i)
            {
                const unsigned slot=i%Slots;
                const unsigned parity=i/Slots+unsigned(round)*((reduce+Slots-1-slot)/Slots);
                waitStage(ready+slot,parity&1u);
                auto *base=storage+slot*SlotWords;
                accumulate(mma,thr,base,wg,c);
                __syncthreads();
                if (i+Slots<reduce)
                    issue(a,b,tight,base,ready+slot,columns,reduction,row,col,(i+Slots)*K);
            }
#pragma unroll
            for (unsigned e=0;e<decltype(size(loc))::value;++e)
            {
                const unsigned r=row+get<0>(loc(e)), n=col+wg*(N/2)+get<1>(loc(e));
                if (r<rows && n<columns)
                    output[std::size_t(r)*columns+n]=c(e);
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

/** @brief Publish the original fixed-tree floating Q tile in the existing CTA ring. */
template<wave::fp::NativeWeight Format>
__device__ __forceinline__ void projectFloatingQ(const wave::ResidentProjection &p, const float *input,
    unsigned rows, unsigned reduction, Element *storage)
{
    using Scratch = float[wave::kResidentFloatingRows][wave::kResidentProjectionThreads];
    static_assert(sizeof(Scratch) <= kHopperIngressDynamicShared);
    auto &scratch = *reinterpret_cast<Scratch *>(storage);
    const auto columns = ingressUnits(p.columns, wave::kResidentFloatingColumns);
    const auto total = hopperIngressProjectionTasks(p, rows, false);
    for (auto task = std::uint64_t(blockIdx.x); task < total; task += gridDim.x)
    {
        const auto row = unsigned(task / columns) * wave::kResidentFloatingRows;
        const auto col = unsigned(task % columns) * wave::kResidentFloatingColumns;
        wave::publishResidentFloatingTile<Format>(p,
            [&](unsigned r, unsigned k) { return input[std::size_t(r) * reduction + k]; },
            reduction, row, min(rows - row, wave::kResidentFloatingRows), col, scratch);
    }
    // Before the next projection retypes the ring, all warps retire their
    // FP32 tile publications, including an uneven last tile.
    __syncthreads();
}

/** @brief Reuse one activation plane for BF16; general roles read original floats or consume original K32 packets. */
/** @brief Share one immutable N128 weight panel between two M64 row tiles. */
struct PairedQueryRing
{
    static constexpr unsigned N=128, SlotWords=2*AWords+N*K;
    static_assert(2*SlotWords*sizeof(Element)<=kHopperIngressDynamicShared);
    using BLayout=decltype(tile_to_shape(Atom{},Shape<Int<N>,Int<K>>{}));

    __device__ __forceinline__ static void issue(const CUtensorMap &a,const CUtensorMap &b,
        Element *slot,std::uint64_t *ready,unsigned row,unsigned col,unsigned k)
    {
        if (threadIdx.x!=0) return;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
            :: "r"(sharedAddress(ready)),"r"(unsigned(SlotWords*sizeof(Element))) : "memory");
        SM90_TMA_LOAD_2D::copy(&a,ready,0,slot,int(k),int(row));
        SM90_TMA_LOAD_2D::copy(&a,ready,0,slot+AWords,int(k),int(row+M));
        SM90_TMA_LOAD_2D::copy(&b,ready,0,slot+2*AWords,int(k),int(col));
    }

    __device__ __forceinline__ static void project(const CUtensorMap &a,const CUtensorMap &b,
        float *out,unsigned rows,unsigned cols,unsigned reduction,Element *storage,std::uint64_t *ready)
    {
        if (rows%(2*M) || cols%N || reduction%(2*K)) cuda_detail::invalidDeviceState();
        const unsigned wg=threadIdx.x/128u,nc=cols/N,stages=reduction/K;
        const auto mma=make_tiled_mma(typename WarpGroup<N>::Op{});
        const auto thr=mma.get_slice(threadIdx.x%128u);
        const auto loc=thr.partition_C(make_identity_tensor(Shape<Int<M>,Int<N>>{}));
        if (threadIdx.x==0)
        {
#pragma unroll
            for (unsigned i=0;i<2;++i)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sharedAddress(ready+i)) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
        for (unsigned tile=blockIdx.x,round=0;tile<(rows/(2*M))*nc;tile+=gridDim.x,++round)
        {
            const unsigned row=(tile/nc)*2*M,col=(tile%nc)*N;
            auto c=partition_fragment_C(mma,Shape<Int<M>,Int<N>>{});
            clear(c);
            issue(a,b,storage,ready,row,col,0);
            issue(a,b,storage+SlotWords,ready+1,row,col,K);
            for (unsigned i=0;i<stages;++i)
            {
                const unsigned slot=i&1u;
                waitStage(ready+slot,((i/2)+round*(stages/2))&1u);
                auto *base=storage+slot*SlotWords;
                auto A=make_tensor(make_smem_ptr(base+wg*AWords),ALayout{});
                auto B=make_tensor(make_smem_ptr(base+2*AWords),BLayout{});
                auto fa=thr.make_fragment_A(thr.partition_A(A));
                auto fb=thr.make_fragment_B(thr.partition_B(B));
                warpgroup_fence_operand(c); warpgroup_arrive();
                gemm(mma,fa,fb,c);
                warpgroup_commit_batch(); warpgroup_wait<0>(); warpgroup_fence_operand(c);
                __syncthreads();
                if (i+2<stages) issue(a,b,base,ready+slot,row,col,(i+2)*K);
            }
#pragma unroll
            for (unsigned e=0;e<decltype(size(loc))::value;++e)
                out[std::size_t(row+wg*M+get<0>(loc(e)))*cols+col+get<1>(loc(e))]=c(e);
        }
        __syncthreads();
        if (threadIdx.x==0)
#pragma unroll
            for (unsigned i=0;i<2;++i)
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(sharedAddress(ready+i)) : "memory");
    }
};

template<IngressMember Member, bool DirectB = false, unsigned Slots>
__device__ __forceinline__ void projectWave(const wave::ResidentProjectionWave<Slots> &w,
    const CUtensorMap &a, const HopperIngressMaps::Weight *b, unsigned rows,
    Element *storage, std::uint64_t *ready, const wave::ResidentDenseK32Bank &bank,
    cooperative_groups::grid_group grid, const wave::bk::BorrowedResidentBK64IQ &iq,
    const CUtensorMap *paired = nullptr)
{
    if constexpr (Member == IngressMember::HopperGeneral)
        if (w.packs) wave::publishResidentDenseK32(w.input, w.reduction, rows, bank, grid);
#pragma unroll 1
    for (unsigned i=0;i<w.count;++i)
    {
        const auto &p=w.projections[i];
        if constexpr (Member == IngressMember::HopperGeneral)
        {
            if (p.kind == wave::ResidentProjectionEncoding::Packed)
            {
                using Geometry = wave::bk::ResidentBK64Geometry;
                using Scratch = wave::bk::ResidentBK64Scratch;
                static_assert(sizeof(Scratch) <= kHopperIngressDynamicShared);
                auto &scratch = *reinterpret_cast<Scratch *>(storage);
                const auto cols = wave::bk::residentBK64Tiles(p.columns, Geometry::columns);
                // The admitted wave bounds rows × columns to INT_MAX, so
                // this strictly smaller tile domain fits unsigned arithmetic.
                const auto total = wave::bk::residentBK64Tiles(rows, Geometry::rows) * cols;
                for (auto task = blockIdx.x; task < total; task += gridDim.x)
                    wave::bk::publishResidentBK64Tile(p.packed, bank, rows, task / cols, task % cols, scratch, iq);
                continue;
            }
            if (p.kind == wave::ResidentProjectionEncoding::F32)
            {
                projectFloatingQ<wave::fp::NativeWeight::FP32>(p, w.input, rows, w.reduction, storage);
                continue;
            }
            if (p.kind == wave::ResidentProjectionEncoding::F16)
            {
                projectFloatingQ<wave::fp::NativeWeight::FP16>(p, w.input, rows, w.reduction, storage);
                continue;
            }
        }
        if constexpr (Member == IngressMember::HopperBF16 && !DirectB)
            if (paired && b[i].mapped && pairedQueryGeometry(rows,p.columns,w.reduction))
            {
                PairedQueryRing::project(a,paired[i],p.output,rows,p.columns,w.reduction,storage,ready);
                continue;
            }
        const auto *tight=(DirectB || !b[i].mapped) ? static_cast<const std::uint16_t *>(p.floating) : nullptr;
        const auto width=hopperIngressWidth(rows,p.columns);
        // A direct B stripe never reads a B tensor map. Borrow the existing
        // grid-constant A map as the unused reference, not a local fake map.
        const auto &map=DirectB ? a : (width==hopperIngressWidth(1u,p.columns) ? b[i].narrow : b[i].wide);
        switch (width)
        {
        case 16: Ring<16>::project(a,map,tight,p.output,rows,p.columns,w.reduction,storage,ready); break;
        case 32: Ring<32>::project(a,map,tight,p.output,rows,p.columns,w.reduction,storage,ready); break;
        case 64: Ring<64>::project(a,map,tight,p.output,rows,p.columns,w.reduction,storage,ready); break;
        case kIngressWideTileN: Ring<kIngressWideTileN>::project(a,map,tight,p.output,rows,p.columns,w.reduction,storage,ready); break;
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

template<IngressMember Member, class Operands = HopperIngressMaps>
__global__ __launch_bounds__(Threads,1) void countedAttentionIngressHopperKernel(
    const __grid_constant__ PrefillIngressArgs a, unsigned resident, const __grid_constant__ Operands operands)
{
    const auto &maps = [&]() -> const HopperIngressMaps & {
        if constexpr (Member == IngressMember::HopperGeneral) return operands.maps;
        else return operands;
    }();
    const wave::bk::BorrowedResidentBK64IQ noTables{};
    const auto &tables = [&]() -> const wave::bk::BorrowedResidentBK64IQ & {
        if constexpr (Member == IngressMember::HopperGeneral) return operands.iq;
        else return noTables;
    }();
    const unsigned rows=a.rows.activeRows(), live=ingressPad(rows,M);
    if (!rows || gridDim.x!=prefillIngressGrid<Member == IngressMember::HopperGeneral>(a,rows,resident))
        cuda_detail::invalidDeviceState();
    static_assert(sizeof(cuda_detail::HCPrefillReadScratch) <= kHopperIngressDynamicShared &&
                  sizeof(hc_warp::Scratch) <= kHopperIngressDynamicShared &&
                  sizeof(cuda_detail::HeadNormRopeTileScratch) <= kHopperIngressDynamicShared &&
                  sizeof(cuda_detail::CompressorIntervalScratch) <= kHopperIngressDynamicShared);
    extern __shared__ __align__(1024) unsigned char storage[];
    __shared__ std::uint64_t ready[4];
    auto *alignedStorage = [&] {
        if constexpr (Member == IngressMember::HopperGeneral)
        {
            // RDC bound the former 1024-aligned declaration at 0x420. Give
            // the compiler only the alignment that survives device link.
            extern __shared__ __align__(16) unsigned char rdcStorage[];
            auto *const aligned = rdcStorage + hopperIngressSharedPadding(sharedAddress(rdcStorage));
            if (sharedAddress(aligned) % kHopperIngressSharedAlignment) cuda_detail::invalidDeviceState();
            return aligned;
        }
        else return storage;
    }();
    auto *ring=reinterpret_cast<Element *>(alignedStorage);
    const auto grid=cooperative_groups::this_grid();
    // Experiment: publish the rounded mixer operand alongside the exact
    // in-place trunk. The existing pack join orders WGMMA consumption.
    const bool packPrior = Member == IngressMember::HopperBF16 &&
        a.priorFFN.output && a.priorFFN.output == a.mix.input &&
        a.priorFFN.hc == 4 && a.priorFFN.hidden == 4096 && a.mix.reduction == 16384u && live == rows;
    if (packPrior)
    {
        constexpr unsigned Width = 4096, Trunk = 4 * Width;
        for (auto i = blockIdx.x * Threads + threadIdx.x; i < rows * Width; i += gridDim.x * Threads)
        {
            const unsigned row = i / Width, col = i % Width;
            cuda_detail::publishHCColumn(a.priorFFN, row, col, a.priorFFN.block[i], [&](int stream, float y) {
                maps.activation[static_cast<std::size_t>(row) * Trunk + stream * Width + col] =
                    static_cast<std::uint16_t>(pairRNE(y, y));
            });
        }
    }
    else
        publishPriorFFN(a,rows,grid);
    const auto &mix=a.mix.projections[0];
    const auto roundMixer = [&] {
        const auto mixerN=ingressPad(mix.columns,kIngressMixTileN);
        const auto packMixer = [&]<unsigned Reduction> {
            if (!packPrior) producePlane<Reduction>(a.mix.input,maps.activation,rows,live,a.mix.reduction);
            // Unlike the stored BF16 projection weights below, this HC B
            // operand originates in FP32 and is rounded once for this member.
            producePlane<Reduction>(static_cast<const float *>(mix.floating),maps.mixerWeights,
                mix.columns,mixerN,a.mix.reduction);
        };
        if (a.mix.reduction == 16384u) packMixer.template operator()<16384u>();
        else packMixer.template operator()<0u>();
        joinSplit(grid);
        Ring<kIngressMixTileN>::project(maps.a[0],maps.mixer,nullptr,mix.output,rows,
            mix.columns,a.mix.reduction,ring,ready);
    };
    if constexpr (Member == IngressMember::HopperBF16) roundMixer();
    else if (mix.kind == wave::ResidentProjectionEncoding::F32) roundMixer();
    else
    {
        if (mix.kind == wave::ResidentProjectionEncoding::BF16)
        {
            producePlane(a.mix.input,maps.activation,rows,live,a.mix.reduction);
            joinSplit(grid);
        }
        // General HC uses the original weight layout. The BF16 member reads
        // its compact B stripe directly; packed HC owns its exclusive K32 prefix.
        projectWave<Member, true>(a.mix,maps.a[0],nullptr,rows,ring,ready,operands.hcK32,grid,tables);
    }
    grid.sync();

    if constexpr (Member == IngressMember::HopperBF16)
        hc_warp::publishRows<true>(a.read, rows, *reinterpret_cast<hc_warp::Scratch *>(alignedStorage));
    else
        cuda_detail::publishHCPrefillRows(a.read, rows,
            *reinterpret_cast<cuda_detail::HCPrefillReadScratch *>(alignedStorage));
    grid.sync();
    const auto usesBF16 = [](const auto &w) {
        for (auto i=0u;i<w.count;++i)
            if (w.projections[i].kind == wave::ResidentProjectionEncoding::BF16) return true;
        return false;
    };
    const auto roundNormalizedWave = [&] {
        producePlane(a.normalized.input,maps.activation,rows,live,a.normalized.reduction);
        joinSplit(grid);
    };
    if constexpr (Member == IngressMember::HopperBF16) roundNormalizedWave();
    else if (usesBF16(a.normalized)) roundNormalizedWave();
    projectWave<Member>(a.normalized,maps.a[1],maps.normalized,rows,ring,ready,a.bank,grid,tables);
    grid.sync();

    auto &head=*reinterpret_cast<cuda_detail::HeadNormRopeTileScratch *>(alignedStorage);
    finishIngressBottleneckAndRaw(a,rows,head);
    grid.sync();
    // No rounded query-bottleneck image is consumed if the only role is FP32 Q-B.
    const auto roundQueryWave = [&] {
        producePlane(a.query.input,maps.activation,rows,live,a.query.reduction);
        joinSplit(grid);
    };
    if constexpr (Member == IngressMember::HopperBF16) roundQueryWave();
    else if (usesBF16(a.query)) roundQueryWave();
    projectWave<Member>(a.query,maps.a[2],maps.query,rows,ring,ready,a.bank,grid,tables,maps.pairedQuery);
    grid.sync();
    if constexpr (Member == IngressMember::HopperBF16)
    {
        // This geometry owns exactly sixteen source words per warp lane.
        if (a.queryOwner == QueryFinishOwner::CountedWarp && a.queryFinish.headDim == 512 &&
            a.queryFinish.rope.ropeDim == 64)
        {
            constexpr auto warps = counted_query::kWarpsPerCTA;
            const auto first = blockIdx.x * warps + threadIdx.x / 32u;
            for (auto task = first; task < rows * static_cast<unsigned>(a.queryFinish.heads);
                task += gridDim.x * warps)
                counted_query::publishHead512Rotary64(a.queryFinish, task);
            counted_index_query::publish(a.indexFinish, rows * static_cast<unsigned>(a.indexFinish.heads),
                a.indexerArithmetic);
        }
        else finishIngressQueryHeads(a, rows, head);
    }
    else finishIngressQueryHeads(a, rows, head);
    auto *compact=reinterpret_cast<cuda_detail::CompressorIntervalScratch *>(alignedStorage);
    commitPrefillCompactState<true>(a.compressedAttention,rows,grid,compact);
    commitPrefillCompactState<true>(a.compressedIndexer,rows,grid,compact);
}

} // namespace
} // namespace llaminar2::deepseek4::cuda::ingress
