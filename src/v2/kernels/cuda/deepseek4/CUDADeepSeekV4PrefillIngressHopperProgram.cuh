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
#include "kernels/deepseek4/DeepSeekV4IndexQueryImage.h"
#include "CUDADeepSeekV4PrefillIngressDevice.cuh"
#include "CUDADeepSeekV4PrefillHCReadWarp.cuh"
#include "CUDADeepSeekV4PrefillIngressHopper.h"
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cute/tensor.hpp>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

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
    static_assert(Bytes <= kHopperIngressDynamicShared); // the bank is sized by the fused E4M3 query tile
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

#include "CUDADeepSeekV4PrefillIngressHCWriteMix.cuh"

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

/** @brief Share one immutable N128 weight panel between two M64 row tiles.
 * Normalized projections use K4096. Original paired queries admit every
 * positive multiple of K128, including a two-stage reduction with no
 * transaction on barrier 2. Each slot advances only on its own loads.
 */
struct PairedQueryRing
{
    static constexpr unsigned N=128, SlotWords=2*AWords+N*K;
    static_assert(3*SlotWords*sizeof(Element)<=kHopperIngressDynamicShared);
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
        if (cols%N || !reduction || reduction%(2*K)) cuda_detail::invalidDeviceState();
        const unsigned wg=threadIdx.x/128u,nc=cols/N,stages=reduction/K;
        const auto mma=make_tiled_mma(typename WarpGroup<N>::Op{});
        const auto thr=mma.get_slice(threadIdx.x%128u);
        const auto loc=thr.partition_C(make_identity_tensor(Shape<Int<M>,Int<N>>{}));
        if (threadIdx.x==0)
        {
#pragma unroll
            for (unsigned i=0;i<3;++i)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sharedAddress(ready+i)) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        __syncthreads();
        for (unsigned tile=blockIdx.x,round=0;tile<ingressUnits(rows,2*M)*nc;tile+=gridDim.x,++round)
        {
            const unsigned row=(tile/nc)*2*M,col=(tile%nc)*N;
            auto c=partition_fragment_C(mma,Shape<Int<M>,Int<N>>{});
            clear(c);
            issue(a,b,storage,ready,row,col,0);
            issue(a,b,storage+SlotWords,ready+1,row,col,K);
            if (stages>2u) issue(a,b,storage+2*SlotWords,ready+2,row,col,2*K);
            for (unsigned i=0;i<stages;++i)
            {
                const unsigned slot=i%3u;
                waitStage(ready+slot,((i/3)+round*((stages+2-slot)/3))&1u);
                auto *base=storage+slot*SlotWords;
                auto A=make_tensor(make_smem_ptr(base+wg*AWords),ALayout{});
                auto B=make_tensor(make_smem_ptr(base+2*AWords),BLayout{});
                auto fa=thr.make_fragment_A(thr.partition_A(A));
                auto fb=thr.make_fragment_B(thr.partition_B(B));
                warpgroup_fence_operand(c); warpgroup_arrive();
                gemm(mma,fa,fb,c);
                warpgroup_commit_batch(); warpgroup_wait<0>(); warpgroup_fence_operand(c);
                __syncthreads();
                if (i+3<stages) issue(a,b,base,ready+slot,row,col,(i+3)*K);
            }
#pragma unroll
            for (unsigned e=0;e<decltype(size(loc))::value;++e)
            {
                const unsigned r=row+wg*M+get<0>(loc(e));
                // The descriptor supplies zero for any row past its physical end. A partial
                // last panel is never allowed to publish beyond the actual live prefix.
                if(r<rows) out[std::size_t(r)*cols+col+get<1>(loc(e))]=c(e);
            }
        }
        __syncthreads();
        if (threadIdx.x==0)
#pragma unroll
            for (unsigned i=0;i<3;++i)
                asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(sharedAddress(ready+i)) : "memory");
    }
};

/** @brief Execute an original non-BF16 projection from its physical input or
 * a joined K32 packet bank. Both the ingress and Wo-B cuts borrow grid-constant
 * bank and IQ descriptors: passing the bank by value spills it to the stack
 * at the separately linked codebook call. */
template<class Wave>
__device__ __forceinline__ void projectNative(const Wave &w, const wave::ResidentProjection &p, unsigned rows,
    Element *storage, const wave::ResidentDenseK32Bank &bank, const wave::bk::BorrowedResidentBK64IQ &iq)
{
    if (p.kind == wave::ResidentProjectionEncoding::Packed)
    {
        using Geometry = wave::bk::ResidentBK64Geometry;
        using Scratch = wave::bk::ResidentBK64Scratch;
        static_assert(sizeof(Scratch) <= kHopperIngressDynamicShared);
        auto &scratch = *reinterpret_cast<Scratch *>(storage);
        const auto cols = wave::bk::residentBK64Tiles(p.columns, Geometry::columns);
        // Rows × columns fits INT_MAX at admission; so does its tile domain.
        const auto total = wave::bk::residentBK64Tiles(rows, Geometry::rows) * cols;
        for (auto task = blockIdx.x; task < total; task += gridDim.x)
            wave::bk::publishResidentBK64Tile(p.packed, bank, rows, task / cols, task % cols, scratch, iq);
    }
    else if (p.kind == wave::ResidentProjectionEncoding::F32)
        projectFloatingQ<wave::fp::NativeWeight::FP32>(p, w.input, rows, w.reduction, storage);
    else if (p.kind == wave::ResidentProjectionEncoding::F16)
        projectFloatingQ<wave::fp::NativeWeight::FP16>(p, w.input, rows, w.reduction, storage);
    else cuda_detail::invalidDeviceState();
}

/** @brief Reuse one activation plane for BF16; general roles read original floats or consume original K32 packets. */
template<IngressMember Member, class Wave>
__device__ __forceinline__ void projectWave(const Wave &w,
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
            if (p.kind != wave::ResidentProjectionEncoding::BF16)
            {
                projectNative(w, p, rows, storage, bank, iq);
                continue;
            }
        }
        if constexpr (Member == IngressMember::HopperBF16)
            if (b[i].mapped && ((!paired && rows > 512u && w.reduction == 4096u && p.columns % 128u == 0) ||
                                (paired && pairedQueryGeometry(rows, p.columns, w.reduction))))
            {
                PairedQueryRing::project(a,paired ? paired[i] : b[i].wide,p.output,rows,p.columns,w.reduction,storage,ready);
                continue;
            }
        const auto *tight=(!b || !b[i].mapped) ? static_cast<const std::uint16_t *>(p.floating) : nullptr;
        const auto width=hopperIngressWidth(rows,p.columns);
        // A direct B stripe never reads a B tensor map. Borrow the existing
        // grid-constant A map as the unused reference, not a local fake map.
        const auto &map=!b ? a : (width==hopperIngressWidth(1u,p.columns) ? b[i].narrow : b[i].wide);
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

/** @brief the query wave of the hot member with E4M3 operands. The query bottleneck is
 * quantised once to codes with one power-of-two unit per (row, K128 group); a CTA owns a 64-row x 256-column tile
 * (both warpgroups share the activation stage), rebases its accumulator between K128 blocks from a per-tile factor
 * table, and for the main query finishes whole 512-wide heads itself: the first half parks as FP32 in shared
 * memory, the second passes through the idle ring 32 rows at a time, one warp per row applies the original RMS +
 * rotary finish and publishes the head. The FP32 query plane and the separate finish pass are gone. */
namespace query8
{
using E8 = float_e4m3_t;
using Atom8 = SM90::GMMA::Layout_K_SW64_Atom<E8>;
using A8 = decltype(tile_to_shape(Atom8{}, Shape<Int<M>,Int<K>>{}));
using B8 = decltype(tile_to_shape(Atom8{}, Shape<_128,Int<K>>{}));
using Mma8 = SM90::GMMA::MMA_64x128x32_F32E4M3E4M3_SS_TN<>;
constexpr unsigned kABytes = M*K, kBBytes = 128u*K, kSlotBytes = kABytes+2u*kBBytes, kRingBytes = 2u*kSlotBytes;
constexpr unsigned kParkBytes = 64u*256u*sizeof(float), kMaxBlocks = 8u, kTableBytes = 64u*2u*kMaxBlocks*sizeof(float);
static_assert(kRingBytes+kParkBytes+kTableBytes <= kHopperIngressDynamicShared && kRingBytes >= 32u*256u*sizeof(float));

/** @brief One warp per (row, K128 group): codes lead each 2 * reduction byte row, exponent bytes follow at `reduction`. */
__device__ __forceinline__ void quantizePlane(const float *input, std::uint8_t *bytes, unsigned rows, unsigned live,
    unsigned reduction)
{
    const unsigned groups = reduction/128u, shift = __ffs(groups)-1, lane = threadIdx.x%32u, warps = Threads/32u;
    for (auto cell = std::size_t(blockIdx.x)*warps+threadIdx.x/32u; cell < std::size_t(live)*groups;
         cell += std::size_t(gridDim.x)*warps)
    {
        const std::size_t r = cell>>shift;
        const unsigned g = unsigned(cell)&(groups-1u);
        auto *const row = bytes+r*(2u*std::size_t(reduction));
        std::uint16_t lo = 0, hi = 0;
        unsigned byte = 127u;
        if (r < rows)
        {
            const float *const v = input+r*reduction+g*128u+lane;
            const float v0 = v[0], v1 = v[32], v2 = v[64], v3 = v[96];
            float peak = fmaxf(fmaxf(1e-10f,fabsf(v0)),fmaxf(fabsf(v1),fmaxf(fabsf(v2),fabsf(v3))));
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) peak = fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,step));
            byte = ((__float_as_uint(__fdiv_rn(peak,448.f))+0x7fffffu)&0x7f800000u)>>23;
            const float inverse = __uint_as_float((254u-byte)<<23);
            asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(lo) : "f"(__fmul_rn(v0,inverse)),"f"(__fmul_rn(v1,inverse)));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0,%2,%1;" : "=h"(hi) : "f"(__fmul_rn(v2,inverse)),"f"(__fmul_rn(v3,inverse)));
        }
        auto *const codes = row+g*128u+lane;
        codes[0] = static_cast<std::uint8_t>(lo); codes[32] = static_cast<std::uint8_t>(lo>>8);
        codes[64] = static_cast<std::uint8_t>(hi); codes[96] = static_cast<std::uint8_t>(hi>>8);
        if (!lane) row[reduction+g] = static_cast<std::uint8_t>(byte);
    }
}

__device__ __forceinline__ void open(std::uint64_t *ready)
{
    if (threadIdx.x == 0)
    {
#pragma unroll
        for (unsigned i = 0; i < 2u; ++i)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(sharedAddress(ready+i)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
}
__device__ __forceinline__ void close(std::uint64_t *ready)
{
    __syncthreads();
    if (threadIdx.x == 0)
#pragma unroll
        for (unsigned i = 0; i < 2u; ++i)
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(sharedAddress(ready+i)) : "memory");
}

/**
 * @brief Accumulate one 64-row x 256-column tile into @p c in real units (element e of a lane's fragment is
 * row +8 * ((e >> 1) & 1), column +(e & 1) + 8 * (e >> 2) of its warpgroup's N128 panel).
 */
template<class Fragment>
__device__ __forceinline__ void accumulate(const CUtensorMap &codes, const HopperIngressMaps::Weight8 &weight,
    const std::uint8_t *activation, unsigned reduction, unsigned rows, unsigned row, unsigned col,
    unsigned char *storage, std::uint64_t *ready, Fragment &c)
{
    const unsigned wg = threadIdx.x/128u, lane = threadIdx.x%128u;
    const auto mma = make_tiled_mma(Mma8{});
    const auto thr = mma.get_slice(lane);
    const auto loc = thr.partition_C(make_identity_tensor(Shape<Int<M>,_128>{}));
    const unsigned stages = reduction/K, blocks = reduction/128u;
    float *const factors = reinterpret_cast<float *>(storage+kRingBytes+kParkBytes);
    const auto issue = [&](unsigned slot,unsigned k) {
        // Opaque read: a predicate carried across the stage loop would cost a register next to the fragment.
        unsigned issuer;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(issuer));
        if (issuer) return;
        auto *const base = storage+slot*kSlotBytes;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
            :: "r"(sharedAddress(ready+slot)),"r"(kSlotBytes) : "memory");
        SM90_TMA_LOAD_2D::copy(&codes,ready+slot,0,base,int(k),int(row));
        SM90_TMA_LOAD_2D::copy(&weight.map,ready+slot,0,base+kABytes,int(k),int(col)); // one N256 box
    };
    clear(c);
    issue(0u,0u);
    issue(1u,K);
    // The CTA tabulates the tile's rebasing factors once (tile row x panel x K128 block). The previous tile's last
    // reader retired before its last join; this table's first reader follows the join that ends stage 0.
    if (threadIdx.x < 2u*M)
    {
        const unsigned panel = threadIdx.x%2u, r = row+threadIdx.x/2u;
        const std::uint8_t *const ea = activation+std::size_t(r)*(2u*std::size_t(reduction))+reduction;
        const std::uint8_t *const ew = weight.exponents+std::size_t(col/128u+panel)*blocks;
        float *const out = factors+threadIdx.x*kMaxBlocks;
        // Every byte is requested before the first is used: a tile waits for one round trip, not for one per block.
        unsigned exponent[kMaxBlocks+1u];
#pragma unroll
        for (unsigned b = 0; b < kMaxBlocks; ++b) exponent[b] = b < blocks && r < rows ? unsigned(ea[b])+ew[b] : 254u;
        exponent[kMaxBlocks] = 254u;
#pragma unroll
        for (unsigned b = 0; b < kMaxBlocks; ++b)
            if (b < blocks) out[b] = r < rows ? __uint_as_float((exponent[b]-exponent[b+1u]+127u)<<23) : 1.f;
    }
#pragma unroll 1
    for (unsigned i = 0; i < stages; ++i)
    {
        const unsigned slot = i%2u;
        waitStage(ready+slot,(i/2u)&1u);
        auto *const base = reinterpret_cast<E8 *>(storage+slot*kSlotBytes);
        auto ta = make_tensor(make_smem_ptr(base),A8{});
        auto tb = make_tensor(make_smem_ptr(base+kABytes+wg*kBBytes),B8{});
        auto fa = thr.make_fragment_A(thr.partition_A(ta));
        auto fb = thr.make_fragment_B(thr.partition_B(tb));
        warpgroup_fence_operand(c); warpgroup_arrive();
        gemm(mma,fa,fb,c);
        warpgroup_commit_batch(); warpgroup_wait<0>(); warpgroup_fence_operand(c);
        if (i&1u)
        {
            const float *const f = factors+(unsigned(get<0>(loc(0)))*2u+wg)*kMaxBlocks+i/2u;
            const float f0 = f[0], f1 = f[16u*kMaxBlocks];
#pragma unroll
            for (unsigned e = 0; e < 64u; ++e) c(e) = __fmul_rn(c(e),(e&2u) ? f1 : f0);
        }
        __syncthreads();
        if (i+2u < stages) issue(slot,(i+2u)*K);
    }
}

/**
 * @brief The original 512-coordinate RMS + rotary finish of one head from its two parked halves; one warp.
 * @param frequency Rotation frequency of this lane. It is a power that no row changes, so the tile computes it once.
 */
__device__ __forceinline__ void finishHead(const HeadNormRopeArgs &a, const float *lower, const float *upper,
    unsigned task, bool bf16, float frequency)
{
    const unsigned lane = threadIdx.x & 31u;
    const int position = a.positions[task / static_cast<unsigned>(a.heads)]; // requested before the shared reads
    float sums[8]{}, raw[16];
#pragma unroll
    for (unsigned p = 0; p < 8; ++p)
    {
        raw[p] = lower[lane + 32 * p];
        raw[p + 8] = upper[lane + 32 * p];
        sums[p] = fmaf(raw[p], raw[p], 0.f);
        sums[p] = fmaf(raw[p + 8], raw[p + 8], sums[p]);
    }
    const float even = __fadd_rn(__fadd_rn(sums[0], sums[4]), __fadd_rn(sums[2], sums[6]));
    const float odd = __fadd_rn(__fadd_rn(sums[1], sums[5]), __fadd_rn(sums[3], sums[7]));
    float total = __fadd_rn(even, odd);
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1)
        total = __fadd_rn(total, __shfl_down_sync(0xffffffffu, total, shift));
    const float inv = cuda_detail::originalRMSInverse(__shfl_sync(0xffffffffu, total, 0), 512, a.eps);
    const unsigned from = (2 * lane) & 31u;
    const float ea = __shfl_sync(0xffffffffu, raw[14], from);
    const float eb = __shfl_sync(0xffffffffu, raw[15], from);
    const float oa = __shfl_sync(0xffffffffu, raw[14], from + 1);
    const float ob = __shfl_sync(0xffffffffu, raw[15], from + 1);
    const float x0 = __fmul_rn(lane < 16 ? ea : eb, inv);
    const float x1 = __fmul_rn(lane < 16 ? oa : ob, inv);
    const float angle = static_cast<float>(position) * frequency;
    const float c = cosf(angle), s = a.inverse ? -sinf(angle) : sinf(angle);
    const float y0 = x0 * c - x1 * s, y1 = __fmaf_rn(x0, s, __fmul_rn(x1, c));
    auto *const vec = a.data + static_cast<std::size_t>(task) * 512u;
    if (bf16)
    {
        auto *const out = reinterpret_cast<std::uint16_t *>(vec);
#pragma unroll
        for (unsigned p = 0; p < 14; ++p) out[lane + 32 * p] = qat::encodeBF16(__fmul_rn(raw[p], inv));
        reinterpret_cast<std::uint32_t *>(out + 448)[lane] = std::uint32_t(qat::encodeBF16(y0)) |
            (std::uint32_t(qat::encodeBF16(y1)) << 16);
    }
    else
    {
#pragma unroll
        for (unsigned p = 0; p < 14; ++p) vec[lane + 32 * p] = __fmul_rn(raw[p], inv);
        vec[448 + 2 * lane] = y0;
        vec[449 + 2 * lane] = y1;
    }
    __syncwarp();
}

/** @brief One (64-row tile, head) of the main query: both 256-wide halves, then the per-row finish. */
__device__ __forceinline__ void head(const PrefillIngressArgs &a, const HopperIngressMaps &maps, unsigned rows,
    unsigned row, unsigned h, unsigned char *storage, std::uint64_t *ready)
{
    const unsigned wg = threadIdx.x/128u, lane = threadIdx.x%128u;
    const auto mma = make_tiled_mma(Mma8{});
    const auto thr = mma.get_slice(lane);
    const auto loc = thr.partition_C(make_identity_tensor(Shape<Int<M>,_128>{}));
    auto *const lower = reinterpret_cast<float *>(storage+kRingBytes), *const upper = reinterpret_cast<float *>(storage);
    auto c = partition_fragment_C(mma,Shape<Int<M>,_128>{});
    const auto *const bytes = reinterpret_cast<const std::uint8_t *>(maps.activation);
    accumulate(maps.queryCodes,maps.query8[0],bytes,a.query.reduction,rows,row,h*512u,storage,ready,c);
    {
        float *const first = lower+unsigned(get<0>(loc(0)))*256u+wg*128u+unsigned(get<1>(loc(0)));
#pragma unroll
        for (unsigned e = 0; e < 64u; ++e) first[((e&2u) ? 8u*256u : 0u)+(e&1u)+8u*(e>>2)] = c(e);
    }
    accumulate(maps.queryCodes,maps.query8[0],bytes,a.query.reduction,rows,row,h*512u+256u,storage,ready,c);
    const float frequency = math::ropeFrequency(a.queryFinish.rope, lane%32u);
    // Every transfer of the tile has been consumed: the ring carries the second half, 32 rows at a time.
#pragma unroll 1
    for (unsigned part = 0; part < 2u; ++part)
    {
        if ((lane/32u)/2u == part) // a warp of a warpgroup owns sixteen consecutive rows
        {
            float *const first = upper+(unsigned(get<0>(loc(0)))-32u*part)*256u+wg*128u+unsigned(get<1>(loc(0)));
#pragma unroll
            for (unsigned e = 0; e < 64u; ++e) first[((e&2u) ? 8u*256u : 0u)+(e&1u)+8u*(e>>2)] = c(e);
        }
        __syncthreads();
#pragma unroll 1
        for (unsigned r = 32u*part+threadIdx.x/32u; r < 32u*part+32u; r += Threads/32u)
            if (row+r < rows)
                finishHead(a.queryFinish,lower+r*256u,upper+(r-32u*part)*256u,
                    (row+r)*static_cast<unsigned>(a.queryFinish.heads)+h,a.fusedSparseQuery,frequency);
        __syncthreads();
    }
}

/** @brief One 64-row x 256-column tile of a projection whose FP32 plane is still published (the indexer query). */
__device__ __forceinline__ void plain(const PrefillIngressArgs &a, const HopperIngressMaps &maps, unsigned which,
    unsigned rows, unsigned row, unsigned col, unsigned char *storage, std::uint64_t *ready)
{
    const unsigned wg = threadIdx.x/128u, lane = threadIdx.x%128u;
    const auto mma = make_tiled_mma(Mma8{});
    const auto thr = mma.get_slice(lane);
    const auto loc = thr.partition_C(make_identity_tensor(Shape<Int<M>,_128>{}));
    auto c = partition_fragment_C(mma,Shape<Int<M>,_128>{});
    const auto &p = a.query.projections[which];
    accumulate(maps.queryCodes,maps.query8[which],reinterpret_cast<const std::uint8_t *>(maps.activation),
        a.query.reduction,rows,row,col,storage,ready,c);
    const unsigned r0 = row+unsigned(get<0>(loc(0)));
    float *const first = p.output+std::size_t(r0)*p.columns+col+wg*128u+unsigned(get<1>(loc(0)));
#pragma unroll
    for (unsigned e = 0; e < 64u; ++e)
        if (r0+((e&2u) ? 8u : 0u) < rows) first[((e&2u) ? 8u*std::size_t(p.columns) : 0u)+(e&1u)+8u*(e>>2)] = c(e);
}

/** @brief one 64-row x 256-column tile of the index query (two 128-wide heads per row), finished from the
 * parked FP32 tile. The park's previous readers passed the stage joins of this tile's accumulation. */
__device__ __forceinline__ void indexTile(const PrefillIngressArgs &a, const HopperIngressMaps &maps,
    unsigned rows, unsigned row, unsigned col, unsigned char *storage, std::uint64_t *ready)
{
    const unsigned wg = threadIdx.x/128u, lane = threadIdx.x%128u;
    const auto mma = make_tiled_mma(Mma8{});
    const auto thr = mma.get_slice(lane);
    const auto loc = thr.partition_C(make_identity_tensor(Shape<Int<M>,_128>{}));
    auto c = partition_fragment_C(mma,Shape<Int<M>,_128>{});
    accumulate(maps.queryCodes,maps.query8[1],reinterpret_cast<const std::uint8_t *>(maps.activation),
        a.query.reduction,rows,row,col,storage,ready,c);
    float *const park = reinterpret_cast<float *>(storage+kRingBytes);
    {
        float *const first = park+unsigned(get<0>(loc(0)))*256u+wg*128u+unsigned(get<1>(loc(0)));
#pragma unroll
        for (unsigned e = 0; e < 64u; ++e) first[((e&2u) ? 8u*256u : 0u)+(e&1u)+8u*(e>>2)] = c(e);
    }
    __syncthreads();
    // The rotated suffix covers the last two of the four 32-channel planes.
    const float frequency[2] = {math::ropeFrequency(a.indexFinish.rope, (threadIdx.x%32u)/2u),
        math::ropeFrequency(a.indexFinish.rope, 16u+(threadIdx.x%32u)/2u)};
#pragma unroll 1
    for (unsigned t = threadIdx.x/32u; t < 2u*M; t += Threads/32u)
        if (row+t/2u < rows)
        {
            // The producer and admitted scorer agree on the image before capture.
            // Preserve stageQueryHead rounding, scale reduction, and swizzled code order.
            const unsigned h = col/128u+t%2u;
            auto *const slot = reinterpret_cast<std::uint8_t *>(a.indexFinish.data)+std::size_t(row+t/2u)*IndexQuerySlot::strideBytes;
            counted_index_query::publishHead<128>(a.indexFinish,(row+t/2u)*64u+h,a.indexerArithmetic,
                park+(t/2u)*256u+(t%2u)*128u,[&](const float *finished) {
                    const unsigned l = threadIdx.x%32u;
                    float x[4];
#pragma unroll
                    for (unsigned g = 0; g < 4u; ++g) x[g] = __bfloat162float(__float2bfloat16_rn(finished[g]));
                    float peak = fmaxf(fmaxf(fabsf(x[0]),fabsf(x[1])),fmaxf(fabsf(x[2]),fabsf(x[3])));
#pragma unroll
                    for (unsigned d = 16; d; d >>= 1) peak = fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,d));
                    const float scale = qat::exp2i(qat::fp8ScaleExponent(peak));
#pragma unroll
                    for (unsigned i = 0; i < 4u; ++i)
                        slot[h*128u+((l+32u*i)^((h&7u)<<4))] = __nv_cvt_float_to_fp8(x[i]/scale,__NV_SATFINITE,__NV_E4M3);
                    if (!l) reinterpret_cast<float *>(slot+IndexQuerySlot::scaleOffset)[h] = scale;
                }, frequency);
        }
}
} // namespace query8

/** @brief Only joined members keep the full cooperative grid across the query publication. */
enum class IngressRegion { Separate, JoinedUnindexed, JoinedIndexed, VariableUnindexed, VariableIndexed };

/** @brief Finish an original FP32 query projection without retaining standalone
 * fixed-CTA code. The hot wave preserves its 512/64 rotary reduction; the
 * general wave always uses the dynamic head finisher, just as in isolation. */
template<IngressMember Member, IngressRegion Region>
__device__ __forceinline__ void finishVariableHeads(const PrefillIngressArgs &a, unsigned rows, unsigned char *storage)
{
    static_assert(sizeof(counted_index_query::VariableHeadBank) <= kHopperIngressDynamicShared);
    constexpr auto warps = counted_query::kWarpsPerCTA;
    for (auto task = blockIdx.x * warps + threadIdx.x / 32u; task < rows * unsigned(a.queryFinish.heads);
         task += gridDim.x * warps)
    {
        if (Member == IngressMember::HopperBF16 && a.queryFinish.headDim == 512 && a.queryFinish.rope.ropeDim == 64)
            counted_query::publishHead512Rotary64(a.queryFinish, task);
        else counted_query::publishHead(a.queryFinish, task);
    }
    if constexpr (Region == IngressRegion::VariableIndexed)
        counted_index_query::publishVariable(a.indexFinish, rows * unsigned(a.indexFinish.heads),
            *reinterpret_cast<counted_index_query::VariableHeadBank *>(storage));
}

/** @brief Borrow an immutable roster without copying or padding its weights.
 * The cold general member shares one set of WGMMA, original floating and
 * K32 leaf bodies across the three projection phases. Its HC K32 lease ends
 * before the normalized wave can retype the same scratch. */
struct GeneralWaveView
{
    const wave::ResidentProjection *projections;
    const float *input;
    unsigned count, reduction;
    bool packs;

    template<unsigned N>
    __device__ __forceinline__ explicit GeneralWaveView(const wave::ResidentProjectionWave<N> &w)
        : projections(w.projections), input(w.input), count(w.count), reduction(w.reduction), packs(w.packs) {}
};

/** @brief Keep the entire original-format pipeline in one cooperative launch.
 * Each phase joins its projections before normalizing the next wave. Unlike the
 * hot member, a native HC weight need not have an FP32 source to round. */
template<IngressRegion Region, class Mixer>
__device__ __forceinline__ void generalIngressWaves(const PrefillIngressArgs &a, const HopperGeneralIngressOperands &op,
    unsigned rows, unsigned live, unsigned char *storage, std::uint64_t *ready, Mixer roundMixer)
{
    const auto &maps = op.maps;
    const auto grid = cooperative_groups::this_grid();
    auto &head = *reinterpret_cast<cuda_detail::HeadNormRopeTileScratch *>(storage);
#pragma unroll 1
    for (unsigned phase = 0; phase < 3; ++phase)
    {
        const auto w = phase == 0 ? GeneralWaveView(a.mix) : phase == 1 ? GeneralWaveView(a.normalized) : GeneralWaveView(a.query);
        if (!phase && a.mix.projections[0].kind == wave::ResidentProjectionEncoding::F32) roundMixer();
        else
        {
            bool rounded = false;
            for (unsigned i = 0; i < w.count; ++i)
                rounded |= w.projections[i].kind == wave::ResidentProjectionEncoding::BF16;
            if (rounded)
            {
                producePlane(w.input, maps.activation, rows, live, w.reduction);
                joinSplit(grid);
            }
            const auto *weights = !phase ? nullptr : phase == 1 ? maps.normalized : maps.query;
            projectWave<IngressMember::HopperGeneral>(w, maps.a[phase], weights, rows, reinterpret_cast<Element *>(storage),
                ready, phase ? a.bank : op.hcK32, grid, op.iq);
        }
        grid.sync();
        if (!phase)
        {
            cuda_detail::publishHCPrefillRows(a.read, rows, *reinterpret_cast<cuda_detail::HCPrefillReadScratch *>(storage));
            grid.sync();
        }
        else if (phase == 1)
        {
            finishIngressBottleneckAndRaw(a, rows, head);
            grid.sync();
        }
        else if constexpr (Region == IngressRegion::Separate) finishIngressQueryHeads(a, rows, head);
        else finishVariableHeads<IngressMember::HopperGeneral, Region>(a, rows, storage);
    }
}

/** @brief The counted grouped cohort owns the prepared E4M3 planes. The original
 * BF16 projection member never reads or requests those extra allocations. */
template<IngressMember Member, class Operands = HopperIngressMaps, bool PackedQuery = false,
         IngressRegion Region = IngressRegion::Separate>
__device__ __forceinline__ void countedIngressPhase(const PrefillIngressArgs &a, unsigned resident,
    const Operands &operands, unsigned char *storage)
{
    // Return references into the grid-constant kernel parameter itself, never
    // a value captured by a temporary device closure.
    const auto &maps = [](const Operands &op) -> const HopperIngressMaps & {
        if constexpr (Member == IngressMember::HopperGeneral) return op.maps;
        else return op;
    }(operands);
    const wave::bk::BorrowedResidentBK64IQ tables{}; // Hot BF16 projections never consume native leaves.
    constexpr bool variable = Region == IngressRegion::VariableIndexed || Region == IngressRegion::VariableUnindexed;
    static_assert(!variable || !PackedQuery);
    static_assert(Member != IngressMember::HopperGeneral || variable || Region == IngressRegion::Separate);
    const unsigned rows=a.rows.activeRows(), live=ingressPad(rows,M);
    if (!rows || gridDim.x!=(Region != IngressRegion::Separate ? resident : prefillIngressGrid<Member == IngressMember::HopperGeneral>(a,rows,resident)))
        cuda_detail::invalidDeviceState();
    static_assert(sizeof(cuda_detail::HCPrefillReadScratch) <= kHopperIngressDynamicShared &&
                  sizeof(hc_warp::Scratch) <= kHopperIngressDynamicShared &&
                  sizeof(cuda_detail::HeadNormRopeTileScratch) <= kHopperIngressDynamicShared &&
                  sizeof(warp_rows::IntervalBank) <= kHopperIngressDynamicShared &&
                  sizeof(cuda_detail::CompressorIntervalScratch) <= kHopperIngressDynamicShared);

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
    // Publish the rounded mixer operand alongside the exact
    // in-place trunk. The existing pack join orders WGMMA consumption.
    // The projected query and the HC trunk are selected by the same graph
    // cohort. Specialize that lifetime here; neither member carries code
    // or live temporaries for an image it can never receive.
    const auto &prior = a.priorFFN.write;
    const bool packPrior = !PackedQuery && Member == IngressMember::HopperBF16 &&
        prior.output && prior.output == a.mix.input &&
        prior.hc == 4 && prior.hidden == 4096 && a.mix.reduction == 16384u && live == rows;
    if constexpr (PackedQuery)
    {
        // The first layer has no preceding FFN and still reads the FP32 embedding.
        if (!hc_row::admits(a.read) || a.mix.reduction != 16384u || a.mix.input != a.read.trunk ||
            (prior.output && prior.output != a.mix.input)) cuda_detail::invalidDeviceState();
        if (prior.output)
        {
            // The FFN block is complete, or it is this participant's partial and the peer's half waits in the receive bank.
            const auto &sum = a.priorFFN.bankSum;
            if (sum.active())
            {
                if (!threadIdx.x) ::llaminar2::cuda::inline_bank_sum::await(sum.peer);
                __syncthreads();
            }
            const auto &mix = a.mix.projections[0];
            if (a.mix.count != 1 || mix.columns != int(hc_write_mix::kN) || mix.kind != wave::ResidentProjectionEncoding::F32)
                cuda_detail::invalidDeviceState();
            producePlane<16384u>(static_cast<const float *>(mix.floating), maps.mixerWeights, hc_write_mix::kN,
                ingressPad(hc_write_mix::kN, kIngressMixTileN), 16384u);
            joinSplit(grid);
            hc_write_mix::project(prior, sum.receive, maps.mixer, mix.output, rows, storage, ready);
            if (a.priorTape.bank) // tap layers of a DSpark target only
            {
                grid.sync(); // The tape reads words that other threads stored.
                hc_row::tapeBF16(prior, rows, a.priorTape);
            }
        }
    }
    else if (prior.output)
    {
        // One collective body, independent of whether the terminal tile also
        // fills the BF16 plane. Keep packet state out of the WGMMA prologue.
        const unsigned width = prior.hidden;
        const auto &tape = a.priorTape;
        // The tape keeps the last active rows. The padded tile count is no row count: it would move the kept rows to earlier slots.
        const unsigned kept = tape.retainedRows, skip = rows > kept ? rows - kept : 0u;
        visitFFNColumns(a.priorFFN, rows, width, [&](unsigned i, float value) {
            const unsigned row = i / width, col = i % width;
            DSparkHCLaneMean mean{.retained = tape.bank && row >= skip && row < rows};
            cuda_detail::publishHCColumn(prior, row, col, value, [&](int stream, float y) {
                if (packPrior)
                    maps.activation[static_cast<std::size_t>(row) * 16384u + stream * 4096u + col] =
                        static_cast<std::uint16_t>(pairRNE(y, y));
                mean(stream, y);
            });
            if (mean.retained)
                tape.bank[((static_cast<std::size_t>(row) - skip) * tape.layers + tape.ordinal) * width + col] =
                    __fdiv_rn(mean.value, static_cast<float>(prior.hc));
        });
        if (!packPrior) grid.sync();
    }
    const auto &mix=a.mix.projections[0];
    const auto roundMixer = [&] {
        const auto mixerN=ingressPad(mix.columns,kIngressMixTileN);
        const auto packMixer = [&]<unsigned Reduction> {
            if (!packPrior)
                producePlane<Reduction>(a.mix.input,maps.activation,rows,live,a.mix.reduction);
            // Unlike the stored BF16 projection weights below, this HC B
            // operand originates in FP32 and is rounded once for this member.
            producePlane<Reduction>(static_cast<const float *>(mix.floating),maps.mixerWeights,
                mix.columns,mixerN,a.mix.reduction);
        };
        if (a.mix.reduction == 16384u) packMixer.template operator()<16384u>();
        else packMixer.template operator()<0u>();
        joinSplit(grid);
        Ring<kIngressMixTileN>::project(maps.a[0],maps.mixer,nullptr,
            mix.output,rows,mix.columns,a.mix.reduction,ring,ready);
    };
    auto *compact = reinterpret_cast<cuda_detail::CompressorIntervalScratch *>(alignedStorage);
    const auto commit = [&] {
        if constexpr (PackedQuery)
        {
            commitPrefillCompactRows<512>(a.compressedAttention, rows, grid, alignedStorage);
            commitPrefillCompactRows<128>(a.compressedIndexer, rows, grid, alignedStorage);
            return;
        }
        commitPrefillCompactState<true>(a.compressedAttention, rows, grid, compact);
        commitPrefillCompactState<true>(a.compressedIndexer, rows, grid, compact);
    };
    if constexpr (Member == IngressMember::HopperGeneral)
    {
        static_assert(!PackedQuery);
        generalIngressWaves<Region>(a, operands, rows, live, alignedStorage, ready, roundMixer);
        commit();
        return;
    }
    if (!(PackedQuery && prior.output)) roundMixer(); // Otherwise the joint pass above has mixed.
    grid.sync();
    if constexpr (PackedQuery) // The joins above end the last read of the receive bank.
        if (a.priorFFN.bankSum.active() && !blockIdx.x && !threadIdx.x) ::llaminar2::cuda::inline_bank_sum::retire(a.priorFFN.bankSum.peer);

    // the CTA-owned read publishes the normalized wave's BF16 operand with its FP32 output.
    const auto fusedRead = [&] {
        return hc_row::admits(a.read) && a.normalized.input == a.read.output &&
            a.normalized.reduction == hc_row::kHidden && sizeof(hc_row::Image) <= kHopperIngressDynamicShared;
    };
    if constexpr (Member == IngressMember::HopperBF16)
    {
        static_assert(sizeof(hc_row::RowBank<3>) <= kHopperIngressDynamicShared);
        if (fusedRead() && PackedQuery && prior.output) // warp-owned rows over bulk-delivered images
            hc_row::publishRowsBF16<3>(a.read, rows, *reinterpret_cast<hc_row::RowBank<3> *>(alignedStorage),
                maps.activation);
        else if (fusedRead())
            hc_row::publishRows<false>(a.read, rows, reinterpret_cast<hc_row::Image *>(alignedStorage),
                [&](unsigned r, unsigned d, float v) {
                    maps.activation[static_cast<std::size_t>(r) * hc_row::kHidden + d] = static_cast<std::uint16_t>(pairRNE(v, v));
                }, PackedQuery ? hc_row::TrunkIO::FP32ToBF16 : hc_row::TrunkIO::FP32);
        else if constexpr (PackedQuery || (!variable && Region != IngressRegion::Separate)) cuda_detail::invalidDeviceState();
        else hc_warp::publishRows<true>(a.read, rows, *reinterpret_cast<hc_warp::Scratch *>(alignedStorage));
    }
    grid.sync();
    const auto roundNormalizedWave = [&] {
        if (fusedRead())
        {
            // Only the last matrix tile's padding rows remain unwritten.
            for (auto i=(std::size_t(blockIdx.x)*Threads+threadIdx.x)*4u, end=std::size_t(live-rows)*hc_row::kHidden;
                 i<end; i+=std::size_t(gridDim.x)*Threads*4u)
                *reinterpret_cast<uint2 *>(maps.activation+std::size_t(rows)*hc_row::kHidden+i)=make_uint2(0u,0u);
        }
        else producePlane(a.normalized.input,maps.activation,rows,live,a.normalized.reduction);
        joinSplit(grid);
    };
    roundNormalizedWave();
    if constexpr (variable && Member == IngressMember::HopperBF16)
    {
        // Both waves borrow the same four tile widths. A single loop also
        // keeps the paired reader in the text budget alongside native Wo.
        // Only query maps use a separate paired descriptor; normalized pairs
        // continue to use their original wide descriptor.
#pragma unroll 1
        for (unsigned phase = 1; phase < 3; ++phase)
        {
            const auto view = phase == 1 ? GeneralWaveView(a.normalized) : GeneralWaveView(a.query);
            const auto *weights = phase == 1 ? maps.normalized : maps.query;
            const auto *paired = phase == 1 ? nullptr : maps.pairedQuery;
            projectWave<Member>(view, maps.a[phase], weights, rows, ring, ready, a.bank, grid, tables, paired);
            grid.sync();
            if (phase == 1)
            {
                finishIngressBottleneckAndRaw(a, rows, *reinterpret_cast<cuda_detail::HeadNormRopeTileScratch *>(alignedStorage));
                grid.sync();
                producePlane(a.query.input, maps.activation, rows, live, a.query.reduction);
                joinSplit(grid);
            }
        }
        finishVariableHeads<Member, Region>(a, rows, alignedStorage);
        commit();
        return;
    }
    projectWave<Member>(a.normalized,maps.a[1],maps.normalized,rows,ring,ready,a.bank,grid,tables);
    grid.sync();

    auto &head=*reinterpret_cast<cuda_detail::HeadNormRopeTileScratch *>(alignedStorage);
    if constexpr (PackedQuery)
    {
        if (!finishBottleneckAndRawRows(a.bottleneck, a.rawFinish, rows)) finishIngressBottleneckAndRaw(a,rows,head);
    }
    else finishIngressBottleneckAndRaw(a,rows,head);
    grid.sync();
    if constexpr (PackedQuery)
    {
        static_assert(Member == IngressMember::HopperBF16);
        // E4M3 query wave; the main heads are finished by their tiles.
        const auto &main = a.query.projections[0];
        if (a.query.count > 2u || a.query.reduction % 128u || a.query.reduction / 128u > query8::kMaxBlocks ||
            (a.query.reduction & (a.query.reduction - 1u)) || (a.query.reduction / K) % 4u ||
            a.queryOwner != QueryFinishOwner::CountedWarp || a.queryFinish.headDim != 512 ||
            a.queryFinish.rope.ropeDim != 64 || main.output != a.queryFinish.data ||
            main.columns != static_cast<unsigned>(a.queryFinish.heads) * 512u) cuda_detail::invalidDeviceState();
        query8::quantizePlane(a.query.input, reinterpret_cast<std::uint8_t *>(maps.activation), rows, live, a.query.reduction);
        joinSplit(grid);
        query8::open(ready);
        {
            const unsigned heads = static_cast<unsigned>(a.queryFinish.heads);
#pragma unroll 1
            for (unsigned task = prefillTailFirst(rows, a.tailTile) / M * heads + blockIdx.x; task < live / M * heads; task += gridDim.x)
                query8::head(a, maps, rows, task / heads * M, task % heads, alignedStorage, ready);
        }
        if constexpr (Region != IngressRegion::JoinedUnindexed) if (a.query.count == 2u)
        {
            const unsigned panels = a.query.projections[1].columns / 256u;
            if (a.indexFinish.heads != 64 || a.indexerArithmetic != IndexerArithmetic::HopperDirectQuery ||
                a.indexFinish.headDim != 128 || a.indexFinish.rope.ropeDim != 64 ||
                a.query.projections[1].output != a.indexFinish.data ||
                a.query.projections[1].columns != static_cast<unsigned>(a.indexFinish.heads) * 128u ||
                a.query.projections[1].columns % 256u) cuda_detail::invalidDeviceState();
            // TMA supports arbitrary row origins; grouping begins at the first competitive row,
            // not the beginning of a padded chunk. The replicated suffix ends at the live row.
            static_assert(M==ShortlistStripe::group);
            // Only a joined scorer can prove that no external consumer
            // will read the all-fit prefix of this private query image.
            const auto stripe = [&] {
                if constexpr (Region == IngressRegion::JoinedIndexed)
                {
                    const unsigned start = a.queryFinish.positions[0];
                    return a.stripeDegree ? ShortlistStripe::make(a.stripeDegree, a.stripeRank,
                        a.rows.physicalRows(), start, rows) : ShortlistStripe::localQueries(start, rows, prefillTailFirst(rows, a.tailTile));
                }
                else return ShortlistStripe{0, 0, 0, 0, 0, rows};
            }();
            const unsigned tasks = ingressUnits(stripe.local, M) * panels;
            for (unsigned task = blockIdx.x; task < tasks; task += gridDim.x) {
                const unsigned row=task / panels * M;
                query8::indexTile(a, maps, rows, stripe.query(row), task % panels * 256u, alignedStorage, ready);
            }
        }
        query8::close(ready);
        grid.sync();
        // the wave published the finished index heads; a layer without an index projection has none.
        if (a.query.count != 2u && a.indexFinish.heads) cuda_detail::invalidDeviceState();
    }
    else
    {
        producePlane(a.query.input,maps.activation,rows,live,a.query.reduction);
        joinSplit(grid);
        projectWave<Member>(a.query,maps.a[2],maps.query,rows,ring,ready,a.bank,grid,tables,maps.pairedQuery);
        grid.sync();
        if constexpr (Member == IngressMember::HopperBF16)
        {
            if (a.queryOwner == QueryFinishOwner::CountedWarp && a.queryFinish.headDim == 512 &&
                a.queryFinish.rope.ropeDim == 64)
            {
                constexpr auto warps = counted_query::kWarpsPerCTA;
                const auto first = blockIdx.x * warps + threadIdx.x / 32u;
                for (auto task = first; task < rows * static_cast<unsigned>(a.queryFinish.heads);
                    task += gridDim.x * warps)
                    counted_query::publishHead512Rotary64(a.queryFinish, task);
                // The joined K32 reader and this head finisher share one cold
                // shape contract. Keeping larger unused Hadamard planes live here
                // would spill into the following cooperative scoring phase.
                if constexpr (Region == IngressRegion::JoinedIndexed)
                {
                    if (a.indexFinish.headDim != 128 || a.indexFinish.heads != 64 || a.indexerArithmetic != IndexerArithmetic::Exact)
                        cuda_detail::invalidDeviceState();
                    counted_index_query::publishHeads<128>(a.indexFinish, rows * 64u);
                }
                else if constexpr (Region == IngressRegion::Separate)
                    counted_index_query::publish(a.indexFinish, rows * static_cast<unsigned>(a.indexFinish.heads),
                        a.indexerArithmetic);
            }
            else if constexpr (Region == IngressRegion::Separate) finishIngressQueryHeads(a, rows, head);
            else cuda_detail::invalidDeviceState();
        }
    }
    commit();
}

template<IngressMember Member, class Operands = HopperIngressMaps, bool PackedQuery = false>
__global__ __launch_bounds__(Threads,Member == IngressMember::HopperBF16 ? 2 : 1) void countedAttentionIngressHopperKernel(
    const __grid_constant__ PrefillIngressArgs a, unsigned resident, const __grid_constant__ Operands operands)
{
    extern __shared__ __align__(1024) unsigned char storage[];
    countedIngressPhase<Member, Operands, PackedQuery>(a, resident, operands, storage);
}
} // namespace
} // namespace llaminar2::deepseek4::cuda::ingress
