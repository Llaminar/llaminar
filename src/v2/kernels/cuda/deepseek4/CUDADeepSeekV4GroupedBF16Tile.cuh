/** @file CUDADeepSeekV4GroupedBF16Tile.cuh
 * @brief Private warp-specialized tile, called only inside the resident post CTA.
 * One producer shares decoded B across two independently owned positive M panels.
 */
#pragma once

#include <cuda_bf16.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cstdint>

namespace llaminar2::grouped_bf16
{
using namespace cute;
inline constexpr int kRows = 64, kStageK = 64, kWG = 128;
inline constexpr int kThreads=3*kWG;
inline constexpr int kCols=256;
using Element = bfloat16_t;
using Atom = SM90::GMMA::Layout_K_SW64_Atom<Element>;
using ALayout = decltype(tile_to_shape(Atom{},Shape<Int<kRows>,Int<kStageK>>{}));
using BLayout = decltype(tile_to_shape(Atom{},Shape<Int<kCols>,Int<kStageK>>{}));
using Wgmma = SM90::GMMA::MMA_64x256x16_F32BF16BF16_SS<SM90::GMMA::Major::K,SM90::GMMA::Major::K>;

struct alignas(1024) Stage
{
    std::uint16_t a[2][kRows*kStageK];
    std::uint16_t b[kCols*kStageK];
    union {
        uint4 packed[2][kCols];
        // Collaborative decode loads B directly, so the expired packed region
        // is the exclusive lane-owned bank for eight exact FP32 C words.
        float cDuringDecode[2][8][kWG];
    };
    std::uint8_t exponent[2][kCols];
};
static_assert(sizeof(Stage)==58368);
struct Matrix { const std::uint8_t *packed, *exponent; };
struct Panel
{
    Matrix first, second;
    int groupRow, liveRows, column, n, k;
    const std::uint16_t *input;
    std::uint16_t *middle;
    union { const float *weights; const int *originalSlots; };
    union { float *output; unsigned liveSlots; };
    float operandLimit;
};
inline constexpr int kRoutedStages=2;
struct alignas(1024) Bank
{
    Stage stage[kRoutedStages];
    std::uint64_t ready[2], release[2];
};
static_assert(sizeof(Bank)>=kRoutedStages*sizeof(Stage) && sizeof(Bank)<=122880);

__device__ __forceinline__ unsigned sharedAddress(const void *p)
{
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void copySector(void *dst,const void *src,bool live=true)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::
        "r"(sharedAddress(dst)),"l"(src),"r"(live?16:0) : "memory");
}
__device__ __forceinline__ void barrierInit(std::uint64_t &barrier,unsigned arrivals)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sharedAddress(&barrier)),"r"(arrivals):"memory");
}
__device__ __forceinline__ void barrierInvalidate(std::uint64_t &barrier)
{
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(sharedAddress(&barrier)):"memory");
}
__device__ __forceinline__ void barrierArrive(std::uint64_t &barrier)
{
    asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(sharedAddress(&barrier)):"memory");
}
__device__ __forceinline__ void barrierWait(std::uint64_t &barrier,unsigned parity)
{
    const auto address=sharedAddress(&barrier);
    unsigned ready;
    do {
        asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p,[%1],%2; selp.u32 %0,1,0,p; }"
            :"=r"(ready):"r"(address),"r"(parity):"memory");
    } while (!ready);
}
__device__ __forceinline__ void wgJoin(unsigned id,unsigned participants=128u)
{
    asm volatile("bar.sync %0, %1;" ::"r"(id),"r"(participants):"memory");
}

/** @brief Amortize the exponent over all 32 E2M1 values of a native block. */
struct ExponentByteTable
{
    std::uint32_t low0, low1, high0, high1;

    __device__ __forceinline__ explicit ExponentByteTable(unsigned exponent)
    {
        const unsigned delta=exponent-2u, base=delta>>1u;
        const bool odd=delta&1u;
        low0=odd ? 0xc0800000u : 0x40008000u;
        low1=odd ? 0xc0804000u : 0x4000c080u;
        high0=(odd ? 0x01010100u : 0x01010000u)+base*0x01010100u;
        high1=(odd ? 0x02020202u : 0x02020101u)+base*0x01010101u;
    }

    /** @brief Decode four low and four high nibbles together, without repacking weights.
     * The magnitude nibbles are already byte selectors. Attach the signs to
     * the high bytes, then interleave even and odd results separately: x,y
     * belong to this K quartet and z,w to its partner 16 positions later.
     */
    __device__ __forceinline__ uint4 unpack8(std::uint32_t x) const
    {
        const auto signs = x << 4u;
        const auto select = x & 0x77777777u;
        const auto lo = __byte_perm(low0, low1, select);
        const auto hi = __byte_perm(high0, high1, select) | (__byte_perm(signs, x, 0x5140u) & 0x80808080u);
        const auto lo2 = __byte_perm(low0, low1, select >> 16u);
        const auto hi2 = __byte_perm(high0, high1, select >> 16u) | (__byte_perm(signs, x, 0x7362u) & 0x80808080u);
        return make_uint4(__byte_perm(lo, hi, 0x6240u), __byte_perm(lo2, hi2, 0x6240u),
                          __byte_perm(lo, hi, 0x7351u), __byte_perm(lo2, hi2, 0x7351u));
    }
};

template<bool GateUp>
__device__ __forceinline__ void produce(Bank &bank,const Panel &p,unsigned active,unsigned lane)
{
    constexpr int stripe=GateUp?kCols/2:kCols;
    constexpr unsigned producers=kWG;
    const int stages=p.k/kStageK;
    // Packed bytes have producer-only lifetime. They can refill the other
    // half while its *decoded* B/A are still live in a consumer WGMMA.
    const auto prefetchPacked=[&](int k) {
        if(k<stages)
        {
            auto &s=bank.stage[k&1u];
            for(unsigned i=lane;i<2*kCols;i+=producers)
            {
                const unsigned h=i/kCols,c=i%kCols;
                const auto *src=GateUp&&c>=stripe?p.second.packed:p.first.packed;
                const auto block=std::size_t(2*k+h)*p.n+p.column+c%stripe;
                copySector(&s.packed[h][c],src+16*block);
            }
            if(lane<2*kCols/16u)
            {
                const unsigned h=lane/(kCols/16u),c=(lane%(kCols/16u))*16u;
                const auto *src=GateUp&&c>=stripe?p.second.exponent:p.first.exponent;
                const auto block=std::size_t(2*k+h)*p.n+p.column+c%stripe;
                copySector(&s.exponent[h][c],src+block);
            }
        }
        // Empty final group lets wait_group 1 retire the final activation too.
        asm volatile("cp.async.commit_group;" :::"memory");
    };
    // Each producer warp touches 32 rows across both panels. Keep one
    // stable source token per lane and broadcast only for sector issue.
    unsigned token=0u;
    if constexpr (GateUp)
    {
        const unsigned inWarp=lane%32u;
        const unsigned relative=(inWarp/16u)*kRows+((inWarp%16u)/4u)*16u+
            (lane/32u)*4u+inWarp%4u;
        if (relative<static_cast<unsigned>(p.liveRows))
        {
            const int slot=p.originalSlots[p.groupRow+relative];
            if (slot<0 || static_cast<unsigned>(slot)>=p.liveSlots) __trap();
            token=static_cast<unsigned>(slot)/6u;
        }
    }
    prefetchPacked(0);
    const auto issue=[&](int k) {
        const unsigned slot=k&1u;
        if (k>=2) barrierWait(bank.release[slot],((k>>1)&1u)^1u);
        auto &s=bank.stage[slot];
        for (unsigned panel=0;panel<active;++panel)
        {
            auto a=make_tensor(make_smem_ptr(reinterpret_cast<Element *>(s.a[panel])),ALayout{});
            for (unsigned i=lane;i<kRows*kStageK/8;i+=producers)
            {
                const unsigned row=i/8u,x=(i%8u)*8u;
                const int relative=panel*kRows+row;
                const bool live=relative<p.liveRows;
                unsigned from=p.groupRow+(live?relative:0);
                if constexpr (GateUp)
                {
                    // Inactive lane sources resolve to row zero. The same
                    // producer warp owns all row offsets it broadcasts.
                    from=__shfl_sync(0xffffffffu,token,panel*16u+row/16u*4u+row%4u);
                }
                const auto *src=p.input+std::size_t(from)*p.k+k*kStageK+x;
                copySector(&a(row,x),src,live);
            }
        }
        asm volatile("cp.async.commit_group;" :::"memory");
    };
#pragma unroll 1
    for (int k=0;k<stages;++k)
    {
        const unsigned slot=k&1u;
        auto &s=bank.stage[slot];
        asm volatile("cp.async.wait_group 0;" :::"memory");
        wgJoin(1,producers); // Other lanes wrote our exponents.
        issue(k); // A only, with the original decoded-bank release predicate.
        prefetchPacked(k+1);
        auto b=make_tensor(make_smem_ptr(reinterpret_cast<Element *>(s.b)),BLayout{});
#pragma unroll 1
        for (unsigned i=lane;i<2*kCols;i+=producers)
        {
            const unsigned h=i/kCols,c=i%kCols;
            const auto exponent=s.exponent[h][c];
            if (exponent==1u || exponent>252u) __trap();
            if (!exponent)
            {
                const auto zero=make_uint4(0,0,0,0);
#pragma unroll
                for(unsigned quad=0;quad<4;++quad) *reinterpret_cast<uint4 *>(&b(c,h*32u+quad*8u))=zero;
                continue;
            }
            const ExponentByteTable table(exponent);
            const auto packed = s.packed[h][c];
            const auto x = table.unpack8(packed.x), y = table.unpack8(packed.y);
            *reinterpret_cast<uint4 *>(&b(c,h*32u)) = make_uint4(x.x,x.y,y.x,y.y);
            *reinterpret_cast<uint4 *>(&b(c,h*32u+16u)) = make_uint4(x.z,x.w,y.z,y.w);
            const auto z = table.unpack8(packed.z), w = table.unpack8(packed.w);
            *reinterpret_cast<uint4 *>(&b(c,h*32u+8u)) = make_uint4(z.x,z.y,w.x,w.y);
            *reinterpret_cast<uint4 *>(&b(c,h*32u+24u)) = make_uint4(z.z,z.w,w.z,w.w);
        }
        asm volatile("cp.async.wait_group 1;" :::"memory"); // A(k) complete, packed(k+1) may remain in flight.
        // The WGMMA operand reader uses the async proxy for generic B stores.
        asm volatile("fence.proxy.async.shared::cta;" :::"memory");
        wgJoin(1,producers);
        if (!lane) barrierArrive(bank.ready[slot]);
    }
    asm volatile("cp.async.wait_group 0;" :::"memory");
}

/** @brief FP32 C accumulator stays local and is written once after every K slot retires. */
template<bool GateUp,class ThreadMma,class Fragment,class SwiGLU>
__device__ __forceinline__ void publishFragment(const ThreadMma &thr,const Fragment &acc,const Panel &p,unsigned panel,SwiGLU swiglu)
{
    const auto where=thr.partition_C(make_identity_tensor(Shape<Int<kRows>,Int<kCols>>{}));
#pragma unroll
    for (int i=0;i<(GateUp?64:128);++i)
    {
        const auto [r,c]=where(i);
        const int row=panel*kRows+int(r);
        if (row<p.liveRows)
        {
            const int group=p.groupRow+row;
            const auto index=std::size_t(group)*p.n+p.column+int(c);
            if constexpr(GateUp) p.middle[index]=__bfloat16_as_ushort(__float2bfloat16_rn(swiglu(acc(i),acc(i+64),p.operandLimit)));
            else p.output[index]=__fmul_rn(p.weights[group],acc(i));
        }
    }
}

template<class Mma,class ThreadMma,class Fragment>
__device__ __forceinline__ void commitFour(const Mma &mma,const ThreadMma &thr,Fragment &acc,Stage &s,unsigned panel)
{
    auto a=make_tensor(make_smem_ptr(reinterpret_cast<Element *>(s.a[panel])),ALayout{});
    auto b=make_tensor(make_smem_ptr(reinterpret_cast<Element *>(s.b)),BLayout{});
    const auto fa=thr.make_fragment_A(thr.partition_A(a));
    const auto fb=thr.make_fragment_B(thr.partition_B(b));
    warpgroup_fence_operand(acc);
    warpgroup_arrive();
    cute::gemm(mma,fa(_,_,_0{}),fb(_,_,_0{}),acc);
    cute::gemm(mma,fa(_,_,_1{}),fb(_,_,_1{}),acc);
    cute::gemm(mma,fa(_,_,_2{}),fb(_,_,_2{}),acc);
    cute::gemm(mma,fa(_,_,_3{}),fb(_,_,_3{}),acc);
    warpgroup_commit_batch();
}

template<class Fragment>
__device__ __forceinline__ void retireFour(Fragment &acc)
{
    warpgroup_wait<0>();
    warpgroup_fence_operand(acc);
}

template<class Mma,class ThreadMma,class Fragment>
__device__ __forceinline__ void issueFour(const Mma &mma,const ThreadMma &thr,Fragment &acc,Stage &s,unsigned panel)
{
    commitFour(mma,thr,acc,s,panel);
    retireFour(acc);
}

/** @brief The physical output owner holds FP32 C across every ascending K16. */
template<bool GateUp,class SwiGLU>
__device__ __forceinline__ void consume(Bank &bank,const Panel &p,unsigned panel,unsigned lane,SwiGLU swiglu)
{
    const auto mma=make_tiled_mma(Wgmma{});
    const auto thr=mma.get_slice(lane);
    auto acc=partition_fragment_C(mma,Shape<Int<kRows>,Int<kCols>>{});
    static_assert(size(acc)==128);
    clear(acc);
#pragma unroll 1
    for (int k=0;k<p.k/kStageK;++k)
    {
        const unsigned slot=k&1u;
        barrierWait(bank.ready[slot],(k>>1)&1u);
        issueFour(mma,thr,acc,bank.stage[slot],panel);
        wgJoin(panel+2u);
        if (!lane) barrierArrive(bank.release[slot]);
    }
    publishFragment<GateUp>(thr,acc,p,panel,swiglu);
}



template<bool GateUp,class SwiGLU>
__device__ __forceinline__ void project(Bank &bank,const Panel &p,SwiGLU swiglu)
{
    const unsigned active=p.liveRows>kRows?2:1, wg=threadIdx.x/kWG, lane=threadIdx.x%kWG;
    if (threadIdx.x==0u)
    {
        if (p.liveRows<=0 || p.liveRows>2*kRows || p.k<=0 || p.k%kStageK) __trap();
        for (unsigned slot=0;slot<2;++slot)
        {
            barrierInit(bank.ready[slot],1);
            barrierInit(bank.release[slot],active);
        }
    }
    __syncthreads();
    if (wg==0u) produce<GateUp>(bank,p,active,lane);
    else if (wg<=active) consume<GateUp>(bank,p,wg-1u,lane,swiglu);
    // Producer has drained cp.async and each consumer has drained WGMMA,
    // arrived at its last release, and retired the output epilogue.
    __syncthreads();
    if (threadIdx.x==0u)
    {
        // The last ready phase was observed by consumers. A release-only
        // terminal phase needs no wait: all arrivals have returned, and no
        // thread can arrive again before this object is destroyed/recreated.
        // A slot that was initialized but never used is invalidated as well.
        #pragma unroll
        for (unsigned slot=0;slot<2;++slot)
        {
            barrierInvalidate(bank.ready[slot]);
            barrierInvalidate(bank.release[slot]);
        }
    }
    __syncthreads(); // Publish destruction before reinit or any phase overlay.
}
} // namespace llaminar2::grouped_bf16
