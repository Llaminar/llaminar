/** @file CUDADeepSeekV4GroupedBF16Tile.cuh
 * @brief Resident routed E4M3 tile with BF16 intermediate and compact Down publication.
 * Up to three M64 panels share each decoded K128 weight tile.
 */
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cstdint>
#include "kernels/common/DeviceSwiGLUNumericalContract.h"
#include "tensors/MXFP4E4M3Operand.h"

namespace llaminar2::grouped_bf16
{
using namespace cute;
inline constexpr int kRows = 64, kStageK = 128, kWG = 128;
inline constexpr int kThreads=3*kWG;
inline constexpr int kCols=256;
inline constexpr int kPanels=3; ///< Live row panels per task.
inline constexpr unsigned kParkBytes=64u*256u*4u;
using Element = float_e4m3_t;
inline constexpr unsigned kMinExponent = mxfp4::E4M3Operand::minExponent;
inline constexpr unsigned kExponentSpan = mxfp4::E4M3Operand::maxExponent - kMinExponent + 1u;
using Atom = SM90::GMMA::Layout_K_SW128_Atom<Element>; // a 128-byte K128 row is one TMA swizzle span
using ALayout = decltype(tile_to_shape(Atom{},Shape<Int<kRows>,Int<kStageK>>{}));
using BLayout = decltype(tile_to_shape(Atom{},Shape<Int<kCols>,Int<kStageK>>{}));
using Wgmma = SM90::GMMA::MMA_64x256x32_F32E4M3E4M3_SS_TN<>;

struct alignas(1024) Stage
{
    std::uint8_t a[kPanels][kRows*kStageK];
    std::uint8_t b[kCols*kStageK];
    uint4 packed[4][kCols];
    std::uint8_t exponent[4][kCols];
};
static_assert(sizeof(Stage)>=kRows*128*sizeof(float));
struct Matrix { const std::uint8_t *packed, *exponent; };
struct Panel
{
    Matrix first, second;
    int groupRow, liveRows, column, n, k;
    const float *gateScales; ///< GateUp: one power-of-two scale per grouped input row.
    std::uint16_t *middle; ///< Down reads K codes then a float scale at byte K of each BF16 slot.
    const float *weights; ///< Down: router weights in stable grouped order.
    float *output; ///< Down: compact BF16 result in the leading half of the FP32 allocation.
    float operandLimit;
};
inline constexpr int kRoutedStages=2;
struct alignas(1024) Bank
{
    union { Stage stage[kRoutedStages]; std::uint8_t park[kPanels][kParkBytes]; }; ///< park: epilogue tiles, after the last reader
    float rowScale[kPanels*kRows]; ///< This ticket's activation row scales (dead rows: 0).
    std::uint64_t arrived[kRoutedStages]; ///< one transaction barrier per stage slot.
    std::uint64_t source[5]; ///< First packed/exponent, second packed/exponent, activation map.
    std::uint64_t packedArrived[kRoutedStages]; ///< packed weights and exponents of a stage slot.
    Panel panel; ///< This ticket's description. The stage loop reads it from here, so that no thread carries it beside its accumulator.
};
static_assert(sizeof(Bank)>=kRoutedStages*sizeof(Stage) && sizeof(Bank)<=200704);

__device__ __forceinline__ unsigned sharedAddress(const void *p)
{
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void barrierInit(std::uint64_t &barrier,unsigned arrivals)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(sharedAddress(&barrier)),"r"(arrivals):"memory");
}
__device__ __forceinline__ void barrierInvalidate(std::uint64_t &barrier)
{
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(sharedAddress(&barrier)):"memory");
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

/** @brief Exact E2M1*2^(e-127) -> E4M3 with the common factor 2^(kMinExponent-122) removed. */
struct ExponentByteTable
{
    std::uint32_t t0, t1;
    __device__ __forceinline__ explicit ExponentByteTable(unsigned exponent)
    {
        const unsigned d=exponent-kMinExponent;
        t0=0x14100800u+d*0x08080800u;
        t1=0x24201c18u+d*0x08080808u;
    }
    /** @brief Four packed bytes: low nibbles are K, high nibbles K+16. */
    __device__ __forceinline__ uint2 unpack8(std::uint32_t x) const
    {
        const auto select=x&0x77777777u;
        const auto p01=__byte_perm(t0,t1,select), p23=__byte_perm(t0,t1,select>>16u);
        return make_uint2(__byte_perm(p01,p23,0x6420u)|((x<<4u)&0x80808080u),
                          __byte_perm(p01,p23,0x7531u)|(x&0x80808080u));
    }
};
inline constexpr float kWeightUnit = mxfp4::E4M3Operand::weightUnit; // 2^(kMinExponent-122)
static_assert(kMinExponent==117u);

/** @brief Scale each Down fragment, apply its route weight, round to BF16 and park the pairs as [kRows][32 groups of 16 bytes].
 * CLayout_64x256 maps value i of lane l to row 16*(l/32)+(l%32)/4+8*((i>>1)&1),
 * column 2*(l%4)+(i&1)+8*(i>>2). Each lane owns adjacent column pairs. */
template<class Fragment>
__device__ __forceinline__ void parkDown(Fragment &acc,const Panel &p,unsigned panel,
    unsigned lane,void *scratch)
{
    {
        const unsigned at=sharedAddress(scratch)-panel*kParkBytes+static_cast<unsigned>(__builtin_offsetof(Bank,rowScale))
            +(panel*kRows+16u*(lane/32u)+(lane%32u)/4u)*4u;
#pragma unroll
        for (int v=0;v<2;++v)
        {
            float unit;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(unit) : "r"(at+32u*unsigned(v)) : "memory");
            unit=__fmul_rn(unit,kWeightUnit);
#pragma unroll
            for (int j=0;j<64;++j) { const int i=(j&1)+2*v+4*(j>>1); acc(i)=__fmul_rn(acc(i),unit); }
        }
    }
    {
        if (reinterpret_cast<std::uintptr_t>(p.output)&15u) __trap();
#pragma unroll
        for (int v=0;v<2;++v)
        {
            const int row=static_cast<int>(panel*kRows+16u*(lane/32u)+(lane%32u)/4u)+8*v;
            if (row<p.liveRows)
            {
                const float w=p.weights[p.groupRow+row];
                // Eight rows of one store instruction start at the same bank: 16-byte group ^ (row & 7) moves them apart.
                const unsigned r=static_cast<unsigned>(row)-panel*kRows,at=sharedAddress(scratch)+r*512u+((r&7u)<<4u)+4u*(lane%4u);
#pragma unroll
                for (int j=0;j<32;++j)
                {
                    const int i=4*j+2*v; // 0..127
                    {
                        unsigned word; asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(word) : "f"(__fmul_rn(w,acc(i+1))),"f"(__fmul_rn(w,acc(i))));
                        asm volatile("st.shared.u32 [%0], %1;" :: "r"(at^(static_cast<unsigned>(j)<<4u)),"r"(word) : "memory"); // columns 8j + 2 (lane % 4)
                    }
                }
            }
        }
    }
}


/** @brief The cross-backend SwiGLU contract for eight values in lockstep, with the bits of swigluValue() for every input.
 * -|gate| is never positive, so expNonPositive() needs no case for that. Adding 1.5 * 2^23 rounded up leaves ceil(t) in the low bits: the
 * integer and its float without the two conversions, which run at an eighth of the rate of an addition. */
__device__ __forceinline__ void swigluContract8(float *g,float *u,float limit,float *out)
{
    using namespace llaminar2::device_fp32_contract;
    constexpr int B=8;
    constexpr float kInteger=12582912.0f;
    float x[B],r[B],q[B],poly[B],e[B];
#pragma unroll
    for (int j=0;j<B;++j) { llaminar2::device_swiglu_contract::clampOperands(g[j],u[j],limit); x[j]=__uint_as_float(__float_as_uint(g[j])|0x80000000u); }
#pragma unroll
    for (int j=0;j<B;++j) { const float t=add(multiply(x[j],0x1.715476p+0f),-0.5f); asm("add.rp.f32 %0,%1,%2;" : "=f"(q[j]) : "f"(t),"f"(kInteger)); }
#pragma unroll
    for (int j=0;j<B;++j) { const float n=subtract(kInteger,q[j]); r[j]=fusedMultiplyAdd(n,0x1.62e400p-1f,x[j]); r[j]=fusedMultiplyAdd(n,0x1.7f7d1cp-20f,r[j]); }
#pragma unroll
    for (int j=0;j<B;++j) poly[j]=fusedMultiplyAdd(0x1.a01a02p-16f,r[j],0x1.a01a02p-13f);
#pragma unroll
    for (int j=0;j<B;++j) poly[j]=fusedMultiplyAdd(poly[j],r[j],0x1.6c16c2p-10f);
#pragma unroll
    for (int j=0;j<B;++j) poly[j]=fusedMultiplyAdd(poly[j],r[j],0x1.111112p-7f);
#pragma unroll
    for (int j=0;j<B;++j) poly[j]=fusedMultiplyAdd(poly[j],r[j],0x1.555556p-5f);
#pragma unroll
    for (int j=0;j<B;++j) poly[j]=fusedMultiplyAdd(poly[j],r[j],0x1.555556p-3f);
#pragma unroll
    for (int j=0;j<B;++j) poly[j]=fusedMultiplyAdd(poly[j],r[j],0x1.000000p-1f);
#pragma unroll
    for (int j=0;j<B;++j) poly[j]=fusedMultiplyAdd(poly[j],r[j],1.0f);
#pragma unroll
    for (int j=0;j<B;++j) poly[j]=fusedMultiplyAdd(poly[j],r[j],1.0f);
#pragma unroll
    for (int j=0;j<B;++j) { const float v=multiply(poly[j],floatFromBits((__float_as_uint(q[j])<<23u)+0x3f800000u)); e[j]=x[j]<=-87.0f?0.0f:v; }
    float d[B],rc[B];
#pragma unroll
    for (int j=0;j<B;++j) { d[j]=add(1.0f,e[j]); rc[j]=0.75f; }
#pragma unroll
    for (int iteration=0;iteration<5;++iteration)
    {
        float correction[B];
#pragma unroll
        for (int j=0;j<B;++j) correction[j]=subtract(2.0f,multiply(d[j],rc[j]));
#pragma unroll
        for (int j=0;j<B;++j) rc[j]=multiply(rc[j],correction[j]);
    }
#pragma unroll
    for (int j=0;j<B;++j) out[j]=multiply(multiply(g[j],g[j]>=0.0f?rc[j]:multiply(e[j],rc[j])),u[j]);
}

/** @brief Consumers: scale the accumulator and park it as the FP32 tile [kRows][256] of this panel. */
template<class Fragment>
__device__ __forceinline__ void parkFragment(Fragment &acc,unsigned panel,unsigned lane,void *scratch)
{
    const unsigned row0=16u*(lane/32u)+(lane%32u)/4u;
    {
        const unsigned at=sharedAddress(scratch)-panel*kParkBytes+static_cast<unsigned>(__builtin_offsetof(Bank,rowScale))
            +(panel*kRows+row0)*4u;
#pragma unroll
        for (int v=0;v<2;++v)
        {
            float unit;
            asm volatile("ld.shared.f32 %0, [%1];" : "=f"(unit) : "r"(at+32u*unsigned(v)) : "memory");
            unit=__fmul_rn(unit,kWeightUnit);
#pragma unroll
            for (int j=0;j<64;++j) { const int i=(j&1)+2*v+4*(j>>1); acc(i)=__fmul_rn(acc(i),unit); }
        }
    }
    // One store instruction covers eight rows. Rows start at the same bank, so the 32-byte column groups of neighbouring rows are moved
    // apart (group index ^ (row & 3), halves of a group swapped in odd rows). The group index only changes in its two low bits: four addresses per lane, every other offset is an immediate.
    const unsigned mine=sharedAddress(scratch)+row0*static_cast<unsigned>(kCols)*4u+((8u*(lane%4u))^((row0&1u)<<4u));
    unsigned group[4];
#pragma unroll
    for (unsigned g=0;g<4u;++g) group[g]=mine+((g^(row0&3u))<<5u);
#pragma unroll
    for (int i=0;i<128;i+=2)
        asm volatile("st.shared.v2.f32 [%0], {%1,%2};" :: "r"(group[(i>>2)&3]+unsigned(((i>>1)&1)*8*kCols*4+(i>>4)*128)),"f"(acc(i)),"f"(acc(i+1)) : "memory");
}

/** @brief Every warp: one (row, eight gate columns) at a time from the parked tiles to the BF16 middle plane. */
__device__ __forceinline__ void publishSwiGLU(Bank &bank,const Panel &p,unsigned active)
{
    if (reinterpret_cast<std::uintptr_t>(p.middle)&15u) __trap();
#pragma unroll 1
    for (unsigned v=threadIdx.x;v<active*kRows*16u;v+=kThreads)
    {
        const unsigned panel=v/(kRows*16u),r=(v/16u)%kRows,c=(v%16u)*8u;
        const int row=static_cast<int>(panel*kRows+r);
        if (row>=p.liveRows) continue;
        // parkFragment()'s layout: 32-byte group index ^ (row & 3), and the two halves of a group swapped in odd rows.
        const unsigned at=sharedAddress(bank.park[panel])+r*static_cast<unsigned>(kCols)*4u+(((c>>3u)^(r&3u))<<5u),low=(r&1u)<<4u;
        float4 g0,g1,u0,u1;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(g0.x),"=f"(g0.y),"=f"(g0.z),"=f"(g0.w) : "r"(at+low) : "memory");
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(g1.x),"=f"(g1.y),"=f"(g1.z),"=f"(g1.w) : "r"(at+(low^16u)) : "memory");
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u0.x),"=f"(u0.y),"=f"(u0.z),"=f"(u0.w) : "r"(at+low+512u) : "memory");
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u1.x),"=f"(u1.y),"=f"(u1.z),"=f"(u1.w) : "r"(at+(low^16u)+512u) : "memory");
        float g[8]={g0.x,g0.y,g0.z,g0.w,g1.x,g1.y,g1.z,g1.w},u[8]={u0.x,u0.y,u0.z,u0.w,u1.x,u1.y,u1.z,u1.w},out[8];
        swigluContract8(g,u,p.operandLimit,out);
        const auto pack=[](float lo,float hi) { unsigned word; asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(word) : "f"(hi),"f"(lo)); return word; };
        *reinterpret_cast<uint4 *>(p.middle+std::size_t(p.groupRow+row)*p.n+p.column+c)=
            make_uint4(pack(out[0],out[1]),pack(out[2],out[3]),pack(out[4],out[5]),pack(out[6],out[7]));
    }
}


__device__ __forceinline__ std::uint64_t sourceWord(Bank &bank,unsigned i)
{
    std::uint64_t v;
    asm volatile("ld.shared.u64 %0, [%1];" : "=l"(v) : "r"(sharedAddress(&bank.source[i])) : "memory");
    return v;
}
/** @brief Request the activations of stage @p a and the packed weights of stage @p b, one transaction per thread of the last warpgroup.
 * A stage outside of the ticket requests nothing. The copy engine holds up whoever issues for about a third of a stage, however many warps
 * share the requests. The last warpgroup expands one word per thread less than the others, so it can wait while they expand.
 * Both barriers expect one arrival that carries every byte, so a phase cannot complete before all of its transactions have, whichever
 * thread issues first. */
template<bool GateUp>
__device__ __forceinline__ void requestLoads(Bank &bank,const Panel &p,int a,int b,int stages,unsigned active)
{
    constexpr unsigned kWarps=kWG/32u,kFirst=kThreads-kWG;
    if (threadIdx.x<kFirst) return;
    constexpr int stripe=GateUp?kCols/2:kCols;
    constexpr unsigned stripes=static_cast<unsigned>(kCols/stripe),bulks=8u*stripes,panels=static_cast<unsigned>(kPanels);
    const unsigned u=(threadIdx.x%32u)*kWarps+(threadIdx.x-kFirst)/32u;
    if (u>=panels+bulks) return;
    if (u<panels)
    {
        if (a>=stages) return;
        const unsigned barrier=sharedAddress(&bank.arrived[a&1]);
        if (u==0u) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(barrier),"r"(active*kRows*kStageK) : "memory");
        if (u<active)
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];"
                :: "r"(sharedAddress(bank.stage[a&1].a[u])),"l"(sourceWord(bank,4u)),"r"(barrier),"r"(a*kStageK),"r"(p.groupRow+static_cast<int>(u*kRows)) : "memory");
        return;
    }
    if (b>=stages) return;
    auto &s=bank.stage[b&1];
    const unsigned barrier=sharedAddress(&bank.packedArrived[b&1]),t=u-panels;
    if (!t) asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(barrier),"r"(4u*kCols*17u) : "memory");
    // Plane 0 holds 16 bytes per block and plane 1 holds one: one copy instruction with computed operands serves both.
    const unsigned h=t&3u,half=(t>>2u)%stripes,plane=t/(4u*stripes),c=half*static_cast<unsigned>(stripe);
    const auto block=std::size_t(4*b+h)*p.n+p.column;
    const unsigned to=plane?sharedAddress(&s.exponent[h][c]):sharedAddress(&s.packed[h][c]);
    const std::uint64_t from=sourceWord(bank,(GateUp?half*2u:0u)+plane)+(plane?block:16u*block);
    const unsigned bytes=static_cast<unsigned>(stripe)*(plane?1u:16u);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %3, [%2];" :: "r"(to),"l"(from),"r"(barrier),"r"(bytes) : "memory");
}

/** @brief Expand this stage's packed MXFP4 bytes into the shared E4M3 B tile.
 * Code 0 maps to 0 under every exponent, so signed zero blocks with an exponent outside of the exact window need no path of their own: they
 * become signed zeros, which leave an accumulator that starts at +0 unchanged. Any other code under such an exponent traps. */
__device__ __forceinline__ void decodeStage(Stage &s)
{
    static_assert(kStageK==128 && sizeof(Element)==1);
    const unsigned base=sharedAddress(&s);
#pragma unroll 1
    for (unsigned i=threadIdx.x;i<4u*kCols;i+=kThreads)
    {
        // packed and exponent are contiguous over the four block rows; both loads start together.
        uint4 v; unsigned e;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "r"(base+i*16u+static_cast<unsigned>(__builtin_offsetof(Stage,packed))) : "memory");
        asm volatile("ld.shared.u8 %0, [%1];" : "=r"(e) : "r"(base+i+static_cast<unsigned>(__builtin_offsetof(Stage,exponent))) : "memory");
        // SW128: the 16-byte chunk index of a 128-byte row is xored with the row index & 7.
        const unsigned c=i%kCols,row=base+static_cast<unsigned>(__builtin_offsetof(Stage,b))+c*128u,at=((i/kCols)*2u)^(c&7u);
        const unsigned d=e-kMinExponent;
        if (d>=kExponentSpan && ((v.x|v.y|v.z|v.w)&0x77777777u)) __trap();
        const ExponentByteTable table(e);
        const auto x=table.unpack8(v.x),y=table.unpack8(v.y),z=table.unpack8(v.z),w=table.unpack8(v.w);
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(row+at*16u),"r"(x.x),"r"(y.x),"r"(z.x),"r"(w.x) : "memory");
        asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(row+(at^1u)*16u),"r"(x.y),"r"(y.y),"r"(z.y),"r"(w.y) : "memory");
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

/** @brief Every warp: one parked Down row at a time to the compact BF16 rows [slot][n], 16 bytes per lane, 512 adjacent bytes per warp. */
__device__ __forceinline__ void publishDownRows(Bank &bank,const Panel &p,unsigned active)
{
    const unsigned lane=threadIdx.x%32u;
#pragma unroll 1
    for (unsigned row=threadIdx.x/32u;row<active*kRows;row+=kThreads/32u)
    {
        if (static_cast<int>(row)>=p.liveRows) break;
        const unsigned r=row%kRows;
        uint4 v;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w)
            : "r"(sharedAddress(bank.park[row/kRows])+r*512u+((lane^(r&7u))<<4u)) : "memory");
        *reinterpret_cast<uint4 *>(reinterpret_cast<std::uint16_t *>(p.output)+std::size_t(p.groupRow+static_cast<int>(row))*p.n+p.column+8u*lane)=v;
    }
}

template<bool GateUp,bool Consumer>
__device__ __forceinline__ void runStages(Bank &bank,const Panel &p,unsigned active,unsigned panel,unsigned lane,int stages)
{
    const auto mma=make_tiled_mma(Wgmma{});
    const auto thr=mma.get_slice(lane);
    auto acc=partition_fragment_C(mma,Shape<Int<kRows>,Int<kCols>>{});
    static_assert(size(acc)==128);
    clear(acc);
#pragma unroll 1
    for (int k=0;k<stages;++k)
    {
        auto &s=bank.stage[k&1];
        barrierWait(bank.packedArrived[k&1],static_cast<unsigned>(k>>1)&1u); // every decoder: issued two stages ahead
        decodeStage(s);
        if constexpr (Consumer) { if (k) retireFour(acc); }
        asm volatile("cp.async.wait_group 0;" :::"memory");
        if (threadIdx.x==0u) barrierWait(bank.arrived[k&1],static_cast<unsigned>(k>>1)&1u);
        asm volatile("fence.proxy.async.shared::cta;" :::"memory");
        __syncthreads();
        if constexpr (Consumer) commitFour(mma,thr,acc,s,panel);
        requestLoads<GateUp>(bank,p,k+1,k+2,stages,active);
        asm volatile("cp.async.commit_group;" :::"memory");
    }
    if constexpr (Consumer) retireFour(acc);
    asm volatile("cp.async.wait_group 0;" :::"memory");
    __syncthreads(); // Every WGMMA reader of both stages has retired; the bank is epilogue scratch.
    static_assert(sizeof(Stage)>=kRows*128*sizeof(float));
    if constexpr (GateUp)
    {
        // Park, join, then every warp evaluates the contract eight outputs at a time.
        if constexpr (Consumer) parkFragment(acc,panel,lane,bank.park[panel]);
        __syncthreads();
        const Panel ticket=p;
        publishSwiGLU(bank,ticket,active);
    }
    else
    {
        if constexpr (Consumer) parkDown(acc,p,panel,lane,bank.park[panel]);
        __syncthreads();
        const Panel ticket=p;
        publishDownRows(bank,ticket,active);
    }
    __syncthreads();
}

/** @brief One ticket. Stage k's WGMMA batch is in flight while every warp produces stage k+1.
 * Slot ownership per iteration k (slot = k & 1):
 *   decode B(k)        writes slot k; the batch in flight (k-1) reads the other slot.
 *   join               B(k), A(k), packed(k+1) visible; batch k-1 retired by its owners before they arrive.
 *   issue batch k      reads slot k.
 *   request A(k+1)     writes slot k+1, whose last reader (batch k-1) retired before the join.
 *   request packed(k+2) writes slot k's packed bytes, whose only reader (decode k) finished before the join. */
template<bool GateUp>
__device__ __forceinline__ void project(Bank &bank,const Panel &p)
{
    const unsigned active=static_cast<unsigned>(p.liveRows+kRows-1)/kRows, wg=threadIdx.x/kWG, lane=threadIdx.x%kWG;
    // Warpgroup w consumes panel (w+2)%3: panels 0 and 1 stay with warpgroups 1 and 2, the first warpgroup takes
    // the third panel when it is live and is the free decoder otherwise. The panel stays a function of the thread
    // index alone (no extra live register beside the 128-value accumulator).
    const unsigned panel=(wg+2u)%3u;
    const bool consumer=panel<active;
    const int stages=p.k/kStageK;
    if (threadIdx.x==0u && (p.liveRows<=0 || p.liveRows>kPanels*kRows || p.k<=0 || p.k%kStageK)) __trap();
    if (threadIdx.x==0u)
    {
        bank.panel=p;
        bank.source[0]=reinterpret_cast<std::uint64_t>(p.first.packed);
        bank.source[1]=reinterpret_cast<std::uint64_t>(p.first.exponent);
        bank.source[2]=reinterpret_cast<std::uint64_t>(p.second.packed);
        bank.source[3]=reinterpret_cast<std::uint64_t>(p.second.exponent);
        // source[4] (the activation tensor map) is parked once per phase by the caller.
    }
    if (threadIdx.x<static_cast<unsigned>(kPanels*kRows))
    {
        float scale=0.0f;
        if (static_cast<int>(threadIdx.x)<p.liveRows)
        {
            const std::size_t row=static_cast<std::size_t>(p.groupRow)+threadIdx.x;
            if constexpr (GateUp) scale=p.gateScales[row];
            else scale=*reinterpret_cast<const float *>(reinterpret_cast<const std::uint8_t *>(p.middle)+row*2u*p.k+p.k);
        }
        bank.rowScale[threadIdx.x]=scale;
    }
    if (threadIdx.x==0u)
    {
        barrierInit(bank.packedArrived[0],1u); barrierInit(bank.packedArrived[1],1u);
        barrierInit(bank.arrived[0],1u); barrierInit(bank.arrived[1],1u);
        asm volatile("fence.mbarrier_init.release.cluster;" :::"memory");
    }
    __syncthreads(); // Barriers, sources and row scales.
    requestLoads<GateUp>(bank,p,0,0,stages,active);
    requestLoads<GateUp>(bank,p,stages,1,stages,active);
    asm volatile("cp.async.commit_group;" :::"memory");
    asm volatile("cp.async.wait_group 0;" :::"memory");
    __syncthreads();
    // Role-specialised loops: WGMMA must not sit on a divergent path (ptxas C7518 would serialise every batch).
    if (consumer) runStages<GateUp,true>(bank,bank.panel,active,panel,lane,stages);
    else runStages<GateUp,false>(bank,bank.panel,active,panel,lane,stages);
    if (threadIdx.x==0u) { barrierInvalidate(bank.arrived[0]); barrierInvalidate(bank.arrived[1]); }
    __syncthreads();
    if (threadIdx.x==0u) { barrierInvalidate(bank.packedArrived[0]); barrierInvalidate(bank.packedArrived[1]); }
    __syncthreads();
}
}
