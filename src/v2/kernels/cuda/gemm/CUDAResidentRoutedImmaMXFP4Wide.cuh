/**
 * @file CUDAResidentRoutedImmaMXFP4Wide.cuh
 * @brief Participant-local W128 MXFP4 stripe for the Hopper prefill post program.
 *
 * One activation fragment feeds four column fragments instead of two. Two
 * packed K128 stages and a shared ordered partition bank fit the existing
 * 70 KiB team admission; register totals or an out-of-line call to this
 * wide body exceed its production register budget. The narrow general
 * format tiles share the same team primitives and scratch ownership.
 */
#pragma once

#include "CUDAResidentRoutedImmaTeam.cuh"
#include "CUDANativeQuantisedDecodeCommon.cuh"
#include "kernels/common/DeviceNativeQuantisedContributionContract.h"
#include "kernels/common/MoEProjectionNumericalContract.h"
#include "tensors/MXFP4Format.h"

namespace llaminar2::cuda::moe::wide_routed_mxfp4
{
using namespace routed_imma_team;
namespace decode = ::llaminar2::cuda_native_quantised;
namespace scale = ::llaminar2::native_quantised_scale;
namespace q8 = ::llaminar2::device_q8_activation_contract;
using Matrix = DeviceNativeQuantisedMatrixDesc;

inline constexpr int kWideRows=64, kWideWidth=128, kWideChunk=4, kWideDepth=2;
inline constexpr int kGateReduction=4096, kDownReduction=1024;
inline constexpr int kPartCount=MoEProjectionNumericalContract::ordered_k_partitions;
struct alignas(16) WideStage
{
    uint32_t activation[kWideChunk][kWideRows*8];
    float activationScales[kWideChunk][kWideRows];
    uint32_t weights[kWideChunk][kWideWidth*4];
    alignas(16) uint8_t exponents[kWideChunk][kWideWidth];
};
struct alignas(16) WideBank
{
    int sourceRows[kWideRows];
    // Gate and Up exchange lane-owned totals here for the cross-warp
    // SwiGLU read. Down reuses this same bank after the grid join.
    float totals[kWideWidth*kWideRows];
    WideStage ring[kWideDepth];
};
static_assert(sizeof(WideBank)==68864);

/**
 * @brief Exact power-of-two weight-scale form of the canonical MXFP4 K32 fold.
 *
 * The canonical contribution is fadd(total, mul.rn(mul.rn(as, ws), float(d))),
 * with IEEE (non-FTZ) products and the translation unit's __fadd_rn total.
 * An MXFP4 weight scale ws is +0 or 2^(e-128). While as*ws is a normal
 * finite product it is exact, so mul.rn(as*ws, d) = mul.rn(as, d) * ws
 * exactly (power-of-two scaling commutes with RNE in the normal range), and
 * __fmaf_rn(mul.rn(as, d), ws, total) rounds the same exact sum once with
 * the same flush policy as __fadd_rn. Zero operands keep their signs:
 * +0*ws and as*(+-0) give the canonical signed zero addend.
 *
 * Admitted domain, proven per warp and staged chunk before the form is used:
 *  - exponent byte e is 0 or in [26, 223], i.e. ws is +0 or in [2^-102, 2^95];
 *  - activation scale as is +0 or in [2^-24, 65504] (the Q8 scale contract,
 *    zero-filled dead rows included).
 * Then as*ws >= 2^-126 is normal and |as*ws*d| < 65504*48768*2^95 < 2^127
 * stays finite for every MXFP4 K32 dot (|d| <= 32*127*12). Any other value
 * keeps the canonical fold for that warp and chunk; both forms publish the
 * same bytes, so the choice is invisible to every consumer.
 */
namespace pow2_fold
{
inline constexpr unsigned kLowestExponent=26, kHighestExponent=223;
inline constexpr uint32_t kLowestScaleBits=0x33800000u, kHighestScaleBits=0x477fe000u; // 2^-24, 65504

/** @return True when all four E8M0 bytes of @p word are inside the exact domain. */
__device__ __forceinline__ bool exponentsAdmitted(uint32_t word)
{
    bool ok=true;
#pragma unroll
    for(int i=0;i<4;++i)
    {
        const unsigned e=(word>>(8*i))&0xffu;
        ok&=e==0u || e-kLowestExponent<=kHighestExponent-kLowestExponent;
    }
    return ok;
}

/** @return True for +0 or a Q8 scale in [2^-24, 65504]; negatives, -0, NaN and infinities fail. */
__device__ __forceinline__ bool scaleAdmitted(float scale)
{
    const uint32_t bits=__float_as_uint(scale);
    return bits==0u || bits-kLowestScaleBits<=kHighestScaleBits-kLowestScaleBits;
}

/** @brief One K32 contribution: canonical fold, or its exact power-of-two form. */
template<bool Pow2>
__device__ __forceinline__ float fold(float total,int dot,float ws,float as)
{
    if constexpr(Pow2)
        return __fmaf_rn(device_fp32_contract::multiply(as,static_cast<float>(dot)),ws,total);
    else
        return __fadd_rn(total,device_native_quantised_contract::singleScaleBlock(dot,ws,as));
}
} // namespace pow2_fold

/**
 * @brief Consume one positive wide MXFP4 ticket in the enclosing captured kernel.
 * @details Each lane folds the canonical K32 dots, in ascending order, into
 * the same 16 partitions as the general tile. The fixed K extent makes
 * every Gate/Up chunk cover half a partition and every Down chunk cover
 * two complete partitions. A ragged column stripe publishes only full Q8
 * packets within the original column extent.
 */
template<bool Gate, bool PairedShared, class IO>
__device__ __forceinline__ void projectWideMXFP4(const IO &a, ResidentRoutedImmaTicket work, unsigned team)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    static_assert(sizeof(WideBank)<=kGeometry.teamScratchBytes);
    static_assert(kGeometry.rowCapacity==kWideRows);
    constexpr int K=Gate?kGateReduction:kDownReduction, Blocks=K/32, Chunks=Blocks/kWideChunk, PerPart=Blocks/kPartCount;
    constexpr int PartsPerChunk=kWideChunk>PerPart?kWideChunk/PerPart:1, KSteps=kWideChunk/PartsPerChunk;
    constexpr int NStripe=Gate?kWideWidth/2:kWideWidth, ColsPerWarp=kWideWidth/4, Mmas=ColsPerWarp/8;
    constexpr int RowGroups=kWideRows/16;
    const auto &first=[&]() -> const Matrix & {
        if constexpr(Gate) return a.gate[work.expert];
        else return a.down[work.expert];
    }();
    const auto &second=[&]() -> const Matrix & {
        if constexpr(Gate) return a.up[work.expert];
        else return first;
    }();
    const int n=a.columns,n0=work.column,live=work.liveRows;
    const auto check=[&](const Matrix &m) {
        return m.codebook_id==kNativeQuantisedMXFP4Codebook && m.payload && m.scales && m.n==n && m.k==K && m.blocks_per_row==Blocks;
    };
    if(!check(first) || (Gate&&!check(second)) || a.reduction!=K || a.parts!=kPartCount || n%32 ||
            live<=0 || live>kWideRows || n0<0 || n0>=n || n0%NStripe) __trap();
    auto &bank=*reinterpret_cast<WideBank *>(teamBank(team));
    const int tid=static_cast<int>(threadIdx.x)%kThreads,lane=tid%32,warp=tid/32;
    const int r0=lane/4,c0=warp*ColsPerWarp+2*(lane%4);
    const auto *const input=[&] {
        if constexpr(Gate) return a.hiddenCodes;
        else return a.swigluCodes;
    }();
    const auto *const scales=[&] {
        if constexpr(Gate) return a.hiddenScales;
        else return a.swigluScales;
    }();
    if(tid<kWideRows)
    {
        const int group=work.firstGroupedRow+tid;
        if constexpr(Gate) bank.sourceRows[tid]=tid<live?a.sourceRows.sourceRow(group):-1;
        else bank.sourceRows[tid]=tid<live?group:-1;
    }
    // Only the paired-shared parent has enough register headroom for
    // two activation fragments and lane-owned Down totals without spills.
    constexpr bool registerTotals=PairedShared && !Gate;
    if constexpr(!registerTotals)
    {
#pragma unroll 1
        for(int i=tid;i<kWideWidth*kWideRows;i+=kThreads) bank.totals[i]=0.0f;
    }
    join(team); // Source indices and ordered initial +0 are now published by this team.
    const auto prefetch=[&](WideStage &stage,int chunk) {
        if(chunk<Chunks)
        {
#pragma unroll 1
            for(int i=tid;i<kWideChunk*kWideRows*2;i+=kThreads)
            {
                const int k=i/(kWideRows*2),r=i/2%kWideRows,half=i%2,original=bank.sourceRows[r];
                const auto p=static_cast<std::size_t>(max(original,0))*K+(chunk*kWideChunk+k)*32+half*16;
                copyOperand<16>(stage.activation[k]+swizzled(r,half*4),input+p,original>=0);
            }
#pragma unroll 1
            for(int i=tid;i<kWideChunk*kWideRows;i+=kThreads)
            {
                const int k=i/kWideRows,r=i%kWideRows,original=bank.sourceRows[r];
                const auto p=static_cast<std::size_t>(max(original,0))*Blocks+chunk*kWideChunk+k;
                copyOperand<4>(stage.activationScales[k]+r,scales+p,original>=0);
            }
#pragma unroll 1
            for(int i=tid;i<kWideChunk*kWideWidth;i+=kThreads)
            {
                const int k=i/kWideWidth,c=i%kWideWidth, local=c%NStripe;
                const auto &m=Gate&&c>=NStripe?second:first;
                const bool valid=local<n-n0;
                const auto p=static_cast<std::size_t>(chunk*kWideChunk+k)*n+n0+(valid?local:0);
                copyOperand<16>(stage.weights[k]+c*4,m.payload+p*16,valid);
            }
            for(int i=tid;i<kWideChunk*kWideWidth/16;i+=kThreads)
            {
                const int k=i/(kWideWidth/16),c=(i%(kWideWidth/16))*16,local=c%NStripe;
                const auto &m=Gate&&c>=NStripe?second:first;
                const bool valid=local<n-n0;
                const auto p=static_cast<std::size_t>(chunk*kWideChunk+k)*n+n0+(valid?local:0);
                copyOperand<16>(stage.exponents[k]+c,static_cast<const uint8_t *>(m.scales)+p,valid);
            }
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
#pragma unroll 1
    for(int p=0;p<kWideDepth;++p) prefetch(bank.ring[p],p);
    // One register bank: unfinished partition or completed paired Down totals.
    float accum[RowGroups][Mmas][4]{};
    const auto totalWord=[&](int r,int j,int e) -> float & {
        return bank.totals[((r*Mmas+j)*4+e)*kThreads+tid];
    };
#pragma unroll 1
    for(int chunk=0;chunk<Chunks;++chunk)
    {
        asm volatile("cp.async.wait_group %0;" :: "n"(kWideDepth-1):"memory");
        join(team);
        auto &stage=bank.ring[chunk%kWideDepth];
        // This warp's whole chunk domain: its 4 x 32 exponent bytes and all
        // 4 x 64 staged activation scales, one shared word plus 8 scales per lane.
        static_assert(kWideChunk*ColsPerWarp==32*4 && kWideChunk*kWideRows==32*8);
        const bool pow2=[&] {
            bool ok=pow2_fold::exponentsAdmitted(
                reinterpret_cast<const uint32_t *>(stage.exponents[lane/8]+warp*ColsPerWarp)[lane%8]);
            const auto *s=reinterpret_cast<const float4 *>(&stage.activationScales[0][0])+2*lane;
#pragma unroll
            for(int h=0;h<2;++h)
            {
                const float4 v=s[h];
                ok&=pow2_fold::scaleAdmitted(v.x)&pow2_fold::scaleAdmitted(v.y)&
                    pow2_fold::scaleAdmitted(v.z)&pow2_fold::scaleAdmitted(v.w);
            }
            return __all_sync(0xffffffffu,ok);
        }();
        const auto body=[&]<bool Pow2>() {
        if constexpr(registerTotals)
        {
            // Exactly two K32 blocks form one ordered Down partition. Hold
            // both operand fragments, not a second tile of accumulators.
            // The output owner never changes lanes, so only the four local
            // components need a short-lived +0 partial at each boundary.
            static_assert(Blocks==2*kPartCount && KSteps==2 && PartsPerChunk*KSteps==kWideChunk);
#pragma unroll
            for(int p=0;p<PartsPerChunk;++p)
            {
                uint32_t av[KSteps][RowGroups][4];
                float as[KSteps][RowGroups][2];
#pragma unroll
                for(int q=0;q<KSteps;++q)
#pragma unroll
                    for(int r=0;r<RowGroups;++r)
                        if(r*16<live)
                        {
                            const int k=p*KSteps+q;
                            readA(av[q][r],stage.activation[k]+r*16*8,lane);
                            as[q][r][0]=stage.activationScales[k][r*16+r0];
                            as[q][r][1]=stage.activationScales[k][r*16+r0+8];
                        }
#pragma unroll
                for(int j=0;j<Mmas;++j)
                {
                    const int c=c0+j*8, index=warp*ColsPerWarp+j*8+lane/4;
                    uint32_t w0[KSteps],w1[KSteps];
                    float ws[KSteps][2];
#pragma unroll
                    for(int q=0;q<KSteps;++q)
                    {
                        const int k=p*KSteps+q;
                        decode::nibble_lut_decode_word<kNativeQuantisedMXFP4Codebook>(stage.weights[k][index*4+lane%4],w0[q],w1[q]);
                        const auto *exp=stage.exponents[k];
                        ws[q][0]=scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(exp[c]));
                        ws[q][1]=scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(exp[c+1]));
                    }
#pragma unroll
                    for(int r=0;r<RowGroups;++r)
                        if(r*16<live)
                        {
                            float part[4]{};
#pragma unroll
                            for(int q=0;q<KSteps;++q)
                            {
                                int dot[4]; multiply(dot,av[q][r],w0[q],w1[q]);
#pragma unroll
                                for(int e=0;e<4;++e)
                                {
                                    part[e]=pow2_fold::fold<Pow2>(part[e],dot[e],ws[q][e%2],as[q][r][e/2]);
                                }
                            }
#pragma unroll
                            for(int e=0;e<4;++e) accum[r][j][e]=__fadd_rn(accum[r][j][e],part[e]);
                        }
                }
            }
        }
        else
        {
#pragma unroll
        for(int p=0;p<PartsPerChunk;++p)
        {
            // Keep the next K32 payload in registers while decoding this one.
            // Never read beyond the current partition or across a ring join.
            const auto payload=[&](int k,int j) {
                const int index=warp*ColsPerWarp+j*8+lane/4;
                return stage.weights[k][index*4+lane%4];
            };
            uint32_t pending[Mmas];
#pragma unroll
            for(int j=0;j<Mmas;++j) pending[j]=payload(p*KSteps,j);
#pragma unroll 1
            for(int kk=0;kk<KSteps;++kk)
            {
                const int k=p*KSteps+kk;
                uint32_t current[Mmas];
#pragma unroll
                for(int j=0;j<Mmas;++j) {
                    current[j]=pending[j];
                    if(kk+1<KSteps) pending[j]=payload(k+1,j);
                }
                uint32_t av[RowGroups][4];
                float as[RowGroups][2];
#pragma unroll
                for(int r=0;r<RowGroups;++r)
                    if(r*16<live)
                    {
                        readA(av[r],stage.activation[k]+r*16*8,lane);
                        as[r][0]=stage.activationScales[k][r*16+r0];
                        as[r][1]=stage.activationScales[k][r*16+r0+8];
                    }
#pragma unroll
                for(int j=0;j<Mmas;++j)
                {
                    const int c=c0+j*8;
                    uint32_t w0,w1;
                    decode::nibble_lut_decode_word<kNativeQuantisedMXFP4Codebook>(current[j],w0,w1);
                    const auto *exp=stage.exponents[k];
                    const float s0=scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(exp[c]));
                    const float s1=scale::stagedNativeScale(mxfp4::powerOfTwoBF16Word(exp[c+1]));
#pragma unroll
                    for(int r=0;r<RowGroups;++r)
                        if(r*16<live)
                        {
                            int dot[4]; multiply(dot,av[r],w0,w1);
#pragma unroll
                            for(int e=0;e<4;++e)
                            {
                                accum[r][j][e]=pow2_fold::fold<Pow2>(accum[r][j][e],dot[e],e%2?s1:s0,as[r][e/2]);
                            }
                        }
                }
            }
            if(kWideChunk>=PerPart || (chunk+1)%(PerPart/kWideChunk?PerPart/kWideChunk:1)==0)
            {
#pragma unroll
                for(int r=0;r<RowGroups;++r)
#pragma unroll
                    for(int j=0;j<Mmas;++j)
#pragma unroll
                        for(int e=0;e<4;++e)
                        {
                            auto &total=totalWord(r,j,e);
                            total=__fadd_rn(total,accum[r][j][e]);
                            accum[r][j][e]=0.0f;
                        }
            }
        }
        }
        };
        if(pow2) body.template operator()<true>();
        else body.template operator()<false>();
        join(team);
        prefetch(stage,chunk+kWideDepth);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    if constexpr(!Gate)
    {
        // A lane owns two rows per group. Read each route weight once, before the first
        // possibly aliasing store, instead of once per published column.
        float rowWeight[RowGroups][2];
#pragma unroll
        for(int r=0;r<RowGroups;++r)
#pragma unroll
            for(int half=0;half<2;++half)
            {
                const int row=r*16+r0+8*half;
                rowWeight[r][half]=a.weights && row<live ? a.weights[work.firstGroupedRow+row] : 1.0f;
            }
#pragma unroll
        for(int r=0;r<RowGroups;++r)
#pragma unroll
            for(int j=0;j<Mmas;++j)
#pragma unroll
                for(int e=0;e<4;++e)
                {
                    const int row=r*16+r0+8*(e/2), c=c0+j*8+e%2;
                    if(row<live && n0+c<n)
                    {
                        const int group=work.firstGroupedRow+row;
                        auto value=registerTotals?accum[r][j][e]:totalWord(r,j,e);
                        if(a.weights) value=__fmul_rn(rowWeight[r][e/2],value);
                        a.output[static_cast<std::size_t>(group)*n+n0+c]=value;
                    }
                }
    }
    else
    {
        join(team); // All m16n8 lane owners finished the ordered projection folds.
        const auto readTotal=[&](int row,int column) {
            const int owner=32*(column/ColsPerWarp)+4*(row%8)+(column%8)/2;
            const int frag=((row/16)*Mmas+(column%ColsPerWarp)/8)*4+(row%16)/8*2+column%2;
            return bank.totals[frag*kThreads+owner];
        };
        const int packets=min(NStripe,n-n0)/32;
        for(int item=warp;item<live*packets;item+=kThreads/32)
        {
            const int row=item/packets,column=(item%packets)*32+lane;
            const auto v=device_swiglu_contract::swigluValue(readTotal(row,column),readTotal(row,NStripe+column),a.operandLimit);
            float peak=q8::maximumAbsoluteValue(v,0.0f);
#pragma unroll
            for(int delta=16;delta;delta>>=1)
                peak=q8::maximumAbsoluteValue(peak,__shfl_xor_sync(0xffffffffu,peak,delta));
            const auto s=q8::scale(peak);
            const auto out=static_cast<std::size_t>(work.firstGroupedRow+row)*n+n0+column;
            if(!lane) a.swigluScales[out/32]=s;
            a.swigluCodes[out]=q8::quantize(v,s);
        }
    }
    join(team); // No lane borrows a previous tile's published shared words.
#else
    (void)a; (void)work; (void)team;
    __trap();
#endif
}
} // namespace llaminar2::cuda::moe::wide_routed_mxfp4
