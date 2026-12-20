#pragma once
/** @file CUDADeepSeekV4SharedFP8Tile.cuh
 * @brief Two-slot FP8 TMA tile for a resident post CTA. The three resident warpgroups own three
 * consecutive 64-row activation tiles and all read the same staged N256 weight panel.
 *
 * Register discipline (the post megakernel has no spare register next to a 64x256 accumulator): nothing but the
 * accumulator, the stage counter and the scratch address lives across the stage loop. The bound operands are re-read
 * from the grid constant where they are used, the task (row, column, live panels) is parked in the scratch, and the
 * rebasing factors come from exponent-step tables the CTA fills once per tile before the accumulator exists.
 */
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include "kernels/deepseek4/DeepSeekV4SharedFP8Geometry.h"

namespace llaminar2::deepseek4::cuda::shared_fp8 {
struct alignas(1024) WideTileScratch {
    static constexpr unsigned kPanels = 3; ///< Row tiles per CTA.
    static constexpr unsigned kRows = 64u * kPanels;
    static constexpr unsigned kWidth = 256u; ///< Columns per tile.
    static constexpr unsigned kMaxBlocks = 32u;
    static constexpr unsigned kStageBytes = kPanels * 8192u + kWidth * 128u;
    unsigned char staging[2][kStageBytes]; ///< TMA owns the raw E4M3 bytes.
    signed char rowStep[kRows][kMaxBlocks];          ///< Exponent step of a tile row's activation unit to the next K128 block (last: to one).
    signed char rowMiddle[kRows][kMaxBlocks];        ///< Down: step between a block's two K64 activation groups.
    signed char groupStep[kWidth / 64u][kMaxBlocks]; ///< The same step of a weight scale group.
    unsigned row, col, active;                       ///< The tile in flight (thread 0 parks it before the first join).
    uint64_t ready[2];
};

enum class Role : unsigned char { GateUp, Down };

__device__ __forceinline__ float roundBF16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }
/** @brief The bound wave through an opaque address: loads behind it are not carried across the stage loop. */
__device__ __forceinline__ const Wave &reread(const Wave &bound)
{
    const Wave *p;
    asm volatile("mov.u64 %0, %1;" : "=l"(p) : "l"(&bound));
    return *p;
}
__device__ __forceinline__ unsigned tileThread() { unsigned v; asm volatile("mov.u32 %0, %%tid.x;" : "=r"(v)); return v; }
__device__ __forceinline__ unsigned parked(const unsigned &field)
{
    unsigned v;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(unsigned(__cvta_generic_to_shared(&field))) : "memory");
    return v;
}
__device__ __forceinline__ int step(const signed char &field)
{
    int v;
    asm volatile("ld.shared.s8 %0, [%1];" : "=r"(v) : "r"(unsigned(__cvta_generic_to_shared(&field))) : "memory");
    return v;
}

/**
 * @brief One (64 * kPanels)-row x kWidth-column tile.
 * GateUp: one activation scale per (row, K128 group) in Wave::scales; the epilogue publishes SwiGLU codes into the
 *         Gate plane ([row][n / 2] bytes) with one scale per (row, K64 group) in the Up plane.
 * Down:   those K64 scales; BF16-rounded FP32 values go to Wave::output.
 * The accumulator always holds the partial sum in the unit (activation scale x weight scale) of the K group being
 * accumulated; between groups it is multiplied by the exact ratio of the two units. Both units are powers of two, so
 * the ratio's exponent is (row step) + (weight group step): the same factor the products' ratio gave.
 */
template<Role R>
__device__ __forceinline__ void projectTile(const Wave &bound, unsigned rows, unsigned tileRow, unsigned tileCol,
    WideTileScratch &scratch)
{
    using namespace cute;
    using G = ::llaminar2::deepseek4::SharedFP8Geometry;
    using E = float_e4m3_t;
    using Atom = SM90::GMMA::Layout_K_SW128_Atom<E>;
    using ALayout = decltype(tile_to_shape(Atom{}, Shape<_64,_128>{}));
    using BLayout = decltype(tile_to_shape(Atom{}, Shape<_256,_128>{}));
    using Op = SM90::GMMA::MMA_64x256x32_F32E4M3E4M3_SS_TN<>;
    constexpr unsigned Panels = WideTileScratch::kPanels, Rows = WideTileScratch::kRows, Width = WideTileScratch::kWidth;
    constexpr unsigned n = R == Role::GateUp ? 2u * G::intermediate : G::hidden;
    constexpr unsigned k = R == Role::GateUp ? G::hidden : G::intermediate;
    constexpr unsigned blocks = k / 128u, perBlock = R == Role::Down ? 2u : 1u;
    // Weight scale groups of the tile (64 columns for Gate/Up, 128 for Down) and fragment elements per group.
    constexpr unsigned Groups = R == Role::GateUp ? Width / 64u : Width / 128u;
    constexpr unsigned PerGroup = R == Role::GateUp ? 32u : 64u, Elements = Width / 2u;
    static_assert(blocks <= WideTileScratch::kMaxBlocks && k % 128u == 0u && n % Width == 0u);
    const auto mma=make_tiled_mma(Op{});
    const auto address=[](const void *p){return unsigned(__cvta_generic_to_shared(p));};
    // Row tiles that hold a live or padded row; TMA reads complete M64 tiles only inside the padded extent.
    const auto paddedRows=[&]{ return (rows + 63u) / 64u * 64u; };
    const auto maps=[&]() -> const TileMaps & { return R == Role::GateUp ? reread(bound).gateUp : reread(bound).down; };
    const auto issue=[&](unsigned slot,unsigned offset){
        if (tileThread()==0u) {
            const unsigned active=parked(scratch.active), row=parked(scratch.row), col=parked(scratch.col);
            auto &ready=scratch.ready;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(address(ready+slot)),
                "r"(active * 8192u + Width * 128u) : "memory");
#pragma unroll
            for (unsigned p=0;p<Panels;++p)
                if (p < active) SM90_TMA_LOAD_2D::copy(&maps().a,ready+slot,0,scratch.staging[slot]+p*8192u,int(offset),int(row+64u*p));
#pragma unroll
            for (unsigned j=0;j<Width/64u;++j)
                SM90_TMA_LOAD_2D::copy(&maps().b,ready+slot,0,scratch.staging[slot]+Panels*8192u+j*8192u,int(offset),int(col+64u*j));
        }
    };
    {
        // Before the accumulator exists: park the task and fill the step tables (thread t: entries t, t + threads, ...).
        const unsigned thread=tileThread();
        const Wave &w=reread(bound);
        const float *const as=R == Role::GateUp ? w.scales : w.up;
        const unsigned char *const ws=R == Role::GateUp ? w.gateUpWeightScales : w.downWeightScales;
        if (thread==0u) {
            scratch.row=tileRow; scratch.col=tileCol; scratch.active=min(Panels, (paddedRows() - tileRow) / 64u);
            for (auto &barrier:scratch.ready)
                asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(address(&barrier)) : "memory");
            asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        const auto exponent=[&](unsigned r,unsigned g){
            return r<rows ? int(__float_as_uint(as[std::size_t(r)*(blocks*perBlock)+g])>>23) : 127; };
#pragma unroll 1
        for (unsigned entry=thread;entry<Rows*blocks;entry+=blockDim.x)
        {
            const unsigned r=entry/blocks, b=entry%blocks;
            const int stepNext=exponent(tileRow+r,b*perBlock+perBlock-1u)-(b+1u==blocks ? 127 : exponent(tileRow+r,(b+1u)*perBlock));
            if (stepNext<-127 || stepNext>127) __trap();
            scratch.rowStep[r][b]=static_cast<signed char>(stepNext);
            if constexpr (R == Role::Down)
            {
                const int stepMiddle=exponent(tileRow+r,2u*b)-exponent(tileRow+r,2u*b+1u);
                if (stepMiddle<-127 || stepMiddle>127) __trap();
                scratch.rowMiddle[r][b]=static_cast<signed char>(stepMiddle);
            }
        }
#pragma unroll 1
        for (unsigned entry=thread;entry<Groups*blocks;entry+=blockDim.x)
        {
            const unsigned g=entry/blocks, b=entry%blocks;
            const unsigned wr=R == Role::GateUp ? tileCol/64u+g : tileCol/128u+g;
            const int stepNext=int(ws[wr*blocks+b])-(b+1u==blocks ? 127 : int(ws[wr*blocks+b+1u]));
            if (stepNext<-127 || stepNext>127) __trap();
            scratch.groupStep[g][b]=static_cast<signed char>(stepNext);
        }
    }
    __syncthreads();
    issue(0,0);
    if constexpr (blocks>1u) issue(1,128);
    auto acc=partition_fragment_C(mma,Shape<_64,_256>{});
    static_assert(size(acc)==Elements);
    // A lane's fragment holds two rows (element i: row +8 for i & 2, column + (i & 1) + 8 * (i / 4)).
    const auto local0=[&]{ const unsigned t=tileThread(), l=t%128u; return (t/128u)*64u+16u*(l/32u)+(l%32u)/4u; };
    const auto column0=[&]{ return 2u*(tileThread()%4u); };
    {
        const auto coords=mma.get_slice(tileThread()%128u).partition_C(make_identity_tensor(Shape<_64,_256>{}));
        if ((tileThread()/128u)*64u+get<0>(coords(0))!=local0() || get<1>(coords(0))!=column0() ||
            get<0>(coords(2))!=get<0>(coords(0))+8u || get<1>(coords(1))!=column0()+1u || get<1>(coords(32))!=column0()+64u ||
            get<0>(coords(Elements-1u))!=get<0>(coords(0))+8u || get<1>(coords(Elements-1u))!=column0()+2u*Elements-7u) __trap();
    }
    // One factor is live at a time: the fragment's elements of one row (half) and one weight scale group.
    const auto scaleGroup=[&](unsigned half,unsigned group,int exponentStep){
        const float f=__uint_as_float(static_cast<unsigned>(exponentStep+127)<<23);
#pragma unroll
        for (unsigned i=0;i<Elements;++i)
            if (((i >> 1) & 1u) == half && i / PerGroup == group) acc(i)=__fmul_rn(acc(i), f);
    };
    clear(acc);
#pragma unroll 1
    for (unsigned block=0;block<blocks;++block) {
        const unsigned slot=block%2;
        unsigned done;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                : "=r"(done) : "r"(address(scratch.ready+slot)),"r"((block/2)%2) : "memory");
        } while (!done);
        const unsigned panel=tileThread()/128u;
        const bool owns=panel<parked(scratch.active);
        const auto thr=mma.get_slice(tileThread()%128u);
        auto a=make_tensor(make_smem_ptr(reinterpret_cast<E *>(scratch.staging[slot]+(owns ? panel : 0u)*8192u)),ALayout{});
        auto b=make_tensor(make_smem_ptr(reinterpret_cast<E *>(scratch.staging[slot]+Panels*8192u)),BLayout{});
        auto fa=thr.make_fragment_A(thr.partition_A(a));
        auto fb=thr.make_fragment_B(thr.partition_B(b));
        if constexpr (R == Role::Down)
        {
            if (owns) {
                warpgroup_fence_operand(acc); warpgroup_arrive();
                cute::gemm(mma,fa(_,_,0),fb(_,_,0),acc); cute::gemm(mma,fa(_,_,1),fb(_,_,1),acc);
                warpgroup_commit_batch(); warpgroup_wait<0>(); warpgroup_fence_operand(acc);
            }
            // Second K64 group of this block: only the activation unit changes.
#pragma unroll
            for (unsigned half=0;half<2u;++half)
            {
                const int middle=step(scratch.rowMiddle[local0()+8u*half][block]);
#pragma unroll
                for (unsigned group=0;group<Groups;++group) scaleGroup(half, group, middle);
            }
            if (owns) {
                warpgroup_fence_operand(acc); warpgroup_arrive();
                cute::gemm(mma,fa(_,_,2),fb(_,_,2),acc); cute::gemm(mma,fa(_,_,3),fb(_,_,3),acc);
                warpgroup_commit_batch(); warpgroup_wait<0>(); warpgroup_fence_operand(acc);
            }
        }
        else if (owns) {
            warpgroup_fence_operand(acc); warpgroup_arrive();
            cute::gemm(mma,fa,fb,acc);
            warpgroup_commit_batch(); warpgroup_wait<0>(); warpgroup_fence_operand(acc);
        }
        // Rebase to the next block's unit right behind the batch; the last block is rebased to one (real values).
#pragma unroll
        for (unsigned half=0;half<2u;++half)
#pragma unroll
            for (unsigned group=0;group<Groups;++group)
                scaleGroup(half, group, step(scratch.rowStep[local0()+8u*half][block])+step(scratch.groupStep[group][block]));
        __syncthreads();
        if (block+2<blocks) issue(slot,(block+2)*128);
    }
    {
        const Wave &w=reread(bound);
        const unsigned row=parked(scratch.row), col=parked(scratch.col);
        const bool owns=tileThread()/128u<parked(scratch.active);
        if constexpr (R == Role::Down)
        {
            const unsigned row0=row+local0();
            float *const first=w.output+std::size_t(row0)*n+col+column0();
            const bool live0=owns && row0<rows, live1=owns && row0+8u<rows;
            // Vector stores require actual pointer alignment; an odd binding keeps the two scalar words.
            const bool paired=!(reinterpret_cast<std::uintptr_t>(first) & 7u);
#pragma unroll
            for (unsigned i=0;i<Elements;i+=2u)
                if ((i & 2u) ? live1 : live0)
                {
                    float *const at=first+((i & 2u) ? 8u*n : 0u)+8u*(i/4u);
                    const float2 v=make_float2(roundBF16(acc(i)),roundBF16(acc(i+1u)));
                    if (paired) *reinterpret_cast<float2 *>(at)=v;
                    else { at[0]=v.x; at[1]=v.y; }
                }
        }
        else if (owns)
        {
            // fragment element i < 32 of a 128-column group is a gate value (row +8 for i & 2, neuron
            // column0 + (i & 1) + 8 * (i / 4)) and element i + 32 its up value. A row's 64 neurons are the four lanes
            // that differ in lane % 4, so SwiGLU, the K64 peak and the codes never leave the registers.
            const float limit=w.limit;
#pragma unroll
            for (unsigned q=0;q<Width/128u;++q)
            {
                // The original SwiGLU on BF16-rounded Gate and Up, BF16-rounded once more.
#pragma unroll
                for (unsigned e=0;e<32u;++e)
                {
                    float g=roundBF16(acc(q*64u+e)), u=roundBF16(acc(q*64u+e+32u));
                    if (limit>0.f) { g=fminf(g,limit); u=fminf(limit,fmaxf(-limit,u)); }
                    acc(q*64u+e)=roundBF16((g/(1.f+expf(-g)))*u);
                }
#pragma unroll
                for (unsigned half=0;half<2u;++half)
                {
                    // The requantisation with its floor and power-of-two scale, per (row, K64 group).
                    float peak=1e-4f;
                    bool bad=false;
#pragma unroll
                    for (unsigned e=0;e<32u;++e)
                        if (((e >> 1) & 1u) == half)
                        {
                            const float x=acc(q*64u+e);
                            bad=bad || !isfinite(x);
                            peak=fmaxf(peak,fabsf(x));
                        }
                    if (__any_sync(0xffffffffu, bad)) __trap();
                    peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,1));
                    peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,2));
                    const unsigned bits=__float_as_uint(__fdiv_rn(peak,448.f));
                    const float scale=__uint_as_float((bits+0x7fffffu)&0x7f800000u);
                    const unsigned r=row+local0()+8u*half;
                    if (r<paddedRows()) // beyond the last M64 tile any reader stages
                    {
                        const bool live=r<rows;
                        unsigned char *const dst=reinterpret_cast<unsigned char *>(w.gate)+std::size_t(r)*(n/2u)+col/2u+q*64u+column0();
                        // TMA reads the whole final M64 tile: its dead rows receive zero codes.
#pragma unroll
                        for (unsigned e=0;e<32u;e+=2u)
                            if (((e >> 1) & 1u) == half)
                            {
                                const unsigned lo=live ? __nv_cvt_float_to_fp8(fminf(448.f,fmaxf(-448.f,__fdiv_rn(acc(q*64u+e),scale))),__NV_SATFINITE,__NV_E4M3) : 0u;
                                const unsigned hi=live ? __nv_cvt_float_to_fp8(fminf(448.f,fmaxf(-448.f,__fdiv_rn(acc(q*64u+e+1u),scale))),__NV_SATFINITE,__NV_E4M3) : 0u;
                                *reinterpret_cast<std::uint16_t *>(dst+8u*(e/4u))=static_cast<std::uint16_t>(lo|(hi<<8));
                            }
                        if (live && column0()==0u) w.up[std::size_t(r)*(n/128u)+col/128u+q]=scale;
                    }
                }
            }
        }
    }
    __syncthreads(); // No readers remain and all issued transfers have completed.
    if (tileThread() == 0u)
        for (auto &barrier : scratch.ready)
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(address(&barrier)) : "memory");
    __syncthreads(); // Publish retirement before handing the overlay to the next tile.
}
}
