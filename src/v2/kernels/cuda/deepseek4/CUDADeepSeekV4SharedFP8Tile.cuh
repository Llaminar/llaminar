#pragma once
/** @file CUDADeepSeekV4SharedFP8Tile.cuh
 * @brief Two-slot FP8 TMA tile for a resident post CTA. All CTA threads
 * participate in barriers; the first Panels warpgroups own MMA arithmetic, one 64-column panel each,
 * all reading the same staged 64-row activation block.
 */
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cuda_bf16.h>

namespace llaminar2::deepseek4::cuda::shared_fp8 {
/**
 * @brief Two K128 slots, each one 64x128 activation block and @p Panels 64x128 weight blocks.
 *
 * A CTA tile is 64 rows x (64 * Panels) columns. Warpgroup p computes the 64x64 panel at column
 * col + 64p with exactly the single-panel GMMA, operand layout and per-K128 scale fold, so the panel
 * count changes only how many output columns share one staged activation block (activation tile traffic
 * falls by 1 / Panels), never the bytes published. One panel fits the fused post-attention program's
 * scratch budget; the grouped posts run three warpgroups and bind WideTileScratch.
 */
template<unsigned Panels>
struct alignas(1024) TileScratchPanels {
    static_assert(Panels >= 1);
    static constexpr unsigned kPanels = Panels;
    static constexpr unsigned kStageBytes = 8192u * (1u + Panels);
    unsigned char staging[2][kStageBytes]; ///< TMA owns the raw E4M3 bytes; no shared constructors.
    uint64_t ready[2];
};
using TileScratch = TileScratchPanels<1>;
using WideTileScratch = TileScratchPanels<2>;
/** @brief Two TMA slots overlap the next K128 transfer with the current FP8 MMA.
 * Each output CTA owns its FP32 fold, including the original per-K128 scales. */
template<class Maps, unsigned Panels>
__device__ __forceinline__ void projectTile(const Maps &maps,
    const float *as, const unsigned char *ws, float *output, float *second, unsigned rows, unsigned n, unsigned k,
    unsigned row, unsigned tileCol, TileScratchPanels<Panels> &scratch)
{
    using namespace cute;
    using E = float_e4m3_t;
    using Atom = SM90::GMMA::Layout_K_SW128_Atom<E>;
    using ALayout = decltype(tile_to_shape(Atom{}, Shape<_64,_128>{}));
    using BLayout = decltype(tile_to_shape(Atom{}, Shape<_64,_128>{}));
    using Op = SM90::GMMA::MMA_64x64x32_F32E4M3E4M3_SS_TN<>;
    auto &staging=scratch.staging;
    auto &ready=scratch.ready;
    const auto mma=make_tiled_mma(Op{});
    constexpr unsigned stageBytes = TileScratchPanels<Panels>::kStageBytes;
    const bool ownsMma = threadIdx.x < 128 * Panels;
    const unsigned panel = ownsMma ? threadIdx.x / 128 : 0;
    const unsigned col = tileCol + 64 * panel; ///< This warpgroup's 64-column panel.
    const auto thr=mma.get_slice(threadIdx.x % 128);
    auto part=partition_fragment_C(mma,Shape<_64,_64>{});
    auto acc=part;
    auto coords=thr.partition_C(make_identity_tensor(Shape<_64,_64>{}));
    const auto address=[](const void *p){return unsigned(__cvta_generic_to_shared(p));};
    const auto issue=[&](unsigned slot,unsigned offset){
        if (threadIdx.x==0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(address(ready+slot)), "r"(stageBytes) : "memory");
            SM90_TMA_LOAD_2D::copy(&maps.a,ready+slot,0,staging[slot],int(offset),int(row));
#pragma unroll
            for (unsigned p=0;p<Panels;++p)
                SM90_TMA_LOAD_2D::copy(&maps.b,ready+slot,0,staging[slot]+8192*(1+p),int(offset),int(tileCol+64*p));
        }
    };
    if (threadIdx.x==0) {
        for (auto &barrier:ready)
            asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(address(&barrier)) : "memory");
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    issue(0,0);
    if(k>128) issue(1,128);
    const unsigned stride=k/128;
    const unsigned weightRow=second ? col/64 : col/128;
    // N64 stays within one weight scale row, including paired Gate/Up.
    const unsigned row0=row+get<0>(coords(0));
    const unsigned row1=row+get<0>(coords(2));
    clear(acc);
    for (unsigned block=0;block<stride;++block) {
        const unsigned slot=block%2;
        unsigned done;
        do {
            asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                : "=r"(done) : "r"(address(ready+slot)),"r"((block/2)%2) : "memory");
        } while (!done);
        auto a=make_tensor(make_smem_ptr(reinterpret_cast<E *>(staging[slot])),ALayout{});
        auto b=make_tensor(make_smem_ptr(reinterpret_cast<E *>(staging[slot]+8192*(1+panel))),BLayout{});
        auto fa=thr.make_fragment_A(thr.partition_A(a));
        auto fb=thr.make_fragment_B(thr.partition_B(b));
        if (ownsMma) {
            clear(part);
            warpgroup_fence_operand(part);
            warpgroup_arrive();
            cute::gemm(mma,fa,fb,part);
            warpgroup_commit_batch();
            warpgroup_wait<0>();
            warpgroup_fence_operand(part);
        }
        __syncthreads();
        if (block+2<stride) issue(slot,(block+2)*128);
        const float a0=row0<rows ? as[size_t(row0)*stride+block] : 0.f;
        const float a1=row1<rows ? as[size_t(row1)*stride+block] : 0.f;
        const float sb=__uint_as_float(unsigned(ws[weightRow*stride+block])<<23);
        #pragma unroll
        for (unsigned i=0;i<decltype(size(coords))::value;++i) {
            const unsigned r=row+get<0>(coords(i));
            if(r!=row0 && r!=row1) __trap();
            const float sa=r==row0?a0:a1;
            if(ownsMma && r<rows) acc(i)=fmaf(part(i),sa*sb,acc(i));
        }
    }
    #pragma unroll
    for (unsigned i=0;i<decltype(size(coords))::value;++i) {
        const auto r=row+get<0>(coords(i));
        const unsigned laneCol=get<1>(coords(i));
        if(ownsMma && r<rows) (second && (col & 64) ? second : output)[size_t(r)*(second?n/2:n)+(second?(col/128)*64+laneCol:col+laneCol)]=__bfloat162float(__float2bfloat16_rn(acc(i)));
    }
    __syncthreads(); // No readers remain and all issued transfers have completed.
    if (threadIdx.x == 0)
        for (auto &barrier : ready)
            asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(address(&barrier)) : "memory");
    __syncthreads(); // Publish retirement before handing the overlay to the next tile.
}
}
