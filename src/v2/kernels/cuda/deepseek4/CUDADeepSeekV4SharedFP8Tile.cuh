#pragma once
/** @file CUDADeepSeekV4SharedFP8Tile.cuh
 * @brief Two-slot FP8 TMA tile for a resident post CTA. All CTA threads
 * participate in barriers; only the first warpgroup owns MMA arithmetic.
 */
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <cuda_bf16.h>

namespace llaminar2::deepseek4::cuda::shared_fp8 {
struct alignas(1024) TileScratch {
    unsigned char staging[2][16384]; ///< TMA owns the raw E4M3 bytes; no shared constructors.
    uint64_t ready[2];
};
/** @brief Two TMA slots overlap the next K128 transfer with the current FP8 MMA.
 * Each output CTA owns its FP32 fold, including the original per-K128 scales. */
template<class Maps>
__device__ __forceinline__ void projectTile(const Maps &maps,
    const float *as, const unsigned char *ws, float *output, float *second, unsigned rows, unsigned n, unsigned k,
    unsigned row, unsigned col, TileScratch &scratch)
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
    const bool ownsMma = threadIdx.x < 128;
    const auto thr=mma.get_slice(threadIdx.x % 128);
    auto part=partition_fragment_C(mma,Shape<_64,_64>{});
    auto acc=part;
    auto coords=thr.partition_C(make_identity_tensor(Shape<_64,_64>{}));
    const auto address=[](const void *p){return unsigned(__cvta_generic_to_shared(p));};
    const auto issue=[&](unsigned slot,unsigned offset){
        if (threadIdx.x==0) {
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], 16384;" :: "r"(address(ready+slot)) : "memory");
            SM90_TMA_LOAD_2D::copy(&maps.a,ready+slot,0,staging[slot],int(offset),int(row));
            SM90_TMA_LOAD_2D::copy(&maps.b,ready+slot,0,staging[slot]+8192,int(offset),int(col));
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
        auto b=make_tensor(make_smem_ptr(reinterpret_cast<E *>(staging[slot]+8192)),BLayout{});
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
