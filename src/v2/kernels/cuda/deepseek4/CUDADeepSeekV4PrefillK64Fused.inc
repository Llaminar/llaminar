/** @file CUDADeepSeekV4PrefillK64Fused.inc
 * @brief One counted R4 sparse→Wo cooperative node using the original tensor overlays.
 *
 * The sparse tail is a temporary view of the dead Wo-a FP32 result. Every
 * attention CTA retires the loan at the grid join before any Wo-a writes.
 */
namespace llaminar2::deepseek4::cuda::k64_output
{
namespace
{
using namespace split_output;
// The two Wo consumers occupy lanes 0–255; the third warpgroup only
// participates in grid/CTA boundaries. This specialization is private.
#define cuda_detail k64_detail
#define __syncthreads() asm volatile("bar.sync 15, 256;" ::: "memory")
#include "CUDADeepSeekV4PrefillOutputSplitDevice.cuh"
#undef __syncthreads
#include "CUDADeepSeekV4PrefillK64Device.inc"
#undef cuda_detail

__device__ __noinline__ void finishK64Wo(const FusedWoArguments &a, const Descriptors &maps,
                                       unsigned char *storage)
{
    __shared__ std::uint64_t ready[Slots];
    const auto grid = cooperative_groups::this_grid();
    const unsigned rows = a.output.rows.activeRows(), cap = a.stripeLayout.rowsPerGroup();
    auto *aligned = storage + ((0u-sharedAddress(storage)) & (kFusedWoSharedBaseAlignment-1u));
    auto *ring = reinterpret_cast<Element *>(aligned);
    // Rotate the canonical BF16 stripe in place, preserving the measured
    // K64 path's rounding before and after the inverse positional rotation.
    grid.sync();
    if (threadIdx.x < Threads)
    {
        auto *stripe = reinterpret_cast<__nv_bfloat162 *>(a.stripeActivation);
        constexpr unsigned kPairs = 32;
        for (auto i=blockIdx.x*Threads+threadIdx.x; i<rows*32u*kPairs; i+=gridDim.x*Threads)
        {
            const unsigned r=i/(32u*kPairs), h=i/kPairs%32u, c=i%kPairs;
            const unsigned d=448+2*c, word=a.stripeLayout.operandWord(r,h,d);
            const float angle=a.sparse.positions[r]*math::ropeFrequency(a.sparse.rope,c);
            const float co=cosf(angle), si=-sinf(angle);
            const float2 xy=__bfloat1622float2(stripe[word/2]);
            stripe[word/2]=__floats2bfloat162_rn(xy.x*co-xy.y*si,xy.x*si+xy.y*co);
        }
        const unsigned pad=padded(rows,M)-rows, width=a.output.stripe.reduction;
        for (auto i=(std::size_t(blockIdx.x)*Threads+threadIdx.x)*4u,
                 end=std::size_t(pad)*a.output.stripe.groups*width;
             i<end; i+=std::size_t(gridDim.x)*Threads*4u)
        {
            const auto row=i/width, dest=(row/pad*cap+rows+row%pad)*width+i%width;
            *reinterpret_cast<uint2 *>(a.stripeActivation+dest)=make_uint2(0,0);
        }
        const auto &raw=a.output.raw;
        const auto count=min(rows,unsigned(raw.window));
        auto &scratch=*reinterpret_cast<k64_detail::RawRingPackScratch *>(aligned);
        for (auto r=rows-count+blockIdx.x; r<rows; r+=gridDim.x)
            k64_detail::packRawRingRow(raw,int(r),k64_detail::contiguousStart(raw.positions,int(r))+int(r),scratch);
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    grid.sync();
    if (threadIdx.x<Threads) projectLive(a.output.stripe,maps.stripe,ring,ready,rows,cap);
    grid.sync();
    if (threadIdx.x<Threads) producePlane(a.output.full,a.output.planes,rows,cap);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    grid.sync();
    if (threadIdx.x<Threads) projectLive(a.output.full,maps.full,ring,ready,rows,cap);
}

__global__ __launch_bounds__(384,1,1) void fusedK64WoKernel(
    const __grid_constant__ FusedWoArguments a, const __grid_constant__ Descriptors maps)
{
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
    const auto &s=a.sparse;
    const int rows=k64_detail::liveRows(s.extent);
    if (rows<=0 || rows!=static_cast<int>(a.output.rows.activeRows()) ||
        gridDim.x!=r4K64Grid(static_cast<unsigned>(rows),a.resident)) k64_detail::invalidDeviceState();
    const int start=k64_detail::contiguousStart(s.positions, rows-1);
    const auto work=prefillDecodedKVWork(start,rows,s.ratio,s.window);
    const auto &decoded=a.scratch.decoded;
    if (work.compressed>decoded.layout.poolRows() || work.total()>decoded.layout.totalRows())
        k64_detail::invalidDeviceState();
    if (threadIdx.x<Threads)
    {
        const k64_detail::CountedPredecodedSparseArgs source{s,decoded.operandImage,decoded.layout,a.resident};
        k64_detail::decodeSparseOperands(source,start,work);
    }
    cooperative_groups::this_grid().sync();
    const k64_sparse::SelectedR4::IndexedRows indexed{s.query,s.selected,start,
        static_cast<int>(work.compressed),start-static_cast<int>(work.carry)};
    const k64_sparse::Inputs operands{reinterpret_cast<const k64_sparse::bf16 *>(decoded.operandImage),s.sinks,
        reinterpret_cast<k64_sparse::bf16 *>(a.stripeActivation),a.output.stripe.output, rows,
        s.scale*1.4426950408889634f};
    k64_sparse::SelectedR4::run(operands,indexed);
    __syncthreads(); // Both WGMMA warpgroups and the copy producer release shared storage.
    extern __shared__ __align__(16) unsigned char storage[];
    finishK64Wo(a,maps,storage);
#else
    k64_detail::invalidDeviceState();
#endif
}
}

FusedK64Entry prepareFusedK64WoEntry()
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 R4 K64 requires cold native admission");
    const auto *entry=reinterpret_cast<const void *>(fusedK64WoKernel);
    constexpr unsigned shared=sizeof(k64_sparse::SelectedR4::SharedMemoryPlan)+1023u;
    static_assert(shared>=kFusedWoDynamicShared);
    auto status=cudaFuncSetAttribute(entry,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);
    cudaFuncAttributes attrs{};
    if (status==cudaSuccess) status=cudaFuncGetAttributes(&attrs,entry);
    if (status!=cudaSuccess || attrs.localSizeBytes || attrs.numRegs>168)
        throw std::invalid_argument("DeepSeek-V4 R4 K64 requires the spill-free Hopper image");
    return {entry,shared};
}
}
