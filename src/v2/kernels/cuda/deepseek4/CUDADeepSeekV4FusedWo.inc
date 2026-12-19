#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
/** @file CUDADeepSeekV4FusedWo.inc
 * @brief One live counted compressed-sparse + local Wo launch on Hopper.
 *
 * The sparse producer keeps the existing recurrence and emits the same RN
 * BF16 Wo-a operand directly. All sparse readers retire before the serial
 * launch-scratch region is repurposed for Wo-b. Cross-participant reduction
 * and the downstream HC/FFN remain separate graph boundaries.
 */
#include "CUDADeepSeekV4FusedWo.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

namespace llaminar2::deepseek4::cuda::split_output
{
namespace
{
#include "CUDADeepSeekV4PrefillOutputSplitDevice.cuh"

struct SparseWoPublication
{
    FusedWoAOperandLayout layout;
    std::uint16_t *stripe;
    __device__ __forceinline__ std::uint16_t *head(const SparseAttentionArgs &, int row, int h, int) const
    { return stripe + layout.operandWord(row,h,0u); }
    __device__ __forceinline__ void pair(std::uint16_t *head_output,int d,float2 y) const
    { *reinterpret_cast<std::uint32_t *>(head_output+d) = pairRNE(y.x,y.y); }
};

template<FusedWoMember Member>
__global__ __launch_bounds__(Threads,2) void fusedWoKernel(
    const __grid_constant__ FusedWoArguments a, const __grid_constant__ Descriptors maps)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const unsigned rows = a.output.rows.activeRows();
    const unsigned cap = a.stripeLayout.rowsPerGroup();
    if (!rows || rows != static_cast<unsigned>(cuda_detail::liveRows(a.sparse.extent)))
        cuda_detail::invalidDeviceState();
    extern __shared__ __align__(16) unsigned char storage[];
    __shared__ std::uint64_t ready[Slots];
    auto *const aligned = storage + ((0u - sharedAddress(storage)) & (kFusedWoSharedBaseAlignment - 1u));
    if (sharedAddress(aligned) % kFusedWoSharedBaseAlignment) cuda_detail::invalidDeviceState();
    const auto grid = cooperative_groups::this_grid();
    const SparseWoPublication publication{a.stripeLayout,a.stripeActivation};
    if constexpr (Member == FusedWoMember::Window)
    {
        constexpr auto maxPacked = 2u * cuda_detail::kAttentionKeyTile *
            PackedKVEntryFormat{kMaxHeadDim, kMaxHeadDim}.entryBytes();
        constexpr auto keyRows = cuda_detail::kWarps * cuda_detail::kAttentionKeyTile *
            cuda_detail::kAttentionKeyStride * sizeof(std::uint16_t);
        static_assert(((maxPacked + 15u) & ~15u) + keyRows <= kFusedWoDynamicShared);
        const auto groups = (a.sparse.heads + cuda_detail::kAttentionHeadTile - 1) / cuda_detail::kAttentionHeadTile;
        if (gridDim.x != min(a.resident, rows * groups)) cuda_detail::invalidDeviceState();
        cuda_detail::sparseAttentionBody<true, SparseAttentionArgs, SparseWoPublication, true>(a.sparse, publication);
    }
    else
    {
        const cuda_detail::CountedPredecodedSparseArgs sparse{a.sparse,a.scratch.decoded.operandImage,a.scratch.decoded.layout,a.resident};
        if constexpr (Member == FusedWoMember::Transposed)
            cuda_detail::swSparseAttentionBody(sparse, publication, aligned);
        else
            cuda_detail::sparseAttentionBody<true>(sparse, publication);
    }

    // Only the final M64 group's tail remains unwritten. No capacity rows
    // beyond the last live matrix tile are cleared or submitted.
    const unsigned pad = padded(rows,M) - rows;
    const unsigned width = a.output.stripe.reduction;
    for (auto i=(std::size_t(blockIdx.x)*Threads+threadIdx.x)*4u,
         end=std::size_t(pad)*a.output.stripe.groups*width;
         i<end; i+=std::size_t(gridDim.x)*Threads*4u)
    {
        const auto row = i / width;
        const auto dest=(row / pad * cap + rows + row % pad)*width + i%width;
        *reinterpret_cast<uint2 *>(a.stripeActivation+dest) = make_uint2(0,0);
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    grid.sync(); // BF16 publication ordered against TMA and all decoded-KV readers gone.

    const auto &raw=a.output.raw;
    const auto raw_rows = min(rows,static_cast<unsigned>(raw.window));
    auto &scratch=*reinterpret_cast<cuda_detail::RawRingPackScratch *>(aligned);
    for (auto r=rows-raw_rows+blockIdx.x;r<rows;r+=gridDim.x)
        cuda_detail::packRawRingRow(raw,int(r),cuda_detail::contiguousStart(raw.positions,int(r))+int(r),scratch);
    __syncthreads();
    auto *const ring=reinterpret_cast<Element *>(aligned);
    // A live pair shares an immutable weight panel; each warpgroup retains
    // its original accumulator and ascending K order. Odd M64 tails use
    // the column-paired schedule, never a speculative second row load.
    // Wo-a publishes the Wo-b operand plane itself when Wo-b consumes exactly its image (one full group whose
    // K is the concatenated stripe outputs, complete K64 rows, even pair columns). Re-derived on each use.
    const auto direct = [&] {
        const auto &s=a.output.stripe; const auto &f=a.output.full;
        return f.input==s.output && f.groups==1u && f.reduction==s.groups*s.columns && f.reduction%K==0u && s.columns%128u==0u;
    };
    projectLive(a.output.stripe,maps.stripe,ring,ready,rows,cap,direct() ? a.output.planes : nullptr);
    grid.sync();
    if (direct())
    {
        // Only the last matrix tile's padding rows remain unwritten.
        const unsigned rowWidth=a.output.full.reduction, tail=padded(rows,M)-rows;
        for (auto i=(std::size_t(blockIdx.x)*Threads+threadIdx.x)*4u, end=std::size_t(tail)*rowWidth;
             i<end; i+=std::size_t(gridDim.x)*Threads*4u)
            *reinterpret_cast<uint2 *>(a.output.planes+std::size_t(rows)*rowWidth+i)=make_uint2(0u,0u);
    }
    else producePlane(a.output.full,a.output.planes,rows,cap);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    grid.sync();
    if (a.output.bf16Sum && (a.output.full.groups != 1u || a.output.full.columns % 128u)) cuda_detail::invalidDeviceState();
    projectLive(a.output.full,maps.full,ring,ready,rows,cap,
        a.output.bf16Sum ? reinterpret_cast<std::uint16_t *>(a.output.full.output) : nullptr);
#elif defined(__CUDA_ARCH__)
    cuda_detail::invalidDeviceState();
#endif
}
} // namespace

const void *prepareFusedWoEntry(FusedWoMember member)
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 fused Wo requires cold native admission");
    const auto *entry = [member]() -> const void * {
        switch (member)
        {
        case FusedWoMember::Window: return reinterpret_cast<const void *>(fusedWoKernel<FusedWoMember::Window>);
        case FusedWoMember::Decoded: return reinterpret_cast<const void *>(fusedWoKernel<FusedWoMember::Decoded>);
        case FusedWoMember::Transposed: return reinterpret_cast<const void *>(fusedWoKernel<FusedWoMember::Transposed>);
        }
        throw std::invalid_argument("DeepSeek-V4 fused Wo has no such sparse reader");
    }();
    cudaFuncAttributes attrs{};
    auto status=cudaFuncGetAttributes(&attrs,entry);
    if (status==cudaSuccess && attrs.maxDynamicSharedSizeBytes<int(kFusedWoDynamicShared))
        status=cudaFuncSetAttribute(entry,cudaFuncAttributeMaxDynamicSharedMemorySize,kFusedWoDynamicShared);
    int activeBlocks = 0;
    if (status == cudaSuccess)
        status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&activeBlocks, entry, Threads, kFusedWoDynamicShared);
    if (status != cudaSuccess || attrs.localSizeBytes != 0 || attrs.numRegs > 128 || activeBlocks != 2)
        throw std::invalid_argument("DeepSeek-V4 fused Wo requires a spill-free two-CTA Hopper image");
    return entry;
}
} // namespace llaminar2::deepseek4::cuda::split_output
#endif
