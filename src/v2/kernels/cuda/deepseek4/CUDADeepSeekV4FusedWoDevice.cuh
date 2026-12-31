#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
/** @file CUDADeepSeekV4FusedWoDevice.cuh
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
    __device__ __forceinline__ static unsigned block() { return pre_attention::block(); }
    __device__ __forceinline__ static unsigned thread() { return pre_attention::thread(); }
    __device__ __forceinline__ static unsigned stride() { return pre_attention::stride(); }
    FusedWoAOperandLayout layout;
    std::uint16_t *stripe;
    __device__ __forceinline__ std::uint16_t *head(const SparseAttentionArgs &, int row, int h, int) const
    { return stripe + layout.operandWord(row,h,0u); }
    __device__ __forceinline__ void pair(std::uint16_t *head_output,int d,float2 y) const
    { *reinterpret_cast<std::uint32_t *>(head_output+d) = pairRNE(y.x,y.y); }
    /** @brief Dims [d, d+8), d a multiple of eight. */
    __device__ __forceinline__ void octet(std::uint16_t *head_output,int d,float4 low,float4 high) const
    { *reinterpret_cast<uint4 *>(head_output+d) = make_uint4(pairRNE(low.x,low.y),pairRNE(low.z,low.w),pairRNE(high.x,high.y),pairRNE(high.z,high.w)); }
};

/** @brief Variable-width pre-sums reuse the original packed key layout. The
 * key slab can be larger than a fixed 512/64 record; stage Q after its last
 * warp rather than using the fixed layout's static offsets. */
template<class Publication>
__device__ __forceinline__ void variableWindow(const SparseAttentionArgs &a, Publication publication)
{
    constexpr auto packed = cuda_detail::countedSparsePackedBytes({kMaxHeadDim, kMaxHeadDim});
    constexpr auto keyRows = cuda_detail::kWarps * cuda_detail::kAttentionKeyTile *
        cuda_detail::kAttentionKeyStride * sizeof(std::uint16_t);
    constexpr auto query = (cuda_detail::kAttentionSliceDims / 16) * cuda_detail::kAttentionSplitTerms *
        4u * cuda_detail::kThreads * sizeof(std::uint32_t);
    static_assert(((packed + 15u) & ~15u) + keyRows + query <= pre_attention::kDynamicBytes);
    cuda_detail::sparseAttentionBody<true, SparseAttentionArgs, Publication, true, false, true, true>(a, publication);
}

template<FusedWoMember Member, bool Joined = false, bool LiveProjectionGrid = false>
__device__ __forceinline__ void fusedWoPhase(const FusedWoArguments &a, const Descriptors &maps, unsigned char *storage)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
    const unsigned rows = a.output.rows.activeRows();
    const unsigned cap = a.stripeLayout.rowsPerGroup();
    if (!rows || rows != static_cast<unsigned>(cuda_detail::liveRows(a.sparse.extent)))
        cuda_detail::invalidDeviceState();
    __shared__ std::uint64_t ready[Slots];
    auto *const aligned = storage + ((0u - sharedAddress(storage)) & (kFusedWoSharedBaseAlignment - 1u));
    if (sharedAddress(aligned) % kFusedWoSharedBaseAlignment) cuda_detail::invalidDeviceState();
    const auto grid = cooperative_groups::this_grid();
    const SparseWoPublication publication{a.stripeLayout,a.stripeActivation};
    // The general projection member need not own an FP32 mixer plane. Its
    // selector can submit fewer CTAs than the cold resident maximum.
    static_assert(!LiveProjectionGrid || Joined);
    const auto resident = LiveProjectionGrid ? pre_attention::stride() : a.resident;
    if constexpr (LiveProjectionGrid) if (resident > a.resident) cuda_detail::invalidDeviceState();
    if constexpr (Member == FusedWoMember::Window)
    {
        constexpr auto maxPacked = 2u * cuda_detail::kAttentionKeyTile *
            PackedKVEntryFormat{kMaxHeadDim, kMaxHeadDim}.entryBytes();
        constexpr auto keyRows = cuda_detail::kWarps * cuda_detail::kAttentionKeyTile *
            cuda_detail::kAttentionKeyStride * sizeof(std::uint16_t);
        static_assert(((maxPacked + 15u) & ~15u) + keyRows <= kFusedWoDynamicShared);
        const auto groups = (a.sparse.heads + cuda_detail::kAttentionHeadTile - 1) / cuda_detail::kAttentionHeadTile;
        if (pre_attention::stride() != (Joined ? resident : min(resident, rows * groups))) cuda_detail::invalidDeviceState();
        if constexpr (LiveProjectionGrid) variableWindow(a.sparse, publication);
        else cuda_detail::sparseAttentionBody<true, SparseAttentionArgs, SparseWoPublication, true, Joined>(a.sparse, publication);
    }
    else
    {
        const cuda_detail::CountedPredecodedSparseArgs sparse{a.sparse,a.scratch.decoded.operandImage,a.scratch.decoded.layout,resident};
        if constexpr (Member == FusedWoMember::Transposed)
            cuda_detail::swSparseAttentionBody<Joined>(sparse, publication, aligned, maps.decodedKeys);
        else
            cuda_detail::sparseAttentionBody<true, cuda_detail::CountedPredecodedSparseArgs, SparseWoPublication,
                false, Joined, false, false, LiveProjectionGrid ? cuda_detail::JoinedHeadLayout::Original :
                    cuda_detail::JoinedHeadLayout::Fixed512Rotary64>(sparse, publication);
    }

    // Clear only the dirty in-bounds tail. TMA supplies the remainder of
    // the M64 tile without touching the next group's live operand.
    const unsigned pad = min(cap,padded(rows,M)) - rows;
    const unsigned width = a.output.stripe.reduction;
    for (auto i=(std::size_t(pre_attention::block())*Threads+pre_attention::thread())*4u,
         end=std::size_t(pad)*a.output.stripe.groups*width;
         i<end; i+=std::size_t(pre_attention::stride())*Threads*4u)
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
    for (auto r=rows-raw_rows+pre_attention::block();r<rows;r+=pre_attention::stride())
        cuda_detail::packRawRingRow<true>(raw,int(r),cuda_detail::contiguousStart(raw.positions,int(r))+int(r),scratch);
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
    projectLive(a.output.stripe,maps.stripe,ring,ready,rows,direct() ? a.output.planes : nullptr,nullptr,
        prefillTailFirst(rows,a.sparse.tailTile));
    grid.sync();
    if (direct())
    {
        // Only the last matrix tile's padding rows remain unwritten.
        const unsigned rowWidth=a.output.full.reduction;
        for (auto i=(std::size_t(pre_attention::block())*Threads+pre_attention::thread())*4u, end=std::size_t(pad)*rowWidth;
             i<end; i+=std::size_t(pre_attention::stride())*Threads*4u)
            *reinterpret_cast<uint2 *>(a.output.planes+std::size_t(rows)*rowWidth+i)=make_uint2(0u,0u);
    }
    else producePlane(a.output.full,a.output.planes,rows,cap);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    grid.sync();
    if (a.output.bf16Sum && (a.sparse.tailTile || a.output.full.groups != 1u || a.output.full.columns % 128u)) cuda_detail::invalidDeviceState();
    if (a.output.bf16Sum)
    {
        if (a.output.sum.active())
        {
            if (!pre_attention::thread()) ::llaminar2::cuda::inline_bank_sum::awaitRetired(a.output.sum.peer);
            __syncthreads();
        }
        projectLive<true>(a.output.full,maps.full,ring,ready,rows,reinterpret_cast<std::uint16_t *>(a.output.full.output),&a.output.sum);
        if (a.output.sum.active())
        {
            __threadfence_system(); // Every thread orders its own stores to the peer before the announcement.
            grid.sync();
            if (!pre_attention::block() && !pre_attention::thread()) ::llaminar2::cuda::inline_bank_sum::publish(a.output.sum.peer);
        }
    }
    else projectLive(a.output.full,maps.full,ring,ready,rows,nullptr,nullptr,prefillTailFirst(rows,a.sparse.tailTile));
#elif defined(__CUDA_ARCH__)
    cuda_detail::invalidDeviceState();
#endif
}
} // namespace
} // namespace llaminar2::deepseek4::cuda::split_output
#endif
