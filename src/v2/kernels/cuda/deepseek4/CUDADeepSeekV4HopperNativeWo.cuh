/** @file CUDADeepSeekV4HopperNativeWo.cuh
 * @brief Device-linked counted TP grid for Hopper shards without a split Wo bank.
 *
 * The original low-rank stripe consumes FP32 attention. It may read Q8, FP32
 * or a single BF16 matrix using its original fixed-K double schedule. The full
 * projection takes the same FP32 stripe through the original floating or K32
 * reader. No conversion to a pair of BF16 weights is permitted. Include only
 * in the sm_90a general ingress linkage domain, after the sparse primitives.
 */
#pragma once
namespace llaminar2::deepseek4::cuda_detail
{
#include "kernels/deepseek4/DeepSeekV4GroupedProjectionTileDevice.inc"
}
#include "CUDADeepSeekV4PrefillOutputTiles.cuh"
#include "CUDADeepSeekV4GroupedShortlist.cuh"

namespace llaminar2::deepseek4::cuda::pre_attention
{
namespace
{
    namespace output = post_attention;

    /** @brief The original reader stores FP32 head pairs at their arena offsets.
     * Reload the grid coordinates instead of carrying them across the mixer. */
    struct NativePublication : cuda_detail::SparseFP32Publication
    {
        __device__ __forceinline__ static unsigned block() { return pre_attention::block(); }
        __device__ __forceinline__ static unsigned thread() { return pre_attention::thread(); }
        __device__ __forceinline__ static unsigned stride() { return pre_attention::stride(); }
    };

    /** @brief One grid through the local Wo partial. The sparse reader retires
     * before new raw entries overwrite the window. Wo-A and raw retirement
     * write disjoint banks; the Wo-A join orders both before Wo-B. */
    template<CompressedAccess Access, class Operands, output::StripeProgram Program, bool Grouped>
    __global__ __launch_bounds__(256, 1) void countedNativeWoPreAttention(
        const __grid_constant__ ingress::PrefillIngressArgs a,
        const __grid_constant__ Operands op,
        const __grid_constant__ SparseAttentionArgs sparse,
        const __grid_constant__ split_output::FusedWoArguments::SparseScratch scratch,
        const __grid_constant__ RawStoreArgs raw,
        const __grid_constant__ output::PrefillProjectionTiles wo,
        const __grid_constant__ counted_indexer::JoinedScoreWork score,
        const __grid_constant__ output::tiles::BorrowedResidentBK64IQ iq)
    {
        constexpr bool selected = Access == CompressedAccess::Selected;
        using Region = ingress::IngressRegion;
        constexpr auto region = Grouped ? (selected ? Region::JoinedIndexed : Region::JoinedUnindexed) :
            (selected ? Region::VariableIndexed : Region::VariableUnindexed);
        constexpr auto member = std::is_same_v<Operands, ingress::HopperIngressMaps> ?
            ingress::IngressMember::HopperBF16 : ingress::IngressMember::HopperGeneral;
        static_assert(sizeof(output::PrefillOutputScratch) <= kDynamicBytes &&
            sizeof(cuda_detail::RawRingPackScratch) <= kDynamicBytes && Program != output::StripeProgram::All);
        const unsigned rows = a.rows.activeRows();
        visitGrid<GridRegion::PreSum>(a.visit, rows);
        static_assert(!Grouped || member == ingress::IngressMember::HopperBF16);
        constexpr auto arithmetic = Grouped ? IndexerArithmetic::HopperDirectQuery : IndexerArithmetic::Exact;
        if (!rows || a.member != member || a.bf16Trunk != Grouped || a.stripeDegree || blockDim.x != ingress::Threads ||
            sparse.access != Access || a.query.count != (selected ? 2u : 1u) || wo.splitHopper ||
            (wo.stripeReader == output::PrefillOutputStripeReader::PipelinedQ8) != (Program == output::StripeProgram::Pipelined) ||
            (selected && a.indexerArithmetic != arithmetic))
            cuda_detail::invalidDeviceState();
        extern __shared__ __align__(16) unsigned char rdcStorage[];
        auto *aligned = rdcStorage + ingress::hopperIngressSharedPadding(ingress::sharedAddress(rdcStorage));
        const auto grid = cooperative_groups::this_grid();
        ingress::countedIngressPhase<member, Operands, Grouped, region>(a, gridDim.x, op, aligned);
        grid.sync();
        if constexpr (selected && Grouped) scorePasses(score.indexer, aligned, rdcStorage);
        else if constexpr (selected)
            exact_index::publish<true>(score.indexer, rdcStorage, score.tile, score.firstCompetitivePosition);
        if constexpr (Access == CompressedAccess::None)
        {
            if constexpr (Grouped)
                cuda_detail::sparseAttentionBody<true, SparseAttentionArgs, NativePublication, true, true>(sparse, NativePublication{});
            else split_output::variableWindow(sparse, NativePublication{});
        }
        else
        {
            const cuda_detail::CountedPredecodedSparseArgs reader{sparse, scratch.decoded.operandImage,
                scratch.decoded.layout, gridDim.x};
            cuda_detail::sparseAttentionBody<true, cuda_detail::CountedPredecodedSparseArgs, NativePublication,
                false, true, false, false, Grouped ? cuda_detail::JoinedHeadLayout::Fixed512Rotary64 :
                    cuda_detail::JoinedHeadLayout::Original>(reader, NativePublication{});
        }
        grid.sync();
        auto &pack = *reinterpret_cast<cuda_detail::RawRingPackScratch *>(aligned);
        const unsigned first = rows - min(rows, static_cast<unsigned>(raw.window));
        for (auto r = first + blockIdx.x; r < rows; r += gridDim.x)
        {
            const auto start = cuda_detail::contiguousStart(raw.positions, int(r));
            cuda_detail::packRawRingRow<true>(raw, int(r), start + int(r), pack);
            __syncthreads();
        }
        auto &projection = *reinterpret_cast<output::PrefillOutputScratch *>(aligned);
        output::publishPrefillAttentionProjection<output::tiles::ResidentBK64TileDomain::AllCodebooks, Program>(
            wo, rows, projection, grid, [&] {
                const auto &w = wo.output;
                if (w.packs) output::wave::publishResidentDenseK32(w.input, w.reduction, rows, wo.bank, grid);
                ingress::projectNative(w, w.projections[0], rows, reinterpret_cast<ingress::Element *>(aligned), wo.bank, iq);
            });
    }

    /** @brief Bind the original tile policy once, before CUDA graph capture. */
    template<class Operands, output::StripeProgram Program, bool Grouped = false>
    const void *nativeWoEntry(CompressedAccess access)
    {
        switch (access)
        {
        case CompressedAccess::None:
            return reinterpret_cast<const void *>(countedNativeWoPreAttention<CompressedAccess::None, Operands, Program, Grouped>);
        case CompressedAccess::All:
            return reinterpret_cast<const void *>(countedNativeWoPreAttention<CompressedAccess::All, Operands, Program, Grouped>);
        case CompressedAccess::Selected:
            return reinterpret_cast<const void *>(countedNativeWoPreAttention<CompressedAccess::Selected, Operands, Program, Grouped>);
        }
        throw std::invalid_argument("DeepSeek-V4 native Wo requires a known key source");
    }
}

const void *prepareNativeWoJoined(CompressedAccess access, Ingress member, output::PrefillOutputStripeReader reader)
{
    if (!hopperNativeWo(member)) throw std::invalid_argument("DeepSeek-V4 native Wo requires a Hopper ingress owner");
    const auto select = [=]<class Operands, bool Grouped = false>() {
        return reader == output::PrefillOutputStripeReader::PipelinedQ8 ?
            nativeWoEntry<Operands, output::StripeProgram::Pipelined, Grouped>(access) :
            nativeWoEntry<Operands, output::StripeProgram::Direct, Grouped>(access);
    };
    if (member == Ingress::HopperNativeGrouped)
        return admitGeneralEntry(select.template operator()<ingress::HopperIngressMaps, true>());
    return admitGeneralEntry(member == Ingress::HopperNativeGeneral ?
        select.template operator()<ingress::HopperGeneralIngressOperands>() :
        select.template operator()<ingress::HopperIngressMaps>());
}
}
