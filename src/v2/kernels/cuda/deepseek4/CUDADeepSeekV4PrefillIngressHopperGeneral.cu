/**
 * @file CUDADeepSeekV4PrefillIngressHopperGeneral.cu
 * @brief Link boundary for the cold Hopper projection member.
 *
 * Keeping this object separate lets the general program call resident
 * device leaves without putting the hot all-BF16 body through device link.
 */
#include "kernels/cuda/ops/CUDAInlineBankSum.cuh"
#include "CUDADeepSeekV4PrefillIngressHopperProgram.cuh"

namespace llaminar2::deepseek4::cuda::ingress
{
const void *hopperIngressGeneralEntry()
{
    return reinterpret_cast<const void *>(
        countedAttentionIngressHopperKernel<IngressMember::HopperGeneral, HopperGeneralIngressOperands>);
}
} // namespace llaminar2::deepseek4::cuda::ingress

#if defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
#include "CUDADeepSeekV4JoinedSparse.cuh"
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4::cuda::pre_attention
{
namespace
{
    /** @brief Join original-weight ingress to BF16 Wo without changing the
     * accumulator or the K32 leaf roster. The general member owns one CTA
     * per SM. Its ingress and output rings align their own shared views;
     * radix selection needs the unshifted base for its dynamic word count.
     */
    template<CompressedAccess Access, class Operands>
    __global__ __launch_bounds__(256, 1) void countedGeneralPreAttention(
        const __grid_constant__ ingress::PrefillIngressArgs a,
        const __grid_constant__ Operands op,
        const __grid_constant__ split_output::FusedWoArguments f,
        const __grid_constant__ split_output::Descriptors out,
        const __grid_constant__ counted_indexer::JoinedScoreWork score)
    {
        visitGrid<GridRegion::PreSum>(a.visit, a.rows);
        constexpr bool selected = Access == CompressedAccess::Selected;
        constexpr auto region = selected ? ingress::IngressRegion::VariableIndexed : ingress::IngressRegion::VariableUnindexed;
        constexpr auto member = std::is_same_v<Operands, ingress::HopperIngressMaps> ?
            ingress::IngressMember::HopperBF16 : ingress::IngressMember::HopperGeneral;
        constexpr auto reader = Access == CompressedAccess::None ? split_output::FusedWoMember::Window :
            split_output::FusedWoMember::Decoded;
        static_assert(ingress::kHopperGeneralIngressDynamicShared <= kGeneralDynamicBytes &&
            split_output::kFusedWoDynamicShared <= kGeneralDynamicBytes);
        if (a.member != member || a.bf16Trunk || a.stripeDegree ||
            blockDim.x != ingress::Threads || gridDim.x > f.resident || f.sparse.access != Access ||
            a.query.count != (selected ? 2u : 1u) || (selected && a.indexerArithmetic != IndexerArithmetic::Exact))
            cuda_detail::invalidDeviceState();
        extern __shared__ __align__(16) unsigned char rdcStorage[];
        auto *aligned = rdcStorage + ingress::hopperIngressSharedPadding(ingress::sharedAddress(rdcStorage));
        ingress::countedIngressPhase<member, Operands, false, region>(a, gridDim.x, op, aligned);
        cooperative_groups::this_grid().sync();
        if constexpr (selected)
            exact_index::publish<true>(score.indexer, rdcStorage, score.tile, score.firstCompetitivePosition);
        split_output::fusedWoPhase<reader, true, true>(f, out, rdcStorage);
    }
}

static const void *admitGeneralEntry(const void *entry);

const void *prepareGeneralJoined(CompressedAccess access, Ingress contract)
{
    const auto entry = [access]<class Operands>() -> const void * {
        switch (access)
        {
        case CompressedAccess::None: return reinterpret_cast<const void *>(countedGeneralPreAttention<CompressedAccess::None, Operands>);
        case CompressedAccess::All: return reinterpret_cast<const void *>(countedGeneralPreAttention<CompressedAccess::All, Operands>);
        case CompressedAccess::Selected: return reinterpret_cast<const void *>(countedGeneralPreAttention<CompressedAccess::Selected, Operands>);
        }
        throw std::invalid_argument("DeepSeek-V4 general pre-sum requires a known key source");
    };
    if (contract == Ingress::HopperVariable)
        return admitGeneralEntry(entry.template operator()<ingress::HopperIngressMaps>());
    if (contract == Ingress::HopperGeneral)
        return admitGeneralEntry(entry.template operator()<ingress::HopperGeneralIngressOperands>());
    throw std::invalid_argument("DeepSeek-V4 variable split Wo requires its original ingress maps");
}

/** @brief Both split and original Wo members require the RDC alignment envelope. */
static const void *admitGeneralEntry(const void *entry)
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 general pre-sum requires cold admission");
    cudaFuncAttributes attr{};
    auto status = cudaFuncGetAttributes(&attr, entry);
    if (status == cudaSuccess && attr.maxDynamicSharedSizeBytes < int(kGeneralDynamicBytes))
        status = cudaFuncSetAttribute(entry, cudaFuncAttributeMaxDynamicSharedMemorySize, kGeneralDynamicBytes);
    if (status != cudaSuccess) throw std::runtime_error(std::string("DeepSeek-V4 general pre-sum: ") + cudaGetErrorString(status));
    if (attr.localSizeBytes || attr.numRegs > 255)
        throw std::invalid_argument("DeepSeek-V4 general pre-sum requires a spill-free original-weight image");
    return entry;
}
}
#include "CUDADeepSeekV4HopperNativeWo.cuh"
#endif
