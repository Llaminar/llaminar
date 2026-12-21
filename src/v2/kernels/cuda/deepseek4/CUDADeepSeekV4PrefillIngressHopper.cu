/** @file CUDADeepSeekV4PrefillIngressHopper.cu
 * @brief Non-RDC hot ingress and shared cold tensor-map/launch admission.
 */
#include "CUDADeepSeekV4PrefillIngressDevice.cuh"
#include "CUDADeepSeekV4PrefillIngressHopper.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "CUDADeepSeekV4PrefillIngressHopperProgram.cuh"
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4::cuda::ingress
{
namespace
{
void require(bool valid, const char *reason)
{
    if (!valid) throw std::invalid_argument(reason);
}
void check(cudaError_t status, const char *op)
{
    if (status!=cudaSuccess) throw std::runtime_error(std::string(op)+": "+cudaGetErrorString(status));
}
} // namespace

HopperIngressMaps bindHopperIngressMaps(const PrefillIngressArgs &a, std::span<std::uint16_t> bank, const QueryFP8Owners &owners)
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 split ingress cannot encode TMA descriptors during capture");
    const auto &mix=a.mix.projections[0];
    const auto layout=prefillIngressSplitLayout(a.rows.physicalRows(),a.mix.reduction,a.normalized.reduction,
        a.query.reduction,mix.columns);
    using Encoding = wave::ResidentProjectionEncoding;
    const bool hot = a.member == IngressMember::HopperBF16;
    require(a.member != IngressMember::Original && a.rows.countOwner() && a.mix.count==1 &&
        (!hot || mix.kind==Encoding::F32) && (mix.kind==Encoding::Packed || mix.floating) &&
        bank.data() && bank.size_bytes()>=layout.bytes() &&
        reinterpret_cast<std::uintptr_t>(bank.data())%kIngressSplitAlignment==0u,
        "DeepSeek-V4 split ingress requires the prepared HC role and admitted split bank");
    HopperIngressMaps maps{};
    maps.activation=bank.data();
    maps.mixerWeights=bank.data()+layout.activationWords;
    void *entry=nullptr;
    cudaDriverEntryPointQueryResult found{};
    check(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled",&entry,12000,cudaEnableDefault,&found),
        "DeepSeek-V4 split ingress tensor map driver lookup");
    require(entry && found==cudaDriverEntryPointSuccess,"DeepSeek-V4 split ingress requires the TMA descriptor encoder");
    const auto encode=reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(entry);
    const auto set=[&](CUtensorMap &target,const void *base,unsigned width,std::uint64_t height,unsigned boxHeight)
    {
        require(base && reinterpret_cast<std::uintptr_t>(base)%16u==0u && width && width%8u==0u && height &&
            height<=std::numeric_limits<std::int32_t>::max(), "DeepSeek-V4 split ingress has a foreign TMA operand");
        const cuuint64_t dims[]{width,height}, strides[]{width*sizeof(std::uint16_t)};
        const cuuint32_t box[]{K,boxHeight}, elements[]{1,1};
        const auto status=encode(&target,CU_TENSOR_MAP_DATA_TYPE_UINT16,2,const_cast<void *>(base),dims,strides,box,elements,
            CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (status!=CUDA_SUCCESS) throw std::invalid_argument("DeepSeek-V4 split ingress has no TMA descriptor: "+std::to_string(status));
    };
    const auto cap=ingressPad(a.rows.physicalRows(),M);
    for (unsigned i=0;i<3u;++i)
    {
        const auto k=i==0 ? a.mix.reduction : i==1 ? a.normalized.reduction : a.query.reduction;
        set(maps.a[i],maps.activation,ingressPad(k,K),cap,M);
    }
    if (hot && a.bf16Trunk)
    {
        require(a.mix.input && a.mix.reduction==16384u && reinterpret_cast<std::uintptr_t>(a.mix.input)%16u==0u,
            "DeepSeek-V4 BF16 trunk requires the released HC geometry");
        // Rows keep the FP32 pitch; rows past the physical extent are zero-filled by the descriptor.
        const cuuint64_t dims[]{16384u,static_cast<cuuint64_t>(a.rows.physicalRows())}, strides[]{16384u*sizeof(float)};
        const cuuint32_t box[]{K,M}, elements[]{1,1};
        const auto status=encode(&maps.trunk,CU_TENSOR_MAP_DATA_TYPE_UINT16,2,const_cast<void *>(static_cast<const void *>(a.mix.input)),
            dims,strides,box,elements,CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_128B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (status!=CUDA_SUCCESS) throw std::invalid_argument("DeepSeek-V4 BF16 trunk has no TMA descriptor: "+std::to_string(status));
    }
    if (mix.kind==Encoding::F32)
        set(maps.mixer,maps.mixerWeights,ingressPad(a.mix.reduction,K),
            ingressPad(mix.columns,kIngressMixTileN),kIngressMixTileN);
    const auto waveMaps=[&](auto &dst,const auto &w,bool norm)
    {
        for (unsigned i=0;i<w.count;++i)
        {
            const auto &p=w.projections[i];
            require((p.kind == Encoding::Packed || p.floating) && p.output && p.columns &&
                    (!hot || p.kind == Encoding::BF16),
                "DeepSeek-V4 split ingress lost its resolved immutable wave operand");
            if (p.kind != Encoding::BF16) continue; // Original FP32/FP16 or K32 input; no BF16 weight map.
            auto &m=dst[i];
            m.mapped=w.reduction%8u==0u && reinterpret_cast<std::uintptr_t>(p.floating)%16u==0u;
            if (m.mapped)
            {
                set(m.narrow,p.floating,w.reduction,p.columns,hopperIngressWidth(1u,p.columns));
                const bool pair=hot && norm && w.reduction==4096u && p.columns%128u==0;
                set(m.wide,p.floating,w.reduction,p.columns,pair?128u:hopperIngressWidth(513u,p.columns));
            }
        }
    };
    waveMaps(maps.normalized,a.normalized,true);
    if (!a.bf16Trunk) waveMaps(maps.query,a.query,false);
    if (a.bf16Trunk)
    {
        // Only the prefill maps consume the packed codes. Decode keeps its original BF16 GEMM.
        require(hot && a.query.count>=1u && a.query.count<=2u && a.query.reduction == 1024u &&
                a.queryFinish.headDim == 512 && a.queryFinish.rope.ropeDim == 64 &&
                a.queryOwner == QueryFinishOwner::CountedWarp &&
                (a.query.count == 1u || (a.indexFinish.heads == 64 && a.indexFinish.headDim == 128 &&
                    a.indexerArithmetic == IndexerArithmetic::HopperDirectQuery)),
            "DeepSeek-V4 FP8 query wave requires the released bottleneck geometry");
        const auto set8=[&](CUtensorMap &target,const void *base,std::uint64_t pitch,std::uint64_t height,unsigned boxRows)
        {
            const cuuint64_t dims[]{a.query.reduction,height}, strides[]{pitch};
            const cuuint32_t box[]{K,boxRows}, elements[]{1,1};
            const auto status=encode(&target,CU_TENSOR_MAP_DATA_TYPE_UINT8,2,const_cast<void *>(base),dims,strides,box,elements,
                CU_TENSOR_MAP_INTERLEAVE_NONE,CU_TENSOR_MAP_SWIZZLE_64B,CU_TENSOR_MAP_L2_PROMOTION_L2_128B,CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (status!=CUDA_SUCCESS) throw std::invalid_argument("DeepSeek-V4 FP8 query descriptor: "+std::to_string(status));
        };
        set8(maps.queryCodes,maps.activation,2u*std::uint64_t(a.query.reduction),cap,64u);
        for (unsigned i=0;i<a.query.count;++i)
        {
            const auto &p=a.query.projections[i];
            const auto &owner = owners.at(i);
            if (!owner || !owners.front()) throw std::invalid_argument("DeepSeek-V4 missing prepared query plane");
            owner->requireBinding({owners.front()->identity.layer, i ? QueryFP8Role::Indexer : QueryFP8Role::Main},
                                  owners.front()->ordinal, p.columns, a.query.reduction);
            set8(maps.query8[i].map,owner->codes,a.query.reduction,p.columns,256u);
            maps.query8[i].exponents=owner->exponents();
        }
    }
    else if (hot)
        for (unsigned i=0;i<a.query.count;++i)
        {
            const auto &p=a.query.projections[i];
            // Live rows may be partial; bind the map if any admitted prefix can pair.
            if (maps.query[i].mapped && pairedQueryGeometry(640u,p.columns,a.query.reduction) && cap>=640u)
                set(maps.pairedQuery[i],p.floating,a.query.reduction,p.columns,128u);
        }
    return maps;
}

const void *hopperIngressEntry(const PrefillIngressArgs &args)
{
    const auto member = args.member;
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 split ingress needs cold native admission");
    const auto *entry = [&]() -> const void * {
        switch (member)
        {
        case IngressMember::HopperBF16:
            if (args.bf16Trunk)
                return reinterpret_cast<const void *>(countedAttentionIngressHopperKernel<IngressMember::HopperBF16, HopperIngressMaps, true>);
            return reinterpret_cast<const void *>(countedAttentionIngressHopperKernel<IngressMember::HopperBF16>);
        case IngressMember::HopperGeneral:
            return hopperIngressGeneralEntry();
        case IngressMember::Original: throw std::invalid_argument("DeepSeek-V4 original ingress is not a Hopper split member");
        }
        throw std::invalid_argument("DeepSeek-V4 unknown Hopper ingress member");
    }();
    cudaFuncAttributes attributes{};
    check(cudaFuncGetAttributes(&attributes,entry),"DeepSeek-V4 split ingress compiled resources");
    const auto bytes = member == IngressMember::HopperGeneral ? kHopperGeneralIngressDynamicShared : kHopperIngressDynamicShared;
    if (attributes.maxDynamicSharedSizeBytes<int(bytes))
        check(cudaFuncSetAttribute(entry,cudaFuncAttributeMaxDynamicSharedMemorySize,bytes),
            "DeepSeek-V4 split ingress dynamic shared opt-in");
    return entry;
}
} // namespace llaminar2::deepseek4::cuda::ingress

#include "CUDADeepSeekV4CountedPreAttention.h"
#include "CUDADeepSeekV4PrefillOutputSplit.h"
#include "CUDADeepSeekV4RawRingPack.cuh"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "kernels/deepseek4/DeepSeekV4PrefillDecodedKV.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <limits>
#include <stdexcept>
#include <string>

#define DSV4_BACKEND_NAMESPACE cuda_detail
#define DSV4_SHFL_XOR(v, s) __shfl_xor_sync(0xffffffffu, v, s)
namespace llaminar2::deepseek4::cuda_detail
{
#include "kernels/deepseek4/DeepSeekV4IndexerIMMADevice.inc"
#include "kernels/deepseek4/DeepSeekV4SparseAttentionDevice.inc"
#include "CUDADeepSeekV4TransposedSparse.inc"
}
#undef DSV4_SHFL_XOR
#undef DSV4_BACKEND_NAMESPACE
#include "CUDADeepSeekV4FusedWoDevice.cuh"

#include "CUDADeepSeekV4JoinedIndexer.cuh"
#include "kernels/cuda/ops/CUDAPeerPushPrefixInline.cuh"
#include "kernels/deepseek4/DeepSeekV4StripedPass.h"
#include "CUDADeepSeekV4IndexerFP8Group.cuh"
#include "kernels/common/CountedIndexerPass.h"
#include "kernels/common/OrderedVisibleTileWork.h"
namespace llaminar2::deepseek4::cuda::pre_attention
{
namespace
{
    /** @brief Publish the original window or HCA query image and any compact keys
     * before sparse decoding borrows the ingress slab. All map operands remain references
     * to grid-constant storage for the whole TMA lifetime.
     */
    template<CompressedAccess Access, CountedRoutedArithmetic Family,
        SparseQueryImage Image = SparseQueryImage::FloatHeads>
    __global__ __launch_bounds__(256, 2) void countedUnindexedPreAttention(
        const __grid_constant__ ingress::PrefillIngressArgs a,
        const __grid_constant__ ingress::HopperIngressMaps maps,
        const __grid_constant__ split_output::FusedWoArguments f,
        const __grid_constant__ split_output::Descriptors out)
    {
        extern __shared__ __align__(1024) unsigned char storage[];
        static_assert(ingress::Threads == 256 && split_output::Threads == 256);
        static_assert(ingress::kHopperIngressDynamicShared <= kDynamicBytes && split_output::kDynamicShared <= kDynamicBytes);
        static_assert(Access == CompressedAccess::All || Access == CompressedAccess::None);
        if (a.query.count != 1 || a.stripeDegree || f.sparse.access != Access ||
            f.resident == 0 || f.resident > a.mix.projections[0].columns * a.mix.reduction / (4u * ingress::Threads) ||
            blockDim.x != ingress::Threads || ingress::sharedAddress(storage) % 1024) cuda_detail::invalidDeviceState();
        constexpr bool packed = Family == CountedRoutedArithmetic::GroupedBF16;
        ingress::countedIngressPhase<ingress::IngressMember::HopperBF16, ingress::HopperIngressMaps, packed,
            ingress::IngressRegion::JoinedUnindexed>(
            a, f.resident, maps, storage);
        cooperative_groups::this_grid().sync();
        // A packed residual does not imply a transposed query. Exhaustive
        // terminal and narrow shards consume the original decoded K16 image.
        static_assert(Image == SparseQueryImage::FloatHeads || (packed && Access == CompressedAccess::All));
        constexpr auto reader = Access == CompressedAccess::None ? split_output::FusedWoMember::Window :
            Image == SparseQueryImage::TransposedBF16 ? split_output::FusedWoMember::Transposed : split_output::FusedWoMember::Decoded;
        split_output::fusedWoPhase<reader, true>(f, out, storage);
    }
    namespace wire = ::llaminar2::cuda::peer_push_row_sharded;
    /** @brief Counted score and top-k, confined to the retired ingress slab. */
    __device__ __forceinline__ void scorePasses(const IndexerTopKArgs &args, unsigned char *storage, const PeerPushPrefixBinding &exchange)
    {
        using Bank = indexer_fp8::GroupStorage<2>;
        static_assert(sizeof(Bank) <= kDynamicBytes);
        const auto rows = static_cast<unsigned>(cuda_detail::liveRows(args.extent));
        if (!rows || args.positions[0] < 0 || args.topK != 512 || args.ratio != 4)
            cuda_detail::invalidDeviceState();
        const unsigned start = args.positions[0];
        const auto pass = CountedIndexerPass::forChunk(start, rows, 4, args.topK, args.poolRows, args.scoreRows);
        if (!pass.rows) cuda_detail::invalidDeviceState();
        const auto grid = cooperative_groups::this_grid();
        const bool striped = args.stripeDegree != 0;
        const auto stripe = striped ? ShortlistStripe::make(args.stripeDegree, args.stripeRank, args.extent.rows, start, rows) : ShortlistStripe{};
        const unsigned total = striped ? stripe.local : rows;
        const unsigned batch = striped ? stripedBatch(stripe, pass.rows) : pass.rows;
        if (striped && total && (!pass.pitch || !batch || batch > pass.rows)) cuda_detail::invalidDeviceState();
        for (unsigned base = 0; base < total;)
        {
            const unsigned count = min(batch, total - base);
            const auto span = OrderedVisibleTileSpan::atOrAfter(start + (striped ? stripe.query(base) : base), count, ShortlistStripe::threshold);
            if (span.rows && pass.pitch)
            {
                indexer_fp8::scoreRowGroups(args, start, base, span.skipped, span.rows, pass.pitch,
                    *reinterpret_cast<Bank *>(storage), stripe);
                grid.sync();
            }
            auto &radix = counted_indexer::radixBank(storage);
            for (unsigned r = block(); r < count; r += stride())
            {
                const auto visible = counted_indexer::visibleKeys(args, start + (striped ? stripe.query(base+r) : base+r));
                counted_indexer::publishShortlistRow<256>(args, base + r, r, visible, true, pass.pitch,
                    radix, counted_indexer::radixStageWords());
                __syncthreads();
            }
            base += count;
            grid.sync(); // retire all readers before score reuse or sparse consumption
        }
        if (striped && stripe.sent) {
            if (wire::gatherPrefix(exchange, args.selected, stripe.sent, stripe.stride)) cuda_detail::invalidDeviceState();
            grid.sync();
        }
    }
    /** @brief After the last score read, the retired index query image becomes
     * the rank-major receive bank. No sparse CTA reads it before the collective
     * phase and all local suffix writers have joined. Empty stripes touch no peer.
     */
    template<split_output::FusedWoMember Member, CountedRoutedArithmetic Family>
    __global__ __launch_bounds__(256, 2) void countedSelectedPreAttention(
        const __grid_constant__ ingress::PrefillIngressArgs a,
        const __grid_constant__ ingress::HopperIngressMaps maps,
        const __grid_constant__ split_output::FusedWoArguments f,
        const __grid_constant__ split_output::Descriptors out,
        const __grid_constant__ IndexerTopKArgs index,
        const __grid_constant__ PeerPushPrefixBinding exchange)
    {
        extern __shared__ __align__(1024) unsigned char storage[];
        if (a.query.count != 2 || a.stripeDegree != index.stripeDegree || f.sparse.access != CompressedAccess::Selected ||
            f.resident == 0 || f.resident > a.mix.projections[0].columns * a.mix.reduction / (4u * ingress::Threads) ||
            blockDim.x != ingress::Threads || ingress::sharedAddress(storage) % 1024) cuda_detail::invalidDeviceState();
        constexpr bool packed = Family == CountedRoutedArithmetic::GroupedBF16;
        static_assert(packed || Member == split_output::FusedWoMember::Decoded);
        ingress::countedIngressPhase<ingress::IngressMember::HopperBF16, ingress::HopperIngressMaps, packed,
            ingress::IngressRegion::JoinedIndexed>(
            a, f.resident, maps, storage);
        cooperative_groups::this_grid().sync();
        if constexpr (packed) scorePasses(index, storage, exchange);
        else exact_index::publish(index, storage);
        split_output::fusedWoPhase<Member, true>(f, out, storage);
    }

}

const void *prepareJoined(CompressedAccess access, SparseQueryImage image, CountedRoutedArithmetic family)
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 joined prefill requires cold resource admission");
    const auto *entry = [access, image, family]() -> const void * {
        constexpr auto grouped = CountedRoutedArithmetic::GroupedBF16;
        constexpr auto exact = CountedRoutedArithmetic::ExactQ8;
        if (family == exact && image == SparseQueryImage::FloatHeads)
        {
            switch (access)
            {
            case CompressedAccess::None: return reinterpret_cast<const void *>(countedUnindexedPreAttention<CompressedAccess::None, exact>);
#if defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
            case CompressedAccess::All: return reinterpret_cast<const void *>(countedUnindexedPreAttention<CompressedAccess::All, exact>);
            case CompressedAccess::Selected: return reinterpret_cast<const void *>(countedSelectedPreAttention<split_output::FusedWoMember::Decoded, exact>);
#endif
            default: break;
            }
        }
        if (family != grouped) throw std::invalid_argument("DeepSeek-V4 exact pre-sum requires the original FP32 query reader");
        switch (access)
        {
        case CompressedAccess::All:
            if (image == SparseQueryImage::TransposedBF16)
                return reinterpret_cast<const void *>(countedUnindexedPreAttention<CompressedAccess::All, grouped, SparseQueryImage::TransposedBF16>);
#if defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
            if (image == SparseQueryImage::FloatHeads)
                return reinterpret_cast<const void *>(countedUnindexedPreAttention<CompressedAccess::All, grouped>);
#endif
            throw std::invalid_argument("DeepSeek-V4 joined HCA requires a compiled sparse query reader");
        case CompressedAccess::None: return reinterpret_cast<const void *>(countedUnindexedPreAttention<CompressedAccess::None, grouped>);
        case CompressedAccess::Selected:
            if (image == SparseQueryImage::TransposedBF16)
                return reinterpret_cast<const void *>(countedSelectedPreAttention<split_output::FusedWoMember::Transposed, grouped>);
#if defined(LLAMINAR_CUDA_DSV4_DECODED_SPARSE_RN_BF16)
            if (image == SparseQueryImage::FloatHeads)
                return reinterpret_cast<const void *>(countedSelectedPreAttention<split_output::FusedWoMember::Decoded, grouped>);
#endif
            throw std::invalid_argument("DeepSeek-V4 joined CSA requires a compiled sparse query reader");
        }
        throw std::invalid_argument("DeepSeek-V4 joined prefill requires a known compressed reader");
    }();
    cudaFuncAttributes attrs{};
    auto status = cudaFuncGetAttributes(&attrs, entry);
    if (status == cudaSuccess && attrs.maxDynamicSharedSizeBytes < int(kDynamicBytes))
        status = cudaFuncSetAttribute(entry, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynamicBytes);
    if (status != cudaSuccess) throw std::runtime_error(std::string("DeepSeek-V4 joined prefill: ") + cudaGetErrorString(status));
    if (attrs.localSizeBytes || attrs.numRegs > 128)
        throw std::invalid_argument("DeepSeek-V4 joined prefill requires a spill-free two-CTA image");
    return entry;
}
}
