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

HopperIngressMaps bindHopperIngressMaps(const PrefillIngressArgs &a, std::span<std::uint16_t> bank)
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
    if (mix.kind==Encoding::F32)
        set(maps.mixer,maps.mixerWeights,ingressPad(a.mix.reduction,K),
            ingressPad(mix.columns,kIngressMixTileN),kIngressMixTileN);
    const auto waveMaps=[&](auto &dst,const auto &w)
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
                set(m.wide,p.floating,w.reduction,p.columns,hopperIngressWidth(513u,p.columns));
            }
        }
    };
    waveMaps(maps.normalized,a.normalized);
    waveMaps(maps.query,a.query);
    if (hot)
        for (unsigned i=0;i<a.query.count;++i)
        {
            const auto &p=a.query.projections[i];
            // Live rows may be partial; bind the map if any admitted prefix can pair.
            if (maps.query[i].mapped && pairedQueryGeometry(640u,p.columns,a.query.reduction) && cap>=640u)
                set(maps.pairedQuery[i],p.floating,a.query.reduction,p.columns,128u);
        }
    return maps;
}

const void *hopperIngressEntry(IngressMember member)
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 split ingress needs cold native admission");
    const auto *entry = [&]() -> const void * {
        switch (member)
        {
        case IngressMember::HopperBF16:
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
