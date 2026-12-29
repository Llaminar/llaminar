/**
 * @file CUDADeepSeekV4DecodeIngress.inc
 * @brief Standalone DecodeIngressProgram kernels and host entry points.
 */
#include "CUDADeepSeekV4DecodeIngressCommon.cuh"

namespace llaminar2::deepseek4::cuda
{
namespace
{
    /** @brief Independent ingress for regions ending at the query publication. */
    template<bool GeneralNative, bool Lookahead = false>
    __global__ __launch_bounds__(cuda_detail::kThreads, kIngressTargetCTAs<GeneralNative>)
    void decodeAttentionIngressKernel(const __grid_constant__ DecodeIngressArgs args)
    {
        __shared__ IngressScratch scratch;
        executeDecodeIngress<GeneralNative>(args, scratch, cooperative_groups::this_grid(), Lookahead);
    }

}

/** @brief Host-only sealed exact grid and immutable device argument image. */
struct DecodeIngressProgram::Impl
{
    DecodeIngressArgs args;
    NativeCooperativeKernelAdmission native;
    unsigned blocks;
};

DecodeIngressProgram DecodeIngressProgram::prepare(DeviceId device, const DecodeIngressBinding &inv,
    std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve)
{
    const auto [args, general, lookahead, packed] = prepareIngressOperands(device, inv);
    const auto fn = lookahead ? (general ? reinterpret_cast<const void *>(&decodeAttentionIngressKernel<true, true>)
                                         : reinterpret_cast<const void *>(&decodeAttentionIngressKernel<false, true>))
                            : general ? reinterpret_cast<const void *>(&decodeAttentionIngressKernel<true>)
                            : reinterpret_cast<const void *>(&decodeAttentionIngressKernel<false>);
    const auto native = IngressBoundary::prepare(device, fn, cuda_detail::kThreads, 0u, workspaceGeneration,
        NativeResidentLaunchPolicy::Cooperative, reserve);
    const auto work = ingressLiveBlocks(args, packed);
    return DecodeIngressProgram(std::make_shared<const Impl>(Impl{args, native, std::min(work, native.maximumGrid())}));
}

void DecodeIngressProgram::record(void *stream, std::uint64_t workspaceGeneration) const
{
    // The CUDA launch API copies the selected parameter image into the node;
    // no mutable host replica of positions, projection or bank state exists.
    auto args = impl_->args;
    void *params[]{&args};
    IngressBoundary::launch(impl_->native, params, impl_->blocks, stream, workspaceGeneration);
}

unsigned DecodeIngressProgram::blocks() const noexcept { return impl_->blocks; }
} // namespace llaminar2::deepseek4::cuda
