/** @file DeepSeekV4StandaloneIngressReplay.cu
 * @brief Test-only launch of the hot Hopper ingress, and the host side for both Hopper members.
 */
#include "DeepSeekV4StandaloneIngressReplay.h"
#include "kernels/cuda/ops/CUDAInlineBankSum.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressImage.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressHopperProgram.cuh"
#include "DeepSeekV4StandaloneIngressKernel.cuh"
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4::cuda::test
{
struct PrefillIngressReplayAccess
{
    static const auto &image(const PrefillIngressProgram &program) { return program.impl_; }
    using Image = PrefillIngressProgram::Impl;
};

namespace
{
    using Native = NativeCooperativeKernelBoundary<NativeCooperativeBackend::CUDA>;

    /** @brief Size the separate launch from the live row count, like the controller of the pre-sum grid. */
    __global__ void selectStandaloneIngress(cudaGraphDeviceNode_t handle, const __grid_constant__ ingress::PrefillIngressArgs a,
        unsigned resident)
    {
        const auto grid = ingress::prefillIngressGrid(a, static_cast<unsigned>(a.rows.activeRows()), resident);
        if (grid && cudaGraphKernelNodeSetGridDim(handle, dim3(grid)) != cudaSuccess) __trap();
        if (cudaGraphKernelNodeSetEnabled(handle, grid != 0u) != cudaSuccess) __trap();
    }

    void check(cudaError_t status, const char *op)
    {
        if (status != cudaSuccess) throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
    }
}

struct StandaloneIngress::Impl
{
    PrefillIngressProgram program;
    std::shared_ptr<const PrefillIngressReplayAccess::Image> image;
    std::optional<NativeCooperativeKernelAdmission> native; ///< Absent when the program launches itself.
};

StandaloneIngress StandaloneIngress::prepare(const PrefillIngressProgram &program, NativeCoResidencyReservation reserve)
{
    const auto &image = PrefillIngressReplayAccess::image(program);
    std::optional<NativeCooperativeKernelAdmission> native;
    using Member = ingress::IngressMember;
    if (const auto member = image->arguments.member; member != Member::Original)
    {
        const bool general = member == Member::HopperGeneral;
        const auto *entry = general ? ingress::standaloneGeneralEntry() : image->arguments.bf16Trunk
            ? reinterpret_cast<const void *>(ingress::standaloneIngress<Member::HopperBF16, ingress::HopperIngressMaps, true>)
            : reinterpret_cast<const void *>(ingress::standaloneIngress<Member::HopperBF16, ingress::HopperIngressMaps, false>);
        const auto shared = general ? ingress::kHopperGeneralIngressDynamicShared : ingress::kHopperIngressDynamicShared;
        check(cudaFuncSetAttribute(entry, cudaFuncAttributeMaxDynamicSharedMemorySize, shared), "standalone ingress shared memory");
        native.emplace(Native::prepare(image->device, entry, cuda_detail::kThreads, shared, image->generation,
            NativeResidentLaunchPolicy::Cooperative, reserve));
        const auto &resources = native->resources();
        if (general ? resources.registers_per_thread > 255u || resources.private_bytes != 0u : resources.blocks_per_processor != 2u)
            throw std::invalid_argument("standalone ingress lost its compiled residency");
    }
    return StandaloneIngress(std::make_shared<const Impl>(Impl{program, image, std::move(native)}));
}

void StandaloneIngress::record(void *stream, std::uint64_t generation) const
{
    if (!impl_->native) return impl_->program.record(stream, generation);
    const auto &native = *impl_->native;
    if (!stream || generation != native.generation()) throw std::invalid_argument("standalone ingress needs its stream and generation");
    auto args = impl_->image->arguments;
    auto resident = native.maximumGrid();
    cudaGraphDeviceNode_t handle{};
    void *controlArgs[]{&handle, &args, &resident};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(selectStandaloneIngress);
    control.gridDim = control.blockDim = dim3(1u);
    control.kernelParams = controlArgs;
    std::visit([&](auto operands) {
        if constexpr (std::is_same_v<decltype(operands), std::monostate>) throw std::logic_error("standalone ingress has no operands");
        else
        {
            void *params[]{&args, &resident, &operands};
            cudaKernelNodeParams work{};
            work.func = const_cast<void *>(native.function());
            work.gridDim = dim3(1u);
            work.blockDim = dim3(native.threads());
            work.sharedMemBytes = static_cast<unsigned>(native.dynamicSharedBytes());
            work.kernelParams = params;
            check(appendCUDADeferredKernelLaunch(static_cast<cudaStream_t>(stream), control, 3u, work,
                CUDACapturedKernelGrid::Cooperative), "standalone ingress recording");
        }
    }, impl_->image->splitOperands);
}
}
