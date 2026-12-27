/**
 * @file CUDADeepSeekV4PrefillIngressImage.h
 * @brief Sealed operands of one prefill ingress, shared by its own launch and the pre-sum grid that contains it.
 */
#pragma once
#include "CUDADeepSeekV4PrefillIngress.h"
#include "CUDADeepSeekV4PrefillIngressDevice.cuh"
#include "CUDADeepSeekV4PrefillIngressHopper.h"
#include <optional>
#include <variant>

namespace llaminar2::deepseek4::cuda
{
/** @brief Immutable operands, and the admission of the members that launch on their own. */
struct PrefillIngressProgram::Impl
{
    ingress::PrefillIngressArgs arguments;
    DeviceId device;
    std::uint64_t generation;
    std::optional<NativeCooperativeKernelAdmission> native; ///< Absent for a Hopper member: the pre-sum grid launches it.
    std::optional<GroupedProjectionArgs> draftMixer;
    using SplitOperands = std::variant<std::monostate, ingress::HopperIngressMaps, ingress::HopperGeneralIngressOperands>;
    SplitOperands splitOperands;
};
} // namespace llaminar2::deepseek4::cuda
