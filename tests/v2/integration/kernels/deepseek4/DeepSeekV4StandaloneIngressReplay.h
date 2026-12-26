/** @file DeepSeekV4StandaloneIngressReplay.h
 * @brief The prefill ingress as a launch of its own: the reference phase of the pre-sum grid that contains it.
 */
#pragma once
#include "backends/DeviceId.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngress.h"
#include <cstdint>
#include <memory>

namespace llaminar2::deepseek4::cuda::test
{
    /** @brief Launch a production ingress image separately. A Hopper member uses the kernel of this replay, any other its own. */
    class StandaloneIngress final
    {
    public:
        /** @throws std::invalid_argument when the program lacks the residency that its phase is compiled for. */
        [[nodiscard]] static StandaloneIngress prepare(const PrefillIngressProgram &program,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        void record(void *stream, std::uint64_t generation) const;
    private:
        struct Impl;
        explicit StandaloneIngress(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
}
