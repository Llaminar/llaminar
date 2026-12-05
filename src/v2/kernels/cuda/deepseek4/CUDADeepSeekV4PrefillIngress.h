/**
 * @file CUDADeepSeekV4PrefillIngress.h
 * @brief Native pre-attention compute for an original live DeepSeek-V4 prefill prefix.
 *
 * Prefill and decode bind the same immutable operator roles and original
 * prepared representations, but retain distinct arithmetic/launch policies.
 * Local projections can publish their original completed compact intervals
 * and surviving carry inside the same grid. These are explicit typed state
 * roles; CSA selection and sparse attention remain external consumers.
 */
#pragma once
#include "kernels/common/NativeCooperativeKernel.h"

#include "CUDADeepSeekV4DecodeIngress.h"
#include "kernels/common/DeviceRowRange.h"

namespace llaminar2::deepseek4::cuda
{
    /** @brief Original compact-state pair: old carry and its authorized exact writable aliases. */
    struct PrefillCompactStateBinding
    {
        CompressorPoolArgs pool;
        float *stateKV;
        float *stateScore;
    };

    /** @brief The original prefix authority and position storage are borrowed for the whole capture. */
    struct PrefillIngressBinding
    {
        DeviceRowRange rows;
        DecodeIngressBinding operators; ///< Same physical roles; extent is the original prefill prefix, not M1.
        std::optional<PrefillCompactStateBinding> compressedAttention;
        std::optional<PrefillCompactStateBinding> compressedIndexer;
        std::optional<HCWriteArgs> priorFFN; ///< Original reduced FFN publication at this ingress boundary.
    };

    /** @brief Cold-prepared complete pre-attention CUDA prefill program. */
    class PrefillIngressProgram final
    {
    public:
        /** @brief Validate original views, full prefill arena pack banks and exact compiled cooperative occupancy. */
        [[nodiscard]] static PrefillIngressProgram prepare(DeviceId device, const PrefillIngressBinding &invocation,
            std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /** @brief Record one cooperative compute node from the exact live prefix, disabled on empty work. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
    private:
        friend class DenseTPPrefillGridControl;
        struct Impl;
        /** @brief Construct from a backend-owned immutable capture image. */
        explicit PrefillIngressProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::cuda
