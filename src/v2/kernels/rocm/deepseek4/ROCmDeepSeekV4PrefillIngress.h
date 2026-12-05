/**
 * @file ROCmDeepSeekV4PrefillIngress.h
 * @brief Native pre-attention compute for an original live DeepSeek-V4 prefill prefix (HIP).
 *
 * Prefill and decode bind the same immutable operator roles and original
 * prepared representations, but retain distinct arithmetic/launch policies.
 * Local projections can publish their original completed compact intervals
 * and surviving carry inside the same grid. HIP has no device-updated work
 * nodes, so the live row prefix is captured as a bounded row-bucket family;
 * the device ticket selects the admitted member at replay.
 */
#pragma once

#include "ROCmDeepSeekV4DecodeIngress.h"
#include "kernels/common/DeviceRowRange.h"

namespace llaminar2::deepseek4::rocm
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
    };

    /** @brief One immutable row-bucket member of the retained prefill family. */
    struct PrefillIngressClass
    {
        unsigned rows = 0u; ///< Row-bucket extent covering the live prefix (power-of-two bucket).
    };

    /** @brief Cold-prepared complete pre-attention ROCm prefill program. */
    class PrefillIngressProgram final
    {
    public:
        [[nodiscard]] static PrefillIngressProgram prepare(DeviceId device, const PrefillIngressBinding &invocation,
            std::uint64_t workspaceGeneration);
        /** @brief Record the admitted row-bucket member behind one native capture. */
        void record(void *stream, std::uint64_t workspaceGeneration, const PrefillIngressClass &cls) const;
    private:
        struct Impl;
        explicit PrefillIngressProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::rocm
