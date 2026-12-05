/**
 * @file CUDADeepSeekV4DecodeIngress.h
 * @brief Participant-local fixed-row CUDA compute up to the explicit attention and bank consumers.
 *
 * A typed declaration describes window, HCA or CSA input producers. Every
 * projection is an original prepared row contraction. No CUDA graph or CPU
 * boundary is hidden behind a state/attention output.
 */
#pragma once

#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/cuda/gemm/CUDAOriginalDecodeProjection.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace llaminar2::deepseek4::cuda
{
    /** @brief Original prepared projection and retained FP32 destination. */
    struct DecodeProjectionOutput
    {
        ::llaminar2::cuda::DecodeProjectionWeights weights;
        float *output;
        int columns;
    };

    /** @brief Original dense projections for one explicit compressor state writer. */
    struct DecodeCompressorInputs
    {
        DecodeProjectionOutput kv;
        DecodeProjectionOutput score;
    };

    /** @brief Original CSA-only producers; no attention score or indexer pool update is performed here. */
    struct DecodeIndexerInputs
    {
        DecodeCompressorInputs compressor;
        DecodeProjectionOutput weights;
        DecodeProjectionOutput query;
        HeadNormRopeArgs queryFinish;
    };

    /** @brief Complete fixed decode compute bindings, excluding attention and bank mutations. */
    struct DecodeIngressBinding
    {
        DecodeProjectionOutput mixes;
        HCReadArgs read;
        DecodeProjectionOutput queryA;
        HeadNormRopeArgs queryBottleneck;
        DecodeProjectionOutput queryB;
        HeadNormRopeArgs queryFinish;
        DecodeProjectionOutput rawKV;
        HeadNormRopeArgs rawFinish;
        std::optional<DecodeCompressorInputs> compressor;
        std::optional<DecodeIndexerInputs> indexer;
        std::span<std::int8_t> codes;
        std::span<float> scales;
        std::optional<HCWriteArgs> priorFFN; ///< Original preceding reduced FFN publication.
    };

    /** @brief Cold-prepared complete pre-attention CUDA decode program. */
    class DecodeIngressProgram final
    {
    public:
        /** @brief Resolve original schedules and admit one exact cooperative CUDA grid. */
        [[nodiscard]] static DecodeIngressProgram prepare(DeviceId device, const DecodeIngressBinding &invocation,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve);
        /** @brief Record exactly the admitted compute node on its explicit worker stream. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
        /** @return Resident work bound derived from this invocation's actual tasks. */
        [[nodiscard]] unsigned blocks() const noexcept;
    private:
        struct Impl;
        /** @brief Construct only after backend arithmetic and residency admission. */
        explicit DecodeIngressProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::cuda
