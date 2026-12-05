/**
 * @file ROCmDeepSeekV4DecodeIngress.h
 * @brief Participant-local fixed-row ROCm compute up to the explicit attention and bank consumers.
 *
 * A typed declaration describes window, HCA or CSA input producers. Every
 * projection is an original prepared row contraction. No HIP graph or CPU
 * boundary is hidden behind a state/attention output.
 */
#pragma once

#include "backends/DeviceId.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/rocm/gemm/ROCmOriginalDecodeProjection.h"

#include <memory>
#include <optional>
#include <span>
#include <utility>

namespace llaminar2::deepseek4::rocm
{
    /** @brief Original prepared projection and retained FP32 destination. */
    struct DecodeProjectionOutput
    {
        ::llaminar2::rocm::DecodeProjectionWeights weights;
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
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @brief Cold-prepared complete pre-attention ROCm decode program. */
    class DecodeIngressProgram final
    {
    public:
        [[nodiscard]] static DecodeIngressProgram prepare(DeviceId device, const DecodeIngressBinding &binding,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve = {});
        void record(void *stream, std::uint64_t workspaceGeneration) const;
        [[nodiscard]] unsigned blocks() const noexcept;
    private:
        struct Impl;
        explicit DecodeIngressProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
}
