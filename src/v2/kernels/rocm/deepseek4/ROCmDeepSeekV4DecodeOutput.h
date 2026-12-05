/**
 * @file ROCmDeepSeekV4DecodeOutput.h
 * @brief ROCm resident decode subprogram from the original attention output to the HC trunk.
 *
 * This boundary owns the output projection arithmetic, not KV publication,
 * routing, expert transport or stream ownership. Prepared weights, mutable
 * activations and the packed projection scratch are borrowed from the graph
 * and its admitted workspace. One cooperative invocation executes the two
 * dependent projections and ordered HC write in one native grid.
 */
#pragma once

#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/common/NativeEmbeddingIQTables.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/rocm/gemm/ROCmOriginalDecodeProjection.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <variant>

namespace llaminar2::deepseek4::rocm
{
    using ::llaminar2::rocm::DecodeProjectionWeights;
    using ::llaminar2::rocm::FloatingDecodeProjection;
    using ::llaminar2::rocm::NativeDecodeProjection;

    /** @brief Complete original operand roots of the fixed one-row post-attention output component. */
    struct DecodeOutputBinding
    {
        GroupedProjectionArgs lowRank; ///< Original grouped wo_a input and intermediate publication.
        DecodeProjectionWeights outputWeights; ///< Immutable original wo_b prepared weight view.
        float *projection; ///< Fully reduced original FP32 wo_b value, retained for observers.
        HCWriteArgs trunk;  ///< Exact original post/comb/trunk and destination bindings.
        std::span<std::int8_t> codes; ///< Original dense code workspace, empty for floating weights.
        std::span<float> scales; ///< Original dense FP32 scale workspace, empty for floating weights.
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @brief Compiled resident program and its sealed native resource admission. */
    class DecodeOutputProgram final
    {
    public:
        [[nodiscard]] static DecodeOutputProgram prepare(DeviceId device, DecodeOutputBinding binding,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve);
        void record(void *stream, std::uint64_t workspaceGeneration) const;
        [[nodiscard]] unsigned blocks() const noexcept { return blocks_; }
        [[nodiscard]] std::uint64_t captureIdentity() const noexcept;
    private:
        DecodeOutputProgram(DecodeOutputBinding binding, NativeCooperativeKernelAdmission native,
            unsigned blocks, unsigned partitions, unsigned blocksPerPartition)
            : binding_(binding), native_(native), blocks_(blocks), partitions_(partitions),
              blocks_per_partition_(blocksPerPartition) {}
        DecodeOutputBinding binding_;
        NativeCooperativeKernelAdmission native_;
        unsigned blocks_, partitions_, blocks_per_partition_;
    };
} // namespace llaminar2::deepseek4::rocm
