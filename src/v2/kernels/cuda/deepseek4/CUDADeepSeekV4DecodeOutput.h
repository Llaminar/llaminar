/**
 * @file CUDADeepSeekV4DecodeOutput.h
 * @brief CUDA resident decode subprogram from the original attention output to the HC trunk.
 *
 * This boundary owns the output projection arithmetic, not KV publication,
 * routing, expert transport or stream ownership. Prepared weights, mutable
 * activations and the packed projection scratch are borrowed from the graph
 * and its admitted workspace. One cooperative invocation publishes either
 * a participant's FP32 projection partial for a graph collective or the
 * complete projection and ordered HC write when there is no collective.
 */
#pragma once

#include "collective/PeerPushReduction.h"
#include "kernels/cuda/gemm/CUDAOriginalDecodeProjection.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <variant>

namespace llaminar2::deepseek4::cuda
{
    using ::llaminar2::cuda::DecodeProjectionWeights;
    using ::llaminar2::cuda::FloatingDecodeProjection;
    using ::llaminar2::cuda::NativeDecodeProjection;

    /** @brief Complete original operand roots of the fixed one-row post-attention output component. */
    struct DecodeOutputBinding
    {
        GroupedProjectionArgs lowRank; ///< Original grouped wo_a input and intermediate publication.
        DecodeProjectionWeights outputWeights; ///< Immutable original wo_b prepared weight view.
        float *projection; ///< Fully reduced original FP32 wo_b value, retained for observers.
        HCWriteArgs trunk;  ///< Exact original post/comb/trunk and destination bindings.
        std::span<std::int8_t> codes; ///< Original dense code workspace, empty for floating weights.
        std::span<float> scales; ///< Original dense FP32 scale workspace, empty for floating weights.
    };

    /** @brief Original local output weights and FP32 result; this role has no access to the HC trunk. */
    struct AttentionOutputPartialBinding
    {
        GroupedProjectionArgs lowRank;
        DecodeProjectionWeights outputWeights;
        std::span<float> partial; ///< Complete hidden-width row bank, addressed only for live rows.
        int columns;             ///< Original hidden width, not the local low-rank K interval.
        std::span<std::int8_t> codes;
        std::span<float> scales;
        std::optional<RawStoreArgs> raw{}; ///< Optional original fixed-row raw retirement after sparse attention.
        PeerPushBinding sum{}; ///< Declared inline sum: push each finished column to the peers. The next kernel receives.
        std::span<std::uint16_t> splitPlanes{}; ///< Counted Hopper BF16 pair: one PMA-owned reusable activation bank.
    };

    /** @brief Compiled resident program and its sealed native resource admission. */
    class DecodeOutputProgram final
    {
    public:
        /**
         * @brief Resolve original native partition order and certify exact CUDA resident geometry.
         * @param device Participant owning the existing workspace and prepared weights.
         * @param binding Original complete wholly device-resident one-row operands.
         * @param workspaceGeneration Original owner generation, retained across capture and replay.
         * @param reserve Processor reservation for independently runnable explicit services.
         * @return Immutable ready-to-record native program. Invalid/unowned arithmetic fails admission.
         */
        [[nodiscard]] static DecodeOutputProgram prepare(DeviceId device, DecodeOutputBinding binding,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve);

        /**
         * @brief Prepare a resident one-row projection that ends before the graph-owned TP sum.
         * @param device Participant owning the local wo_a/wo_b operands and workspace.
         * @param binding Native local source rectangles and one exact FP32 partial row.
         * @param workspaceGeneration Original lease generation through replay.
         * @param reserve Processor reservation for concurrent original services.
         * @return Immutable ready-to-record producer with no HC side effect.
         */
        [[nodiscard]] static DecodeOutputProgram preparePartial(DeviceId device, AttentionOutputPartialBinding binding,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve);

        /** @brief Submit the single resident CUDA grid on the exact current capture stream. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;

        /** @return Number of issued CTAs, capped by both useful work and exact loaded residency. */
        [[nodiscard]] unsigned blocks() const noexcept { return blocks_; }
        /** @return Identity of the complete compiled grid, including its resolved original fold. */
        [[nodiscard]] std::uint64_t captureIdentity() const noexcept;

    private:
        /** @brief Only successfully resolved and admitted native launch bindings enter this representation. */
        using Binding = std::variant<DecodeOutputBinding, AttentionOutputPartialBinding>;
        DecodeOutputProgram(Binding binding, NativeCooperativeKernelAdmission native,
            unsigned blocks, unsigned partitions, unsigned blocksPerPartition)
            : binding_(binding), native_(native), blocks_(blocks), partitions_(partitions),
              blocks_per_partition_(blocksPerPartition) {}

        /** @brief Bind the semantic publication role to its compiled graph entry. */
        [[nodiscard]] static DecodeOutputProgram prepareRole(DeviceId device, Binding binding,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve);
        Binding binding_;
        NativeCooperativeKernelAdmission native_;
        unsigned blocks_, partitions_, blocks_per_partition_;
    };
} // namespace llaminar2::deepseek4::cuda
