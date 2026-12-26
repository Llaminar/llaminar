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
#include "CUDADeepSeekV4CountedHC.h"
#include "kernels/deepseek4/DeepSeekV4ProjectionFP8Planes.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "kernels/common/DeviceRowRange.h"

namespace llaminar2::deepseek4::cuda
{
    /** @brief The original prefix authority and position storage are borrowed for the whole capture. */
    struct PrefillIngressBinding
    {
        DeviceRowRange rows;
        DecodeIngressBinding operators; ///< Same physical roles; extent is the original prefill prefix, not M1.
        std::optional<IngressCompactStateBinding> compressedAttention;
        std::optional<IngressCompactStateBinding> compressedIndexer;
        std::optional<IngressFFN> priorFFN; ///< Original FFN publications at this ingress boundary.
        std::optional<DSparkHCTape> priorTape; ///< DSpark mean of the completed FP32 trunk.
        /// Original projection family selected by the graph owner from the admitted topology.
        PrefillQueryArithmetic queryArithmetic = PrefillQueryArithmetic::OriginalFP32;
        IndexerArithmetic indexerArithmetic = IndexerArithmetic::Exact; ///< Shared dense-TP shortlist contract.
        bool fusedSparseQuery = false; ///< Main query consumer is the fused predecoded sparse owner (BF16 operand).
        bool bf16Trunk = false; ///< forward-wide BF16 residual trunk.
        QueryFP8Owners queryWeights{}; ///< Retained by the preparation stage, never passed to device code.
        std::span<std::uint16_t> splitPlanes; ///< Exact retained PMA bank for the Hopper dense TP member.
    };

    class VerifierPreSumProgram;
    namespace test { struct PrefillIngressReplayAccess; }

    /** @brief Cold-prepared complete pre-attention CUDA prefill program. */
    class PrefillIngressProgram final
    {
    public:
        /** @brief Validate original views, full prefill arena pack banks and exact compiled cooperative occupancy. */
        /**
         * @brief Prepare original grouped target projections for one exact-width verifier child.
         * @param device Original participant.
         * @param invocation Prepared original projections, fixed row extent and disjoint workspace.
         * @param workspaceGeneration Identity of the retained workspace.
         * @param priorTape Optional DSpark mean of the trunk completed by the invocation's preceding FFN.
         * @return Cooperative program that completes that FFN and produces projections; bank stages own all cache writes.
         */
        [[nodiscard]] static PrefillIngressProgram prepareExactProjections(DeviceId device,
            const DecodeIngressBinding &invocation, std::uint64_t workspaceGeneration,
            const std::optional<DSparkHCTape> &priorTape = {});

        [[nodiscard]] static PrefillIngressProgram prepare(DeviceId device, const PrefillIngressBinding &invocation,
            std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /**
         * @brief Admit one full noncausal draft block with its original raw HC mixer.
         * @param device Exact prepared CUDA owner.
         * @param invocation Original prepared Q/KV projections, heads and disjoint K32 workspace.
         * @param mixer Native sidecar HC mixer for these same fixed rows.
         * @param workspaceGeneration Original serial workspace identity.
         * @return Immutable draft definition with no counted-prefill or cache-publication work.
         */
        [[nodiscard]] static PrefillIngressProgram prepareDraft(DeviceId device, const DecodeIngressBinding &invocation,
            const GroupedProjectionArgs &mixer, std::uint64_t workspaceGeneration);
        /** @brief Record one cooperative node at the exact fixed or device-selected live extent.
         * @throws std::logic_error for a Hopper member, whose kernel is part of the pre-sum grid. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
    private:
        friend class DenseTPPrefillGridControl;
        friend class VerifierPreSumProgram;
        friend struct test::PrefillIngressReplayAccess; ///< Launches a Hopper member as a separate reference phase.
        struct Impl;
        /** @brief Validate the common operands and admit the selected compiled entry. */
        [[nodiscard]] static PrefillIngressProgram seal(DeviceId device, const PrefillIngressBinding &invocation,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve, const GroupedProjectionArgs *draftMixer);
        /** @brief Construct from a backend-owned immutable capture image. */
        explicit PrefillIngressProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::cuda
