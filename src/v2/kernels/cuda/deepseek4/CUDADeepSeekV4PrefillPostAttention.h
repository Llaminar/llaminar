/**
 * @file CUDADeepSeekV4PrefillPostAttention.h
 * @brief Cold graph-stage binding for the packed native DeepSeek-V4 post-attention phase.
 *
 * This interface borrows the original tensors, runtime planning bank, and
 * arena scratch. Host-visible capacities establish addressability only; the
 * device owns every actual row, route, expert tile, and transport extent.
 */
#pragma once
#include "collective/PeerPushBank.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8PreparedPlanes.h"
#include "kernels/common/NativeCooperativeKernel.h"

#include "CUDADeepSeekV4CountedHC.h"
#include "CUDADeepSeekV4DecodeIngress.h"
#include "CUDADeepSeekV4DecodeOutput.h"
#include "execution/moe/MoEGroupedPlanDemand.h"
#include "execution/moe/MoEOverlayHostedDispatchRows.h"
#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/common/ExpertSwiGLUActivationPolicy.h"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4GridVisits.h"
#include <memory>
#include <optional>
#include <span>
#include <variant>

namespace llaminar2 { struct DeviceMoELayerRuntime; struct DeviceMoEExpertDescriptor; }

namespace llaminar2::deepseek4::cuda
{
    /** @brief Router source and original scored/hash/image policy after the FFN HC read. */
    struct PrefillBF16RouterBinding
    {
        std::span<const std::uint16_t> gate; ///< Prepared BF16 [expert, hidden], never converted.
        int experts, topK;
        const float *selectionBias;
        const std::int32_t *hashTable, *tokenIDs;
        int hashVocabulary;
        const float *imageBias;
        int imageBase, imageCount;
        float routeScale;
        std::span<float> logits, ids, weights;
    };

    /** @brief Prepared view of an exact original expert and its reserved scratch. */
    struct PackedExpertPrefillBinding
    {
        int intermediate;
        int gateUpParts, downParts;
        ExpertSwiGLUActivationPolicy activation;
        std::span<std::uint32_t> directory;  ///< Extent word, then maximum admitted tiles; capacity is never work.
        std::span<std::int8_t> swigluCodes;
        std::span<float> swigluScales;
        std::span<float> output;
        std::span<DeviceNativeQuantisedMatrixDesc> gate, up, down;
        std::span<std::int8_t> hiddenCodes;
        std::span<float> hiddenScales;
    };

    /** @brief Prepared original floating descriptor writes and FP32 group scratch. */
    struct FloatingExpertPrefillBinding
    {
        int intermediate;
        DeviceMoEWeightFormat format;
        ExpertSwiGLUActivationPolicy activation;
        std::span<DeviceMoEFloatingMatrixDesc> gate, up, down;
        std::span<float> swiglu, output;
    };

    using RoutedExpertPrefillProjection = std::variant<PackedExpertPrefillBinding, FloatingExpertPrefillBinding>;

    /** @brief Original runtime publication and participant-local grouped expert operand banks. */
    struct RoutedPrefillBinding
    {
        DeviceMoELayerRuntime *runtime;
        std::span<int> expertCounts, expertOffsets, groupedSlots, originalToGrouped;
        std::span<float> groupedWeights;
        RoutedExpertPrefillProjection projection;
        std::span<float> canonical; ///< Hosted return's canonical destination; never allocated for a device-only fold.
        std::span<float> routed;
        MoEGroupedPlanDemand demand = MoEGroupedPlanDemand::None; ///< Existing device ledger, never a new counter bank.
    };

    /** @brief Original dense ordinary-prefill shared expert, without synthetic grouping or router weights. */
    struct DenseSharedPrefillBinding
    {
        DecodeProjectionOutput gate, up, down; ///< Original prepared weights and FP32 observation banks.
        ExpertSwiGLUActivationPolicy activation;
        std::span<std::int8_t> codes; ///< Original dense workspace reused across these serialized roles.
        std::span<float> scales;
        std::shared_ptr<const ::llaminar2::deepseek4::SharedFP8PreparedOwner> preparedFP8 = {};
    };

    /** @brief The original local GPU ownership, independent of graph transport. */
    enum class NativePrefillLocalOwnership : std::uint8_t
    {
        CompleteReplica, AcquiredRuntimeOwner, LocalIntermediateShard,
        MappedIntermediateShard, ///< Raw F partials in original route slots, weighted only by the cohort reducer.
    };

    /** @brief Device-only execution of this local expert region. */
    struct DeviceOnlyPostAttention final
    {
        NativePrefillLocalOwnership ownership;
    };

    /**
     * @brief Original colocated CPU service endpoints. The graph binds their independent submission lifetime.
     * @details Inference never selects this role from device type or by detecting a missing local expert.
     */
    struct ColocatedCPUPostAttention
    {
        MoEOverlayHostedDispatchPackLaunch outbound;
        MoEOverlayCanonicalRouteTicketConsumeLaunch inbound;
    };

    using PrefillPostAttentionBoundary = std::variant<DeviceOnlyPostAttention, ColocatedCPUPostAttention>;

    /** @brief Counted wo_a/wo_b producer that cannot publish HC before the explicit TP sum. */
    class PrefillAttentionPartialProgram final
    {
    public:
        /**
         * @brief Seal the exact participant-local FP32 partial producer and its loaded resource limits.
         * @param device Participant owning the admitted workspace and original weights.
         * @param rows The exact captured device-owned live prefix and allocation geometry.
         * @param binding Whole-group projection windows and exclusively writable FP32 row bank.
         * @param placement The graph-owned sum boundary, independent of weights and workspace presence.
         * @param workspaceGeneration The retained arena lease generation.
         * @param reserve Processor reservation for concurrent original services.
         * @return Immutable producer with no residual or expert side effects.
         */
        [[nodiscard]] static PrefillAttentionPartialProgram prepare(DeviceId device, DeviceRowRange rows,
            const AttentionOutputPartialBinding &binding, PrefillWoPlacement placement, std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());

        /** @brief Seal the original Wo pair for a fixed-width verifier child, with no raw-ring writer. */
        [[nodiscard]] static PrefillAttentionPartialProgram prepareExact(DeviceId device, int liveRows,
            const AttentionOutputPartialBinding &binding, std::uint64_t workspaceGeneration);

        /** @brief Record the exact cooperative grid, or a selector and a counted definition for prefill. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;

    private:
        friend class DenseTPPrefillGridControl;
        struct Impl;
        /** @brief Only an authenticated operand image and loaded entry may be retained. */
        explicit PrefillAttentionPartialProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };

    /** @brief Suffix starts with the graph's reduced FP32 operand, never with local projection weights. */
    struct ReducedAttentionHCBinding
    {
        HCWriteArgs trunk; ///< Its block is the in-place collective's published output.
        std::span<std::int8_t> codes; ///< Admitted serially reusable FFN dense bank, unused in decode.
        std::span<float> scales;
        PeerPushBinding sum{}; ///< Declared inline sum of one decode row: trunk.block still holds the local partial.
    };

    /** @brief The original complete output, or a suffix that borrows only the reduced result. */
    using AttentionHCSource = std::variant<DecodeOutputBinding, ReducedAttentionHCBinding>;

    /** @brief Complete host-side prefill program declaration using only original graph operands. */
    /** @brief Exact grouped shared expert, using original prepared native descriptors. */
    struct GroupedVerifierSharedBinding
    {
        DeviceNativeQuantisedMatrixDesc gate, up, down;
        int gateUpParts, downParts;
        ExpertSwiGLUActivationPolicy activation;
        std::span<std::int8_t> swigluCodes;
        std::span<float> swigluScales, output;
    };

    /** @brief The verifier's shared triplet in its original floating storage, evaluated with serial decode arithmetic. */
    struct FloatingVerifierSharedBinding
    {
        DeviceMoEFloatingMatrixDesc gate, up, down;
        DeviceMoEWeightFormat format;
        ExpertSwiGLUActivationPolicy activation;
        std::span<float> middle, output; ///< [rows, F] SwiGLU rows and [rows, D] result.
    };

    /** @brief Cold views retained by the named workspace owner for one counted post. */
    struct GroupedBF16PostBinding
    {
        std::span<std::uint16_t> activation, middle;
        PeerPushBankBinding attentionSum{}; ///< Active: this kernel adds the peer's partial result to the attention block first.
        PeerPushBankBinding ffnSum{}; ///< Active: this kernel stores its packed FFN partial on the peer as well.
    };

    struct PackedPrefillPostAttentionBinding
    {
        DeviceRowRange rows;
        AttentionHCSource attention;
        DecodeProjectionOutput ffnMix;
        HCReadArgs ffnRead;
        PrefillBF16RouterBinding router;
        RoutedPrefillBinding routed;
        std::optional<DenseSharedPrefillBinding> shared;
        std::span<float> combined;
        HCWriteArgs terminal; ///< Complete HC write; for a local F shard only hidden width is present (sum owns the frontier).
        PrefillPostAttentionBoundary boundary;
        std::optional<DSparkHCTape> dsparkTape; ///< Optional original local residual observation, never hosted or sharded.
        std::optional<std::variant<GroupedVerifierSharedBinding, FloatingVerifierSharedBinding>> verifierShared; ///< Mutually exclusive with ordinary dense shared.
        std::optional<GroupedBF16PostBinding> groupedBF16; ///< Required by grouped BF16 only.
        CountedRoutedArithmetic routedArithmetic = kDefaultCountedRoutedArithmetic;
        bool bf16AttentionBlock = false; ///< the reduced attention block is compact BF16.
        bool bf16Trunk = false, terminalTrunk = false; ///< forward-wide BF16 trunk; the terminal layer restores FP32.
        GridVisit visit{}; ///< Diagnostic device cursor for the admitted TP layer.
        std::optional<std::pair<std::uint8_t, std::uint8_t>> uniformRoutedCodebooks = std::nullopt; ///< Cold uniform (gate/up, down) routed codebook pair when proven on host.
        std::uint32_t routedCodebookMask = 0u; ///< Cold bitmask of all local routed NativeQuantised codebooks (gate/up/down).
    };

    /** @brief Immutable loaded device-residency and graph capture identity for the packed post phase. */
    class PackedPrefillPostAttentionProgram final
    {
    public:
        /** @brief Bind original address, row, workspace, and loaded-program geometry before capture. */
        /** @brief Prepare fixed local verifier rows, without a counted selector or hosted service. */
        [[nodiscard]] static PackedPrefillPostAttentionProgram prepareExactVerifier(DeviceId device,
            const PackedPrefillPostAttentionBinding &binding, std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());

        [[nodiscard]] static PackedPrefillPostAttentionProgram prepare(DeviceId device,
            const PackedPrefillPostAttentionBinding &binding, std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());

        /** @brief Bind the Hopper TP work entry to the prefill-only rounded operand lease. */
        [[nodiscard]] static PackedPrefillPostAttentionProgram prepareWithRoundedInput(DeviceId device,
            const PackedPrefillPostAttentionBinding &binding, std::span<std::uint16_t> rounded,
            std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /** @brief Record one selector plus one cooperative compute definition on the exact stage stream. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
    private:
        friend class DenseTPPrefillGridControl;
        struct Impl;
        /** @brief Only verified cold preparation can construct a program. */
        enum class RowAuthority { Counted, ExactVerifier };
        /** @brief Bind original operands and the authored row authority once. */
        static PackedPrefillPostAttentionProgram seal(DeviceId, const PackedPrefillPostAttentionBinding &,
            std::uint64_t, NativeCoResidencyReservation, RowAuthority, std::span<std::uint16_t> rounded);
        explicit PackedPrefillPostAttentionProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
    /** @brief Router arithmetic of the original static local draft declaration. */
    struct DraftScoredRouterBinding
    {
        std::variant<std::span<const std::uint16_t>, std::span<const float>> gate;
        int experts, topK;
        const float *selectionBias;
        float routeScale;
        std::span<float> logits, ids, weights;
    };

    /** @brief Static preparation and current compact routes; no runtime owner or demand publisher. */
    struct DraftStaticRoutedBinding
    {
        std::span<int> expertCounts, expertOffsets, groupedRoutes, originalToGrouped;
        std::span<float> groupedWeights;
        std::span<const DeviceNativeQuantisedMatrixDesc> gate, up, down;
        PackedExpertPrefillBinding projection;
        std::span<float> routed;
    };

    /** @brief Complete exact-width draft output/FFN publication from the original layer cut. */
    struct PackedDraftPostAttentionBinding
    {
        int rows;
        DecodeOutputBinding attention;
        GroupedProjectionArgs ffnMix; ///< Original raw HC mixer arithmetic, not a dense GEMM substitute.
        HCReadArgs ffnRead;
        DraftScoredRouterBinding router;
        DraftStaticRoutedBinding routed;
        DenseSharedPrefillBinding shared;
        std::span<std::int8_t> expertHiddenCodes;
        std::span<float> expertHiddenScales;
        std::span<float> combined;
        HCWriteArgs terminal;
        PeerPushBinding routedSum{}; ///< Optional peer sum of routed output when experts are split across two cards.
        bool uniformRoutedMXFP4 = false; ///< Cold-proven uniform MXFP4 across all routed Gate/Up/Down expert matrices.
    };

    /** @brief Sealed native whole-draft post phase, never sharing mutable runtime expert authority. */
    class PackedDraftPostAttentionProgram final
    {
    public:
        /** @brief Validate original static sources and bind one exact loaded native grid. */
        [[nodiscard]] static PackedDraftPostAttentionProgram prepare(DeviceId device,
            const PackedDraftPostAttentionBinding &binding, std::uint64_t workspaceGeneration);
        /** @brief Record one cooperative compute node on its original exact stream. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
        /** @return The sealed native function and physical launch geometry. */
        [[nodiscard]] std::uint64_t captureIdentity() const noexcept;
    private:
        struct Impl;
        explicit PackedDraftPostAttentionProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::cuda
