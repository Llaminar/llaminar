/**
 * @file ROCmDeepSeekV4PrefillPostAttention.h
 * @brief Cold graph-stage binding for the packed native DeepSeek-V4 post-attention phase (HIP).
 *
 * This interface borrows the original tensors, runtime planning bank, and
 * arena scratch. Host-visible capacities establish addressability only; the
 * device owns every actual row, route, expert tile, and transport extent.
 */
#pragma once

#include "ROCmDeepSeekV4DecodeIngress.h"
#include "ROCmDeepSeekV4DecodeOutput.h"
#include "execution/moe/MoEOverlayHostedDispatchRows.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/common/ExpertSwiGLUActivationPolicy.h"
#include <memory>
#include <optional>
#include <span>
#include <variant>

namespace llaminar2 { struct DeviceMoELayerRuntime; }

namespace llaminar2::deepseek4::rocm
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
        ::llaminar2::MoEGroupedPlanDemand demand = ::llaminar2::MoEGroupedPlanDemand::None; ///< Existing device ledger, never a new counter bank.
    };

    /** @brief Original dense ordinary-prefill shared expert, without synthetic grouping or router weights. */
    struct DenseSharedPrefillBinding
    {
        DecodeProjectionOutput gate, up, down; ///< Original prepared weights and FP32 observation banks.
        ExpertSwiGLUActivationPolicy activation;
        std::span<std::int8_t> codes; ///< Original dense workspace reused across these serialized roles.
        std::span<float> scales;
    };

    /** @brief The original local GPU ownership, independent of graph transport. */
    enum class NativePrefillLocalOwnership : std::uint8_t { CompleteReplica, AcquiredRuntimeOwner };

    /** @brief Device-only execution of this local expert region. */
    struct DeviceOnlyPostAttention final
    {
        NativePrefillLocalOwnership ownership;
    };

    /**
     * @brief Original colocated CPU service endpoints. The graph binds their independent submission lifetime.
     */
    struct ColocatedCPUPostAttention
    {
        MoEOverlayHostedDispatchPackLaunch outbound;
        MoEOverlayCanonicalRouteTicketConsumeLaunch inbound;
    };

    using PrefillPostAttentionBoundary = std::variant<DeviceOnlyPostAttention, ColocatedCPUPostAttention>;

    /** @brief One immutable row-bucket member of the retained prefill post family. */
    struct PrefillPostClass
    {
        unsigned rows = 0u; ///< Row-bucket extent covering the live prefix (power-of-two bucket).
    };

    /** @brief Complete host-side prefill program declaration using only original graph operands. */
    struct PackedPrefillPostAttentionBinding
    {
        DeviceRowRange rows;
        DecodeOutputBinding attention;
        DecodeProjectionOutput ffnMix;
        HCReadArgs ffnRead;
        PrefillBF16RouterBinding router;
        RoutedPrefillBinding routed;
        std::optional<DenseSharedPrefillBinding> shared;
        std::span<float> combined;
        HCWriteArgs terminal;
        PrefillPostAttentionBoundary boundary;
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @brief Immutable loaded device-residency and graph capture identity for the packed post phase. */
    class PackedPrefillPostAttentionProgram final
    {
    public:
        /** @brief Bind original address, row, workspace, and loaded-program geometry before capture. */
        [[nodiscard]] static PackedPrefillPostAttentionProgram prepare(DeviceId device,
            const PackedPrefillPostAttentionBinding &binding, std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /**
         * @brief Record one admitted row-bucket member on the exact stage stream.
         * @param deviceArgs Device-resident immutable argument image prepared by the owning stage.
         */
        void record(void *stream, std::uint64_t workspaceGeneration, const PrefillPostClass &cls,
            const void *deviceArgs) const;
    private:
        struct Impl;
        /** @brief Only verified cold preparation can construct a program. */
        explicit PackedPrefillPostAttentionProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::rocm
