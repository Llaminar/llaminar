/**
 * @file ROCmDeepSeekV4PackedDecodePostAttention.h
 * @brief Exact ordinary M1 binding for the resident DeepSeek-V4 decode post-attention phase (HIP).
 *
 * Only existing arena and prepared-weight views cross this backend boundary.
 * Transport is explicit and optional only according to the original graph
 * policy. This declaration never enables itself from a padded prefill bucket.
 */
#pragma once

#include "ROCmDeepSeekV4PrefillPostAttention.h"
#include "execution/config/RoutedExpertPolicy.h"
#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"

namespace llaminar2::deepseek4::rocm
{
    /** @brief Original Q8 SwiGLU storage with the immutable hardware-independent operand limit. */
    struct PackedDecodeExpertWorkspace
    {
        std::span<std::int8_t> codes;
        std::span<float> scales;
        int intermediate;
        ExpertSwiGLUActivationPolicy activation;
    };

    /** @brief One separately owned original shared expert, without synthetic router weight. */
    struct PackedDecodeSharedExpertBinding
    {
        DeviceNativeQuantisedMatrixDesc gate, up, down; ///< Original prepared views embedded as immutable native arguments.
        PackedDecodeExpertWorkspace workspace;
        std::span<float> output;
    };

    /** @brief Original FP32 Gate/Up scratch, indexed by the exact published router slot. */
    struct FloatingDecodeRoutedExpertWorkspace
    {
        std::span<float> gateScratch, upScratch;
        int intermediate;
        DeviceMoEWeightFormat format;
        ExpertSwiGLUActivationPolicy activation;
    };

    using DecodeRoutedExpertWorkspace = std::variant<PackedDecodeExpertWorkspace, FloatingDecodeRoutedExpertWorkspace>;

    /** @brief Original floating shared triplet and its authoritative FP32 intermediate arena writes. */
    struct FloatingDecodeSharedExpertBinding
    {
        DeviceMoEFloatingMatrixDesc gate, up, down;
        DeviceMoEWeightFormat format;
        ExpertSwiGLUActivationPolicy activation;
        std::span<float> gateScratch, upScratch, output;
    };

    using DecodeSharedExpertBinding = std::variant<PackedDecodeSharedExpertBinding, FloatingDecodeSharedExpertBinding>;

    /** @brief Explicit original producer of ordinary decode routing demand, or no histogram write. */
    enum class DecodeDemandPublication : std::uint8_t { None, OriginalDeviceLedger };

    /** @brief Complete exact-row post-attention roles, independent of capacity-controlled prefill. */
    struct PackedDecodePostAttentionBinding
    {
        DecodeOutputBinding attention;
        DecodeProjectionOutput ffnMix;
        HCReadArgs ffnRead;
        std::span<std::int8_t> mixCodes;
        std::span<float> mixScales;
        PrefillBF16RouterBinding router; ///< Same original BF16 score policy, exact M1 views here.
        DeviceMoELayerRuntime *runtime;
        RoutedExpertRowExecutionPolicy localOwnership;
        DecodeDemandPublication demand;
        std::span<std::int8_t> hiddenCodes;
        std::span<float> hiddenScales;
        DecodeRoutedExpertWorkspace routedScratch;
        std::optional<DecodeSharedExpertBinding> shared;
        std::span<float> canonical, routed, combined;
        HCWriteArgs terminal;
        PrefillPostAttentionBoundary boundary; ///< Same physical ticket ABI, no prefill row inference.
        ::llaminar2::NativeEmbeddingIQTables tables;
    };

    /** @brief Cold verification and one native cooperative submission on the original stream. */
    class PackedDecodePostAttentionProgram final
    {
    public:
        /** @brief Seal original M1 arithmetic, transport, admitted workspace and actual loaded residency. */
        [[nodiscard]] static PackedDecodePostAttentionProgram prepare(DeviceId device,
            const PackedDecodePostAttentionBinding &binding, std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /**
         * @brief Record the exact full local decode post-attention compute definition.
         * @param deviceArgs Device-resident immutable argument image prepared by the owning stage.
         */
        void record(void *stream, std::uint64_t workspaceGeneration, const void *deviceArgs) const;
    private:
        struct Impl;
        /** @brief Construction is possible only from cold validation. */
        explicit PackedDecodePostAttentionProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
} // namespace llaminar2::deepseek4::rocm
