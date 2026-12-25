/**
 * @file CUDADeepSeekV4PackedDecodePostAttention.h
 * @brief Exact ordinary M1 binding for the resident DeepSeek-V4 post-attention phase.
 *
 * Only existing arena and prepared-weight views cross this backend boundary.
 * Transport is explicit and optional only according to the original graph
 * policy. This declaration never enables itself from a padded prefill bucket.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
#include "kernels/deepseek4/DeepSeekV4SharedFP8PreparedPlanes.h"
#include "kernels/common/NativeCooperativeKernel.h"

#include "CUDADeepSeekV4PrefillPostAttention.h"
#include "execution/config/RoutedExpertPolicy.h"
#include "kernels/common/DeviceMoEFloatingMatrixDesc.h"

namespace llaminar2::deepseek4::cuda
{
    /** @brief Original Q8 SwiGLU storage with the immutable hardware-independent operand limit. */
    struct PackedDecodeExpertWorkspace
    {
        std::span<std::int8_t> codes;
        std::span<float> scales;
        int intermediate;
        ExpertSwiGLUActivationPolicy activation;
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

    /** @brief One separately owned original shared expert, without synthetic router weight. */
    struct PackedDecodeSharedExpertBinding
    {
        DeviceNativeQuantisedMatrixDesc gate, up, down; ///< Original prepared views embedded as immutable native arguments.
        PackedDecodeExpertWorkspace workspace;
        std::span<float> output;
    };

    /** @brief Original floating shared triplet and its authoritative FP32 intermediate arena writes. */
    struct FloatingDecodeSharedExpertBinding
    {
        DeviceMoEFloatingMatrixDesc gate, up, down;
        DeviceMoEWeightFormat format;
        ExpertSwiGLUActivationPolicy activation;
        std::span<float> gateScratch, upScratch, output;
        std::shared_ptr<const ::llaminar2::deepseek4::SharedFP8PreparedOwner> preparedFP8 = {};
    };

    using DecodeSharedExpertBinding = std::variant<PackedDecodeSharedExpertBinding, FloatingDecodeSharedExpertBinding>;

    /** @brief Explicit original producer of ordinary decode routing demand, or no histogram write. */
    enum class DecodeDemandPublication : std::uint8_t { None, OriginalDeviceLedger };

    /**
     * @brief Experts of a draft layer: whole MXFP4 matrices in a fixed device table, of which every participant computes one half of the middle
     * width. The table is immutable. No placement, epoch or demand belongs to it.
     */
    struct StaticExpertHalves
    {
        const DeviceMoEExpertDescriptor *table; ///< One descriptor per expert, in device memory.
        std::uint32_t half;                     ///< 0 or 1.
    };

    /**
     * @return Whether the dataflow can multiply a routed expert matrix: MXFP4 in plain planes, aligned for its 16-byte loads. The kernel traps on
     * any other matrix that it chooses, so every matrix of a layer is checked before the first launch.
     */
    [[nodiscard]] inline bool postAttentionFlowTakes(const DeviceNativeQuantisedMatrixDesc &m) noexcept
    {
        return m.valid() && m.codebook_id == kNativeQuantisedMXFP4Codebook && !m.metadata_layout &&
            !((reinterpret_cast<std::uintptr_t>(m.payload) | reinterpret_cast<std::uintptr_t>(m.scales)) % 16u);
    }

    /** @brief Complete exact-row post-attention roles, independent of capacity-controlled prefill. */
    struct PackedDecodePostAttentionBinding
    {
        AttentionHCSource attention;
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
        HCWriteArgs terminal; ///< Residual streams that take the FFN output. Only `hidden` is set when `combined` is a partial that is summed later.
        PrefillPostAttentionBoundary boundary; ///< Same physical ticket ABI, no prefill row inference.
        GridVisit visit{}; ///< Diagnostic device cursor for the admitted TP layer.
        /** Persistent memory of the dataflow, zero before its first launch. Null selects the program with phases. The caller has checked that every
         *  routed expert of the layer has MXFP4 matrices, see admitsPostAttentionFlow(). */
        decode_flow::PostAttentionBank *flow = nullptr;
        PeerPushBinding ffnSum{}; ///< Declared inline sum of the combined FFN partial; the next ingress receives it.
        /** Instead of `runtime`, for PackedDecodePostAttentionRowsProgram only. The caller has checked every matrix with postAttentionFlowTakes(). */
        std::optional<StaticExpertHalves> staticExperts{};
    };

    /** @brief Cold verification and one native cooperative submission on the original stream. */
    class PackedDecodePostAttentionProgram final
    {
    public:
        /** @brief Seal original M1 arithmetic, transport, admitted workspace and actual loaded residency. */
        [[nodiscard]] static PackedDecodePostAttentionProgram prepare(DeviceId device,
            const PackedDecodePostAttentionBinding &binding, std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /** @brief Record exactly one full local post-attention native compute definition. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
    private:
        friend class PackedDecodePostAttentionRowsProgram; ///< Reads the sealed argument image of each row.
        struct Impl;
        /** @brief Construction is possible only from cold validation. */
        explicit PackedDecodePostAttentionProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };

    /**
     * @brief The post-attention dataflow for the rows of one grouped target forward, see CUDADeepSeekV4PostAttentionRowsFlow.cuh.
     *
     * Every row is sealed as the one-row dataflow first, so all of its checks apply to every row. The rows then run in one cooperative launch
     * that reads the router rows and the shared expert once. Each row keeps the bits of PackedDecodePostAttentionProgram.
     */
    class PackedDecodePostAttentionRowsProgram final
    {
    public:
        /** @return Bytes of device memory that hold the argument images of @p rows rows. */
        [[nodiscard]] static std::size_t tableBytes(unsigned rows) noexcept;
        /**
         * @param rows One binding per row. Each names its own bank in `flow`, and the banks follow each other in memory. Rows share weights and
         *             policies and differ in their operands, results and inline sums.
         * @param table Persistent device memory of tableBytes(rows.size()), aligned to 16 bytes. The images are stored on @p stream here.
         * @throws std::invalid_argument For a row that the one-row dataflow refuses, for more rows than the schedule has, or for foreign memory.
         */
        [[nodiscard]] static PackedDecodePostAttentionRowsProgram prepare(DeviceId device,
            std::span<const PackedDecodePostAttentionBinding> rows, std::span<std::byte> table, void *stream,
            std::uint64_t workspaceGeneration, NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /** @brief Record exactly one native cooperative compute definition for all rows. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
        [[nodiscard]] unsigned rows() const noexcept;
    private:
        struct Impl;
        explicit PackedDecodePostAttentionRowsProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
}
