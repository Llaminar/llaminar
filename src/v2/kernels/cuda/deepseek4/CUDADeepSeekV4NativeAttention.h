/**
 * @file CUDADeepSeekV4NativeAttention.h
 * @brief Native prefill/decode attention and raw-ring publication with exact device-issued geometry.
 *
 * The dense roster can join this program with the ingress grid. It borrows the
 * original layer's shortlist, attention and raw-ring operands, and records
 * their real operations behind one native control producer. CSA uses a bounded
 * cooperative score/shortlist program to reuse the original score scratch.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4IndexQueryImage.h"
#include <cstddef>
#include <span>
#include "kernels/deepseek4/DeepSeekV4RowsFlow.h"
#include "kernels/deepseek4/DeepSeekV4VerifierUndo.h"
#include "kernels/deepseek4/DeepSeekV4GridVisits.h"
#include "kernels/deepseek4/DeepSeekV4DecodeFlow.h"
#include "kernels/deepseek4/DeepSeekV4DecodeLayout.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "kernels/common/NativeCooperativeKernel.h"
#include "collective/PeerPushPrefix.h"
#include "CUDADeepSeekV4CountedPreAttention.h"

#include "kernels/common/DeviceRowRange.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include "kernels/deepseek4/DeepSeekV4PrefillDecodedKV.h"

#include <memory>
#include <optional>
#include <stdexcept>

namespace llaminar2::deepseek4::cuda
{
    namespace split_output { struct FusedWoOutputCut; }
    /** @brief Phase owns arithmetic and control geometry, not an inference from storage shape. */
    enum class NativeAttentionPhase : std::uint8_t
    {
        CountedPrefill, CountedPrefillProjectionOwnsRaw, FixedDecodePosition, FixedDecodeProjectionOwnsRaw,
        CountedTensorParallelPrefill ///< Original dense TP graph owns raw retirement in its projection role.
    };

    /** @brief Whether the owning TU compiled an explicit real sm_90 resident sparse entry. */
    bool prefillDecodedKVCompiled() noexcept;
    /** @brief The owning CUDA image's Q/P policy; callers never infer it from device naming. */
    DecodedSparseQP prefillDecodedKVArithmetic() noexcept;
    /** @brief Exact Hopper dense TP compressed-lane predicate; unaffected roles never bind a bank. */
    bool prefillDecodedKVSelected(DeviceId device, NativeAttentionPhase phase, int ratio);

    /** @brief Borrowed from the owning participant workspace after reservation and materialization. */
    struct NativeDecodedKVBinding
    {
        std::uint16_t *operandImage;
        PrefillDecodedKVLayout layout;
    };

    struct AttentionOutputPartialBinding;
    /** @brief Original attention/state roles; a missing indexer is valid only for W/HCA. */
    struct NativeAttentionBinding
    {
        DeviceRowRange rows;
        SparseAttentionArgs attention;
        RawStoreArgs raw;
        std::optional<IndexerTopKArgs> indexer;
        NativeAttentionPhase phase = NativeAttentionPhase::CountedPrefill;
        std::optional<NativeDecodedKVBinding> decoded;
        std::shared_ptr<const split_output::FusedWoOutputCut> fusedWo; ///< Exact additional original obligations; never inferred from scratch shape.
        int admittedContext = 0; ///< Exact model context bound for fixed CSA scratch admission.
        IndexerArithmetic indexerArithmetic = IndexerArithmetic::Exact; ///< Same immutable recipe as ingress.
        IndexQueryImage queryImage = IndexQueryImage::FloatHeads; ///< Typed index operand at the graph edge.
        SparseQueryImage sparseImage = SparseQueryImage::FloatHeads; ///< Typed main attention operand.
        std::optional<pre_attention::Ingress> joinedIngress; ///< Original dense roster owns the trunk and partial precision.
        std::optional<PeerPushPrefixBinding> exchange; ///< Present only for an explicitly declared peer collective.
        const AttentionOutputPartialBinding *originalWo = nullptr; ///< Cold borrow only; prepared tiles retain the original arena operands.
        GridVisit visit{}; ///< Optional terminal observation of the joined work grid.
        decode_flow::PreAttentionBank *flow = nullptr; ///< Persistent memory of DecodeAttentionLayout::HopperFlow, zero before its first launch.
        decode_flow::PreAttentionWeights exact{}; ///< FP8 planes of the same layout. They hold exactly the values of the BF16 operands of the cut.
    };

    enum class NativeAttentionDecodeMode : std::uint8_t { NotDecode, Direct, Spread, PreSum, GeneralDirect, GeneralSpread, Flow };

    /** @brief Combine the declared program with the exact sparse scratch schedule. */
    [[nodiscard]] inline NativeAttentionDecodeMode joinedDecodeMode(DecodeAttentionLayout layout,
        NativeAttentionDecodeMode sparse)
    {
        using Mode = NativeAttentionDecodeMode;
        if (sparse != Mode::Direct && sparse != Mode::Spread)
            throw std::invalid_argument("DeepSeek-V4 fixed pre-sum requires a decode sparse schedule");
        if (layout == DecodeAttentionLayout::HopperPreSum) return Mode::PreSum;
        if (layout == DecodeAttentionLayout::HopperFlow) return Mode::Flow;
        if (layout != DecodeAttentionLayout::GeneralPreSum)
            throw std::invalid_argument("DeepSeek-V4 unknown decode pre-sum layout");
        return sparse == Mode::Spread ? Mode::GeneralSpread : Mode::GeneralDirect;
    }
    struct SparseSpreadGeometry;
    /** @brief Stable launch form from immutable admitted geometry, usable before preparation. */
    [[nodiscard]] NativeAttentionDecodeMode nativeAttentionDecodeMode(DeviceId device,
        NativeAttentionPhase phase, const SparseSpreadGeometry &geometry);

    /** @brief Prepared graph-only attention chain, with no manufactured storage or launch arguments. */
    struct DecodeIngressBinding;
    class NativeAttentionProgram final
    {
    public:
        /** @brief Authenticate original row aliases, geometry and loaded cooperative residency. */
        [[nodiscard]] static NativeAttentionProgram prepare(DeviceId device, const NativeAttentionBinding &binding,
            std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /** @brief Seal one fixed-row cooperative TP entry against all three producer and consumer roles. */
        [[nodiscard]] static NativeAttentionProgram preparePreSum(DeviceId, const DecodeIngressBinding &,
            const NativeAttentionBinding &, const AttentionOutputPartialBinding &, std::uint64_t,
            NativeCoResidencyReservation, DecodeAttentionLayout);
        /** @brief Record one selector and its exact original prefill or decode work/retirement roles. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
        /** @return Launch specialization sealed at preparation and embedded at capture. */
        [[nodiscard]] NativeAttentionDecodeMode decodeMode() const noexcept;
    private:
        friend class DenseTPPrefillGridControl;
        friend class NativeAttentionRowsProgram; ///< Reads the sealed argument images of its rows.
        struct Impl;
        struct PreSumCut;
        static NativeAttentionProgram prepareRegion(DeviceId, const NativeAttentionBinding &, std::uint64_t,
            NativeCoResidencyReservation, const PreSumCut *);
        /** @brief Retain the immutable native arguments and exact observed program resources. */
        explicit NativeAttentionProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };

    /**
     * @brief The pre-attention dataflow for the rows of one grouped target forward, see CUDADeepSeekV4PreAttentionRows.inc.
     *
     * Every row is sealed with NativeAttentionProgram::preparePreSum() for DecodeAttentionLayout::HopperFlow first, so all checks of the one-row
     * dataflow apply to every row. The rows then run in order inside one cooperative launch, each with the bits of serial decode. They write
     * the committed state of the layer directly: the caller saves what rows after the first one replace and restores it for rejected rows.
     */
    class NativeAttentionRowsProgram final
    {
    public:
        /** @return Bytes of device memory that hold the argument images of @p rows rows. */
        [[nodiscard]] static std::size_t tableBytes(unsigned rows) noexcept;
        /**
         * @param rows One sealed one-row dataflow per row, in the order of their positions. Each names its own bank, and the banks follow each
         *             other in memory. The rows share the weights and the committed state of one layer.
         * @param table Persistent device memory of tableBytes(rows.size()), aligned to 16 bytes. The images are stored on @p stream here.
         * @param saved Persistent device memory of committedState(rows[0]).bytes(rows.size()), aligned to 16 bytes: every launch keeps there what
         *              the rows after the first one replace. Empty: nothing is kept, and no row may be rejected afterwards.
         * @throws std::invalid_argument For rows that are no dataflow, belong to different layers or exceed the schedule, and for foreign memory.
         */
        [[nodiscard]] static NativeAttentionRowsProgram prepare(DeviceId device, std::span<const NativeAttentionProgram> rows,
            std::span<std::byte> table, std::span<std::byte> saved, void *stream, std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /** @return The committed attention state that @p row writes, without a bank. Its bytes() size the bank. */
        [[nodiscard]] static VerifierUndoLayer committedState(const NativeAttentionProgram &row);
        /** @return The state and the bank of this program, for VerifierUndoProgram. */
        [[nodiscard]] const VerifierUndoLayer &undo() const noexcept;
        /** @brief Record exactly one native cooperative compute definition for all rows. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
        [[nodiscard]] unsigned rows() const noexcept;
    private:
        struct Impl;
        explicit NativeAttentionRowsProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
}
