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
#include "kernels/deepseek4/DeepSeekV4PagedEntries.h"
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
    /** @param transposed The transposed reader takes its keys from the decoded image even without compressed keys (ratio zero). */
    bool prefillDecodedKVSelected(DeviceId device, NativeAttentionPhase phase, int ratio, bool transposed = false);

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
        bool paged = false; ///< The pools are sections of the pages of a serving session: rows of other sections lie between their rows. For PreAttentionRowsKind::Seats only.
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
        /** @return The committed attention state that this fixed decode row writes, without a bank. @throws std::logic_error For other programs. */
        [[nodiscard]] VerifierUndoLayer committedAttentionState() const;
        /** @return The device word that holds the position of this fixed decode row. */
        [[nodiscard]] const std::int32_t *decodePosition() const;
    private:
        friend class DenseTPPrefillGridControl;
        friend class NativeAttentionRowsGrid; ///< Reads the sealed arguments of each row.
        struct Impl;
        struct PreSumCut;
        static NativeAttentionProgram prepareRegion(DeviceId, const NativeAttentionBinding &, std::uint64_t,
            NativeCoResidencyReservation, const PreSumCut *);
        /** @brief Retain the immutable native arguments and exact observed program resources. */
        explicit NativeAttentionProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };

    /** @brief What the rows of one launch may see and write. */
    enum class PreAttentionRowsKind
    {
        Verifier,  ///< Decode rows at consecutive positions: a row sees the rows before it, and all commit their attention state.
        DraftBlock,///< Rows of a draft block: every row sees the committed window and the whole block, and nothing is committed.
        Seats,     ///< Decode rows of different requests at any positions: a row sees and commits the state of its own seat only.
        DraftSeats ///< Batched draft blocks of multiple requests: each request sees its own seat ring and width block rows.
    };
    using deepseek4::PreAttentionSeats;

    /**
     * @brief One launch of the pre-attention dataflow for all rows of a grouped target forward (CUDADeepSeekV4PreAttentionRowsFlow.cuh).
     * It holds the weights once for all rows. Every result and the committed state are those of one launch per row in the order of the positions.
     */
    class NativeAttentionRowsGrid final
    {
    public:
        static constexpr std::size_t kWideTableRowBytes = 512u; ///< Admitted device table stride per row for 9..40 wide rows.
        /**
         * @param rows Sealed one-row dataflows at consecutive positions, with consecutive banks and buffers of their own.
         * @param memory One element per row in both arrays. The caller has cleared the arrivals together with the banks.
         * @param seats For PreAttentionRowsKind::Seats / DraftSeats (required) or DraftBlock (optional, seat and raw ring only).
         * @param width With seats: consecutive rows of each request. They see each other.
         * @param wideTableDevice Required when rows.size() > 8 or kind == DraftSeats: persistent device buffer for row descriptors.
         * @throws std::invalid_argument For rows of different layers, shared banks or buffers, or a device without a resident block for every job.
         */
        [[nodiscard]] static NativeAttentionRowsGrid prepare(DeviceId device, std::span<const NativeAttentionProgram> rows,
            decode_flow::PreAttentionRowMemory memory, std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none(), PreAttentionRowsKind kind = PreAttentionRowsKind::Verifier,
            const PreAttentionSeats *seats = nullptr, unsigned width = 1,
            void *wideTableDevice = nullptr, std::size_t wideTableBytes = 0u, void *stream = nullptr,
            const std::uint8_t *reqFirst = nullptr, const std::uint8_t *reqWidth = nullptr,
            const std::uint32_t *liveRows = nullptr);
        void record(void *stream, std::uint64_t workspaceGeneration) const;
    private:
        struct Impl;
        explicit NativeAttentionRowsGrid(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };

    /**
     * @brief The pre-attention grids of the rows of one grouped target forward.
     *
     * A verifier row is an ordinary decode row at the next position: it reads the committed attention state that the rows before it left
     * and writes its own. Every row is sealed with NativeAttentionProgram::preparePreSum() for DecodeAttentionLayout::HopperFlow, and one
     * launch of NativeAttentionRowsGrid computes all rows with the bits of serial decode.
     * What the rows replace is kept by VerifierSaveProgram before the first layer, and VerifierUndoProgram writes it back for rejected rows.
     */
    class NativeAttentionRowsProgram final
    {
    public:
        /**
         * @param rows One sealed one-row dataflow per row at consecutive positions, each with the next bank of one array. They share the committed state of one layer.
         * @param memory See NativeAttentionRowsGrid::prepare().
         * @param saved Persistent device memory of rows[0].committedAttentionState().bytes(rows.size()), aligned to 16 bytes. VerifierSaveProgram fills it.
         *              Empty: nothing is kept, and no row may be rejected afterwards.
         * @throws std::invalid_argument For rows of different layers, more rows than the schedule has, or foreign memory.
         */
        [[nodiscard]] static NativeAttentionRowsProgram prepare(DeviceId device, std::span<const NativeAttentionProgram> rows,
            decode_flow::PreAttentionRowMemory memory, std::span<std::byte> saved, std::uint64_t workspaceGeneration,
            NativeCoResidencyReservation reserve = NativeCoResidencyReservation::none());
        /** @brief Record the launch of all rows. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
        [[nodiscard]] unsigned rows() const noexcept;
        /** @return The state and the bank of this program, for VerifierSaveProgram and VerifierUndoProgram. */
        [[nodiscard]] const VerifierUndoLayer &undo() const noexcept;
    private:
        struct Impl;
        explicit NativeAttentionRowsProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
}
