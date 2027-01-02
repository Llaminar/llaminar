/**
 * @file DeepSeekV4DecodeIngressLowering.h
 * @brief Declarative pre-attention contraction of original DeepSeek-V4 decode and prefill graphs.
 *
 * Names the original local HC/projection/head transforms and optional
 * prefill compact state roles. Sparse attention and CSA score/shortlist
 * remain separate consumers of the original bank and query frontier.
 */
#pragma once

#include "DeepSeekV4ExactDecodeRow.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/deepseek4/DeepSeekV4PagedEntries.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressPlan.h"

#include <memory>
#include <optional>
#include <stdexcept>
#include <variant>

namespace llaminar2::deepseek4
{
    namespace cuda { class DenseTPPrefillGridControl; }
    /** @brief The exact retained prefill chunk authority for the local arithmetic region. */
    struct ExactPrefillIngressRows
    {
        DeviceId device;
        DeviceRowRange rows;
        const std::int32_t *positions;
        std::shared_ptr<cuda::DenseTPPrefillGridControl> denseGrid; ///< Present only in the declared dense TP layer.
        /// Ingress arithmetic selected by the graph owner from the admitted boundary family.
        PrefillQueryArithmetic queryArithmetic = PrefillQueryArithmetic::OriginalFP32;
        CountedRoutedArithmetic routedArithmetic = CountedRoutedArithmetic::ExactQ8;
        /// this forward keeps its residual trunk as BF16; the terminal layer's attention write restores FP32.
        bool bf16Trunk = false, terminalTrunk = false, bf16AttentionBlock = false;
        /** Of a serving session: the state of the request whose prompt piece this is. Every stage of the layer then uses it instead of the banks of the arena. */
        std::optional<PreAttentionSeats> seats{};
        bool servingPiece = false; ///< The rows are a piece of a serving session, so @c seats is required.
        /** @throws std::invalid_argument if a serving piece would use the banks of the arena, or a ring chunk the state of a seat. */
        void requireOwnState() const
        {
            if (servingPiece != seats.has_value()) throw std::invalid_argument("DeepSeek-V4 prompt rows do not name the state that belongs to them");
        }
        /** @brief Borrow only the prepared chunk count and original position bank, not a bucket guess. */
        [[nodiscard]] static std::optional<ExactPrefillIngressRows> from(const ForwardInput *forward,
            DeviceId device, const StageRows &stage, const std::int32_t *positions);
    };

    /** @brief Original position bank and exact width owned by a retained verifier child. */
    struct ExactVerifierIngressRows
    {
        int width; ///< Fixed capacity (or live extent when liveRows is null) of this retained child.
        NativeIntInput positions; ///< Exact original positional operand and owner.
        const std::int32_t *liveRows = nullptr; ///< Optional device live-row count word for counted serving decode bodies.
    };

    /** @brief Distinct live authorities for one common set of original graph roles. */
    using AttentionIngressRows = std::variant<ExactDecodeRow, ExactPrefillIngressRows>;

    /** @brief Original compact bank publishers; decode has one pool-and-carry stage. */
    struct CompactStateRegion
    {
        GraphNodeRef pool;
        GraphNodeRef carry;
    };

    /** @brief The two projection producers and optional ordered compact state for one original compressor. */
    struct DecodeCompressorRegion
    {
        GraphNodeRef kv;
        GraphNodeRef score;
        std::optional<CompactStateRegion> publication;
    };

    /** @brief Original CSA-only pre-attention producers and their indexer compressor. */
    struct DecodeIndexerRegion
    {
        DecodeCompressorRegion compressor;
        GraphNodeRef weights;
        GraphNodeRef query;
        GraphNodeRef queryFinish;
    };

    /** @brief Typed original roles for the window/HCA/CSA local compute region. */
    struct DecodeIngressRegion
    {
        GraphNodeRef normalized;
        GraphNodeRef queryA;
        GraphNodeRef queryBottleneck;
        GraphNodeRef queryB;
        GraphNodeRef queryFinish;
        GraphNodeRef rawKV;
        GraphNodeRef rawFinish;
        std::optional<DecodeCompressorRegion> compressor;
        std::optional<DecodeIndexerRegion> indexer;
    };

    /**
     * @brief Replace the original local pre-attention arithmetic with its one-grid CUDA body.
     * @param graph Original cold participant-local attention graph, with all consumers already declared.
     * @param rows Original ordinary decode position or prefill-prefix owner.
     * @param region Exact original local projection and head roles.
     * @throws std::invalid_argument If the graph contains a wrong stage, operand or external edge.
     */
    void lowerAttentionIngress(ComputeGraph &graph, AttentionIngressRows rows, DecodeIngressRegion region);

    /** @brief Quote Hopper dense TP ingress from the non-executable maximum prefill declaration.
     * Its existing permanent request-length owner is authenticated structurally;
     * no count value is read and no executable chunk is constructed.
     * @param selectorRows Index pool rows of a layer with an indexer, otherwise zero.
     */
    void declareCountedAttentionIngressWorkspace(ComputeGraph &graph, const ForwardInput &declaration,
        GraphNodeRef normalized, GraphNodeRef queryA, GraphNodeRef queryBottleneck, GraphNodeRef queryB,
        const HopperIngressPlan::Formats &formats, int selectorRows);

    /** @brief Contract the verifier projections only, leaving pending-bank writers independent. */
    void lowerAttentionIngress(ComputeGraph &graph, ExactVerifierIngressRows rows, DecodeIngressRegion region);

    /** @brief One manifested layer's observation in the original PMA-backed target arena. */
    struct DSparkPrefillHCTapeBinding
    {
        FloatBinding root; ///< Original DSPARK_CONTEXT_CAPTURE root (not a copied trunk).
        int window, layers, ordinal;
        std::optional<DeviceRowRange::CaptureIdentity> rows; ///< Counted prefill identity; absent for exact verifier rows.
    };

    /** @brief Consume the preceding FFN at the next ingress. For mapped layers
     * retain both collective dependencies and fold the local FP32 combine into HC.
     * @param tape Optional DSpark observation of the preceding layer. A sharded layer
     * has its complete residual only here, after the FFN sum. Its rows must be the ingress rows. */
    void lowerPriorFFNIntoIngress(ComputeGraph &graph, const GraphNodeRef &prior, const GraphNodeRef &ingress,
        const GraphNodeRef &mappedCombine, std::optional<DSparkPrefillHCTapeBinding> tape = {});

    /** @brief Contract the last FFN write, optional row selection, head projection and normalized read.
     * The vocabulary projection consumes the same retained final node and FP32 output.
     * @param tape Optional DSpark observation of the last layer, with the same rows as the trunk. */
    void lowerTerminalHeadIngress(ComputeGraph &graph, DeviceId device, DeviceRowRange rows,
        const GraphNodeRef &prior, const GraphNodeRef &mappedCombine, const GraphNodeRef &normalized,
        std::optional<DSparkPrefillHCTapeBinding> tape = {});

    /** @brief Carry the ingress-owned dense TP grid identity across the explicit output sum. */
    [[nodiscard]] std::shared_ptr<cuda::DenseTPPrefillGridControl> requireDensePrefillLayerGrid(
        ComputeGraph &graph, const GraphNodeRef &ingress, const ExactPrefillIngressRows &rows);
} // namespace llaminar2::deepseek4
