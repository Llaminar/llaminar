/**
 * @file DeepSeekV4VerifierPreSumLowering.h
 * @brief Contract the first half of a verified layer into one persistent CUDA grid.
 */
#pragma once

#include "DeepSeekV4InlineSum.h"
#include "execution/local_execution/graph/GraphComposer.h"
#include "kernels/deepseek4/DeepSeekV4PagedEntries.h"
#include "kernels/deepseek4/DeepSeekV4VerifierUndo.h"

#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace llaminar2
{
class TensorBase;
}

namespace llaminar2::deepseek4
{
    /**
     * @brief Run the rows of this layer as ordinary decode rows on the committed attention state (DeepSeekV4VerifierUndo.h).
     *
     * Chosen by the model graph for all layers of a participant or for none, where ordinary decode runs its dataflow programs.
     */
    struct VerifierDecodeRows
    {
        std::size_t layer;                              ///< Local layer, the index of its descriptor.
        TensorBase *replaced;                           ///< Arena root that keeps what the rows replace.
        std::size_t byteOffset, bytes;                  ///< The interval of this layer in that root.
        std::size_t bankOffset, bankBytes;              ///< The banks of the pre-attention dataflow in that root, one per row, shared by all layers.
        std::size_t tableOffset, tableBytes;            ///< The descriptors of all layers in that root. The stage stores the one of this layer.
        std::shared_ptr<VerifierUndoRegistry> registry; ///< Receives the descriptor of this layer for the restore launch.
        /** In the first layer only: roots of the committed ring and compressor carries. That stage saves the replaced state of all layers before its grid. */
        std::vector<std::pair<BufferId, TensorBase *>> savedRoots{};
        std::optional<InlineSum> attentionSum{};        ///< Present when the rows push their attention partials to the peers.
        /** The rows belong to different requests, and this is their state. With seatWidth == 1 no row is rejected (registry null); with seatWidth > 1 each seat saves its replaced slots (savedRoots empty). */
        std::optional<PreAttentionSeats> seats{};
        unsigned seatWidth = 1u;  ///< Rows per request when seats is set and reqFirst/reqWidth are null.
        unsigned seatCount = 0u;  ///< Number of seats in the session banks when seats is set and registry is non-null.
        bool exactPreSum = false; ///< True for exact VerifierPreSumProgram::prepareServing (all codebooks, no TP2 decode flow): one device, or shards with CPU experts.
        bool joinsOutput = false; ///< With exactPreSum: one launch for the attention and its output projection, where the graph has no room for two.
        const std::uint8_t *reqFirst = nullptr; ///< Optional per-row first index of its request (mixed-width verification).
        const std::uint8_t *reqWidth = nullptr; ///< Optional per-row width of its request (mixed-width verification).
    };

    /** @brief The cold stages between the previous layer's FFN and this layer's attention sum, by role. */
    struct VerifierPreSumRegion
    {
        GraphNodeRef ingress; ///< Projections, with the previous FFN attached where that layer ended in a sum.
        std::optional<GraphNodeRef> raw; ///< Pending raw records. Absent with decodeRows.
        std::optional<GraphNodeRef> attentionCompressor, indexerCompressor, selection;
        GraphNodeRef attention; ///< Sparse attention over pending banks, or with decodeRows the one stage that names the committed state.
        GraphNodeRef lowRank, output; ///< The output projection pair. The second one keeps its name.
        std::optional<VerifierDecodeRows> decodeRows; ///< Absent: the rows read pending banks, and the accepted prefix is published afterwards.
    };

    /**
     * @brief Replace the region by one stage. It records one cooperative launch, or with decodeRows the launches of the decode rows.
     * @param graph Cold participant graph that contains the whole layer.
     * @param device CUDA participant of every member.
     * @param width Exact rows of this verifier graph.
     * @param region All members, as they were declared.
     * @throws std::invalid_argument If a member has another role, participant or width.
     */
    void lowerVerifierPreSum(ComputeGraph &graph, DeviceId device, int width, const VerifierPreSumRegion &region);
} // namespace llaminar2::deepseek4
