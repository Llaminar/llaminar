/**
 * @file DeepSeekV4NativeAttentionLowering.h
 * @brief Contraction of original retained counted prefill and fixed-decode attention/state roles.
 *
 * The model supplies the original attention roles and, for a contracted
 * decode row, its ingress and projection frontiers. The rank sum, FFN
 * and CPU work remain outside the participant-local attention body.
 */
#pragma once

#include "DeepSeekV4DecodeIngressLowering.h"
#include "DeepSeekV4GridVisitBinding.h"
#include "kernels/deepseek4/DeepSeekV4DecodeLayout.h"
#include "execution/local_execution/graph/LocalMegakernelLowering.h"

namespace llaminar2 { class ILocalTPContext; }
namespace llaminar2::deepseek4
{
    /** @brief Original per-layer consumer frontiers behind completed ingress. */
    struct NativeAttentionRegion
    {
        std::optional<GraphNodeRef> indexer;
        GraphNodeRef sparse, raw;
        enum class RawPublication { WithinAttention, WithinOutputProjection };
        RawPublication rawPublication = RawPublication::WithinAttention;
        /** @brief Collective endpoint in the resident grid. The live extent is
         * derived there from the common chunk publication, not an arena mirror. */
        struct PeerStripe { ILocalTPContext *tp; int participant; };
        std::optional<PeerStripe> peer = {};
        std::optional<DecodeAttentionLayout> decodeLayout = {}; ///< Required for a fixed TP projection owner.
        std::optional<GridVisitBinding> visit{}; ///< Diagnostic only; shared with this layer's post grid.
        TensorBase *terminalRow = nullptr; ///< Count and token of the only row kept behind the last prefill attention.
    };

    /** @brief Contract the attention cut under its participant's native capture envelope.
     *
     * A homogeneous F-shard graph starts ordinary: it has no host-service waves.
     * The first embedded peer exchange commits it to one device timeline before
     * contraction. Never replace a ticket authority or follower declared by the
     * routed service, or request a policy override from the common lowerer.
     * @return The surviving node that retires the last sparse query read.
     */
    inline GraphNodeRef contractNativeAttention(ComputeGraph &graph, LocalMegakernelRegionSpec spec)
    {
        if (spec.replacement && spec.replacement->isParticipantLocalCapturedTransfer() &&
            graph.nativeCaptureEnvelope() == GraphNativeCaptureEnvelope::Ordinary)
            graph.setNativeCaptureEnvelope(GraphNativeCaptureEnvelope::DeviceOwnedTimelineTransaction);
        return lowerLocalMegakernelRegion(graph, std::move(spec));
    }

    /** @brief Quote the original dense TP sparse bank without inventing a live owner. */
    void declareCountedDecodedKVWorkspace(ComputeGraph &graph, DeviceId device, GraphNodeRef sparse);

    struct AttentionProjectionFrontier;
    /** @brief Authenticate and replace the local attention region.
     * @return The exact query retirement frontier. A joined projection removes
     * both the sparse and raw nodes, so neither can authorize a later borrow.
     */
    [[nodiscard]] GraphNodeRef lowerNativeAttention(ComputeGraph &graph, const AttentionIngressRows &rows, const NativeAttentionRegion &region,
        const AttentionProjectionFrontier *fusedWo = nullptr, GraphNodeRef ingress = {});
}
