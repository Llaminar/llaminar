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
        struct Stripe { ILocalTPContext *tp; int participant; Qwen4ExpIntBinding count; };
        std::optional<Stripe> stripe = {};
    };

    /** @brief Quote the original dense TP sparse bank without inventing a live owner. */
    void declareCountedDecodedKVWorkspace(ComputeGraph &graph, DeviceId device, GraphNodeRef sparse);

    /** @brief Replace the original local attention region after authenticating the phase's device authority and exact edges. */
    struct AttentionProjectionFrontier;
    void lowerNativeAttention(ComputeGraph &graph, const AttentionIngressRows &rows, const NativeAttentionRegion &region,
        const AttentionProjectionFrontier *fusedWo = nullptr, GraphNodeRef ingress = {});
}
