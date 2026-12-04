/**
 * @file DeepSeekV4PostAttentionLowering.h
 * @brief Participant-local post-attention lowering from the original layer cut.
 *
 * The model declares placement and phases only. This backend binder consumes
 * their original arena, runtime table and explicit ticket roles, and neither
 * rebuilds placement nor creates a private CPU transaction.
 */
#pragma once

#include "DeepSeekV4DecodeIngressLowering.h"

namespace llaminar2::deepseek4
{
    /** @brief Exact original output and FFN retirement references in the composed graph. */
    struct PostAttentionFrontier
    {
        GraphNodeRef grouped, projection, attentionWrite, ffnWrite;
    };

    /** @brief The original layer owns either all experts locally or a real colocated CPU ticket. */
    enum class PostAttentionBoundary { DeviceOnly, ColocatedCPU };

    /**
     * @brief Contract the original CUDA output/FFN region with the declared execution boundary.
     * @param graph Original cold merged attention/FFN declaration.
     * @param rows The exact ordinary decode or counted prefill owner, not a bucket-size test.
     * @param frontiers Original output projection chain and final paired HC write.
     * @param boundary Exact physical service policy; a missing CPU ticket cannot become a singleton.
     * @throws std::invalid_argument If the graph lacks the complete original operands or ticket witness.
     */
    void lowerPackedPostAttention(ComputeGraph &graph, AttentionIngressRows rows,
        const PostAttentionFrontier &frontiers, PostAttentionBoundary boundary);
}
