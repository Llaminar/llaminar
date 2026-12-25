/**
 * @file DeepSeekV4PostRouterLineage.h
 * @brief Authenticate a retained post owner's router mode before contracting its producer.
 *
 * Physical width alone does not distinguish serial decode from the last row of
 * a mapped prefill. The latter must still publish the original grouped route
 * plan; it must not opt in to verifier arithmetic or consume a decode ticket.
 */
#pragma once

#include "execution/compute_stages/stages/MoEIntermediateShardPipeline.h"
#include "execution/compute_stages/stages/MoERoutingStage.h"

namespace llaminar2::deepseek4
{
    /** @brief Match the original mapped graph declaration to the retained counted or serial owner. */
    [[nodiscard]] inline bool matchesMappedPostRouter(MoEOverlayServicePhaseHint owner, int rows,
        const MoEIntermediateShardPipelineParams &shard, const MoERoutingStage::Params &router) noexcept
    {
        using Phase = MoEOverlayServicePhaseHint;
        using Mode = MoEIntermediateShardRowMode;
        if (rows <= 0 || shard.rows != rows || router.seq_len != rows || shard.phase != owner ||
            router.force_decode_equivalent_verifier_prefill != (owner == Phase::GroupedVerifier))
            return false;
        // Verifier rows use decode arithmetic at every width, including one.
        if (owner == Phase::GroupedVerifier)
            return shard.row_mode == Mode::Grouped && !shard.live_rows &&
                router.force_grouped_verifier_prefill_for_decode == (rows == 1);
        if (owner == Phase::Prefill)
            return shard.row_mode == Mode::Grouped &&
                router.force_grouped_verifier_prefill_for_decode == (rows == 1);
        return owner == Phase::Decode && rows == 1 && shard.row_mode == Mode::Decode &&
            !router.force_grouped_verifier_prefill_for_decode;
    }
}
