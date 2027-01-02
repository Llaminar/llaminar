/**
 * @file DeepSeekV4DSparkDraftFFNGraph.h
 * @brief Participant-local CPU draft FFN with the original native routed and shared experts.
 *
 * The route distribution is temporary. It cannot reach the target router,
 * shared state, or demand and migration authorities.
 */
#pragma once

#include "DeepSeekV4DSparkDraftAttentionGraph.h"

namespace llaminar2::deepseek4
{
/**
 * @brief Declare the seven additional roots needed by a fixed CPU draft FFN.
 * @param manifest Validated draft geometry and expert widths.
 * @param device Exact admitted CPU participant.
 * @return Additional arena declarations; trunk and HC work reuse the attention roots.
 */
std::array<GraphArenaStorageEntry, 7> makeDSparkCPUDraftFFNWorkspace(
    const DeepSeekV4DrafterManifest &manifest, DeviceId device);

/** @brief Lower complete CPU draft blocks with the original prepared source and fixed arena. */
class DSparkCPUDraftFFNGraph final
{
public:
    /**
     * @brief Append all manifested attention/FFN layers in scratch-retirement order.
     * @param graph Participant-local draft graph, not a nested execution owner.
     * @param predecessor Original edge publishing the block's positions and HC trunk.
     * @param owner Prepared sidecar matching this exact CPU participant.
     * @param arena Exact arena backing the reusable attention/FFN roots and original ring.
     * @param step NextN only: host cell with the running proposal index.
     * @param terminalActiveRows Optional live row prefix in [1, blockSize] for the terminal layer (Track 113 tight_rows); 0 runs all blockRows.
     * @return Name of the final HC trunk producer for the target-owned output head.
     */
    static std::string appendBlocks(ComputeGraph &graph, const std::string &predecessor,
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, const BufferArena &arena,
        const std::int32_t *step = nullptr, int terminalActiveRows = 0);

private:
    /**
     * @brief Append a draft-only routed/shared FFN and join before the HC write.
     * @param graph Original local block graph.
     * @param predecessor Layer's completed draft attention trunk producer.
     * @param prefix Unique prefix for the layer's nodes.
     * @param owner Exact prepared draft source (retained for the stages' lifetime).
     * @param layer Manifest layer ordinal; selects its expert engines and two clamp policies.
     * @param arena Original arena, already validated for this graph family.
     * @param activeRows Optional live row prefix in [1, blockSize] (0 runs all blockRows).
     * @return Name of the completed residual publication edge.
     */
    static std::string append(ComputeGraph &graph, const std::string &predecessor, const std::string &prefix,
        std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, std::size_t layer, const BufferArena &arena,
        int activeRows = 0);
};
} // namespace llaminar2::deepseek4
