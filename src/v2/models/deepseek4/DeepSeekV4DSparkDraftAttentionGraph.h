/**
 * @file DeepSeekV4DSparkDraftAttentionGraph.h
 * @brief Participant-local CPU draft attention over one committed sidecar ring segment.
 *
 * The original prepared sidecar and arena supply all operands. The graph
 * consumes the whole fixed draft block without advancing committed state.
 */
#pragma once

#include "DeepSeekV4PreparedDrafter.h"
#include "memory/GraphArenaStorageLayout.h"

#include <array>
#include <memory>
#include <string>

namespace llaminar2 { class BufferArena; class ComputeGraph; }

namespace llaminar2::deepseek4
{
/**
 * @brief Declare one reusable CPU attention block's ingress and scratch roots.
 * @param manifest Validated draft geometry and committed window.
 * @param device Exact admitted CPU participant.
 * @return Typed arena declarations; the existing committed ring is not allocated again.
 */
std::array<GraphArenaStorageEntry, 13> makeDSparkCPUDraftAttentionWorkspace(
    const DeepSeekV4DrafterManifest &manifest, DeviceId device);

/** @brief Lower one original CPU draft attention site onto its admitted roots. */
class DSparkCPUDraftAttentionGraph final
{
public:
    /**
     * @brief Append all fixed-row HC, attention, and residual stages in producer order.
     * @details The manifest's method selects the key visibility: the noncausal block of
     * DSpark, or one causal NextN proposal row ordered by @p step.
     * @param graph Participant-local graph whose ingress wrote trunk and positions.
     * @param predecessor Original ingress producer (or preceding block terminal).
     * @param prefix Unique layer node-name prefix.
     * @param owner Prepared sidecar retained by the attention stage.
     * @param layer Manifest layer ordinal and packed-ring segment selector.
     * @param arena Exact arena backing the declared buffer IDs.
     * @param step NextN only: host cell with the running proposal index.
     * @param terminalQueryRows Optional live query/output row count in [1, blockSize] for terminal-layer dead-row trimming (Track 113); 0 runs all blockRows while always keeping all blockRows KV keys live.
     * @return Name of the stage that publishes the next draft trunk.
     */
    static std::string append(ComputeGraph &graph, const std::string &predecessor,
        const std::string &prefix, std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
        std::size_t layer, const BufferArena &arena, const std::int32_t *step = nullptr,
        int terminalQueryRows = 0);
};
} // namespace llaminar2::deepseek4
