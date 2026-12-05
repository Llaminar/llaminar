/**
 * @file DeepSeekV4DSparkCommittedContextGraph.h
 * @brief Participant-local draft context publication from the target's accepted capture rows.
 *
 * The generation timeline sets the exact row count before entering this
 * fragment. The fragment writes only those committed input rows, then the
 * parent publishes the frontier after both target and draft state complete.
 */
#pragma once

#include "DeepSeekV4DSparkPreparedSidecar.h"
#include "execution/compute_stages/stages/qwen4exp/Qwen4ExpPrimitiveStage.h"
#include "memory/GraphArenaStorageLayout.h"

#include <array>
#include <optional>

namespace llaminar2 { class ComputeGraph; }
namespace llaminar2::deepseek4
{
/**
 * @brief Admitted target HC capture and exact reusable FC/KV scratch roots for draft context append.
 * @param manifest Exact paired-source capture width, block geometry, and ring policy.
 * @param device Exact admitted CPU participant.
 * @return Activation declarations covering the surviving suffix only, never the full target prompt.
 * @details The canonical ring and authoritative target positions are not duplicate roots.
 */
std::array<GraphArenaStorageEntry, 3> makeDSparkCommittedContextWorkspace(
    const DeepSeekV4DSparkManifest &manifest, DeviceId device);

/** @brief Preallocated operands for a graph leaf whose HCs are already known to be committed. */
struct DSparkContextAppendArena
{
    Qwen4ExpFloatBinding capture;     ///< [live rows, captureWidth] selected target HC means at the root.
    Qwen4ExpFloatBinding projected;   ///< [live rows, hidden], reused across draft stages after normalization.
    Qwen4ExpFloatBinding latent;      ///< [live rows, headDim], sequential stage scratch.
    Qwen4ExpIntInput positions;      ///< Original CPU forward positions or an exact named arena subview.
    Qwen4ExpIntBinding committedRing; ///< Root of all manifested stage rings, same root as the draft graph.
};

/** @brief Declare a participant-local CPU leaf that publishes only committed target rows. */
class DSparkCPUCommittedContextGraph final
{
public:
    /**
     * @brief Build one positive committed-row variant; there is no empty-work leaf.
     * @param graph Original local graph that owns the input and completion edges.
     * @param predecessor Capture producer or absent for a leaf whose parent orders ingress.
     * @param prefix Unique node-name prefix in this graph.
     * @param owner Prepared sidecar matching this participant, retained through graph lifetime.
     * @param liveRows Exact surviving row count, no greater than the manifested window.
     * @param arena Existing operand roots and the original position span.
     * @return Name of the last packed-ring publication node, before any frontier advance.
     */
    static std::string append(ComputeGraph &graph, const std::optional<std::string> &predecessor,
        const std::string &prefix, std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> owner,
        int liveRows, const DSparkContextAppendArena &arena);
};

/**
 * @brief Append the surviving suffix of original CPU prefill and join it before frontier publication.
 * @param graph Original prefill graph whose terminal already depends on the packed HC suffix.
 * @param owner Prepared sidecar on that graph's exact participant.
 * @param livePromptRows Number of actual original forward rows, including any restored suffix.
 * @param arena Preallocated roots with positions borrowing the whole original CPU forward span.
 */
void appendDSparkCPUCommittedPrefillSuffix(ComputeGraph &graph,
    std::shared_ptr<const DeepSeekV4DSparkPreparedSidecar> owner, int livePromptRows, DSparkContextAppendArena arena);
} // namespace llaminar2::deepseek4
