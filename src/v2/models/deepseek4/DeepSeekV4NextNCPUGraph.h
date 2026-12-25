/**
 * @file DeepSeekV4NextNCPUGraph.h
 * @brief CPU context publication and proposal step of the learned DeepSeek-V4 NextN layer.
 *
 * Both graphs share one input rule: a row joins the target residual at its
 * position with the following token. The context graph writes the keys of rows
 * the target has committed. It needs no attention or expert work, because a key
 * depends only on the row's input. The step graph runs the whole layer for one
 * proposal and continues from its own residual; it writes no committed state.
 */
#pragma once

#include "DeepSeekV4DSparkCPUProposalGraph.h"
#include "execution/compute_stages/StageValueBindings.h"

#include <vector>

namespace llaminar2::deepseek4
{
/** @brief Host cells of the request controller read by one proposal step. */
struct NextNStepControl
{
    const std::int32_t *frontier; ///< Committed target rows before this transaction.
    const std::int32_t *anchor;   ///< Token of step zero, already chosen by the target.
    const std::uint64_t *seed;    ///< Request RNG key; unused by the greedy law.
    const std::int32_t *step;     ///< Index of the running proposal.
};

/**
 * @brief Declare the captured residuals, the packed ring with its carried residual, and row scratch.
 * @param manifest NextN drafter geometry.
 * @param device Exact CPU participant.
 */
[[nodiscard]] std::vector<GraphArenaStorageEntry> makeNextNCPUContextWorkspace(
    const DeepSeekV4DrafterManifest &manifest, DeviceId device);

/**
 * @brief Declare the proposal records and head roots of the step graph.
 * @param proposals Largest retained number of proposals.
 * @param supportCapacity Physical compact support width of each proposal distribution.
 */
[[nodiscard]] std::vector<GraphArenaStorageEntry> makeNextNCPUProposalWorkspace(
    const DeepSeekV4DrafterManifest &manifest, DeviceId device, int proposals, int supportCapacity);

/** @brief Source rows of one committed append. */
struct NextNCommittedRows
{
    const std::int32_t *tokens;    ///< Token of each committed target row; it completes the row before it.
    const std::int32_t *positions; ///< Position of each committed target row.
    int rows;                      ///< Exact committed target rows.
};

/**
 * @brief Append the keys completed by newly committed target rows, then carry the last residual.
 * @param graph Participant-local graph.
 * @param predecessor Producer of the captured residuals, or absent if the caller orders ingress.
 * @param prefix Unique node-name prefix.
 * @param owner Prepared NextN drafter.
 * @param embedding Target-owned token embedding.
 * @param committed Stable host rows read at execution.
 * @param arena Arena holding makeNextNCPUContextWorkspace().
 * @return Terminal node; the caller joins it before the target frontier moves.
 * @details More rows than the window need only their last window + 1 captured residuals.
 */
[[nodiscard]] std::string appendNextNCPUCommittedContext(ComputeGraph &graph, const std::optional<std::string> &predecessor,
    const std::string &prefix, std::shared_ptr<const DeepSeekV4PreparedDrafter> owner, TensorBase &embedding,
    NextNCommittedRows committed, const BufferArena &arena);

/** @brief Join the committed append of one target prefill before its frontier is published. */
void appendNextNCPUPrefillSuffix(ComputeGraph &graph, std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const BufferArena &arena, TensorBase &embedding, const std::int32_t *tokens, const std::int32_t *positions, int rows);

/**
 * @brief Build the reusable graph of one proposal step.
 * @param owner Prepared NextN drafter.
 * @param target Frozen target weights that own the embedding and output projection.
 * @param control Host cells; the caller advances `step` between executions.
 * @param policy Immutable proposal law.
 * @param arena Arena holding the context, draft block and proposal roots.
 */
[[nodiscard]] ComputeGraph buildNextNCPUStepGraph(std::shared_ptr<const DeepSeekV4PreparedDrafter> owner,
    const FrozenModelWeightSet &target, NextNStepControl control, DSparkDraftHeadPolicy policy, const BufferArena &arena);

/** @return The target's prepared token embedding, checked against the drafter's borrowed role. */
[[nodiscard]] const WeightBinding &borrowedTargetTable(const DeepSeekV4DrafterManifest &manifest,
    const FrozenModelWeightSet &target, DrafterGlobalWeight role, DeviceId device);
} // namespace llaminar2::deepseek4
