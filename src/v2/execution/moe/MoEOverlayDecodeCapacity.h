/**
 * @file MoEOverlayDecodeCapacity.h
 * @brief How many rows, requests and drafts one decode step of an ExpertOverlay placement can have.
 *
 * The memory plan, the activation channels, the transaction protocol and the graphs of the expert ranks must be built for the
 * same step. All of them take these numbers from here.
 */
#pragma once

#include "execution/config/RuntimeConfig.h"
#include "execution/mpi_orchestration/RankExecutionPlan.h"

#include <algorithm>

namespace llaminar2
{
/** @brief Bounds of one decode step, equal on every rank of the placement. */
struct MoEOverlayDecodeCapacity
{
    int rows = 1;        ///< Rows of all requests together.
    int requests = 1;    ///< Requests of one step.
    int draft_depth = 0; ///< Drafts of a request; zero without speculation.

    /**
     * @param plan This rank's part of the placement.
     * @param mtp The MTP policy whose graphs the runner retains; it can differ from that of the running request.
     */
    [[nodiscard]] static MoEOverlayDecodeCapacity of(const RankExecutionPlan &plan, const MTPRuntimeConfig &mtp)
    {
        const int batch = std::max(1, plan.runtime.batch_size);
        if (retainsMTPGraphCapacity(mtp))
            return {std::max(1, resolveMTPRetainedTargetQueryRows(mtp)), batch, resolveMTPRetainedDraftCapacity(mtp)};
        // Every request of a serving session has one row.
        if (const int seats = plan.runtime.overlay_serving_seats; seats > 0) return {seats, seats, 0};
        // A drafter that belongs to the target runs on the continuation only; the expert ranks see the rows that it wants verified.
        return {plan.speculative_target_rows, batch, plan.speculative_target_rows - 1};
    }
};
} // namespace llaminar2
