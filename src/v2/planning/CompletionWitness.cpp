/**
 * @file CompletionWitness.cpp
 * @brief Bounded deterministic completion-order decision for page frames.
 *
 * The algorithm is deliberately small and total: it tries one completion
 * order (declared request order) and checks phase arithmetic exactly.
 * A request may advance to its resident peak only from frames that are free
 * now or become free when earlier requests in that order finish. A preserved
 * request keeps its current extent and never frees frames in this witness.
 * Anything unprovable is a typed refusal, never a guessed progress step.
 * This is the page-frame subset of the complete all-resource/topology witness
 * (design §5.3, plan P0/P5); callers must compose the remaining classes.
 */
#include "CompletionWitness.h"
#include <algorithm>
#include <cstdio>
#include <limits>

namespace llaminar2::planning
{
bool phaseFits(std::size_t frames, std::size_t occupied, std::size_t needed)
{
    if (needed > frames || occupied > frames) return false;
    // Checked subtraction form: no addition overflow, no underflow.
    return needed <= frames - occupied;
}

CompletionWitness proveCompletionOrder(std::size_t frames, std::span<const WitnessRequest> requests)
{
    return proveCompletionOrder(frames, {}, requests);
}

bool proveCompletionOrderInto(WitnessWorkspace &workspace, std::size_t frames,
    const WitnessBaseOccupancy &base, std::span<const WitnessRequest> requests)
{
    // Fixed workspace only: refusal in the supplied buffer, steps in fixed cells.
    if (!workspace.valid() || requests.size() > workspace.requests().size() ||
        requests.size() * 2 + 1 > workspace.steps().size())
    {
        std::snprintf(workspace.refusal(), workspace.refusalCapacity(),
            "workspace cell capacity cannot hold the supplied request set");
        return false;
    }
    for (auto &step : workspace.steps()) step = {};
    const auto decide = [&]() -> bool {
        if (!frames)
        {
            std::snprintf(workspace.refusal(), workspace.refusalCapacity(),
                "zero materialized frames");
            return false;
        }
        std::size_t total_occupied = 0;
        if (!base.checkedTotal(total_occupied))
        {
            std::snprintf(workspace.refusal(), workspace.refusalCapacity(),
                "base occupancy overflows");
            return false;
        }
        if (requests.empty())
        {
            if (total_occupied > frames)
            {
                std::snprintf(workspace.refusal(), workspace.refusalCapacity(),
                    "base occupancy exceeds the materialized pool");
                return false;
            }
            return true;
        }
        for (const auto &request : requests)
        {
            if (!request.peak_frames || request.peak_frames > frames)
            {
                std::snprintf(workspace.refusal(), workspace.refusalCapacity(),
                    "declared request cannot fit any single resident phase");
                return false;
            }
            if (request.occupied_frames > request.peak_frames)
            {
                std::snprintf(workspace.refusal(), workspace.refusalCapacity(),
                    "occupied frames exceed the declared request peak");
                return false;
            }
            if (request.occupied_frames > std::numeric_limits<std::size_t>::max() - total_occupied)
            {
                std::snprintf(workspace.refusal(), workspace.refusalCapacity(),
                    "occupied frame total overflows");
                return false;
            }
            total_occupied += request.occupied_frames;
        }
        if (total_occupied > frames)
        {
            std::snprintf(workspace.refusal(), workspace.refusalCapacity(),
                "currently occupied frames exceed the materialized pool");
            return false;
        }
        // Bounded DETERMINISTIC safe-order search (architecture-review item 6):
        // repeatedly complete ANY request currently feasible (in record order
        // for determinism); physical record order must never decide capacity —
        // the [A,B]/[B,A] counterexample (A holds 2/peak 8, B holds 5/peak 6,
        // 10 frames) is feasible only by completing B first. A full pass with
        // no progress is a proof of infeasibility (exact refusal).
        std::size_t free_now = frames - total_occupied;
        std::size_t step_count = 0;
        std::vector<bool> done(requests.size(), false);
        std::size_t remaining = requests.size();
        std::size_t progress = 0;
        while (remaining != 0)
        {
            progress = 0;
            for (std::size_t index = 0; index < requests.size(); ++index)
            {
                if (done[index]) continue;
                const auto &request = requests[index];
                if (request.preserved)
                {
                    workspace.steps()[step_count++] = {WitnessStep::Kind::Preserve,
                        request.generation, request.record, request.occupied_frames, 0};
                    done[index] = true;
                    --remaining;
                    progress = 1;
                    break;
                }
                const std::size_t demand =
                    request.peak_frames - request.occupied_frames;
                if (demand > free_now) continue; // Not feasible yet.
                workspace.steps()[step_count++] = {WitnessStep::Kind::Advance,
                    request.generation, request.record, demand, 0};
                free_now += request.occupied_frames;
                if (free_now > frames) free_now = frames;
                workspace.steps()[step_count++] = {WitnessStep::Kind::FinalRetire,
                    request.generation, request.record, 0, request.occupied_frames};
                done[index] = true;
                --remaining;
                progress = 1;
                break;
            }
            if (progress == 0)
            {
                std::snprintf(workspace.refusal(), workspace.refusalCapacity(),
                    "no completion order: no feasible request can be completed now "
                    "(attempted a deterministic safe-order pass)");
                return false;
            }
        }
        return true;
    };
    return decide();
}

std::size_t witnessWorkspaceBytes(std::size_t records)
{
    // Exact membership-sized bytes: records+1 request cells, 2*(records+1)+1
    // step cells, fixed refusal buffer. No arbitrary cap; every intermediate
    // multiplication/addition is checked so a huge membership refuses.
    if (records == std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("Witness workspace membership overflows");
    const std::size_t request_cells = records + 1;
    if (request_cells > std::numeric_limits<std::size_t>::max() / 2 - 1 ||
        request_cells > std::numeric_limits<std::size_t>::max() / sizeof(WitnessRequest))
        throw std::overflow_error("Witness workspace request cells overflow");
    const std::size_t step_cells = request_cells * 2 + 1;
    if (step_cells > std::numeric_limits<std::size_t>::max() / sizeof(WitnessStep))
        throw std::overflow_error("Witness workspace step cells overflow");
    std::size_t total = 0;
    auto add = [&](std::size_t bytes) {
        if (bytes > std::numeric_limits<std::size_t>::max() - total)
            throw std::overflow_error("Witness workspace byte total overflows");
        total += bytes;
    };
    add(request_cells * sizeof(WitnessRequest));
    add(step_cells * sizeof(WitnessStep));
    add(kWitnessRefusalBytes);
    return total;
}

CompletionWitness proveCompletionOrder(std::size_t frames, const WitnessBaseOccupancy &base,
    std::span<const WitnessRequest> requests)
{
    CompletionWitness witness;
    if (!frames)
    {
        witness.refusal = "zero materialized frames";
        return witness;
    }
    std::size_t total_occupied = 0;
    if (!base.checkedTotal(total_occupied))
    {
        witness.refusal = "base occupancy overflows";
        return witness;
    }
    if (requests.empty())
    {
        if (total_occupied <= frames)
            witness.steps.push_back({WitnessStep::Kind::FinalRetire, 0, 0, 0});
        else
            witness.refusal = "base occupancy exceeds the materialized pool";
        return witness;
    }
    for (const auto &request : requests)
    {
        if (!request.peak_frames || request.peak_frames > frames)
        {
            witness.refusal = "declared request cannot fit any single resident phase";
            return witness;
        }
        if (request.occupied_frames > request.peak_frames)
        {
            witness.refusal = "occupied frames exceed the declared request peak";
            return witness;
        }
        if (request.occupied_frames > std::numeric_limits<std::size_t>::max() - total_occupied)
        {
            witness.refusal = "occupied frame total overflows";
            return witness;
        }
        total_occupied += request.occupied_frames;
    }
    if (total_occupied > frames)
    {
        witness.refusal = "currently occupied frames exceed the materialized pool";
        return witness;
    }
    std::size_t free_now = frames - total_occupied; // Frames not occupied by base or live requests.
    // Bounded DETERMINISTIC safe-order search (architecture-review item 6):
    // physical record order never decides capacity. Preserved requests stay
    // at their current extent (occupancy remains charged). A full feasible
    // pass with no progress is an exact infeasibility proof.
    std::vector<bool> done(requests.size(), false);
    std::size_t remaining = requests.size();
    while (remaining != 0)
    {
        std::size_t progress = 0;
        for (std::size_t index = 0; index < requests.size(); ++index)
        {
            if (done[index]) continue;
            const auto &request = requests[index];
            if (request.preserved)
            {
                witness.steps.push_back({WitnessStep::Kind::Preserve,
                    request.generation, request.record, request.occupied_frames, 0});
                done[index] = true;
                --remaining;
                progress = 1;
                break;
            }
            const std::size_t demand = request.peak_frames - request.occupied_frames;
            if (demand > free_now) continue; // Not feasible yet.
            witness.steps.push_back({WitnessStep::Kind::Advance,
                request.generation, request.record, demand, 0});
            free_now += request.occupied_frames;
            if (free_now > frames) free_now = frames; // Guard against arithmetic error.
            witness.steps.push_back({WitnessStep::Kind::FinalRetire,
                request.generation, request.record, 0, request.occupied_frames});
            done[index] = true;
            --remaining;
            progress = 1;
            break;
        }
        if (progress == 0)
        {
            witness.refusal = "no completion order: no feasible request can be completed now "
                              "(attempted a deterministic safe-order pass)";
            witness.steps.clear(); // Fail closed: no usable partial plan after refusal.
            return witness;
        }
    }
    return witness;
}

} // namespace llaminar2::planning
