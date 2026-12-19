/** @file DeepSeekV4ResidentRoots.h
 * @brief A resident CUDA F-shard owns its trunk and local fold. It has no
 * separate Qwen residual, quadratic mask, dense FFN or exported route slots.
 * These roots must disappear from the schema, not just from its price.
 */
#pragma once
#include "execution/moe/RoutedProjectionWorkspaceOwnership.h"
#include "memory/BufferId.h"
#include <array>
#include <stdexcept>

namespace llaminar2 {
struct GraphConfig;
struct GraphSchema;

/** @brief Select from the admitted graph's original domain, not the current request size. */
[[nodiscard]] RoutedProjectionWorkspaceOwnership graphProjectionOwnership(const GraphConfig &config);

/** @brief Single inventory shared by graph construction, the estimator and runtime checks. */
inline constexpr std::array residentRetiredRoots{
    BufferId::RESIDUAL, BufferId::GEMM_WORKSPACE, BufferId::GATE_PROJ, BufferId::UP_PROJ,
    BufferId::FFN_OUTPUT, BufferId::MOE_CANONICAL_ROUTE_CONTRIBUTIONS};

/** @brief Remove inherited roots before shape resolution, so even host backing is not reserved. */
void bindDeepSeekV4ResidentRoots(GraphSchema &schema, RoutedProjectionWorkspaceOwnership ownership);

/** @brief Validate the actual arena, including required physical local-fold and expert scratch banks. */
[[nodiscard]] inline bool hasExactProjectionRoots(RoutedProjectionWorkspaceOwnership ownership, const auto &has)
{
    switch (ownership)
    {
    case RoutedProjectionWorkspaceOwnership::IncludesGenericProjections:
        return has(BufferId::GATE_PROJ) && has(BufferId::UP_PROJ) && has(BufferId::FFN_OUTPUT);
    case RoutedProjectionWorkspaceOwnership::NativeDeepSeekV4CUDAIntermediateShard:
        for (auto id : residentRetiredRoots) if (has(id)) return false;
        return has(BufferId::MOE_COMBINED_OUTPUT) && has(BufferId::MOE_SHARED_EXPERT_OUTPUT) &&
            has(BufferId::MOE_GATE_SCRATCH) && has(BufferId::MOE_UP_SCRATCH);
    }
    throw std::invalid_argument("Unknown projection arena ownership");
}
}
