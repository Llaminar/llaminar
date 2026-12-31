/**
 * @file ServingPoolAgreement.h
 * @brief One pool shape for all ranks of a tensor-parallel server.
 */
#pragma once

#include "interfaces/IMPIContext.h"
#include "planning/MemoryPlanner.h"

#include <vector>

namespace llaminar2
{
/** @return Whether @p yes holds on every rank. All ranks call this together. */
bool agreeWithAllRanks(const IMPIContext &ranks, bool yes);

/**
 * @brief Plan this rank's memory. With a packed serving pool, all ranks end with the same pool shape.
 *
 * Every rank plans its own pool first, because its memory and the size of its
 * pages may differ from the others'. The smallest of each number then fits
 * everywhere, and a rank that could have had more plans again.
 * @param ranks The ranks that share the model; null when this one has all of it.
 * @throws What the planner throws, on the ranks where it does, and std::runtime_error on the others.
 */
MemoryPlan planServingPools(const ModelMemoryProfile &profile, std::vector<DevicePlanConfig> &devices, const IMPIContext *ranks);
} // namespace llaminar2
