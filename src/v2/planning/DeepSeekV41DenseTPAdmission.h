/**
 * @file DeepSeekV41DenseTPAdmission.h
 * @brief Binds the cards that compute the dense layers of DeepSeek-V4.1 to their parts of the weights, before any byte is priced.
 */
#pragma once

#include "config/TensorParallelConfig.h"

namespace llaminar2
{
class PlanningModelMetadata;
struct MoERoutedExpertPlacementPlan;
struct MTPRuntimeConfig;

/**
 * @return The part of every card, in the order of the domain.
 * @throws std::invalid_argument for cards, a policy or an encoding that cannot be cut this way.
 */
TensorParallelConfig admitDeepSeekV41DenseCards(const MoERoutedExpertPlacementPlan &plan, const PlanningModelMetadata &model, const MTPRuntimeConfig &mtp);
} // namespace llaminar2
