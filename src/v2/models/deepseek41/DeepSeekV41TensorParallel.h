/**
 * @file DeepSeekV41TensorParallel.h
 * @brief How several cards of one rank compute the dense layers of DeepSeek-V4.1 together.
 *
 * Each card owns whole output groups of the attention with the heads that they read, and a part of the shared expert. Mixers, the
 * compressor, the index queries and the scores are computed by every card, so all of them keep the same state, shortlists and routes.
 * Routed experts stay whole; the placement table says which card holds which.
 */
#pragma once

#include "DeepSeekV41MemoryGeometry.h"
#include "../deepseek4/DeepSeekV4TensorParallelGeometry.h"

#include <optional>

namespace llaminar2
{
struct GGUFModel;
struct ModelMemoryProfile;
struct MoERoutedExpertPlacementPlan;
struct RoutedExpertDomain;

/**
 * @brief The dimensions that decide how the attention is cut.
 * @details DeepSeek-V4 and V4.1 cut query, sinks and grouped output projection along the same axes, so both use DeepSeekV4TensorParallelGeometry.
 */
DeepSeekV4MemoryGeometry groupedAttentionDimensions(const DeepSeekV41MemoryGeometry &model);
/** @return The dimensions of a model whose attention is cut by whole output groups; empty for any other model. */
std::optional<DeepSeekV4MemoryGeometry> groupedAttentionDimensions(const ModelMemoryProfile &profile);
/** @copydoc groupedAttentionDimensions(const ModelMemoryProfile &) */
std::optional<DeepSeekV4MemoryGeometry> groupedAttentionDimensions(const GGUFModel &model);

/** @throws std::invalid_argument when @p assignment does not name whole output groups of one of @p participants. */
DeepSeekV41DenseShare deepSeekV41DenseShare(const DeepSeekV41MemoryGeometry &model, const DeviceShardingAssignment &assignment, int participants);

/**
 * @brief The cards that compute the dense layers together.
 * @return Their domain in @p plan, which also holds the shared expert and the first tier of routed experts.
 * @throws std::invalid_argument for cards or a policy that the grids do not support.
 */
const RoutedExpertDomain &deepSeekV41DenseCards(const MoERoutedExpertPlacementPlan &plan);
} // namespace llaminar2
