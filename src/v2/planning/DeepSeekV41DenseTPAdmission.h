/**
 * @file DeepSeekV41DenseTPAdmission.h
 * @brief Binds the cards that compute the dense layers of DeepSeek-V4.1 to their parts of the weights, before any byte is priced.
 */
#pragma once

#include "config/TensorParallelConfig.h"

#include <cstddef>
#include <optional>

namespace llaminar2
{
class PlanningModelMetadata;
struct ModelMemoryProfile;
struct MoERoutedExpertPlacementPlan;
struct MTPRuntimeConfig;

/**
 * @return The part of every card, in the order of the domain.
 * @throws std::invalid_argument for cards, a policy or an encoding that cannot be cut this way.
 */
TensorParallelConfig admitDeepSeekV41DenseCards(const MoERoutedExpertPlacementPlan &plan, const PlanningModelMetadata &model, const MTPRuntimeConfig &mtp);

/**
 * @return Host bytes that the dense weights of one card take until its rank has built all graphs. BF16 and quantized matrices are
 * read from the mapped file, except the shared expert's half along its inputs; that one and FP32 tensors are copied. Cards share the
 * original of an FP32 tensor, which is charged to the first one.
 */
std::size_t deepSeekV41HostWeightCopyBytes(const ModelMemoryProfile &profile, DeviceId card, int shard, int shards, const std::optional<DeviceShardingAssignment> &part);
} // namespace llaminar2
