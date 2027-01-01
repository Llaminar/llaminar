/**
 * @file DeepSeekV41DenseTPAdmission.cpp
 * @brief Parts of the dense DeepSeek-V4.1 weights for the cards of one rank.
 */
#include "DeepSeekV41DenseTPAdmission.h"

#include "ModelMemoryProfile.h"
#include "PlanningModelMetadata.h"
#include "TensorParallelSourceDeclaration.h"
#include "WeightShardGeometry.h"
#include "loaders/WeightIdentity.h"
#include "models/deepseek41/DeepSeekV41TensorParallel.h"
#include "utils/DebugEnv.h"

#include <stdexcept>
#include <vector>

namespace llaminar2
{
TensorParallelConfig admitDeepSeekV41DenseCards(const MoERoutedExpertPlacementPlan &plan, const PlanningModelMetadata &model, const MTPRuntimeConfig &mtp)
{
    const auto &profile = model.memoryProfile();
    const auto &geometry = profile.deepseek_v41.value();
    const auto &cards = deepSeekV41DenseCards(plan);
    if (!debugEnv().execution.gpu_graphs || !debugEnv().execution.prefill_graph_buckets)
        throw std::invalid_argument("DeepSeek V4.1: two cards need captured graphs and prefill buckets");
    std::vector<DeviceId> devices;
    for (const auto &card : cards.participants) devices.push_back(card.toLocalDeviceId());
    const auto degree = static_cast<int>(devices.size());
    const auto partition = DeepSeekV4TensorParallelGeometry::partition(groupedAttentionDimensions(geometry), degree);
    const auto assignment = bindOriginalSharedExpertTP(profile, mtp, partition.bindParticipants(devices, static_cast<int>(geometry.expert_width), static_cast<int>(geometry.vocab)));
    // A cut inside an encoded block is a property of the file; say so here and not when the weights load.
    const auto schema = SchemaFactoryRegistry::getWeightShardingConfig(profile.architecture);
    for (const auto &part : assignment.assignments())
    {
        (void)deepSeekV41DenseShare(geometry, part, degree);
        const WeightShardGeometryResolver resolver(profile, part.device, part.local_rank, degree, part);
        for (const auto &tensor : profile.tensors)
        {
            if (!isDeepSeekV4AttentionShardDimension(schema.getDimensionType(tensor.name))) continue;
            try { (void)resolver.resolve(tensor); }
            catch (const std::invalid_argument &error)
            {
                throw std::invalid_argument("DeepSeek V4.1: " + std::to_string(degree) + " cards cannot share " + tensor.name + " (" + tensor.quant_type + "): " + error.what());
            }
        }
    }
    return assignment;
}

std::size_t deepSeekV41HostWeightCopyBytes(const ModelMemoryProfile &profile, DeviceId card, int shard, int shards, const std::optional<DeviceShardingAssignment> &part)
{
    const auto schema = SchemaFactoryRegistry::getWeightShardingConfig(profile.architecture);
    const WeightShardGeometryResolver resolver(profile, card, shard, shards, part);
    std::size_t bytes = 0;
    for (const auto &tensor : profile.tensors)
    {
        const auto role = inferWeightRole(tensor.name);
        if (isRoutedExpertRole(role) || role == WeightRole::ImmutableRowTable) continue;
        if (tensorTypeFromName(tensor.quant_type) == TensorType::FP32)
        {
            const bool cloned = shards > 1 && (isImmutableFP32WeightRole(role) || schema.isNonGemmWeight(tensor.name));
            bytes += tensor.native_bytes * ((shard == 0 ? 1 : 0) + (cloned ? 1 : 0));
        }
        // The loader reads a cut of the attention straight from the file into the staging of the upload.
        else if (isDeepSeekV4AttentionShardDimension(schema.getDimensionType(tensor.name))) continue;
        else if (const auto mine = resolver.resolve(tensor).matrix(); mine && mine->columns < tensor.K)
            bytes += tensor.native_bytes / tensor.K * mine->columns;
    }
    return bytes;
}
} // namespace llaminar2
