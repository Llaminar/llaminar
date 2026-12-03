/**
 * @file DeepSeekV4TensorParallelGeometry.cpp
 * @brief Group-aligned equal split of the DeepSeek-V4 attention block and its participant arena BOM.
 *
 * Groups are assigned in participant order with the remainder on the earliest
 * participants; heads follow their groups. Tensor intervals are derived from
 * the shard and the model geometry only, so every consumer (weight slicing,
 * graph widths, arena formulas) reads one partition.
 */
#include "DeepSeekV4TensorParallelGeometry.h"

#include <stdexcept>
#include <string>

namespace llaminar2
{
int DeepSeekV4TensorParallelGeometry::maximumParticipants(const DeepSeekV4MemoryGeometry &model)
{
    return static_cast<int>(model.o_groups);
}

DeepSeekV4TensorParallelGeometry DeepSeekV4TensorParallelGeometry::partition(const DeepSeekV4MemoryGeometry &model,
                                                                             int participants)
{
    if (!model.heads || !model.o_groups || model.heads % model.o_groups != 0 || !model.head_dim || !model.o_rank)
        throw std::invalid_argument("DeepSeek-V4 TP partition requires query heads divisible into wo_a groups");
    const int groups = static_cast<int>(model.o_groups);
    if (participants < 1 || participants > groups)
        throw std::invalid_argument("DeepSeek-V4 TP partition admits 1 to " + std::to_string(groups) +
                                    " participants (one or more complete wo_a groups each), not " +
                                    std::to_string(participants));
    const int heads_per_group = static_cast<int>(model.heads / model.o_groups);
    std::vector<DeepSeekV4AttentionShard> shards;
    shards.reserve(static_cast<std::size_t>(participants));
    int next = 0;
    for (int participant = 0; participant < participants; ++participant)
    {
        // Equal split; the earliest participants take the remainder groups.
        const int count = groups / participants + (participant < groups % participants ? 1 : 0);
        shards.push_back({participant, next, count, next * heads_per_group, count * heads_per_group});
        next += count;
    }
    return DeepSeekV4TensorParallelGeometry(model, std::move(shards));
}

const DeepSeekV4AttentionShard &DeepSeekV4TensorParallelGeometry::shard(int participant) const
{
    if (participant < 0 || participant >= participants())
        throw std::out_of_range("DeepSeek-V4 TP participant " + std::to_string(participant) + " is not in the partition");
    return shards_[static_cast<std::size_t>(participant)];
}

DeepSeekV4Interval DeepSeekV4TensorParallelGeometry::queryProjectionRows(int participant) const
{
    const auto &s = shard(participant);
    return {static_cast<std::size_t>(s.head_start) * model_.head_dim,
            static_cast<std::size_t>(s.head_count) * model_.head_dim};
}

DeepSeekV4Interval DeepSeekV4TensorParallelGeometry::sinkElements(int participant) const
{
    const auto &s = shard(participant);
    return {static_cast<std::size_t>(s.head_start), static_cast<std::size_t>(s.head_count)};
}

DeepSeekV4Interval DeepSeekV4TensorParallelGeometry::groupedOutputRows(int participant) const
{
    const auto &s = shard(participant);
    return {static_cast<std::size_t>(s.group_start) * model_.o_rank,
            static_cast<std::size_t>(s.group_count) * model_.o_rank};
}

DeepSeekV4Interval DeepSeekV4TensorParallelGeometry::outputProjectionColumns(int participant) const
{
    // wo_b consumes exactly the wo_a outputs this participant produced.
    return groupedOutputRows(participant);
}

std::size_t DeepSeekV4TensorParallelGeometry::participantArenaExtensionBytes(int participant, int rows,
                                                                             int contextTokens) const
{
    const auto &s = shard(participant);
    return deepSeekV4ParticipantArenaExtensionBytes(model_, static_cast<std::uint32_t>(s.head_count),
                                                    static_cast<std::uint32_t>(s.group_count), rows, contextTokens);
}
} // namespace llaminar2
