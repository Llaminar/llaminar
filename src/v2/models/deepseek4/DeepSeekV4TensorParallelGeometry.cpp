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
#include "config/TensorParallelConfig.h"
#include "kernels/cpu/gemm/CPUNativeQuantisedWeightPacker.h"
#include "tensors/NativeTensorExtent.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace llaminar2
{
bool isDeepSeekV4AttentionShardDimension(WeightDimensionType dimension) noexcept
{
    using Dim = WeightDimensionType;
    return dimension == Dim::DeepSeekV4QueryRows || dimension == Dim::DeepSeekV4SinkElements ||
           dimension == Dim::DeepSeekV4GroupedRows || dimension == Dim::DeepSeekV4OutputColumns;
}

NativeWeightSourceGeometry deepSeekV4AttentionNativeSource(TensorType type, std::vector<std::size_t> shape)
{
    switch (type)
    {
    case TensorType::FP32: return {std::move(shape), type, 1, sizeof(float)};
    case TensorType::FP16:
    case TensorType::BF16: return {std::move(shape), type, 1, sizeof(std::uint16_t)};
    default: break;
    }
    const auto *format = native_quantised_formats::forQuantType(tensorTypeName(type));
    // Q8_1 is an execution format, not a supported GGUF weight descriptor.
    if (!format || type == TensorType::Q8_1)
        throw std::invalid_argument("DeepSeek-V4 attention source uses an unsupported original codebook");
    return {std::move(shape), type, nativeQuantisedSourceBlockElements(*format),
        cpu::native_quantised::native_block_bytes_for_format(format->codebook_id, format->is_superblock)};
}

int DeepSeekV4TensorParallelGeometry::maximumParticipants(const DeepSeekV4MemoryGeometry &model)
{
    return static_cast<int>(model.o_groups);
}

DeepSeekV4TensorParallelGeometry DeepSeekV4TensorParallelGeometry::partition(const DeepSeekV4MemoryGeometry &model,
                                                                             int participants)
{
    if (!model.heads || model.heads > std::numeric_limits<int>::max() || !model.o_groups ||
        model.heads % model.o_groups != 0 || !model.head_dim || !model.o_rank)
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

TensorParallelConfig DeepSeekV4TensorParallelGeometry::bindParticipants(const std::vector<DeviceId> &devices,
                                                                         int dff, int vocabulary) const
{
    if (devices.size() != shards_.size())
        throw std::invalid_argument("DeepSeek-V4 TP ordered endpoints do not match partition membership");
    for (auto it = devices.begin(); it != devices.end(); ++it)
        if (!it->is_valid() || it->type != devices.front().type || (!it->is_cpu() && !it->is_cuda()) ||
            (it->is_cuda() && std::find(devices.begin(), it, *it) != it))
            throw std::invalid_argument("DeepSeek-V4 TP requires homogeneous CPU or distinct CUDA endpoints");
    // CPU NUMA coordinates may project to one storage DeviceId. The original
    // ordered logical rank, not the allocator key, distinguishes these owners.
    // Only the generic plan distributes the unrelated FFN and vocabulary
    // axes. Replace Q with the model's whole-group ownership before publication.
    auto assignments = TensorParallelConfig::proportionalSplit(devices, std::vector<float>(devices.size(), 1.f),
        static_cast<int>(model_.heads), 1, dff, vocabulary).assignments();
    for (const auto &part : shards_)
    {
        auto &assignment = assignments[part.participant];
        assignment.head_start = part.head_start;
        assignment.head_count = part.head_count;
    }
    return TensorParallelConfig(std::move(assignments), KVHeadCoverageDeclaration{static_cast<int>(model_.heads), 1});
}

const DeepSeekV4AttentionShard &DeepSeekV4TensorParallelGeometry::shardForAssignment(
    const DeviceShardingAssignment &assignment) const
{
    const auto &part = shard(assignment.local_rank);
    if (!assignment.isValid() || assignment.head_start != part.head_start || assignment.head_count != part.head_count ||
        assignment.kv_head_start != 0 || assignment.kv_head_count != 1)
        throw std::invalid_argument("DeepSeek-V4 TP participant differs from its whole-group Q and replicated latent assignment");
    return part;
}

NativeWeightSourceWindow DeepSeekV4TensorParallelGeometry::weightWindow(WeightDimensionType dimension,
    const DeviceShardingAssignment &assignment, const NativeWeightSourceGeometry &source) const
{
    using Dim = WeightDimensionType;
    const auto &part = shardForAssignment(assignment);

    const std::size_t grouped = std::size_t(model_.o_groups) * model_.o_rank;
    const std::size_t query = std::size_t(model_.heads) * model_.head_dim;
    auto window = NativeWeightSourceWindow{};
    std::vector<std::size_t> expected;
    switch (dimension)
    {
    case Dim::DeepSeekV4QueryRows:
    {
        expected = {model_.q_rank, query};
        const auto rows = queryProjectionRows(part.participant);
        window = {.first_row = rows.start, .rows = rows.count, .columns = model_.q_rank};
        break;
    }
    case Dim::DeepSeekV4SinkElements:
    {
        expected = {model_.heads};
        if (source.original_type != TensorType::FP32)
            throw std::invalid_argument("DeepSeek-V4 TP sinks require original FP32 values");
        const auto elements = sinkElements(part.participant);
        window = {.rows = 1, .first_column = elements.start, .columns = elements.count};
        break;
    }
    case Dim::DeepSeekV4GroupedRows:
    {
        const auto k = query / model_.o_groups;
        expected = {k, grouped};
        if (source.original_type != TensorType::FP32 && source.original_type != TensorType::BF16 &&
            source.original_type != TensorType::Q8_0)
            throw std::invalid_argument("DeepSeek-V4 TP wo_a requires the original FP32/BF16/Q8_0 grouped codebook");
        const auto rows = groupedOutputRows(part.participant);
        window = {.first_row = rows.start, .rows = rows.count, .columns = k};
        break;
    }
    case Dim::DeepSeekV4OutputColumns:
    {
        expected = {grouped, model_.hidden};
        const auto columns = outputProjectionColumns(part.participant);
        window = {.rows = model_.hidden, .first_column = columns.start, .columns = columns.count};
        break;
    }
    default:
        throw std::invalid_argument("DeepSeek-V4 TP requires an exact attention source axis");
    }
    if (source != deepSeekV4AttentionNativeSource(source.original_type, std::move(expected)) ||
        source.original_shape.front() % source.native_group_elements ||
        window.first_column % source.native_group_elements || window.columns % source.native_group_elements)
        throw std::invalid_argument("DeepSeek-V4 TP weight disagrees with original axes or splits encoded blocks");
    window.native_row_bytes = nativeMatrixExtent(1, window.columns, source.native_group_elements, source.native_group_bytes);
    (void)window.nativeBytes();
    return window;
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
        static_cast<std::uint32_t>(s.group_count), rows, contextTokens,
        deepSeekV4PromptImageLayout(model_.image_bank_rows != 0, participants()));
}
} // namespace llaminar2
