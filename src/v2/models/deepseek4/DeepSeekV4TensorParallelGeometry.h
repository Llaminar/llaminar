/**
 * @file DeepSeekV4TensorParallelGeometry.h
 * @brief Typed, group-aligned dense tensor-parallel partition of the DeepSeek-V4 attention block.
 *
 * This is the geometry layer of the planned DeepSeek-V4 dense TP (see the
 * bring-up plan, "Dense TP admission and design"). It is metadata-only and is
 * consumed by the native source loader and weight BOM. The single-dense-owner
 * contract still rejects multi-participant execution until the graph consumes
 * this partition and publishes its attention collective.
 *
 * Partition (N participants, H query heads, G grouped-output groups):
 *
 *  - The grouped low-rank output projection wo_a reads H/G consecutive heads
 *    per group (input [rows, G, H*hd/G]). Each participant therefore owns a
 *    contiguous run of complete groups and exactly their heads, so its local
 *    attention output is already wo_a's local group input. Groups are split
 *    equally; earlier participants take the remainder (8 groups over 3
 *    participants: 3, 3, 2 groups = 24, 24, 16 heads), matching
 *    TensorParallelConfig::equalSplit's convention.
 *  - Sharded operands, all original-tensor intervals:
 *      attn_q_b      output rows    [head_start*hd, head_count*hd)
 *      attn_sinks    elements       [head_start, head_count)
 *      attn_output_a output rows    [group_start*R, group_count*R)
 *      attn_output_b input columns  [group_start*R, group_count*R), then one
 *                    row-parallel TP sum of ATTN_PROJ (the existing
 *                    addWoAllreduce boundary).
 *  - Replicated per participant: q_a and its norm, the MQA latent (attn_kv,
 *    K == V), the raw window ring, compressor state and compressed pools
 *    (3,514 B/token at release geometry), the complete lightning indexer and
 *    its pool, hyper-connection mixers and the trunk. Every participant must
 *    read the full latent for its heads, and replicating the indexer keeps the
 *    selection identical to single-device: its 64-head score sum is one fixed
 *    FMA order, which a cross-participant head reduction would change.
 *
 * N is bounded by G. Beyond it a participant would own part of a group; by
 * linearity of wo_a and wo_b that is representable (column-sliced wo_a with
 * overlapping wo_b columns, still one TP sum) but it is not implemented here,
 * so partition() rejects it explicitly instead of inventing a cut.
 */
#pragma once

#include "DeepSeekV4BufferLayout.h"
#include "tensors/NativeWeightSource.h"

#include <cstddef>
#include <span>
#include <vector>

namespace llaminar2
{
class TensorParallelConfig;
struct DeviceShardingAssignment;

/** @return True only for the four exact schema axes owned by this geometry. */
[[nodiscard]] bool isDeepSeekV4AttentionShardDimension(WeightDimensionType dimension) noexcept;

/**
 * @brief Describe an original, eligible GGUF dense projection encoding.
 * @param type Original type, never the prepared runtime codebook.
 * @param shape Complete GGUF axis order, not a local slice.
 * @return Source shape and exact on-disk group geometry used by loading and the BOM.
 * @throws std::invalid_argument For unsupported (including runtime-only) formats.
 */
[[nodiscard]] NativeWeightSourceGeometry deepSeekV4AttentionNativeSource(TensorType type,
    std::vector<std::size_t> shape);

/** @brief Contiguous [start, start + count) interval of one original tensor axis. */
struct DeepSeekV4Interval
{
    std::size_t start = 0; ///< First index on the original axis.
    std::size_t count = 0; ///< Number of indices.

    /** @return One past the last index. */
    std::size_t end() const noexcept { return start + count; }
    /** @param other Interval to compare. @return Whether both bounds agree. */
    bool operator==(const DeepSeekV4Interval &other) const = default;
};

/** @brief One participant's share of the attention block; every other operand is replicated. */
struct DeepSeekV4AttentionShard
{
    int participant = 0;  ///< Index in the ordered TP membership.
    int group_start = 0;  ///< First owned wo_a group.
    int group_count = 0;  ///< Owned wo_a groups (at least one).
    int head_start = 0;   ///< First owned query head (group_start * H / G).
    int head_count = 0;   ///< Owned query heads (group_count * H / G).

    /** @param other Shard to compare. @return Whether every coordinate agrees. */
    bool operator==(const DeepSeekV4AttentionShard &other) const = default;
};

/** @brief Validated group-aligned partition of one model geometry over N participants. */
class DeepSeekV4TensorParallelGeometry
{
public:
    /**
     * @brief Partition the attention block over @p participants.
     * @param model Authenticated model geometry (H divisible by G).
     * @param participants Ordered TP membership size, 1 <= N <= G.
     * @return Group-aligned shards in participant order.
     * @throws std::invalid_argument For N outside [1, G] or inconsistent head/group geometry.
     */
    static DeepSeekV4TensorParallelGeometry partition(const DeepSeekV4MemoryGeometry &model, int participants);

    /**
     * @brief Bind the geometry to ordered physical endpoints in the engine's typed TP plan.
     * @param devices Ordered actual endpoints, with homogeneous storage backend.
     * @param dff Original FFN width; the common plan owns its partition.
     * @param vocabulary Original full vocabulary width.
     * @return Canonical assignments with exact whole-group Q and replicated MQA latent.
     * @note This grants only source ownership, not graph execution admission.
     */
    [[nodiscard]] TensorParallelConfig bindParticipants(const std::vector<DeviceId> &devices,
        int dff, int vocabulary) const;

    /**
     * @brief Resolve one native source rectangle from the retained participant and exact schema axis.
     * @param dimension One of the four DeepSeek-V4 attention source axes.
     * @param assignment Original participant assignment bound by the caller's typed plan.
     * @param source Complete original GGUF K/N extent (a sink vector is one K axis).
     * @return Native on-disk window, without conversion or padding.
     * @throws std::invalid_argument For foreign ownership, shape, codebook or block cuts.
     */
    [[nodiscard]] NativeWeightSourceWindow weightWindow(WeightDimensionType dimension,
        const DeviceShardingAssignment &assignment, const NativeWeightSourceGeometry &source) const;

    /** @return The largest admissible participant count (the number of wo_a groups). */
    static int maximumParticipants(const DeepSeekV4MemoryGeometry &model);

    /** @return Number of participants. */
    int participants() const noexcept { return static_cast<int>(shards_.size()); }
    /** @return Every shard in participant order. */
    std::span<const DeepSeekV4AttentionShard> shards() const noexcept { return shards_; }
    /** @return The shard of @p participant. @throws std::out_of_range for an unknown index. */
    const DeepSeekV4AttentionShard &shard(int participant) const;

    /**
     * @brief Authenticate a retained participant's local Q and replicated latent intervals.
     * @param assignment Original participant assignment from the caller's owning TP plan.
     * @return The matching whole-group attention coordinate.
     */
    [[nodiscard]] const DeepSeekV4AttentionShard &shardForAssignment(const DeviceShardingAssignment &assignment) const;

    /** @return attn_q_b output rows owned by @p participant. */
    DeepSeekV4Interval queryProjectionRows(int participant) const;
    /** @return attn_sinks elements owned by @p participant. */
    DeepSeekV4Interval sinkElements(int participant) const;
    /** @return attn_output_a output rows owned by @p participant. */
    DeepSeekV4Interval groupedOutputRows(int participant) const;
    /** @return attn_output_b input columns owned by @p participant (reduced by one TP sum). */
    DeepSeekV4Interval outputProjectionColumns(int participant) const;

    /**
     * @brief DeepSeek-V4 arena extension bytes of one participant.
     * @return deepSeekV4ArenaExtensionBytes() with the query/attention scratch
     *         sized to the participant's heads and the wo_a output to its
     *         groups; every bank, the indexer and the trunk are unchanged.
     * @param publication Sealed request-image publication of the roster: image
     *        bank and map roots exist only under RootedBroadcast (or a singleton
     *        vision checkpoint), never from checkpoint capability alone.
     */
    std::size_t participantArenaExtensionBytes(int participant, int rows, int contextTokens,
                                               PromptEmbeddingPeerPublication publication) const;

private:
    /** @brief Retain the checked original dimensions and completed ordered partition. */
    DeepSeekV4TensorParallelGeometry(DeepSeekV4MemoryGeometry model, std::vector<DeepSeekV4AttentionShard> shards)
        : model_(model), shards_(std::move(shards)) {}

    DeepSeekV4MemoryGeometry model_;
    std::vector<DeepSeekV4AttentionShard> shards_;
};
} // namespace llaminar2
