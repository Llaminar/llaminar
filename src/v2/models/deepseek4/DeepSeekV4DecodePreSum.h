/** @file DeepSeekV4DecodePreSum.h
 * @brief Participant-local decode program selection, independent of expert placement.
 *
 * A fixed Hopper strip requires a complete group-aligned shard. Neither the
 * number of other participants nor the location of their experts determines
 * its arithmetic. A single index score row is sufficient. The bounded QK wave
 * uses the unpublished attention and Wo-A destinations, never a score suffix.
 */
#pragma once
#include <cstdint>
#include <optional>
#include "kernels/deepseek4/DeepSeekV4DecodeLayout.h"
#include "DeepSeekV4BufferLayout.h"
#include "DeepSeekV4TensorParallelGeometry.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressPlan.h"

namespace llaminar2::deepseek4
{
    /** @brief Reject broken shards, then select one complete cooperative program.
     * The retained owner validates the actual views, edges, codebooks and loaded
     * entry. A failed specialized binding must never change this decision.
     */
    [[nodiscard]] constexpr std::optional<DecodeAttentionLayout> decodeAttentionLayout(const DeepSeekV4MemoryGeometry &m,
        const DeepSeekV4AttentionShard &local, int ratio, int context, const DeepSeekV4StateLayout &state,
        int major, int minor, HopperIngressKernel ingress, TensorType woA, TensorType woB) noexcept
    {
        if (!m.o_groups || !m.heads || m.heads % m.o_groups || local.group_start < 0 || local.group_count <= 0 ||
            std::int64_t{local.group_start} + local.group_count > m.o_groups || context <= 0 ||
            (ratio != 0 && ratio != 4 && ratio != 128)) return std::nullopt;
        const auto heads = std::int64_t{m.heads} / m.o_groups;
        if (local.head_start != local.group_start * heads || local.head_count != local.group_count * heads)
            return std::nullopt;
        if (ratio == 4 && (!state.indexer.valid() || state.indexer.headDim != m.index_head_dim ||
            state.csaPoolRows < 1 + (context - 1) / 4 || state.indexerScoreRows < 1)) return std::nullopt;
        if (major != 9 || minor != 0 || ingress != HopperIngressKernel::HotBF16 ||
            woA != TensorType::BF16 || woB != TensorType::BF16 || m.hidden != 4096 || m.hc != 4 ||
            m.q_rank != 1024 || m.o_rank != 1024 || heads != 8 || m.head_dim != 512 ||
            m.rope_dim != 64 || m.window != 128 ||
            (ratio == 4 && (m.index_heads != 64 || m.index_head_dim != 128 || m.index_topk != 512)))
            return DecodeAttentionLayout::GeneralPreSum;
        return DecodeAttentionLayout::HopperPreSum;
    }
}
