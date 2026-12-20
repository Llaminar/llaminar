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
#include "DeepSeekV4BufferLayout.h"
#include "DeepSeekV4TensorParallelGeometry.h"
#include "kernels/deepseek4/DeepSeekV4PrefillIngressPlan.h"

namespace llaminar2::deepseek4
{
    enum class DecodeAttentionLayout { Independent, HopperPreSum };

    /** @brief Resolve only the declared shape. The retained owner must separately
     * validate the exact graph edges, physical views, and loaded entry before capture.
     */
    [[nodiscard]] constexpr DecodeAttentionLayout decodeAttentionLayout(const DeepSeekV4MemoryGeometry &m,
        const DeepSeekV4AttentionShard &local, int ratio, int context, const DeepSeekV4StateLayout &state,
        int major, int minor, HopperIngressKernel ingress, TensorType woA, TensorType woB) noexcept
    {
        if (major != 9 || minor != 0 || ingress != HopperIngressKernel::HotBF16 ||
            woA != TensorType::BF16 || woB != TensorType::BF16 || m.hidden != 4096 || m.hc != 4 ||
            m.q_rank != 1024 || m.o_rank != 1024 || !m.o_groups || std::uint64_t{m.o_groups} * 8 != m.heads ||
            local.group_start < 0 || local.group_count <= 0 ||
            std::int64_t{local.group_start} + local.group_count > m.o_groups ||
            local.head_start != std::int64_t{local.group_start} * 8 ||
            local.head_count != std::int64_t{local.group_count} * 8 ||
            m.head_dim != 512 || m.rope_dim != 64 || m.window != 128 || context <= 0 ||
            (ratio != 0 && ratio != 4 && ratio != 128))
            return DecodeAttentionLayout::Independent;
        if (ratio == 4 && (m.index_heads != 64 || m.index_head_dim != 128 || m.index_topk != 512 ||
            !state.indexer.valid() || state.indexer.headDim != 128 || state.csaPoolRows < 1 + (context - 1) / 4 ||
            state.indexerScoreRows < 1))
            return DecodeAttentionLayout::Independent;
        return DecodeAttentionLayout::HopperPreSum;
    }
}
