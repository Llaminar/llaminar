/** @file DeepSeekV4DecodePreSum.h
 * @brief Participant-local decode program selection, independent of expert placement.
 *
 * A fixed Hopper strip requires a complete group-aligned shard. Neither the
 * number of other participants nor the location of their experts determines
 * its arithmetic. The CSA score suffix must fit the admitted context; the
 * selector cannot borrow storage from a different physical graph family.
 */
#pragma once
#include "DeepSeekV4BufferLayout.h"
#include "DeepSeekV4TensorParallelGeometry.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4SpreadGeometry.h"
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
            m.q_rank != 1024 || m.o_rank != 1024 || local.head_count != 32 || local.group_count != 4 ||
            m.head_dim != 512 || m.rope_dim != 64 || m.window != 128 || context <= 0 ||
            (ratio != 0 && ratio != 4 && ratio != 128))
            return DecodeAttentionLayout::Independent;
        if (ratio == 4 && (m.index_heads != 64 || m.index_head_dim != 128 || m.index_topk != 512 ||
            !state.indexer.valid() || state.indexer.headDim != 128 || state.csaPoolRows < context / 4 ||
            !cuda::SparseSpreadGeometry{context, 128, 4, 512, 512, state.indexerScoreRows, state.csaPoolRows}.fits()))
            return DecodeAttentionLayout::Independent;
        return DecodeAttentionLayout::HopperPreSum;
    }
}
