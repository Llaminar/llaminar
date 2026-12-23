/** @file DeepSeekV4DecodeLayout.h
 * @brief Fixed-row tensor-parallel programs ending at the original Wo sum.
 * Both own ingress, sparse selection/attention, raw retirement and both Wo
 * projections. The graph selects the arithmetic before binding any kernels.
 */
#pragma once

namespace llaminar2::deepseek4
{
    enum class DecodeAttentionLayout
    {
        GeneralPreSum, ///< Every admitted shape and weight encoding.
        HopperPreSum,  ///< SM90 with BF16 projections: phases that a barrier of the whole grid separates.
        HopperFlow     ///< The same arithmetic as a dataflow, where one participant owns four output groups and the grid has a block for every job.
    };
}
