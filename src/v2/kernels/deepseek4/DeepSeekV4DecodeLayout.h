/** @file DeepSeekV4DecodeLayout.h
 * @brief Fixed-row tensor-parallel programs ending at the original Wo sum.
 * Both own ingress, sparse selection/attention, raw retirement and both Wo
 * projections. The graph selects the arithmetic before binding any kernels.
 */
#pragma once

namespace llaminar2::deepseek4
{
    enum class DecodeAttentionLayout { GeneralPreSum, HopperPreSum };
}
