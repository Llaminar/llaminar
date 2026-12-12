/**
 * @file DeepSeekV4OutputSplitPlan.h
 * @brief Host contract for the Wo bank shared by planning and graph declaration.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4PrefillOutputWorkspace.h"
#include "tensors/TensorType.h"

namespace llaminar2::deepseek4
{
    /** @brief The counted TP member needs the split bank only when both
     * original projections consume the dedicated BF16 activation plane. */
    [[nodiscard]] constexpr bool usesOutputSplitBank(TensorType output_a, TensorType output_b,
        DeepSeekV4PrefillMember member)
    {
        return member == DeepSeekV4PrefillMember::CountedHopperSplitOutput &&
            output_a == TensorType::BF16 && output_b == TensorType::BF16;
    }
}
