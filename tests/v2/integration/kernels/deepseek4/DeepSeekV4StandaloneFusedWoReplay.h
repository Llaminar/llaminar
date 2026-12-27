/** @file DeepSeekV4StandaloneFusedWoReplay.h
 * @brief Kernel entry of the sparse reader with its fused Wo as a launch of its own.
 */
#pragma once
#include "kernels/cuda/deepseek4/CUDADeepSeekV4FusedWo.h"

namespace llaminar2::deepseek4::cuda::split_output
{
    /** @return The exact handle with its shared bank opted in; launch it with kFusedWoDynamicShared and two CTAs per SM. */
    [[nodiscard]] const void *standaloneFusedWoEntry(FusedWoMember member);
}
