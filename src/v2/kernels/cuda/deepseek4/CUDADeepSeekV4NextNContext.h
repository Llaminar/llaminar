/**
 * @file CUDADeepSeekV4NextNContext.h
 * @brief Hyper-connection read of a counted NextN append.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4Kernels.h"

namespace llaminar2::deepseek4
{
/**
 * @brief Record the mixer projection and normalized pre-attention read of the live appended rows.
 * @param mixer One-group projection of the flattened residual streams; its extent carries the device count.
 * @param read Matching read of the same rows with the same count.
 * @param exactStream Non-null capture stream after the row and residual producers.
 * @details Both grids are sized by the device from the count. An empty append launches neither.
 */
void recordCUDADeepSeekV4NextNContextRead(const GroupedProjectionArgs &mixer, const HCReadArgs &read, void *exactStream);
} // namespace llaminar2::deepseek4
