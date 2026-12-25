/** @file DeepSeekV4PrefillRowFinishReplay.h
 * @brief Operands of the prefill row finisher replay.
 */
#pragma once
#include "kernels/cuda/deepseek4/CUDADeepSeekV4DecodeIngress.h"
#include <cuda_runtime.h>

namespace llaminar2::test
{
struct PrefillRowFinishWork
{
    deepseek4::cuda::IngressCompactStateBinding attention, indexer;
    deepseek4::HeadNormRopeArgs bottleneck, raw;
    unsigned rows;
    bool aligned; ///< Whether the operands admit the warp-owned head form.
};

/** @param rows True for the production form with one warp per row, false for the block-wide oracle. */
cudaError_t runDeepSeekV4PrefillRowFinish(bool rows, const PrefillRowFinishWork &work, cudaStream_t stream);
}
