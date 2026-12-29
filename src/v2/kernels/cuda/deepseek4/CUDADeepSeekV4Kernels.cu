/**
 * @file CUDADeepSeekV4Kernels.cu
 * @brief Native CUDA compilation boundary for DeepSeek-V4 primitives and lightweight glue stages.
 *
 * Heavy cooperative megakernels live in dedicated sibling .cu translation units so Ninja
 * compiles them in parallel and incremental kernel edits stay localized.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Kernels.cuh"
#include "utils/Assertions.h"
#include "CUDADeepSeekV4CountedHC.inc"
#include "CUDADeepSeekV4DecodeOutput.inc"
#include "CUDADeepSeekV4DSparkCommittedSuffix.inc"
#include "CUDADeepSeekV4NextNContext.inc"
