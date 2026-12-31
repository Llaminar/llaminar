/**
 * @file CUDADeepSeekV4PrefillPostAttentionProgram.cu
 * @brief Counted prefill post-attention and partial projection translation unit.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Primitives.cuh"
#include "utils/Assertions.h"
#include "CUDADeepSeekV4PrefillPostBindHelpers.cuh"
#include "CUDADeepSeekV4PrefillPostAttentionProgram.inc"
