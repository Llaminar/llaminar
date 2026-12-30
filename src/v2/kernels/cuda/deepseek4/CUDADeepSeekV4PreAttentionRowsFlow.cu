/**
 * @file CUDADeepSeekV4PreAttentionRowsFlow.cu
 * @brief Dedicated SM90 multi-row pre-attention dataflow translation unit.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Primitives.cuh"
#include "CUDADeepSeekV4NativeAttentionImage.h"
#include "CUDADeepSeekV4PreSumDevice.cuh"
#include "CUDADeepSeekV4PreAttentionRowsFlow.inc"
