/**
 * @file CUDADeepSeekV4PrefillGridControl.cu
 * @brief Dense TP prefill grid-control selector translation unit.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Primitives.cuh"
#include "CUDADeepSeekV4PrefillIngressImage.h"
#include "CUDADeepSeekV4NativeAttentionImage.h"
#include "CUDADeepSeekV4PrefillPostAttentionProgram.cuh"
#include "CUDADeepSeekV4PrefillGridControl.inc"
