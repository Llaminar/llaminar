/**
 * @file CUDADeepSeekV4PrefillIngress.cu
 * @brief Counted, draft and verifier prefill ingress translation unit.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Primitives.cuh"
#include "utils/Assertions.h"
#include "CUDADeepSeekV4PrefillIngress.inc"
