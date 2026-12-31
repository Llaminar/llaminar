/**
 * @file CUDADeepSeekV4VerifierPreSum.cu
 * @brief Verifier first-half persistent pre-sum translation unit.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Primitives.cuh"
#include "CUDADeepSeekV4PrefillIngressImage.h"
#include "CUDADeepSeekV4PrefillOutputTiles.cuh"
#include "kernels/common/NativeCooperativeKernel.cuh"
#include "CUDADeepSeekV4VerifierPreSum.inc"
