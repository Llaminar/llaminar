/**
 * @file CUDADeepSeekV4DraftPostAttention.cu
 * @brief Static DSpark draft post-attention translation unit.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Primitives.cuh"
#include "CUDADeepSeekV4PrefillPostBindHelpers.cuh"
#include "kernels/cuda/ops/CUDAInlineRankSum.cuh"
#include "CUDADeepSeekV4DraftPostAttention.inc"
