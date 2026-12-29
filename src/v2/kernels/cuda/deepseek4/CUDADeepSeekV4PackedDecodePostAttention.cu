/**
 * @file CUDADeepSeekV4PackedDecodePostAttention.cu
 * @brief Decode post-attention and multi-row post-attention host binder translation unit.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Primitives.cuh"
#include "CUDADeepSeekV4DecodeOutputCommon.cuh"
#include "CUDADeepSeekV4PostAttentionBindHelpers.cuh"
#include "CUDADeepSeekV4PrefillPostAttentionPrefix.cuh"
#include "CUDADeepSeekV4PackedDecodePostAttention.inc"
#include "CUDADeepSeekV4PostAttentionRows.inc"
