/**
 * @file ROCmDeepSeekV4Kernels.hip
 * @brief Native HIP compilation boundary for the shared DeepSeek-V4 primitive kernels.
 *
 * The shared implementation lives in kernels/deepseek4/GPUDeepSeekV4Kernels.cuh
 * and this translation unit compiles the same arithmetic plus the backend-owned
 * HIP megakernel programs (retained prefill/decode families, post-attention,
 * hosted ticket leaves, grouped and decode expert tiles).
 */
#define DSV4_HIP 1
#include "../../deepseek4/GPUDeepSeekV4Kernels.cuh"
#include "ROCmDeepSeekV4DecodeOutput.inc"
#include "ROCmDeepSeekV4DecodeIngress.inc"
#include "ROCmDeepSeekV4PrefillIngress.inc"
#include "ROCmDeepSeekV4NativeAttention.inc"
#include "ROCmDeepSeekV4PrefillPostAttentionProgram.inc"
#include "ROCmDeepSeekV4PackedDecodePostAttention.inc"
