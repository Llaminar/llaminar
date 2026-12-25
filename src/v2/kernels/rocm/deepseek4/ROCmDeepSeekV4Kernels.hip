/**
 * @file ROCmDeepSeekV4Kernels.hip
 * @brief Native HIP compilation boundary for the shared DeepSeek-V4 primitive kernels.
 *
 * The shared implementation lives in kernels/deepseek4/GPUDeepSeekV4Kernels.cuh
 * and this translation unit compiles the same arithmetic plus the backend-owned
 * HIP programs of one resident layer: everything before attention, attention
 * itself, and everything after it.
 */
#define DSV4_HIP 1
#include "ROCmDeepSeekV4Primitives.cuh"
#include "ROCmDeepSeekV4ResidentIngress.inc"
#include "ROCmDeepSeekV4ResidentPost.inc"
#include "ROCmDeepSeekV4NativeAttention.inc"
