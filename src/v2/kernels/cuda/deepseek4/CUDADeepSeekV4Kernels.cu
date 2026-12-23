/**
 * @file CUDADeepSeekV4Kernels.cu
 * @brief Native CUDA compilation boundary for the shared DeepSeek-V4 primitive kernels.
 *
 * The shared implementation lives in kernels/deepseek4/GPUDeepSeekV4Kernels.cuh
 * so a future HIP translation unit compiles the same arithmetic.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Kernels.cuh"
#include "utils/Assertions.h"
#include "CUDADeepSeekV4CountedHC.inc"
#include "CUDADeepSeekV4DecodeOutput.inc"
#include "CUDADeepSeekV4DecodeIngress.inc"
#include "CUDADeepSeekV4PrefillIngress.inc"
#include "CUDADeepSeekV4NativeAttention.inc"
#include "CUDADeepSeekV4PreAttentionRows.inc"
#include "CUDADeepSeekV4PrefillPostAttentionProgram.inc"
#include "CUDADeepSeekV4VerifierPreSum.inc"
#include "CUDADeepSeekV4DraftPostAttention.inc"
#include "CUDADeepSeekV4PrefillGridControl.inc"
#include "CUDADeepSeekV4PackedDecodePostAttention.inc"
#include "CUDADeepSeekV4PostAttentionRows.inc"
#include "CUDADeepSeekV4DSparkCommittedSuffix.inc"
#include "CUDADeepSeekV4NextNContext.inc"
