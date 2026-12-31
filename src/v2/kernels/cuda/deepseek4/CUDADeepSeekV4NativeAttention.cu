/**
 * @file CUDADeepSeekV4NativeAttention.cu
 * @brief Counted/decode native attention, pre-sum and single-row pre-attention dataflow TU.
 */
#define DSV4_CUDA 1
#include "../../deepseek4/GPUDeepSeekV4Primitives.cuh"
#include "CUDADeepSeekV4NativeAttentionImage.h"
#include "CUDADeepSeekV4PrefillOutputSplit.h"
#include "backends/cuda/CUDAHardwareMetadata.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"
#include "CUDADeepSeekV4NativeAttention.inc"
