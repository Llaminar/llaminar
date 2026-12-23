/** @file CUDADeepSeekV4DecodeSharedFP8Hopper.cu
 * @brief SM90a owner of the device-local shared FP8 and routed decode program.
 */
#define DSV4_CUDA 1
#define LLAMINAR_DSV4_SHARED_FP8_DECODE_TU
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

namespace llaminar2::deepseek4::cuda_detail {
#include "kernels/deepseek4/DeepSeekV4GroupedProjectionTileDevice.inc"
void require(bool condition, const char *message);
}
#include "CUDADeepSeekV4DecodeOutput.inc"
#include "CUDADeepSeekV4PrefillPostAttentionPrefix.cuh"
#include "CUDADeepSeekV4PackedDecodePostAttention.inc"
#include "CUDADeepSeekV4PostAttentionRows.inc"
