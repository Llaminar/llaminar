/** @file CUDADeepSeekV4PostAttentionGroupedHopper.cu
 * @brief Non-RDC SM90a owner of the grouped unique-expert post-attention megakernels.
 *
 * Kept out of the -rdc=true CUDADeepSeekV4DecodeSharedFP8Hopper.cu TU so ptxas does not
 * serialize wgmma.mma_async due to unrelated extern device calls (C7509).
 */
#define DSV4_CUDA 1
#define LLAMINAR_DSV4_SHARED_FP8_DECODE_TU
#define LLAMINAR_DSV4_GROUPED_POST_TU
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

namespace llaminar2::deepseek4::cuda_detail {
#include "kernels/deepseek4/DeepSeekV4GroupedProjectionTileDevice.inc"
}
#include "CUDADeepSeekV4DecodeOutputCommon.cuh"
#include "CUDADeepSeekV4PrefillPostAttentionPrefix.cuh"
#include "CUDADeepSeekV4PackedDecodePostAttention.inc"
#include "CUDADeepSeekV4PostAttentionRows.inc"
