/** @file CUDADeepSeekV4PrefillSharedFP8Hopper.cu
 * @brief Private SM90a counted-post entry for the shared FP8 diagnostic.
 */
// The imported post headers use designated defaults for optional operands.
// This host-only diagnostic setting does not affect the PTXAS spill gate.
#if defined(__GNUC__) && !defined(__CUDA_ARCH__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/deepseek4/DeepSeekV4Math.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

namespace llaminar2::deepseek4::cuda_detail {
#include "kernels/deepseek4/DeepSeekV4GroupedProjectionTileDevice.inc"
void require(bool condition, const char *message);
}
#include "CUDADeepSeekV4SharedFP8Wave.cuh"
#define LLAMINAR_DSV4_SHARED_FP8_DIAGNOSTIC_TU
#include "CUDADeepSeekV4PrefillPostAttentionProgram.cuh"
#undef LLAMINAR_DSV4_SHARED_FP8_DIAGNOSTIC_TU
#if defined(__GNUC__) && !defined(__CUDA_ARCH__)
#pragma GCC diagnostic pop
#endif

namespace llaminar2::deepseek4::cuda::post_attention {
/** @brief Resolve the exact counted-post entry at cold preparation. */
const void *sharedFP8HopperEntry(bool onlyQ8) noexcept
{
    using Domain = tiles::ResidentBK64TileDomain;
    return onlyQ8 ? reinterpret_cast<const void *>(nativePrefillFP8SharedPostAttentionKernel<Domain::Q8Only>)
                  : reinterpret_cast<const void *>(nativePrefillFP8SharedPostAttentionKernel<Domain::AllCodebooks>);
}
}
