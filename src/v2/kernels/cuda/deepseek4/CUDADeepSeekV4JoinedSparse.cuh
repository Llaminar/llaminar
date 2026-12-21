/** @file CUDADeepSeekV4JoinedSparse.cuh
 * @brief Identical sparse, shortlist and Wo phases for both Hopper linkage domains.
 * Include after the ingress device primitives. The original-weight member is
 * device-linked against the native leaves; the BF16 member remains non-RDC.
 */
#pragma once
#include "CUDADeepSeekV4CountedPreAttention.h"
#include "CUDADeepSeekV4PrefillOutputSplit.h"
#include "CUDADeepSeekV4RawRingPack.cuh"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "kernels/deepseek4/DeepSeekV4PrefillDecodedKV.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"

#define DSV4_BACKEND_NAMESPACE cuda_detail
#define DSV4_SHFL_XOR(v, s) __shfl_xor_sync(0xffffffffu, v, s)
namespace llaminar2::deepseek4::cuda_detail
{
#include "kernels/deepseek4/DeepSeekV4IndexerIMMADevice.inc"
#include "kernels/deepseek4/DeepSeekV4SparseAttentionDevice.inc"
#include "CUDADeepSeekV4TransposedSparse.inc"
}
#undef DSV4_SHFL_XOR
#undef DSV4_BACKEND_NAMESPACE
#include "CUDADeepSeekV4FusedWoDevice.cuh"
#include "CUDADeepSeekV4JoinedIndexer.cuh"
