/** @file CUDADeepSeekV4PrefillK64.cu
 * @brief Separate SM90a code object; original Wo and sparse entry codegen is not shared.
 */
#include "CUDADeepSeekV4PrefillK64.h"
#include "CUDADeepSeekV4FusedWo.h"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "kernels/deepseek4/DeepSeekV4PrefillDecodedKV.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cutlass/arch/arch.h>
#include <cutlass/arch/barrier.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <stdexcept>

// Instantiate the original raw leaf only in the distinct K64 namespace.
// This include is confined to the leaf; CUDA and its prerequisites are
// already included. The original owner retains its whole-CTA barriers.
#define cuda_detail k64_detail
#define __syncthreads() asm volatile("bar.sync 15, 256;" ::: "memory")
#include "CUDADeepSeekV4RawRingPack.cuh"
#undef __syncthreads
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#undef cuda_detail

#define DSV4_BACKEND_NAMESPACE k64_detail
#define DSV4_SHFL_XOR(v,s) __shfl_xor_sync(0xffffffffu,v,s)
namespace llaminar2::deepseek4::k64_detail
{
#include "kernels/deepseek4/DeepSeekV4SparseAttentionDevice.inc"
}
#undef DSV4_SHFL_XOR
#undef DSV4_BACKEND_NAMESPACE

#include "CUDADeepSeekV4PrefillK64Fused.inc"
