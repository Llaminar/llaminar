/** @file DeepSeekV4StandaloneFusedWoReplay.cu
 * @brief Test-only launch of the sparse reader with its fused Wo: the reference phase of the pre-sum grid that contains it.
 */
#include "DeepSeekV4StandaloneFusedWoReplay.h"
#include "kernels/cuda/ops/CUDAInlineBankSum.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4CountedPreAttention.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillOutputSplit.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4RawRingPack.cuh"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/deepseek4/DeepSeekV4DSparkKernels.h"
#include "kernels/deepseek4/DeepSeekV4PrefillDecodedKV.h"
#include "execution/local_execution/graph/GraphCaptureGuard.h"

#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>
#include <limits>
#include <stdexcept>
#include <string>

#define DSV4_BACKEND_NAMESPACE cuda_detail
#define DSV4_SHFL_XOR(v, s) __shfl_xor_sync(0xffffffffu, v, s)
namespace llaminar2::deepseek4::cuda_detail
{
#include "kernels/deepseek4/DeepSeekV4SparseAttentionDevice.inc"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4TransposedSparse.inc"
}
#undef DSV4_SHFL_XOR
#undef DSV4_BACKEND_NAMESPACE
#include "kernels/cuda/deepseek4/CUDADeepSeekV4FusedWoDevice.cuh"

namespace llaminar2::deepseek4::cuda::split_output
{
namespace
{
template<FusedWoMember Member>
__global__ __launch_bounds__(Threads,2) void fusedWoKernel(
    const __grid_constant__ FusedWoArguments a, const __grid_constant__ Descriptors maps)
{
    extern __shared__ __align__(16) unsigned char storage[];
    fusedWoPhase<Member>(a, maps, storage);
}
} // namespace

const void *standaloneFusedWoEntry(FusedWoMember member)
{
    if (isGraphCaptureActive()) throw std::logic_error("standalone fused Wo requires cold native admission");
    const auto *entry = [member]() -> const void * {
        switch (member)
        {
        case FusedWoMember::Window: return reinterpret_cast<const void *>(fusedWoKernel<FusedWoMember::Window>);
        case FusedWoMember::Decoded: return reinterpret_cast<const void *>(fusedWoKernel<FusedWoMember::Decoded>);
        case FusedWoMember::Transposed: return reinterpret_cast<const void *>(fusedWoKernel<FusedWoMember::Transposed>);
        }
        throw std::invalid_argument("DeepSeek-V4 fused Wo has no such sparse reader");
    }();
    cudaFuncAttributes attrs{};
    auto status=cudaFuncGetAttributes(&attrs,entry);
    if (status==cudaSuccess && attrs.maxDynamicSharedSizeBytes<int(kFusedWoDynamicShared))
        status=cudaFuncSetAttribute(entry,cudaFuncAttributeMaxDynamicSharedMemorySize,kFusedWoDynamicShared);
    int activeBlocks = 0;
    if (status == cudaSuccess)
        status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&activeBlocks, entry, Threads, kFusedWoDynamicShared);
    if (status != cudaSuccess || attrs.localSizeBytes != 0 || attrs.numRegs > 128 || activeBlocks != 2)
        throw std::invalid_argument("DeepSeek-V4 fused Wo requires a spill-free two-CTA Hopper image");
    return entry;
}
} // namespace llaminar2::deepseek4::cuda::split_output
