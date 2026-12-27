/** @file DeepSeekV4InlineBankSumReplay.cu
 * @brief The production tile body and the production fold in two small kernels.
 */
#include "DeepSeekV4InlineBankSumReplay.h"
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "kernels/cuda/ops/CUDAInlineBankSum.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4CountedPreAttention.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4RawRingPack.cuh"
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include <cooperative_groups.h>
#include <cute/tensor.hpp>
#include <cute/atom/mma_traits_sm90_gmma.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

namespace llaminar2::deepseek4::cuda::split_output
{
namespace
{
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillOutputSplitDevice.cuh"

__global__ __launch_bounds__(Threads, 2) void bankProducer(const __grid_constant__ Arguments a, const __grid_constant__ Descriptors maps, const int *live)
{
    extern __shared__ __align__(1024) unsigned char storage[];
    __shared__ std::uint64_t ready[Slots];
    auto grid = cooperative_groups::this_grid();
    if (a.sum.active())
    {
        if (!threadIdx.x) ::llaminar2::cuda::inline_bank_sum::awaitRetired(a.sum.peer);
        __syncthreads();
    }
    projectLive<true>(a.full, maps.full, reinterpret_cast<Element *>(storage), ready, static_cast<unsigned>(*live),
        reinterpret_cast<std::uint16_t *>(a.full.output), &a.sum);
    if (!a.sum.active()) return;
    __threadfence_system();
    grid.sync();
    if (!blockIdx.x && !threadIdx.x) ::llaminar2::cuda::inline_bank_sum::publish(a.sum.peer);
}

__global__ void bankDelay(unsigned microseconds)
{
    const auto time = [] { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; };
    for (const auto start = time(); time() - start < microseconds * 1000ull;) __nanosleep(1000u);
}

__global__ void bankConsumer(std::uint16_t *own, const __grid_constant__ PeerPushBankBinding sum, unsigned columns, const int *live)
{
    namespace bank = ::llaminar2::cuda::inline_bank_sum;
    if (!threadIdx.x) bank::await(sum.peer);
    __syncthreads();
    bank::fold(own, sum.receive, std::size_t(*live) * columns);
    cooperative_groups::this_grid().sync();
    if (!blockIdx.x && !threadIdx.x) bank::retire(sum.peer);
}
}
}

namespace llaminar2::test
{
namespace split = deepseek4::cuda::split_output;
cudaError_t runInlineBankProducer(const split::Arguments &a, const split::Descriptors &maps, const int *live, cudaStream_t stream)
{
    if (!stream) return cudaErrorInvalidResourceHandle;
    if (const auto status = cudaFuncSetAttribute(split::bankProducer, cudaFuncAttributeMaxDynamicSharedMemorySize, int(split::kDynamicShared))) return status;
    void *args[] = {const_cast<split::Arguments *>(&a), const_cast<split::Descriptors *>(&maps), &live};
    return cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(split::bankProducer), dim3(5), dim3(256), args, split::kDynamicShared, stream);
}
cudaError_t runInlineBankDelay(unsigned microseconds, cudaStream_t stream)
{
    if (!stream) return cudaErrorInvalidResourceHandle;
    void *args[] = {&microseconds};
    return cudaLaunchKernel(reinterpret_cast<const void *>(split::bankDelay), dim3(1), dim3(1), args, 0, stream);
}
cudaError_t runInlineBankConsumer(std::uint16_t *own, const PeerPushBankBinding &sum, unsigned columns, const int *live, cudaStream_t stream)
{
    if (!stream) return cudaErrorInvalidResourceHandle;
    void *args[] = {&own, const_cast<PeerPushBankBinding *>(&sum), &columns, &live};
    return cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(split::bankConsumer), dim3(3), dim3(384), args, 0, stream);
}
}
#endif
