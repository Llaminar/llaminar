/** @file DeepSeekV4PrefillRowFinishReplay.cu
 * @brief Test-only launch of the warp-owned row finishers of the counted prefill next to the block-wide forms.
 */
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressDevice.cuh"
#include "DeepSeekV4PrefillRowFinishReplay.h"

namespace llaminar2::test
{
namespace
{
    namespace ingress = deepseek4::cuda::ingress;

    template<bool Rows>
    __global__ __launch_bounds__(256, 2) void finishers(const __grid_constant__ PrefillRowFinishWork w)
    {
        extern __shared__ __align__(1024) unsigned char storage[];
        const auto grid = cooperative_groups::this_grid();
        auto *const bank = reinterpret_cast<deepseek4::cuda_detail::CompressorIntervalScratch *>(storage);
        if constexpr (Rows)
        {
            ingress::commitPrefillCompactRows<512>(w.attention, w.rows, grid, storage);
            ingress::commitPrefillCompactRows<128>(w.indexer, w.rows, grid, storage);
        }
        else
        {
            ingress::commitPrefillCompactState<true>(w.attention, w.rows, grid, bank);
            ingress::commitPrefillCompactState<true>(w.indexer, w.rows, grid, bank);
        }
        grid.sync();
        const bool done = Rows && ingress::finishBottleneckAndRawRows(w.bottleneck, w.raw, w.rows);
        if (Rows && done != w.aligned) deepseek4::cuda_detail::invalidDeviceState(); // The optimized form must have run.
        auto &head = *reinterpret_cast<deepseek4::cuda_detail::HeadNormRopeTileScratch *>(storage);
        if (!done)
            for (auto task = blockIdx.x; task < 2u * w.rows; task += gridDim.x)
            {
                const bool raw = task >= w.rows;
                deepseek4::cuda_detail::executeHeadNormRopeTile(raw ? w.raw : w.bottleneck, static_cast<int>(raw ? task - w.rows : task), head);
                __syncthreads();
            }
    }
}

cudaError_t runDeepSeekV4PrefillRowFinish(bool rows, const PrefillRowFinishWork &work, cudaStream_t stream)
{
    if (!stream) return cudaErrorInvalidResourceHandle;
    constexpr auto bytes = sizeof(ingress::warp_rows::IntervalBank);
    const auto *const entry = rows ? reinterpret_cast<const void *>(finishers<true>) : reinterpret_cast<const void *>(finishers<false>);
    if (const auto status = cudaFuncSetAttribute(entry, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes))) return status;
    auto copy = work;
    void *args[] = {&copy};
    return cudaLaunchCooperativeKernel(entry, dim3(5), dim3(256), args, bytes, stream);
}
} // namespace llaminar2::test
#endif
