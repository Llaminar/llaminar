/** @file DeepSeekV4SelectorKeyImageReplay.cu
 * @brief Test-only launch of the prefill shortlist over the contiguous key image next to the direct reads of the key records.
 */
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressDevice.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressHopper.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4IndexerRadix.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4GroupedShortlist.cuh"
#include "DeepSeekV4SelectorKeyImageReplay.h"

namespace llaminar2::test
{
namespace
{
    namespace pre = deepseek4::cuda::pre_attention;
    using Keys = deepseek4::cuda::ingress::HopperIngressMaps::SelectorKeys;

    template<bool Image>
    __global__ __launch_bounds__(256, 2) void shortlist(const __grid_constant__ deepseek4::IndexerTopKArgs a, const __grid_constant__ Keys keys)
    {
        extern __shared__ __align__(1024) unsigned char storage[];
        if constexpr (Image) pre::scorePasses(a, storage, storage, nullptr, keys);
        else pre::scorePasses(a, storage, storage);
    }
}

cudaError_t runDeepSeekV4SelectorShortlist(bool image, const deepseek4::IndexerTopKArgs &args, std::uint8_t *bank, cudaStream_t stream)
{
    if (!stream) return cudaErrorInvalidResourceHandle;
    Keys keys{};
    keys.codes = bank;
    keys.capacity = deepseek4::selectorKeyCapacity(args.poolRows);
    void *entry = nullptr;
    cudaDriverEntryPointQueryResult found{};
    if (const auto status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found)) return status;
    if (!entry || found != cudaDriverEntryPointSuccess) return cudaErrorNotSupported;
    const cuuint64_t dims[]{128u, keys.capacity}, strides[]{128u};
    const cuuint32_t box[]{128u, 64u}, elements[]{1, 1};
    if (reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(entry)(&keys.map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, bank, dims, strides, box, elements,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return cudaErrorInvalidValue;
    const auto *const kernel = image ? reinterpret_cast<const void *>(shortlist<true>) : reinterpret_cast<const void *>(shortlist<false>);
    if (const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(pre::kDynamicBytes))) return status;
    auto copy = args;
    void *launch[] = {&copy, &keys};
    return cudaLaunchCooperativeKernel(kernel, dim3(7), dim3(256), launch, pre::kDynamicBytes, stream);
}
} // namespace llaminar2::test
#endif
