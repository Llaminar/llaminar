/** @file CUDADeepSeekV4FusedWo.inc
 * @brief Standalone counted sparse and Wo launch for non-joined layouts.
 */
#include "CUDADeepSeekV4FusedWoDevice.cuh"
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT)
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

const void *prepareFusedWoEntry(FusedWoMember member)
{
    if (isGraphCaptureActive()) throw std::logic_error("DeepSeek-V4 fused Wo requires cold native admission");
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
#endif
