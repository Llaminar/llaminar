/** @file DeepSeekV4PreHCWriteMixReplay.cu
 * @brief Test-only launch of the pre-attention kernel's joint HC write and mixer next to separate phases.
 */
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressDevice.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressHopper.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillIngressHopperProgram.cuh"
#include "DeepSeekV4PreHCWriteMixReplay.h"
#include <cuda.h>

namespace llaminar2::deepseek4::cuda::ingress
{
namespace
{
    using Case = ::llaminar2::test::PreHCWriteMixCase;
    struct Maps
    {
        CUtensorMap joint, trunk[4], weights[4];
    };

    template<bool Joint>
    __global__ __launch_bounds__(Threads, 2) void preHCWriteMix(const __grid_constant__ Case c, const __grid_constant__ Maps maps,
        unsigned rows)
    {
        extern __shared__ __align__(1024) unsigned char storage[];
        __shared__ std::uint64_t ready[4];
        const auto grid = cooperative_groups::this_grid();
        constexpr unsigned columns = hc_write_mix::kN;
        if constexpr (!Joint) hc_row::writeBF16(c.write, rows, true, c.received);
        producePlane<16384u>(c.weights, c.plane, columns, ingressPad(columns, kIngressMixTileN), 16384u);
        joinSplit(grid);
        if constexpr (Joint) hc_write_mix::project(c.write, c.received, maps.joint, c.output, rows, storage, ready);
        else
        {
            for (unsigned s = 0; s < 4u; ++s)
                Ring<kIngressMixTileN>::project(maps.trunk[s], maps.weights[s], nullptr, c.streams + std::size_t(s) * rows * columns,
                    rows, columns, 4096u, reinterpret_cast<Element *>(storage), ready);
            grid.sync();
            const std::size_t cells = std::size_t(rows) * columns;
            for (auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < cells; i += std::size_t(gridDim.x) * blockDim.x)
                c.output[i] = ((c.streams[i] + c.streams[cells + i]) + c.streams[2u * cells + i]) + c.streams[3u * cells + i];
        }
    }
}
}

namespace llaminar2::test
{
cudaError_t runDeepSeekV4PreHCWriteMix(bool joint, const PreHCWriteMixCase &c, unsigned rows, cudaStream_t stream)
{
    namespace ingress = deepseek4::cuda::ingress;
    if (!stream) return cudaErrorInvalidResourceHandle;
    void *entry = nullptr;
    cudaDriverEntryPointQueryResult found{};
    if (const auto status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &found)) return status;
    if (!entry || found != cudaDriverEntryPointSuccess) return cudaErrorNotSupported;
    const auto encode = reinterpret_cast<decltype(&cuTensorMapEncodeTiled)>(entry);
    ingress::Maps maps{};
    bool valid = true;
    const auto set = [&](CUtensorMap &map, const void *base, unsigned width, unsigned height, unsigned pitch, unsigned tall) {
        const cuuint64_t dims[]{width, height}, strides[]{pitch};
        const cuuint32_t box[]{64, tall}, elements[]{1, 1};
        valid = valid && encode(&map, CU_TENSOR_MAP_DATA_TYPE_UINT16, 2, const_cast<void *>(base), dims, strides, box, elements,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    };
    const auto *trunk = reinterpret_cast<const std::uint16_t *>(c.write.trunk);
    set(maps.joint, c.plane, 16384, 32, 32768, 24);
    for (unsigned s = 0; s < 4u; ++s)
    {
        set(maps.trunk[s], trunk + s * 4096u, 4096, rows, 65536, 64); // Rows past the live ones arrive as zeros.
        set(maps.weights[s], c.plane + s * 4096u, 4096, 32, 32768, 16);
    }
    if (!valid) return cudaErrorInvalidValue;
    const auto *const kernel = joint ? reinterpret_cast<const void *>(ingress::preHCWriteMix<true>)
                                     : reinterpret_cast<const void *>(ingress::preHCWriteMix<false>);
    constexpr auto bytes = ingress::kHopperIngressDynamicShared;
    if (const auto status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes))) return status;
    PreHCWriteMixCase operands = c;
    void *args[] = {&operands, &maps, &rows};
    return cudaLaunchCooperativeKernel(kernel, dim3(3), dim3(256), args, bytes, stream);
}
} // namespace llaminar2::test
#endif
