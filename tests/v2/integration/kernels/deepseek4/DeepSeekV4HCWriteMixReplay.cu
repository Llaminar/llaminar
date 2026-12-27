/** @file DeepSeekV4HCWriteMixReplay.cu
 * @brief Test-only launch of the joint HC write and mixer next to the separate phases it replaced.
 */
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
namespace llaminar2::deepseek4::cuda::post_attention { namespace wave = ::llaminar2::cuda::resident_projection; }
#include <cute/tensor.hpp>
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillHCReadWarp.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillHCMixerCompensated.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillHCWriteMix.cuh"

namespace llaminar2::test
{
namespace
{
    namespace post = deepseek4::cuda::post_attention;
    constexpr unsigned kThreads = deepseek4::kGroupedBF16PostThreads;
    constexpr std::size_t kRow = 16384;

    __device__ post::wave::ResidentProjectionWave<1> mixer(const float *trunk, const float *weights, float *mix)
    {
        post::wave::ResidentProjectionWave<1> wave{};
        wave.projections[0] = {.floating = weights, .output = mix, .columns = 24, .kind = post::wave::ResidentProjectionEncoding::F32};
        wave.input = trunk;
        wave.count = 1;
        wave.reduction = kRow;
        return wave;
    }

    /** @brief The BF16 write, its trunk widened to FP32, and the FP32 mixer: a widened row has a residual of zero. */
    __global__ __launch_bounds__(kThreads, 1) void separatePhases(const __grid_constant__ deepseek4::HCWriteArgs h, bool block16,
        unsigned rows, const float *weights, float *wide, float *parts, float *mix)
    {
        auto grid = cooperative_groups::this_grid();
        deepseek4::cuda::hc_row::writeBF16(h, rows, block16);
        grid.sync();
        for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * kRow; i += std::size_t(gridDim.x) * blockDim.x)
            wide[i] = deepseek4::cuda::hc_row::widen(deepseek4::cuda::hc_row::row16(h.trunk, i / kRow)[i % kRow]);
        grid.sync();
        post::mixer_compensated::project(mixer(wide, weights, mix), rows, parts, grid);
    }

    __global__ __launch_bounds__(kThreads, 1) void jointPhase(const __grid_constant__ deepseek4::HCWriteArgs h, bool block16,
        unsigned rows, const float *weights, float *parts, float *mix)
    {
        extern __shared__ __align__(1024) unsigned char storage[];
        post::hc_write_mix::project(h, block16, mixer(h.trunk, weights, mix), rows, parts,
            *reinterpret_cast<post::hc_write_mix::Bank *>(storage), cooperative_groups::this_grid());
    }
}

cudaError_t runDeepSeekV4HCWriteMix(bool joint, deepseek4::HCWriteArgs h, bool block16, unsigned rows, const float *weights,
    float *wide, float *parts, float *mix, cudaStream_t stream)
{
    if (!stream) return cudaErrorInvalidResourceHandle;
    if (!joint)
    {
        void *args[] = {&h, &block16, &rows, &weights, &wide, &parts, &mix};
        return cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(separatePhases), dim3(3), dim3(kThreads), args, 0, stream);
    }
    constexpr auto bytes = sizeof(post::hc_write_mix::Bank);
    if (const auto status = cudaFuncSetAttribute(jointPhase, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes))) return status;
    void *args[] = {&h, &block16, &rows, &weights, &parts, &mix};
    return cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(jointPhase), dim3(3), dim3(kThreads), args, bytes, stream);
}
} // namespace llaminar2::test
#endif
