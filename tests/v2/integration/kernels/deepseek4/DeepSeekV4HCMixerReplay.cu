/** @file DeepSeekV4HCMixerReplay.cu
 * @brief Test-only cooperative mixer observations before rounded-row reuse.
 */
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/deepseek4/DeepSeekV4PrefillArithmetic.h"
#if defined(LLAMINAR_CUDA_DSV4_HOPPER_SPLIT) && CUDART_VERSION >= 13000
#include "kernels/cuda/gemm/CUDAResidentProjectionWave.cuh"
namespace llaminar2::deepseek4::cuda::post_attention { namespace wave = ::llaminar2::cuda::resident_projection; }
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillHCMixerCompensated.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillHCReadWarp.cuh"
#include "DeepSeekV4HCMixerWMMAOracle.cuh"

namespace llaminar2::test
{
namespace
{
    namespace backend = deepseek4::cuda;
    namespace post = backend::post_attention;
    constexpr unsigned threads = deepseek4::kGroupedBF16PostThreads;

    template<bool OriginalWMMA>
    __global__ __launch_bounds__(threads, 1) void observeHCMixer(const __grid_constant__ deepseek4::HCReadArgs read,
        const float *weights, float *mix, float *parts)
    {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
        const auto rows = static_cast<unsigned>(deepseek4::cuda_detail::liveRows(read.extent));
        if (!rows) return;
        auto grid = cooperative_groups::this_grid();
        post::wave::ResidentProjectionWave<1> wave{};
        wave.projections[0] = {.floating = weights, .output = mix, .columns = 24,
            .kind = post::wave::ResidentProjectionEncoding::F32};
        wave.input = read.trunk;
        wave.count = 1;
        wave.reduction = 16384;
        if constexpr (OriginalWMMA)
        {
            __shared__ post::mixer_wmma_93a1de1db::Tile tiles[threads / 32u];
            post::mixer_wmma_93a1de1db::project(wave, rows, tiles, parts, grid);
        }
        else post::mixer_compensated::project(wave, rows, parts, grid);
        grid.sync(); // The compact mix output is published before HC read.
        __shared__ backend::hc_warp::Scratch scratch;
        if (threadIdx.x < 256) backend::hc_warp::publishRows<true>(read, rows, scratch);
#else
        __trap(); // Only Hopper is admitted by the integration fixture.
#endif
    }
}

cudaError_t recordDeepSeekV4HCMixerOracle(deepseek4::HCReadArgs direct,
    deepseek4::HCReadArgs original, const float *weights, float *directMix, float *originalMix,
    float *directParts, float *originalParts, cudaStream_t stream)
{
    if (!stream) return cudaErrorInvalidResourceHandle;
    const auto leaf = observeHCMixer<false>;
    const auto oracle = observeHCMixer<true>;
    void *directArgs[] = {&direct, &weights, &directMix, &directParts};
    const auto status = cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(leaf),
        dim3(4), dim3(threads), directArgs, 0, stream);
    if (status != cudaSuccess) return status;
    void *originalArgs[] = {&original, &weights, &originalMix, &originalParts};
    return cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(oracle),
        dim3(4), dim3(threads), originalArgs, 0, stream);
}
} // namespace llaminar2::test
#endif
