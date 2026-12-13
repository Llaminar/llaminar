/** @file DeepSeekV4HCSerialOracle.cu
 *  @brief CUDA test-only serial Sinkhorn authority for retained HC read replay.
 *
 * The row implementation retains the original ordered 256-partial reduction
 * and lane-0 Sinkhorn, independently of the block-parallel production reader.
 */
#include "kernels/deepseek4/CUDADeepSeekV4RowPrimitives.cuh"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4PrefillHCReadWarp.cuh"

namespace llaminar2::test
{
namespace
{
    template<bool Parallel>
    __global__ void hcSerialOracle(deepseek4::HCReadArgs args)
    {
        __shared__ deepseek4::cuda::hc_warp::WarpScratch scratch;
        deepseek4::cuda::hc_warp::executeRow<Parallel>(args, static_cast<int>(blockIdx.x), scratch);
    }
}

/** @brief Record one warp per row on the exact caller stream. */
cudaError_t recordDeepSeekV4HCSerialOracle(deepseek4::HCReadArgs args, cudaStream_t stream, bool parallel)
{
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread ||
        args.extent.rows <= 0 || args.extent.liveRows)
        return cudaErrorInvalidValue;
    if (parallel) hcSerialOracle<true><<<args.extent.rows, 32, 0, stream>>>(args);
    else hcSerialOracle<false><<<args.extent.rows, 32, 0, stream>>>(args);
    return cudaGetLastError();
}
} // namespace llaminar2::test
