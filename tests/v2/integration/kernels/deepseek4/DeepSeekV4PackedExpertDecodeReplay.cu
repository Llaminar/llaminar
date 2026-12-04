/**
 * @file DeepSeekV4PackedExpertDecodeReplay.cu
 * @brief Link a diagnostic cooperative replay to the real resident expert tiles.
 *
 * Only test builds include this recording surface. It owns no payload storage
 * and performs no diagnostic synchronization within the device transaction.
 */
#include "DeepSeekV4PackedExpertDecodeReplay.h"
#include "kernels/cuda/moe/CUDAResidentPackedExpertDecode.cuh"
#include <algorithm>
#include <cooperative_groups.h>
#include <cuda_runtime.h>

namespace llaminar2::test
{
namespace
{
    namespace expert = cuda::moe;
    /** @brief Replay one exact live route through both original native body roles. */
    __global__ void replayExpert(const __grid_constant__ PackedExpertDecodeReplayBinding b)
    {
        __shared__ expert::ResidentExpertDecodeScratch scratch;
        constexpr auto columns = expert::kResidentExpertDecodeColumns;
        // This fixture admits the whole useful grid cold. Recompute the CTA
        // coordinate after the native call rather than retaining a loop cursor
        // or a by-value descriptor across that separate device ABI boundary.
        if (blockIdx.x * columns < static_cast<unsigned>(b.gate.n))
            expert::publishResidentPackedExpertDecodeGateUpTile(b.gate, b.up, b.hiddenCodes, b.hiddenScales,
                static_cast<int>(blockIdx.x * columns), b.operandLimit, b.swigluCodes, b.swigluScales, scratch);
        cooperative_groups::this_grid().sync();
        const auto publication = b.routeWeight ? expert::ResidentExpertDecodeDownPublication::PreweightedRoute
                                              : expert::ResidentExpertDecodeDownPublication::UnweightedShared;
        const float factor = b.routeWeight ? *b.routeWeight : 0.f;
        if (blockIdx.x * columns < static_cast<unsigned>(b.down.n))
            expert::publishResidentPackedExpertDecodeDownTile(b.down, b.swigluCodes, b.swigluScales,
                static_cast<int>(blockIdx.x * columns), publication, factor, b.downResult, scratch);
    }
}

/** @copydoc llaminar2::test::preparePackedExpertDecodeReplay */
cudaError_t preparePackedExpertDecodeReplay(int device, const PackedExpertDecodeReplayBinding &b, unsigned &blocks)
{
    if (device < 0 || !b.gate.valid() ||
        !b.up.valid() || !b.down.valid() || b.gate.n != b.down.k || b.gate.k != b.down.n ||
        b.gate.n % 32 || b.down.n % 32 || !b.hiddenCodes || !b.hiddenScales ||
        !b.swigluCodes || !b.swigluScales || !b.downResult)
        return cudaErrorInvalidValue;
    int active = 0, sms = 0, current = -1;
    auto status = cudaGetDevice(&current);
    if (status != cudaSuccess) return status;
    if (device != current) return cudaErrorInvalidDevice;
    status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    if (status != cudaSuccess) return status;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, replayExpert, expert::kResidentExpertDecodeThreads, 0u);
    if (status != cudaSuccess) return status;
    const auto work = std::max(b.gate.n, b.down.n) / 32;
    if (active <= 0 || sms <= 0 || active * sms < work) return cudaErrorInvalidConfiguration;
    blocks = static_cast<unsigned>(work);
    return cudaSuccess;
}

/** @copydoc llaminar2::test::recordPackedExpertDecodeReplay */
cudaError_t recordPackedExpertDecodeReplay(cudaStream_t stream, PackedExpertDecodeReplayBinding b, unsigned blocks)
{
    if (!stream || stream == cudaStreamLegacy || stream == cudaStreamPerThread || !blocks)
        return cudaErrorInvalidValue;
    void *args[]{&b};
    return cudaLaunchCooperativeKernel(reinterpret_cast<const void *>(replayExpert), dim3(blocks),
        dim3(expert::kResidentExpertDecodeThreads), args, 0, stream);
}
} // namespace llaminar2::test
