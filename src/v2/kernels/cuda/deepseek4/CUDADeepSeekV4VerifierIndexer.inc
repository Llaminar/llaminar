/**
 * @file CUDADeepSeekV4VerifierIndexer.inc
 * @brief Retained exact CSA indexer over committed and tentative key banks.
 *
 * The device frontier determines live score tiles and selection rows. This
 * lowering reuses the ordinary arithmetic and never mutates committed keys.
 */
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/deepseek4/DeepSeekV4VerifierIndexer.h"

namespace llaminar2::deepseek4
{
namespace cuda_detail
{
/** @brief Perform one CTA of the exact pending-key score schedule. */
__global__ __launch_bounds__(kThreads) void verifierIndexerScoreKernel(DeepSeekV4CUDAVerifierIndexer a, int)
{
    int r, first, visible, stride, poolStride, pendingBase;
    {
        __shared__ int rowAndTile[2];
        if (threadIdx.x == 0)
        {
            if (gridDim.x != static_cast<unsigned>(a.scoreOffsets[a.rows])) invalidDeviceState();
            const int work = static_cast<int>(blockIdx.x);
            int lo = 0, hi = a.rows;
            while (lo + 1 < hi)
            {
                const int mid = lo + (hi - lo) / 2;
                if (a.scoreOffsets[mid] <= work) lo = mid;
                else hi = mid;
            }
            const int row = lo;
            if (work < a.scoreOffsets[row] || work >= a.scoreOffsets[row+1]) invalidDeviceState();
            rowAndTile[0] = row;
            rowAndTile[1] = work - a.scoreOffsets[row];
        }
        __syncthreads();
        r = rowAndTile[0];
        const int start = *a.originalFrontier;
        visible = (start + r + 1) / 4;
        first = rowAndTile[1] * kThreads;
        if (first >= visible) invalidDeviceState();
        stride = visible; // Exactly one visible key tile is assigned to this CTA.
        poolStride = a.contextLimit / 4;
        pendingBase = start / 4;
    }
    extern __shared__ __align__(16) std::uint8_t queryBank[];
    __shared__ IndexerDotScratch dots;
    scoreVisibleIndexerTile(a, r, r, visible, first, stride, queryBank, dots, poolStride, pendingBase);
}

#if CUDART_VERSION >= 13000
/** @brief Publish and install one CTA per visible indexer tile across the exact row group. */
__global__ void prepareVerifierIndexerScores(cudaGraphDeviceNode_t work, DeepSeekV4CUDAVerifierIndexer a)
{
    const int start = *a.originalFrontier;
    if (start < 0 || start > a.contextLimit - a.rows) invalidDeviceState();
    int offset = 0;
    a.scoreOffsets[0] = 0;
    for (int r = 0; r < a.rows; ++r)
    {
        const int visible = (start + r + 1) / 4;
        if (visible) offset += 1 + (visible - 1) / kThreads;
        a.scoreOffsets[r + 1] = offset;
    }
    if (cudaGraphKernelNodeSetEnabled(work, offset != 0) != cudaSuccess ||
        (offset && cudaGraphKernelNodeSetGridDim(work, dim3(static_cast<unsigned>(offset))) != cudaSuccess))
        invalidDeviceState();
}

/** @brief Only rows owning a nonempty CSA selection submit the radix operation. */
__global__ void prepareVerifierIndexerSelection(cudaGraphDeviceNode_t work, DeepSeekV4CUDAVerifierIndexer a)
{
    const int start = *a.originalFrontier;
    if (start < 0 || start > a.contextLimit - a.rows) invalidDeviceState();
    const auto live = static_cast<unsigned>(a.rows - min(a.rows, max(0, 3 - start)));
    if (cudaGraphKernelNodeSetEnabled(work, live != 0) != cudaSuccess ||
        (live && cudaGraphKernelNodeSetGridDim(work, dim3(live)) != cudaSuccess))
        invalidDeviceState();
}
#endif

/** @brief Select one shortlist using the original radix order and pending scores. */
__global__ __launch_bounds__(kThreads) void verifierIndexerSelectKernel(DeepSeekV4CUDAVerifierIndexer a, int)
{
    int r, visible, poolStride;
    {
        const int start = *a.originalFrontier;
        const int first = min(a.rows, max(0, 3 - start));
        if (gridDim.x != static_cast<unsigned>(a.rows - first)) invalidDeviceState();
        r = first + static_cast<int>(blockIdx.x);
        visible = (start + r + 1) / 4;
        poolStride = a.contextLimit / 4;
    }
    __shared__ IndexerShortlistScratch scratch;
    publishIndexerShortlistRow(a, r, r, visible, false, scratch, poolStride);
}

} // namespace cuda_detail

namespace
{
/** @return Exact indexer CTA scratch, after authenticating the common original packed read roles. */
std::size_t requireVerifierIndexer(const DeepSeekV4CUDAVerifierIndexer &a)
{
    using namespace DSV4_BACKEND_NAMESPACE;
    const auto slots = quoteCUDADeepSeekV4VerifierIndexerScoreFloats(a.rows, a.contextLimit);
    require(a.heads > 0 && a.heads <= INT_MAX - kIndexerHeadTile && a.format.valid() && !a.format.fp8() && a.format.headDim <= kMaxHeadDim &&
            a.topK > 0 && a.weightScale > 0.0f && std::isfinite(a.weightScale), "verifier indexer original geometry");
    require(a.originalFrontier && a.query && a.weights && a.selected && a.selected != a.scoreOffsets &&
            (!slots || (a.pool && a.pendingPool && a.pool != a.pendingPool && a.scores &&
                        a.scores != a.query && a.scores != a.weights)), "verifier indexer buffer ownership");
    const std::size_t shared = indexerScoreSharedBytes(a.heads, a.format.headDim);
    require(shared + sizeof(float) * kIndexerHeadTile * kIndexerDotStride <= 48 * 1024,
            "verifier indexer query exceeds the original shared-memory budget");
    return shared;
}
} // namespace

void runCUDADeepSeekV4VerifierIndexer(const DeepSeekV4CUDAVerifierIndexer &a, void *stream)
{
    using namespace DSV4_BACKEND_NAMESPACE;
    const auto native = explicitStream(stream);
    const auto shared = requireVerifierIndexer(a);
    require(a.scoreOffsets, "standalone verifier indexer requires its compact work offsets");
#if CUDART_VERSION >= 13000
    auto args = a;
    cudaGraphDeviceNode_t unbound{};
    void *controlArgs[]{&unbound, &args};
    int ordinaryPassBase = 0;
    void *workArgs[]{&args, &ordinaryPassBase};
    const auto append = [&](void *controlFn, void *workFn, std::size_t sharedBytes, const char *role) {
        cudaKernelNodeParams control{};
        control.func = controlFn;
        control.gridDim = control.blockDim = dim3(1);
        control.kernelParams = controlArgs;
        cudaKernelNodeParams work{};
        work.func = workFn;
        work.gridDim = dim3(1); // The owning device predecessor supplies the actual count.
        work.blockDim = dim3(kThreads);
        work.sharedMemBytes = static_cast<unsigned>(sharedBytes);
        work.kernelParams = workArgs;
        const auto error = appendCUDADeferredKernelLaunch(native, control, std::size(controlArgs), work);
        if (error != cudaSuccess)
            throw std::runtime_error(std::string("DeepSeek-V4 verifier indexer ") + role +
                " requires an owned CUDA 13 live-launch capture: " + cudaGetErrorString(error));
    };
    append(reinterpret_cast<void *>(prepareVerifierIndexerScores),
           reinterpret_cast<void *>(verifierIndexerScoreKernel), shared, "score");
    append(reinterpret_cast<void *>(prepareVerifierIndexerSelection),
           reinterpret_cast<void *>(verifierIndexerSelectKernel), 0, "selection");
#else
    (void)native;
    throw std::runtime_error("DeepSeek-V4 verifier indexer requires CUDA 13 device-updatable graphs");
#endif
}

} // namespace llaminar2::deepseek4
