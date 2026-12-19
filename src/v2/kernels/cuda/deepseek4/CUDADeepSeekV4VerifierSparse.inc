/**
 * @file CUDADeepSeekV4VerifierSparse.inc
 * @brief Device-sized exact sparse verifier over committed and tentative packed state.
 */
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/deepseek4/DeepSeekV4VerifierSparseAttention.h"
#include "kernels/deepseek4/DeepSeekV4VerifierScratchGeometry.h"

namespace llaminar2::deepseek4
{
namespace cuda_detail
{
#if CUDART_VERSION >= 13000
/** @brief Publish ascending split offsets and the exact device-owned launch extent. */
__global__ void prepareVerifierSparseSplits(cudaGraphDeviceNode_t work, DeepSeekV4CUDAVerifierSparseAttention a)
{
    const int start = *a.originalFrontier;
    if (start < 0 || start > a.contextLimit - a.rows) invalidDeviceState();
    int count = 0;
    a.splitOffsets[0] = 0;
    for (int r = 0; r < a.rows; ++r)
    {
        count += verifierSparseRowSplits(start + r, a.window, a.ratio, a.topK).liveSplits;
        a.splitOffsets[r+1] = count;
    }
    const int groups = 1 + (a.heads - 1) / kAttentionHeadTile;
    if (cudaGraphKernelNodeSetGridDim(work, dim3(count * groups)) != cudaSuccess) invalidDeviceState();
}
#endif

/** @brief Resolve one live row/split from the immutable prefix and run the original MMA body. */
__global__ __launch_bounds__(kThreads) void verifierSparsePartitionKernel(DeepSeekV4CUDAVerifierSparseAttention a)
{
    const int groups = 1 + (a.heads - 1) / kAttentionHeadTile;
    const int task = static_cast<int>(blockIdx.x) / groups;
    __shared__ int row;
    __shared__ SparsePartitionScratch scratch;
    __shared__ std::uint32_t tail[kSparseSplitTailWords];
    if (threadIdx.x == 0)
    {
        if (gridDim.x != static_cast<unsigned>(a.splitOffsets[a.rows] * groups)) invalidDeviceState();
        int lo = 0, hi = a.rows;
        while (lo + 1 < hi)
        {
            const int mid = lo + (hi - lo) / 2;
            if (a.splitOffsets[mid] <= task) lo = mid;
            else hi = mid;
        }
        if (task < a.splitOffsets[lo] || task >= a.splitOffsets[lo+1]) invalidDeviceState();
        row = lo;
    }
    __syncthreads();
    publishSparseAttentionPartition<true>(a, VerifierSparseRow{row, *a.originalFrontier,
        a.splitOffsets[row+1] - a.splitOffsets[row]}, static_cast<int>(blockIdx.x) % groups,
        task - a.splitOffsets[row], scratch, tail);
}

/** @brief Combine only published summaries in their original ascending order. */
__global__ __launch_bounds__(kThreads) void verifierSparseCombineKernel(DeepSeekV4CUDAVerifierSparseAttention a)
{
    const int groups = 1 + (a.heads - 1) / kAttentionHeadTile;
    const int row = static_cast<int>(blockIdx.x) / groups;
    const int start = *a.originalFrontier;
    const int count = a.splitOffsets[row+1] - a.splitOffsets[row];
    if (count != verifierSparseRowSplits(start + row, a.window, a.ratio, a.topK).liveSplits)
        invalidDeviceState();
    combineSparseAttentionGroup<true>(a, VerifierSparseRow{row, start, count}, static_cast<int>(blockIdx.x) % groups);
}
} // namespace cuda_detail

namespace
{
/** @brief Check original immutable operand geometry before graph construction or submission. */
std::size_t requireVerifierSparse(const DeepSeekV4CUDAVerifierSparseAttention &a)
{
    using namespace DSV4_BACKEND_NAMESPACE;
    const auto scratch = quoteCUDADeepSeekV4VerifierSparsePartialFloats(a.rows, a.heads, a.format.headDim);
    require(a.rows <= a.contextLimit && a.window > 1 && a.format.valid() && a.format.ropeDim == a.rope.ropeDim &&
            a.scale > 0.0f && std::isfinite(a.scale), "verifier sparse attention original geometry");
    require(a.originalFrontier && a.query && a.chunkKV && a.sinks && a.rawRing && a.pendingRaw && a.output &&
            a.partial && a.splitOffsets && a.rawRing != a.pendingRaw &&
            a.output != a.partial && a.output != a.query && a.output != a.chunkKV,
            "verifier sparse attention requires original immutable inputs and separate pending/scratch owners");
    require((a.ratio == 0 && !a.pool && !a.pendingPool && !a.selected && a.topK == 0) ||
            (a.ratio == 4 && a.selected && a.topK > 0) || (a.ratio == 128 && !a.selected && a.topK == 0),
            "verifier sparse attention has incompatible compression operands");
    if (a.ratio && a.contextLimit >= a.ratio)
        require(a.pool && a.pendingPool && a.pool != a.pendingPool, "verifier sparse attention pool owners");
    const int maxSlots = a.ratio == 4 ? a.topK : a.ratio == 128 ? a.contextLimit / a.ratio : 0;
    require(a.window <= INT_MAX - maxSlots - kAttentionKeyTile, "verifier sparse attention key limit");
    return scratch;
}
} // namespace

void runCUDADeepSeekV4VerifierSparseAttention(const DeepSeekV4CUDAVerifierSparseAttention &a, void *stream)
{
    using namespace DSV4_BACKEND_NAMESPACE;
    const auto native = explicitStream(stream);
    (void)requireVerifierSparse(a);
#if CUDART_VERSION >= 13000
    auto args = a;
    cudaGraphDeviceNode_t unbound{};
    void *controlArgs[]{&unbound, &args};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(prepareVerifierSparseSplits);
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = controlArgs;

    void *workArgs[]{&args};
    cudaKernelNodeParams work{};
    work.func = reinterpret_cast<void *>(verifierSparsePartitionKernel);
    work.gridDim = dim3(1); // Definition only: set by the full device predecessor on every launch.
    work.blockDim = dim3(kThreads);
    work.kernelParams = workArgs;
    const auto error = appendCUDADeferredKernelLaunch(native, control, std::size(controlArgs), work);
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 verifier sparse attention needs an owned CUDA 13 live-launch capture: ") +
                                 cudaGetErrorString(error));

    const auto groups = 1u + (static_cast<std::size_t>(a.heads) - 1) / kAttentionHeadTile;
    verifierSparseCombineKernel<<<grid(groups * a.rows, 1), kThreads, 0, native>>>(a);
    checkLaunch("VerifierSparseCombine");
#else
    (void)native;
    throw std::runtime_error("DeepSeek-V4 verifier sparse attention requires CUDA 13 device-updatable graphs");
#endif
}
} // namespace llaminar2::deepseek4
