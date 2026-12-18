/**
 * @file CUDADeepSeekV4VerifierCompressor.inc
 * @brief Publish tentative APE and compact pool records without mutating durable carry.
 */
#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/deepseek4/DeepSeekV4VerifierCompressor.h"

namespace llaminar2::deepseek4
{
namespace cuda_detail
{
#if CUDART_VERSION >= 13000
/** @brief Prepare exactly live carry scores and select only newly completed pool blocks. */
__global__ void prepareVerifierCompressor(cudaGraphDeviceNode_t work, DeepSeekV4CUDAVerifierCompressor a)
{
    const int start = *a.originalFrontier;
    if (start < 0 || start > a.contextLimit - a.rows) invalidDeviceState();
    const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto width = static_cast<std::size_t>(a.geometry.projectionWidth());
    const auto r = i / width;
    if (r >= static_cast<std::size_t>(a.rows)) return;
    const int ratio = a.geometry.ratio;
    const int pos = start + static_cast<int>(r);
    a.score[i] += a.ape[static_cast<std::size_t>(pos % ratio) * width + i % width];
    if (i == 0)
    {
        const auto count = static_cast<unsigned>((start + a.rows) / ratio - start / ratio);
        if (cudaGraphKernelNodeSetEnabled(work, count != 0) != cudaSuccess ||
            (count && cudaGraphKernelNodeSetGridDim(work, dim3(count)) != cudaSuccess))
            invalidDeviceState();
    }
}
#endif

/** @brief Publish one completed interval into a speculative bank rather than the committed pool. */
__global__ __launch_bounds__(kThreads) void verifierCompressorPoolKernel(DeepSeekV4CUDAVerifierCompressor a)
{
    const int start = *a.originalFrontier;
    const int base = start / a.geometry.ratio;
    if (gridDim.x != static_cast<unsigned>((start + a.rows) / a.geometry.ratio - base)) invalidDeviceState();
    const int row = static_cast<int>(blockIdx.x);
    __shared__ CompressorIntervalScratch scratch;
    publishCompletedCompressorInterval(a, start, base + row, scratch, row);
}

} // namespace cuda_detail

void runCUDADeepSeekV4VerifierCompressor(const DeepSeekV4CUDAVerifierCompressor &a, void *stream)
{
    using namespace DSV4_BACKEND_NAMESPACE;
    const auto native = explicitStream(stream);
    const auto &g = a.geometry;
    require(a.rows > 0 && a.rows <= a.contextLimit && (g.ratio == 4 || g.ratio == 128) &&
            g.poolRows >= a.contextLimit / g.ratio && g.headDim > 0 && g.headDim <= kMaxHeadDim &&
            a.rope.ropeDim >= 0 && a.rope.ropeDim <= g.headDim && a.rope.ropeDim % 2 == 0 && a.eps > 0.0f,
            "verifier compressor original geometry");
    require(g.stream == CompressedStream::Attention
                ? PackedKVEntryFormat{g.headDim, g.ropeDim}.valid() && g.ropeDim == a.rope.ropeDim
                : g.stream == CompressedStream::Indexer && g.ratio == 4 && g.indexerStorage == IndexerStorage::MXFP4 &&
                  PackedIndexerKeyFormat{g.headDim}.valid(),
            "verifier compressor packed record format");
    require(a.originalFrontier && a.kv && a.score && a.ape && a.stateKV && a.stateScore && a.gain &&
            (a.pool || a.contextLimit < g.ratio) && a.kv != a.score && a.stateKV != a.score &&
            a.stateScore != a.score && a.ape != a.score && a.gain != a.score, "verifier compressor buffer ownership");
#if CUDART_VERSION >= 13000
    const auto scoreEntries = static_cast<std::uint64_t>(a.rows) * g.projectionWidth();
    require(1 + (scoreEntries - 1) / kThreads <= INT_MAX &&
            scoreEntries <= std::numeric_limits<std::size_t>::max() / sizeof(float),
            "verifier compressor score launch overflow");
    auto args = a;
    cudaGraphDeviceNode_t unbound{};
    void *controlArgs[]{&unbound, &args};
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(prepareVerifierCompressor);
    control.gridDim = dim3(grid(static_cast<std::size_t>(scoreEntries)));
    control.blockDim = dim3(kThreads);
    control.kernelParams = controlArgs;

    void *workArgs[]{&args};
    cudaKernelNodeParams work{};
    work.func = reinterpret_cast<void *>(verifierCompressorPoolKernel);
    work.gridDim = dim3(1); // The score producer sets the exact count or disables this node.
    work.blockDim = dim3(kThreads);
    work.kernelParams = workArgs;
    const auto error = appendCUDADeferredKernelLaunch(native, control, std::size(controlArgs), work);
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 verifier compressor requires an owned CUDA 13 live-launch capture: ") +
                                 cudaGetErrorString(error));
#else
    (void)native;
    throw std::runtime_error("DeepSeek-V4 verifier compressor requires CUDA 13 device-updatable graphs");
#endif
}
} // namespace llaminar2::deepseek4
