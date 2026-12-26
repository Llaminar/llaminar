/**
 * @file CUDAPagedAttention.cu
 * @brief Choose the compiled kernel for a codec and a head width.
 */
#include "kernels/cuda/paged/CUDAPagedAttention.h"

#include "backends/cuda/CUDADeferredKernelLaunch.h"
#include "kernels/cuda/paged/CUDAPagedAttentionKernels.cuh"
#include "kernels/cuda/paged/CUDAPagedKVAppend.cuh"

#include <stdexcept>

namespace llaminar2::cuda::paged
{
namespace
{
/** @brief Call @p run<codec, width> with the smallest compiled width that holds the heads. */
template <class Run>
cudaError_t withKernel(const Layer &layer, int blocks, cudaStream_t stream, Run &&run)
{
    if (!stream || blocks <= 0 || !supported(layer)) return cudaErrorInvalidValue;
    const auto width = [&]<Codec C>() {
        if (layer.heads.width <= 64) run.template operator()<C, 64>();
        else if (layer.heads.width <= 128) run.template operator()<C, 128>();
        else run.template operator()<C, 256>();
        return cudaGetLastError();
    };
    switch (layer.codec)
    {
    case Codec::FP32: return width.template operator()<Codec::FP32>();
    case Codec::FP16: return width.template operator()<Codec::FP16>();
    case Codec::BF16: return width.template operator()<Codec::BF16>();
    case Codec::Q8_1: return width.template operator()<Codec::Q8_1>();
    case Codec::AnchoredQ8_1: return width.template operator()<Codec::AnchoredQ8_1>();
    case Codec::AnchoredTQ4: return width.template operator()<Codec::AnchoredTQ4>();
    case Codec::AnchoredTQ8: return width.template operator()<Codec::AnchoredTQ8>();
    }
    return cudaErrorInvalidValue;
}
template <class Work>
cudaError_t appendWork(const Layer &layer, const Work *work, const float *K, const float *V, int blocks, cudaStream_t stream)
{
    return withKernel(layer, blocks, stream, [&]<Codec C, int W>() {
        appendRows<C, W><<<blocks, W, 0, stream>>>(layer.section, layer.tables, work, K, V, layer.heads.keys, layer.heads.width);
    });
}

#define PAGED_8(X, n) X(n##0) X(n##1) X(n##2) X(n##3) X(n##4) X(n##5) X(n##6) X(n##7)
#define PAGED_32(X) PAGED_8(X, 0) PAGED_8(X, 1) PAGED_8(X, 2) PAGED_8(X, 3)
#define PAGED_PARAMETER(n) cudaGraphDeviceNode_t node##n,
#define PAGED_SIZE(n) if (layer++ < layers) sizeSummary(node##n, units);

__device__ __forceinline__ void sizeSummary(cudaGraphDeviceNode_t node, int units)
{
    cudaError_t status = cudaGraphKernelNodeSetEnabled(node, units > 0);
    if (status == cudaSuccess && units > 0) status = cudaGraphKernelNodeSetGridDim(node, dim3(units));
    // A launch with an old size would compute other rows than this step has.
    if (status != cudaSuccess) __trap();
}
/**
 * @brief Give every layer one block for each summary of this step.
 *
 * The handles are arguments because the graph fills them in. Each one is used by its name: an array of them would be
 * private memory.
 */
__global__ void sizeSummaries(PAGED_32(PAGED_PARAMETER) const DecodeWork *work, int groups, int layers)
{
    const int units = work->parts * groups;
    int layer = 0;
    PAGED_32(PAGED_SIZE)
}
#undef PAGED_SIZE
#undef PAGED_PARAMETER
#undef PAGED_32
#undef PAGED_8
} // namespace

LiveSummaries::LiveSummaries(std::size_t layers, int groups, const DecodeWork *work)
    : group_(std::make_shared<const CUDASharedDeferredKernelGroup>(CUDASharedDeferredKernelGroup{layers})), layers_(layers), groups_(groups), work_(work)
{
    if (!layers || layers > kMostLayers || groups <= 0 || !work) throw std::invalid_argument("The live launches of a body need 1 to 32 layers and their work");
}
cudaError_t LiveSummaries::record(const CUDACapturedKernelWork &kernel, cudaStream_t stream)
{
#if CUDART_VERSION < 13000
    (void)kernel; (void)stream;
    return cudaErrorNotSupported;
#else
    if (complete()) return cudaErrorInvalidValue;
    const std::size_t role = recorded_++;
    if (role) return appendCUDASharedDeferredKernelChain(stream, group_, role, nullptr, 0, {&kernel, 1});
    cudaGraphDeviceNode_t unbound[kMostLayers]{};
    int groups = groups_, layers = static_cast<int>(layers_);
    void *arguments[kMostLayers + 3];
    for (std::size_t i = 0; i < kMostLayers; ++i) arguments[i] = &unbound[i];
    arguments[kMostLayers] = &work_;
    arguments[kMostLayers + 1] = &groups;
    arguments[kMostLayers + 2] = &layers;
    cudaKernelNodeParams control{};
    control.func = reinterpret_cast<void *>(sizeSummaries);
    control.gridDim = control.blockDim = dim3(1);
    control.kernelParams = arguments;
    return appendCUDASharedDeferredKernelChain(stream, group_, 0, &control, kMostLayers + 3, {&kernel, 1});
#endif
}
cudaError_t LiveSummaries::record(const Layer &layer, const float *Q, const SummaryBank &bank, cudaStream_t stream)
{
    if (layer.heads.groups() != groups_) return cudaErrorInvalidValue; // The control kernel knows one number for all layers.
    cudaError_t status = cudaErrorInvalidValue;
    const auto selected = withKernel(layer, 1, stream, [&]<Codec C, int W>() {
        Layer l = layer;
        SummaryBank b = bank;
        void *arguments[]{&l.section, &l.tables, &l.heads, &work_, &Q, &b, &l.scale};
        CUDACapturedKernelWork work{};
        work.params.func = l.heads.group() > 8 ? reinterpret_cast<void *>(summarizeDecode<C, W, true>) : reinterpret_cast<void *>(summarizeDecode<C, W, false>);
        work.params.gridDim = dim3(1);
        work.params.blockDim = dim3(kLanes);
        work.params.kernelParams = arguments;
        status = record(work, stream);
    });
    return selected == cudaSuccess ? status : selected;
}

bool supported(const Layer &layer)
{
    const auto &h = layer.heads;
    const auto &s = layer.section;
    if (h.width <= 0 || h.width > 256 || h.width % 8 || h.keys <= 0 || h.per_key <= 0 || h.queries != h.keys * h.per_key ||
        !s.page_rows || s.page_rows % kTileKeys)
        return false;
    if (layer.codec == Codec::FP16 || layer.codec == Codec::BF16)
        return s.rows_offset % 16 == 0 && s.frame_bytes % 16 == 0 && s.row_bytes % 16 == 0 && s.value_offset % 16 == 0;
    if (layer.codec == Codec::Q8_1) return h.width % 32 == 0;
    if (!isAnchored(layer.codec)) return true;
    const auto &t = layer.tables;
    return (h.width == 64 || h.width == 128 || h.width == 256) && s.basis_bytes == sizeof(float) * h.keys * h.width &&
           t.rope_low && t.rope_high && 2 * t.rope_pairs <= h.width &&
           (!isTurbo(layer.codec) || (t.rotation && t.centroids && t.thresholds));
}

cudaError_t append(const Layer &layer, const DecodeWork *work, const float *K, const float *V, int blocks, cudaStream_t stream)
{
    return appendWork(layer, work, K, V, blocks, stream);
}
cudaError_t append(const Layer &layer, const PrefillWork *work, const float *K, const float *V, int blocks, cudaStream_t stream)
{
    return appendWork(layer, work, K, V, blocks, stream);
}
cudaError_t summarize(const Layer &layer, const DecodeWork *work, const float *Q, const SummaryBank &bank, int blocks, cudaStream_t stream)
{
    return withKernel(layer, blocks, stream, [&]<Codec C, int W>() {
        if (layer.heads.group() > 8)
            summarizeDecode<C, W, true><<<blocks, kLanes, 0, stream>>>(layer.section, layer.tables, layer.heads, work, Q, bank, layer.scale);
        else
            summarizeDecode<C, W, false><<<blocks, kLanes, 0, stream>>>(layer.section, layer.tables, layer.heads, work, Q, bank, layer.scale);
    });
}
cudaError_t fold(const Layer &layer, const DecodeWork *work, const SummaryBank &bank, float *out, int blocks, cudaStream_t stream)
{
    return withKernel(layer, blocks, stream, [&]<Codec C, int W>() {
        foldDecode<C, W><<<blocks, W, 0, stream>>>(layer.tables, layer.heads, work, bank, out);
    });
}
cudaError_t attend(const Layer &layer, const PrefillWork *work, const float *Q, float *out, int blocks, cudaStream_t stream)
{
    return withKernel(layer, blocks, stream, [&]<Codec C, int W>() {
        attendPrefill<C, W><<<blocks, kLanes, 0, stream>>>(layer.section, layer.tables, layer.heads, work, Q, out, layer.scale);
    });
}
} // namespace llaminar2::cuda::paged
