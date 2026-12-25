/**
 * @file CUDAPagedAttention.cu
 * @brief Choose the compiled kernel for a codec and a head width.
 */
#include "kernels/cuda/paged/CUDAPagedAttention.h"
#include "kernels/cuda/paged/CUDAPagedAttentionKernels.cuh"
#include "kernels/cuda/paged/CUDAPagedKVAppend.cuh"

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
} // namespace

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
