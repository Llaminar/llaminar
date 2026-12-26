/**
 * @file CUDAPagedAttention.h
 * @brief Launch append and attention over the page pool.
 *
 * Live work is device data. The block counts here are the launch sizes at capture; the
 * controller of a captured step replaces them with the live number of units. Nothing here allocates,
 * copies or waits.
 */
#pragma once

#include "kernels/common/PagedAttentionGeometry.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <memory>

namespace llaminar2 { struct CUDASharedDeferredKernelGroup; struct CUDACapturedKernelWork; }

namespace llaminar2::cuda::paged
{
using paged_attention::Layer;
using paged_attention::SummaryBank;

/** @return Whether these kernels can run the layer: head width, tables, pages of whole 16-row tiles, and 16-byte rows for the 16-bit codecs. */
bool supported(const Layer &layer);

/** @brief Encode K and V (rows x KV heads x width) into granted pages. A unit is one KV head of one row. */
cudaError_t append(const Layer &layer, const paged_attention::DecodeWork *work, const float *K, const float *V, int blocks, cudaStream_t stream);
cudaError_t append(const Layer &layer, const paged_attention::PrefillWork *work, const float *K, const float *V, int blocks, cudaStream_t stream);

/** @brief Decode, step 1. A unit is one part of one row, for one head group. Q is rows x query heads x width. */
cudaError_t summarize(const Layer &layer, const paged_attention::DecodeWork *work, const float *Q, const SummaryBank &bank, int blocks, cudaStream_t stream);
/**
 * @brief The launches of summarize() in all attention layers of one captured body.
 *
 * How many summaries a step needs follows from the histories of its rows, which only the device knows. One control
 * kernel, recorded with the first layer, sizes the launches of all layers from the same DecodeWork.
 */
class LiveSummaries
{
public:
    /** Layers that one control kernel can serve. */
    static constexpr std::size_t kMostLayers = 32;
    /** @param layers Attention layers of the body. @param groups Head groups of each, the same in all. */
    LiveSummaries(std::size_t layers, int groups, const paged_attention::DecodeWork *work);
    /** @brief Record the launch of the next layer. Its captured grid does not matter; one block is enough. */
    cudaError_t record(const Layer &layer, const float *Q, const SummaryBank &bank, cudaStream_t stream);
    /** @brief Record @p kernel as the launch of the next layer, with one block for each unit. */
    cudaError_t record(const CUDACapturedKernelWork &kernel, cudaStream_t stream);
    /** @return Whether every layer has recorded its launch. */
    bool complete() const noexcept { return recorded_ == layers_; }

private:
    std::shared_ptr<const CUDASharedDeferredKernelGroup> group_;
    std::size_t layers_, recorded_ = 0;
    int groups_;
    const paged_attention::DecodeWork *work_;
};
/** @brief Decode, step 2. A unit is one query head of one row. */
cudaError_t fold(const Layer &layer, const paged_attention::DecodeWork *work, const SummaryBank &bank, float *out, int blocks, cudaStream_t stream);
/** @brief Prefill. A unit is one query head of up to 16 rows. The output has the bytes that decode gives for the same rows. */
cudaError_t attend(const Layer &layer, const paged_attention::PrefillWork *work, const float *Q, float *out, int blocks, cudaStream_t stream);
} // namespace llaminar2::cuda::paged
