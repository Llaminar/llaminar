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

namespace llaminar2::cuda::paged
{
/** @brief Summaries of a decode step: parts of all rows x query heads. */
struct SummaryBank
{
    float *sum;     ///< x width, in the stored basis of the codec.
    float *highest; ///< Largest score.
    float *total;   ///< Sum of the weights relative to it; zero for an empty part.
};

/** @brief One attention layer: where its pages are and how its heads are arranged. */
struct Layer
{
    paged_attention::Codec codec;
    paged_attention::Section section;
    paged_attention::CodecTables tables;
    paged_attention::Heads heads;
    float scale; ///< Of a score, before the softmax.
};

/** @return Whether these kernels can run the layer: head width, tables, pages of whole 16-row tiles, and 16-byte rows for the 16-bit codecs. */
bool supported(const Layer &layer);

/** @brief Encode K and V (rows x KV heads x width) into granted pages. A unit is one KV head of one row. */
cudaError_t append(const Layer &layer, const paged_attention::DecodeWork *work, const float *K, const float *V, int blocks, cudaStream_t stream);
cudaError_t append(const Layer &layer, const paged_attention::PrefillWork *work, const float *K, const float *V, int blocks, cudaStream_t stream);

/** @brief Decode, step 1. A unit is one part of one row, for one head group. Q is rows x query heads x width. */
cudaError_t summarize(const Layer &layer, const paged_attention::DecodeWork *work, const float *Q, const SummaryBank &bank, int blocks, cudaStream_t stream);
/** @brief Decode, step 2. A unit is one query head of one row. */
cudaError_t fold(const Layer &layer, const paged_attention::DecodeWork *work, const SummaryBank &bank, float *out, int blocks, cudaStream_t stream);
/** @brief Prefill. A unit is one query head of up to 16 rows. The output has the bytes that decode gives for the same rows. */
cudaError_t attend(const Layer &layer, const paged_attention::PrefillWork *work, const float *Q, float *out, int blocks, cudaStream_t stream);
} // namespace llaminar2::cuda::paged
