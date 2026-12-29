/**
 * @file CUDAPagedQwenSparseAttention.h
 * @brief Paged CUDA Qwen sparse attention (pooling, scoring, deterministic top-512 selection, and selected-token attention).
 *
 * All kernels are capture-safe, zero-stack, zero-spill, and share one fixed 64-token part size left-folded
 * in ascending part order so single decode, batched decode, MTP verifier, and prefill pieces match bit-for-bit.
 */
#pragma once

#include "kernels/common/PagedAttentionGeometry.h"
#include "kernels/qwen4exp/QwenSparseAttention.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace llaminar2::cuda::paged
{
/** @brief Complete device-bound operands for one QSA layer inside a captured GPU serving body. */
struct PagedQSAParams
{
    paged_attention::Layer layer{};
    const paged_attention::DecodeWork *decode = nullptr;  ///< Non-null for decode/verify bodies.
    const paged_attention::PrefillWork *piece = nullptr;  ///< Non-null for prefill piece bodies.
    paged_attention::SummaryBank summaries{};             ///< Decode summaries (at least rows * 33 * query_heads parts).
    int rows = 0;                                         ///< Admitted body row capacity.
    int width = 1;                                        ///< Rows per request in decode (1 for plain decode, >1 for verifier).
    int block_capacity = 0;                               ///< Score row stride = ceil(context / 4).
    const float *Q = nullptr;                             ///< [rows, query_heads, 256] prepared attention queries.
    const float *index_query = nullptr;                   ///< [rows, 512] raw indexer queries.
    const float *raw_keys = nullptr;                      ///< [rows, 128] raw indexer keys.
    const float *query_norm = nullptr;                    ///< [128] FP32 norm gain.
    const float *key_norm = nullptr;                      ///< [128] FP32 norm gain.
    float norm_epsilon = 1e-6f;
    qwen4exp::QwenSparsePowerFrequencies inverse_frequencies{}; ///< Precomputed 1 / theta^(2*pair/64) on host.
    float *partial_keys_bank = nullptr;                   ///< [seats, 4, 128] persistent per-seat incomplete-pool keys.
    float *partial_keys_trace = nullptr;                  ///< Non-null iff width > 1 (verifier): [rows, 128] raw-key trace.
    float *prepared_query = nullptr;                      ///< [rows, 512] scratch.
    float *scores = nullptr;                              ///< [rows, block_capacity] scratch.
    std::int32_t *selected = nullptr;                     ///< [rows, 2051] scratch.
    std::int32_t *selected_count = nullptr;               ///< [rows] scratch.
    float *output = nullptr;                              ///< [rows, query_heads, 256] attention output.
};

/** @return Whether the paged sparse attention kernels support @p layer (head width 256 and sparse index section). */
bool supportedSparse(const paged_attention::Layer &layer);

/** @brief Record pool preparation, scoring, selection, partial-key update/trace, and selected-token attention on @p stream. */
cudaError_t launchPagedQSA(const PagedQSAParams &params, cudaStream_t stream);
} // namespace llaminar2::cuda::paged
