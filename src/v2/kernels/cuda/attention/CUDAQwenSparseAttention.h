/**
 * @file CUDAQwenSparseAttention.h
 * @brief Explicit-stream CUDA launch boundary for retained Qwen sparse graphs.
 *
 * Bindings refer to persistent arena/cache storage. Launchers perform no
 * allocation, transfer, synchronization, or host inspection of replay counts.
 */
#pragma once
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include <cuda_runtime.h>
namespace llaminar2::qwen4exp
{
/** @brief Enqueue complete sparse-indexer preparation and deterministic selection.
 * @param params Persistent device bindings and immutable admitted geometry.
 * @param stream Exact non-default CUDA producer/consumer stream.
 * @throws std::invalid_argument For invalid bindings/stream; std::runtime_error on native launch failure.
 */
void cudaQwenSparseIndexer(const QwenSparseIndexer &params, cudaStream_t stream);
/**
 * @brief Single-launch fused ProvenNoRanking (`v <= 2051`) pool preparation + identity selection.
 * @param params Persistent device bindings with `query_demand == ProvenNoRanking`.
 * @param stream Exact non-default CUDA producer/consumer stream.
 * @throws std::invalid_argument For non-ProvenNoRanking policy, invalid bindings, or default stream.
 */
void cudaQwenSparseIndexerProvenNoRankingFused(const QwenSparseIndexer &params, cudaStream_t stream);
/**
 * @brief Select immutable stored FP32 scores with an explicit private candidate.
 * @param params Original device replay, admitted score/output banks and selection policy.
 * @param stream Exact non-default producer/consumer stream, retained by the caller.
 * @throws std::invalid_argument For invalid policy, bounds, aliases or stream.
 * @throws std::runtime_error For an immediate native launch failure.
 * @details No host value access, allocation, score arithmetic or synchronization.
 */
void cudaQwenSparseSelectPools(const QwenSparseIndexer &params, cudaStream_t stream);
/** @brief Enqueue native selected-KV attention on its exact producer/consumer stream.
 * @param params Native device banks, canonical mapping, and exclusive fixed-partition scratch.
 * @param stream Exact non-default CUDA producer/consumer stream.
 * @throws std::invalid_argument For invalid bindings/stream; std::runtime_error on native launch failure.
 */
void cudaQwenSparseAttention(const QwenSparseAttention &params, cudaStream_t stream);
/** @brief Enqueue native Q8_1 selected-KV partition tiles only (without reducer) for fused Post-Attention megakernels. */
void cudaQwenSparseQ81TilesOnly(const QwenSparseAttention &params, cudaStream_t stream);
/** @brief Enqueue native FP16 tiled selected-KV attention (8-part or 33-part) with FP32 online totals.
 * @param params Native FP16 KV bindings, sealed arithmetic program, and exclusive partial scratch.
 * @param stream Exact non-default CUDA producer/consumer stream.
 * @throws std::invalid_argument For invalid bindings/alignment/stream; std::runtime_error on launch failure.
 */
void cudaQwenSparseFP16Attention(const QwenSparseAttention &params, cudaStream_t stream);
/**
 * @brief Bit-exact 12-head shared-KV virtual-33 attention (`2x` fewer KV reads at TP1/TP2, 0 diff bits).
 * @param params Post-RoPE native FP16 KV bindings with `TileFP16WithFP32Totals33` program.
 * @param stream Exact non-default CUDA producer/consumer stream.
 */
void cudaQwenSparseFP16AttentionG12(const QwenSparseAttention &params, cudaStream_t stream);
/** @brief Enqueue only the FP16 tiled producer kernel (for fusion with RetainedQSAPostAttention).
 * @param params Native FP16 KV bindings, sealed arithmetic program, and exclusive partial scratch.
 * @param stream Exact non-default CUDA producer/consumer stream.
 */
void cudaQwenSparseFP16TilesOnly(const QwenSparseAttention &params, cudaStream_t stream);
/** @brief Tree-masked FP16 tiled producer kernel (gating speculative KV rows by ancestor_mask[row]).
 * @param params Native FP16 KV bindings, sealed arithmetic program, and exclusive partial scratch.
 * @param spec_ancestor_mask Optional device array `[row_capacity]` of 16-bit ancestor bitmasks (nullptr = chain).
 * @param stream Exact non-default CUDA producer/consumer stream.
 */
void cudaQwenSparseFP16TilesOnlyTree(
    const QwenSparseAttention &params,
    const std::uint16_t *spec_ancestor_mask,
    cudaStream_t stream);
/** @brief Tree-masked FP16 tiled sparse attention (tiles + reduction). */
void cudaQwenSparseFP16AttentionTree(
    const QwenSparseAttention &params,
    const std::uint16_t *spec_ancestor_mask,
    cudaStream_t stream);
/** @brief Enqueue accepted raw-tail publication without changing the canonical frontier.
 * @param params Device-owned acceptance decision and persistent partial-key publication.
 * @param stream Exact non-default CUDA producer/consumer stream.
 * @throws std::invalid_argument For invalid bindings/stream; std::runtime_error on native launch failure.
 */
void cudaQwenSparseCommitPartial(const QwenSparsePartialCommit &params, cudaStream_t stream);
/**
 * @brief Populate Phase 2A Q8 screening records for a contiguous range of already-prepared FP32 pools.
 * @param pooled_keys Device pointer to prepared FP32 pooled index keys `[block_capacity, 128]`.
 * @param pooled_keys_q8 Device pointer to destination `QwenSparsePoolQ8Record` bank `[block_capacity]`.
 * @param first_block First complete pool index to quantize (`>= 0`).
 * @param block_count Number of complete pools to quantize (`>= 0`; 0 is a no-op).
 * @param stream Exact non-default CUDA stream.
 */
void cudaQwenSparseQuantizePoolsRange(
    const float *pooled_keys,
    QwenSparsePoolQ8Record *pooled_keys_q8,
    int first_block,
    int block_count,
    cudaStream_t stream);
/**
 * @brief Diagnostic helper: run only Track 76 query preparation and BF16 interval screening into `params.scores`.
 * @details Used by enclosure-soundness tests and ambiguity telemetry benchmarks; writes packed
 * `(safe_hi << 16) | lo16` BF16 intervals into `params.scores` without invoking refinement or selection.
 */
void cudaQwenSparseScreenIntervalsOnly(const QwenSparseIndexer &params, cudaStream_t stream);
}
