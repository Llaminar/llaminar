/**
 * @file ROCmQwenSparseAttention.h
 * @brief Explicit-stream HIP launch boundary for retained Qwen sparse graphs.
 *
 * Bindings refer to persistent arena/cache storage. Launchers perform no
 * allocation, transfer, synchronization, or host inspection of replay counts.
 */
#pragma once
#include "kernels/qwen4exp/QwenSparseAttention.h"
#include <hip/hip_runtime.h>
namespace llaminar2::qwen4exp
{
/** @brief Enqueue complete sparse-indexer preparation and deterministic selection.
 * @param params Persistent device bindings and immutable admitted geometry.
 * @param stream Exact non-default HIP producer/consumer stream.
 * @throws std::invalid_argument For invalid bindings/stream; std::runtime_error on native launch failure.
 */
void rocmQwenSparseIndexer(const QwenSparseIndexer &params, hipStream_t stream);
/**
 * @brief Single-launch fused ProvenNoRanking (`v <= 2051`) pool preparation + identity selection.
 * @param params Persistent device bindings with `query_demand == ProvenNoRanking`.
 * @param stream Exact non-default HIP producer/consumer stream.
 * @details Executes `preparePoolBlock` and identity token emission (`output[t] = t`, `selected_count`)
 * in parallel across disjoint 128-thread CTAs with 512 B LDS (eliminating the second launch and 42 KiB
 * LDS reservation of `selectPoolsBounded<1024,1024>` while preserving 0 differing output bits).
 */
void rocmQwenSparseIndexerProvenNoRankingFused(const QwenSparseIndexer &params, hipStream_t stream);
/**
 * @brief Select immutable stored FP32 scores with an explicit private candidate.
 * @param params Original device replay, admitted score/output banks and selection policy.
 * @param stream Exact non-default producer/consumer stream, retained by the caller.
 * @throws std::invalid_argument For invalid policy, bounds, aliases or stream.
 * @throws std::runtime_error For an immediate native launch failure.
 * @details No host value access, allocation, score arithmetic or synchronization.
 */
void rocmQwenSparseSelectPools(const QwenSparseIndexer &params, hipStream_t stream);
/** @brief Enqueue native selected-KV attention on its exact producer/consumer stream.
 * @param params Native device banks, canonical mapping, and exclusive fixed-partition scratch.
 * @param stream Exact non-default HIP producer/consumer stream.
 * @throws std::invalid_argument For invalid bindings/stream; std::runtime_error on native launch failure.
 */
void rocmQwenSparseAttention(const QwenSparseAttention &params, hipStream_t stream);
/**
 * @brief Explicit experimental FP16 tiled attention with FP32 online totals.
 * @param params Native FP16 banks and the sealed eight- or33-partition arena binding.
 * @param stream Exact non-default HIP stream ordering all borrowed storage.
 * @pre Canonical graph admission or the owning native fixture proves naturally
 * aligned storage for row_capacity*query_heads*program_parts partial records.
 * This raw native boundary receives a pointer, not its byte extent; it checks
 * scratch presence while its caller owns the checked program-specific capacity.
 * @throws std::invalid_argument For non-FP16 banks, invalid vector alignment,
 * unsupported rotary width, missing scratch or invalid stream/bindings.
 * @throws std::runtime_error For an immediate native launch failure.
 * @details This entry never substitutes another policy. It admits post-RoPE
 * FP16 keys or the declared64-coordinate pre-RoPE policy, and shares selected
 * KV across four (eight parts) or six (33 parts) global query heads.
 * Each program preserves its arithmetic across serial/grouped rows; graph setup
 * selects the phase program and admits its exact scratch. Default serving is unchanged.
 */
void rocmQwenSparseFP16Attention(const QwenSparseAttention &params, hipStream_t stream);
/** @brief Enqueue only the FP16 tiled producer kernel (for fusion with RetainedQSAPostAttention).
 * @param params Native FP16 KV bindings, sealed arithmetic program, and exclusive partial scratch.
 * @param stream Exact non-default HIP producer/consumer stream.
 */
void rocmQwenSparseFP16TilesOnly(const QwenSparseAttention &params, hipStream_t stream);
/**
 * @brief Production virtual-33 post-rotary FP16 attention sharing KV across full 12-head groups.
 * @details Preserves 0-diff-bit parity on `gpu_partials`, `observations`, and `output` against
 * `rocmQwenSparseAttention` and serial M=1 replay while halving CTA count and HBM2 KV traffic
 * for TP1/TP2 grouped verification (`row_capacity >= 2` and any KV owner with `> 6` owned Q heads).
 */
void rocmQwenSparseFP16AttentionG12(const QwenSparseAttention &params, hipStream_t stream);
/** @brief Enqueue accepted raw-tail publication without changing the canonical frontier.
 * @param params Device-owned acceptance decision and persistent partial-key publication.
 * @param stream Exact non-default HIP producer/consumer stream.
 * @throws std::invalid_argument For invalid bindings/stream; std::runtime_error on native launch failure.
 */
void rocmQwenSparseCommitPartial(const QwenSparsePartialCommit &params, hipStream_t stream);
/** @brief Enqueue a batch of accepted raw-tail publications across QSA layers in minimal launches. */
void rocmQwenSparseCommitPartialBatched(const QwenSparsePartialCommit *params, std::size_t count, hipStream_t stream);
/**
 * @brief Re-quantize a contiguous range of existing FP32 pooled keys into 136 B Q8 screening records.
 * @param pooled_keys Device FP32 pooled key bank `[block_capacity, 128]`.
 * @param pooled_keys_q8 Device Q8 screening sidecar `[block_capacity]`.
 * @param first_block First complete pool block index to quantize (`>= 0`).
 * @param block_count Number of contiguous complete pool blocks to quantize (`>= 0`).
 * @param stream Exact non-default HIP producer/consumer stream.
 * @details Bit-identical to inline emission inside `preparePoolBlock`; used during
 * prefix-cache archive restore so restored prefixes immediately carry valid Track 50 bounds.
 */
void rocmQwenSparseQuantizePoolsRange(
    const float *pooled_keys, QwenSparsePoolQ8Record *pooled_keys_q8,
    int first_block, int block_count, hipStream_t stream);
/**
 * @brief Diagnostic helper: run only Track 76 query preparation and BF16 interval screening into `params.scores`.
 * @details Used by enclosure-soundness tests and ambiguity telemetry benchmarks; writes packed
 * `(safe_hi << 16) | lo16` BF16 intervals into `params.scores` without invoking refinement or selection.
 */
void rocmQwenSparseScreenIntervalsOnly(const QwenSparseIndexer &params, hipStream_t stream);
}
