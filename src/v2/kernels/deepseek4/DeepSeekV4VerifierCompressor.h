/**
 * @file DeepSeekV4VerifierCompressor.h
 * @brief Participant-local speculative target compression over disjoint banks.
 *
 * The original per-position projections are already in pending backing.
 * Score preparation and packed pool writes never modify durable state or
 * advance the frontier. The accepted-prefix publisher owns all durable copies.
 */
#pragma once

#include "DeepSeekV4Kernels.h"
#include "DeepSeekV4SpeculativeBankGeometry.h"

#include <span>

namespace llaminar2::deepseek4
{
/** @brief Preallocated CPU read/write views for one exact grouped compressor leaf. */
struct DeepSeekV4CPUVerifierCompressor
{
    DeepSeekV4VerifierFrame frame;
    CompressorGeometry geometry;            ///< Original layer and stream geometry, not a local replacement pool.
    RopePolicy rope;                         ///< Same policy used at pool-block start in ordinary decode.
    float eps;
    std::span<const float> pendingKV;        ///< [rows, width] original grouped KV projection outputs.
    std::span<float> pendingScore;          ///< [rows, width] fresh score projection; leaves score + APE in place.
    std::span<const float> ape;             ///< [ratio, width] immutable positional weights.
    std::span<const float> gain;            ///< [headDim] original compressor RMSNorm gain.
    std::span<const float> committedKV;     ///< [2 * ratio, width] original carry ring, read-only.
    std::span<const float> committedScore;  ///< [2 * ratio, width] original scores with APE, read-only.
    std::span<std::uint8_t> pendingPool;    ///< Exactly the newly completed native records, relative to the leaf base.
};

/**
 * @brief Prepare pending carry scores and synthesize only actually completed native pool rows.
 * @param args Exact views on the original CPU participant, with no mutable durable bank.
 * @details Uses the same channel-wise max, softmax, RMS, RoPE and packing order
 * as ordinary serial decode. Pending KV is never duplicated or modified.
 * The score root must be freshly projected on each execution before this leaf.
 */
void runCPUDeepSeekV4VerifierCompressor(const DeepSeekV4CPUVerifierCompressor &args);
/** @brief Exact retained CUDA producer of one serialized stream's tentative carry and pool. */
struct DeepSeekV4CUDAVerifierCompressor
{
    int rows;                     ///< Exact live target input rows of the retained leaf.
    int contextLimit;             ///< Admitted request context, independent of physical pool capacity.
    CompressorGeometry geometry; ///< Original layer and native stream.
    const std::int32_t *originalFrontier; ///< Read-only controller state, held until parent commit.
    const float *kv;              ///< [rows, width] original pending KV projection; not copied.
    float *score;                 ///< [rows, width] original pending score projection, updated in place with APE.
    const float *ape;             ///< [ratio, width] immutable positional weights.
    const float *stateKV;         ///< [2*ratio, width] original read-only carry KV ring.
    const float *stateScore;      ///< [2*ratio, width] original read-only carry score + APE ring.
    const float *gain;            ///< [headDim] original RMSNorm gain.
    float eps;                    ///< Original RMSNorm epsilon.
    RopePolicy rope;              ///< Original rotation of compressed block positions.
    std::uint8_t *pool;          ///< Pending packed records, rebased to floor(originalFrontier / ratio).
};

/**
 * @brief Record the two original compressor operations without mutating durable state.
 * @param args Exact participant-local roots from the original layer and admitted pending storage.
 * @param exactStream Non-null non-default stream of the owning native CUDA capture.
 * @details The first leaf publishes APE to the live score rows and sizes the
 * dependent pool node to only newly completed records. A zero-record replay
 * executes no pool CTA. Native pooling retains the M=1 channel fold, norm,
 * RoPE and packing sequence. The parent owns durable prefix publication.
 */
void runCUDADeepSeekV4VerifierCompressor(const DeepSeekV4CUDAVerifierCompressor &args, void *exactStream);
} // namespace llaminar2::deepseek4
