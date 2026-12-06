/**
 * @file DeepSeekV4VerifierIndexer.h
 * @brief Allocation-free CPU Lightning Indexer for one exact grouped target leaf.
 *
 * CPU workers read original packed indexer records through the same causal
 * frame as sparse attention. Each row's admitted top-k heap is proportional
 * to selected slots, not the context capacity or the number of visible keys.
 */
#pragma once

#include "DeepSeekV4VerifierSparseAttention.h"
#include "DeepSeekV4VerifierScratchGeometry.h"

namespace llaminar2::deepseek4
{
/** @brief Original query/weight parameters and exclusive retained per-row selector workspace. */
struct DeepSeekV4CPUVerifierIndexer
{
    DeepSeekV4VerifierFrame frame;
    int heads;
    PackedIndexerKeyFormat format;
    int topK;
    float weightScale;
    std::span<const float> queries;          ///< [rows, heads, D], original rotated FP4-QAT inputs.
    std::span<const float> weights;          ///< [rows, heads], original score projection.
    DeepSeekV4VerifierPackedKeys pool;        ///< Visible original/pending indexer keys for CSA ratio 4.
    std::span<float> topScores;              ///< [rows, topK], transient bounded heap keys; not a full score buffer.
    std::span<std::int32_t> selected;         ///< [rows, topK], ascending selected original block IDs, trailing -1.
};

/**
 * @brief Select the exact ordinary-decoder CSA set for all rows, never reading an uncompleted block.
 * @param args Live read views and exclusive, fixed-stride scratch/outputs on the CPU participant.
 * @details Original block IDs break exact ties; float score order and decoded numerics are shared
 * with the original CPU decoder. No full-history score scratch or heap allocation is used.
 */
void runCPUDeepSeekV4VerifierIndexer(const DeepSeekV4CPUVerifierIndexer &args);
/** @brief Native CUDA indexer views on tentative and original causal packed roots. */
struct DeepSeekV4CUDAVerifierIndexer
{
    int rows;                     ///< Actual verifier input rows of the retained leaf.
    int contextLimit;             ///< Admitted request context and score-stride authority.
    int heads;                    ///< Original local query heads, not rounded work.
    PackedIndexerKeyFormat format; ///< Original MXFP4 indexer record.
    int topK;                     ///< Original CSA output stride, independent of live count.
    float weightScale;
    const std::int32_t *originalFrontier; ///< Read-only until the parent publishes the accepted prefix.
    const float *query;           ///< [rows, heads, D], original rotated FP4-QAT inputs.
    const float *weights;         ///< [rows, heads], original score projection.
    const std::uint8_t *pool;    ///< Original committed indexer pool.
    const std::uint8_t *pendingPool; ///< Newly completed records beginning at floor(frontier/4).
    float *scores;                ///< [rows, floor(contextLimit/4)] scratch; only visible scores are written.
    std::int32_t *selected;       ///< [rows, topK], only the live ascending block-ID prefix is written.
    std::int32_t *scoreOffsets;   ///< [rows + 1] compact device score tile schedule, not a live frontier.
};

/**
 * @brief Record exact live CUDA score CTAs and original stable radix selection.
 * @param args Original local inputs and disjoint admitted workspace.
 * @param exactStream Non-null non-default stream of the owning native CUDA capture.
 * @details Score and selection launch geometry is device-selected. Empty
 * rows submit neither score nor selection CTAs; inactive output bytes are
 * never produced, transmitted, or used by the verifier attention.
 */
void runCUDADeepSeekV4VerifierIndexer(const DeepSeekV4CUDAVerifierIndexer &args, void *exactStream);
} // namespace llaminar2::deepseek4
