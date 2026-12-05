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
} // namespace llaminar2::deepseek4
