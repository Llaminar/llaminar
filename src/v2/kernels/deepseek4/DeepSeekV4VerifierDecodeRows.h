/**
 * @file DeepSeekV4VerifierDecodeRows.h
 * @brief Device operands of one target layer whose verifier rows run as ordinary decode rows on the committed attention state.
 *
 * Unlike the grouped verifier operands (DeepSeekV4VerifierSparseAttention.h and its neighbours) nothing here is tentative: every row
 * writes the ring, the pools and the carries of the layer as a decode step does, and DeepSeekV4VerifierUndo.h restores what rows that
 * are not committed replaced. For rows of different requests all committed addresses are null: their state is that of their seats
 * (PreAttentionSeats). Activations are [rows, width] banks; row r of each belongs to the row at position positions[r].
 */
#pragma once

#include "DeepSeekV4Kernels.h"

namespace llaminar2::deepseek4
{
/** @brief One compressor of the layer: projections of the rows and the committed carry that the rows update. */
struct DeepSeekV4CUDADecodeRowsCarry
{
    CompressorGeometry geometry;
    float epsilon;
    RopePolicy rope;
    float *projectedKV, *projectedScore; ///< [rows, projectionWidth]
    const float *ape, *gain;
    float *stateKV, *stateScore;         ///< Committed [stateRows, projectionWidth].
    std::uint8_t *pool;                  ///< Committed packed pool of this stream.
};

/** @brief Shortlist operands of a layer with compressed sparse attention. */
struct DeepSeekV4CUDADecodeRowsIndex
{
    int heads, topK, contextLimit;
    PackedIndexerKeyFormat format;
    float weightScale;
    const float *query, *weights; ///< [rows, heads, headDim] and [rows, heads]
    float *scores;                ///< [rows, contextLimit / 4]
    std::int32_t *selected;       ///< [rows, topK]
};

/** @brief All attention operands of the layer. */
struct DeepSeekV4CUDAVerifierDecodeRows
{
    int rows, contextLimit, window, heads, ratio;
    PackedKVEntryFormat format;
    float scale;
    RopePolicy rope;
    const float *query, *currentKeys, *sinks;
    std::uint8_t *ring;      ///< Committed raw window ring.
    float *output, *partial; ///< [rows, heads, headDim] and the split summaries of every row.
    bool attentionCarry, indexerCarry, index;
    DeepSeekV4CUDADecodeRowsCarry attention, indexer; ///< Valid when the flag before is set.
    DeepSeekV4CUDADecodeRowsIndex shortlist;
};
} // namespace llaminar2::deepseek4
