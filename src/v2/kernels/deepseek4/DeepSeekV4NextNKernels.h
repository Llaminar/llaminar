/**
 * @file DeepSeekV4NextNKernels.h
 * @brief Operations only the learned NextN layer of DeepSeek-V4 needs.
 *
 * Row p of this layer joins the target residual at position p with the token at
 * p + 1. At target frontier n the committed ring therefore ends with row n - 2,
 * and the residual of n - 1 is carried until its token is committed. Proposal
 * rows live in a separate pending record bank: a rejected proposal can never
 * overwrite a ring slot that a wrapped window still needs.
 */
#pragma once

#include "DeepSeekV4Kernels.h"

#include <span>

namespace llaminar2::deepseek4
{
/** @brief Build [normalized token embedding | normalized residual stream] for every row and stream. */
struct NextNJoinArgs
{
    int rows = 0;                            ///< Exact joined rows.
    int hc = 0, hidden = 0;                  ///< Residual streams and width of one stream.
    float normEps = 0.0f;
    const std::int32_t *positions = nullptr; ///< [rows]; a negative position marks the row before the first token.
    const float *embedding = nullptr;        ///< [rows, hidden] token embeddings.
    const float *leading = nullptr;          ///< [hc, hidden] residual of row 0, or nullptr if `residuals` holds it.
    const float *residuals = nullptr;        ///< [rows or rows - 1, hc, hidden] remaining residuals in row order.
    const float *embeddingGain = nullptr, *hiddenGain = nullptr; ///< [hidden] RMS gains.
    float *output = nullptr;                 ///< [rows * hc, 2 * hidden]; the row before the first token repeats its embedding.
};

/** @brief Fill the joint projection input; the same arithmetic serves committed and proposed rows. */
void runCPUDeepSeekV4NextNJoin(const NextNJoinArgs &args);

/** @brief Pack committed rows into the ring, skipping the row before the first token. */
struct NextNStoreArgs
{
    int rows = 0, window = 0;
    PackedKVEntryFormat format;
    const std::int32_t *positions = nullptr; ///< [rows] contiguous row positions, at most `window` of them.
    const float *latent = nullptr;           ///< [rows, headDim] normalized, rotated keys.
    std::uint8_t *ring = nullptr;            ///< [window] packed records.
};

/** @brief Publish committed rows only; the caller joins this with the target banks before the frontier moves. */
void runCPUDeepSeekV4NextNStore(const NextNStoreArgs &args);

/** @brief One causal proposal query over the committed window, earlier proposals and its own key. */
struct NextNAttentionArgs
{
    int heads = 0, window = 0;
    PackedKVEntryFormat format;
    float scale = 1.0f;
    RopePolicy rope;
    int position = 0;                        ///< Row position of this proposal step.
    int step = 0;                            ///< Earlier proposals of this transaction; their records are pending.
    const float *query = nullptr;            ///< [heads, headDim] rotated query.
    const float *key = nullptr;              ///< [headDim] this row's quantized key.
    const std::uint8_t *ring = nullptr;      ///< Committed packed records, read only.
    std::uint8_t *pending = nullptr;         ///< Proposal records; slot `step` is written, earlier slots are read.
    const float *sinks = nullptr;            ///< [heads] sink logits.
    float *output = nullptr;                 ///< [heads, headDim].
    DeepSeekV4AttentionArithmetic arithmetic = DeepSeekV4AttentionArithmetic::FixedFP32;
};

/**
 * @brief Evaluate one proposal row in chronological key order and retain its record for the next step.
 * @param args Exact immutable context and distinct outputs.
 * @param decoded Scratch for at most window - 1 decoded keys.
 */
void runCPUDeepSeekV4NextNAttention(const NextNAttentionArgs &args, std::span<float> decoded);
} // namespace llaminar2::deepseek4
