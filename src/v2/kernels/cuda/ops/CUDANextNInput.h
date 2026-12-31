/**
 * @file CUDANextNInput.h
 * @brief Device row selection and joint input of the learned DeepSeek-V4 NextN layer.
 *
 * A committed append and a proposal step share the join: a row pairs the target
 * residual at position p with the token at p + 1. Row selection reads only
 * device-owned counts. Every grid covers live rows; an empty append launches no
 * arithmetic at all.
 */
#pragma once

#include "CUDADSparkDraftInput.h"
#include "kernels/cuda/deepseek4/CUDADeepSeekV4CountedLaunches.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::deepseek4
{
/** @brief Compact row list written by one publisher and read by the following stages. */
struct CUDANextNRows
{
    std::int32_t *counts = nullptr;    ///< [2] live rows, and live rows times residual streams.
    std::int32_t *tokens = nullptr;    ///< [capacity] token joined into each row.
    std::int32_t *positions = nullptr; ///< [capacity] row position p.
    std::int32_t *residuals = nullptr; ///< [capacity] source row of the residual, or -1 for the carried one.
};

/** @brief Newly committed target rows, still in their original full-chunk coordinates. */
struct CUDANextNCommittedSource
{
    const std::int32_t *count = nullptr;     ///< Committed target rows of this chunk or transaction.
    const std::int32_t *tokens = nullptr;    ///< [capacity] target input tokens.
    const std::int32_t *positions = nullptr; ///< [capacity] target positions.
    int capacity = 0, window = 0, contextLimit = 0, vocab = 0;
};

/**
 * @brief Select the rows completed by newly committed tokens, at most one window of them.
 * @details The row before the first token of the sequence does not exist and is dropped here.
 */
void recordCUDANextNCommittedRows(const CUDANextNCommittedSource &source, CUDANextNRows rows, int hc, void *exactStream);

/** @brief Controller words of one proposal step; `step` is fixed per captured graph. */
struct CUDANextNStepSource
{
    const std::int32_t *frontier = nullptr, *anchor = nullptr, *proposals = nullptr;
    int step = 0, contextLimit = 0, vocab = 0;
};

/** @brief Publish the single row of a proposal step. Step zero selects the carried residual. */
void recordCUDANextNStepRow(const CUDANextNStepSource &source, CUDANextNRows rows, int hc, void *exactStream);

/** @brief Immutable operands of the normalized joint input. */
struct CUDANextNJoin
{
    CUDANextNRows rows;
    int capacity = 0;                      ///< Admitted rows of every output.
    bool counted = false;                  ///< Live rows come from rows.counts; otherwise exactly `capacity` rows run.
    int hidden = 0, hc = 0, vocab = 0;
    float normEps = 0.f;
    const void *embeddingSource = nullptr; ///< The target's own table.
    TensorType sourceType = TensorType::FP32;
    NativeEmbeddingLayout packedLayout;
    NativeEmbeddingIQTables tables;
    const float *leading = nullptr;        ///< [hc, hidden] carried residual, selected by row index -1.
    const float *residuals = nullptr;      ///< [.., hc, hidden] residuals selected by the other indices.
    const float *embeddingGain = nullptr, *hiddenGain = nullptr;
    float *output = nullptr;               ///< [capacity * hc, 2 * hidden].
};

/**
 * @brief Record [normalized embedding | normalized residual stream], one CTA per live row and stream.
 * @param chain Takes the counted launches instead of the stream. Its owner records them together, in order.
 */
void recordCUDANextNJoin(const CUDANextNJoin &join, void *exactStream, CUDACountedLaunches *chain = nullptr);

/** @brief Copy residual `*count - 1` into the carry after the append consumed the previous one. @p chain as for the join. */
void recordCUDANextNCarry(const std::int32_t *count, int capacity, const float *residuals, float *carry,
    std::size_t width, void *exactStream, CUDACountedLaunches *chain = nullptr);

/** @brief Copy the committed ring into the proposal ring, so proposals never write committed records. */
void recordCUDANextNRingCopy(const void *ring, void *pending, std::size_t bytes, void *exactStream);

/**
 * @brief Copy one serving seat's committed ring (plus trailing carry) into the scratch ring and proposal ring.
 * @param rings Base pointer to contiguous per-seat rings, each @p ringBytes bytes.
 * @param seat Device pointer to the active seat index.
 * @param ringBytes Stride between consecutive seat rings (stageBytes + carryBytes).
 * @param ringOut Scratch full ring receiving @p ringBytes.
 * @param pendingOut Optional scratch proposal ring receiving the leading @p stageBytes (may be null).
 * @param stageBytes Leading packed-record bytes copied into @p pendingOut.
 */
void recordCUDANextNSeatRingCopy(const void *rings, const std::uint32_t *seat, std::size_t ringBytes,
    void *ringOut, void *pendingOut, std::size_t stageBytes, void *exactStream,
    const std::int32_t *liveCount = nullptr);

/** @brief Write the updated scratch ring (plus trailing carry) back into the active serving seat's slot.
 *  When @p liveCount is non-null and <= 0, the store is skipped so inactive slices never touch any seat. */
void recordCUDANextNSeatRingStore(const void *ringIn, std::size_t ringBytes,
    void *rings, const std::uint32_t *seat, void *exactStream, const std::int32_t *liveCount = nullptr);

/** @brief Device outputs describing one accepted request extracted from a serving decode window. */
struct CUDANextNServingSlice
{
    std::int32_t *count = nullptr;     ///< [1] Accepted rows for this request (0 if request >= settled).
    std::int32_t *tokens = nullptr;    ///< [width] Accepted token IDs.
    std::int32_t *positions = nullptr; ///< [width] Accepted positions.
    std::uint32_t *seat = nullptr;     ///< [1] Serving seat index for this request.
    float *residuals = nullptr;        ///< [width * hcWidth] Accepted 4-stream residuals.
};

/**
 * @brief Extract request @p requestIndex's accepted rows from a serving decode window into scratch.
 * @details Sets *slice.count = 0 when @p requestIndex >= *settledCount so downstream counted launches skip cleanly.
 */
void recordCUDANextNServingSlice(const std::uint32_t *settledCount, const std::uint32_t *settleRow,
    const std::uint32_t *settleSeat, const std::uint32_t *settleWidth, const std::uint32_t *windowPositions,
    const std::int32_t *windowTokens, const float *windowResiduals, std::uint32_t requestIndex,
    int maxWidth, int totalRows, std::size_t hcWidth, CUDANextNServingSlice out, void *exactStream);

/** @brief One greedy proposal and its acceptance estimate. */
struct CUDANextNProposal
{
    int step = 0, vocab = 0, supportStride = 0;
    const float *logits = nullptr;         ///< [vocab].
    const std::int32_t *winner = nullptr;  ///< Deterministic argmax of the same row.
    const float *winnerLogit = nullptr;
    float *partials = nullptr;             ///< [partialCount()] ordered partial sums.
    std::int32_t *support = nullptr, *proposals = nullptr;
    float *probability = nullptr, *confidence = nullptr;

    static constexpr int kColumnsPerPartial = 2048;
    /** @return Fixed-order partial sums over the vocabulary. */
    [[nodiscard]] constexpr int partialCount() const noexcept { return (vocab + kColumnsPerPartial - 1) / kColumnsPerPartial; }
};

/**
 * @brief Publish the argmax as a point mass, and the log-odds of its softmax probability as confidence.
 * @details The confidence is known before any sampled value of this position, so the
 * adaptive depth may use it without biasing the target law.
 */
void recordCUDANextNProposal(const CUDANextNProposal &proposal, void *exactStream);
} // namespace llaminar2::deepseek4
