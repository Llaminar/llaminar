/**
 * @file CUDADeepSeekV4DraftHead.h
 * @brief Eight-bit copy of a drafter's own share of the vocabulary head.
 *
 * Reading the BF16 matrix is what a draft head costs, so half the bytes take about half the time (H100 NVL, 64,640 columns of 4,096 values: 92 us instead of about
 * 165). A draft may be approximate: its tokens are only proposals, and the target verifies each of them with its exact head. The probabilities that sampling and the
 * automatic depth use come from the same logits as the proposals, so they describe the drafter that really ran.
 *
 * A column is `width` signed bytes in blocks of 32 values. A block has one FP16 scale, its largest magnitude / 127 times kScaleUnit. A logit is one FP32 chain of fused
 * steps over the blocks in ascending order: exact integer dot times the product of both scales.
 *
 * Tensor cores compute the dots of 16 columns with up to eight rows at once. The bytes lie in the order of their operands: 512 bytes per block of a group of 16
 * columns, 16 for each lane; then come the scales, 128 bytes for four blocks of a group. The last group is filled up with zero columns.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <span>

namespace llaminar2::deepseek4
{
/** @brief The columns [first, first + columns) of the head. Storage belongs to the caller. */
struct CUDADraftHeadPlane
{
    static constexpr int kBlock = 32, kMaxWidth = 4096, kMaxRows = 8; ///< Rows of one record().
    static constexpr int kGroup = 16; ///< Columns of one tensor-core product.
    static constexpr int kResidents = 2; ///< Blocks per processor of record().
    static constexpr float kScaleUnit = 1024.f; ///< Keeps the scales of ordinary weights in the normal range of FP16.
    const std::int8_t *codes = nullptr;         ///< [groups, width / 32, 32 lanes, 16], aligned to 16 bytes.
    const std::uint16_t *scales = nullptr;      ///< [groups, width / 128, 8 pairs of columns, 4 blocks, 2].
    int first = 0, columns = 0, width = 0;

    [[nodiscard]] static constexpr bool admits(int width) noexcept { return width > 0 && width <= kMaxWidth && width % 256 == 0; }
    /** @return Whether encode() accepts the width. A matrix wider than a held row is projected in two halves, see CUDANextNStepEntry.h. */
    [[nodiscard]] static constexpr bool encodes(int width) noexcept { return width > 0 && width <= 2 * kMaxWidth && width % 256 == 0; }
    [[nodiscard]] static constexpr int groups(int columns) noexcept { return (columns + kGroup - 1) / kGroup; }
    [[nodiscard]] static constexpr std::size_t bytes(int columns, int width) noexcept
    {
        return static_cast<std::size_t>(groups(columns)) * kGroup * (static_cast<std::size_t>(width) + static_cast<std::size_t>(width / kBlock) * sizeof(std::uint16_t));
    }
    /**
     * @brief Encode columns of a BF16 matrix on @p stream. Cold: never inside a captured graph.
     * @param weights [vocab, width] BF16 matrix on the device of the current context.
     * @param storage bytes(columns, width) bytes on that device, aligned to 16. Written completely.
     * @throws std::invalid_argument For a width that encodes() refuses or foreign storage. @throws std::runtime_error When the launch fails.
     */
    [[nodiscard]] static CUDADraftHeadPlane encode(const std::uint16_t *weights, int first, int columns, int width, std::span<std::byte> storage, void *stream);
    /**
     * @brief Record one launch that projects @p rows rows at once; the matrix is read once for all of them.
     * @param hidden [rows, width]. @param logits [rows, columns], dense: only the own columns.
     * @param processors Streaming multiprocessors of the device.
     * @throws std::invalid_argument For incomplete operands. @throws std::runtime_error When the launch is refused.
     */
    void record(const float *hidden, int rows, float *logits, int processors, void *stream) const;
    /** @brief Batched projection for @p requests requests x @p proposals rows (strided by @p blockStride in @p hidden, dense [requests*proposals, columns] in @p logits). */
    void recordBatch(const float *hidden, int requests, int proposals, int blockStride, float *logits, int processors, void *stream) const;
};
} // namespace llaminar2::deepseek4
