/**
 * @file CUDADeepSeekV4DSparkCommittedSuffix.h
 * @brief Publish the actual packed CUDA draft context directly from the original prefill suffix.
 *
 * The original prefill count and positions remain authoritative. The host
 * authenticates physical spans but never reads a count, coordinate or vector.
 */
#pragma once

#include "CUDADeepSeekV4CountedLaunches.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <cstdint>
#include <span>

namespace llaminar2::deepseek4
{
/** @brief Whose ring the rows go to when a serving session keeps one for each of its requests. */
struct DSparkCommittedSeats
{
    const std::uint32_t *seat = nullptr; ///< Device words. Null: there is one ring.
    int count = 1;                       ///< Rings that lie one behind the other in each ring span.
    bool eachRow = false;                ///< A word for each row, which can belong to different requests. Else one word for all rows.
};

/** @brief Pre-capture view of the original count, positions and immutable suffix geometry. */
struct DSparkCommittedSuffixSource
{
    const std::int32_t *liveRows; ///< Exact original full-chunk count, including rows not kept.
    const std::int32_t *targetPositions; ///< Original absolute positions, indexed in that full chunk.
    int capacity;                       ///< Physical bound admitted for the original chunk.
    int window;                         ///< Draft ring capacity; retained row pitch is min(capacity, window).
    int contextLimit;                   ///< Admitted absolute coordinate bound of the draft ring.
    DSparkCommittedSeats seats{};
};

/**
 * @brief Record only the ordinary FP32 RMS norm of the live packed FC suffix.
 * @param source Exact original count/positions and admitted physical geometry.
 * @param gain Original immutable FC gain, one value per projected column.
 * @param projected Exact packed-FC arena span; normalization is in place.
 * @param eps Original learned context norm epsilon.
 * @param exactStream Non-null original capturing stream after the FC producer.
 * @param chain Takes the counted launches instead of the stream. Its owner records them together, in order.
 * @throws std::invalid_argument For foreign, aliased or inconsistent operands.
 */
void recordCUDADeepSeekV4DSparkCommittedFCNorm(DSparkCommittedSuffixSource source, std::span<const float> gain,
    std::span<float> projected, float eps, void *exactStream, CUDACountedLaunches *chain = nullptr);

/** @brief Rows of a counted projection. The live suffix has min(count, pitch) rows and begins at row zero. */
struct DSparkCommittedRows
{
    const std::int32_t *live; ///< Device word with the count.
    int capacity;             ///< Largest valid count.
    int pitch;                ///< Rows that input and output hold.
};

/** Rows of one group with equal leading elements: the residual streams of one NextN row behind its embedding. */
inline constexpr int kDSparkForkedRows = 4;

/** @brief One BF16 matrix of the committed context, whole and in its original representation. */
struct DSparkCommittedBF16Projection
{
    std::span<const std::uint16_t> weights; ///< [columns, reduction].
    std::span<const float> input;           ///< [retained pitch, reduction]; the live suffix begins at row zero.
    std::span<float> output;                ///< [retained pitch, columns]; only live rows are written.
    int columns, reduction;                 ///< Multiples of 8 and of 512.
    /** Leading input elements that are equal in each group of kDSparkForkedRows rows, counted from row zero. Their sum is computed once per group. Zero for none. */
    int common = 0;
};

/** Matrices or draft layers that one launch takes at most. */
inline constexpr std::size_t kDSparkCommittedFamily = 4;

/**
 * @brief Record several projections of the same rows as one launch. Each has the bits of a launch of its own.
 * @param chain Takes the counted launches instead of the stream. Its owner records them together, in order.
 * @details A KV matrix alone gives work to 32 blocks, a quarter of the processors of a large card.
 * @throws std::invalid_argument As for one projection, and unless all have one input and one shape.
 */
void recordCUDADeepSeekV4DSparkCommittedBF16(DSparkCommittedRows rows, std::span<const DSparkCommittedBF16Projection> family, void *exactStream,
    CUDACountedLaunches *chain = nullptr);

/**
 * @brief Record the projection of exactly the live suffix rows.
 * @throws std::invalid_argument For another shape, wrong extents, aliased operands or a missing stream.
 * @details A block computes eight columns for up to eight rows from weights that it loads once. The chains of a row do not depend on the
 * other rows, so a row has the same bits in a prefill chunk and among the accepted rows of a transaction.
 */
void recordCUDADeepSeekV4DSparkCommittedBF16(DSparkCommittedRows rows, const DSparkCommittedBF16Projection &projection, void *exactStream);

/** @brief Exact committed output interval and the native arithmetic policy of one draft stage. */
struct DSparkCommittedSuffixKVArgs
{
    DSparkCommittedSuffixSource source;
    PackedKVEntryFormat format;         ///< Original FP8/BF16 packed record geometry.
    RopePolicy rope;                    ///< Original draft RoPE, applied at each original absolute coordinate.
    float eps;                          ///< Original draft KV RMS epsilon.
    std::span<const float> gain;         ///< Immutable exact gain of this draft layer.
    std::span<const float> projected;    ///< Final FP32 rows or canonical ordered FP32 planes at the retained pitch.
    int projectionPlanes;               ///< One finalized plane, or the actual canonical ordered partition count.
    std::span<std::uint8_t> ring;         ///< This stage's exact original packed storage, never tentative rows. With seats, one ring for each.
};

/**
 * @brief Record the fused fold/normalization/RoPE/packing for exactly the live KV suffix.
 * @param args Complete cold extent and operands, on the same native participant.
 * @param exactStream Original capture stream after the projection producer.
 * @throws std::invalid_argument For invalid spans, source geometry or stream.
 * @details If the producer used split K, folding the planes inside this CTA
 * avoids writing and reading an intermediate finalized FP32 row. The original
 * parent joins this stage with its other publication edges before advancing
 * its logical frontier. Zero rows submit no compute CTA.
 */
void recordCUDADeepSeekV4DSparkCommittedSuffixKV(const DSparkCommittedSuffixKVArgs &args, void *exactStream);

/**
 * @brief The same for several draft layers in one launch, with one block per layer and live row.
 * @throws std::invalid_argument As for one layer, and unless all share source, format, RoPE, epsilon and plane count, and no ring overlaps another.
 */
void recordCUDADeepSeekV4DSparkCommittedSuffixKV(std::span<const DSparkCommittedSuffixKVArgs> layers, void *exactStream, CUDACountedLaunches *chain = nullptr);
} // namespace llaminar2::deepseek4
