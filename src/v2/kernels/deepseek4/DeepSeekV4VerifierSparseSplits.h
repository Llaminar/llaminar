/**
 * @file DeepSeekV4VerifierSparseSplits.h
 * @brief Distinguish original serial tile boundaries from live split launches.
 *
 * The trailing -1 slots of a CSA shortlist still contributed to the ordinary
 * split stride. Repartitioning only the visible keys would change online
 * softmax's FP32 time/order even though its mathematical key set is unchanged.
 */
#pragma once

#include "DeepSeekV4Kernels.h"

#include <limits>
#include <stdexcept>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_DSV4_SPLIT_HD __host__ __device__
#else
#define LLAMINAR_DSV4_SPLIT_HD
#endif

namespace llaminar2::deepseek4
{
/** @brief Serial sparse attention computes exactly sixteen keys per online-softmax tile. */
inline constexpr int kDeepSeekV4SparseKeyTile = 16;
/** @brief Read-only row geometry with the original logical partition stride. */
struct DeepSeekV4VerifierSparseRowSplits
{
    int rawFirst;      ///< Oldest visible chronological raw position.
    int rawCount;      ///< Includes the query's own unmaterialized raw key.
    int logicalSlots;  ///< Raw + original serial compressed slot count (including -1 trailer).
    int logicalTiles;  ///< Original tile count after rounding logicalSlots.
    int tilesPerSplit; ///< Original serial split stride; does not depend on omitted work.
    int liveSplits;    ///< Nonempty split prefix; inactive summaries are mathematical identities.
};

/**
 * @brief Derive the exact serial partitions and the live CTA prefix for a text decode row.
 * @param position Validated absolute target input position, with position + 1 representable.
 * @param window Original positive causal raw-window width.
 * @param ratio Original compression cadence, none (0), CSA (4), or HCA (128).
 * @param topK Exact CSA selector stride, zero elsewhere.
 * @return Logical split shape and its nonempty prefix. Positive rows always own split zero.
 * @details Retained target queries are generated text rows; image spans have already been
 * packed by committed prefill. The caller validates that raw + compressed slots fit int.
 */
[[nodiscard]] LLAMINAR_DSV4_SPLIT_HD constexpr DeepSeekV4VerifierSparseRowSplits verifierSparseRowSplits(
    int position, int window, int ratio, int topK) noexcept
{
    const int finished = position + 1;
    const int raw = finished < window ? finished : window;
    const int visible = ratio == 0 ? 0 : finished / ratio;
    const int logical = ratio == 4 ? topK : visible;
    const int live = visible < logical ? visible : logical;
    const auto tiles = [](int keys) { return 1 + (keys - 1) / kDeepSeekV4SparseKeyTile; };
    const int logicalTiles = tiles(raw + logical);
    const int per = 1 + (logicalTiles - 1) / kDeepSeekV4SparseAttentionChunks;
    return {finished - raw, raw, raw + logical, logicalTiles, per, 1 + (tiles(raw + live) - 1) / per};
}
} // namespace llaminar2::deepseek4

#undef LLAMINAR_DSV4_SPLIT_HD
