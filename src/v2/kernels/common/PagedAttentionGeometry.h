/**
 * @file PagedAttentionGeometry.h
 * @brief How attention finds KV rows in the page pool, and how its work is cut into units.
 *
 * Attention is defined per part of a history: one summary for each part, in key
 * order, and a left fold over the summaries. A part has 512 keys, or fewer in a
 * short history. This depends on a row and its own history only. Decode stores the
 * summaries of a row and folds them in a second kernel. Prefill walks all parts in
 * one block and folds on the way. Both run the same body and give the same bytes.
 */
#pragma once

#include "kernels/common/ServingPageRules.h"

#include <cstddef>
#include <cstdint>

namespace llaminar2::paged_attention
{
/** Keys of one summary: the largest number, and the smallest, which every other one is a multiple of. */
inline constexpr int kMostPartKeys = 512, kLeastPartKeys = 32;
/** Queries that one block computes together: heads of a row, or rows of a head. */
inline constexpr int kTileQueries = 16;

/**
 * @brief Native bytes of K and V in a page.
 *
 * Linear codecs store rotated keys (RoPE applied). Q8_1 also applies a Hadamard
 * transform to both. The anchored codecs store keys before RoPE, as a distance from
 * the first key of the request; the name gives their value format.
 */
enum class Codec : std::uint8_t { FP32, FP16, BF16, Q8_1, AnchoredQ8_1, AnchoredTQ4, AnchoredTQ8 };
SERVING_PAGE_RULE constexpr bool isAnchored(Codec c) { return c >= Codec::AnchoredQ8_1; }
SERVING_PAGE_RULE constexpr bool isTurbo(Codec c) { return c == Codec::AnchoredTQ4 || c == Codec::AnchoredTQ8; }

/**
 * @brief Instance-wide tables of the anchored codecs; null for the others.
 *
 * The angle of a position is the sum of two table entries: position modulo 256, and
 * the multiple of 256. So the tables stay small at any context length.
 */
struct CodecTables
{
    const float *rope_low;    ///< 256 x rope_pairs of (cos, sin).
    const float *rope_high;   ///< ceil(context / 256) x rope_pairs of (cos, sin).
    int rope_pairs;           ///< Pair i is coordinates i and i + rope_pairs.
    const float *rotation;    ///< TurboQuant: KV heads x width x width of this layer, row-major.
    const float *centroids;   ///< 16 or 256.
    const float *thresholds;  ///< One fewer.
};

/** @brief One attention layer of every frame, as a kernel reads it. */
struct Section
{
    std::uint8_t *pool;                      ///< First byte of frame zero.
    const serving_pages::PageEntry *table;   ///< requests x pages_per_request entries.
    std::uint64_t frame_bytes;
    std::uint64_t rows_offset;               ///< First row of this layer inside a frame. The key basis lies before it.
    std::uint32_t basis_bytes;               ///< Of that basis; zero without one.
    std::uint32_t row_bytes;                 ///< From one token to the next.
    std::uint32_t value_offset;              ///< V inside a row; K starts the row.
    std::uint32_t key_head_bytes, value_head_bytes;
    std::uint32_t pages_per_request, page_rows;
    std::uint64_t index_offset = 0;          ///< Optional sparse pooled-index section inside the same frame (0 if none).
    std::uint32_t index_row_bytes = 0;       ///< Bytes per pooled index row (e.g. 512 for 128 FP32); 0 without sparse index.
    std::uint32_t index_row_tokens = 0;      ///< Logical tokens represented by one pooled index row (e.g. 4); 0 without sparse index.

    SERVING_PAGE_RULE std::uint8_t *row(std::uint32_t request, std::uint32_t position) const
    {
        const std::uint32_t page = position / page_rows;
        return rowOf(entries(request)[page], position - page * page_rows);
    }
    /** @return The key basis in the page that @p entry names: KV heads x width floats. */
    SERVING_PAGE_RULE float *basisOf(serving_pages::PageEntry entry) const
    {
        return reinterpret_cast<float *>(pool + entry.index() * frame_bytes + rows_offset - basis_bytes);
    }
    SERVING_PAGE_RULE const serving_pages::PageEntry *entries(std::uint32_t request) const
    {
        return table + static_cast<std::uint64_t>(request) * pages_per_request;
    }
    SERVING_PAGE_RULE std::uint8_t *rowOf(serving_pages::PageEntry entry, std::uint32_t row_in_page) const
    {
        return pool + entry.index() * frame_bytes + rows_offset + static_cast<std::uint64_t>(row_in_page) * row_bytes;
    }
    /** @return Sparse pooled index key row for logical pool @p pool_index of @p request. */
    SERVING_PAGE_RULE float *indexRow(std::uint32_t request, std::uint32_t pool_index) const
    {
        const std::uint32_t pools_per_page = page_rows / index_row_tokens;
        const std::uint32_t page = pool_index / pools_per_page;
        return indexRowOf(entries(request)[page], pool_index - page * pools_per_page);
    }
    SERVING_PAGE_RULE float *indexRowOf(serving_pages::PageEntry entry, std::uint32_t pool_in_page) const
    {
        return reinterpret_cast<float *>(
            pool + entry.index() * frame_bytes + index_offset + static_cast<std::uint64_t>(pool_in_page) * index_row_bytes);
    }
};

/** @brief Heads of one attention layer on this participant. */
struct Heads
{
    int queries, keys;  ///< Local query heads and KV heads.
    int width;          ///< Coordinates per head.
    int per_key;        ///< Consecutive query heads that share a KV head.

    /** @return Query heads that one decode block takes. */
    SERVING_PAGE_RULE int group() const { return per_key < kTileQueries ? per_key : kTileQueries; }
    /** @return Decode blocks for one part of one row. A block never mixes KV heads. */
    SERVING_PAGE_RULE int groups() const { return keys * ((per_key + group() - 1) / group()); }
};

/** @brief One token row of a step. It attends to rows 0 to position of its request. */
struct Row { std::uint32_t request, position; };

/**
 * @return Keys per part for a row at @p position. A short history has small parts, because one block needs
 * time for each key of its part. It gets up to 64 of them, and only a history of more than 32K gets more.
 */
SERVING_PAGE_RULE int partKeys(std::uint32_t position)
{
    int keys = kLeastPartKeys;
    while (keys < kMostPartKeys && position / keys >= 64u) keys *= 2;
    return keys;
}
SERVING_PAGE_RULE int partsOf(Row row) { return static_cast<int>(row.position / partKeys(row.position)) + 1; }
/** @return The most parts of any row in a context of @p tokens tokens; prices the summaries of a decode step. */
SERVING_PAGE_RULE int mostParts(int tokens) { return tokens > 64 * kMostPartKeys ? (tokens + kMostPartKeys - 1) / kMostPartKeys : 64; }

/** @brief Live rows of a decode step and where the summaries of each row start. */
struct DecodeWork
{
    static constexpr int kMaxRows = 64;
    int rows;
    int parts;                    ///< Summaries of all rows, per group.
    int first_part[kMaxRows + 1]; ///< Of each row; the entry after the last row is @c parts.
    Row row[kMaxRows];
    SERVING_PAGE_RULE Row at(int i) const { return row[i]; }
};
SERVING_PAGE_RULE void planDecodeWork(DecodeWork &work)
{
    work.parts = 0;
    for (int i = 0; i < work.rows; ++i)
    {
        work.first_part[i] = work.parts;
        work.parts += partsOf(work.row[i]);
    }
    work.first_part[work.rows] = work.parts;
}

/** @brief Live rows of a prefill chunk: consecutive positions of one request. */
struct PrefillWork
{
    Row first;
    int rows;
    SERVING_PAGE_RULE Row at(int i) const { return {first.request, first.position + static_cast<std::uint32_t>(i)}; }
};
SERVING_PAGE_RULE int prefillTiles(int rows) { return (rows + kTileQueries - 1) / kTileQueries; }

/** @brief Summaries of a decode step: parts of all rows x query heads. */
struct SummaryBank
{
    float *sum;     ///< x width, in the stored basis of the codec.
    float *highest; ///< Largest score.
    float *total;   ///< Sum of the weights relative to it; zero for an empty part.
};

/** @brief One attention layer: where its pages are and how its heads are arranged. */
struct Layer
{
    Codec codec;
    Section section;
    CodecTables tables;
    Heads heads;
    float scale; ///< Of a score, before the softmax.
};
} // namespace llaminar2::paged_attention
