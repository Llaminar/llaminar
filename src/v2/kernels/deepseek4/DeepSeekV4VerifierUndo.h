/** @file DeepSeekV4VerifierUndo.h
 * @brief What the rows of a grouped target forward replace in the committed attention state of one layer, and where it is kept.
 *
 * On devices that run the decode dataflow, the rows of a verifier forward are ordinary decode rows: each writes its raw key into the
 * window ring and its projections into the carry of the compressors, as serial decode does. The first row is the anchor and always stays.
 * Every later row replaces state of an older position that is still needed if that row is rejected:
 *
 *   raw ring          slot position % window          one packed entry (it held position - window)
 *   compressor carry  slot position % stateRows       projectionWidth floats of KV and of score, for the attention pool and for the index pool
 *
 * Entries of the compressed pools need no copy: a row writes them at position / ratio, behind everything that an earlier position can read.
 * The verifier grid saves the replaced words before its first row, and one small launch after the decision writes them back for rejected rows.
 * Shared by host admission, device code and device-free tests.
 */
#pragma once
#include <cstdint>

#if defined(__CUDACC__)
#define DSV4_UNDO_HD __host__ __device__ __forceinline__ constexpr
#else
#define DSV4_UNDO_HD constexpr
#endif

namespace llaminar2::deepseek4
{
    /** @brief Committed attention state of one layer and the bank for what later rows replace. Addresses are device addresses. */
    struct VerifierUndoLayer
    {
        std::uint8_t *ring = nullptr;                                ///< Raw window ring.
        float *attentionKV = nullptr, *attentionScore = nullptr;     ///< Carry of the attention compressor, null without a compressed pool.
        float *indexerKV = nullptr, *indexerScore = nullptr;         ///< Carry of the index compressor, null without a shortlist.
        std::uint8_t *saved = nullptr;                               ///< bytes(rows) bytes, aligned to 16. Null: nothing is saved.
        std::uint32_t entryBytes = 0, window = 0;                    ///< Ring geometry.
        std::uint32_t attentionRows = 0, attentionWidth = 0;         ///< stateRows() and projectionWidth() of the attention compressor.
        std::uint32_t indexerRows = 0, indexerWidth = 0;             ///< The same for the index compressor.

        /** @return Bytes of one saved row: its position, the ring entry and the carry words. */
        DSV4_UNDO_HD std::uint32_t stride() const noexcept
        {
            return 16u + (entryBytes + 15u) / 16u * 16u + 8u * ((attentionKV ? attentionWidth : 0u) + (indexerKV ? indexerWidth : 0u));
        }
        /** @return Bytes that hold what rows 1 .. rows - 1 replace. */
        DSV4_UNDO_HD std::uint64_t bytes(std::uint32_t rows) const noexcept { return rows > 1u ? std::uint64_t(rows - 1u) * stride() : 0u; }
        /** @return Whether the geometry is one that the device code can copy: whole words, and no two rows of a forward share a slot. */
        DSV4_UNDO_HD bool valid(std::uint32_t rows) const noexcept
        {
            return ring && entryBytes && entryBytes % 4u == 0u && window >= rows && (!attentionKV || (attentionScore && attentionWidth && attentionRows >= rows)) &&
                   (!indexerKV || (indexerScore && indexerWidth && indexerRows >= rows));
        }
    };
    static_assert(sizeof(VerifierUndoLayer) % 8u == 0u);
}
#undef DSV4_UNDO_HD
