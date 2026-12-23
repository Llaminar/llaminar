/** @file DeepSeekV4VerifierUndo.h
 * @brief What the rows of a grouped target forward replace in the committed attention state of one layer, and where it is kept.
 *
 * On devices that run the decode dataflow, the rows of a verifier forward are ordinary decode rows: each writes its raw key into the
 * window ring and its projections into the carry of the compressors, as serial decode does. Every row replaces state of an older position
 * that is still needed if that row is not committed:
 *
 *   raw ring          slot position % window          one packed entry (it held position - window)
 *   compressor carry  slot position % stateRows       projectionWidth floats of KV and of score, for the attention pool and for the index pool
 *
 * Entries of the compressed pools need no copy: a row writes them at position / ratio, behind everything that an earlier position can read.
 * The verifier grid saves the replaced words of all rows before its first row, and one small launch after the decision writes them back
 * for the rows that the transaction does not commit.
 * Shared by host admission, device code and device-free tests.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#if defined(__CUDACC__)
#define DSV4_UNDO_HD __host__ __device__ __forceinline__ constexpr
#else
#define DSV4_UNDO_HD constexpr
#endif

namespace llaminar2::deepseek4
{
    /** @return Bytes that keep what one row replaces: its position, the ring entry and the carry words of both compressors (zero width: none). */
    DSV4_UNDO_HD std::uint32_t verifierUndoStride(std::uint32_t entryBytes, std::uint32_t attentionWidth, std::uint32_t indexerWidth) noexcept
    {
        return 16u + (entryBytes + 15u) / 16u * 16u + 8u * (attentionWidth + indexerWidth);
    }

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
            return verifierUndoStride(entryBytes, attentionKV ? attentionWidth : 0u, indexerKV ? indexerWidth : 0u);
        }
        /** @return Bytes that hold what @p rows rows replace. */
        DSV4_UNDO_HD std::uint64_t bytes(std::uint32_t rows) const noexcept { return std::uint64_t(rows) * stride(); }
        /** @return Whether the geometry is one that the device code can copy: whole words, and no two rows of a forward share a slot. */
        DSV4_UNDO_HD bool valid(std::uint32_t rows) const noexcept
        {
            return ring && entryBytes && entryBytes % 4u == 0u && window >= rows && (!attentionKV || (attentionScore && attentionWidth && attentionRows >= rows)) &&
                   (!indexerKV || (indexerScore && indexerWidth && indexerRows >= rows));
        }
    };
    static_assert(sizeof(VerifierUndoLayer) % 8u == 0u);

    /**
     * @brief The descriptors of all layers of one participant. Every verifier graph of a layer reports the same descriptor when it is prepared;
     *        the restore launch of the transaction is prepared from the complete list. Cold, single-threaded per participant.
     */
    class VerifierUndoRegistry final
    {
    public:
        explicit VerifierUndoRegistry(std::size_t layers) : layers_(layers), known_(layers, false) {}
        /** @throws std::invalid_argument For a foreign layer or a second, different descriptor of the same layer. */
        void report(std::size_t layer, const VerifierUndoLayer &state);
        /** @return The descriptors in layer order. @throws std::logic_error While a layer has not reported. */
        [[nodiscard]] const std::vector<VerifierUndoLayer> &complete() const;
    private:
        std::vector<VerifierUndoLayer> layers_;
        std::vector<bool> known_;
    };

#if !defined(__CUDACC__)
    inline void VerifierUndoRegistry::report(std::size_t layer, const VerifierUndoLayer &state)
    {
        const auto same = [](const VerifierUndoLayer &x, const VerifierUndoLayer &y) {
            return x.ring == y.ring && x.attentionKV == y.attentionKV && x.attentionScore == y.attentionScore && x.indexerKV == y.indexerKV &&
                   x.indexerScore == y.indexerScore && x.saved == y.saved && x.entryBytes == y.entryBytes && x.window == y.window &&
                   x.attentionRows == y.attentionRows && x.attentionWidth == y.attentionWidth && x.indexerRows == y.indexerRows && x.indexerWidth == y.indexerWidth;
        };
        if (layer >= layers_.size() || !state.saved || (known_[layer] && !same(layers_[layer], state)))
            throw std::invalid_argument("DeepSeek-V4 verifier undo: a layer reported a foreign or changed committed state");
        layers_[layer] = state;
        known_[layer] = true;
    }
    inline const std::vector<VerifierUndoLayer> &VerifierUndoRegistry::complete() const
    {
        for (const bool known : known_)
            if (!known) throw std::logic_error("DeepSeek-V4 verifier undo: the restore was prepared before every layer reported its committed state");
        return layers_;
    }
#endif
}
#undef DSV4_UNDO_HD
