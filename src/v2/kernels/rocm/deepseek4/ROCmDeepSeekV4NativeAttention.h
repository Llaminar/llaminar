/**
 * @file ROCmDeepSeekV4NativeAttention.h
 * @brief Prepared shortlist, sparse attention and raw-window program of one ROCm layer.
 *
 * One program serves one retained graph: a counted prefill bucket or the fixed
 * decode row. Live counts and positions are read on the device.
 */
#pragma once

#include "backends/DeviceId.h"
#include "kernels/rocm/ROCmResidentTeam.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/deepseek4/DeepSeekV4Kernels.h"

#include <memory>
#include <optional>
#include <span>

namespace llaminar2::deepseek4::rocm
{
    /**
     * @brief Scratch geometry of the resident attention program.
     *
     * The key bank holds unpacked FP32 keys: the raw ring, this chunk, then the
     * compressed keys. Prefill unpacks every visible compressed key once per
     * chunk; one decode row unpacks only the keys it selected. Scores exist for
     * one pass of rows at a time.
     */
    struct AttentionLayout
    {
        static constexpr unsigned kKeyTile = 16u;    ///< Keys scored by one tile.
        static constexpr unsigned kPassRows = 128u;  ///< Rows whose scores exist at once.

        unsigned rows, heads, dim, window;
        unsigned compressed; ///< Compressed rows of the bank.
        unsigned keys;       ///< Most keys of one row, in whole tiles.

        /** @param single One exact decode row instead of a counted bucket. */
        [[nodiscard]] static constexpr AttentionLayout of(bool single, int rows, int heads, int dim, int window,
            CompressedAccess access, int poolRows, int topK) noexcept
        {
            const unsigned pool = access == CompressedAccess::None ? 0u : static_cast<unsigned>(poolRows);
            const unsigned chosen = access == CompressedAccess::Selected && static_cast<unsigned>(topK) < pool ? static_cast<unsigned>(topK) : pool;
            const unsigned most = static_cast<unsigned>(window) + chosen;
            return {static_cast<unsigned>(rows), static_cast<unsigned>(heads), static_cast<unsigned>(dim), static_cast<unsigned>(window),
                single ? chosen : pool, (most + kKeyTile - 1u) / kKeyTile * kKeyTile};
        }
        [[nodiscard]] constexpr unsigned pass() const noexcept { return rows < kPassRows ? rows : kPassRows; }
        [[nodiscard]] constexpr unsigned tiles() const noexcept { return keys / kKeyTile; }
        [[nodiscard]] constexpr std::size_t bankCells() const noexcept { return (std::size_t(window) + rows + compressed) * dim; }
        [[nodiscard]] constexpr std::size_t listCells() const noexcept { return std::size_t(rows) * keys; }
        [[nodiscard]] constexpr std::size_t scoreCells() const noexcept { return std::size_t(pass()) * keys * heads; }
        /** @brief Per row: the maximum and sum of every tile, then the row maximum. */
        [[nodiscard]] constexpr std::size_t foldCells() const noexcept { return std::size_t(pass()) * (2u * tiles() + 1u) * heads; }
    };

    /** @return Scratch of the integer index queries: one byte per channel and one INT32 exponent per 32-channel block. */
    [[nodiscard]] constexpr std::size_t indexQueryBytes(int rows, int heads, int headDim) noexcept
    { return std::size_t(rows) * heads * (headDim + headDim / 32 * 4); }

    /** @brief Phase owns arithmetic and control geometry, not an inference from storage shape. */
    enum class NativeAttentionPhase : std::uint8_t { CountedPrefill, FixedDecodePosition };

    /** @brief Original attention/state roles; a missing indexer is valid only for W/HCA. */
    struct NativeAttentionBinding
    {
        DeviceRowRange rows;
        SparseAttentionArgs attention;
        RawStoreArgs raw;
        std::optional<IndexerTopKArgs> indexer;
        NativeAttentionPhase phase = NativeAttentionPhase::CountedPrefill;
        ::llaminar2::rocm::ResidentTeamState *team = nullptr; ///< Ordered by the recording stream.
        int poolRows = 0;               ///< Capacity of the compressed pool.
        /**
         * Heads per output group. The output is stored as [groups, row capacity,
         * heads * headDim]: each group's projection then reads adjacent rows. With
         * [row, group] order the rows of one group lie 128 KiB apart and evict
         * each other from every cache level.
         */
        int outputGroupHeads = 0;
        std::span<float> bank;          ///< AttentionLayout::bankCells()
        std::span<std::uint32_t> lists; ///< AttentionLayout::listCells()
        std::span<float> scores;        ///< AttentionLayout::scoreCells()
        std::span<float> folds;         ///< AttentionLayout::foldCells()
        std::span<std::int8_t> indexQueries; ///< indexQueryBytes(); only with an indexer.
    };

    /** @brief Prepared graph-only attention chain, with no manufactured storage or launch arguments. */
    class NativeAttentionProgram final
    {
    public:
        /** @brief Authenticate original row aliases, geometry and loaded cooperative residency. */
        [[nodiscard]] static NativeAttentionProgram prepare(DeviceId device, const NativeAttentionBinding &binding,
            std::uint64_t workspaceGeneration);
        /** @brief Record the layer nodes in reader-before-writer order. */
        void record(void *stream, std::uint64_t workspaceGeneration) const;
    private:
        struct Impl;
        /** @brief Retain the immutable native arguments and exact observed program resources. */
        explicit NativeAttentionProgram(std::shared_ptr<const Impl> impl) : impl_(std::move(impl)) {}
        std::shared_ptr<const Impl> impl_;
    };
}
