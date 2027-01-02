/**
 * @file CUDADeepSeekV4PrefillGridControl.h
 * @brief One participant/layer's TP prefill sizing across unchanged compute and collective edges.
 */
#pragma once

#include "CUDADeepSeekV4CountedPreAttention.h"
#include "backends/DeviceId.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
#include "kernels/deepseek4/DeepSeekV4ShortlistStripe.cuh"
#include <cstdint>
#include <memory>
#include <optional>

namespace llaminar2::cuda_moe_packet { struct PrefillCpuHandoverProgram; }

namespace llaminar2::deepseek4::cuda
{
    class PrefillIngressProgram;
    class NativeAttentionProgram;
    class PackedPrefillPostAttentionProgram;

    /** @brief The last layer of a prefill whose head reads one row: everything behind its attention keeps only that row.
     * The layer's controller publishes the count before it sizes the post grid; the pre-sum grid moves the row to position zero. */
    struct PrefillTerminalRow
    {
        static constexpr unsigned kTile = 128; ///< Rows of the widest matrix tile, so that every tile keeps its full-chunk arithmetic.
        std::int32_t *state = nullptr;         ///< {live rows behind the attention (0 or 1), token of that row}
        const std::int32_t *tokens = nullptr;  ///< [rows] tokens of the chunk
        explicit operator bool() const noexcept { return state != nullptr; }
    };

    /**
     * @brief Cold program roster, populated before recording starts.
     * @details The original chunk publication supplies one stable count and position bank.
     * No role accepts a later publication. The first recording contributes the controller;
     * later recordings contribute only their original work nodes on their original edges.
     */
    class DenseTPPrefillGridControl final
    {
    public:
        using TerminalRow = PrefillTerminalRow;
        enum class WoCut : std::uint8_t
        {
            JoinedTransposed, ///< Exhaustive R128 attention in the transposed reader, interior packed BF16 partial.
            JoinedWindow, JoinedIndexed, JoinedStriped,
            JoinedDecoded, ///< FP32 query heads, original K16 recurrence and FP32 partial before the terminal sum.
            JoinedExactWindow, ///< FP32 residual trunk with the original BF16 projection wave.
            JoinedExactDecoded, ///< Same trunk with exhaustive or exact MXFP4-selected K16 attention.
            JoinedTerminalWindow, ///< Grouped residual with window attention and an FP32 partial.
            JoinedInteriorDecoded, ///< Grouped K16 attention with an interior packed BF16 partial.
            JoinedOriginal, ///< Portable original dense waves, compact keys and FP32 Wo partial.
            JoinedHopperGeneral, ///< Device-linked native projection waves, exact selection and split BF16 Wo.
            JoinedNativeHot, JoinedNativeGeneral, ///< Hopper original Wo, with hot or general ingress respectively.
            JoinedNativeGrouped, ///< Grouped trunk, local E4M3 shortlist and original FP32 attention sum.
            JoinedTransposedWindow, ///< Grouped interior window attention in the transposed reader over a decoded image without pool rows.
            JoinedHopperVariable, ///< BF16 projection pair, original query/index widths and FP32 residual.
        };
        /** @brief Striping requires a rank-major ID reader on every participant.
         * On ragged whole-group partitions, a local 32-head shard alone is
         * insufficient: another rank may have only the unstriped K16 reader.
         */
        [[nodiscard]] static constexpr bool allReadStripedIDs(int heads, int groups, int degree) noexcept
        {
            return degree > 0 && groups >= degree && groups % degree == 0 &&
                heads > 0 && heads % degree == 0 && heads / degree == 32;
        }
        /** @brief Only an in-grid peer channel can partition a joined CSA score pass.
         * Otherwise the existing replicated operands give every participant its
         * own local shortlist. Neither contract has a separate selector or gather.
         * Never attach an exchange if even a full bucket cannot send one stripe. */
        struct IndexedCohort
        {
            int heads, groups, degree, capacity, poolRows, scoreRows;
            bool peerPush;
            [[nodiscard]] constexpr WoCut cut() const noexcept
            {
                return peerPush && degree >= 2 && allReadStripedIDs(heads, groups, degree) &&
                    capacity / static_cast<int>(ShortlistStripe::group) >= degree && poolRows > 512 && scoreRows >= 8
                    ? WoCut::JoinedStriped : WoCut::JoinedIndexed;
            }
        };
        /** @return True only for an explicit equal-prefix collective in the pre-sum grid. */
        [[nodiscard]] bool exchangesShortlist() const noexcept;
        /** @return The residual and sum contract of the pre-sum grid. */
        [[nodiscard]] pre_attention::Ingress joinedIngress() const noexcept;
        /** @return True when the local Wo-A edge retains the original FP32 attention tensor. */
        [[nodiscard]] bool usesOriginalWo() const noexcept
        { return pre_attention::originalWo(joinedIngress()); }
        /** @return Whether everything behind this layer's attention keeps only the terminal row. */
        [[nodiscard]] bool keepsTerminalRow() const noexcept;
        /** @return The rows of the attention sum and of every stage behind it: the chunk, or its terminal row alone. */
        [[nodiscard]] DeviceRowRange rowsBehindAttention() const;
        /** @return Main query storage selected by the admitted sparse contraction. */
        [[nodiscard]] SparseQueryImage sparseImage() const noexcept;
        DenseTPPrefillGridControl(DeviceId device, DeviceRowRange rows, const std::int32_t *positions, bool selected,
            WoCut wo, CountedRoutedArithmetic family = kDefaultCountedRoutedArithmetic,
            IndexQueryImage image = IndexQueryImage::FloatHeads, TerminalRow terminal = {});
        /** @return Immutable ABI between the original ingress and the scorer. */
        [[nodiscard]] IndexQueryImage queryImage() const noexcept;
        /** @return The single query arithmetic shared by ingress and attention. */
        [[nodiscard]] IndexerArithmetic indexerArithmetic() const noexcept;
        ~DenseTPPrefillGridControl();
        DenseTPPrefillGridControl(const DenseTPPrefillGridControl &) = delete;
        DenseTPPrefillGridControl &operator=(const DenseTPPrefillGridControl &) = delete;

        void bind(const PrefillIngressProgram &, void *stream, std::uint64_t generation);
        void bind(const NativeAttentionProgram &, void *stream, std::uint64_t generation);
        void bind(const PackedPrefillPostAttentionProgram &, void *stream, std::uint64_t generation);

        /**
         * @brief Let the layer's only selector also size the hand-over to the CPU experts.
         * @throws std::logic_error After any program was bound, twice, or for a layer that keeps one terminal row.
         *
         * The hand-over sends routes and rows of the chunk, so its grid follows from the initial live count
         * alone, like both compute grids. A selector of its own would exceed the layer's kernel budget.
         * Unlike them it keeps one block in an empty chunk, because the CPU services still need their releases.
         */
        void declareCpuHandover();
        /** @brief Bind the declared hand-over. It owns no workspace, hence no generation. */
        void bind(const ::llaminar2::cuda_moe_packet::PrefillCpuHandoverProgram &, void *stream);
        /** @brief Record the declared hand-over, behind the post-attention grid on the same stream. */
        void recordCpuHandover(void *stream) const;

        /** @brief Ingress only binds its operands; the grid of Attention runs both. CpuHandover is optional. */
        enum class Role { Ingress, Attention, Post, CpuHandover };
        /** @brief Withdraw one sealed image after the executable retires, before releasing the stage's leases. */
        void retire(Role) noexcept;
        /** @return Stable native topology and role, without hashing mutable bindings or live state. */
        [[nodiscard]] std::uint64_t captureSignature(Role) const noexcept;
        void record(Role, void *stream, std::uint64_t generation) const;

    private:
        /** @brief One pre-sum and one post grid per layer. A declared CPU hand-over follows as one more. */
        static constexpr unsigned kWorkNodes = 2u;
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}
