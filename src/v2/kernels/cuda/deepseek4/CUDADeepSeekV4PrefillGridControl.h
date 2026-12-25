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

namespace llaminar2::deepseek4::cuda
{
    class PrefillIngressProgram;
    class NativeAttentionProgram;
    class PrefillAttentionPartialProgram;
    class PackedPrefillPostAttentionProgram;

    /**
     * @brief Cold program roster, populated before recording starts.
     * @details The original chunk publication supplies one stable count and position bank.
     * No role accepts a later publication. The first recording contributes the controller;
     * later recordings contribute only their original work nodes on their original edges.
     */
    class DenseTPPrefillGridControl final
    {
    public:
        enum class WoCut : std::uint8_t
        {
            ProjectionNode, FusedSparse, FusedTransposed, JoinedWindow, JoinedIndexed, JoinedStriped,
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
        /** @return Whether the entire local counted prefix and projection share one work handle. */
        [[nodiscard]] bool joinsIngress() const noexcept;
        /** @return The residual and sum contract, absent for separate launch owners. */
        [[nodiscard]] std::optional<pre_attention::Ingress> joinedIngress() const noexcept;
        /** @return True when the local Wo-A edge retains the original FP32 attention tensor. */
        [[nodiscard]] bool usesOriginalWo() const noexcept
        {
            const auto joined = joinedIngress();
            return joined && pre_attention::originalWo(*joined);
        }
        /** @return Whether sparse readers retire inside the original local Wo producer. */
        [[nodiscard]] bool fusesProjection() const noexcept;
        /** @return Main query storage selected by the admitted sparse contraction. */
        [[nodiscard]] SparseQueryImage sparseImage() const noexcept;
        DenseTPPrefillGridControl(DeviceId device, DeviceRowRange rows, const std::int32_t *positions, bool selected,
            WoCut wo = WoCut::ProjectionNode, CountedRoutedArithmetic family = kDefaultCountedRoutedArithmetic,
            IndexQueryImage image = IndexQueryImage::FloatHeads);
        /** @return Immutable ABI between the original ingress and the scorer. */
        [[nodiscard]] IndexQueryImage queryImage() const noexcept;
        /** @return The single query arithmetic shared by ingress and attention. */
        [[nodiscard]] IndexerArithmetic indexerArithmetic() const noexcept;
        ~DenseTPPrefillGridControl();
        DenseTPPrefillGridControl(const DenseTPPrefillGridControl &) = delete;
        DenseTPPrefillGridControl &operator=(const DenseTPPrefillGridControl &) = delete;

        void bind(const PrefillIngressProgram &, void *stream, std::uint64_t generation);
        void bind(const NativeAttentionProgram &, void *stream, std::uint64_t generation);
        void bind(const PrefillAttentionPartialProgram &, void *stream, std::uint64_t generation);
        void bind(const PackedPrefillPostAttentionProgram &, void *stream, std::uint64_t generation);

        enum class Role { Ingress, Attention, Projection, Post };
        /** @brief Withdraw one sealed image after the executable retires, before releasing the stage's leases. */
        void retire(Role) noexcept;
        /** @return Stable native topology and role, without hashing mutable bindings or live state. */
        [[nodiscard]] std::uint64_t captureSignature(Role) const noexcept;
        void record(Role, void *stream, std::uint64_t generation) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}
