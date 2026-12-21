/**
 * @file CUDADeepSeekV4PrefillGridControl.h
 * @brief One participant/layer's TP prefill sizing across unchanged compute and collective edges.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4IndexQueryImage.h"
#include "backends/DeviceId.h"
#include "kernels/common/DeviceRowRange.h"
#include "kernels/deepseek4/DeepSeekV4IndexerArithmetic.h"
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
        };
        /** @return True only for an explicit equal-prefix collective in the pre-sum grid. */
        [[nodiscard]] bool exchangesShortlist() const noexcept;
        /** @return Whether the entire local counted prefix and projection share one work handle. */
        [[nodiscard]] bool joinsIngress() const noexcept;
        /** @return The arithmetic of the absorbed ingress, absent for separate launch owners. */
        [[nodiscard]] std::optional<CountedRoutedArithmetic> joinedIngress() const noexcept;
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
        void recordStripe(void *stream) const;
        void record(Role, void *stream, std::uint64_t generation) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
}
