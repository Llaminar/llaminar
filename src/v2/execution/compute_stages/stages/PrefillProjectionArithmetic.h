/**
 * @file PrefillProjectionArithmetic.h
 * @brief Typed ordinary prefill projection arithmetic policy.
 *
 * cuBLAS may choose different kernels, tilings and split-K reductions for
 * different physical bucket widths M. A per-row FP32 dot product is
 * mathematically identical for every M, but the accumulated bytes can differ
 * when the reduction tree changes with the submitted shape. Operators that
 * must produce chunk-size-invariant ordinary prefill arithmetic declare it
 * with this typed policy; graph construction (which knows the operator
 * semantics) sets it — never a stage-name or shape heuristic.
 */
#pragma once

#include <cstdint>
#include <string_view>

namespace llaminar2
{
    /** @brief Typed ordinary prefill arithmetic selection. */
    enum class PrefillProjectionArithmetic : std::uint8_t
    {
        Ordinary, ///< Shape-selected backend arithmetic (cuBLAS policy).
        MInvariantFixedOrder, ///< Fixed-order stride-256 batched FP32 body, M-independent per row.
    };

    /** @return Stable immutable name of one arithmetic policy for durable identity fields. */
    [[nodiscard]] constexpr std::string_view prefillProjectionArithmeticName(
        PrefillProjectionArithmetic policy) noexcept
    {
        switch (policy)
        {
        case PrefillProjectionArithmetic::Ordinary:
            return "shape-selected-cublas-v1";
        case PrefillProjectionArithmetic::MInvariantFixedOrder:
            return "m-invariant-fixed-order-stride256-v1";
        }
        return "invalid";
    }
} // namespace llaminar2
