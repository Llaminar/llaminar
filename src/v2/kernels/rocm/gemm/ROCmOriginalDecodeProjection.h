/**
 * @file ROCmOriginalDecodeProjection.h
 * @brief Exclusive prepared weight representations used by resident ROCm decode.
 *
 * The native view retains its original source arithmetic codebook. Floating
 * views borrow the unchanged physical weight matrix with its original width.
 */
#pragma once

#include "kernels/common/DeviceNativeQuantisedMatrixDesc.h"

#include <cstdint>
#include <variant>

namespace llaminar2::rocm
{
    /** @brief The physical NativeQuantised matrix remains the sole prepared weight. */
    struct NativeDecodeProjection
    {
        DeviceNativeQuantisedMatrixDesc weights;
    };

    /** @brief Borrow the original native floating prepared matrix without type conversion of storage. */
    struct FloatingDecodeProjection
    {
        enum class Encoding : std::uint8_t { FP32, FP16, BF16 };
        Encoding encoding;
        const void *weights;
        int columns;
        int reduction;
    };

    /** @brief Exactly one admitted prepared representation for an original row contraction. */
    using DecodeProjectionWeights = std::variant<NativeDecodeProjection, FloatingDecodeProjection>;
} // namespace llaminar2::rocm
