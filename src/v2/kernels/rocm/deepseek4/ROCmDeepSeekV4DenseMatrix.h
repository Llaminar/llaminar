/**
 * @file ROCmDeepSeekV4DenseMatrix.h
 * @brief Host-visible view of one prepared floating projection matrix.
 */
#pragma once

#include <cstdint>

namespace llaminar2::deepseek4::rocm
{
    /** @brief Stored weight encoding. Activations and sums are always FP32. */
    enum class DenseEncoding : std::uint8_t { FP32, FP16, BF16 };

    /** @brief Row-major [columns, reduction] weights: one contiguous reduction row per output column. */
    struct DenseMatrix
    {
        const void *weights = nullptr;
        int columns = 0;
        int reduction = 0;
        DenseEncoding encoding = DenseEncoding::FP32;
    };
} // namespace llaminar2::deepseek4::rocm
