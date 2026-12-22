/**
 * @file StageWeightBytesEstimate.h
 * @brief Exact storage byte-size estimation for quantized and floating weight tensors.
 *
 * Stage memory estimators must reflect actual quantized/floating weight storage
 * rather than assuming FP32 (e.g., Q8_0 LM head is 675.4 MB vs 2.54 GB FP32).
 * When a tensor owns materialized bytes (`size_bytes() > 0`), those exact bytes
 * are used directly; for metadata-only prepared CPU weight handles (`size_bytes() == 0`),
 * exact block storage is computed from `native_type()` and logical element count.
 */

#pragma once

#include "tensors/BlockStructures.h"
#include "tensors/ITensor.h"
#include "tensors/TensorType.h"

#include <cstddef>

namespace llaminar2
{
    /**
     * @brief Estimate encoded byte footprint for `elements` values of `type`.
     * @return Exact GGML/floating storage bytes, or 0 for unsupported/unknown types.
     */
    inline std::size_t encodedTensorBytesForType(TensorType type, std::size_t elements) noexcept
    {
        if (elements == 0)
            return 0;
        auto blocked = [&](std::size_t block_elems, std::size_t block_bytes) noexcept -> std::size_t {
            return ((elements + block_elems - 1u) / block_elems) * block_bytes;
        };
        switch (type)
        {
        case TensorType::FP32:
            return elements * sizeof(float);
        case TensorType::FP16:
        case TensorType::BF16:
            return elements * sizeof(std::uint16_t);
        case TensorType::Q8_0:
            return blocked(Q8_0Block::BLOCK_SIZE, sizeof(Q8_0Block));
        case TensorType::Q8_1:
            return blocked(Q8_1Block::BLOCK_SIZE, sizeof(Q8_1Block));
        case TensorType::Q8_K:
            return blocked(Q8_KBlock::BLOCK_SIZE, sizeof(Q8_KBlock));
        case TensorType::Q4_0:
            return blocked(Q4_0Block::BLOCK_SIZE, sizeof(Q4_0Block));
        case TensorType::Q4_1:
            return blocked(Q4_1Block::BLOCK_SIZE, sizeof(Q4_1Block));
        case TensorType::Q5_0:
            return blocked(Q5_0Block::BLOCK_SIZE, sizeof(Q5_0Block));
        case TensorType::Q5_1:
            return blocked(Q5_1Block::BLOCK_SIZE, sizeof(Q5_1Block));
        case TensorType::Q2_K:
            return blocked(Q2_KBlock::BLOCK_SIZE, sizeof(Q2_KBlock));
        case TensorType::Q3_K:
            return blocked(Q3_KBlock::BLOCK_SIZE, sizeof(Q3_KBlock));
        case TensorType::Q4_K:
            return blocked(Q4_KBlock::BLOCK_SIZE, sizeof(Q4_KBlock));
        case TensorType::Q5_K:
            return blocked(Q5_KBlock::BLOCK_SIZE, sizeof(Q5_KBlock));
        case TensorType::Q6_K:
            return blocked(Q6_KBlock::BLOCK_SIZE, sizeof(Q6_KBlock));
        case TensorType::IQ4_NL:
            return blocked(IQ4_NLBlock::BLOCK_SIZE, sizeof(IQ4_NLBlock));
        case TensorType::IQ4_XS:
            return blocked(IQ4_XSBlock::BLOCK_SIZE, sizeof(IQ4_XSBlock));
        case TensorType::IQ3_S:
            return blocked(IQ3_SBlock::BLOCK_SIZE, sizeof(IQ3_SBlock));
        case TensorType::IQ3_XXS:
            return blocked(IQ3_XXSBlock::BLOCK_SIZE, sizeof(IQ3_XXSBlock));
        case TensorType::IQ2_S:
            return blocked(IQ2_SBlock::BLOCK_SIZE, sizeof(IQ2_SBlock));
        case TensorType::IQ2_XS:
            return blocked(IQ2_XSBlock::BLOCK_SIZE, sizeof(IQ2_XSBlock));
        case TensorType::IQ2_XXS:
            return blocked(IQ2_XXSBlock::BLOCK_SIZE, sizeof(IQ2_XXSBlock));
        case TensorType::IQ1_S:
            return blocked(IQ1_SBlock::BLOCK_SIZE, sizeof(IQ1_SBlock));
        case TensorType::IQ1_M:
            return blocked(IQ1_MBlock::BLOCK_SIZE, sizeof(IQ1_MBlock));
        case TensorType::MXFP4:
            return blocked(MXFP4Block::BLOCK_SIZE, sizeof(MXFP4Block));
        case TensorType::Q2_0:
            return blocked(Q2_0Block::BLOCK_SIZE, sizeof(Q2_0Block));
        default:
            return 0;
        }
    }

    /**
     * @brief Estimate physical weight bytes read for one `[rows, cols]` matrix.
     *
     * Prefers `tensor->size_bytes()` when materialized; otherwise derives exact
     * storage bytes from `tensor->native_type()` (covering metadata-only
     * `PreparedCPUWeightTensor` handles); falls back to `rows * cols * sizeof(float)`
     * only when `tensor` is null (e.g., dimension-only stage fixtures).
     */
    inline std::size_t estimatedWeightMatrixBytes(
        const ITensor *tensor,
        std::size_t rows,
        std::size_t cols) noexcept
    {
        const std::size_t elements = rows * cols;
        if (elements == 0)
            return 0;
        if (tensor)
        {
            const std::size_t actual = tensor->size_bytes();
            if (actual > 0)
                return actual;
            const std::size_t typed = encodedTensorBytesForType(tensor->native_type(), elements);
            if (typed > 0)
                return typed;
        }
        return elements * sizeof(float);
    }
} // namespace llaminar2
