/** @file DeepSeekV4PreHCWriteMixReplay.h
 * @brief Operands of the pre-attention kernel's FFN HC write and mixer, shared by the test and its CUDA launcher.
 */
#pragma once
#include "kernels/deepseek4/DeepSeekV4Kernels.h"
#include <cstdint>
#include <cuda_runtime.h>

namespace llaminar2::test
{
    struct PreHCWriteMixCase
    {
        deepseek4::HCWriteArgs write;   ///< BF16 trunk in place; the block is BF16, too.
        const std::uint16_t *received;  ///< The peer's half of the block, or null if the block is complete.
        const float *weights;           ///< [24, 16384].
        std::uint16_t *plane;           ///< [32, 16384], the rounded weights.
        float *streams;                 ///< [4, rows, 24], used by the separate phases only.
        float *output;                  ///< [rows, 24].
    };
    /** @param joint One pass; otherwise the write, a grid join, one 16-column mixer per stream and the ordered sum of the four. */
    cudaError_t runDeepSeekV4PreHCWriteMix(bool joint, const PreHCWriteMixCase &c, unsigned rows, cudaStream_t stream);
}
