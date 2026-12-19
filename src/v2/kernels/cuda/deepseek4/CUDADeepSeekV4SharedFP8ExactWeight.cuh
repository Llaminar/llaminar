#pragma once
/** @file CUDADeepSeekV4SharedFP8ExactWeight.cuh
 * @brief Reconstruct one proven-lossless BF16 operand from the packed owner.
 * The caller retains the original dot-product and reduction order.
 */
#include <cuda_fp8.h>
#include <cstddef>
#include "kernels/deepseek4/DeepSeekV4SharedFP8Geometry.h"

namespace llaminar2::deepseek4::cuda::shared_fp8 {
struct ExactWeight {
    enum class Matrix : unsigned char { Gate, Up, Down };
    const unsigned char *codes;
    const unsigned char *scales;
    unsigned reduction;
    Matrix matrix;

    __device__ __forceinline__ float read(unsigned row, unsigned k) const
    {
        const bool paired = matrix != Matrix::Down;
        using G = ::llaminar2::deepseek4::SharedFP8Geometry;
        const unsigned codeRow = paired ? G::pairedRow(row, matrix == Matrix::Up) : row;
        const unsigned scaleRow = paired ? codeRow / G::tileColumns : row / G::scaleBlock;
        __nv_fp8_e4m3 code;
        code.__x = codes[std::size_t(codeRow) * reduction + k];
        const auto scale = scales[std::size_t(scaleRow) * (reduction / G::scaleBlock) + k / G::scaleBlock];
        return __fmul_rn(static_cast<float>(code), __uint_as_float(unsigned(scale) << 23));
    }
};
}
