/**
 * @file CUDADeepSeekV4DSparkMarkovMath.cuh
 * @brief Identical CUDA confidence arithmetic in standalone and resident Markov publications.
 *
 * The caller orders W1's original predecessor row before calling this warp
 * role. No launch, wider arena, or alternate numerical form is introduced.
 */
#pragma once

#include "CUDADSparkGreedyMarkov.h"
#include "../../deepseek4/DeepSeekV4Math.h"

namespace llaminar2::deepseek4::cuda_markov
{
/**
 * @brief Write one original combined report and raw scalar confidence.
 * @param a Original FP32 source rows, confidence weight and owned destinations.
 * @pre Exactly one complete CUDA warp from the original projection arithmetic calls this role.
 */
__device__ __forceinline__ void publishConfidence(const DSparkMarkovOperands &a)
{
    // Original groupedProjection's single-output specialization: increasing
    // K32 visits per lane, separate Q8 code times activation, then the same
    // XOR tree. Read the constituents directly rather than join another CTA
    // through the concatenation; the diagnostic operand is still published.
    const int lane = static_cast<int>(threadIdx.x & 31u), width = a.hidden + a.rank;
    float sum = 0.0f;
    for (int c = lane; c < width; c += 32)
    {
        const float input = c < a.hidden ? a.preNorm[c] : a.embedding[c - a.hidden];
        a.confidenceInput[c] = input;
        if (a.confidenceFormat == WeightFormat::Q8_0)
        {
            const auto *b = static_cast<const std::uint8_t *>(a.confidenceWeight) +
                static_cast<std::size_t>(c / 32) * math::kQ8BlockBytes;
            const auto scale = math::halfToFloat(static_cast<std::uint16_t>(b[0] | (b[1] << 8)));
            const auto code = static_cast<float>(static_cast<std::int8_t>(b[2 + lane]));
            sum = fmaf(scale, code * input, sum);
        }
        else
        {
            const float weight = a.confidenceFormat == WeightFormat::BF16
                ? math::bf16ToFloat(static_cast<const std::uint16_t *>(a.confidenceWeight)[c])
                : static_cast<const float *>(a.confidenceWeight)[c];
            sum = fmaf(weight, input, sum);
        }
    }
    for (int stride = 16; stride > 0; stride /= 2) sum += __shfl_xor_sync(0xffffffffu, sum, stride);
    if (lane == 0) *a.confidence = sum;
}
} // namespace llaminar2::deepseek4::cuda_markov
