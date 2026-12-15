/** @file DeepSeekV4OrderedHCMixerOracle.h
 * @brief Host arithmetic reference for one grouped post-attention HC projection cell.
 *
 * The fixture uses bounded normal FP32 operands, not subnormal probes. Model the
 * original 256 independent K chains rather than any particular CUDA tile layout.
 * A serial dot or a warp-local fold first would round in a different order.
 */
#pragma once

#include <array>
#include <cmath>
#include <cstddef>

namespace llaminar2::test
{
    /** Fold the 128/64/32 cross-warp pairs before the five shuffle-down steps. */
    inline float orderedHCMixerCell(const float *row, const float *weights, std::size_t reduction)
    {
        std::array<float, 256> chains{};
        for (std::size_t k = 0; k < reduction; ++k)
        {
            auto &chain = chains[k % chains.size()];
            chain = std::fma(row[k], weights[k], chain);
        }
        for (auto stride = chains.size() / 2; stride; stride /= 2)
            for (std::size_t i = 0; i < stride; ++i)
                chains[i] += chains[i + stride];
        return chains[0];
    }
}
