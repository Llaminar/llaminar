#pragma once

#include <cstdint>

namespace llaminar2::deepseek4::cuda
{
/** @brief Bound CSA staging by the admitted context, not the physical pool capacity.
 * Score row zero remains intact. Each logical live key reserves one BF16 row,
 * including the hole for the current FP32 key which is never written.
 */
struct SparseSpreadGeometry
{
    int context;
    int window;
    int ratio;
    int topK;
    int width;
    int scoreRows;
    int scorePitch;

    /** @brief Fold only admitted launch operands, never prepared resources. */
    [[nodiscard]] constexpr std::uint64_t captureIdentity(std::uint64_t seed, unsigned mode) const noexcept
    {
        const auto mix = [&](std::uint64_t value) { seed = (seed ^ value) * 1099511628211ull; };
        mix(mode); mix(context); mix(window); mix(ratio); mix(topK); mix(width); mix(scoreRows); mix(scorePitch);
        return seed;
    }

#if defined(__CUDACC__)
    __host__ __device__
#endif
    [[nodiscard]] constexpr bool fits() const noexcept
    {
        if (context <= 0 || window <= 0 || ratio != 4 || topK <= 0 ||
            width <= 0 || width % 2 || scoreRows < 2 || scorePitch <= 0)
            return false;
        const auto raw = context < window ? context : window;
        const auto visible = context / ratio;
        const auto selected = visible < topK ? visible : topK;
        return (std::uint64_t(raw) + selected) * (width / 2) <=
            std::uint64_t(scoreRows - 1) * scorePitch;
    }
};
}
