#pragma once

#include <cstdint>

namespace llaminar2::deepseek4::cuda::indexer_fp8
{
/** @brief Transpose magnitudes within one packed word for two PRMT lookups.
 * Sign bits remain in the canonical positions. This register transform does
 * not change cache bytes or impose a new encoding on decode readers.
 */
#if defined(__CUDACC__)
__host__ __device__
#endif
constexpr std::uint32_t indexerSelectorWord(std::uint32_t word) noexcept
{
    const auto even = word & 0x07070707u;
    const auto odd = (word >> 4) & 0x07070707u;
    auto compact = [](std::uint32_t x) constexpr {
        return (x & 7u) | ((x >> 4) & 0x70u) |
               ((x >> 8) & 0x700u) | ((x >> 12) & 0x7000u);
    };
    return (word & 0x88888888u) | compact(even) | (compact(odd) << 16);
}
}
