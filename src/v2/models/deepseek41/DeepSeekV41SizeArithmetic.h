/**
 * @file DeepSeekV41SizeArithmetic.h
 * @brief Overflow-checked extents for DeepSeek-V4.1 allocations.
 */
#pragma once

#include <cstddef>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek41
{
/** @throws std::overflow_error */
inline std::size_t product(std::size_t a, std::size_t b)
{
    if (b && a > std::numeric_limits<std::size_t>::max() / b) throw std::overflow_error("DeepSeek-V4.1 extent overflows");
    return a * b;
}
/** @throws std::overflow_error */
inline std::size_t sum(std::size_t a, std::size_t b)
{
    if (a > std::numeric_limits<std::size_t>::max() - b) throw std::overflow_error("DeepSeek-V4.1 extent overflows");
    return a + b;
}
} // namespace llaminar2::deepseek41
