#pragma once

#include <cstddef>
#include <cstdint>

namespace llaminar2
{
/** @brief Two-pass greedy reduction retains one score and index per partial block. */
struct DeviceArgmaxArenaGeometry final
{
    static constexpr std::size_t partial_capacity = 1024;
    static constexpr std::size_t bytes() noexcept
    {
        return partial_capacity * (sizeof(float) + sizeof(std::int32_t));
    }
};
}
