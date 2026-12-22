/**
 * @file DeepSeekV4PrefillPostWorkspace.h
 * @brief Participant-local BF16 staging for counted Hopper TP post-attention.
 *
 * One prefill-only root holds normalized hidden for the rounded router.
 * Shared and routed experts neither borrow nor write this memory.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    inline constexpr char kPrefillPostRoundedBank[] = "dsv4_prefill_post_rounded_bf16";
    inline constexpr std::size_t kPrefillPostRoundedAlignment = 256;
    inline constexpr char kPrefillRoutedActivationBank[] = "dsv4_prefill_routed_activation_bf16";
    inline constexpr char kPrefillRoutedMiddleBank[] = "dsv4_prefill_routed_middle_bf16";


    /** @brief Pad only the row stride for naturally aligned 16-byte copy sources. */
#if defined(__CUDACC__)
    __host__ __device__
#endif
    [[nodiscard]] constexpr std::size_t prefillPostRoundedStride(unsigned width) noexcept
    { return (static_cast<std::size_t>(width) + 7u) & ~std::size_t{7}; }

    /** @brief Size the normalized-hidden plane at the admitted row capacity. */
    [[nodiscard]] inline std::size_t countedPrefillPostRoundedBytes(unsigned capacity, unsigned hidden)
    {
        const auto stride = prefillPostRoundedStride(hidden);
        if (!capacity || !hidden || !stride || capacity > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) / stride)
            throw std::invalid_argument("DeepSeek-V4 invalid post BF16 workspace geometry");
        return static_cast<std::size_t>(capacity) * stride * sizeof(std::uint16_t);
    }

    /** @brief Named grouped operands have exact capacity; tickets use only the live extent. */
    [[nodiscard]] inline std::size_t countedPrefillRoutedBytes(unsigned capacity, unsigned routes, unsigned width)
    {
        if (!routes || !capacity || capacity > std::numeric_limits<unsigned>::max() / routes)
            throw std::invalid_argument("DeepSeek-V4 invalid grouped BF16 route capacity");
        return countedPrefillPostRoundedBytes(capacity * routes, width);
    }

}
