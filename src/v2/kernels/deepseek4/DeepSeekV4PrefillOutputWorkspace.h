/**
 * @file DeepSeekV4PrefillOutputWorkspace.h
 * @brief Participant-wide physical size of the reused split-activation bank.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    inline constexpr char kPrefillOutputSplitBank[] = "dsv4_prefill_output_split_bf16";
    inline constexpr unsigned kSplitOutputRows = 64;
    inline constexpr unsigned kSplitOutputColumns = 256;
    inline constexpr unsigned kSplitOutputReduction = 64;
    inline constexpr unsigned kSplitOutputAlignment = 256;

    /** @return Resident backing, not the live publication extent. The two
     * roles overlay one BF16 plane because wo_b packing follows the completed wo_a grid. */
    [[nodiscard]] inline std::size_t prefillOutputSplitBytes(unsigned capacity, unsigned groups,
        unsigned stripeK, unsigned fullK)
    {
        if (!capacity || !groups || !stripeK || !fullK)
            throw std::invalid_argument("DeepSeek-V4 output split workspace requires positive geometry");
        const auto round = [](std::uint64_t x) { return (x + 63u) / 64u * 64u; };
        const auto stripe = round(stripeK);
        if (stripe > std::numeric_limits<std::uint64_t>::max() / groups)
            throw std::overflow_error("DeepSeek-V4 split output group width overflows");
        const auto width = std::max(stripe * groups, round(fullK));
        // K64 remains padded. Each group has its own TMA row bound, so no
        // physical M64 suffix is required, including for one-row captures.
        const auto rows = capacity;
        constexpr auto bytesPerCell = sizeof(std::uint16_t);
        if (width > std::numeric_limits<std::size_t>::max() / rows / bytesPerCell)
            throw std::overflow_error("DeepSeek-V4 split output capacity overflows");
        return static_cast<std::size_t>(width * rows * bytesPerCell);
    }
}
