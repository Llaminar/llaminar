/** @file DeepSeekV4RoutedPrefillArithmetic.h
 * @brief Typed startup arithmetic choice for the counted DeepSeek-V4 Hopper TP post.
 */
#pragma once

#include <cstdint>
#include "DeepSeekV4FastArithmeticAdmission.h"
#include <stdexcept>
#include <string_view>

namespace llaminar2::deepseek4
{
    // Enumerator values are part of the retained capture key; do not renumber.
    enum class CountedRoutedArithmetic : std::uint8_t
    {
        ExactQ8, GroupedBF16
    };
    inline constexpr auto kDefaultCountedRoutedArithmetic = CountedRoutedArithmetic::ExactQ8;

    /** @brief Grouped planes belong only to the resolved grouped member. */
    [[nodiscard]] constexpr bool requiresGroupedRoutedPrefillWorkspace(CountedRoutedArithmetic resolved) noexcept
    {
        return resolved == CountedRoutedArithmetic::GroupedBF16;
    }

    /** @brief Include byte-changing routed arithmetic in a retained capture key.
     * Exact leaves the published signature untouched.
     */
    [[nodiscard]] constexpr std::uint64_t mixCountedRoutedPrefillArithmetic(
        std::uint64_t signature, CountedRoutedArithmetic arithmetic) noexcept
    {
        return arithmetic == CountedRoutedArithmetic::ExactQ8 ? signature
            : (signature ^ static_cast<std::uint8_t>(arithmetic)) * 1099511628211ull;
    }

    [[nodiscard]] constexpr std::string_view countedRoutedArithmeticName(CountedRoutedArithmetic arithmetic)
    {
        switch (arithmetic)
        {
        case CountedRoutedArithmetic::ExactQ8: return "exact-q8";
        case CountedRoutedArithmetic::GroupedBF16: return "grouped-bf16";
        }
        return {};
    }

    [[nodiscard]] inline CountedRoutedArithmetic parseCountedRoutedArithmetic(std::string_view value)
    {
        if (value == "exact-q8") return CountedRoutedArithmetic::ExactQ8;
        if (value == "grouped-bf16") return CountedRoutedArithmetic::GroupedBF16;
        throw std::invalid_argument("DeepSeek-V4 routed prefill arithmetic must be exact-q8 or grouped-bf16");
    }

    /** @brief Resolve the diagnostic policy once before planning any request. */
    [[nodiscard]] inline CountedRoutedArithmetic startupCountedRoutedArithmetic()
    {
        static const auto arithmetic = parseCountedRoutedArithmetic(
            startupFastArithmeticValue(FastArithmeticSwitch::RoutedPrefill));
        return arithmetic;
    }

}
