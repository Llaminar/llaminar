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
    // Revised rounding has a reserved identity until its device owner is installed.
    enum class CountedRoutedArithmetic : std::uint8_t
    {
        ExactQ8, GroupedBF16, GroupedFP8, GroupedFP8RevisedRounding
    };
    inline constexpr auto kDefaultCountedRoutedArithmetic = CountedRoutedArithmetic::ExactQ8;

    /** @brief Grouped planes belong only to the resolved grouped member. */
    [[nodiscard]] constexpr bool requiresGroupedRoutedPrefillWorkspace(CountedRoutedArithmetic resolved) noexcept
    {
        return resolved == CountedRoutedArithmetic::GroupedBF16 ||
            resolved == CountedRoutedArithmetic::GroupedFP8;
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
        case CountedRoutedArithmetic::GroupedFP8: return "grouped-fp8";
        case CountedRoutedArithmetic::GroupedFP8RevisedRounding: return "grouped-fp8-revised-rounding";
        }
        return {};
    }

    [[nodiscard]] inline CountedRoutedArithmetic parseCountedRoutedArithmetic(std::string_view value)
    {
        if (value == "exact-q8") return CountedRoutedArithmetic::ExactQ8;
        if (value == "grouped-bf16") return CountedRoutedArithmetic::GroupedBF16;
        if (value == "grouped-fp8") return CountedRoutedArithmetic::GroupedFP8;
        throw std::invalid_argument("DeepSeek-V4 routed prefill arithmetic must be exact-q8, grouped-bf16 or grouped-fp8");
    }

    /** @brief Resolve the diagnostic policy once before planning any request. */
    [[nodiscard]] inline CountedRoutedArithmetic startupCountedRoutedArithmetic()
    {
        static const auto arithmetic = parseCountedRoutedArithmetic(
            startupFastArithmeticValue(FastArithmeticSwitch::RoutedPrefill));
        return arithmetic;
    }

}
