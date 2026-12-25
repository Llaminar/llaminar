/** @file DeepSeekV4RoutedPrefillArithmetic.h
 * @brief Immutable arithmetic family resolved from the DeepSeek-V4 continuation cohort.
 */
#pragma once

#include <cstdint>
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

}
