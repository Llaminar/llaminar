/** @file DeepSeekV4FastArithmeticAdmission.h
 * @brief Derive every counted Hopper TP arithmetic cut from the same admitted cohort.
 * The local capacity planner seals the family before quoting the BOM. No stage
 * reads process state or chooses a different member after admission.
 */
#pragma once
#include "DeepSeekV4RoutedPrefillArithmetic.h"
#include <stdexcept>

namespace llaminar2::deepseek4
{
    // Preserve the published compensated identity; value 1 belonged to single-term BF16.
    enum class PrefillHCMixerArithmetic : std::uint8_t { OrderedFP32 = 0, HopperCompensatedBF16 = 2 };

    /** @brief The grouped post owns the rounded scratch bank for the compensated mixer. */
    [[nodiscard]] constexpr PrefillHCMixerArithmetic prefillHCMixerArithmetic(CountedRoutedArithmetic family) noexcept
    {
        return requiresGroupedRoutedPrefillWorkspace(family) ? PrefillHCMixerArithmetic::HopperCompensatedBF16
                                                            : PrefillHCMixerArithmetic::OrderedFP32;
    }

    /** @brief Authenticate the borrowed rounded bank and fixed-shape tile. */
    [[nodiscard]] constexpr bool admitsPrefillHCMixer(bool sharedFP8, int major, int minor,
        unsigned reduction, unsigned columns, bool fp32, bool aligned) noexcept
    {
        return sharedFP8 && major == 9 && minor == 0 && reduction == 16384 && columns == 24 && fp32 && aligned;
    }

    /** @brief Separate retained graphs without invalidating the portable arithmetic. */
    [[nodiscard]] constexpr std::uint64_t mixPrefillHCMixerIdentity(std::uint64_t key,
        PrefillHCMixerArithmetic arithmetic)
    {
        switch (arithmetic)
        {
        case PrefillHCMixerArithmetic::OrderedFP32: return key;
        case PrefillHCMixerArithmetic::HopperCompensatedBF16: return (key ^ 0x48434d4958434631ull) * 1099511628211ull;
        }
        throw std::invalid_argument("Unknown DeepSeek-V4 HC mixer capture arithmetic");
    }

    /** @brief Version the numerical contract independently of local scratch addresses. */
    [[nodiscard]] constexpr std::string_view prefillHCMixerFingerprintValue(PrefillHCMixerArithmetic arithmetic)
    {
        switch (arithmetic)
        {
        case PrefillHCMixerArithmetic::OrderedFP32: return "";
        case PrefillHCMixerArithmetic::HopperCompensatedBF16: return "grouped_hopper_bf16_compensated_k8_v1";
        }
        throw std::invalid_argument("Unknown DeepSeek-V4 HC mixer prefix arithmetic");
    }
}
