/** @file DeepSeekV4FastArithmeticAdmission.h
 * @brief Process-fixed diagnostic requests and topology-wide arithmetic admission.
 */
#pragma once

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <string_view>

namespace llaminar2::deepseek4
{
    enum class FastArithmeticSwitch : std::uint8_t { Indexer, Shared, RoutedPrefill, R4K64 };
    enum class FastArithmeticTopology : std::uint8_t { GPUOnly, IncludesCPU };

    /** @brief One process-wide source of switch values for admission and selectors. */
    [[nodiscard]] inline std::string_view startupFastArithmeticValue(FastArithmeticSwitch option)
    {
        switch (option)
        {
        case FastArithmeticSwitch::Indexer: {
            static const std::string value = [] {
                const auto *env = std::getenv("LLAMINAR_DSV4_FP8_INDEXER");
                return env ? env : "0";
            }();
            return value;
        }
        case FastArithmeticSwitch::Shared: {
            static const std::string value = [] {
                const auto *env = std::getenv("LLAMINAR_DSV4_DIAGNOSTIC_SHARED_FP8");
                return env ? env : "0";
            }();
            return value;
        }
        case FastArithmeticSwitch::R4K64: {
            static const std::string value = [] {
                const auto *env = std::getenv("LLAMINAR_DSV4_PREFILL_R4_K64");
                return env ? env : "0";
            }();
            return value;
        }
        case FastArithmeticSwitch::RoutedPrefill: {
            static const std::string value = [] {
                const auto *env = std::getenv("LLAMINAR_DSV4_DIAGNOSTIC_ROUTED_PREFILL");
                return env ? env : "exact-q8";
            }();
            return value;
        }
        }
        throw std::invalid_argument("Invalid DeepSeek-V4 fast arithmetic switch");
    }

    enum class PrefillHCMixerArithmetic : std::uint8_t { OrderedFP32, HopperBF16 };
    inline constexpr char kPrefillHCMixerEnv[] = "LLAMINAR_DSV4_DIAGNOSTIC_HC_MIXER_BF16";

    /** @brief Independent, process-fixed opt-in; the published profile is unchanged. */
    [[nodiscard]] inline PrefillHCMixerArithmetic startupPrefillHCMixerArithmetic()
    {
        static const auto arithmetic = [] {
            const auto *v = std::getenv(kPrefillHCMixerEnv);
            if (!v || std::string_view(v) == "0") return PrefillHCMixerArithmetic::OrderedFP32;
            if (std::string_view(v) == "1") return PrefillHCMixerArithmetic::HopperBF16;
            throw std::invalid_argument("DeepSeek-V4 diagnostic HC mixer switch must be 0 or 1");
        }();
        return arithmetic;
    }

    /** @brief Authenticate the borrowed rounded bank and fixed-shape tile. */
    [[nodiscard]] constexpr bool admitsPrefillHCMixer(bool sharedFP8, int major, int minor,
        unsigned reduction, unsigned columns, bool fp32, bool aligned) noexcept
    {
        return sharedFP8 && major == 9 && minor == 0 && reduction == 16384 && columns == 24 && fp32 && aligned;
    }

    [[nodiscard]] constexpr std::uint64_t mixPrefillHCMixerIdentity(std::uint64_t key,
        PrefillHCMixerArithmetic arithmetic) noexcept
    {
        return arithmetic == PrefillHCMixerArithmetic::OrderedFP32 ? key :
            (key ^ 0x48434d4958424631ull) * 1099511628211ull;
    }

    [[nodiscard]] constexpr std::string_view prefillHCMixerFingerprintValue(PrefillHCMixerArithmetic arithmetic) noexcept
    {
        return arithmetic == PrefillHCMixerArithmetic::HopperBF16 ? "grouped_hopper_bf16_k8_v1" : "";
    }

    /** @brief Reject fast arithmetic before any per-device policy can silently choose exact. */
    inline void requireFastArithmeticTopology(FastArithmeticTopology topology)
    {
        if (startupPrefillHCMixerArithmetic() == PrefillHCMixerArithmetic::HopperBF16 &&
            (startupFastArithmeticValue(FastArithmeticSwitch::Shared) != "1" ||
             startupFastArithmeticValue(FastArithmeticSwitch::RoutedPrefill) != "grouped-bf16"))
            throw std::invalid_argument("DeepSeek-V4 diagnostic HC mixer requires grouped BF16 with Hopper shared FP8");
        if (topology == FastArithmeticTopology::GPUOnly) return;
        if (startupFastArithmeticValue(FastArithmeticSwitch::Indexer) != "0" ||
            startupFastArithmeticValue(FastArithmeticSwitch::Shared) == "1" ||
            startupFastArithmeticValue(FastArithmeticSwitch::RoutedPrefill) != "exact-q8" ||
            startupFastArithmeticValue(FastArithmeticSwitch::R4K64) != "0")
            throw std::invalid_argument(
                "DeepSeek-V4 fast arithmetic requires a GPU-only topology; an admitted participant is CPU");
    }
}
