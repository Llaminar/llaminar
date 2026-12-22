#pragma once
/** @file DeepSeekV4IndexerArithmetic.h
 * @brief Process-wide diagnostic shortlist arithmetic and its durable identity. */
#include "config/DeepSeekV4FastArithmeticAdmission.h"
#include <cstdint>
#include <stdexcept>
#include <string_view>

namespace llaminar2::deepseek4
{
    enum class IndexerArithmetic : unsigned { Exact, HopperE4M3 };

    /** @brief Exact retains the published fingerprint; FP8 owns a versioned field. */
    template<class Fields>
    void appendIndexerArithmeticFingerprint(Fields &fields, IndexerArithmetic arithmetic)
    {
        if (arithmetic == IndexerArithmetic::HopperE4M3)
            fields.push_back({"deepseek4_prefill_indexer_arithmetic", "e4m3-wgmma-k128-v1"});
    }

    /** @brief Bind the non-exact scorer to the retained stage signature. */
    constexpr std::uint64_t mixIndexerCaptureArithmetic(std::uint64_t signature, IndexerArithmetic mode)
    {
        return mode == IndexerArithmetic::Exact ? signature
            : (signature ^ 0x494e445850380001ull) * 1099511628211ull;
    }

    /** @brief Resolve once, during cold startup; reject ambiguous values. */
    inline IndexerArithmetic prefillIndexerArithmetic()
    {
        static const auto arithmetic = [] {
            const auto value = startupFastArithmeticValue(FastArithmeticSwitch::Indexer);
            if (value == "0") return IndexerArithmetic::Exact;
            if (value != "1")
                throw std::invalid_argument("LLAMINAR_DSV4_FP8_INDEXER must be 0 or 1");
            return IndexerArithmetic::HopperE4M3;
        }();
        return arithmetic;
    }

    /** @brief Shared planner and graph admission for the counted ratio-four scorer.
     * A metadata-only quote may defer device validation; it still has no extra arena bytes.
     */
    inline IndexerArithmetic resolveCountedIndexerArithmetic(bool countedSelected,
        bool hopperImage, bool hardwareKnown, int major, int minor)
    {
        if (!countedSelected) return IndexerArithmetic::Exact;
        const auto mode = prefillIndexerArithmetic();
        if (mode == IndexerArithmetic::HopperE4M3 &&
            (!hopperImage || (hardwareKnown && (major != 9 || minor != 0))))
            throw std::invalid_argument("FP8 counted indexer requires a compiled SM90 Hopper entry");
        return mode;
    }
}
