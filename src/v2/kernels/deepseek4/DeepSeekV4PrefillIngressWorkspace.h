/**
 * @file DeepSeekV4PrefillIngressWorkspace.h
 * @brief Participant-local PMA quote for the counted Hopper ingress planes.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    inline constexpr char kPrefillIngressSplitBank[] = "dsv4_prefill_ingress_split_bf16";
    inline constexpr unsigned kIngressSplitAlignment = 256;
    inline constexpr unsigned kIngressTileRows = 64, kIngressTileK = 64, kIngressMixTileN = 16, kIngressTerms = 3;

#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr unsigned ingressUnits(unsigned x, unsigned tile) { return x / tile + (x % tile != 0u); }

#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr unsigned ingressPad(unsigned x, unsigned tile) { return ingressUnits(x, tile) * tile; }

    /** @brief The three phases reuse one activation bank; FP32 HC B is disjoint while the trunk phase runs. */
    struct PrefillIngressSplitLayout
    {
        std::size_t activationWords, mixerWords;
        [[nodiscard]] std::size_t bytes() const noexcept { return (activationWords + mixerWords) * sizeof(std::uint16_t); }
    };

    inline PrefillIngressSplitLayout prefillIngressSplitLayout(unsigned rows, unsigned trunkK,
        unsigned normalizedK, unsigned queryK, unsigned mixerN)
    {
        constexpr auto maxDimension = static_cast<unsigned>(std::numeric_limits<int>::max()) - kIngressTileK;
        if (!rows || !trunkK || !normalizedK || !queryK || !mixerN ||
            rows > maxDimension / kIngressTerms || trunkK > maxDimension || normalizedK > maxDimension ||
            queryK > maxDimension || mixerN > maxDimension / kIngressTerms)
            throw std::invalid_argument("DeepSeek-V4 ingress split bank requires positive original tile dimensions");
        const auto widestK = trunkK >= normalizedK && trunkK >= queryK ? trunkK : normalizedK >= queryK ? normalizedK : queryK;
        const auto a = std::uint64_t(kIngressTerms) * ingressPad(rows, kIngressTileRows) * ingressPad(widestK, kIngressTileK);
        const auto b = std::uint64_t(kIngressTerms) * ingressPad(mixerN, kIngressMixTileN) * ingressPad(trunkK, kIngressTileK);
        if (a > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) ||
            b > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) - a)
            throw std::overflow_error("DeepSeek-V4 ingress split bank exceeds addressable size");
        return {static_cast<std::size_t>(a), static_cast<std::size_t>(b)};
    }
}
