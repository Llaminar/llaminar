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
    inline constexpr unsigned kIngressTileRows = 64, kIngressTileK = 64, kIngressMixTileN = 16;

#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr unsigned ingressUnits(unsigned x, unsigned tile) { return x / tile + (x % tile != 0u); }

#if defined(__CUDACC__)
    __host__ __device__
#endif
    constexpr unsigned ingressPad(unsigned x, unsigned tile) { return ingressUnits(x, tile) * tile; }

    /** @return Keys of the selector image: every admitted pool row, in whole 64-key tiles. */
    constexpr unsigned selectorKeyCapacity(int poolRows)
    {
        if (poolRows <= 0 || poolRows > std::numeric_limits<int>::max() - 63)
            throw std::invalid_argument("DeepSeek-V4 selector key image requires a positive pool extent");
        return ingressPad(static_cast<unsigned>(poolRows), 64u);
    }

    /** @return Bytes of the selector image: 128 code bytes and one FP32 scale per key. */
    constexpr std::size_t selectorKeyImageBytes(int poolRows)
    {
        return std::size_t{selectorKeyCapacity(poolRows)} * (128u + sizeof(float));
    }

    /** @brief The three phases reuse one RN-BF16 activation plane; rounded HC B is disjoint during the trunk phase. */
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
            rows > maxDimension || trunkK > maxDimension || normalizedK > maxDimension ||
            queryK > maxDimension || mixerN > maxDimension)
            throw std::invalid_argument("DeepSeek-V4 ingress split bank requires positive original tile dimensions");
        const auto widestK = trunkK >= normalizedK && trunkK >= queryK ? trunkK : normalizedK >= queryK ? normalizedK : queryK;
        const auto a = std::uint64_t(ingressPad(rows, kIngressTileRows)) * ingressPad(widestK, kIngressTileK);
        const auto b = std::uint64_t(ingressPad(mixerN, kIngressMixTileN)) * ingressPad(trunkK, kIngressTileK);
        if (a > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) ||
            b > std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t) - a)
            throw std::overflow_error("DeepSeek-V4 ingress split bank exceeds addressable size");
        return {static_cast<std::size_t>(a), static_cast<std::size_t>(b)};
    }

    /** @brief Place the original K32 codes and scales beyond the live BF16 A prefix.
     * HC's wide A and rounded B have both retired before packed Q work. BF16
     * KV/compressor/index projections can still read the A prefix concurrently
     * with the packed publication. Reserve only the high suffix of the same
     * PMA-owned split bank and reject any geometry that cannot fit. */
    struct PrefillIngressK32Overlay
    {
        std::size_t codesOffset, scaleOffset, codeElements;
    };

    /** @brief Pack HC only when the wide BF16 trunk/mixer are not live.
     * The mixer grid join retires this aperture before any later wave. */
    inline PrefillIngressK32Overlay prefillIngressHCK32Overlay(const PrefillIngressSplitLayout &layout,
        unsigned rows, unsigned trunkK)
    {
        if (!rows || !trunkK || trunkK % 32u)
            throw std::invalid_argument("DeepSeek-V4 packed HC requires original whole K32 packets");
        const auto codes = std::uint64_t(rows) * trunkK;
        if (codes > std::numeric_limits<int>::max())
            throw std::invalid_argument("DeepSeek-V4 packed HC row extent exceeds its K32 address domain");
        const auto scaleOffset = (codes + kIngressSplitAlignment - 1u) & ~std::uint64_t(kIngressSplitAlignment - 1u);
        const auto aperture = layout.activationWords * sizeof(std::uint16_t);
        if (scaleOffset > aperture || codes / 32u * sizeof(float) > aperture - scaleOffset)
            throw std::invalid_argument("DeepSeek-V4 packed HC K32 overlay does not fit the admitted activation bank");
        return {0u, static_cast<std::size_t>(scaleOffset), static_cast<std::size_t>(codes)};
    }

    inline PrefillIngressK32Overlay prefillIngressK32Overlay(const PrefillIngressSplitLayout &layout,
        unsigned rows, unsigned normalizedK, unsigned queryK, unsigned packK)
    {
        if (!packK || packK % 32u || packK > (normalizedK >= queryK ? normalizedK : queryK))
            throw std::invalid_argument("DeepSeek-V4 packed Q requires original whole K32 packets");
        const auto cap = ingressPad(rows, kIngressTileRows);
        const auto live = std::uint64_t(cap) * ingressPad(normalizedK >= queryK ? normalizedK : queryK, kIngressTileK) * 2u;
        const auto codes = std::uint64_t(rows) * packK;
        const auto codeOffset = (live + kIngressSplitAlignment - 1u) & ~std::uint64_t(kIngressSplitAlignment - 1u);
        const auto scaleOffset = (codeOffset + codes + kIngressSplitAlignment - 1u) & ~std::uint64_t(kIngressSplitAlignment - 1u);
        if (codes > std::numeric_limits<int>::max() || scaleOffset > layout.bytes() ||
            codes / 32u * sizeof(float) > layout.bytes() - scaleOffset)
            throw std::invalid_argument("DeepSeek-V4 packed Q K32 overlay does not fit the admitted BF16 split bank");
        return {static_cast<std::size_t>(codeOffset), static_cast<std::size_t>(scaleOffset), static_cast<std::size_t>(codes)};
    }
}
