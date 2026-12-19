/**
 * @file CanonicalVerifierFormatLabels.h
 * @brief Pure constexpr canonical floating and quantized verifier format labels.
 *
 * Keeps the single authoritative format-label roster free of libllaminar2_core
 * and target-SIMD dependencies so both full test fixtures
 * (QuantizedVerifierFormats.h, EmbeddingVerifierFormats.h) and host-portable
 * build-time CTest inventory tools consume the exact same ordered table.
 *
 * Both quantizedVerifierFormats() and embeddingVerifierFormats() validate 1:1
 * label and order equality against these constexpr arrays at initialization so
 * runtime test instantiations and build-time CTest registrations cannot drift.
 */

#pragma once

#include <array>
#include <cstddef>

namespace llaminar2::test
{
    /** @brief Canonical floating embedding format labels in registry order. */
    inline constexpr std::array<const char *, 3> kCanonicalFloatingEmbeddingFormatLabels = {
        "FP32",
        "FP16",
        "BF16",
    };

    /** @brief Canonical quantized model-weight format labels in registry order. */
    inline constexpr std::array<const char *, 23> kCanonicalQuantizedVerifierFormatLabels = {
        "Q4_0",
        "IQ4_NL",
        "IQ4_XS",
        "Q4_1",
        "Q4_K",
        "Q5_0",
        "Q5_1",
        "Q5_K",
        "Q6_K",
        "Q3_K",
        "Q2_K",
        "IQ3_S",
        "IQ3_XXS",
        "IQ2_S",
        "IQ2_XS",
        "IQ2_XXS",
        "IQ1_S",
        "IQ1_M",
        "Q8_0",
        "Q8_1",
        "Q8_K",
        "MXFP4",
        "Q2_0",
    };

    /**
     * @brief Compose the complete canonical embedding format-label roster at compile time.
     * @return Ordered floating + quantized format labels matching embeddingVerifierFormats().
     */
    constexpr std::array<
        const char *,
        kCanonicalFloatingEmbeddingFormatLabels.size() + kCanonicalQuantizedVerifierFormatLabels.size()>
    makeCanonicalEmbeddingVerifierFormatLabels()
    {
        std::array<
            const char *,
            kCanonicalFloatingEmbeddingFormatLabels.size() + kCanonicalQuantizedVerifierFormatLabels.size()>
            labels{};
        std::size_t out = 0;
        for (const char *label : kCanonicalFloatingEmbeddingFormatLabels)
            labels[out++] = label;
        for (const char *label : kCanonicalQuantizedVerifierFormatLabels)
            labels[out++] = label;
        return labels;
    }

    /** @brief Complete ordered embedding format-label roster shared across fixtures and discovery. */
    inline constexpr auto kCanonicalEmbeddingVerifierFormatLabels =
        makeCanonicalEmbeddingVerifierFormatLabels();
} // namespace llaminar2::test
