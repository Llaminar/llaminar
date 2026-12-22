/**
 * @file CPUNativeQuantisedPackedWeightsSIMD.h
 * @brief x86 AVX2/AVX-512 inline scale loaders for CPUNativeQuantisedPackedWeights.
 *
 * Isolates `<immintrin.h>` and `CPUNativeQuantisedMultiScaleKernels.h` (which
 * pulls in `SIMDHelpers.h`) away from `CPUNativeQuantisedPackedWeights.h` so
 * non-kernel translation units that inspect prepared-weight metadata do not
 * parse 60,000+ lines of x86 intrinsics and SIMD decode tables.
 */

#pragma once

#include "CPUNativeQuantisedPackedWeights.h"

#if defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#include "CPUNativeQuantisedMultiScaleKernels.h"
#endif

#if defined(__GNUC__) || defined(__clang__)
#define LLAMINAR_ALWAYS_INLINE_SCALE __attribute__((always_inline))
#define LLAMINAR_COLD_NOINLINE_SCALE __attribute__((noinline, cold))
#else
#define LLAMINAR_ALWAYS_INLINE_SCALE
#define LLAMINAR_COLD_NOINLINE_SCALE
#endif

namespace llaminar2::cpu::native_quantised
{
#if defined(__AVX2__) || defined(__AVX512F__)
    /**
     * @brief Reconstruct an IQ4_XS source scale strip in registers.
     */
    template <int Columns>
    [[nodiscard]] LLAMINAR_ALWAYS_INLINE_SCALE inline auto loadIQ4XSCodedScales(
        const CPUNativeQuantisedPackedWeights &packed, int chunk, int block, int column)
    {
        constexpr auto codebook = kNativeQuantisedIQ4XSSourceScaleCodebook;
        constexpr auto physical = CPUNativeQuantisedEncoding::NibbleLUTSourceScale;
        constexpr auto source = native_quantised_formats::IQ4_XS.codebook_id;
        using Ops = multi_scale::SIMD<Columns>;
        const CPUNativeQuantisedBlockGeometry geometry{
            preparedInterleavedBlockStride(physical, false, source),
            preparedSuperblockHeaderBytes(physical, source),
            static_cast<std::size_t>(packed.blocks_per_row)};
        const auto *base = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
        const auto *planes = base + geometry.blockOffset(0, block) +
            preparedCodedPlaneOffset(physical, preparedDataStride(physical, source));
        return coded_metadata::sourceScaleFactors<codebook, Ops>(
            iq4xsCodes<Columns>(planes, column),
            iq4xsBases<Columns>(base + geometry.headerOffset(0, block), column)).primary;
    }

    /**
     * @brief Reconstruct a Q4_K coded scale/minimum strip in registers.
     */
    template <int Columns>
    [[nodiscard]] LLAMINAR_ALWAYS_INLINE_SCALE inline auto loadQ4KCodedFactors(
        const CPUNativeQuantisedPackedWeights &packed, int chunk, int block, int column)
    {
        constexpr auto physical = CPUNativeQuantisedEncoding::Q4KSuperblockCoded;
        constexpr auto source = native_quantised_formats::Q4_K.codebook_id;
        using Ops = multi_scale::SIMD<Columns>;
        using L = coded_metadata::Lanes<Ops>;
        const CPUNativeQuantisedBlockGeometry geometry{
            preparedInterleavedBlockStride(physical, true, source),
            preparedSuperblockHeaderBytes(physical, source),
            static_cast<std::size_t>(packed.blocks_per_row)};
        const auto *base = packed.interleavedBase() + geometry.blockOffset(chunk, 0);
        const auto *planes = base + geometry.blockOffset(0, block) + preparedDataStride(physical, source);
        return coded_metadata::reconstruct<5, Ops>(
            q4kCodes<Columns>(planes, column),
            L::template superblockWords<5>(base + geometry.headerOffset(0, block), column));
    }
#endif

#if defined(__AVX512F__)
    /**
     * @brief Widen sixteen plain FP16 scales directly to FP32.
     */
    [[nodiscard]] LLAMINAR_ALWAYS_INLINE_SCALE inline __m512 loadPlainFP16Scales512(const uint16_t *primary) noexcept
    {
        return _mm512_cvtph_ps(_mm256_load_si256(
            reinterpret_cast<const __m256i *>(primary)));
    }

    /**
     * @brief Load sixteen inline per-block FP16 scale words.
     */
    [[nodiscard]] LLAMINAR_ALWAYS_INLINE_SCALE inline __m512 loadScales512(
        const CPUNativeQuantisedPackedWeights &,
        const uint16_t *primary) noexcept
    {
        return loadPlainFP16Scales512(primary);
    }

    /**
     * @brief Load sixteen effective scales from an admitted nibble block.
     */
    [[nodiscard]] LLAMINAR_ALWAYS_INLINE_SCALE inline __m512 loadScales512(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk, int block, int column)
    {
        if (packed.usesNibbleLUTSourceScale())
            return loadIQ4XSCodedScales<16>(packed, chunk, block, column);
        const auto *primary = packed.interleavedB(chunk, block, 0, 0) + packed.data_stride + 2 * column;
        const __m256i words = _mm256_load_si256(reinterpret_cast<const __m256i *>(primary));
        return _mm512_cvtph_ps(words);
    }
#endif

#if defined(__AVX2__)
    /**
     * @brief Widen eight plain FP16 scales directly to FP32.
     */
    [[nodiscard]] LLAMINAR_ALWAYS_INLINE_SCALE inline __m256 loadPlainFP16Scales256(const uint16_t *primary) noexcept
    {
        return _mm256_cvtph_ps(_mm_load_si128(
            reinterpret_cast<const __m128i *>(primary)));
    }

    /**
     * @brief Load eight inline per-block FP16 scale words.
     */
    [[nodiscard]] LLAMINAR_ALWAYS_INLINE_SCALE inline __m256 loadScales256(
        const CPUNativeQuantisedPackedWeights &,
        const uint16_t *primary) noexcept
    {
        return loadPlainFP16Scales256(primary);
    }

    /**
     * @brief Load eight effective scales from an admitted nibble block.
     */
    [[nodiscard]] LLAMINAR_ALWAYS_INLINE_SCALE inline __m256 loadScales256(
        const CPUNativeQuantisedPackedWeights &packed,
        int chunk, int block, int column)
    {
        if (packed.usesNibbleLUTSourceScale())
            return loadIQ4XSCodedScales<8>(packed, chunk, block, column);
        const auto *primary = packed.interleavedB(chunk, block, 0, 0) + packed.data_stride + 2 * column;
        const __m128i words = _mm_load_si128(reinterpret_cast<const __m128i *>(primary));
        return _mm256_cvtph_ps(words);
    }
#endif
} // namespace llaminar2::cpu::native_quantised
