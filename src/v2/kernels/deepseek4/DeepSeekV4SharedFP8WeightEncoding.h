#pragma once
/** @file DeepSeekV4SharedFP8WeightEncoding.h
 * @brief Cold preparation of E4M3 weights from the authoritative BF16 triplet.
 * Diagnostic conversion; this does not reconstruct the upstream checkpoint's codes.
 */
#include <algorithm>
#include <bit>
#include <cstddef>
#include <span>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "DeepSeekV4SharedFP8Geometry.h"
#include "utils/OpenMPUtils.h"

namespace llaminar2::deepseek4 {
struct SharedFP8WeightEncoding {
    /** @brief Fill caller-owned, already admitted data and scale planes. */
    static void pack(std::span<const std::uint16_t> source, unsigned rows, unsigned width,
        std::span<std::uint8_t> codes, std::span<std::uint8_t> scales)
    {
        const auto cells = std::size_t(rows) * width;
        if (!rows || !width || rows % block || width % block || source.size() != cells ||
            codes.size() != cells || scales.size() != cells / (block * block))
            throw std::invalid_argument("DeepSeek-V4 shared FP8 weight plane geometry");
        const auto value = [&](unsigned r, unsigned k) {
            return std::bit_cast<float>(std::uint32_t(source[std::size_t(r) * width + k]) << 16);
        };
        for (unsigned r = 0; r < rows; r += block)
            for (unsigned k = 0; k < width; k += block)
            {
                float peak = 0.f;
                for (auto i = r; i < r + block; ++i)
                    for (auto j = k; j < k + block; ++j)
                    {
                        const float x = value(i, j);
                        if (!std::isfinite(x))
                            throw std::invalid_argument("DeepSeek-V4 shared FP8 nonfinite weight");
                        peak = std::max(peak, std::abs(x));
                    }
                const auto exponent = scaleExponent(peak);
                scales[std::size_t(r / block) * (width / block) + k / block] = exponent;
                for (auto i = r; i < r + block; ++i)
                    for (auto j = k; j < k + block; ++j)
                        codes[std::size_t(i) * width + j] = encode(value(i, j), exponent);
            }
    }

    static constexpr unsigned block = 128;
    static constexpr unsigned maxCode = 126;

    /** @brief Prepare one logical matrix and fail if replacing its BF16 owner would change a bit. */
    static void packLosslessly(std::span<const std::uint16_t> source, unsigned rows, unsigned width,
        std::span<std::uint8_t> codes, std::span<std::uint8_t> scales)
    {
        const auto cells = std::size_t(rows) * width;
        if (!rows || !width || rows % block || width % block || source.size() != cells ||
            codes.size() != cells || scales.size() != cells / (block * block))
            throw std::invalid_argument("DeepSeek-V4 shared FP8 weight plane geometry");
        // A worker owns full row blocks to avoid concurrent cache-line writes.
        // Report invalid blocks after the team joins; never throw across OpenMP.
        int invalid = 0;
#ifdef _OPENMP
        // The loader may already have concurrent device producers. Bound each
        // team by available independent blocks and its current OpenMP budget.
        const int workers = std::min({8, omp_get_max_threads(), static_cast<int>(rows / block)});
        ::llaminar::v2::noteOpenMPTeamFork();
        #pragma omp parallel for schedule(static) reduction(|:invalid) num_threads(workers) if(workers > 1 && cells >= 1024u * 1024u)
#endif
        for (unsigned r = 0; r < rows; r += block)
            for (unsigned k = 0; k < width; k += block)
            {
                unsigned peak = 0;
                for (auto i = r; i < r + block; ++i)
                    for (auto j = k; j < k + block; ++j)
                        peak = std::max(peak, source[std::size_t(i) * width + j] & 0x7fffu);
                if (peak >= 0x7f80u) { invalid = 1; continue; }
                const auto exponent = scaleExponent(std::bit_cast<float>(std::uint32_t(peak) << 16));
                scales[std::size_t(r / block) * (width / block) + k / block] = exponent;
                for (auto i = r; i < r + block; ++i)
                    for (auto j = k; j < k + block; ++j)
                    {
                        const auto index = std::size_t(i) * width + j;
                        const auto code = exactCode(source[index], exponent);
                        if (code < 0) invalid = 1;
                        else codes[index] = static_cast<std::uint8_t>(code);
                    }
            }
        if (invalid)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 cannot replace a non-reconstructible BF16 plane");
    }

    /** @brief Place each Gate64/Up64 pair in one contiguous TMA operand.
     * Each half retains the exponent of its original N128 weight block. */
    static void interleaveGateUp(std::span<const std::uint8_t> gate,
        std::span<const std::uint8_t> up, std::span<const std::uint8_t> gateScales,
        std::span<const std::uint8_t> upScales, unsigned rows, unsigned width,
        std::span<std::uint8_t> paired, std::span<std::uint8_t> pairedScales)
    {
        constexpr unsigned half = block / 2;
        const auto cells = std::size_t(rows) * width;
        const auto scaleCells = cells / (block * block);
        if (!rows || !width || rows % block || width % block || gate.size() != cells ||
            up.size() != cells || gateScales.size() != scaleCells || upScales.size() != scaleCells ||
            paired.size() != 2 * cells || pairedScales.size() != 4 * scaleCells)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 paired plane geometry");
        const auto scaleWidth = width / block;
        for (unsigned r = 0; r < rows; r += half)
        {
            const auto codeOffset = std::size_t(r) * width;
            const auto scaleOffset = std::size_t(r / block) * scaleWidth;
            const auto pairedGate = SharedFP8Geometry::pairedRow(r, false);
            const auto pairedUp = SharedFP8Geometry::pairedRow(r, true);
            const auto pairScaleOffset = std::size_t(pairedGate / half) * scaleWidth;
            std::copy_n(gate.data() + codeOffset, std::size_t(half) * width, paired.data() + std::size_t(pairedGate) * width);
            std::copy_n(up.data() + codeOffset, std::size_t(half) * width, paired.data() + std::size_t(pairedUp) * width);
            std::copy_n(gateScales.data() + scaleOffset, scaleWidth, pairedScales.data() + pairScaleOffset);
            std::copy_n(upScales.data() + scaleOffset, scaleWidth, pairedScales.data() + pairScaleOffset + scaleWidth);
        }
    }

    static float positiveValue(unsigned code) noexcept {
        return code < 8 ? std::ldexp(float(code), -9)
                        : std::ldexp(1.f + float(code % 8) / 8.f, int(code / 8) - 7);
    }

    /** @brief Veto replacement of the BF16 owner unless every source bit is recoverable. */
    [[nodiscard]] static bool matchesBF16(std::span<const std::uint16_t> source,
        std::span<const std::uint8_t> codes, std::span<const std::uint8_t> scales,
        unsigned rows, unsigned width)
    {
        const auto cells = std::size_t(rows) * width;
        if (!rows || !width || rows % block || width % block || source.size() != cells ||
            codes.size() != cells || scales.size() != cells / (block * block))
            throw std::invalid_argument("DeepSeek-V4 shared FP8 round-trip geometry");
        for (unsigned r = 0; r < rows; ++r)
            for (unsigned k = 0; k < width; ++k)
            {
                const auto i = std::size_t(r) * width + k;
                const auto scale = scales[std::size_t(r / block) * (width / block) + k / block];
                if (std::bit_cast<std::uint32_t>(decode(codes[i], scale)) != (std::uint32_t(source[i]) << 16))
                    return false;
            }
        return true;
    }

    /** @brief Prepare independently aligned pool payloads without a temporary full triplet. */
    static void packPayloads(std::span<const std::uint16_t> gate,
        std::span<const std::uint16_t> up, std::span<const std::uint16_t> down,
        std::span<std::uint8_t> gateUpOutput, std::span<std::uint8_t> downOutput,
        std::span<std::uint8_t> staging)
    {
        using G = SharedFP8Geometry;
        constexpr auto paired = G::pairedGateUpPlane();
        constexpr auto downPlane = G::weightPlane(G::hidden, G::intermediate);
        if (gateUpOutput.size() != paired.bytes() || downOutput.size() != downPlane.bytes() ||
            staging.size() != G::packStagingBytes())
            throw std::invalid_argument("DeepSeek-V4 shared FP8 payload preparation extent");
        const auto disjoint = [](auto a, auto b) {
            const auto x = reinterpret_cast<std::uintptr_t>(a.data()), y = reinterpret_cast<std::uintptr_t>(b.data());
            return x <= y ? y - x >= a.size_bytes() : x - y >= b.size_bytes();
        };
        if (!disjoint(gateUpOutput, downOutput) || !disjoint(gateUpOutput, staging) || !disjoint(downOutput, staging))
            throw std::invalid_argument("DeepSeek-V4 shared FP8 payload preparation overlaps");
        for (const auto source : {gate, up, down})
            if (!disjoint(source, gateUpOutput) || !disjoint(source, downOutput) || !disjoint(source, staging))
                throw std::invalid_argument("DeepSeek-V4 shared FP8 preparation overlaps an immutable BF16 source");
        packGateUp(gate, up, gateUpOutput, staging);
        packDown(down, downOutput);
    }

    /** @brief Pack directly into the complete Gate/Up upload slot. */
    static void packGateUp(std::span<const std::uint16_t> gate, std::span<const std::uint16_t> up,
        std::span<std::uint8_t> gateUpOutput, std::span<std::uint8_t> staging)
    {
        using G = SharedFP8Geometry;
        constexpr auto single = G::weightPlane(G::intermediate, G::hidden);
        constexpr auto paired = G::pairedGateUpPlane();
        if (staging.size() != G::packStagingBytes() || gateUpOutput.size() != paired.bytes())
            throw std::invalid_argument("DeepSeek-V4 shared FP8 Gate/Up slot extent");
        const auto g = staging.first(single.bytes());
        const auto u = staging.last(single.bytes());
        packLosslessly(gate, G::intermediate, G::hidden, g.first(single.codes), g.last(single.scales));
        packLosslessly(up, G::intermediate, G::hidden, u.first(single.codes), u.last(single.scales));
        interleaveGateUp(g.first(single.codes), u.first(single.codes), g.last(single.scales),
            u.last(single.scales), G::intermediate, G::hidden, gateUpOutput.first(paired.codes),
            gateUpOutput.last(paired.scales));
    }

    /** @brief Pack directly into the complete Down upload slot. */
    static void packDown(std::span<const std::uint16_t> down, std::span<std::uint8_t> downOutput)
    {
        using G = SharedFP8Geometry;
        constexpr auto downPlane = G::weightPlane(G::hidden, G::intermediate);
        if (downOutput.size() != downPlane.bytes())
            throw std::invalid_argument("DeepSeek-V4 shared FP8 Down slot extent");
        packLosslessly(down, G::hidden, G::intermediate, downOutput.first(downPlane.codes),
            downOutput.last(downPlane.scales));
    }

    /** @brief Fill an admitted triplet using caller-owned cold staging for Gate and Up. */
    static void packTriplet(std::span<const std::uint16_t> gate,
        std::span<const std::uint16_t> up, std::span<const std::uint16_t> down,
        std::span<std::uint8_t> output, std::span<std::uint8_t> staging)
    {
        using G = SharedFP8Geometry;
        constexpr auto split = G::pairedGateUpPlane().bytes();
        if (output.size() != G::packedTripletBytes())
            throw std::invalid_argument("DeepSeek-V4 shared FP8 triplet preparation extent");
        packPayloads(gate, up, down, output.first(split), output.subspan(split), staging);
    }

    /** @brief Recover a finite packed value for a cold losslessness check. */
    [[nodiscard]] static float decode(std::uint8_t code, std::uint8_t exponent) {
        if ((code & 127u) == 127u || exponent == 0 || exponent == 255)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 invalid code or scale");
        const auto magnitude = std::ldexp(positiveValue(code & 127u), int(exponent) - 127);
        if (!std::isfinite(magnitude))
            throw std::invalid_argument("DeepSeek-V4 shared FP8 decoded weight overflow");
        return code & 128u ? -magnitude : magnitude;
    }

    static std::uint8_t scaleExponent(float peak) {
        if (!std::isfinite(peak) || peak < 0.f)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 requires finite BF16 weights");
        if (peak == 0.f) return 127;
        // Use FP64 here so a very small BF16 source cannot underflow before
        // rounding up to the nearest representable E8M0 power of two.
        int exponent;
        const auto mantissa = std::frexp(double(peak) / 448.0, &exponent);
        if (mantissa == 0.5) --exponent;
        if (exponent < -126) exponent = -126;
        return static_cast<std::uint8_t>(exponent + 127);
    }

    /** @brief Encode the exact scaled dyadic value, rejecting discarded significand bits. */
    static constexpr int exactCode(std::uint16_t bf16, std::uint8_t scale) noexcept {
        const unsigned exponent = (bf16 >> 7) & 255u;
        if (exponent == 255 || scale == 0 || scale == 255) return -1;
        unsigned sig = (bf16 & 127u) + (exponent ? 128u : 0u);
        const unsigned sign = (bf16 >> 8) & 128u;
        if (!sig) return static_cast<int>(sign);
        const int power = static_cast<int>(exponent ? exponent : 1) - 7 - scale;
        const int msb = static_cast<int>(std::bit_width(sig)) - 1;
        const int top = power + msb;
        if (top > 8 || top < -9) return -1;
        const int shift = top < -6 ? power + 9 : 3 - msb;
        if (shift < 0) {
            const unsigned n = static_cast<unsigned>(-shift);
            if (n >= 8 || (sig & ((1u << n) - 1u))) return -1;
            sig >>= n;
        } else {
            sig <<= shift;
        }
        const unsigned code = top < -6 ? sig : static_cast<unsigned>((top + 7) * 8) + sig - 8;
        return code < 127 ? static_cast<int>(code | sign) : -1;
    }

    static std::uint8_t encode(float value, std::uint8_t exponent) {
        if (!std::isfinite(value) || exponent == 0 || exponent == 255)
            throw std::invalid_argument("DeepSeek-V4 shared FP8 invalid value or scale");
        const auto magnitude = std::ldexp(double(std::abs(value)), 127 - int(exponent));
        unsigned lo = 0, hi = maxCode;
        while (lo + 1 < hi) {
            const auto mid = (lo + hi) / 2;
            if (positiveValue(mid) <= magnitude) lo = mid;
            else hi = mid;
        }
        const double lower = magnitude - positiveValue(lo);
        const double upper = positiveValue(hi) - magnitude;
        const unsigned code = lower < upper || (lower == upper && lo % 2 == 0) ? lo : hi;
        return static_cast<std::uint8_t>(code | (std::signbit(value) ? 128u : 0u));
    }
};
}
