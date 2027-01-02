/**
 * @file CPUNativeQuantisedX86GridTables.h
 * @brief x86-only compile-time compressed IQ2/IQ1/IQ3_XXS lookup tables and runtime
 *        AVX-512 VBMI/BITALG feature probe for compact multi-scale kernels.
 *
 * Kept separate from `CPUNativeQuantisedMultiScaleKernels.h` so the portable compact
 * multi-scale header stays byte-identical to its pinned stack/register admission fixtures.
 */
#pragma once

#if defined(__x86_64__) || defined(_M_X64)

#include <array>
#include <cstddef>
#include <cstdint>

#include "CPUNativeQuantisedDecode.h"

namespace llaminar2::cpu::native_quantised::multi_scale
{
    /**
     * @brief Compress an 8-byte IQ2 grid ({8, 25, 43} = {0x08, 0x19, 0x2B}) into 4 bytes.
     *
     * Each source byte has a unique high nibble `b >> 4` in `{0, 1, 2}` mapping back to
     * `{8, 25, 43}` via a 1-cycle `vpshufb`. Packing bytes 0..3 into bits `[1:0]` and
     * bytes 4..7 into bits `[5:4]` of each output byte halves L1d footprint and halves
     * gather counts on both AVX-512 (`1x vpgatherdd`, zero `vpermt2d`) and AVX2
     * (`1x vpgatherdd`, zero `vphaddd`/`vpermq`), with bit 7 guaranteed zero so both
     * `vpshufb(lut, p)` and `vpshufb(lut, vpsrlw(p, 4))` need zero masking.
     */
    template <size_t N>
    consteval std::array<std::uint32_t, N> makeIQ2Pack32(const std::uint64_t (&table)[N]) noexcept
    {
        std::array<std::uint32_t, N> out{};
        for (size_t i = 0; i < N; ++i)
        {
            const std::uint64_t g = table[i];
            std::uint32_t packed = 0;
            for (int b = 0; b < 4; ++b)
            {
                const std::uint8_t lo = static_cast<std::uint8_t>((g >> (b * 8)) & 0xFFu);
                const std::uint8_t hi = static_cast<std::uint8_t>((g >> ((b + 4) * 8)) & 0xFFu);
                const std::uint8_t lo_c = static_cast<std::uint8_t>(lo >> 4);
                const std::uint8_t hi_c = static_cast<std::uint8_t>(hi >> 4);
                packed |= static_cast<std::uint32_t>(lo_c | (hi_c << 4)) << (b * 8);
            }
            out[i] = packed;
        }
        return out;
    }

    template <size_t N>
    consteval bool verifyIQ2Pack32(const std::uint64_t (&src)[N],
                                   const std::array<std::uint32_t, N> &packed) noexcept
    {
        constexpr std::uint8_t kLut[3] = {8u, 25u, 43u};
        for (size_t i = 0; i < N; ++i)
        {
            const std::uint64_t g = src[i];
            const std::uint32_t p = packed[i];
            for (int b = 0; b < 4; ++b)
            {
                const std::uint8_t pb = static_cast<std::uint8_t>((p >> (b * 8)) & 0xFFu);
                const std::uint8_t lc = pb & 0x0Fu;
                const std::uint8_t hc = (pb >> 4) & 0x0Fu;
                if (lc > 2u || hc > 2u)
                    return false;
                if (kLut[lc] != static_cast<std::uint8_t>((g >> (b * 8)) & 0xFFu))
                    return false;
                if (kLut[hc] != static_cast<std::uint8_t>((g >> ((b + 4) * 8)) & 0xFFu))
                    return false;
            }
        }
        return true;
    }

    /**
     * @brief Compress the 8-byte IQ1_S/IQ1_M grid ({-1, 0, +1} -> +1 biased {0, 1, 2}) into 4 bytes.
     *
     * Unpacks directly via `p & 0x03030303` and `(p >> 4) & 0x03030303` with zero `vpshufb`,
     * zero `vpxor(sign80)`, 2x fewer gathers, and 2x smaller L1d footprint (8 KiB vs 16 KiB).
     */
    consteval std::array<std::uint32_t, 2048> makeIQ1SPack32() noexcept
    {
        std::array<std::uint32_t, 2048> out{};
        for (size_t i = 0; i < 2048; ++i)
        {
            const std::uint64_t g = iq1s_grid[i];
            std::uint32_t packed = 0;
            for (int b = 0; b < 4; ++b)
            {
                const std::uint8_t lo = static_cast<std::uint8_t>(((g >> (b * 8)) & 0xFFu) + 1u);
                const std::uint8_t hi = static_cast<std::uint8_t>(((g >> ((b + 4) * 8)) & 0xFFu) + 1u);
                packed |= static_cast<std::uint32_t>((lo & 0x03u) | ((hi & 0x03u) << 4)) << (b * 8);
            }
            out[i] = packed;
        }
        return out;
    }

    consteval bool verifyIQ1SPack32(const std::array<std::uint32_t, 2048> &packed) noexcept
    {
        for (size_t i = 0; i < 2048; ++i)
        {
            const std::uint64_t g = iq1s_grid[i];
            const std::uint32_t p = packed[i];
            for (int b = 0; b < 4; ++b)
            {
                const std::uint8_t pb = static_cast<std::uint8_t>((p >> (b * 8)) & 0xFFu);
                const std::uint8_t lo_exp = static_cast<std::uint8_t>(((g >> (b * 8)) & 0xFFu) + 1u);
                const std::uint8_t hi_exp = static_cast<std::uint8_t>(((g >> ((b + 4) * 8)) & 0xFFu) + 1u);
                if (lo_exp > 2u || hi_exp > 2u)
                    return false;
                if ((pb & 0x03u) != lo_exp || ((pb >> 4) & 0x03u) != hi_exp)
                    return false;
            }
        }
        return true;
    }

    alignas(64) inline constexpr std::array<std::uint32_t, 256> kIQ2XXSPack32 = makeIQ2Pack32(iq2xxs_grid);
    alignas(64) inline constexpr std::array<std::uint32_t, 512> kIQ2XSPack32 = makeIQ2Pack32(iq2xs_grid);
    alignas(64) inline constexpr std::array<std::uint32_t, 1024> kIQ2SPack32 = makeIQ2Pack32(iq2s_grid);
    alignas(64) inline constexpr std::array<std::uint32_t, 2048> kIQ1SPack32 = makeIQ1SPack32();

    static_assert(verifyIQ2Pack32(iq2xxs_grid, kIQ2XXSPack32), "kIQ2XXSPack32 exactness proof failed");
    static_assert(verifyIQ2Pack32(iq2xs_grid, kIQ2XSPack32), "kIQ2XSPack32 exactness proof failed");
    static_assert(verifyIQ2Pack32(iq2s_grid, kIQ2SPack32), "kIQ2SPack32 exactness proof failed");
    static_assert(verifyIQ1SPack32(kIQ1SPack32), "kIQ1SPack32 exactness proof failed");

    /**
     * @brief Nibble-packed 2x256-byte IQ3_XXS lookup tables for 2x-fewer AVX-512 VBMI `vpermt2b` lookups.
     *
     * Every byte of `iq3xxs_grid[256]` belongs strictly to `{4, 12, 20, 28, 36, 44, 52, 62}`, so `val >> 3`
     * maps bijectively onto `{0..7}`. Packing `(b0>>3) | ((b1>>3)<<4)` into Table 0 and `(b2>>3) | ((b3>>3)<<4)`
     * into Table 1 halves VBMI `vpermt2b` instructions (8 instead of 16 per 16-row strip) and guarantees bit 3
     * and bit 7 are zero in every byte (so `vpshufb(mag_lut, p)` and `vpshufb(mag_lut, p >> 4)` need zero `& 0x0F`).
     */
    consteval std::array<std::array<std::uint8_t, 256>, 2> makeIQ3XXSNibbleTables() noexcept
    {
        std::array<std::array<std::uint8_t, 256>, 2> out{};
        for (size_t idx = 0; idx < 256; ++idx)
        {
            const std::uint32_t g = llaminar2::iq3xxs_grid[idx];
            const std::uint8_t c0 = static_cast<std::uint8_t>(((g >> 0u) & 0xFFu) >> 3u);
            const std::uint8_t c1 = static_cast<std::uint8_t>(((g >> 8u) & 0xFFu) >> 3u);
            const std::uint8_t c2 = static_cast<std::uint8_t>(((g >> 16u) & 0xFFu) >> 3u);
            const std::uint8_t c3 = static_cast<std::uint8_t>(((g >> 24u) & 0xFFu) >> 3u);
            out[0][idx] = static_cast<std::uint8_t>(c0 | (c1 << 4u));
            out[1][idx] = static_cast<std::uint8_t>(c2 | (c3 << 4u));
        }
        return out;
    }

    consteval bool verifyIQ3XXSNibbleTables(
        const std::array<std::array<std::uint8_t, 256>, 2> &tables) noexcept
    {
        constexpr std::uint8_t kMag[8] = {4, 12, 20, 28, 36, 44, 52, 62};
        for (size_t idx = 0; idx < 256; ++idx)
        {
            const std::uint32_t g = llaminar2::iq3xxs_grid[idx];
            for (size_t p = 0; p < 2; ++p)
            {
                const std::uint8_t byte = tables[p][idx];
                const std::uint8_t lo = byte & 0x0Fu;
                const std::uint8_t hi = (byte >> 4u) & 0x0Fu;
                if (lo > 7u || hi > 7u)
                    return false;
                if (kMag[lo] != static_cast<std::uint8_t>((g >> ((2 * p + 0) * 8u)) & 0xFFu))
                    return false;
                if (kMag[hi] != static_cast<std::uint8_t>((g >> ((2 * p + 1) * 8u)) & 0xFFu))
                    return false;
            }
        }
        return true;
    }

    alignas(64) inline constexpr std::array<std::array<std::uint8_t, 256>, 2> kIQ3XXSNibbleTables =
        makeIQ3XXSNibbleTables();
    static_assert(verifyIQ3XXSNibbleTables(kIQ3XXSNibbleTables), "kIQ3XXSNibbleTables exactness proof failed");

    /**
     * @brief 2-plane 2-bit-packed IQ2 grid lookup tables for gather-free AVX-512 VBMI (`vpermt2b`).
     *
     * Every byte of `iq2xxs_grid` (256), `iq2xs_grid` (512), and `iq2s_grid` (1024) belongs strictly
     * to `{8, 25, 43}`, so each 8-weight entry compresses to 2 bytes (`plane 0` = weights `0..3`,
     * `plane 1` = weights `4..7`, 2 bits per weight `{0, 1, 2}`). One 64-byte `w0` ZMM holds all
     * 16 rows x 4 sub-blocks, letting `vpermt2b` decode all 64 sub-blocks in parallel with zero
     * `vpgatherdd` instructions.
     */
    template <size_t N>
    consteval std::array<std::array<std::uint8_t, N>, 2> makeIQ2Packed2Bit(
        const std::uint64_t (&table)[N]) noexcept
    {
        std::array<std::array<std::uint8_t, N>, 2> out{};
        for (size_t i = 0; i < N; ++i)
        {
            const std::uint64_t g = table[i];
            std::uint8_t p0 = 0;
            std::uint8_t p1 = 0;
            for (int k = 0; k < 4; ++k)
            {
                const std::uint8_t c_lo = static_cast<std::uint8_t>(((g >> (k * 8)) & 0xFFu) >> 4);
                const std::uint8_t c_hi = static_cast<std::uint8_t>(((g >> ((k + 4) * 8)) & 0xFFu) >> 4);
                p0 |= static_cast<std::uint8_t>(c_lo << (k * 2));
                p1 |= static_cast<std::uint8_t>(c_hi << (k * 2));
            }
            out[0][i] = p0;
            out[1][i] = p1;
        }
        return out;
    }

    template <size_t N>
    consteval bool verifyIQ2Packed2Bit(
        const std::uint64_t (&src)[N],
        const std::array<std::array<std::uint8_t, N>, 2> &packed) noexcept
    {
        constexpr std::uint8_t kLut[3] = {8u, 25u, 43u};
        for (size_t i = 0; i < N; ++i)
        {
            const std::uint64_t g = src[i];
            for (int plane = 0; plane < 2; ++plane)
            {
                const std::uint8_t byte = packed[plane][i];
                for (int k = 0; k < 4; ++k)
                {
                    const std::uint8_t code = static_cast<std::uint8_t>((byte >> (k * 2)) & 0x03u);
                    if (code > 2u)
                        return false;
                    const std::uint8_t exp = static_cast<std::uint8_t>((g >> ((plane * 4 + k) * 8)) & 0xFFu);
                    if (kLut[code] != exp)
                        return false;
                }
            }
        }
        return true;
    }

    alignas(64) inline constexpr std::array<std::array<std::uint8_t, 256>, 2> kIQ2XXSPacked2Bit =
        makeIQ2Packed2Bit(iq2xxs_grid);
    static_assert(verifyIQ2Packed2Bit(iq2xxs_grid, kIQ2XXSPacked2Bit), "kIQ2XXSPacked2Bit exactness proof failed");

    /**
     * @brief Cached runtime probe for AVX-512 VBMI (`vpermt2b`) + BITALG (`vpopcntb`).
     *
     * Safely gates `__attribute__((target("avx512vbmi,avx512bitalg")))` leaves so Cascade Lake
     * falls back cleanly while Ice Lake / Emerald Rapids / Zen 4+ get gather-free IQ3_XXS and
     * 3-instruction `vpopcntb` parity restoration.
     */
    [[nodiscard]] inline bool cpuSupportsAVX512VBMIBitalg() noexcept
    {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        static const bool supported = []() noexcept -> bool {
            __builtin_cpu_init();
            return __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512bitalg");
        }();
        return supported;
#else
        return false;
#endif
    }
} // namespace llaminar2::cpu::native_quantised::multi_scale

#endif // __x86_64__ || _M_X64
