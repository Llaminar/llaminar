/** @file MXFP4E4M3Operand.h
 * @brief Exact representability contract for a native MXFP4 block decoded
 * into a common-scale E4M3 tensor-core operand. This is not a restriction
 * on MXFP4 storage, decode, or other consumers of the native E8M0 plane.
 */
#pragma once
#include "tensors/MXFP4Format.h"

namespace llaminar2::mxfp4
{
    /** @brief Remove one common power of two, retaining every E2M1 magnitude.
     * At e=117 the smallest nonzero magnitude becomes 2^-6 (0x08);
     * at e=128 the largest becomes 384 (0x7c). No saturation or FTZ.
     */
    struct E4M3Operand final
    {
        static constexpr unsigned minExponent = 117;
        static constexpr unsigned maxExponent = 128;
        static constexpr float weightUnit = 1.0f / 32.0f;

        /** @brief Return the first rejected byte or the end of the last whole block.
         * Check full blocks on the staging reader before native repack. A zero
         * block has no significant exponent. Check eight scale bytes per branch
         * so ordinary loads do not have to examine the packed code payload.
         */
        [[nodiscard]] static std::size_t firstRejected(const std::uint8_t *bytes, std::size_t size) noexcept
        {
            constexpr std::size_t group = 8, stride = kSourceBlockBytes;
            const auto whole = size / stride * stride;
            const auto outside = [](std::uint8_t exponent) {
                return exponent - minExponent > maxExponent - minExponent;
            };
            std::size_t offset = 0;
            for (; whole - offset >= group * stride; offset += group * stride)
            {
                unsigned flagged = 0;
                for (std::size_t i = 0; i < group; ++i)
                    flagged |= outside(bytes[offset + i * stride]);
                if (flagged)
                    for (std::size_t i = 0; i < group; ++i)
                    {
                        const auto at = offset + i * stride;
                        if (outside(bytes[at]) && !codesAllZero(bytes + at + 1)) return at;
                    }
            }
            for (; offset < whole; offset += stride)
                if (outside(bytes[offset]) && !codesAllZero(bytes + offset + 1)) return offset;
            return whole;
        }
    };
}
