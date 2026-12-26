/**
 * @file DeviceFP32NumericalContract.h
 * @brief Cross-backend explicit-rounding primitives for GPU-aligned expert arithmetic.
 *
 * CUDA and HIP expose compatible round-to-nearest intrinsics, but the HIP
 * optimizer may still reassociate a completed result with its consumer. CPU
 * experts must execute the same program when ExpertOverlay moves a logical
 * expert between host and device tiers. These primitives therefore make every
 * published binary32 dependency edge explicit on CPU, CUDA and ROCm. Native
 * AArch64 register dependencies preserve those edges without volatile spills. CUDA
 * primitives also retain IEEE subnormal operands and results explicitly: the
 * translation unit's fast-math FTZ policy cannot override this byte contract.
 */

#pragma once

#include <cmath>
#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_FP32_CONTRACT_INLINE __device__ __forceinline__
#else
#define LLAMINAR_FP32_CONTRACT_INLINE inline
#endif

namespace llaminar2::device_fp32_contract
{
    /**
     * @brief Reinterpret one IEEE-754 binary32 word without a library call.
     * @param bits Exact binary representation.
     * @return Floating-point value carrying exactly @p bits.
     */
    LLAMINAR_FP32_CONTRACT_INLINE float floatFromBits(
        std::uint32_t bits) noexcept
    {
        union Word
        {
            std::uint32_t bits;
            float value;
        } word{};
        word.bits = bits;
        return word.value;
    }

    /**
     * @brief Reinterpret one binary32 value as its exact IEEE-754 word.
     * @param value Floating-point value to inspect.
     * @return Exact binary representation of @p value.
     */
    LLAMINAR_FP32_CONTRACT_INLINE std::uint32_t bitsFromFloat(
        float value) noexcept
    {
        union Word
        {
            float value;
            std::uint32_t bits;
        } word{};
        word.value = value;
        return word.bits;
    }

    /**
     * @brief Preserve one explicitly rounded binary32 intermediate.
     *
     * The empty GPU/CPU register dependency is a compiler boundary only; it
     * emits no memory traffic or synchronization. CUDA intrinsics already
     * retain this boundary, so CUDA returns the word directly. On x86 SSE,
     * scalar arithmetic has already rounded to binary32 in its XMM register;
     * AArch64 retains the same boundary in an FP/SIMD register. Making either
     * value an opaque register output prevents the next operation from
     * contracting it without forcing every Newton step through memory.
     *
     * @param value Result of one explicit binary32 arithmetic operation.
     * @return The identical binary32 word with its dependency edge retained.
     */
    LLAMINAR_FP32_CONTRACT_INLINE float persistRounded(float value) noexcept
    {
#if defined(__HIP_DEVICE_COMPILE__)
        asm volatile("" : "+v"(value));
#elif !defined(__CUDA_ARCH__) && defined(__SSE2__) && \
    (defined(__GNUC__) || defined(__clang__))
        asm volatile("" : "+x"(value));
#elif !defined(__CUDA_ARCH__) && defined(__aarch64__) && \
    (defined(__GNUC__) || defined(__clang__))
        asm volatile("" : "+w"(value));
#elif !defined(__CUDA_ARCH__)
        /*
         * Hosts without the x86 register constraint still require an explicit
         * binary32 storage boundary (in particular, extended x87 arithmetic).
         * This is the same arithmetic contract, not a different approximation.
         */
        volatile float rounded = value;
        return rounded;
#endif
        return value;
    }

    /**
     * @brief Multiply two values with one retained round-to-nearest boundary.
     * @details CUDA explicitly retains subnormal inputs and results under the
     * translation unit fast-math policy; HIP and CPU keep their existing RNE paths.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return Explicitly rounded binary32 product.
     */
    LLAMINAR_FP32_CONTRACT_INLINE float multiply(
        float lhs,
        float rhs) noexcept
    {
#if defined(__CUDA_ARCH__)
        // CUDA's --ftz=true also changes the rounded intrinsic to a flushing
        // instruction. The explicit RNE PTX form deliberately omits .ftz,
        // retaining subnormal inputs/results and forbidding contraction.
        float value;
        asm("mul.rn.f32 %0, %1, %2;"
            : "=f"(value) : "f"(lhs), "f"(rhs));
        return persistRounded(value);
#elif defined(__HIP_DEVICE_COMPILE__)
        return persistRounded(__fmul_rn(lhs, rhs));
#else
        return persistRounded(lhs * rhs);
#endif
    }

    /**
     * @brief Add two values with one retained round-to-nearest boundary.
     * @details CUDA explicitly retains subnormal inputs and results under the
     * translation unit fast-math policy; HIP and CPU keep their existing RNE paths.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return Explicitly rounded binary32 sum.
     */
    LLAMINAR_FP32_CONTRACT_INLINE float add(
        float lhs,
        float rhs) noexcept
    {
#if defined(__CUDA_ARCH__)
        // CUDA's --ftz=true also changes the rounded intrinsic to a flushing
        // instruction. The explicit RNE PTX form deliberately omits .ftz,
        // retaining subnormal inputs/results and forbidding contraction.
        float value;
        asm("add.rn.f32 %0, %1, %2;"
            : "=f"(value) : "f"(lhs), "f"(rhs));
        return persistRounded(value);
#elif defined(__HIP_DEVICE_COMPILE__)
        return persistRounded(__fadd_rn(lhs, rhs));
#else
        return persistRounded(lhs + rhs);
#endif
    }

    /**
     * @brief Subtract two values with one retained round-to-nearest boundary.
     * @details The same word as `add(lhs, -rhs)`. On CUDA the compiler cannot fold a negation into the
     * explicit instruction of add(), so that form costs one more instruction for the sign alone.
     * @param lhs Left operand.
     * @param rhs Right operand.
     * @return Explicitly rounded binary32 difference.
     */
    LLAMINAR_FP32_CONTRACT_INLINE float subtract(
        float lhs,
        float rhs) noexcept
    {
#if defined(__CUDA_ARCH__)
        float value;
        asm("sub.rn.f32 %0, %1, %2;"
            : "=f"(value) : "f"(lhs), "f"(rhs));
        return persistRounded(value);
#elif defined(__HIP_DEVICE_COMPILE__)
        return persistRounded(__fsub_rn(lhs, rhs));
#else
        return persistRounded(lhs - rhs);
#endif
    }

    /**
     * @brief Fused multiply-add with one retained round-to-nearest boundary.
     * @details CUDA explicitly retains subnormal inputs and results under the
     * translation unit fast-math policy; HIP and CPU keep their existing RNE paths.
     * @param lhs Multiplicand.
     * @param rhs Multiplier.
     * @param accumulator Addend.
     * @return Explicitly rounded `lhs * rhs + accumulator`.
     */
    LLAMINAR_FP32_CONTRACT_INLINE float fusedMultiplyAdd(
        float lhs,
        float rhs,
        float accumulator) noexcept
    {
#if defined(__CUDA_ARCH__)
        // CUDA's --ftz=true also changes the rounded intrinsic to a flushing
        // instruction. The explicit RNE PTX form deliberately omits .ftz,
        // retaining subnormal inputs/results and forbidding contraction.
        float value;
        asm("fma.rn.f32 %0, %1, %2, %3;"
            : "=f"(value) : "f"(lhs), "f"(rhs), "f"(accumulator));
        return persistRounded(value);
#elif defined(__HIP_DEVICE_COMPILE__)
        return persistRounded(__fmaf_rn(lhs, rhs, accumulator));
#else
        return persistRounded(std::fma(lhs, rhs, accumulator));
#endif
    }

    /**
     * @brief Compute a deterministic reciprocal for a value in [1, 2].
     *
     * Five fixed Newton iterations square the initial error below binary32
     * precision. Every dependency is explicitly rounded, so CUDA and ROCm
     * publish the same word instead of selecting vendor reciprocal estimates.
     *
     * @param denominator Finite value in the inclusive interval [1, 2].
     * @return Deterministic binary32 reciprocal.
     */
    LLAMINAR_FP32_CONTRACT_INLINE float reciprocalOneToTwo(
        float denominator) noexcept
    {
        float reciprocal = 0.75f;
#pragma unroll
        for (int iteration = 0; iteration < 5; ++iteration)
        {
            const float product = multiply(denominator, reciprocal);
            const float correction = subtract(2.0f, product);
            reciprocal = multiply(reciprocal, correction);
        }
        return reciprocal;
    }

    /**
     * @brief Compute a deterministic reciprocal for a positive binary32 value.
     *
     * The denominator is split into an exact power-of-two exponent and a
     * normalized mantissa in [1, 2). The mantissa uses the shared Newton tree;
     * the reciprocal exponent is then installed with integer bit arithmetic,
     * avoiding CUDA/HIP approximate division instructions entirely.
     *
     * Zero returns positive infinity and positive infinity returns zero, which
     * are their IEEE reciprocal results. Callers own any NaN or negative-input
     * rejection because those values are invalid for activation scales.
     *
     * @param denominator Positive finite value, zero, or positive infinity.
     * @return Deterministic reciprocal word.
     */
    LLAMINAR_FP32_CONTRACT_INLINE float reciprocalPositive(
        float denominator) noexcept
    {
        constexpr std::uint32_t kMantissaMask = 0x007fffffu;
        constexpr std::uint32_t kExponentMask = 0x7f800000u;
        constexpr std::uint32_t kPositiveInfinity = 0x7f800000u;

        const std::uint32_t denominator_bits = bitsFromFloat(denominator);
        std::uint32_t mantissa = denominator_bits & kMantissaMask;
        const int stored_exponent =
            static_cast<int>((denominator_bits & kExponentMask) >> 23u);
        if ((denominator_bits & 0x80000000u) != 0u)
            return floatFromBits(0x7fc00000u);
        if (stored_exponent == 255)
            return mantissa == 0u
                       ? 0.0f
                       : floatFromBits(0x7fc00000u);
        if (stored_exponent == 0 && mantissa == 0u)
            return floatFromBits(kPositiveInfinity);

        int unbiased_exponent = stored_exponent - 127;
        if (stored_exponent == 0)
        {
            // Normalize a positive subnormal by moving its highest set bit to
            // the implicit-one position. `__clz` is an exact integer primitive
            // on both device ISAs.
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
            const int shift = __clz(mantissa) - 8;
#else
            const int shift = __builtin_clz(mantissa) - 8;
#endif
            mantissa = (mantissa << shift) & kMantissaMask;
            unbiased_exponent = -126 - shift;
        }

        const float normalized = floatFromBits(
            (127u << 23u) | mantissa);
        const float normalized_reciprocal =
            reciprocalOneToTwo(normalized);
        const std::uint32_t reciprocal_bits =
            bitsFromFloat(normalized_reciprocal);
        const int target_exponent =
            static_cast<int>((reciprocal_bits & kExponentMask) >> 23u) -
            unbiased_exponent;
        const std::uint32_t reciprocal_mantissa =
            reciprocal_bits & kMantissaMask;
        if (target_exponent >= 255)
            return floatFromBits(kPositiveInfinity);
        if (target_exponent > 0)
        {
            return floatFromBits(
                (static_cast<std::uint32_t>(target_exponent) << 23u) |
                reciprocal_mantissa);
        }

        // Scale a tiny reciprocal into the subnormal range with one explicit
        // round-to-nearest-even integer shift.
        const int shift = 1 - target_exponent;
        if (shift >= 32)
            return 0.0f;
        const std::uint32_t significand =
            0x00800000u | reciprocal_mantissa;
        const std::uint32_t truncated = significand >> shift;
        const std::uint32_t remainder_mask =
            (std::uint32_t{1} << shift) - 1u;
        const std::uint32_t remainder = significand & remainder_mask;
        const std::uint32_t halfway =
            std::uint32_t{1} << (shift - 1);
        const std::uint32_t rounded =
            truncated +
            static_cast<std::uint32_t>(
                remainder > halfway ||
                (remainder == halfway && (truncated & 1u) != 0u));
        return floatFromBits(rounded);
    }
} // namespace llaminar2::device_fp32_contract

#undef LLAMINAR_FP32_CONTRACT_INLINE
