/**
 * @file CPUNativeQuantisedContributionContract.h
 * @brief SIMD publication contract for CPU-resident GPU-aligned NativeQuantised experts.
 *
 * ExpertOverlay may execute one prepared expert on CPU, CUDA, or ROCm in
 * adjacent epochs. The integer dot products are exact, but the surrounding
 * FP32 scale and asymmetric-minimum program must also retain the same rounding
 * boundaries or placement can change a sampled token. This file expresses the
 * device contribution program with native x86 and AArch64 SIMD while retaining
 * the established fused CPU program for non-expert, backend-native matrices.
 * Ordered CPU additions also retain serial operand precedence for adversarial
 * prequantized NaN scales; FP16 decoding alone does not define that precedence.
 * ISA-specific leaves share the same packed/numerical contract, not an
 * instruction-emulation layer or an alternative weight representation.
 */

#pragma once

#include "kernels/common/MoEProjectionNumericalContract.h"

#include <cstdint>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include "CPUNativeNEONContributionContract.h"
#elif defined(__AVX2__) || defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace llaminar2::cpu::native_quantised
{
#if defined(__AVX2__) || defined(__AVX512F__)
#if defined(__GNUC__) && !defined(__clang__)
    /**
     * Prevent contraction while requiring the per-block primitive to inline.
     *
     * These functions execute once per output vector and Q8 block. An
     * out-of-line call also forces the caller's live vector accumulators
     * through the stack at every block. Keep this arithmetic boundary inline
     * on both ISAs; the explicit rounded-register dependencies below preserve
     * the device contribution program without a function-call boundary.
     */
#define LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP                                      \
    __attribute__((always_inline, optimize("fp-contract=off", "no-associative-math")))
#define LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP_AVX2                                 \
    __attribute__((always_inline, optimize("fp-contract=off", "no-associative-math")))
#elif defined(__clang__)
#define LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP __attribute__((always_inline))
#define LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP_AVX2 __attribute__((always_inline))
#else
#define LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP
#define LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP_AVX2
#endif

    /**
     * @brief Retain one rounded AVX2 FP32 vector without memory traffic.
     *
     * An intrinsic names an instruction but does not, by itself, establish a
     * C++ dependency boundary.  GCC can still contract an immediately consumed
     * `_mm256_mul_ps` with the following `_mm256_add_ps` after the helper is
     * inlined.  The empty register dependency emits no instruction; it merely
     * makes the already-rounded product an observable compiler input/output so
     * the next arithmetic operation cannot absorb it.
     *
     * @param value Eight independently rounded binary32 lanes.
     * @return The identical lanes with the rounding boundary retained.
     */
    inline __m256 persistRoundedAVX2(__m256 value) noexcept
    {
#if defined(__GNUC__) || defined(__clang__)
        asm("" : "+x"(value));
        return value;
#else
        /*
         * The project builds with GCC or Clang on x86.  Keep a correctness-
         * first implementation for another compiler instead of silently
         * dropping the numerical contract; this branch is intentionally not
         * part of the tuned production binaries.
         */
        alignas(32) volatile float rounded[8];
        _mm256_store_ps(const_cast<float *>(rounded), value);
        return _mm256_load_ps(const_cast<const float *>(rounded));
#endif
    }

#if defined(__AVX512F__)
    /**
     * @brief Retain one rounded AVX-512 FP32 vector without memory traffic.
     * @param value Sixteen independently rounded binary32 lanes.
     * @return The identical lanes with the rounding boundary retained.
     */
    inline __m512 persistRoundedAVX512(__m512 value) noexcept
    {
#if defined(__GNUC__) || defined(__clang__)
        // This existing value boundary may use all32 EVEX vector registers.
        // Restricting it to the lower SSE register bank forces otherwise
        // unnecessary moves after AVX-512 products. The empty asm still only
        // materializes the same value: v adds no arithmetic or rounding edge.
        asm("" : "+v"(value));
        return value;
#else
        alignas(64) volatile float rounded[16];
        _mm512_store_ps(const_cast<float *>(rounded), value);
        return _mm512_load_ps(const_cast<const float *>(rounded));
#endif
    }
#endif

    /**
     * @brief Add AVX2 lanes with the original serial accumulator as source one.
     *
     * A fixed expression tree alone does not fix which distinct NaN payload
     * wins: a compiler may exchange commutative intrinsic operands. One VADDPS
     * with explicit source order preserves the original serial first-K payload
     * while retaining exactly the same finite arithmetic and rounding edge.
     * This is the arithmetic instruction, not a compiler barrier or NaN test.
     *
     * @param accumulator Earlier rounded value in the ordered K traversal.
     * @param contribution Later independently rounded value.
     * @return Rounded sum; the earlier payload wins when both operands are NaNs.
     */
    inline __m256 addOrderedAVX2(__m256 accumulator, __m256 contribution) noexcept
    {
        __m256 result;
        asm("vaddps {%2, %1, %0|%0, %1, %2}"
            : "=x"(result) : "x"(accumulator), "x"(contribution));
        return result;
    }

#if defined(__AVX512F__)
    /**
     * @brief Add AVX-512 lanes with the same serial NaN operand precedence.
     * @param accumulator Earlier rounded value in the ordered K traversal.
     * @param contribution Later independently rounded value.
     * @return One rounded sum, retaining the earlier of two NaN payloads.
     */
    inline __m512 addOrderedAVX512(__m512 accumulator, __m512 contribution) noexcept
    {
        __m512 result;
        asm("vaddps {%2, %1, %0|%0, %1, %2}"
            : "=v"(result) : "v"(accumulator), "v"(contribution));
        return result;
    }
#endif

    /**
     * @brief Append one symmetric 32-value block to eight AVX2 output lanes.
     * @param accumulator Running FP32 output lanes.
     * @param dot Exact signed INT32 dot products.
     * @param weight_scale FP16-derived weight scales.
     * @param activation_scale FP16-derived activation scale.
     * @param policy Backend-native or placement-invariant arithmetic policy.
     * @return Updated output lanes.
     */
    LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP_AVX2
    inline __m256 accumulateSingleScaleBlockAVX2(
        __m256 accumulator,
        __m256i dot,
        __m256 weight_scale,
        float activation_scale,
        CPUProjectionNumericalPolicy policy) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const __m256 activation = _mm256_set1_ps(activation_scale);
        const __m256 dot_fp32 = _mm256_cvtepi32_ps(dot);
        if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            /*
             * DeviceNativeQuantisedContributionContract rounds the complete block
             * before it enters the running K accumulator. Keeping the product
             * in a named intrinsic also prevents an AVX compiler from silently
             * recovering the backend-native FMA below.
             */
            const __m256 combined_scale = persistRoundedAVX2(
                _mm256_mul_ps(activation, weight_scale));
            const __m256 contribution = persistRoundedAVX2(
                _mm256_mul_ps(combined_scale, dot_fp32));
            return addOrderedAVX2(accumulator, contribution);
        }
        const __m256 combined_scale =
            _mm256_mul_ps(activation, weight_scale);
        return _mm256_fmadd_ps(dot_fp32, combined_scale, accumulator);
    }

    /**
     * @brief Compile-time-specialized variant of @ref accumulateSingleScaleBlockAVX2.
     *
     * Hoists the GPU-aligned vs BackendNative branch out of inner K-block loops so
     * BackendNative paths emit clean FMA sequences without per-block policy branches
     * while remaining 0-ULP bit-identical to @ref accumulateSingleScaleBlockAVX2.
     */
    template <CPUProjectionNumericalPolicy Policy>
    LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP_AVX2
    inline __m256 accumulateSingleScaleBlockAVX2Static(
        __m256 accumulator,
        __m256i dot,
        __m256 weight_scale,
        float activation_scale) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const __m256 activation = _mm256_set1_ps(activation_scale);
        const __m256 dot_fp32 = _mm256_cvtepi32_ps(dot);
        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            const __m256 combined_scale = persistRoundedAVX2(
                _mm256_mul_ps(activation, weight_scale));
            const __m256 contribution = persistRoundedAVX2(
                _mm256_mul_ps(combined_scale, dot_fp32));
            return addOrderedAVX2(accumulator, contribution);
        }
        const __m256 combined_scale =
            _mm256_mul_ps(activation, weight_scale);
        return _mm256_fmadd_ps(dot_fp32, combined_scale, accumulator);
    }

    /**
     * @brief Compile-time-specialized variant of @ref accumulateCorrectedSingleScaleBlockAVX2.
     */
    template <CPUProjectionNumericalPolicy Policy>
    LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP_AVX2
    inline __m256 accumulateCorrectedSingleScaleBlockAVX2Static(
        __m256 accumulator,
        __m256i dot,
        __m256 weight_scale,
        std::int32_t activation_sum,
        __m256 weight_min,
        float activation_scale) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const __m256 activation = _mm256_set1_ps(activation_scale);
        const __m256 dot_fp32 = _mm256_cvtepi32_ps(dot);
        if constexpr (Policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            const __m256 scaled_weight = persistRoundedAVX2(
                _mm256_mul_ps(activation, weight_scale));
            const __m256 dot_contribution = persistRoundedAVX2(
                _mm256_mul_ps(scaled_weight, dot_fp32));
            const __m256 scaled_min = persistRoundedAVX2(
                _mm256_mul_ps(activation, weight_min));
            const __m256 correction = persistRoundedAVX2(
                _mm256_mul_ps(
                    scaled_min,
                    _mm256_set1_ps(static_cast<float>(activation_sum))));
            const __m256 completed_block = persistRoundedAVX2(
                addOrderedAVX2(dot_contribution, correction));
            return addOrderedAVX2(accumulator, completed_block);
        }
        accumulator = _mm256_fmadd_ps(
            dot_fp32,
            _mm256_mul_ps(activation, weight_scale),
            accumulator);
        const __m256 activation_correction = _mm256_set1_ps(
            static_cast<float>(activation_sum) * activation_scale);
        return _mm256_fmadd_ps(
            activation_correction, weight_min, accumulator);
    }

    /**
     * @brief Append one asymmetric 32-value block to eight AVX2 output lanes.
     * @param accumulator Running FP32 output lanes.
     * @param dot Exact signed INT32 dot products.
     * @param weight_scale FP16-derived weight scales.
     * @param activation_sum Exact sum of the signed Q8 activation bytes.
     * @param weight_min FP16-derived additive weight minima.
     * @param activation_scale FP16-derived activation scale.
     * @param policy Backend-native or placement-invariant arithmetic policy.
     * @return Updated output lanes.
     */
    LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP_AVX2
    inline __m256 accumulateCorrectedSingleScaleBlockAVX2(
        __m256 accumulator,
        __m256i dot,
        __m256 weight_scale,
        std::int32_t activation_sum,
        __m256 weight_min,
        float activation_scale,
        CPUProjectionNumericalPolicy policy) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const __m256 activation = _mm256_set1_ps(activation_scale);
        const __m256 dot_fp32 = _mm256_cvtepi32_ps(dot);
        if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            const __m256 scaled_weight = persistRoundedAVX2(
                _mm256_mul_ps(activation, weight_scale));
            const __m256 dot_contribution = persistRoundedAVX2(
                _mm256_mul_ps(scaled_weight, dot_fp32));
            const __m256 scaled_min = persistRoundedAVX2(
                _mm256_mul_ps(activation, weight_min));
            const __m256 correction = persistRoundedAVX2(
                _mm256_mul_ps(
                    scaled_min,
                    _mm256_set1_ps(static_cast<float>(activation_sum))));
            const __m256 completed_block = persistRoundedAVX2(
                addOrderedAVX2(dot_contribution, correction));
            return addOrderedAVX2(accumulator, completed_block);
        }

        accumulator = _mm256_fmadd_ps(
            dot_fp32,
            _mm256_mul_ps(activation, weight_scale),
            accumulator);
        const __m256 activation_correction = _mm256_set1_ps(
            static_cast<float>(activation_sum) * activation_scale);
        return _mm256_fmadd_ps(
            activation_correction, weight_min, accumulator);
    }

#if defined(__AVX512F__)
    /**
     * @brief Append one symmetric 32-value block to sixteen AVX-512 lanes.
     * @param accumulator Running FP32 output lanes.
     * @param dot Exact signed INT32 dot products.
     * @param weight_scale FP16-derived weight scales.
     * @param activation_scale FP16-derived activation scale.
     * @param policy Backend-native or placement-invariant arithmetic policy.
     * @return Updated output lanes.
     */
    LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP
    inline __m512 accumulateSingleScaleBlockAVX512(
        __m512 accumulator,
        __m512i dot,
        __m512 weight_scale,
        float activation_scale,
        CPUProjectionNumericalPolicy policy) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const __m512 activation = _mm512_set1_ps(activation_scale);
        const __m512 dot_fp32 = _mm512_cvtepi32_ps(dot);
        if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            const __m512 combined_scale = persistRoundedAVX512(
                _mm512_mul_ps(activation, weight_scale));
            const __m512 contribution = persistRoundedAVX512(
                _mm512_mul_ps(combined_scale, dot_fp32));
            return addOrderedAVX512(accumulator, contribution);
        }
        const __m512 combined_scale =
            _mm512_mul_ps(activation, weight_scale);
        return _mm512_fmadd_ps(dot_fp32, combined_scale, accumulator);
    }

    /**
     * @brief Compile-time-specialized variant of @ref accumulateSingleScaleBlockAVX512.
     *
     * Hoists the GPU-aligned vs BackendNative branch out of inner K-block loops so
     * BackendNative paths avoid per-block inline-asm scheduling barriers while staying
     * bit-identical to @ref accumulateSingleScaleBlockAVX512.
     */
    template <bool GPUAligned>
#if defined(__GNUC__) || defined(__clang__)
    [[gnu::always_inline]]
#endif
    inline __m512 accumulateSingleScaleBlockAVX512Static(
        __m512 accumulator,
        __m512i dot,
        __m512 weight_scale,
        float activation_scale) noexcept
    {
        if constexpr (GPUAligned)
        {
            return accumulateSingleScaleBlockAVX512(
                accumulator, dot, weight_scale, activation_scale,
                CPUProjectionNumericalPolicy::GPUAlignedExpert);
        }
        else
        {
            const __m512 activation = _mm512_set1_ps(activation_scale);
            const __m512 dot_fp32 = _mm512_cvtepi32_ps(dot);
            const __m512 combined_scale =
                _mm512_mul_ps(activation, weight_scale);
            return _mm512_fmadd_ps(dot_fp32, combined_scale, accumulator);
        }
    }

    /**
     * @brief Append one asymmetric 32-value block to sixteen AVX-512 lanes.
     * @param accumulator Running FP32 output lanes.
     * @param dot Exact signed INT32 dot products.
     * @param weight_scale FP16-derived weight scales.
     * @param activation_sum Exact sum of the signed Q8 activation bytes.
     * @param weight_min FP16-derived additive weight minima.
     * @param activation_scale FP16-derived activation scale.
     * @param policy Backend-native or placement-invariant arithmetic policy.
     * @return Updated output lanes.
     */
    LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP
    inline __m512 accumulateCorrectedSingleScaleBlockAVX512(
        __m512 accumulator,
        __m512i dot,
        __m512 weight_scale,
        std::int32_t activation_sum,
        __m512 weight_min,
        float activation_scale,
        CPUProjectionNumericalPolicy policy) noexcept
    {
#if defined(__clang__)
#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
#endif
        const __m512 activation = _mm512_set1_ps(activation_scale);
        const __m512 dot_fp32 = _mm512_cvtepi32_ps(dot);
        if (policy == CPUProjectionNumericalPolicy::GPUAlignedExpert)
        {
            const __m512 scaled_weight = persistRoundedAVX512(
                _mm512_mul_ps(activation, weight_scale));
            const __m512 dot_contribution = persistRoundedAVX512(
                _mm512_mul_ps(scaled_weight, dot_fp32));
            const __m512 scaled_min = persistRoundedAVX512(
                _mm512_mul_ps(activation, weight_min));
            const __m512 correction = persistRoundedAVX512(
                _mm512_mul_ps(
                    scaled_min,
                    _mm512_set1_ps(static_cast<float>(activation_sum))));
            const __m512 completed_block = persistRoundedAVX512(
                addOrderedAVX512(dot_contribution, correction));
            return addOrderedAVX512(accumulator, completed_block);
        }

        accumulator = _mm512_fmadd_ps(
            dot_fp32,
            _mm512_mul_ps(activation, weight_scale),
            accumulator);
        const __m512 activation_correction = _mm512_set1_ps(
            static_cast<float>(activation_sum) * activation_scale);
        return _mm512_fmadd_ps(
            activation_correction, weight_min, accumulator);
    }
#endif

#undef LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP
#undef LLAMINAR_GPU_ALIGNED_EXPERT_EXACT_FP_AVX2
#endif // x86 intrinsic leaves; AArch64 is defined in the native NEON contract
} // namespace llaminar2::cpu::native_quantised
