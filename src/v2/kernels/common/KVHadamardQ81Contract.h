/**
 * @file KVHadamardQ81Contract.h
 * @brief Canonical always-on matrix-free Hadamard rotation contract for Q8_1 KV caches.
 *
 * Single source of truth shared by CUDA, ROCm, and CPU caches, attention kernels,
 * and persistent megakernels. Eliminates Q8_1 KV outlier quantization loss with:
 * - Zero rotation-matrix VRAM or constant-memory tables (fixed 256-bit sign mask D).
 * - Exact orthogonal transform R = (H_b / sqrt(b)) D on forward (K/V append & Q entry)
 *   and exact transpose R^T = D (H_b / sqrt(b)) on inverse (final O & FP16/FP32 dequant).
 * - Canonical width & Split-RoPE policy:
 *     * All V and all PostRotary K: full power-of-2 head-wide H_head (H64/H128/H256/...).
 *     * PreRotary K (read-time RoPE on [0..rotary_dim)): SplitNoPE64 — RoPE prefix
 *       [0..rotary_dim) stays unrotated for zero-cost read-time RoPE; NoPE tail
 *       [rotary_dim..head_dim) applies independent H64 blocks (e.g. 3 x H64 on QFN
 *       dims 64..255). If NoPE < 64 (or unaligned), K stays unrotated while V uses H_head.
 * - Cross-backend explicit IEEE-754 binary32 RNE butterfly edges and canonical Q8_1Block
 *   quantization so CPU, CUDA, ROCm, and persistent megakernels emit bit-identical blocks.
 */
#pragma once

#include "kernels/common/DeviceFP32NumericalContract.h"
#include "kernels/common/DeviceHalfMetadataContract.h"
#include "kernels/common/DeviceQ8ActivationNumericalContract.h"
#include "tensors/BlockStructures.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) && !defined(__HIPCC__)
#include <cuda_fp16.h>
#elif defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#endif

namespace llaminar2::kv_hadamard
{
#if defined(__CUDACC__) || defined(__HIPCC__)
#define LLAMINAR_KV_HADAMARD_HD __host__ __device__ __forceinline__
#define LLAMINAR_KV_HADAMARD_D __device__ __forceinline__
#else
#define LLAMINAR_KV_HADAMARD_HD inline
#define LLAMINAR_KV_HADAMARD_D inline
#endif

    /** @brief Explicit typed coordinate basis for native Q8_1 KV storage and views. */
    enum class KVHadamardBasis : std::uint8_t
    {
        None = 0,        ///< Spatial unrotated Q8_1 (raw non-cache Q8_1 tensors or PreRotary K with NoPE < 64).
        FullHead = 1,    ///< Full power-of-2 head-wide signed FWHT H_head (V always, PostRotary K always).
        SplitNoPE64 = 2, ///< PreRotary K: [0..rotary_dim) unrotated, [rotary_dim..head_dim) rotated in H64 blocks.
    };

    /** @brief Return a stable diagnostic name for a Q8_1 Hadamard basis. */
    [[nodiscard]] inline constexpr const char *kvHadamardBasisName(KVHadamardBasis basis) noexcept
    {
        switch (basis)
        {
        case KVHadamardBasis::None:
            return "none";
        case KVHadamardBasis::FullHead:
            return "full_head";
        case KVHadamardBasis::SplitNoPE64:
            return "split_nope64";
        }
        return "invalid";
    }

    /** @brief Immutable Q8_1 Hadamard storage policy bound to a cache or attention invocation. */
    struct KVHadamardQ81Policy
    {
        KVHadamardBasis k_basis = KVHadamardBasis::None;
        KVHadamardBasis v_basis = KVHadamardBasis::None;
        int head_dim = 0;
        int rotary_dim = 0;

        [[nodiscard]] constexpr bool anyRotated() const noexcept
        {
            return k_basis != KVHadamardBasis::None || v_basis != KVHadamardBasis::None;
        }

        [[nodiscard]] constexpr bool operator==(const KVHadamardQ81Policy &other) const noexcept
        {
            return k_basis == other.k_basis &&
                   v_basis == other.v_basis &&
                   head_dim == other.head_dim &&
                   rotary_dim == other.rotary_dim;
        }

        [[nodiscard]] constexpr bool operator!=(const KVHadamardQ81Policy &other) const noexcept
        {
            return !(*this == other);
        }
    };

    /** @return True iff @p width is a power of two >= 32. */
    [[nodiscard]] constexpr bool isPowerOfTwoAtLeast32(int width) noexcept
    {
        return width >= 32 && (width & (width - 1)) == 0;
    }

    /** @brief Resolve canonical always-on Hadamard basis for Q8_1 value storage. */
    [[nodiscard]] constexpr KVHadamardBasis resolveKVHadamardValueBasis(int head_dim) noexcept
    {
        return isPowerOfTwoAtLeast32(head_dim) ? KVHadamardBasis::FullHead : KVHadamardBasis::None;
    }

    /**
     * @brief Resolve canonical always-on Hadamard basis for Q8_1 key storage.
     *
     * PostRotary keys receive full head-wide H_head. PreRotary keys leave the
     * rotary prefix [0..rotary_dim) unrotated for zero-cost read-time RoPE and
     * apply independent H64 blocks across the NoPE tail when NoPE >= 64 and
     * both rotary_dim and NoPE are multiples of 64.
     */
    [[nodiscard]] constexpr KVHadamardBasis resolveKVHadamardKeyBasis(
        bool pre_rotary,
        int head_dim,
        int rotary_dim) noexcept
    {
        if (!pre_rotary)
            return isPowerOfTwoAtLeast32(head_dim) ? KVHadamardBasis::FullHead : KVHadamardBasis::None;
        const int nope_dim = head_dim - rotary_dim;
        if (head_dim > 0 && rotary_dim >= 0 && rotary_dim <= head_dim &&
            (rotary_dim % 64) == 0 && nope_dim >= 64 && (nope_dim % 64) == 0)
            return KVHadamardBasis::SplitNoPE64;
        return KVHadamardBasis::None;
    }

    /** @brief Compute canonical rotary_dim from head_dim and partial_rotary_factor. */
    [[nodiscard]] inline int resolveRotaryDim(int head_dim, float partial_rotary_factor) noexcept
    {
        if (head_dim <= 0)
            return 0;
        if (partial_rotary_factor <= 0.0f)
            return 0;
        if (partial_rotary_factor >= 1.0f)
            return head_dim;
        int dim = static_cast<int>(std::lround(static_cast<double>(head_dim) * static_cast<double>(partial_rotary_factor)));
        if (dim < 0)
            dim = 0;
        if (dim > head_dim)
            dim = head_dim;
        return dim;
    }

    /** @brief Resolve complete immutable Q8_1 Hadamard policy for a KV cache configuration. */
    [[nodiscard]] inline KVHadamardQ81Policy resolveKVHadamardPolicy(
        bool k_is_q8_1,
        bool v_is_q8_1,
        bool pre_rotary,
        float partial_rotary_factor,
        int head_dim) noexcept
    {
        const int rotary_dim = resolveRotaryDim(head_dim, partial_rotary_factor);
        KVHadamardQ81Policy out{};
        out.head_dim = head_dim;
        out.rotary_dim = rotary_dim;
        out.k_basis = k_is_q8_1
                          ? resolveKVHadamardKeyBasis(pre_rotary, head_dim, rotary_dim)
                          : KVHadamardBasis::None;
        out.v_basis = v_is_q8_1
                          ? resolveKVHadamardValueBasis(head_dim)
                          : KVHadamardBasis::None;
        return out;
    }

    /** @brief Validate that @p basis is representable for (@p head_dim, @p rotary_dim). */
    [[nodiscard]] constexpr bool isValidKVHadamardBasisForGeometry(
        KVHadamardBasis basis,
        int head_dim,
        int rotary_dim) noexcept
    {
        switch (basis)
        {
        case KVHadamardBasis::None:
            return head_dim > 0;
        case KVHadamardBasis::FullHead:
            return isPowerOfTwoAtLeast32(head_dim);
        case KVHadamardBasis::SplitNoPE64:
            return head_dim > 0 && rotary_dim >= 0 && rotary_dim <= head_dim &&
                   (rotary_dim % 64) == 0 && (head_dim - rotary_dim) >= 64 &&
                   ((head_dim - rotary_dim) % 64) == 0;
        }
        return false;
    }

    /**
     * @brief Validate that a stored Q8_1 key basis is compatible with a direct native attention reader.
     *
     * A PreRotary direct reader applies read-time RoPE to dims [0..rotary_dim) in-place,
     * which is illegal if those dimensions were mixed into the full head by FullHead.
     */
    [[nodiscard]] constexpr bool isCompatibleDirectKeyReadBasis(
        KVHadamardBasis stored_basis,
        bool pre_rotary_read,
        int head_dim,
        int rotary_dim) noexcept
    {
        if (!isValidKVHadamardBasisForGeometry(stored_basis, head_dim, rotary_dim))
            return false;
        if (pre_rotary_read && stored_basis == KVHadamardBasis::FullHead)
            return false;
        return true;
    }

    /**
     * @brief Fixed deterministic 256-bit diagonal sign mask D (zero VRAM / zero LUT).
     *
     * Derived from standard SplitMix64 mixing constants prior to measurement; bit
     * `(dim & 63)` of `kSignMaskWords[(dim >> 6) & 3]` == 1 flips the sign of coordinate `dim`.
     */
    inline constexpr std::uint64_t kSignMaskWords[4] = {
        0x9e3779b97f4a7c15ull, // dims 0..63
        0xbf58476d1ce4e5b9ull, // dims 64..127
        0x94d049bb133111ebull, // dims 128..191
        0xd6e8feb86659fd93ull, // dims 192..255
    };

    /** @return Exact 64-bit sign mask word for coordinate group `(dim >> 6) & 3` (zero VRAM / zero LUT). */
    LLAMINAR_KV_HADAMARD_HD std::uint64_t diagonalSignMaskWord(unsigned word_idx) noexcept
    {
        switch (word_idx & 3u)
        {
        case 0u:
            return 0x9e3779b97f4a7c15ull; // dims 0..63
        case 1u:
            return 0xbf58476d1ce4e5b9ull; // dims 64..127
        case 2u:
            return 0x94d049bb133111ebull; // dims 128..191
        default:
            return 0xd6e8feb86659fd93ull; // dims 192..255
        }
    }

    /** @return 1u when coordinate @p dim has a negative diagonal sign in D, else 0u. */
    LLAMINAR_KV_HADAMARD_HD std::uint32_t diagonalSignBit(int dim) noexcept
    {
        const unsigned u = static_cast<unsigned>(dim);
        return static_cast<std::uint32_t>((diagonalSignMaskWord(u >> 6u) >> (u & 63u)) & 1ull);
    }

    /** @brief Exact IEEE-754 float-to-bits conversion usable in both host and device code. */
    LLAMINAR_KV_HADAMARD_HD std::uint32_t hdBitsFromFloat(float value) noexcept
    {
        union Word
        {
            float value;
            std::uint32_t bits;
        } word{};
        word.value = value;
        return word.bits;
    }

    /** @brief Exact IEEE-754 bits-to-float conversion usable in both host and device code. */
    LLAMINAR_KV_HADAMARD_HD float hdFloatFromBits(std::uint32_t bits) noexcept
    {
        union Word
        {
            std::uint32_t bits;
            float value;
        } word{};
        word.bits = bits;
        return word.value;
    }

    /** @brief Cross-backend explicit RNE FP32 addition usable in both host and device code. */
    LLAMINAR_KV_HADAMARD_HD float hdAdd(float lhs, float rhs) noexcept
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return device_fp32_contract::add(lhs, rhs);
#else
        float result = lhs + rhs;
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
        asm volatile("" : "+x"(result));
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        asm volatile("" : "+w"(result));
#else
        volatile float rounded = result;
        result = rounded;
#endif
        return result;
#endif
    }

    /** @brief Cross-backend explicit RNE FP32 multiply usable in both host and device code. */
    LLAMINAR_KV_HADAMARD_HD float hdMul(float lhs, float rhs) noexcept
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return device_fp32_contract::multiply(lhs, rhs);
#else
        float result = lhs * rhs;
#if defined(__SSE2__) && (defined(__GNUC__) || defined(__clang__))
        asm volatile("" : "+x"(result));
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        asm volatile("" : "+w"(result));
#else
        volatile float rounded = result;
        result = rounded;
#endif
        return result;
#endif
    }

    /** @brief Cross-backend exact maximum-magnitude selection (subnormal-preserving). */
    LLAMINAR_KV_HADAMARD_HD float hdMaxAbs(float lhs, float rhs) noexcept
    {
        const std::uint32_t lhs_bits = hdBitsFromFloat(lhs) & 0x7fffffffu;
        const std::uint32_t rhs_bits = hdBitsFromFloat(rhs) & 0x7fffffffu;
        return hdFloatFromBits(lhs_bits > rhs_bits ? lhs_bits : rhs_bits);
    }

    /** @brief Cross-backend deterministic positive reciprocal matching device_fp32_contract::reciprocalPositive bit-for-bit. */
    LLAMINAR_KV_HADAMARD_HD float hdReciprocalPositive(float denominator) noexcept
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return device_fp32_contract::reciprocalPositive(denominator);
#else
        constexpr std::uint32_t kMantissaMask = 0x007fffffu;
        constexpr std::uint32_t kExponentMask = 0x7f800000u;
        constexpr std::uint32_t kPositiveInfinity = 0x7f800000u;

        const std::uint32_t denominator_bits = hdBitsFromFloat(denominator);
        std::uint32_t mantissa = denominator_bits & kMantissaMask;
        const int stored_exponent =
            static_cast<int>((denominator_bits & kExponentMask) >> 23u);
        if ((denominator_bits & 0x80000000u) != 0u)
            return hdFloatFromBits(0x7fc00000u);
        if (stored_exponent == 255)
            return mantissa == 0u ? 0.0f : hdFloatFromBits(0x7fc00000u);
        if (stored_exponent == 0 && mantissa == 0u)
            return hdFloatFromBits(kPositiveInfinity);

        int unbiased_exponent = stored_exponent - 127;
        if (stored_exponent == 0)
        {
            const int shift = __builtin_clz(mantissa) - 8;
            mantissa = (mantissa << shift) & kMantissaMask;
            unbiased_exponent = -126 - shift;
        }

        const float normalized = hdFloatFromBits((127u << 23u) | mantissa);
        float reciprocal = 0.75f;
        for (int iteration = 0; iteration < 5; ++iteration)
        {
            const float product = hdMul(normalized, reciprocal);
            const float correction = hdAdd(2.0f, -product);
            reciprocal = hdMul(reciprocal, correction);
        }
        const std::uint32_t reciprocal_bits = hdBitsFromFloat(reciprocal);
        const int target_exponent =
            static_cast<int>((reciprocal_bits & kExponentMask) >> 23u) - unbiased_exponent;
        const std::uint32_t reciprocal_mantissa = reciprocal_bits & kMantissaMask;
        if (target_exponent >= 255)
            return hdFloatFromBits(kPositiveInfinity);
        if (target_exponent > 0)
        {
            return hdFloatFromBits(
                (static_cast<std::uint32_t>(target_exponent) << 23u) | reciprocal_mantissa);
        }

        const int shift = 1 - target_exponent;
        if (shift >= 32)
            return 0.0f;
        const std::uint32_t significand = 0x00800000u | reciprocal_mantissa;
        const std::uint32_t truncated = significand >> shift;
        const std::uint32_t remainder_mask = (std::uint32_t{1} << shift) - 1u;
        const std::uint32_t remainder = significand & remainder_mask;
        const std::uint32_t halfway = std::uint32_t{1} << (shift - 1);
        const std::uint32_t rounded =
            truncated + static_cast<std::uint32_t>(
                            remainder > halfway ||
                            (remainder == halfway && (truncated & 1u) != 0u));
        return hdFloatFromBits(rounded);
#endif
    }

    /** @brief Apply exact bitwise diagonal sign flip D (zero FP rounding). */
    LLAMINAR_KV_HADAMARD_HD float applyDiagonalSign(float value, int dim) noexcept
    {
        const std::uint32_t bits = hdBitsFromFloat(value);
        return hdFloatFromBits(bits ^ (diagonalSignBit(dim) << 31u));
    }

    /** @brief Return exact canonical FP32 normalization factor 1 / sqrt(block_dim). */
    LLAMINAR_KV_HADAMARD_HD float invSqrtBlockWidth(int block_dim) noexcept
    {
        switch (block_dim)
        {
        case 32:
            return 0x1.6a09e6p-3f; // 1 / sqrt(32)
        case 64:
            return 0.125f; // exact 1 / 8
        case 128:
            return 0x1.6a09e6p-4f; // 1 / sqrt(128)
        case 256:
            return 0.0625f; // exact 1 / 16
        case 512:
            return 0x1.6a09e6p-5f; // 1 / sqrt(512)
        default:
            return 1.0f / std::sqrt(static_cast<float>(block_dim));
        }
    }

    /** @brief Canonical round-to-nearest-even binary16 bits from FP32 (cross-backend exact). */
    LLAMINAR_KV_HADAMARD_HD std::uint16_t encodeHalfRN(float value) noexcept
    {
#if defined(__CUDA_ARCH__)
        if ((hdBitsFromFloat(value) & 0x7fffffffu) == 0u)
            return 0u;
        return __half_as_ushort(__float2half_rn(value));
#else
        return canonicalPreparedHalfBits(value);
#endif
    }

    /** @brief Canonical binary16-to-FP32 decode (cross-backend exact). */
    LLAMINAR_KV_HADAMARD_HD float decodeHalfExact(std::uint16_t bits) noexcept
    {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
        return __half2float(__ushort_as_half(bits));
#else
        const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16u;
        int exponent = static_cast<int>((bits >> 10u) & 0x1fu);
        std::uint32_t mantissa = bits & 0x03ffu;
        std::uint32_t widened_bits = 0u;
        if (exponent == 0)
        {
            if (mantissa == 0u)
            {
                widened_bits = sign;
            }
            else
            {
                exponent = 1;
                while ((mantissa & 0x0400u) == 0u)
                {
                    mantissa <<= 1u;
                    --exponent;
                }
                mantissa &= 0x03ffu;
                widened_bits = sign |
                    (static_cast<std::uint32_t>(exponent + 112) << 23u) |
                    (mantissa << 13u);
            }
        }
        else if (exponent == 31)
        {
            widened_bits = sign | 0x7f800000u | (mantissa << 13u);
        }
        else
        {
            widened_bits = sign |
                (static_cast<std::uint32_t>(exponent + 112) << 23u) |
                (mantissa << 13u);
        }
        return hdFloatFromBits(widened_bits);
#endif
    }

    /** @brief Cross-backend exact FP32 round-to-nearest-even int32 clamped to [-127, 127]. */
    LLAMINAR_KV_HADAMARD_HD int quantizeScaledInt8(float value, float reciprocal_scale) noexcept
    {
        const float scaled = hdMul(value, reciprocal_scale);
        int q = 0;
#if defined(__CUDA_ARCH__)
        asm("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(scaled));
#elif defined(__HIP_DEVICE_COMPILE__)
        q = static_cast<int>(__float2int_rn(scaled));
#else
        q = static_cast<int>(std::nearbyint(scaled));
#endif
        if (q > 127)
            q = 127;
        else if (q < -127)
            q = -127;
        return q;
    }

    /**
     * @brief Derive canonical Q8_1 FP16 scale bits and FP32 reciprocal from block absmax.
     *
     * Exact zero blocks produce `d_bits = 0` and `reciprocal = 0.0f`. Positive blocks
     * clamp `absmax / 127` to the finite positive FP16 range `[2^-24, 65504]`, round
     * to binary16 RNE, and compute the deterministic reciprocal of the published FP16
     * scale so dequantization matches quantization on CPU, CUDA, and ROCm identically.
     */
    LLAMINAR_KV_HADAMARD_HD void deriveQ81BlockScale(
        float absmax,
        std::uint16_t &d_bits_out,
        float &reciprocal_out) noexcept
    {
        const bool nonzero = (hdBitsFromFloat(absmax) & 0x7fffffffu) != 0u;
        if (!nonzero)
        {
            d_bits_out = 0u;
            reciprocal_out = 0.0f;
            return;
        }
        const float raw = hdMul(
            absmax, MoEProjectionNumericalContract::q8_scale_multiplier);
        const float clamped = raw < 0x1p-24f ? 0x1p-24f : (raw > 65504.0f ? 65504.0f : raw);
        d_bits_out = encodeHalfRN(clamped);
        const float published = decodeHalfExact(d_bits_out);
        reciprocal_out = hdReciprocalPositive(published);
    }

    // =========================================================================
    // Host (CPU) Exact FP32 RNE Matrix-Free FWHT & Canonical Q8_1 Quantization
    // =========================================================================

    /** @brief Apply in-place ascending radix-2 FWHT butterfly + 1/sqrt(b) scale on [0..width). */
    inline void fwhtScaledInplaceHost(float *data, int width) noexcept
    {
        for (int stride = 1; stride < width; stride <<= 1)
        {
            const int step = stride << 1;
            for (int base = 0; base < width; base += step)
            {
                for (int j = 0; j < stride; ++j)
                {
                    const float a = data[base + j];
                    const float b = data[base + j + stride];
                    data[base + j] = hdAdd(a, b);
                    data[base + j + stride] = hdAdd(a, -b);
                }
            }
        }
        const float scale = invSqrtBlockWidth(width);
        for (int i = 0; i < width; ++i)
            data[i] = hdMul(data[i], scale);
    }

    /**
     * @brief Apply canonical forward Hadamard R = (H/sqrt(b)) D on one host head vector.
     * @param src Source head [head_dim]; may alias @p dst.
     * @param dst Destination head [head_dim].
     */
    inline void applyForwardHadamardHost(
        const float *src,
        float *dst,
        int head_dim,
        KVHadamardBasis basis,
        int rotary_dim = 0) noexcept
    {
        if (src != dst)
        {
            for (int i = 0; i < head_dim; ++i)
                dst[i] = src[i];
        }
        if (basis == KVHadamardBasis::None)
            return;
        if (basis == KVHadamardBasis::FullHead)
        {
            for (int i = 0; i < head_dim; ++i)
                dst[i] = applyDiagonalSign(dst[i], i);
            fwhtScaledInplaceHost(dst, head_dim);
            return;
        }
        // SplitNoPE64: leave [0..rotary_dim) untouched, apply H64 blocks across [rotary_dim..head_dim).
        for (int off = rotary_dim; off + 64 <= head_dim; off += 64)
        {
            for (int i = 0; i < 64; ++i)
                dst[off + i] = applyDiagonalSign(dst[off + i], off + i);
            fwhtScaledInplaceHost(dst + off, 64);
        }
    }

    /**
     * @brief Apply canonical inverse Hadamard R^T = D (H/sqrt(b)) on one host head vector.
     * @param src Source rotated head [head_dim]; may alias @p dst.
     * @param dst Destination spatial head [head_dim].
     */
    inline void applyInverseHadamardHost(
        const float *src,
        float *dst,
        int head_dim,
        KVHadamardBasis basis,
        int rotary_dim = 0) noexcept
    {
        if (src != dst)
        {
            for (int i = 0; i < head_dim; ++i)
                dst[i] = src[i];
        }
        if (basis == KVHadamardBasis::None)
            return;
        if (basis == KVHadamardBasis::FullHead)
        {
            fwhtScaledInplaceHost(dst, head_dim);
            for (int i = 0; i < head_dim; ++i)
                dst[i] = applyDiagonalSign(dst[i], i);
            return;
        }
        // SplitNoPE64: leave [0..rotary_dim) untouched, invert H64 blocks across [rotary_dim..head_dim).
        for (int off = rotary_dim; off + 64 <= head_dim; off += 64)
        {
            fwhtScaledInplaceHost(dst + off, 64);
            for (int i = 0; i < 64; ++i)
                dst[off + i] = applyDiagonalSign(dst[off + i], off + i);
        }
    }

    /** @brief Quantize 32 FP32 values into one canonical Q8_1Block (bit-identical to GPU). */
    inline void quantizeQ81Block32Host(const float *src32, Q8_1Block &dst) noexcept
    {
        float absmax = 0.0f;
        for (int i = 0; i < 32; ++i)
            absmax = hdMaxAbs(absmax, src32[i]);
        std::uint16_t d_bits = 0u;
        float inv_d = 0.0f;
        deriveQ81BlockScale(absmax, d_bits, inv_d);
        dst.d = d_bits;
        int sum_q = 0;
        if (d_bits == 0u)
        {
            for (int i = 0; i < 32; ++i)
                dst.qs[i] = 0;
            dst.sum_qs = 0;
            return;
        }
        for (int i = 0; i < 32; ++i)
        {
            const int q = quantizeScaledInt8(src32[i], inv_d);
            dst.qs[i] = static_cast<std::int8_t>(q);
            sum_q += q;
        }
        dst.sum_qs = static_cast<std::int16_t>(sum_q);
    }

    /** @brief Rotate one host head in canonical basis and emit `head_dim / 32` canonical Q8_1Blocks. */
    inline void quantizeHeadToQ81Host(
        const float *src_head,
        Q8_1Block *dst_blocks,
        float *scratch_head,
        int head_dim,
        KVHadamardBasis basis,
        int rotary_dim = 0) noexcept
    {
        applyForwardHadamardHost(src_head, scratch_head, head_dim, basis, rotary_dim);
        const int blocks = head_dim / 32;
        for (int b = 0; b < blocks; ++b)
            quantizeQ81Block32Host(scratch_head + b * 32, dst_blocks[b]);
    }

    /** @brief Dequantize `head_dim / 32` Q8_1Blocks and apply inverse Hadamard R^T to spatial FP32. */
    inline void dequantizeHeadFromQ81Host(
        const Q8_1Block *src_blocks,
        float *dst_head,
        int head_dim,
        KVHadamardBasis basis,
        int rotary_dim = 0) noexcept
    {
        const int blocks = head_dim / 32;
        for (int b = 0; b < blocks; ++b)
        {
            const float d = decodeHalfExact(src_blocks[b].d);
            for (int i = 0; i < 32; ++i)
                dst_head[b * 32 + i] = hdMul(d, static_cast<float>(src_blocks[b].qs[i]));
        }
        applyInverseHadamardHost(dst_head, dst_head, head_dim, basis, rotary_dim);
    }

    // =========================================================================
    // Device (CUDA / HIP) Matrix-Free FWHT & Canonical Q8_1Block Helpers
    // =========================================================================
#if defined(__CUDACC__) || defined(__HIPCC__)

    /** @brief Exchange one float inside a 32-lane mathematical subgroup on CUDA or HIP. */
    LLAMINAR_KV_HADAMARD_D float shflXor32(float value, int mask) noexcept
    {
#if defined(__HIPCC__)
        return __shfl_xor(value, mask, 32);
#else
        return __shfl_xor_sync(0xffffffffu, value, mask, 32);
#endif
    }

    /** @brief Exchange one int32 inside a 32-lane mathematical subgroup on CUDA or HIP. */
    LLAMINAR_KV_HADAMARD_D int shflXor32Int(int value, int mask) noexcept
    {
#if defined(__HIPCC__)
        return __shfl_xor(value, mask, 32);
#else
        return __shfl_xor_sync(0xffffffffu, value, mask, 32);
#endif
    }

    /** @brief Exact warp-32 FWHT butterfly stages stride = 1, 2, 4, 8, 16 (zero SMEM, zero barriers). */
    LLAMINAR_KV_HADAMARD_D float fwhtWarp32Stages(float value, int lane) noexcept
    {
        namespace fp = device_fp32_contract;
#pragma unroll 1
        for (int stride = 1; stride < 32; stride <<= 1)
        {
            const float other = shflXor32(value, stride);
            value = (lane & stride) ? fp::add(other, -value) : fp::add(value, other);
        }
        return value;
    }

    /**
     * @brief Cooperative CTA forward Hadamard R = (H/sqrt(b)) D across threads `tid in [0..head_dim)`.
     *
     * All threads in the CTA MUST execute this function uniformly (barriers are CTA-wide).
     * Threads with `tid >= head_dim` participate in `__syncthreads()` safely and return `value`.
     * Uses warp shuffles for strides 1..16 and `smem_head[head_dim]` for strides >= 32.
     */
    LLAMINAR_KV_HADAMARD_D float applyForwardHadamardBlockCoop(
        float value,
        float *smem_head,
        int tid,
        int head_dim,
        KVHadamardBasis basis,
        int rotary_dim = 0) noexcept
    {
        if (basis == KVHadamardBasis::None)
            return value;
        namespace fp = device_fp32_contract;
        const bool split = (basis == KVHadamardBasis::SplitNoPE64);
        const int start_dim = split ? rotary_dim : 0;
        const int block_width = split ? 64 : head_dim;
        const bool active = (tid >= start_dim) && (tid < head_dim);
        if (active)
        {
            value = applyDiagonalSign(value, tid);
            value = fwhtWarp32Stages(value, tid & 31);
        }
#pragma unroll 1
        for (int stride = 32; stride < block_width; stride <<= 1)
        {
            if (active)
                smem_head[tid] = value;
            __syncthreads();
            if (active)
            {
                const float other = smem_head[tid ^ stride];
                value = (tid & stride) ? fp::add(other, -value) : fp::add(value, other);
            }
            __syncthreads();
        }
        if (active)
            value = fp::multiply(value, invSqrtBlockWidth(block_width));
        return value;
    }

    /**
     * @brief Cooperative CTA inverse Hadamard R^T = D (H/sqrt(b)) across threads `tid in [0..head_dim)`.
     *
     * Exact transpose of @ref applyForwardHadamardBlockCoop. All threads in the CTA MUST
     * participate uniformly in the `__syncthreads()` barriers.
     */
    LLAMINAR_KV_HADAMARD_D float applyInverseHadamardBlockCoop(
        float value,
        float *smem_head,
        int tid,
        int head_dim,
        KVHadamardBasis basis,
        int rotary_dim = 0) noexcept
    {
        if (basis == KVHadamardBasis::None)
            return value;
        namespace fp = device_fp32_contract;
        const bool split = (basis == KVHadamardBasis::SplitNoPE64);
        const int start_dim = split ? rotary_dim : 0;
        const int block_width = split ? 64 : head_dim;
        const bool active = (tid >= start_dim) && (tid < head_dim);
        if (active)
            value = fwhtWarp32Stages(value, tid & 31);
#pragma unroll 1
        for (int stride = 32; stride < block_width; stride <<= 1)
        {
            if (active)
                smem_head[tid] = value;
            __syncthreads();
            if (active)
            {
                const float other = smem_head[tid ^ stride];
                value = (tid & stride) ? fp::add(other, -value) : fp::add(value, other);
            }
            __syncthreads();
        }
        if (active)
        {
            value = fp::multiply(value, invSqrtBlockWidth(block_width));
            value = applyDiagonalSign(value, tid);
        }
        return value;
    }

    /**
     * @brief Zero-SMEM, zero-barrier single-warp forward Hadamard for a full head in registers.
     *
     * Lane `lane in [0..31]` holds `vals[s]` = coordinate `s * 32 + lane` for `s in [0..Blocks-1]`
     * (`Blocks = HEAD_DIM / 32`, power of two: 2 for HD64, 4 for HD128, 8 for HD256).
     * Bit-identical to @ref applyForwardHadamardBlockCoop and @ref applyForwardHadamardHost.
     */
    template <int Blocks>
    LLAMINAR_KV_HADAMARD_D void applyForwardHadamardWarpRegs(
        float (&vals)[Blocks],
        int lane,
        KVHadamardBasis basis,
        int rotary_dim = 0) noexcept
    {
        static_assert(Blocks == 1 || Blocks == 2 || Blocks == 4 || Blocks == 8,
                      "Warp-register Hadamard requires power-of-2 block count in [1..8]");
        if (basis == KVHadamardBasis::None)
            return;
        namespace fp = device_fp32_contract;
        constexpr int HeadDim = Blocks * 32;
        if (basis == KVHadamardBasis::FullHead)
        {
#pragma unroll
            for (int s = 0; s < Blocks; ++s)
            {
                vals[s] = applyDiagonalSign(vals[s], s * 32 + lane);
                vals[s] = fwhtWarp32Stages(vals[s], lane);
            }
#pragma unroll
            for (int bstride = 1; bstride < Blocks; bstride <<= 1)
            {
#pragma unroll
                for (int base = 0; base < Blocks; base += (bstride << 1))
                {
#pragma unroll
                    for (int j = 0; j < bstride; ++j)
                    {
                        const float a = vals[base + j];
                        const float b = vals[base + j + bstride];
                        vals[base + j] = fp::add(a, b);
                        vals[base + j + bstride] = fp::add(a, -b);
                    }
                }
            }
            const float scale = invSqrtBlockWidth(HeadDim);
#pragma unroll
            for (int s = 0; s < Blocks; ++s)
                vals[s] = fp::multiply(vals[s], scale);
            return;
        }
        // SplitNoPE64: rotary_blocks = rotary_dim / 32 (even), each pair (2k, 2k+1) >= rotary_blocks is one H64.
        const int rotary_blocks = rotary_dim >> 5;
#pragma unroll
        for (int s = 0; s < Blocks; s += 2)
        {
            if (s >= rotary_blocks && (s + 1) < Blocks)
            {
                float a = fwhtWarp32Stages(applyDiagonalSign(vals[s], s * 32 + lane), lane);
                float b = fwhtWarp32Stages(applyDiagonalSign(vals[s + 1], (s + 1) * 32 + lane), lane);
                vals[s] = fp::multiply(fp::add(a, b), 0.125f);
                vals[s + 1] = fp::multiply(fp::add(a, -b), 0.125f);
            }
        }
    }

    /**
     * @brief Zero-SMEM, zero-barrier single-warp inverse Hadamard R^T for a full head in registers.
     *
     * Exact transpose of @ref applyForwardHadamardWarpRegs.
     */
    template <int Blocks>
    LLAMINAR_KV_HADAMARD_D void applyInverseHadamardWarpRegs(
        float (&vals)[Blocks],
        int lane,
        KVHadamardBasis basis,
        int rotary_dim = 0) noexcept
    {
        static_assert(Blocks == 1 || Blocks == 2 || Blocks == 4 || Blocks == 8,
                      "Warp-register Hadamard requires power-of-2 block count in [1..8]");
        if (basis == KVHadamardBasis::None)
            return;
        namespace fp = device_fp32_contract;
        constexpr int HeadDim = Blocks * 32;
        if (basis == KVHadamardBasis::FullHead)
        {
#pragma unroll
            for (int s = 0; s < Blocks; ++s)
                vals[s] = fwhtWarp32Stages(vals[s], lane);
#pragma unroll
            for (int bstride = 1; bstride < Blocks; bstride <<= 1)
            {
#pragma unroll
                for (int base = 0; base < Blocks; base += (bstride << 1))
                {
#pragma unroll
                    for (int j = 0; j < bstride; ++j)
                    {
                        const float a = vals[base + j];
                        const float b = vals[base + j + bstride];
                        vals[base + j] = fp::add(a, b);
                        vals[base + j + bstride] = fp::add(a, -b);
                    }
                }
            }
            const float scale = invSqrtBlockWidth(HeadDim);
#pragma unroll
            for (int s = 0; s < Blocks; ++s)
                vals[s] = applyDiagonalSign(fp::multiply(vals[s], scale), s * 32 + lane);
            return;
        }
        const int rotary_blocks = rotary_dim >> 5;
#pragma unroll
        for (int s = 0; s < Blocks; s += 2)
        {
            if (s >= rotary_blocks && (s + 1) < Blocks)
            {
                float a = fwhtWarp32Stages(vals[s], lane);
                float b = fwhtWarp32Stages(vals[s + 1], lane);
                vals[s] = applyDiagonalSign(fp::multiply(fp::add(a, b), 0.125f), s * 32 + lane);
                vals[s + 1] = applyDiagonalSign(fp::multiply(fp::add(a, -b), 0.125f), (s + 1) * 32 + lane);
            }
        }
    }

    /**
     * @brief Quantize 32 values across one 32-lane subgroup into one canonical Q8_1Block.
     *
     * Zero shared memory, zero CTA barriers. Emits bit-identical `(d, sum_qs, qs[32])`
     * to @ref quantizeQ81Block32Host across CPU, CUDA, and ROCm.
     */
    LLAMINAR_KV_HADAMARD_D void quantizeWarp32ToQ81Block(
        float value,
        Q8_1Block *dst_block,
        int lane) noexcept
    {
        float absmax = device_q8_activation_contract::maximumAbsoluteValue(value, 0.0f);
#pragma unroll 1
        for (int mask = 16; mask > 0; mask >>= 1)
            absmax = device_q8_activation_contract::maximumAbsoluteValue(absmax, shflXor32(absmax, mask));

        std::uint16_t d_bits = 0u;
        float inv_d = 0.0f;
        deriveQ81BlockScale(absmax, d_bits, inv_d);

        const int q = (d_bits != 0u) ? quantizeScaledInt8(value, inv_d) : 0;
        int sum_q = q;
#pragma unroll 1
        for (int mask = 16; mask > 0; mask >>= 1)
            sum_q += shflXor32Int(sum_q, mask);

        if (lane == 0)
        {
            dst_block->d = d_bits;
            dst_block->sum_qs = static_cast<std::int16_t>(sum_q);
        }
        dst_block->qs[lane] = static_cast<std::int8_t>(q);
    }

#endif // defined(__CUDACC__) || defined(__HIPCC__)

#undef LLAMINAR_KV_HADAMARD_HD
#undef LLAMINAR_KV_HADAMARD_D

} // namespace llaminar2::kv_hadamard
