/**
 * @file DeepSeekV41KVFormat.h
 * @brief Packed DeepSeek-V4.1 attention records and their official rounding.
 *
 * inference/model.py rounds stored attention state before any reader sees it, so a record holds the
 * rounded values losslessly. V4.1 changed every format relative to V4 (DeepSeekV4KVFormat.h):
 *
 *   Window KV (act_quant, block 32, UE8M0):     [E4M3 x dim][E8M0 x dim/32]           512 -> 528 bytes
 *   Compressed KV (fp4_act_quant, block 16,
 *                  E4M3 scale):                 [E2M1 nibbles][E4M3 scale x dim/16]   512 -> 288 bytes
 *   Index key (fp4_act_quant, block 32, E8M0):  [E2M1 nibbles][E8M0 x dim/32]         128 -> 68 bytes
 *
 * Rotary channels are rounded like all others and there is no Hadamard rotation. The compressed scale is
 * not a power of two: values are DIVIDED by it, because multiplying by a rounded reciprocal can cross an
 * E2M1 rounding boundary. Element 2i is the low nibble, 2i+1 the high one.
 *
 * Scalar primitives (codes, IEEE operations immune to CUDA FTZ) are shared with DeepSeek-V4.
 */
#pragma once

#include "kernels/deepseek4/DeepSeekV4KVFormat.h"

namespace llaminar2::deepseek41
{
namespace v4qat = ::llaminar2::deepseek4::qat;

/** @brief One correctly rounded binary32 quotient on host and device. */
DSV4_KV_HD float divRn(float a, float b)
{
#if defined(__CUDA_ARCH__)
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
#else
    return a / b;
#endif
}

/** @brief Raw sliding-window record: E4M3 values with one power-of-two scale per 32. */
struct WindowKVFormat
{
    static constexpr int kBlock = 32;
    int dim = 0; ///< Head width (512 in the release model).
    DSV4_KV_HD constexpr bool valid() const { return dim > 0 && dim % kBlock == 0; }
    DSV4_KV_HD constexpr int scaleOffset() const { return dim; }
    DSV4_KV_HD constexpr int bytes() const { return deepseek4::roundUpTo(dim + dim / kBlock, 4); }

    /** @brief Round @p values (FP32 x dim) and store them. */
    DSV4_KV_HD void pack(const float *values, std::uint8_t *record) const
    {
        for (int b = 0; b * kBlock < dim; ++b)
        {
            const float *x = values + b * kBlock;
            const int k = v4qat::fp8ScaleExponent(v4qat::absMax(x, kBlock));
            const float inverse = v4qat::exp2i(-k);
            for (int i = 0; i < kBlock; ++i) record[b * kBlock + i] = v4qat::encodeE4M3(v4qat::mulRn(x[i], inverse));
            record[scaleOffset() + b] = static_cast<std::uint8_t>(k + 127);
        }
    }
    /** @brief Exact stored value of channel @p i. */
    DSV4_KV_HD float value(const std::uint8_t *record, int i) const
    {
        return v4qat::mulRn(v4qat::decodeE4M3(record[i]), v4qat::exp2i(static_cast<int>(record[scaleOffset() + i / kBlock]) - 127));
    }
};

/** @brief Shared compressed record: E2M1 values with one E4M3 scale per 16. */
struct CompressedKVFormat
{
    static constexpr int kBlock = 16;
    int dim = 0; ///< Head width (512 in the release model).
    DSV4_KV_HD constexpr bool valid() const { return dim > 0 && dim % 32 == 0; }
    DSV4_KV_HD constexpr int scaleOffset() const { return dim / 2; }
    DSV4_KV_HD constexpr int bytes() const { return deepseek4::roundUpTo(dim / 2 + dim / kBlock, 4); }

    /** @brief E4M3 scale code of a block; the floor keeps even an all-zero block's scale nonzero. */
    DSV4_KV_HD static std::uint8_t scaleCode(float amax)
    {
        return v4qat::encodeE4M3(divRn(fmaxf(amax, 6.0f * 0.001953125f), 6.0f));
    }
    /** @brief Round @p values (FP32 x dim) and store them. */
    DSV4_KV_HD void pack(const float *values, std::uint8_t *record) const
    {
        for (int b = 0; b * kBlock < dim; ++b)
        {
            const float *x = values + b * kBlock;
            const std::uint8_t code = scaleCode(v4qat::absMax(x, kBlock));
            const float scale = v4qat::decodeE4M3(code);
            for (int i = 0; i < kBlock; i += 2)
                record[(b * kBlock + i) / 2] = static_cast<std::uint8_t>(
                    v4qat::encodeE2M1(divRn(x[i], scale)) | v4qat::encodeE2M1(divRn(x[i + 1], scale)) << 4);
            record[scaleOffset() + b] = code;
        }
    }
    /** @brief Exact stored value of channel @p i. */
    DSV4_KV_HD float value(const std::uint8_t *record, int i) const
    {
        return v4qat::mulRn(v4qat::decodeE2M1(static_cast<std::uint8_t>(record[i / 2] >> (i % 2 * 4) & 15)),
                            v4qat::decodeE4M3(record[scaleOffset() + i / kBlock]));
    }
};

/** @brief Index key and query rounding: E2M1 values with one power-of-two scale per 32. */
struct IndexKeyFormat
{
    static constexpr int kBlock = 32;
    int dim = 0; ///< Key width (128 in the release model).
    DSV4_KV_HD constexpr bool valid() const { return dim > 0 && dim % kBlock == 0; }
    DSV4_KV_HD constexpr int scaleOffset() const { return dim / 2; }
    DSV4_KV_HD constexpr int bytes() const { return deepseek4::roundUpTo(dim / 2 + dim / kBlock, 4); }

    /** @brief Round @p values (FP32 x dim, already rotated) and store them. */
    DSV4_KV_HD void pack(const float *values, std::uint8_t *record) const
    {
        for (int b = 0; b * kBlock < dim; ++b)
        {
            const float *x = values + b * kBlock;
            // The floor 6 * 2^-126 gives k >= -126, so 2^-k <= 2^126 and the stored byte is >= 1.
            const int k = v4qat::fp4ScaleExponent(v4qat::absMax(x, kBlock));
            const float inverse = v4qat::exp2i(-k);
            for (int i = 0; i < kBlock; i += 2)
                record[(b * kBlock + i) / 2] = static_cast<std::uint8_t>(
                    v4qat::encodeE2M1(v4qat::mulRn(x[i], inverse)) | v4qat::encodeE2M1(v4qat::mulRn(x[i + 1], inverse)) << 4);
            record[scaleOffset() + b] = static_cast<std::uint8_t>(k + 127);
        }
    }
    /** @brief Exact stored value of channel @p i. */
    DSV4_KV_HD float value(const std::uint8_t *record, int i) const
    {
        return v4qat::mulRn(v4qat::decodeE2M1(static_cast<std::uint8_t>(record[i / 2] >> (i % 2 * 4) & 15)),
                            v4qat::exp2i(static_cast<int>(record[scaleOffset() + i / kBlock]) - 127));
    }
};

static_assert(WindowKVFormat{512}.bytes() == 528);
static_assert(CompressedKVFormat{512}.bytes() == 288);
static_assert(IndexKeyFormat{128}.bytes() == 68);
} // namespace llaminar2::deepseek41
