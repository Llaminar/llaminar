/**
 * @file DeepSeekV4IndexQueryImage.h
 * @brief Immutable image at the counted ingress / competitive scorer boundary.
 *
 * The row slot belongs to the existing index query arena. The Hopper BF16
 * ingress can finish two whole heads in each query tile and publish codes
 * directly. Other members publish float heads. Never infer the producer
 * from mutable bytes: a prior replay can have written any bit pattern.
 */
#pragma once
#include <cstdint>
#include <stdexcept>

namespace llaminar2::deepseek4
{
    enum class IndexQueryImage : std::uint8_t { FloatHeads, SwizzledE4M3 };

    /** @brief Main query image: the transposed WGMMA reader consumes 32 compact
     * BF16 heads, each at the original 512-float pitch. Other geometries and
     * the independent window reader consume the original float heads. */
    enum class SparseQueryImage : std::uint8_t { FloatHeads, TransposedBF16 };

    [[nodiscard]] constexpr SparseQueryImage sparseQueryImage(bool grouped, bool compressedFused,
        int heads, int width, int rotary) noexcept
    {
        return grouped && compressedFused && heads == 32 && width == 512 && rotary == 64
            ? SparseQueryImage::TransposedBF16 : SparseQueryImage::FloatHeads;
    }

    /** @brief Storage ABI after quantization. No per-row flags or padding on the wire. */
    struct IndexQuerySlot final
    {
        static constexpr unsigned heads = 64, width = 128;
        static constexpr unsigned codeBytes = heads * width;
        static constexpr unsigned scaleOffset = codeBytes;
        static constexpr unsigned payloadBytes = scaleOffset + heads * sizeof(float);
        static constexpr unsigned strideBytes = heads * width * sizeof(float);
        static_assert(payloadBytes <= strideBytes && strideBytes % 16 == 0);
    };

    /** @brief Both the member resolver and the prepared edge must agree on this image. */
    [[nodiscard]] constexpr IndexQueryImage indexQueryImage(bool direct, bool wholeHeadProducer) noexcept
    {
        return direct && wholeHeadProducer ? IndexQueryImage::SwizzledE4M3 : IndexQueryImage::FloatHeads;
    }

    /** @brief Fail cold before an incorrectly bound scorer can consume stale storage. */
    constexpr void validateIndexQueryImage(IndexQueryImage image, bool direct)
    {
        if (image != IndexQueryImage::FloatHeads && !(direct && image == IndexQueryImage::SwizzledE4M3))
            throw std::invalid_argument("DeepSeek-V4 packed index query requires the counted direct scorer");
    }

    /** @brief Preserve the exact float ABI key, distinguish the compact operand at both incident roles. */
    [[nodiscard]] constexpr std::uint64_t mixIndexQueryImage(std::uint64_t key, IndexQueryImage image) noexcept
    {
        return image == IndexQueryImage::FloatHeads ? key : (key ^ 0x4551344d33513031ull) * 1099511628211ull;
    }
}
