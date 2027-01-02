/**
 * @file DeepSeekV41TestPictures.h
 * @brief Pictures from the integer formulas of scripts/deepseek41/make_image_golden.py, and the smallest writers of PNG and BMP files.
 */
#pragma once

#include "multimodal/ImageIO.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace llaminar2::test::dsv41
{
inline multimodal::RgbImage syntheticPicture(int w, int h)
{
    multimodal::RgbImage image{w, h, std::vector<std::uint8_t>(static_cast<std::size_t>(w) * h * 3)};
    for (long long y = 0; y < h; ++y)
        for (long long x = 0; x < w; ++x)
            for (int c = 0; c < 3; ++c) image.rgb[image.offset(int(x), int(y)) + c] = static_cast<std::uint8_t>((x * 7 + y * 13 + c * 101 + (x * y) % 37) & 255);
    return image;
}

/** @brief A ramp with a red disc, a blue bar and a green triangle. */
inline multimodal::RgbImage scenePicture(int w, int h)
{
    multimodal::RgbImage image{w, h, std::vector<std::uint8_t>(static_cast<std::size_t>(w) * h * 3)};
    const auto floorHalf = [](int v) { return v >= 0 ? v / 2 : -((1 - v) / 2); };
    const int s = std::max(1, std::min(w, h)), radius = s * 2 / 10;
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
        {
            std::array<int, 3> p{200 - 90 * y / h, 210 - 60 * x / w, 190 + 40 * y / h};
            const long long dx = x - w * 3 / 10, dy = y - h * 4 / 10;
            if (dx * dx + dy * dy < static_cast<long long>(radius) * radius) p = {214, 32, 28};
            if (y > h * 7 / 10 && y < h * 8 / 10) p = {24, 48, 200};
            const int slope = floorHalf(y - h * 2 / 10), at = x - w * 7 / 10;
            if (at + slope > 0 && at - slope < 0 && y > h * 2 / 10 && y < h * 6 / 10) p = {20, 150, 40};
            for (int c = 0; c < 3; ++c) image.rgb[image.offset(x, y) + c] = static_cast<std::uint8_t>(p[c]);
        }
    return image;
}

inline multimodal::RgbImage picture(const std::string &formula, int w, int h)
{
    if (formula == "synthetic") return syntheticPicture(w, h);
    if (formula == "scene") return scenePicture(w, h);
    throw std::invalid_argument("unknown test picture " + formula);
}

/** @brief Uncompressed 24-bit BMP. */
inline std::vector<std::uint8_t> bmpFile(const multimodal::RgbImage &image)
{
    const std::uint32_t line = (static_cast<std::uint32_t>(image.width) * 3 + 3) / 4 * 4, size = 54 + line * static_cast<std::uint32_t>(image.height);
    std::vector<std::uint8_t> out(size, 0);
    const auto put = [&](std::size_t at, std::uint32_t value, int bytes) { for (int i = 0; i < bytes; ++i) out[at + i] = static_cast<std::uint8_t>(value >> (8 * i)); };
    out[0] = 'B', out[1] = 'M';
    put(2, size, 4), put(10, 54, 4), put(14, 40, 4), put(18, static_cast<std::uint32_t>(image.width), 4), put(22, static_cast<std::uint32_t>(image.height), 4);
    put(26, 1, 2), put(28, 24, 2), put(34, size - 54, 4);
    for (int y = 0; y < image.height; ++y)
        for (int x = 0; x < image.width; ++x)
            for (int c = 0; c < 3; ++c) out[54 + static_cast<std::size_t>(image.height - 1 - y) * line + static_cast<std::size_t>(x) * 3 + c] = image.rgb[image.offset(x, y) + 2 - c];
    return out;
}

/** @brief PNG with stored (uncompressed) blocks. */
inline std::vector<std::uint8_t> pngFile(const multimodal::RgbImage &image)
{
    std::vector<std::uint8_t> out{0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    const auto big = [](std::vector<std::uint8_t> &to, std::uint32_t v) { for (int i = 3; i >= 0; --i) to.push_back(static_cast<std::uint8_t>(v >> (8 * i))); };
    const auto chunk = [&](std::string_view kind, const std::vector<std::uint8_t> &data) {
        big(out, static_cast<std::uint32_t>(data.size()));
        const auto from = out.size();
        out.insert(out.end(), kind.begin(), kind.end());
        out.insert(out.end(), data.begin(), data.end());
        std::uint32_t crc = ~0u;
        for (auto i = from; i < out.size(); ++i)
        {
            crc ^= out[i];
            for (int bit = 0; bit < 8; ++bit) crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
        big(out, ~crc);
    };
    std::vector<std::uint8_t> head;
    big(head, static_cast<std::uint32_t>(image.width)), big(head, static_cast<std::uint32_t>(image.height));
    head.insert(head.end(), {8, 2, 0, 0, 0});
    chunk("IHDR", head);
    std::vector<std::uint8_t> raw;
    for (int y = 0; y < image.height; ++y)
    {
        raw.push_back(0);
        const auto at = image.rgb.begin() + static_cast<std::ptrdiff_t>(image.offset(0, y));
        raw.insert(raw.end(), at, at + image.width * 3);
    }
    std::vector<std::uint8_t> packed{0x78, 0x01};
    std::uint32_t a = 1, b = 0;
    for (const auto v : raw) a = (a + v) % 65521, b = (b + a) % 65521;
    for (std::size_t at = 0; at < raw.size();)
    {
        const auto n = std::min<std::size_t>(65535, raw.size() - at);
        packed.push_back(at + n == raw.size());
        for (const auto v : {n, ~n}) packed.push_back(static_cast<std::uint8_t>(v)), packed.push_back(static_cast<std::uint8_t>(v >> 8));
        packed.insert(packed.end(), raw.begin() + static_cast<std::ptrdiff_t>(at), raw.begin() + static_cast<std::ptrdiff_t>(at + n));
        at += n;
    }
    big(packed, b << 16 | a);
    chunk("IDAT", packed);
    chunk("IEND", {});
    return out;
}
} // namespace llaminar2::test::dsv41
