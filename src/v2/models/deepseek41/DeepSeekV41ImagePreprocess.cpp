/**
 * @file DeepSeekV41ImagePreprocess.cpp
 * @brief Port of `plan_image_grid`, `load_image` and `image_token_types`.
 *
 * The grid takes the same double operations in the same order as Python, so every decision is the official one.
 */
#include "DeepSeekV41ImagePreprocess.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace llaminar2::deepseek41
{
namespace
{
constexpr int ceilDivide(int value, int by) noexcept { return (value + by - 1) / by; }

ImageGrid gridOf(int height, int width, const deepseek4::VisionPreprocessConfig &c)
{
    ImageGrid g{.vitH = height / c.patch, .vitW = width / c.patch};
    g.llmH = ceilDivide(g.vitH, c.merge);
    g.llmW = ceilDivide(g.vitW, c.merge);
    return g;
}
} // namespace

deepseek4::VisionPreprocessConfig imagePreprocessConfig(int patch, int merge, int minPixels)
{
    return {.patch = patch, .merge = merge, .min_pixels = minPixels, .max_tokens = kImageMaxTokens, .max_wh_ratio = 0};
}

ImageGrid planImageGrid(int pictureWidth, int pictureHeight, const deepseek4::VisionPreprocessConfig &c)
{
    if (pictureWidth <= 0 || pictureHeight <= 0) throw std::invalid_argument("DeepSeek-V4.1 image has no pixels");
    long long width = pictureWidth, height = pictureHeight;
    if (width * height < c.min_pixels)
    {
        const double ratio = std::pow(static_cast<double>(c.min_pixels) / static_cast<double>(width * height), 0.5);
        width = static_cast<long long>(static_cast<double>(width) * ratio);
        height = static_cast<long long>(static_cast<double>(height) * ratio);
    }
    const auto whole = [&](long long side) { return static_cast<int>((side + c.patch - 1) / c.patch * c.patch); };
    auto grid = gridOf(whole(height), whole(width), c);
    if (static_cast<long long>(grid.llmH) * (grid.llmW + 1) + 2 <= c.max_tokens) return grid;

    // solve_resize_ratio: the largest size with the same side ratio whose tokens fit.
    const double ratio = static_cast<double>(height) / static_cast<double>(width);
    const double mostWide = std::sqrt((c.max_tokens - 2) / ratio + 0.25) - 0.5, mostHigh = mostWide * ratio;
    const int cell = c.patch * c.merge;
    if (mostWide < 1.0) grid = gridOf((c.max_tokens - 2) / 2 * cell, cell, c);
    else if (mostHigh < 1.0) grid = gridOf(cell, (c.max_tokens - 3) * cell, c);
    else
    {
        const double beta = std::min(static_cast<double>(static_cast<long long>(std::floor(mostWide)) * cell) / static_cast<double>(width),
                                     static_cast<double>(static_cast<long long>(std::floor(mostHigh)) * cell) / static_cast<double>(height));
        const auto fitted = [&](long long side) { return static_cast<int>(std::floor(static_cast<double>(side) * beta / c.patch)) * c.patch; };
        grid = gridOf(fitted(height), fitted(width), c);
    }
    if (grid.vitH <= 0 || grid.vitW <= 0 || grid.tokens() > c.max_tokens) throw std::invalid_argument("DeepSeek-V4.1 image does not fit the token budget");
    return grid;
}

deepseek4::PreparedImage prepareImage(const multimodal::RgbImage &image, const deepseek4::VisionPreprocessConfig &c)
{
    const auto grid = planImageGrid(image.width, image.height, c);
    deepseek4::PreparedImage out{.vit_h = grid.vitH, .vit_w = grid.vitW, .llm_h = grid.llmH, .llm_w = grid.llmW};
    constexpr std::uint8_t kGrey[3] = {127, 127, 127};
    out.pixels = multimodal::pad(image, grid.vitW * c.patch, grid.vitH * c.patch, kGrey);
    deepseek4::cutImagePatches(out.pixels, c.patch, out.patches);
    const auto role = [](deepseek4::ImageSentinel sentinel) { return static_cast<std::int32_t>(sentinel); };
    out.block.reserve(static_cast<std::size_t>(grid.tokens()));
    out.block.push_back(role(deepseek4::ImageSentinel::Start));
    for (int line = 0; line < grid.llmH; ++line)
    {
        out.block.insert(out.block.end(), static_cast<std::size_t>(grid.llmW), role(deepseek4::ImageSentinel::Image));
        out.block.push_back(role(deepseek4::ImageSentinel::NewLine));
    }
    out.block.push_back(role(deepseek4::ImageSentinel::End));
    out.perm.resize(static_cast<std::size_t>(grid.slots()));
    std::iota(out.perm.begin(), out.perm.end(), 0);
    return out;
}

int maxImageSlotsPerImage(const deepseek4::VisionPreprocessConfig &c) noexcept
{
    // h * (w + 1) + 2 <= max_tokens: each line costs a newline, so one line holds the most rows.
    return c.max_tokens - 3;
}

int maxPatchesPerImage(const deepseek4::VisionPreprocessConfig &c) noexcept { return maxImageSlotsPerImage(c) * c.merge * c.merge; }
} // namespace llaminar2::deepseek41
