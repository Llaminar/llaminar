/**
 * @file DeepSeekV41ImagePreprocess.h
 * @brief DeepSeek-V4.1 image admission: patch grid, fitted pixels and the rows of one image span.
 *
 * Port of `inference/image_processor.py` of deepseek-ai/DeepSeek-V4.1-Flash-1214. Differences to DeepSeek-V4: rows in reading order
 * without padding, 1,024 tokens per image, no limit on the side ratio, and one token id for every row of a span. Decoding, resampling
 * and the cutting into patches are shared (multimodal/ImageIO.h, deepseek4::cutImagePatches). As in the official code, the EXIF
 * orientation is ignored and alpha is dropped without blending.
 */
#pragma once

#include "../deepseek4/DeepSeekV4ImagePreprocess.h"

namespace llaminar2::deepseek41
{
/** @brief `<｜deepseek_image｜>`: written once per image by the chat encoder, and the id of every row of an image span. */
inline constexpr std::int32_t kImageToken = 129264;
inline constexpr int kImageMaxTokens = 1024; ///< vision_max_n_token (official, fixed).

/** @brief Patch grid and token grid of one image. */
struct ImageGrid
{
    int vitH = 0, vitW = 0; ///< Patches.
    int llmH = 0, llmW = 0; ///< Aligner rows: ceil(patches / merge).
    /** @return Tokens of the span: start, then each line with its newline, then end. */
    [[nodiscard]] int tokens() const noexcept { return llmH * (llmW + 1) + 2; }
    /** @return Rows that the vision tower computes. */
    [[nodiscard]] int slots() const noexcept { return llmH * llmW; }
};

/** @return The geometry of V4.1 for the patch size, merge and least pixels of a projector. */
[[nodiscard]] deepseek4::VisionPreprocessConfig imagePreprocessConfig(int patch = 14, int merge = 3, int minPixels = 295936);

/** @brief `plan_image_grid`: a pure function of the picture's size. @throws std::invalid_argument for a size without pixels. */
[[nodiscard]] ImageGrid planImageGrid(int width, int height, const deepseek4::VisionPreprocessConfig &config);

/**
 * @brief `load_image` behind the decoder: fit the picture into its grid and cut it.
 * @return Patches, fitted pixels, the roles of the span's rows in @c block, and the identity in @c perm.
 */
[[nodiscard]] deepseek4::PreparedImage prepareImage(const multimodal::RgbImage &image, const deepseek4::VisionPreprocessConfig &config);

/** @return Most patches of one image: a single line of aligner rows. */
[[nodiscard]] int maxPatchesPerImage(const deepseek4::VisionPreprocessConfig &config) noexcept;
/** @return Most aligner rows of one image. */
[[nodiscard]] int maxImageSlotsPerImage(const deepseek4::VisionPreprocessConfig &config) noexcept;
} // namespace llaminar2::deepseek41
