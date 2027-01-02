/**
 * @file DeepSeekV41PromptImages.h
 * @brief DeepSeek-V4.1 request images: decode, fit, expand the prompt and name the bank row of every position.
 *
 * Each placeholder token becomes one span in reading order: start, every line of aligner rows with its newline, end. All rows of a span
 * keep the placeholder's id; only the position map tells them apart. Bank rows 0 to 4 are the learned rows of the shared tower
 * (deepseek4::ImageSentinel; V4.1 names start, newline and end), the aligner rows of every image follow in prompt order.
 *
 * Prefix-cache keys: aligner row i of an image carries word i mod 4 of a SHA-256 over the version of this preprocessing, the identity of
 * the projector, the patch grid and the fitted RGB pixels. A key position keeps 31 bits of it, so four rows hold 124 bits; the smallest
 * image has 168 rows. Equal pictures give equal keys in every file format.
 */
#pragma once

#include "DeepSeekV41ImagePreprocess.h"
#include "../../multimodal/PromptImageEncoder.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

namespace llaminar2
{
class IPromptEmbeddingDeviceEncoder;
namespace deepseek4 { class DeepSeekV4VisionEncoder; }
} // namespace llaminar2

namespace llaminar2::deepseek41
{
/** @brief Bank rows of one request, the learned rows included: 16 of the largest images, or about 90 small ones. */
inline constexpr int kImageBankRows = 16384;

/** @brief Vision tower (CPU or card) and the V4.1 prompt expansion. Immutable; safe for concurrent requests. */
class DeepSeekV41PromptImageEncoder final : public multimodal::IPromptImageEncoder
{
public:
    /** @param tower Host tower: requests carry finished rows. @param bankRows Admitted rows of the participant's bank. */
    DeepSeekV41PromptImageEncoder(std::shared_ptr<const deepseek4::DeepSeekV4VisionEncoder> tower, int bankRows = kImageBankRows);
    /**
     * @param tower Card tower: requests carry patches, and the participant's admission stream writes the rows.
     * @param preprocess Geometry of the tower's projector.
     * @param imagesPerCall Most images that @p tower takes at once; a request with more is handed over in groups.
     */
    DeepSeekV41PromptImageEncoder(std::shared_ptr<const IPromptEmbeddingDeviceEncoder> tower, deepseek4::VisionPreprocessConfig preprocess, int imagesPerCall,
                                  int bankRows = kImageBankRows);

    const std::string &placeholderText() const noexcept override;
    std::int32_t placeholderToken() const noexcept override { return kImageToken; }
    /** @return Images that fit the bank when each one is as small as an image can be. */
    int maxImagesPerRequest() const noexcept override;
    multimodal::ExpandedPrompt expand(const std::vector<std::int32_t> &tokens, const std::vector<std::vector<std::uint8_t>> &images) const override;

private:
    std::shared_ptr<const deepseek4::DeepSeekV4VisionEncoder> host_;
    std::shared_ptr<const IPromptEmbeddingDeviceEncoder> card_;
    deepseek4::VisionPreprocessConfig preprocess_;
    std::uint64_t projector_ = 0;
    int bank_rows_ = 0;
};
} // namespace llaminar2::deepseek41
