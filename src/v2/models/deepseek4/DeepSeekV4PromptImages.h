/**
 * @file DeepSeekV4PromptImages.h
 * @brief DeepSeek-V4-Flash-Vision-Exp request image pipeline (IPromptImageEncoder).
 *
 * Each ``<｜deepseek_image｜>`` placeholder expands to a compressor-aligned
 * sentinel block (vLLM ``mm_preprocess.py``). The replacement bank holds one
 * learned row per sentinel type at its type index (the IMAGE slot repeats the
 * PAD vector and is never named) followed by every image's aligner rows in
 * block order; the position map names a bank row for each sentinel position.
 * The text graph overwrites only sentinel rows (DeepSeekV4PrimitiveStage
 * the HC expansion), routes them with ``exp_probs_b_vl`` and widens their raw window
 * to the whole image span.
 *
 * Tower placement (selectVisionTowerPlacement): with the host tower the encoder
 * returns host rows; with the CUDA device tower it returns device-produced rows
 * (PromptEmbeddingRowSource::Device) carrying only each image's prepared
 * patches, so the participant's admission stream encodes them into its bank.
 * Both use the same bank layout: sentinel rows 0..4, then each image's slots in
 * prompt order.
 */
#pragma once

#include "DeepSeekV4DeviceVisionTower.h"
#include "DeepSeekV4VisionEncoder.h"
#include "../../multimodal/PromptImageEncoder.h"

#include <memory>

namespace llaminar2::deepseek4
{
/** @brief Vision tower (host or CUDA device) plus DeepSeek-V4 prompt expansion. */
class DeepSeekV4PromptImageEncoder final : public multimodal::IPromptImageEncoder
{
public:
    /** @param encoder Loaded host vision tower (shared, immutable). */
    explicit DeepSeekV4PromptImageEncoder(std::shared_ptr<const DeepSeekV4VisionEncoder> encoder);

    /** @param tower Loaded device vision tower; requests carry device-produced rows. */
    explicit DeepSeekV4PromptImageEncoder(std::shared_ptr<const DeepSeekV4DeviceVisionTower> tower);

    /** @return Where this encoder's tower runs. */
    VisionTowerPlacement placement() const noexcept
    {
        return device_tower_ ? VisionTowerPlacement::CUDADevice : VisionTowerPlacement::Host;
    }

    const std::string &placeholderText() const noexcept override;
    std::int32_t placeholderToken() const noexcept override { return kImagePlaceholderToken; }
    int maxImagesPerRequest() const noexcept override { return kMaxImagesPerRequest; }
    multimodal::ExpandedPrompt expand(const std::vector<std::int32_t> &tokens,
                                      const std::vector<std::vector<std::uint8_t>> &images) const override;

    /**
     * @brief Expansion from already prepared images and their encoded rows (tests, diagnostics).
     * @param encoded Per image, [perm.size(), width] aligner rows in block order.
     * @param sentinels Learned rows for START, PAD, IMAGE (unused), NEWLINE, END.
     */
    static multimodal::ExpandedPrompt expandPrepared(const std::vector<std::int32_t> &tokens,
                                                     const std::vector<PreparedImage> &images,
                                                     const std::vector<std::vector<float>> &encoded,
                                                     const std::array<const std::vector<float> *, kImageSentinelCount> &sentinels,
                                                     int width);

    /**
     * @brief Device-tower expansion: the prompt and device-produced rows from prepared images.
     * @param images Prepared images with their patches (consumed into the payload).
     * @param producer Device tower that writes the rows at admission.
     * @details Same bank layout and position map as expandPrepared(). Each
     * image's content hash is FNV-1a over its grid and exact patch bytes;
     * each IMAGE row hashes (projector identity, image hash, slot index) and
     * each sentinel row (projector identity, type), so equal images under the
     * same validated projector give equal prefix keys and never match rows
     * another projector produced (producerIdentity()).
     */
    static multimodal::ExpandedPrompt expandForDevice(const std::vector<std::int32_t> &tokens,
                                                      std::vector<PreparedImage> images,
                                                      std::shared_ptr<const IPromptEmbeddingDeviceEncoder> producer);

private:
    std::shared_ptr<const DeepSeekV4VisionEncoder> encoder_;          ///< Host placement.
    std::shared_ptr<const DeepSeekV4DeviceVisionTower> device_tower_; ///< CUDA placement.
};
} // namespace llaminar2::deepseek4
