/**
 * @file DeepSeekV4PromptImages.cpp
 * @brief Decode, preprocess and encode request images, then expand the prompt and build its bank.
 *
 * Host placement encodes on the CPU and returns host rows; device placement
 * returns the prepared patches as device-produced rows that the participant's
 * GPU tower encodes into its bank at request admission.
 */
#include "DeepSeekV4PromptImages.h"

#include "../../multimodal/ImageIO.h"
#include "../../utils/Logger.h"

#include <stdexcept>
#include <string>

namespace llaminar2::deepseek4
{
namespace
{
/** Decoded-image pixel ceiling: far above any admitted geometry, bounds decoder memory. */
constexpr std::uint64_t kMaxDecodedPixels = 64ull << 20;
const std::string kPlaceholderText = "<\xEF\xBD\x9C" "deepseek_image" "\xEF\xBD\x9C>";

/** @brief Position map and spans of an expanded prompt, with each image's first bank row. */
struct PromptBankLayout
{
    std::vector<std::int32_t> position_rows;
    std::vector<std::pair<int, int>> atomic_spans;
    std::vector<std::size_t> image_rows; ///< First bank row of each image (after the sentinel rows).
};

/**
 * @brief Walk the expanded prompt: sentinel positions name their type row, IMAGE
 *        slots the next row of the current image (block order).
 * @param slots IMAGE-slot count of each image, in prompt order.
 */
PromptBankLayout layoutPromptBank(const std::vector<std::int32_t> &tokens, const std::vector<std::size_t> &slots)
{
    PromptBankLayout out;
    out.position_rows.assign(tokens.size(), 0);
    std::size_t image = 0, slot = 0, next_row = kImageSentinelCount, image_base = 0;
    bool in_block = false;
    for (std::size_t p = 0; p < tokens.size(); ++p)
    {
        const auto token = tokens[p];
        if (!isImageSentinel(token)) continue;
        const auto type = static_cast<ImageSentinel>(token - kImageSentinelBase);
        if (type == ImageSentinel::Start)
        {
            if (image >= slots.size()) throw std::invalid_argument("prompt text contains an image START sentinel");
            image_base = next_row;
            out.image_rows.push_back(image_base);
            next_row += slots[image];
            slot = 0;
            in_block = true;
            out.atomic_spans.emplace_back(static_cast<int>(p), static_cast<int>(p));
        }
        if (type == ImageSentinel::Image)
        {
            if (!in_block || slot >= slots[image])
                throw std::invalid_argument("prompt text contains an IMAGE sentinel outside an image");
            out.position_rows[p] = static_cast<std::int32_t>(image_base + slot + 1);
            ++slot;
            continue;
        }
        out.position_rows[p] = static_cast<std::int32_t>(token - kImageSentinelBase) + 1;
        if (type == ImageSentinel::End)
        {
            if (!in_block || slot != slots[image]) throw std::invalid_argument("prompt text contains an image END sentinel");
            in_block = false;
            out.atomic_spans.back().second = static_cast<int>(p) + 1;
            ++image;
        }
    }
    if (image != slots.size()) throw std::invalid_argument("prompt text breaks an image block");
    return out;
}

/** @brief FNV-1a accumulation over raw bytes. */
void fnv1a(std::uint64_t &hash, const void *data, std::size_t bytes)
{
    const auto *byte = static_cast<const unsigned char *>(data);
    for (std::size_t i = 0; i < bytes; ++i) hash = (hash ^ byte[i]) * 1099511628211ull;
}
} // namespace

DeepSeekV4PromptImageEncoder::DeepSeekV4PromptImageEncoder(std::shared_ptr<const DeepSeekV4VisionEncoder> encoder)
    : encoder_(std::move(encoder))
{
    if (!encoder_) throw std::invalid_argument("DeepSeek-V4 prompt images require a vision encoder");
}

DeepSeekV4PromptImageEncoder::DeepSeekV4PromptImageEncoder(std::shared_ptr<const DeepSeekV4DeviceVisionTower> tower)
    : device_tower_(std::move(tower))
{
    if (!device_tower_) throw std::invalid_argument("DeepSeek-V4 prompt images require a vision tower");
}

const std::string &DeepSeekV4PromptImageEncoder::placeholderText() const noexcept { return kPlaceholderText; }

multimodal::ExpandedPrompt DeepSeekV4PromptImageEncoder::expand(
    const std::vector<std::int32_t> &tokens, const std::vector<std::vector<std::uint8_t>> &images) const
{
    if (static_cast<int>(images.size()) > kMaxImagesPerRequest)
        throw std::invalid_argument("a request may carry at most " + std::to_string(kMaxImagesPerRequest) + " images");
    const VisionPreprocessConfig &preprocess =
        device_tower_ ? device_tower_->preprocessConfig() : encoder_->preprocessConfig();
    std::vector<PreparedImage> prepared;
    std::vector<std::vector<float>> encoded;
    prepared.reserve(images.size());
    encoded.reserve(images.size());
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        {
            // The decoded RGB is the largest transient (up to the decode pixel
            // bound); it dies before the encoder workspace exists.
            multimodal::RgbImage rgb;
            try
            {
                rgb = multimodal::decodeImage(images[i], kMaxDecodedPixels);
            }
            catch (const std::exception &error)
            {
                throw std::invalid_argument("image " + std::to_string(i) + " could not be decoded: " + error.what());
            }
            prepared.push_back(prepareImage(rgb, preprocess));
            LOG_DEBUG("[Vision] image " << i << " " << rgb.width << "x" << rgb.height << " -> ViT " << prepared.back().vit_h
                      << "x" << prepared.back().vit_w << ", aligner " << prepared.back().llm_h << "x" << prepared.back().llm_w
                      << ", block " << prepared.back().block.size() << " tokens");
        }
        // Prompt expansion needs only each image's geometry and block order:
        // the resized pixels and, after encoding, the patches are released so
        // a request retains one image's input at a time.
        std::vector<std::uint8_t>().swap(prepared.back().pixels.rgb);
        // Device placement keeps the patches: they are the request payload.
        if (device_tower_) continue;
        encoded.push_back(encoder_->encode(prepared.back()));
        std::vector<float>().swap(prepared.back().patches);
    }
    if (device_tower_) return expandForDevice(tokens, std::move(prepared), device_tower_);
    std::array<const std::vector<float> *, kImageSentinelCount> sentinels{};
    for (int t = 0; t < kImageSentinelCount; ++t)
    {
        const auto role = static_cast<ImageSentinel>(t);
        sentinels[static_cast<std::size_t>(t)] =
            &encoder_->sentinel(role == ImageSentinel::Image ? ImageSentinel::Pad : role);
    }
    return expandPrepared(tokens, prepared, encoded, sentinels, encoder_->textDim());
}

multimodal::ExpandedPrompt DeepSeekV4PromptImageEncoder::expandPrepared(
    const std::vector<std::int32_t> &tokens, const std::vector<PreparedImage> &images,
    const std::vector<std::vector<float>> &encoded,
    const std::array<const std::vector<float> *, kImageSentinelCount> &sentinels, int width)
{
    if (encoded.size() != images.size() || width <= 0)
        throw std::invalid_argument("DeepSeek-V4 prompt expansion needs one encoding per image");
    multimodal::ExpandedPrompt out;
    out.tokens = expandImagePlaceholders(tokens, images);
    auto rows = std::make_shared<PromptEmbeddingRows>();
    rows->width = width;
    const auto w = static_cast<std::size_t>(width);
    for (const auto *sentinel : sentinels)
    {
        if (!sentinel || sentinel->size() != w)
            throw std::invalid_argument("DeepSeek-V4 sentinel rows must match the text width");
        rows->rows.insert(rows->rows.end(), sentinel->begin(), sentinel->end());
    }
    std::vector<std::size_t> slots;
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        if (encoded[i].size() != images[i].perm.size() * w)
            throw std::invalid_argument("image encoding does not match its IMAGE slot count");
        slots.push_back(images[i].perm.size());
    }
    auto layout = layoutPromptBank(out.tokens, slots);
    // Bank rows: the learned sentinel rows, then each image's rows in order
    // (layoutPromptBank assigns image i the rows after the previous images).
    for (const auto &e : encoded) rows->rows.insert(rows->rows.end(), e.begin(), e.end());
    rows->position_rows = std::move(layout.position_rows);
    rows->atomic_spans = std::move(layout.atomic_spans);
    out.rows = std::move(rows);
    return out;
}
multimodal::ExpandedPrompt DeepSeekV4PromptImageEncoder::expandForDevice(
    const std::vector<std::int32_t> &tokens, std::vector<PreparedImage> images,
    std::shared_ptr<const IPromptEmbeddingDeviceEncoder> producer)
{
    if (!producer) throw std::invalid_argument("DeepSeek-V4 device prompt expansion needs a producer");
    if (producer->learnedRowCount() != static_cast<std::size_t>(kImageSentinelCount))
        throw std::invalid_argument("DeepSeek-V4 device producer must own the sentinel rows");
    multimodal::ExpandedPrompt out;
    out.tokens = expandImagePlaceholders(tokens, images);
    std::vector<std::size_t> slots;
    for (const auto &image : images) slots.push_back(image.perm.size());
    auto layout = layoutPromptBank(out.tokens, slots);

    auto device = std::make_shared<PromptEmbeddingDeviceRows>();
    device->encoder = producer;
    device->row_count = kImageSentinelCount;
    // Every row is a function of the projector weights as well as its input:
    // learned sentinel rows are projector vectors and IMAGE rows its outputs.
    // Persisted (SSD) prefix archives outlive the loaded projector, so its
    // content identity is part of every row hash; equal image bytes under
    // another projector can never match an archived image span.
    const std::uint64_t projector = producer->producerIdentity();
    for (std::int32_t type = 0; type < kImageSentinelCount; ++type)
    {
        std::uint64_t hash = 1469598103934665603ull;
        static constexpr char kDomain[] = "dsv4-learned-sentinel";
        fnv1a(hash, kDomain, sizeof(kDomain));
        fnv1a(hash, &projector, sizeof(projector));
        fnv1a(hash, &type, sizeof(type));
        device->row_hashes.push_back(hash);
    }
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        auto &image = images[i];
        PromptImagePatches patches;
        patches.vit_h = image.vit_h;
        patches.vit_w = image.vit_w;
        patches.llm_h = image.llm_h;
        patches.llm_w = image.llm_w;
        patches.bank_row = layout.image_rows.at(i);
        // Content identity: the grid and the exact patch bytes (block order is
        // a function of the grid). Hash the bytes, never a counter.
        std::uint64_t hash = 1469598103934665603ull;
        const std::int32_t grid[4] = {image.vit_h, image.vit_w, image.llm_h, image.llm_w};
        fnv1a(hash, grid, sizeof(grid));
        fnv1a(hash, image.patches.data(), image.patches.size() * sizeof(float));
        patches.content_hash = hash;
        patches.patches = std::move(image.patches);
        patches.perm = std::move(image.perm);
        if (patches.bank_row != device->row_count)
            throw std::logic_error("DeepSeek-V4 device bank layout disagrees with the prompt walk");
        for (std::size_t slot = 0; slot < patches.slotCount(); ++slot)
        {
            std::uint64_t row = 1469598103934665603ull;
            fnv1a(row, &projector, sizeof(projector));
            fnv1a(row, &patches.content_hash, sizeof(patches.content_hash));
            const std::uint64_t index = slot;
            fnv1a(row, &index, sizeof(index));
            device->row_hashes.push_back(row);
        }
        device->row_count += patches.slotCount();
        device->images.push_back(std::move(patches));
    }
    auto rows = std::make_shared<PromptEmbeddingRows>();
    rows->width = producer->width();
    rows->device_rows = std::move(device);
    rows->position_rows = std::move(layout.position_rows);
    rows->atomic_spans = std::move(layout.atomic_spans);
    if (!rows->valid()) throw std::logic_error("DeepSeek-V4 device prompt rows are inconsistent");
    out.rows = std::move(rows);
    return out;
}
} // namespace llaminar2::deepseek4
