/**
 * @file DeepSeekV41PromptImages.cpp
 * @brief Admission of a request's images: limits from the headers, then pixels, then rows and keys.
 */
#include "DeepSeekV41PromptImages.h"

#include "../deepseek4/DeepSeekV4VisionEncoder.h"
#include "../../multimodal/ImageIO.h"
#include "../../utils/Logger.h"
#include "../../utils/Sha256.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <exception>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace llaminar2::deepseek41
{
namespace
{
using deepseek4::ImageSentinel;
/** @brief Pixels of one picture, and of all pictures that are decoded at the same time. The plan prices one such picture. */
constexpr std::uint64_t kDecodedPixels = 64ull << 20;
constexpr std::size_t kDecodeThreads = 8;
constexpr std::size_t kLearnedRows = deepseek4::kImageSentinelCount;
const std::string kPlaceholder = "<\xEF\xBD\x9C" "deepseek_image" "\xEF\xBD\x9C>";

std::string sha256(std::string_view bytes)
{
    std::string error;
    auto digest = sha256BytesHex(bytes, &error);
    if (!digest) throw std::runtime_error("DeepSeek-V4.1 image key: " + error);
    return *digest;
}

/** @brief The four words that the key of an image's rows repeats. */
std::array<std::uint64_t, 4> contentWords(const deepseek4::PreparedImage &image, std::uint64_t projector)
{
    const std::string pixels = sha256({reinterpret_cast<const char *>(image.pixels.rgb.data()), image.pixels.rgb.size()});
    const std::string digest = sha256("dsv41-image-1 projector " + std::to_string(projector) + " grid " + std::to_string(image.vit_h) + "x" +
                                      std::to_string(image.vit_w) + " rgb " + pixels);
    std::array<std::uint64_t, 4> words{};
    for (std::size_t i = 0; i < words.size(); ++i) words[i] = std::stoull(digest.substr(16 * i, 16), nullptr, 16);
    return words;
}

/** @return Key of a learned row: it depends on the projector and the role only. */
std::uint64_t learnedRowWord(std::uint64_t projector, std::size_t role)
{
    return std::stoull(sha256("dsv41-learned-row projector " + std::to_string(projector) + " role " + std::to_string(role)).substr(0, 16), nullptr, 16);
}

/** @brief The shared tower takes a few images per call; a request may hold more. Each group runs behind the one before on the same stream. */
class GroupedTower final : public IPromptEmbeddingDeviceEncoder
{
public:
    GroupedTower(std::shared_ptr<const IPromptEmbeddingDeviceEncoder> tower, int imagesPerCall) : tower_(std::move(tower)), group_(static_cast<std::size_t>(imagesPerCall)) {}
    DeviceId device() const noexcept override { return tower_->device(); }
    int width() const noexcept override { return tower_->width(); }
    std::size_t learnedRowCount() const noexcept override { return tower_->learnedRowCount(); }
    std::uint64_t producerIdentity() const noexcept override { return tower_->producerIdentity(); }
    void validate(std::span<const PromptImagePatches> images) const override
    {
        eachGroup(images, [&](auto group) { tower_->validate(group); });
    }
    void encodeIntoBank(std::span<const PromptImagePatches> images, float *bank, std::size_t capacity, void *stream) const override
    {
        validate(images);
        eachGroup(images, [&](auto group) { tower_->encodeIntoBank(group, bank, capacity, stream); });
    }

private:
    template <typename Call> void eachGroup(std::span<const PromptImagePatches> images, Call &&call) const
    {
        for (std::size_t at = 0; at < images.size(); at += group_) call(images.subspan(at, std::min(group_, images.size() - at)));
    }
    std::shared_ptr<const IPromptEmbeddingDeviceEncoder> tower_;
    std::size_t group_;
};

/** @brief Run @p work for [begin, end) on a few threads of this request. The engine's own team stays free. The first failed index reports. */
template <typename Work> void forEachImage(std::size_t begin, std::size_t end, Work &&work)
{
    std::vector<std::exception_ptr> failed(end - begin);
    std::atomic<std::size_t> next{begin};
    const auto run = [&] {
        for (std::size_t i; (i = next.fetch_add(1)) < end;)
            try { work(i); }
            catch (...) { failed[i - begin] = std::current_exception(); }
    };
    {
        std::vector<std::jthread> helpers;
        for (std::size_t t = 1; t < std::min(end - begin, kDecodeThreads); ++t) helpers.emplace_back(run);
        run();
    }
    for (const auto &error : failed)
        if (error) std::rethrow_exception(error);
}
} // namespace

DeepSeekV41PromptImageEncoder::DeepSeekV41PromptImageEncoder(std::shared_ptr<const deepseek4::DeepSeekV4VisionEncoder> tower, int bankRows)
    : host_(std::move(tower)), bank_rows_(bankRows)
{
    if (!host_ || bank_rows_ <= static_cast<int>(kLearnedRows)) throw std::invalid_argument("DeepSeek-V4.1 prompt images need a vision tower and a bank");
    preprocess_ = host_->preprocessConfig();
    projector_ = host_->projectorIdentity();
}

DeepSeekV41PromptImageEncoder::DeepSeekV41PromptImageEncoder(std::shared_ptr<const IPromptEmbeddingDeviceEncoder> tower, deepseek4::VisionPreprocessConfig preprocess,
                                                             int imagesPerCall, int bankRows)
    : preprocess_(preprocess), bank_rows_(bankRows)
{
    if (!tower || imagesPerCall <= 0 || tower->learnedRowCount() != kLearnedRows || bank_rows_ <= static_cast<int>(kLearnedRows))
        throw std::invalid_argument("DeepSeek-V4.1 prompt images need a vision tower with its learned rows and a bank");
    projector_ = tower->producerIdentity();
    card_ = std::make_shared<const GroupedTower>(std::move(tower), imagesPerCall);
}

const std::string &DeepSeekV41PromptImageEncoder::placeholderText() const noexcept { return kPlaceholder; }

int DeepSeekV41PromptImageEncoder::maxImagesPerRequest() const noexcept
{
    const int side = preprocess_.patch * preprocess_.merge;
    return (bank_rows_ - static_cast<int>(kLearnedRows)) / std::max(1, preprocess_.min_pixels / (side * side));
}

multimodal::ExpandedPrompt DeepSeekV41PromptImageEncoder::expand(const std::vector<std::int32_t> &tokens, const std::vector<std::vector<std::uint8_t>> &images) const
{
    if (const auto named = std::ranges::count(tokens, kImageToken); std::cmp_not_equal(named, images.size()))
        throw std::invalid_argument("the prompt names " + std::to_string(named) + " images, but the request holds " + std::to_string(images.size()));
    const auto name = [&](std::size_t i) { return "image " + std::to_string(i + 1) + " of " + std::to_string(images.size()); };
    const auto refusing = [&](std::size_t i, auto &&work) {
        try { return work(); }
        catch (const std::invalid_argument &error) { throw std::invalid_argument(name(i) + ": " + error.what()); }
    };

    // The headers decide about the limits, before any picture is decoded.
    std::vector<multimodal::ImageSize> sizes(images.size());
    std::vector<std::size_t> firstRow(images.size());
    std::size_t rowCount = kLearnedRows, expanded = tokens.size() - images.size();
    for (std::size_t i = 0; i < images.size(); ++i)
    {
        sizes[i] = refusing(i, [&] { return multimodal::readImageSize(images[i], kDecodedPixels); });
        const auto grid = refusing(i, [&] { return planImageGrid(sizes[i].width, sizes[i].height, preprocess_); });
        firstRow[i] = rowCount;
        rowCount += static_cast<std::size_t>(grid.slots());
        expanded += static_cast<std::size_t>(grid.tokens());
        if (std::cmp_greater(rowCount, bank_rows_))
            throw std::invalid_argument(name(i) + " needs " + std::to_string(grid.slots()) + " image rows, but " + std::to_string(firstRow[i]) + " of the " +
                                        std::to_string(bank_rows_) + " that one request may hold are taken");
    }

    std::vector<deepseek4::PreparedImage> prepared(images.size());
    std::vector<std::array<std::uint64_t, 4>> words(images.size());
    for (std::size_t begin = 0, end = 0; begin < images.size(); begin = end)
    {
        std::uint64_t pixels = 0;
        const auto area = [&](std::size_t i) { return static_cast<std::uint64_t>(sizes[i].width) * static_cast<std::uint64_t>(sizes[i].height); };
        do pixels += area(end++);
        while (end < images.size() && pixels + area(end) <= kDecodedPixels);
        forEachImage(begin, end, [&](std::size_t i) {
            refusing(i, [&] {
                prepared[i] = deepseek41::prepareImage(multimodal::decodeImage(images[i], kDecodedPixels), preprocess_);
                return 0;
            });
            words[i] = contentWords(prepared[i], projector_);
            std::vector<std::uint8_t>().swap(prepared[i].pixels.rgb);
        });
    }

    multimodal::ExpandedPrompt out;
    auto rows = std::make_shared<PromptEmbeddingRows>();
    out.tokens.reserve(expanded);
    rows->position_rows.reserve(expanded);
    std::size_t image = 0;
    for (const auto token : tokens)
    {
        if (token != kImageToken)
        {
            out.tokens.push_back(token);
            rows->position_rows.push_back(0);
            continue;
        }
        std::size_t next = firstRow[image];
        for (const auto role : prepared[image].block)
        {
            out.tokens.push_back(kImageToken);
            rows->position_rows.push_back(1 + (role == static_cast<std::int32_t>(ImageSentinel::Image) ? static_cast<std::int32_t>(next++) : role));
        }
        LOG_DEBUG("[Vision] " << name(image) << ": " << sizes[image].width << "x" << sizes[image].height << " -> " << prepared[image].vit_h << "x" << prepared[image].vit_w
                              << " patches, " << prepared[image].block.size() << " tokens");
        ++image;
    }

    std::vector<std::uint64_t> keys;
    keys.reserve(rowCount);
    for (std::size_t role = 0; role < kLearnedRows; ++role) keys.push_back(learnedRowWord(projector_, role));
    for (std::size_t i = 0; i < images.size(); ++i)
        for (std::size_t slot = 0; slot < prepared[i].perm.size(); ++slot) keys.push_back(words[i][slot % words[i].size()]);

    if (card_)
    {
        auto device = std::make_shared<PromptEmbeddingDeviceRows>();
        device->encoder = card_;
        device->row_count = rowCount;
        device->row_hashes = std::move(keys);
        for (std::size_t i = 0; i < images.size(); ++i)
        {
            auto &from = prepared[i];
            device->images.push_back({.vit_h = from.vit_h, .vit_w = from.vit_w, .llm_h = from.llm_h, .llm_w = from.llm_w, .patches = std::move(from.patches),
                                      .perm = std::move(from.perm), .bank_row = firstRow[i], .content_hash = words[i][0]});
        }
        rows->width = card_->width();
        rows->device_rows = std::move(device);
    }
    else
    {
        rows->width = host_->textDim();
        rows->rows.reserve(rowCount * static_cast<std::size_t>(rows->width));
        for (std::size_t role = 0; role < kLearnedRows; ++role)
        {
            const auto &row = host_->sentinel(static_cast<ImageSentinel>(role) == ImageSentinel::Image ? ImageSentinel::Pad : static_cast<ImageSentinel>(role));
            rows->rows.insert(rows->rows.end(), row.begin(), row.end());
        }
        for (auto &picture : prepared)
        {
            const auto encoded = host_->encode(picture);
            rows->rows.insert(rows->rows.end(), encoded.begin(), encoded.end());
            std::vector<float>().swap(picture.patches);
        }
        rows->host_row_hashes = std::move(keys);
    }
    if (!rows->valid()) throw std::logic_error("DeepSeek-V4.1 image rows are inconsistent");
    out.rows = std::move(rows);
    return out;
}
} // namespace llaminar2::deepseek41
